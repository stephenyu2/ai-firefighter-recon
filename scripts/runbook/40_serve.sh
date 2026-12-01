#!/bin/bash
# Step 4: start every server the evaluation needs on this node, each on its own GPU, all bound to 127.0.0.1:
#   fire classifier   serving/http_server.py fire_classifier   GPU_CLASSIFIER  :PORT_CLASSIFIER (8010)
#   Qwen3.8-27B BF16  vLLM 0.31.0, stock public weights        GPU_QWEN        :PORT_QWEN (8001)
#   groundhog FT      serving/groundhog/serve.sh               GPU_GROUNDHOG   :PORT_GROUNDHOG (8020)
#   LiteLLM gateway   gateway/litellm/run_proxy.sh             no GPU          :4000
# Optional:
#   SERVE_QWEN_PROBE=1     the merged probe LoRA from 35_qwen_probe.sh on GPU_QWEN_PROBE :PORT_QWEN_PROBE (8006)
#   SERVE_GROUNDHOG_SELF=1 untouched groundhog-1 on GPU_GROUNDHOG_SELF :PORT_GROUNDHOG_SELF (8021), gate groundhog_self
# Then waits for each server's health check and checks the routes through the gateway.
# Safe to run again: a server that already answers is left alone. 99_stop.sh stops everything.
# GATEWAY_FILES_ONLY=1 writes gateway/litellm/config.yaml and .env.local and stops (for setups that start the servers
# some other way, such as the Kubernetes Pod in docs/runbook.md).
# None of these servers has its own auth; keep them on 127.0.0.1 and reach the gateway with ssh -L 4000:127.0.0.1:4000.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
need curl
[ -x "$VENV/bin/hf" ] || die "no hf CLI in $VENV; run 00_setup.sh first"
up() { curl -sf -o /dev/null --max-time 5 "$1"; }
SERVE_QWEN_PROBE=${SERVE_QWEN_PROBE:-0}; SERVE_GROUNDHOG_SELF=${SERVE_GROUNDHOG_SELF:-0}

running() { [ -n "$($DOCKER ps -q -f "name=^$1\$")" ]; }
clear_stopped() { $DOCKER rm -f "$1" >/dev/null 2>&1 || true; }

# ---- fire classifier ----
start_classifier() {
  [ -f "$DETECTOR_DIR/detector/serving_config.json" ] || die "no detector in $DETECTOR_DIR; run 20_detector.sh first"
  if up "http://127.0.0.1:$PORT_CLASSIFIER/health"; then log "classifier already up"; return; fi
  log "starting the fire classifier on GPU $GPU_CLASSIFIER (log: $LOGS/classifier.log)"
  # the whole subshell is redirected (so a piped caller is not held open) and execs the server (so the pid file is its pid)
  (cd "$REPO" && export CUDA_VISIBLE_DEVICES=$GPU_CLASSIFIER DETECTOR_DIR=$DETECTOR_DIR \
    && exec nohup "$VENV_CLASSIFIER/bin/python" serving/http_server.py fire_classifier --host 127.0.0.1 --port "$PORT_CLASSIFIER") \
    >"$LOGS/classifier.log" 2>&1 </dev/null &
  echo $! >"$STATE/classifier.pid"
}

# ---- Qwen3.8-27B on vLLM (flags from serving/README.md) ----
start_vllm() {  # start_vllm CONTAINER GPU PORT MOUNT_SPEC MODEL_PATH
  local name=$1 gpu=$2 port=$3 mount=$4 model=$5
  if running "$name"; then log "$name already running"; return; fi
  clear_stopped "$name"
  log "starting $name on GPU $gpu (docker logs -f $name)"
  $DOCKER run -d --name "$name" --gpus "device=$gpu" --ipc=host -p "127.0.0.1:$port:8000" \
    -v "$mount" -e HF_HUB_OFFLINE=1 --entrypoint vllm "$IMAGE_VLLM" \
    serve "$model" --served-model-name Qwen/Qwen3.8-27B --host 0.0.0.0 --port 8000 \
    --max-model-len 32768 --gpu-memory-utilization 0.90 --limit-mm-per-prompt '{"image": 6}' \
    --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 \
    --max-logprobs 20 --enable-prefix-caching --max-num-seqs 256 >/dev/null
}

# ---- groundhog on Infinity, through the repo's serve.sh ----
start_groundhog() {  # start_groundhog CONTAINER GPU PORT FOLDER SERVED_NAME
  local name=$1 gpu=$2 port=$3 folder=$4 served=$5
  if running "$name"; then log "$name already running"; return; fi
  clear_stopped "$name"
  log "starting $name on GPU $gpu (log: $LOGS/$name.log)"
  DOCKER=$DOCKER DOCKER_NAME=$name GPUS=$gpu PORT=$port BIND=127.0.0.1 \
    nohup "$REPO/serving/groundhog/serve.sh" "$folder" "$served" >"$LOGS/$name.log" 2>&1 </dev/null &
  echo $! >"$STATE/$name.pid"   # serve.sh execs docker run, which stays in the foreground while the container runs
}

# ---- gateway ----
GW=$REPO/gateway/litellm
write_gateway_files() {
  local key new
  # config.yaml is generated from config.example.yaml with the ports in env.sh. When a config.yaml exists and differs
  # from what env.sh gives now (a port changed), it is replaced and the old one kept as config.yaml.bak.
  new=$(mktemp)
  sed -e "s#127.0.0.1:8001/#127.0.0.1:$PORT_QWEN/#" -e "s#127.0.0.1:8006/#127.0.0.1:$PORT_QWEN_PROBE/#" \
      -e "s#127.0.0.1:8010/#127.0.0.1:$PORT_CLASSIFIER/#" -e "s#127.0.0.1:8020/#127.0.0.1:$PORT_GROUNDHOG/#" \
      "$GW/config.example.yaml" >"$new"
  if [ ! -f "$GW/config.yaml" ]; then
    log "writing gateway/litellm/config.yaml from config.example.yaml"
    mv "$new" "$GW/config.yaml"
  elif ! cmp -s "$new" "$GW/config.yaml"; then
    mv "$GW/config.yaml" "$GW/config.yaml.bak"
    mv "$new" "$GW/config.yaml"
    log "gateway/litellm/config.yaml did not match the ports in env.sh; rewritten (old one in config.yaml.bak)"
    if up "http://127.0.0.1:$PORT_GATEWAY/health/liveliness"; then
      log "the running gateway still has the old config: run 99_stop.sh, then this script"
    fi
  else
    rm -f "$new"
  fi
  if [ ! -f "$GW/.env.local" ] || grep -q '^LITELLM_MASTER_KEY=sk-change-me' "$GW/.env.local"; then
    log "writing gateway/litellm/.env.local with a new random master key (not shown)"
    key=$("$VENV/bin/python" -c 'import secrets; print(secrets.token_hex(24))') || die "could not generate the master key"
    [ "${#key}" -eq 48 ] || die "could not generate the master key"
    (umask 077; printf 'LITELLM_MASTER_KEY=sk-%s\nUPSTREAM_API_KEY=none\n' "$key" >"$GW/.env.local")
  fi
  chmod 600 "$GW/.env.local"
}
start_gateway() {
  write_gateway_files
  if up "http://127.0.0.1:$PORT_GATEWAY/health/liveliness"; then log "gateway already up"; return; fi
  log "starting the LiteLLM gateway (log: $LOGS/litellm.log)"
  (cd "$GW" && export PATH=$VENV_LITELLM/bin:$PATH && exec nohup ./run_proxy.sh) >"$LOGS/litellm.log" 2>&1 </dev/null &
  echo $! >"$STATE/litellm.pid"   # run_proxy.sh execs litellm, so this is the gateway's pid
}
[ "${GATEWAY_FILES_ONLY:-0}" = 1 ] && { write_gateway_files; log "gateway files written"; exit 0; }

# ---- checks before anything starts: Docker access and the GPU indices ----
$DOCKER info >/dev/null 2>&1 || die "'$DOCKER info' failed. Log out and in again after 00_setup.sh (docker group), or set
       DOCKER=\"sudo --preserve-env=HF_TOKEN docker\""
ngpu=$(nvidia-smi -L 2>/dev/null | grep -c '^GPU' || true)
[ "$ngpu" -gt 0 ] || die "no GPUs found: 'nvidia-smi -L' lists none (check the driver; see 00_setup.sh)"
gpu_vars=(GPU_CLASSIFIER GPU_QWEN GPU_GROUNDHOG)
[ "$SERVE_QWEN_PROBE" = 1 ] && gpu_vars+=(GPU_QWEN_PROBE)
[ "$SERVE_GROUNDHOG_SELF" = 1 ] && gpu_vars+=(GPU_GROUNDHOG_SELF)
for v in "${gpu_vars[@]}"; do
  [[ "${!v}" =~ ^[0-9]+$ ]] && [ "${!v}" -lt "$ngpu" ] || die "$v=${!v}, but this node has GPUs 0 to $((ngpu - 1)); set $v"
done

start_classifier

log "fetching $QWEN_REPO at $QWEN_REV into the Hugging Face cache (skipped when already there)"
QWEN_PATH=$("$VENV/bin/hf" download "$QWEN_REPO" --revision "$QWEN_REV" --quiet | tail -n 1)
[ -f "$QWEN_PATH/config.json" ] || die "Qwen weights not found at '$QWEN_PATH'"
start_vllm recon-qwen "$GPU_QWEN" "$PORT_QWEN" "$HF_HOME:$HF_HOME:ro" "$QWEN_PATH"

if [ "$SERVE_QWEN_PROBE" = 1 ]; then
  PROBE=$CKPT/qwen-probe/qwen-probe/final
  [ -f "$PROBE/config.json" ] || die "no merged probe model at $PROBE; run 35_qwen_probe.sh first"
  start_vllm recon-qwen-probe "$GPU_QWEN_PROBE" "$PORT_QWEN_PROBE" "$PROBE:/models/qwen-probe:ro" /models/qwen-probe
fi

GH=$CKPT/groundhog/groundhog-fire-gate/final
[ -d "$GH" ] || die "no groundhog fine-tune at $GH; run 30_groundhog.sh first"
start_groundhog recon-groundhog-ft "$GPU_GROUNDHOG" "$PORT_GROUNDHOG" "$GH" groundhog-1-ft-tiles

if [ "$SERVE_GROUNDHOG_SELF" = 1 ]; then
  "$VENV/bin/hf" download "$GROUNDHOG_REPO" --revision "$GROUNDHOG_REV" --local-dir "$MODELS/groundhog-1" --quiet >/dev/null
  start_groundhog recon-groundhog-self "$GPU_GROUNDHOG_SELF" "$PORT_GROUNDHOG_SELF" "$MODELS/groundhog-1" groundhog-1
fi

start_gateway

# ---- wait for health ----
# each wait stops early when its server process or container is gone (wait_for in env.sh)
wait_for "http://127.0.0.1:$PORT_CLASSIFIER/health" 900 "fire classifier" "pid:$STATE/classifier.pid"
wait_for "http://127.0.0.1:$PORT_QWEN/v1/models" 1800 "Qwen3.8-27B (vLLM)" recon-qwen
if [ "$SERVE_QWEN_PROBE" = 1 ]; then
  wait_for "http://127.0.0.1:$PORT_QWEN_PROBE/v1/models" 1800 "Qwen probe LoRA (vLLM)" recon-qwen-probe
fi
wait_for "http://127.0.0.1:$PORT_GROUNDHOG/health" 1800 "groundhog fine-tune" recon-groundhog-ft "pid:$STATE/recon-groundhog-ft.pid"
if [ "$SERVE_GROUNDHOG_SELF" = 1 ]; then
  wait_for "http://127.0.0.1:$PORT_GROUNDHOG_SELF/health" 1800 "groundhog untouched" recon-groundhog-self \
    "pid:$STATE/recon-groundhog-self.pid"
fi
wait_for "http://127.0.0.1:$PORT_GATEWAY/health/liveliness" 300 "LiteLLM gateway" "pid:$STATE/litellm.pid"

# ---- check the routes through the gateway (the key is read from .env.local and never printed) ----
SMOKE_IMAGE=$(find "$RECON_DATA_ROOT/flame3_nadir_prepped/crop" -name '*.jpg' -print -quit)
routes=(qwen38-27b-bf16); [ "$SERVE_QWEN_PROBE" = 1 ] && routes+=(qwen38-27b-probe-lora)
(
  cd "$REPO/gateway/litellm"
  set -a
  # shellcheck source=/dev/null
  source .env.local
  set +a
  export SMOKE_IMAGE
  log "route check: ${routes[*]}"
  "$VENV/bin/python" check_routes.py "${routes[@]}" || die "a route check failed (see the lines above and $LOGS/litellm.log)"
  log "classifier through the gateway:"
  "$VENV/bin/python" - <<'EOF'
import base64, os, requests
img = base64.b64encode(open(os.environ["SMOKE_IMAGE"], "rb").read()).decode()
r = requests.post("http://127.0.0.1:4000/recon/classifier", timeout=300,
                  headers={"Authorization": f"Bearer {os.environ['LITELLM_MASTER_KEY']}"},
                  json={"frames": [{"id": "smoke", "rgb_b64": img}], "models": ["dinov2_lora", "clip"]})
r.raise_for_status()
f = r.json()["frames"][0]
print("  dinov2_lora:", f.get("dinov2_lora"), "\n  clip:", f.get("clip"))
EOF
)
log "all servers up. Gateway: http://127.0.0.1:$PORT_GATEWAY (key in gateway/litellm/.env.local)"
