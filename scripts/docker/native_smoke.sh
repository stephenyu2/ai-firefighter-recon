#!/bin/bash
# The CI smoke test (compose profile "ci") without Docker, for a quick check on a laptop:
#   step 1  start the stub upstream (docker/stub/stub_server.py) on 127.0.0.1:STUB_PORT
#   step 2  write the gateway config the gateway container writes (docker/gateway/render_config.py, every upstream
#           pointed at the stub) and start LiteLLM on 127.0.0.1:GATEWAY_PORT with a throwaway master key
#   step 3  run tests/test_containers_smoke.py against the gateway
#   step 4  stop both servers and delete the temporary folder (also on failure or Ctrl-C)
# No GPU, no weights and no network beyond 127.0.0.1 are needed. Nothing is written into the repo.
#
#   bash scripts/docker/native_smoke.sh [extra pytest arguments]
#
# Optional environment:
#   GATEWAY_PYTHON  a Python with litellm[proxy] (the version in scripts/runbook/env.sh), fastapi and uvicorn;
#                   default: ../.venv-litellm/bin/python next to the repo when it exists, else python3
#   TEST_PYTHON     a Python with requirements.txt installed; default: ../.venv/bin/python when it exists, else python3
#   STUB_PORT=19000, GATEWAY_PORT=14000   ports on 127.0.0.1 (chosen away from the real stack's 9000 and 4000)
#   KEEP_LOGS=1     keep the temporary folder with the server logs and the gateway's request log
set -euo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
pick() { if [ -n "${1:-}" ]; then echo "$1"; elif [ -x "$2" ]; then echo "$2"; else command -v python3; fi; }
GATEWAY_PYTHON=$(pick "${GATEWAY_PYTHON:-}" "$REPO/../.venv-litellm/bin/python")
TEST_PYTHON=$(pick "${TEST_PYTHON:-}" "$REPO/../.venv/bin/python")
STUB_PORT=${STUB_PORT:-19000}
GATEWAY_PORT=${GATEWAY_PORT:-14000}
log() { printf '[%s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }
die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

"$GATEWAY_PYTHON" -c 'import litellm, fastapi, uvicorn, yaml' 2>/dev/null \
  || die "$GATEWAY_PYTHON lacks litellm[proxy], fastapi, uvicorn or pyyaml; set GATEWAY_PYTHON"
"$TEST_PYTHON" -c 'import pytest, requests, numpy, tifffile, PIL' 2>/dev/null \
  || die "$TEST_PYTHON lacks the packages in requirements.txt; set TEST_PYTHON"
LITELLM_BIN=$(dirname "$GATEWAY_PYTHON")/litellm
[ -x "$LITELLM_BIN" ] || die "no litellm command next to $GATEWAY_PYTHON"
for port in "$STUB_PORT" "$GATEWAY_PORT"; do
  if curl -s -o /dev/null --max-time 2 "http://127.0.0.1:$port/"; then die "something already answers on port $port"; fi
done

TMP=$(mktemp -d "${TMPDIR:-/tmp}/recon-smoke.XXXXXX")
STUB_PID=; GW_PID=
cleanup() {
  local rc=$?
  for pid in $GW_PID $STUB_PID; do
    pkill -TERM -P "$pid" 2>/dev/null || true
    kill -TERM "$pid" 2>/dev/null || true
  done
  wait 2>/dev/null || true
  if [ "$rc" -ne 0 ]; then
    for f in stub.log gateway.log; do
      [ -s "$TMP/$f" ] && { echo "---- last lines of $f ----"; tail -n 40 "$TMP/$f"; }
    done
  fi
  if [ "${KEEP_LOGS:-0}" = 1 ]; then log "logs kept in $TMP"; else rm -rf "$TMP"; fi
  exit "$rc"
}
trap cleanup EXIT INT TERM

# wait_up URL SECONDS NAME PID: polls until URL answers 2xx; fails early when the process is gone
wait_up() {
  local t=0
  until curl -sf -o /dev/null --max-time 2 "$1"; do
    kill -0 "$4" 2>/dev/null || die "$3 exited before it answered"
    t=$((t + 1)); [ "$t" -ge "$2" ] && die "$3 did not answer at $1 within $2 s"
    sleep 1
  done
  log "$3 is up at $1"
}

# ---- step 1: the stub upstream ----
log "step 1: starting the stub upstream on 127.0.0.1:$STUB_PORT"
"$GATEWAY_PYTHON" "$REPO/docker/stub/stub_server.py" --host 127.0.0.1 --port "$STUB_PORT" >"$TMP/stub.log" 2>&1 &
STUB_PID=$!
wait_up "http://127.0.0.1:$STUB_PORT/health" 30 "stub" "$STUB_PID"

# ---- step 2: the gateway, configured as the gateway container configures itself ----
log "step 2: writing the gateway config and starting LiteLLM on 127.0.0.1:$GATEWAY_PORT"
STUB=http://127.0.0.1:$STUB_PORT
UPSTREAM_QWEN=$STUB UPSTREAM_QWEN_FP8=$STUB UPSTREAM_CLASSIFIER=$STUB UPSTREAM_D3=$STUB UPSTREAM_GROUNDHOG=$STUB UPSTREAM_GROUNDHOG_SELF=$STUB \
  "$GATEWAY_PYTHON" "$REPO/docker/gateway/render_config.py" "$REPO/gateway/litellm/config.example.yaml" "$TMP/config.yaml"
cp "$REPO/gateway/litellm/custom_callbacks.py" "$TMP/"   # LiteLLM loads the callbacks next to the config
KEY=sk-$("$GATEWAY_PYTHON" -c 'import secrets; print(secrets.token_hex(24))')
(
  cd "$TMP"
  export LITELLM_MASTER_KEY=$KEY UPSTREAM_API_KEY=none LITELLM_CONFIG=$TMP/config.yaml LITELLM_LOCAL_MODEL_COST_MAP=True
  exec "$LITELLM_BIN" --config "$TMP/config.yaml" --host 127.0.0.1 --port "$GATEWAY_PORT" --num_workers 1
) >"$TMP/gateway.log" 2>&1 &
GW_PID=$!
wait_up "http://127.0.0.1:$GATEWAY_PORT/health/liveliness" 180 "gateway" "$GW_PID"

# ---- step 3: the smoke tests ----
log "step 3: running tests/test_containers_smoke.py"
cd "$REPO"
RECON_SMOKE_GATEWAY=http://127.0.0.1:$GATEWAY_PORT RECON_SMOKE_KEY=$KEY RECON_SMOKE_STUB=$STUB \
  "$TEST_PYTHON" -m pytest -q -p no:cacheprovider tests/test_containers_smoke.py "$@"
log "step 4: smoke tests passed; stopping the stub and the gateway"
