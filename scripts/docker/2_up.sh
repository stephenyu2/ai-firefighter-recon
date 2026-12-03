#!/bin/bash
# Step 2: build the images and start the stack with docker compose (compose.yaml).
#
#   bash scripts/docker/2_up.sh                 # one GPU: classifier, d3 gate, Qwen FP8, gateway, console
#   GATE=groundhog bash scripts/docker/2_up.sh  # the untouched groundhog-1 gate instead of d3
#   MODE=ci bash scripts/docker/2_up.sh         # no GPU: the stub answers for every model
#
# It writes docker/.env.stack with a random gateway key the first time (git-ignored, readable only by you) and saves
# MODE and GATE for 3_check.sh and stop.sh. Waits until every service is healthy: the first GPU start loads about
# 80 GB of weights and can take 20 to 40 minutes. Then the gateway is on http://127.0.0.1:4000 and the replay console
# on http://127.0.0.1:8080.
set -euo pipefail
# shellcheck source=scripts/docker/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
need_docker

if [ "$MODE" = gpu ]; then
  command -v nvidia-smi >/dev/null 2>&1 || die "nvidia-smi not found; the GPU stack needs an NVIDIA driver (570 or newer)"
  docker info --format '{{json .Runtimes}}' | grep -q nvidia \
    || die "Docker has no nvidia runtime; install the NVIDIA Container Toolkit (docs/containers.md)"
  missing=()
  [ -f "$WEIGHTS_DIR/detector/detector/serving_config.json" ] || missing+=(detector)
  [ -d "$WEIGHTS_DIR/hf" ] || missing+=(hf)
  [ -f "$WEIGHTS_DIR/qwen3.8-27b-fp8/config.json" ] || missing+=(qwen3.8-27b-fp8)
  if [ "$GATE" = d3 ]; then [ -f "$WEIGHTS_DIR/d3/config.json" ] || missing+=(d3)
  else [ -f "$WEIGHTS_DIR/groundhog-1/config.json" ] || missing+=(groundhog-1); fi
  [ ${#missing[@]} -eq 0 ] || die "missing in $WEIGHTS_DIR: ${missing[*]}; run scripts/docker/1_get_weights.sh first"
fi

# the gateway key: random, never printed, kept out of git and out of every image
if [ ! -s "$ENV_FILE" ]; then
  umask 077
  printf 'LITELLM_MASTER_KEY=sk-%s\n' "$(od -An -N24 -tx1 /dev/urandom | tr -d ' \n')" >"$ENV_FILE"
  log "wrote a new gateway key to docker/.env.stack"
fi
printf 'MODE=%s\nGATE=%s\n' "$MODE" "$GATE" >"$SETTINGS"
mkdir -p "$OUT_DIR"

log "building images (profiles: $COMPOSE_PROFILES, plus app)"
compose --profile app build
log "starting the stack; waiting until every service is healthy"
compose up -d --wait --wait-timeout "${WAIT_SECONDS:-3600}" \
  || { compose ps; die "a service did not become healthy; see: docker compose logs <service>"; }
compose ps
log "up: gateway http://127.0.0.1:${GATEWAY_PORT:-4000}, console http://127.0.0.1:${WEBAPP_PORT:-8080}; next: bash scripts/docker/3_check.sh"
