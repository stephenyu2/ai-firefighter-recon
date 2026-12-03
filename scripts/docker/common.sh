# shellcheck shell=bash disable=SC2034  # variables used by the scripts that source this file
# Shared settings for the container step scripts (1_get_weights.sh, 2_up.sh, 3_check.sh, stop.sh). Sourced, not run.
# Override any value by exporting it first, for example:  GATE=groundhog WEIGHTS_DIR=/data/weights bash 2_up.sh
#
#   MODE         gpu (default): the real models on one NVIDIA GPU; ci: the CPU-only stub instead of every model
#   GATE         d3 (default) or groundhog: the decision-model gate (gpu mode)
#   WEIGHTS_DIR  host folder with the weights (default: weights/ in the repo, git-ignored); layout in docs/containers.md
#   RECON_DATA_ROOT  prepared FLAME 3 data for the burn monitor (default: data/ in the repo); not needed by 3_check.sh
#   OUT_DIR      where the app container writes results (default: out/ in the repo)
#   GPU_ID       which GPU the model servers share (default 0)
# 2_up.sh saves MODE and GATE in docker/.stack-settings, so 3_check.sh and stop.sh act on the stack that is up.
set -euo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
SETTINGS=$REPO/docker/.stack-settings
ENV_FILE=$REPO/docker/.env.stack

log() { printf '[%s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }
die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

# saved choices from the last 2_up.sh, unless the caller set them
if [ -f "$SETTINGS" ]; then
  saved_mode=$(sed -n 's/^MODE=//p' "$SETTINGS"); saved_gate=$(sed -n 's/^GATE=//p' "$SETTINGS")
  MODE=${MODE:-$saved_mode}; GATE=${GATE:-$saved_gate}
fi
MODE=${MODE:-gpu}
GATE=${GATE:-d3}
case $MODE in gpu|ci) ;; *) die "MODE must be gpu or ci, not $MODE" ;; esac
case $GATE in d3|groundhog) ;; *) die "GATE must be d3 or groundhog, not $GATE" ;; esac

export WEIGHTS_DIR=${WEIGHTS_DIR:-$REPO/weights}
export RECON_DATA_ROOT=${RECON_DATA_ROOT:-$REPO/data}
export OUT_DIR=${OUT_DIR:-$REPO/out}
export GPU_ID=${GPU_ID:-0}
HOST_UID=$(id -u); HOST_GID=$(id -g); export HOST_UID HOST_GID

# the gate's name in recon_gateway.deciders and the image view it was measured with
if [ "$GATE" = d3 ]; then GATE_NAME=d3; GATE_VIEW=full1280; else GATE_NAME=groundhog_self; GATE_VIEW=tiles16; fi

if [ "$MODE" = ci ]; then
  export COMPOSE_PROFILES=ci
  # every route the smoke tests use goes to the stub
  for v in UPSTREAM_QWEN UPSTREAM_QWEN_FP8 UPSTREAM_CLASSIFIER UPSTREAM_D3 UPSTREAM_GROUNDHOG UPSTREAM_GROUNDHOG_SELF; do
    export "$v=http://stub:9000"
  done
else
  export COMPOSE_PROFILES=gpu,$GATE
fi

compose() { docker compose --project-directory "$REPO" -f "$REPO/compose.yaml" "$@"; }

need_docker() {
  command -v docker >/dev/null 2>&1 || die "docker not found; install Docker Engine (docs/containers.md)"
  docker compose version >/dev/null 2>&1 || die "docker compose v2 not found; install the compose plugin"
  docker info >/dev/null 2>&1 || die "cannot reach the Docker daemon (is it running, and is your user in the docker group?)"
}
