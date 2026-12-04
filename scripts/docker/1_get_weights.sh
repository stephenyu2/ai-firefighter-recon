#!/bin/bash
# Step 1: put the weights the GPU stack mounts into WEIGHTS_DIR. Public Hugging Face weights only, at the revisions
# the results were measured with; nothing goes into an image. Downloads run in a throwaway python container, so the
# host needs only Docker. Re-running skips what is already there.
#
#   bash scripts/docker/1_get_weights.sh            # GATE=d3 (default) or GATE=groundhog
#
# What it fetches (about 85 GB for d3, 85 GB for groundhog):
#   qwen3.8-27b-fp8/  Qwen/Qwen3.8-27B-FP8 (the deeper look and the reports)
#   d3/               vllm-sr/d3 with its runtime code (GATE=d3)
#   groundhog-1/      baselabs/groundhog-1 (GATE=groundhog)
#   hf/               Hugging Face cache with the classifier's base models: facebook/dinov2-base, openai/clip-vit-large-patch14
#   detector/         the fire classifier's trained DINOv2-B LoRA: models/fire-detector in this repo (2.3 MB, trained
#                     on a laptop CPU), unless DETECTOR_DIR (a folder from scripts/runbook/20_detector.sh) or
#                     DETECTOR_REPO (a Hugging Face repo) points at another one.
# HF_TOKEN is passed through when set (none of these repos needs one). MODE=ci needs no weights and exits at once.
set -euo pipefail
# shellcheck source=scripts/docker/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
[ "$MODE" = ci ] && { log "MODE=ci uses the stub; no weights needed"; exit 0; }
need_docker

QWEN_REPO=Qwen/Qwen3.8-27B-FP8;  QWEN_REV=017b9c7af6b5689d5dd426a76e0bc077eb5ca20a
D3_REPO=vllm-sr/d3;              D3_REV=093cffbaa7be6f5dfe14252ae7e80c396c06dbd9
GROUNDHOG_REPO=baselabs/groundhog-1; GROUNDHOG_REV=f4e4a46e0f7f14499dc1e5b080e3b50f2333ded8
HF_HUB_VERSION=1.33.0
IMAGE=python:3.12.12-slim-bookworm

mkdir -p "$WEIGHTS_DIR"/{hf,detector}
W=$(cd "$WEIGHTS_DIR" && pwd)

# hf ARGS...: the Hugging Face CLI in a container, as your uid, with WEIGHTS_DIR at /w and HF_HOME at /w/hf
hf() {
  docker run --rm --user "$HOST_UID:$HOST_GID" -e HOME=/tmp -e HF_HOME=/w/hf -e HF_HUB_DISABLE_TELEMETRY=1 \
    ${HF_TOKEN:+-e HF_TOKEN} -v "$W:/w" "$IMAGE" \
    sh -c 'pip install -q --no-cache-dir --disable-pip-version-check --target /tmp/py "huggingface_hub=='"$HF_HUB_VERSION"'" \
           && PYTHONPATH=/tmp/py exec python -m huggingface_hub.cli.hf "$@"' hf "$@"
}

# folder REPO REV DIR: a plain folder copy at a fixed revision (skipped when DIR/.revision already says REV)
folder() {
  local repo=$1 rev=$2 dir=$3
  if [ "$(cat "$W/$dir/.revision" 2>/dev/null)" = "$rev" ]; then log "$dir: $repo@${rev:0:8} already here"; return; fi
  log "$dir: downloading $repo@${rev:0:8}"
  hf download "$repo" --revision "$rev" --local-dir "/w/$dir"
  echo "$rev" >"$W/$dir/.revision"
}

folder "$QWEN_REPO" "$QWEN_REV" qwen3.8-27b-fp8
if [ "$GATE" = d3 ]; then
  folder "$D3_REPO" "$D3_REV" d3
  log "d3 runs its own code (d3_runtime.py) at load; read it in $W/d3 before you trust a new revision"
else
  folder "$GROUNDHOG_REPO" "$GROUNDHOG_REV" groundhog-1
fi

log "hf/: classifier base models"
hf download facebook/dinov2-base >/dev/null
hf download openai/clip-vit-large-patch14 >/dev/null

# ---- the trained detector ----
if [ -f "$W/detector/detector/serving_config.json" ]; then
  log "detector/: already here"
elif [ -n "${DETECTOR_DIR:-}" ] && [ -f "$DETECTOR_DIR/detector/serving_config.json" ]; then
  log "detector/: copying from $DETECTOR_DIR (links resolved)"
  cp -rL "$DETECTOR_DIR/." "$W/detector/"
elif [ -n "${DETECTOR_REPO:-}" ]; then
  log "detector/: downloading $DETECTOR_REPO"
  hf download "$DETECTOR_REPO" ${DETECTOR_REV:+--revision "$DETECTOR_REV"} --local-dir /w/detector/detector
elif [ -f "$REPO/models/fire-detector/serving_config.json" ]; then
  log "detector/: copying models/fire-detector from the repo"
  mkdir -p "$W/detector/detector"
  cp -r "$REPO/models/fire-detector/adapter" "$REPO/models/fire-detector/head.pt" \
        "$REPO/models/fire-detector/serving_config.json" "$W/detector/detector/"
else
  die "no trained detector: models/fire-detector is missing; set DETECTOR_DIR (scripts/runbook/20_detector.sh output)
       or DETECTOR_REPO (a Hugging Face repo), then run this again. Everything else is in $W."
fi
if [ -f "$W/detector/detector_giant/serving_config.json" ]; then
  log "hf/: facebook/dinov2-giant for detector_giant/"
  hf download facebook/dinov2-giant >/dev/null
fi

log "weights ready in $W; next: bash scripts/docker/2_up.sh"
