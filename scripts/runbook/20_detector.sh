#!/bin/bash
# Step 2: train the DINOv2 fire detector (training/flame3-lora) on one GPU, then link the checkpoints into
# DETECTOR_DIR the way the fire classifier server expects (detector/ and, optionally, detector_giant/).
# Each variant in DETECTOR_VARIANTS runs purged CV, the day holdout and its final checkpoint, so the final's recall-98
# threshold comes from this run's own CV scores. Outputs: $CKPT/detector/<variant>/{results/,final_<variant>/}.
# SMOKE=1: a 120-frame, 1-epoch check into $CKPT/detector-smoke (a few minutes; nothing is linked).
# Reads only $RECON_DATA_ROOT/flame3_cv and the committed training/flame3-lora/index.csv, so it can run as soon as
# 10_data.sh has unzipped the CV subset, and next to 35_qwen_probe.sh (another GPU).
# Resumable: a variant whose final checkpoint exists is skipped (FORCE=1 retrains it).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
[ -d "$RECON_DATA_ROOT/flame3_cv/FLAME 3 CV Dataset (Sycan Marsh)" ] || die "flame3_cv missing; run 10_data.sh first"

SMOKE=${SMOKE:-0}
OUT_ROOT=$CKPT/detector; [ "$SMOKE" = 1 ] && OUT_ROOT=$CKPT/detector-smoke
mkdir -p "$OUT_ROOT"

train_variant() {
  local v=$1 out=$OUT_ROOT/$1
  if [ -f "$out/final_$v/head.pt" ] && [ "${FORCE:-0}" != 1 ] && [ "$SMOKE" != 1 ]; then
    log "$v: final checkpoint already there, skipping"; return
  fi
  rm -rf "$out"; mkdir -p "$out"
  log "$v: training (log: $LOGS/detector-$v.log)"
  if [ "$RUNNER" = local ]; then
    (cd "$REPO/training/flame3-lora" && OUTPUT_DIR=$out SMOKE=$SMOKE bash run.sh "$v") 2>&1 | tee "$LOGS/detector-$v.log"
  else
    $DOCKER run --rm --gpus "device=$GPU_DETECTOR_TRAIN" --ipc=host \
      -v "$REPO":/repo:ro "${MOUNTS[@]}" -w /repo/training/flame3-lora \
      -e RECON_DATA_ROOT="$RECON_DATA_ROOT" -e OUTPUT_DIR="$out" -e SMOKE="$SMOKE" -e HF_HOME="$HF_HOME" -e HF_TOKEN \
      "$IMAGE_DETECTOR" bash run.sh "$v" 2>&1 | tee "$LOGS/detector-$v.log"
  fi
  # train_cv.py records a failure as a FAILED row and still prints ALL DONE, so check the summary
  if grep -q ',FAILED,' "$out/results/summary.csv" 2>/dev/null; then die "$v failed; see $out/results/summary.csv"; fi
  [ "$SMOKE" = 1 ] || [ -f "$out/final_$v/head.pt" ] || die "$v wrote no final checkpoint; see $LOGS/detector-$v.log"
}

for v in $DETECTOR_VARIANTS; do train_variant "$v"; done
[ "$(id -u)" -ne 0 ] && [ "$RUNNER" = docker ] && { sudo -n chown -R "$(id -u):$(id -g)" "$OUT_ROOT" "$HF_HOME" 2>/dev/null || true; }
[ "$SMOKE" = 1 ] && { log "smoke run done: $OUT_ROOT"; exit 0; }

# ---- the classifier's DETECTOR_DIR ----
mkdir -p "$DETECTOR_DIR"
[ -f "$CKPT/detector/dinov2b_lora_strongaug/final_dinov2b_lora_strongaug/head.pt" ] \
  || die "dinov2b_lora_strongaug has no final checkpoint; the classifier needs it (keep it in DETECTOR_VARIANTS)"
ln -sfn "$CKPT/detector/dinov2b_lora_strongaug/final_dinov2b_lora_strongaug" "$DETECTOR_DIR/detector"
if [ -f "$CKPT/detector/dinov2g_qlora/final_dinov2g_qlora/head.pt" ]; then
  ln -sfn "$CKPT/detector/dinov2g_qlora/final_dinov2g_qlora" "$DETECTOR_DIR/detector_giant"
fi
for v in $DETECTOR_VARIANTS; do
  log "$v summary:"; cut -d, -f1-12 "$CKPT/detector/$v/results/summary.csv" | column -s, -t || true
done
log "detector done; DETECTOR_DIR=$DETECTOR_DIR"
