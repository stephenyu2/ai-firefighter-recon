#!/bin/bash
# Step 3b (optional): LoRA fine-tune of Qwen3.8-27B on the deeper look's per-frame flames check (training/qwen-probe),
# on one GPU (peak about 57 to 60 GB: one B200 or one H100 80 GB). Two stages:
#   rows   build $JOBS/qwen-probe (run.sh, train_qwen_probe.py, recon_gateway_tools.py, rows/). CPU only, about 250 MB.
#   train  run run.sh in the training image. It downloads Qwen3.8-27B at the pinned revision, scores the held-out rows
#          before and after training, merges the LoRA into the BF16 weights and writes $CKPT/qwen-probe/qwen-probe/final/
#          (55.6 GB, the folder that gets served), adapter/ and the eval JSON files.
# STAGE=rows or STAGE=train runs one stage (default: both). EXTRA_ARGS="--max-train-rows 32 --max-eval-rows 16" is a
# smoke run (use another CKPT for it). The hyperparameters are run.sh's preregistered defaults; leave them alone.
# It can run at the same time as 20_detector.sh (different GPUs), but not during 30_groundhog.sh.
# Resumable: rows are reused when stats.json exists; training is skipped when final/ exists (FORCE=1 redoes it).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
STAGE=${STAGE:-all}
JOB=$JOBS/qwen-probe
OUT=$CKPT/qwen-probe
FINAL=$OUT/qwen-probe/final

if [ "$STAGE" = all ] || [ "$STAGE" = rows ]; then
  [ -d "$RECON_DATA_ROOT/florida_celsius" ] || die "$RECON_DATA_ROOT/florida_celsius missing; run 10_data.sh first"
  mkdir -p "$JOB"
  cp "$REPO/training/qwen-probe/run.sh" "$REPO/training/qwen-probe/train_qwen_probe.py" "$JOB/"
  cp "$REPO/src/recon_gateway/tools.py" "$JOB/recon_gateway_tools.py"
  if [ "${FORCE:-0}" != 1 ] && [ -f "$JOB/rows/stats.json" ]; then
    log "rows already built in $JOB/rows"
  else
    rm -rf "$JOB/rows"
    log "building the probe rows (expect 2,024 train rows: 1,296 A and 728 B; 696 held-out rows)"
    "$VENV/bin/python" "$REPO/training/qwen-probe/prepare_rows.py" "$JOB/rows" | tee "$LOGS/qwen-probe-rows.log"
  fi
fi

if [ "$STAGE" = all ] || [ "$STAGE" = train ]; then
  [ -f "$JOB/rows/train.jsonl" ] || die "no rows in $JOB/rows; run with STAGE=rows first"
  if [ -f "$FINAL/config.json" ] && [ "${FORCE:-0}" != 1 ]; then
    log "probe LoRA already trained: $FINAL"; exit 0
  fi
  if [ -d "$OUT/qwen-probe" ]; then mv "$OUT/qwen-probe" "$OUT/qwen-probe.partial-$(date -u +%Y%m%d-%H%M%S)"; fi
  mkdir -p "$OUT"
  log "training on GPU $GPU_PROBE_TRAIN (log: $LOGS/qwen-probe-train.log)"
  if [ "$RUNNER" = local ]; then
    (cd "$JOB" && OUTPUT_DIR=$OUT CACHE_DIR=$CACHE bash run.sh) 2>&1 | tee "$LOGS/qwen-probe-train.log"
  else
    $DOCKER run --rm --gpus "device=$GPU_PROBE_TRAIN" --ipc=host --ulimit memlock=-1 \
      "${MOUNTS[@]}" -w "$JOB" \
      -e OUTPUT_DIR="$OUT" -e CACHE_DIR="$CACHE" -e EXTRA_ARGS="${EXTRA_ARGS:-}" -e HF_TOKEN \
      "$IMAGE_TRAIN" bash run.sh 2>&1 | tee "$LOGS/qwen-probe-train.log"
  fi
  [ "$(id -u)" -ne 0 ] && [ "$RUNNER" = docker ] && { sudo -n chown -R "$(id -u):$(id -g)" "$OUT" "$HF_HOME" 2>/dev/null || true; }
  [ -f "$FINAL/config.json" ] || die "no merged model at $FINAL; see $LOGS/qwen-probe-train.log"
  for f in eval_before eval_after eval_merged; do
    if [ -f "$OUT/qwen-probe/$f.json" ]; then log "$f:"; head -c 600 "$OUT/qwen-probe/$f.json"; echo; fi
  done
  log "probe LoRA done: $FINAL"
fi
