#!/bin/bash
# Step 3: fine-tune groundhog-1 as the burn monitor's gate in the tiles16 view (training/groundhog-sft), on the whole
# node: 8 x 80 GB or 4 x 180 GB. Two stages:
#   rows   build the job folder $JOBS/groundhog-sft (run.sh, fsdp_setup_memory.patch, rows/ from prepare_rows.py
#          --view tiles16). CPU only, about 2 GB.
#   train  run run.sh in the training image with NUM_GPUS and ACCUM_ROWS=16. run.sh downloads groundhog-1 at the pinned
#          revision, sets up Base Labs' OneJev trainer in /tmp and writes $CKPT/groundhog/groundhog-fire-gate/final/.
# STAGE=rows or STAGE=train runs one stage (default: both). Resumable: rows are reused when stats.json says tiles16,
# and training is skipped when final/ exists (FORCE=1 redoes it; a partial run folder is moved aside first).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
STAGE=${STAGE:-all}
JOB=$JOBS/groundhog-sft
OUT=$CKPT/groundhog
FINAL=$OUT/groundhog-fire-gate/final

if [ "$STAGE" = all ] || [ "$STAGE" = rows ]; then
  for d in flame3_nadir_prepped/crop2560 flame3_cv_2560 florida_celsius; do
    [ -d "$RECON_DATA_ROOT/$d" ] || die "$RECON_DATA_ROOT/$d missing; run 10_data.sh first"
  done
  mkdir -p "$JOB"
  cp "$REPO/training/groundhog-sft/run.sh" "$REPO/training/groundhog-sft/fsdp_setup_memory.patch" "$JOB/"
  if [ "${FORCE:-0}" != 1 ] && grep -q '"view": "tiles16"' "$JOB/rows/stats.json" 2>/dev/null; then
    log "rows already built in $JOB/rows"
  else
    rm -rf "$JOB/rows"
    log "building the tiles16 rows (expect 418 train rows from 149 windows, 148 held-out rows)"
    "$VENV/bin/python" "$REPO/training/groundhog-sft/prepare_rows.py" "$JOB/rows" --view tiles16 | tee "$LOGS/groundhog-rows.log"
  fi
fi

if [ "$STAGE" = all ] || [ "$STAGE" = train ]; then
  [ -f "$JOB/rows/train.jsonl" ] || die "no rows in $JOB/rows; run with STAGE=rows first"
  if [ -n "$(ls -A "$FINAL" 2>/dev/null)" ] && [ "${FORCE:-0}" != 1 ]; then
    log "groundhog fine-tune already done: $FINAL"; exit 0
  fi
  if [ -d "$OUT/groundhog-fire-gate" ]; then
    aside=$OUT/groundhog-fire-gate.partial-$(date -u +%Y%m%d-%H%M%S)
    log "moving the earlier run folder aside to $aside"; mv "$OUT/groundhog-fire-gate" "$aside"
  fi
  mkdir -p "$OUT"
  if [ -n "$GROUNDHOG_NUM_GPUS" ]; then n=$GROUNDHOG_NUM_GPUS
  elif [ "$GROUNDHOG_TRAIN_GPUS" != all ]; then n=$(tr ',' '\n' <<<"$GROUNDHOG_TRAIN_GPUS" | grep -c .)   # one rank per listed GPU
  else n=$(nvidia-smi -L | wc -l | tr -d ' '); fi
  log "training on $n GPUs, ACCUM_ROWS=$ACCUM_ROWS (log: $LOGS/groundhog-train.log)"
  if [ "$RUNNER" = local ]; then
    (cd "$JOB" && OUTPUT_DIR=$OUT CACHE_DIR=$CACHE NUM_GPUS=$n ACCUM_ROWS=$ACCUM_ROWS bash run.sh) 2>&1 \
      | tee "$LOGS/groundhog-train.log"
  else
    gpus=all; [ "$GROUNDHOG_TRAIN_GPUS" != all ] && gpus="\"device=$GROUNDHOG_TRAIN_GPUS\""
    $DOCKER run --rm --gpus "$gpus" --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
      "${MOUNTS[@]}" -w "$JOB" \
      -e OUTPUT_DIR="$OUT" -e CACHE_DIR="$CACHE" -e NUM_GPUS="$n" -e ACCUM_ROWS="$ACCUM_ROWS" -e HF_TOKEN \
      "$IMAGE_TRAIN" bash run.sh 2>&1 | tee "$LOGS/groundhog-train.log"
  fi
  [ "$(id -u)" -ne 0 ] && [ "$RUNNER" = docker ] && { sudo -n chown -R "$(id -u):$(id -g)" "$OUT" "$HF_HOME" 2>/dev/null || true; }
  [ -d "$FINAL" ] || die "no final checkpoint at $FINAL; see $LOGS/groundhog-train.log"
  log "held-out scores before and after (reference run: accuracy 0.764 to 0.932, log loss 0.589 to 0.423):"
  grep -iE 'heldout|held-out' "$LOGS/groundhog-train.log" | tail -n 6 || true
  log "groundhog done: $FINAL"
fi
