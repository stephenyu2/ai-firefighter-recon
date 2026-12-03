#!/bin/bash
# Entry point for Baseten training jobs. Checkpoints go to the platform's checkpoint folder ($BT_CHECKPOINT_DIR), and the
# frames ship inside the job in data/rgb (deploy/assemble.py puts them there). TRAIN_ARGS limits the variants.
set -eux
export OUTPUT_DIR="$BT_CHECKPOINT_DIR"
export CACHE_DIR="$BT_PROJECT_CACHE_DIR"   # persists across jobs of a project (model downloads)
export NUM_GPUS="$BT_NUM_GPUS"
export FLAME3_RGB_DIR="$PWD/data/rgb"
exec bash ./run.sh ${TRAIN_ARGS:-}
