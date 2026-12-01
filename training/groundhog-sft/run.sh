#!/bin/bash
# Fine-tunes groundhog-1 on the rows from prepare_rows.py (uploaded with the job in rows/), with the recipe groundhog-1
# was trained with (Base Labs' groundhog-1-sft example): full fine-tune, FSDP, 1 epoch, learning rate 1e-6, cross-entropy
# plus a Brier calibration term, bidirectional attention in the full-attention layers, answers read from the
# option-letter logits, routers, norms and embeddings frozen, vision encoder frozen.
# The held-out rows (rows/test.jsonl: Florida plot 2 and the Sycan test groups, never trained on) are scored before the
# first step and after the last one, so the job log shows what training changed on data it did not see.
# OUTPUT_DIR (checkpoints), CACHE_DIR (model downloads) and NUM_GPUS come from the host's wrapper
# (the wrapper in deploy/training/ for the hosted job).
set -euxo pipefail
export HF_HOME=${CACHE_DIR:-$HOME/.cache}/huggingface TORCHDYNAMO_DISABLE=1 PIP_BREAK_SYSTEM_PACKAGES=1
HERE=$PWD
STACK=/tmp
pip install -q huggingface_hub==1.33.0 brotli==1.2.0
MODEL=$(python -c "from huggingface_hub import snapshot_download as d; print(d('baselabs/groundhog-1', revision='f4e4a46e0f7f14499dc1e5b080e3b50f2333ded8'))")
bash $MODEL/setup.sh $STACK
git -C $STACK/OneJev apply $HERE/fsdp_setup_memory.patch
cd $STACK/OneJev
torchrun --nproc-per-node=${NUM_GPUS:-1} -m train.sft --config train/configs/onejev_27b_full.yaml \
  --model $MODEL --train $HERE/rows/train.jsonl --media-root $HERE/rows --multimodal --lr ${LR:-1e-6} --accum-rows ${ACCUM_ROWS:-64} \
  --attention noncausal --readout slot_lm --freeze-router --freeze-norms-embeds \
  --eval heldout=$HERE/rows/test.jsonl --eval-at-start \
  --save-every 0 --runs-dir ${OUTPUT_DIR:?set OUTPUT_DIR to the checkpoint folder} --name groundhog-fire-gate
