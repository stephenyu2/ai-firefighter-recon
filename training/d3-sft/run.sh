#!/bin/bash
# LoRA fine-tune of d3 on the rows from prepare_rows.py (uploaded with the job in rows/). train_d3.py renders every row
# with the package's own runtime code, scores the held-out rows (rows/test.jsonl: Florida plot 2 and the Sycan test
# groups, never trained on) before the first step and after the last one, merges the adapters into the base weights,
# writes a full package to $OUTPUT_DIR/d3-fire-gate/final and replays the held-out rows through it with the
# unchanged d3 runtime. The job uses one GPU; with more, only the first is used.
# OUTPUT_DIR (checkpoints), CACHE_DIR (model downloads) and NUM_GPUS come from the host's wrapper
# (the wrapper in deploy/training/ for the hosted job).
set -euxo pipefail
export HF_HOME=${CACHE_DIR:-$HOME/.cache}/huggingface PIP_BREAK_SYSTEM_PACKAGES=1 TORCHDYNAMO_DISABLE=1
HERE=$PWD
# the versions the d3 deployment runs (deploy/models/d3-rtx6000/config.yaml), plus peft for the adapters
pip install -q transformers==5.17.0 torchvision==0.26.0 "accelerate>=1.10" "safetensors>=0.6" huggingface_hub==1.33.0 \
  flash-linear-attention==0.5.2 einops==0.8.2 "pillow>=10.0" peft==0.21.1
D3=$(python -c "from huggingface_hub import snapshot_download as d; print(d('vllm-sr/d3', revision='093cffbaa7be6f5dfe14252ae7e80c396c06dbd9'))")
python $HERE/train_d3.py --package $D3 --rows $HERE/rows --out ${OUTPUT_DIR:?set OUTPUT_DIR to the checkpoint folder}/d3-fire-gate \
  --lr ${LR:-1e-4} --epochs ${EPOCHS:-1} --accum ${ACCUM:-8} --lora-r ${LORA_R:-16} --lora-alpha ${LORA_ALPHA:-32} \
  --brier ${BRIER:-1.0} ${EXTRA_ARGS:-}
