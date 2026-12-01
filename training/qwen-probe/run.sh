#!/bin/bash
# LoRA fine-tune of Qwen3.8-27B on the deeper look's per-frame flames check, from the rows of prepare_rows.py (uploaded
# with the job in rows/). train_qwen_probe.py scores the held-out rows (rows/test.jsonl: Florida plot 2 and the Sycan
# test groups, never trained on) before the first step and after the last one, merges the adapters into the BF16
# weights, writes a full model directory in the Hub layout to $OUTPUT_DIR/qwen-probe/final, and scores the held-out
# rows again on that merged copy. The job uses one GPU.
# OUTPUT_DIR (checkpoints), CACHE_DIR (model downloads) and NUM_GPUS come from the host's wrapper
# (the wrapper in deploy/training/ for the hosted job).
set -euxo pipefail
export HF_HOME=${CACHE_DIR:-$HOME/.cache}/huggingface PIP_BREAK_SYSTEM_PACKAGES=1 TORCHDYNAMO_DISABLE=1
HERE=$PWD
# transformers 5.17.0: the newest release vLLM 0.31.0 accepts (requirements/common.txt: >=5.10.4,<5.18.0), with
# Qwen3_5ForConditionalGeneration; the d3 job trained the same architecture on it. flash-linear-attention gives the
# Gated DeltaNet layers their fast kernels. requests is for recon_gateway_tools.py (score_options).
pip install -q transformers==5.17.0 torchvision==0.26.0 "accelerate>=1.10" "safetensors>=0.6" huggingface_hub==1.33.0 \
  flash-linear-attention==0.5.2 einops==0.8.2 "pillow>=10.0" peft==0.21.1 requests==2.32.5
# the weights the bf16 vLLM deployment serves (deploy/models/llm-qwen38-27b-bf16), same revision
MODEL=$(python -c "from huggingface_hub import snapshot_download as d; print(d('Qwen/Qwen3.8-27B', revision='1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0'))")
python $HERE/train_qwen_probe.py --model $MODEL --rows $HERE/rows --out ${OUTPUT_DIR:?set OUTPUT_DIR to the checkpoint folder}/qwen-probe \
  --lr ${LR:-2e-5} --epochs ${EPOCHS:-1} --rows-per-step ${ROWS_PER_STEP:-16} --warmup ${WARMUP:-0.03} \
  --lora-r ${LORA_R:-16} --lora-alpha ${LORA_ALPHA:-32} --lora-dropout ${LORA_DROPOUT:-0.05} ${EXTRA_ARGS:-}
