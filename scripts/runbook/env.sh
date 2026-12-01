# shellcheck shell=bash disable=SC2034
# Shared settings for the runbook scripts (docs/runbook.md). Every numbered script sources this file.
# Override any value by exporting it before running a script, for example:
#   WORK=/data/recon GPU_GROUNDHOG=3 bash scripts/runbook/40_serve.sh
# Nothing secret belongs here. HF_TOKEN (and KAGGLE_USERNAME/KAGGLE_KEY, if used) come from the environment only.

RUNBOOK_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=${REPO:-$(cd "$RUNBOOK_DIR/../.." && pwd)}

# ---- folders: one large disk (600 GB or more free), mounted at WORK ----
WORK=${WORK:-/mnt/work}
export RECON_DATA_ROOT=${RECON_DATA_ROOT:-$WORK/data}   # datasets and their prepared copies (must be absolute)
CKPT=${CKPT:-$WORK/ckpt}             # training outputs
CACHE=${CACHE:-$WORK/cache}          # Hugging Face and pip caches
# always under CACHE (an HF_HOME already set in your shell is ignored): the training run.sh files use
# $CACHE/huggingface, so serving reads the same copy of the base weights instead of downloading them again
export HF_HOME=$CACHE/huggingface
MODELS=${MODELS:-$WORK/models}       # local copies of base models served as plain folders
JOBS=${JOBS:-$WORK/jobs}             # training job folders (run.sh, rows/)
LOGS=${LOGS:-$WORK/logs}
STATE=${STATE:-$WORK/state}          # pid files and step markers
DETECTOR_DIR=${DETECTOR_DIR:-$WORK/detector}   # the classifier's DETECTOR_DIR (links to the detector checkpoints)

# ---- Python environments (created by 00_setup.sh) ----
PYTHON=${PYTHON:-}                   # python3.11 or python3.12; found automatically when empty
VENV=${VENV:-$WORK/venv}                         # client: data prep, row building, evaluation, hf CLI
VENV_CLASSIFIER=${VENV_CLASSIFIER:-$WORK/venv-classifier}
VENV_LITELLM=${VENV_LITELLM:-$WORK/venv-litellm}

# ---- how containers run ----
DOCKER=${DOCKER:-docker}             # until you log in again after 00_setup.sh: "sudo --preserve-env=HF_TOKEN docker"
export DOCKER                        # serving/groundhog/serve.sh reads it too
RUNNER=${RUNNER:-docker}             # docker: training runs in a container; local: already inside the training image
                                     # (a Kubernetes Job, see docs/runbook.md)
IMAGE_DETECTOR=${IMAGE_DETECTOR:-pytorch/pytorch:2.7.0-cuda12.8-cudnn9-runtime}
IMAGE_TRAIN=${IMAGE_TRAIN:-pytorch/pytorch:2.11.0-cuda12.8-cudnn9-devel}
IMAGE_VLLM=${IMAGE_VLLM:-vllm/vllm-openai:v0.31.0}

# containers see WORK, the data and the Hugging Face cache at the same paths as the host
MOUNTS=(-v "$WORK:$WORK" -v "$RECON_DATA_ROOT:$RECON_DATA_ROOT" -v "$HF_HOME:$HF_HOME")

# ---- GPUs: one index per server; the defaults suit 8 x H100 80 GB and 4 x B200 alike ----
GPU_DETECTOR_TRAIN=${GPU_DETECTOR_TRAIN:-0}   # 20_detector.sh, one GPU
GPU_PROBE_TRAIN=${GPU_PROBE_TRAIN:-1}         # 35_qwen_probe.sh, one GPU (can run next to 20_detector.sh)
GROUNDHOG_TRAIN_GPUS=${GROUNDHOG_TRAIN_GPUS:-all}   # 30_groundhog.sh takes the whole node
GPU_CLASSIFIER=${GPU_CLASSIFIER:-0}
GPU_QWEN=${GPU_QWEN:-1}               # vLLM takes 90% of this GPU: put nothing else on it
GPU_GROUNDHOG=${GPU_GROUNDHOG:-2}
GPU_QWEN_PROBE=${GPU_QWEN_PROBE:-3}   # optional probe-LoRA server
GPU_GROUNDHOG_SELF=${GPU_GROUNDHOG_SELF:-4}   # optional untouched groundhog-1 (on 4 x B200 use 0, next to the classifier)

# ---- ports: these match gateway/litellm/config.example.yaml; 40_serve.sh rewrites a fresh config.yaml if you change them ----
PORT_QWEN=${PORT_QWEN:-8001}
PORT_QWEN_PROBE=${PORT_QWEN_PROBE:-8006}
PORT_CLASSIFIER=${PORT_CLASSIFIER:-8010}
PORT_GROUNDHOG=${PORT_GROUNDHOG:-8020}
PORT_GROUNDHOG_SELF=${PORT_GROUNDHOG_SELF:-8021}
PORT_GATEWAY=4000                     # fixed by gateway/litellm/run_proxy.sh

# ---- public data (FLAME 3 mirrors on Kaggle; anonymous download) ----
KAGGLE_CV=brycehopkins/flame-3-computer-vision-subset-sycan-marsh
KAGGLE_NADIR=brycehopkins/flame-3-nadir-thermal-plot-subset
KAGGLE_URL=https://www.kaggle.com/api/v1/datasets/download

# ---- model revisions, pinned as in the repo ----
QWEN_REPO=Qwen/Qwen3.8-27B
QWEN_REV=1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0          # training/qwen-probe/run.sh, serving/README.md
GROUNDHOG_REPO=baselabs/groundhog-1
GROUNDHOG_REV=f4e4a46e0f7f14499dc1e5b080e3b50f2333ded8     # training/groundhog-sft/run.sh, serving/groundhog/serve.sh
LITELLM_VERSION=${LITELLM_VERSION:-1.104.2}
HF_HUB_VERSION=1.33.0                                      # as in the training run.sh files

# ---- training settings ----
DETECTOR_VARIANTS=${DETECTOR_VARIANTS:-"dinov2b_lora_strongaug dinov2g_qlora"}   # dinov2b_lora_strongaug is required
GROUNDHOG_NUM_GPUS=${GROUNDHOG_NUM_GPUS:-}   # empty: the GPUs in GROUNDHOG_TRAIN_GPUS (every GPU on the node for all)
ACCUM_ROWS=${ACCUM_ROWS:-16}                 # rows per step of the tiles16 run (27 steps)

# ---- helpers ----
log() { printf '[%s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }
die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
mark() { mkdir -p "$STATE"; touch "$STATE/$1.done"; }
# a step is redone when FORCE=1 (every marked step of the script) or when FORCE_STEPS names it, for example
# FORCE_STEPS="prep-hires-2560 prep-florida" (the names are the files in $STATE without .done)
forced() { [ "${FORCE:-0}" = 1 ] || [[ " ${FORCE_STEPS:-} " == *" $1 "* ]]; }
marked() { [ -f "$STATE/$1.done" ] && ! forced "$1"; }
need() { command -v "$1" >/dev/null 2>&1 || die "$1 not found; run scripts/runbook/00_setup.sh first"; }
# count DIR [NAME-PATTERN]: number of files under DIR (0 when DIR is missing)
count() {
  if [ -n "${2:-}" ]; then find "$1/" -type f -name "$2" 2>/dev/null; else find "$1/" -type f 2>/dev/null; fi | wc -l | tr -d ' '
}

# alive WHAT...: true when any of them runs (a container name, or pid:FILE for a process whose pid is in FILE)
alive() {
  local w
  for w in "$@"; do
    case $w in
      pid:*) kill -0 "$(cat "${w#pid:}" 2>/dev/null)" 2>/dev/null && return 0 ;;
      *) [ -n "$($DOCKER ps -q -f "name=^$w\$" 2>/dev/null)" ] && return 0 ;;
    esac
  done
  return 1
}

# wait_for URL SECONDS NAME [WHAT...]: polls until the URL answers 2xx, or fails after SECONDS. With WHAT (see alive),
# it fails as soon as none of them runs any more, instead of waiting out SECONDS for a server that already stopped.
wait_for() {
  local url=$1 limit=$2 name=$3 t=0; shift 3
  log "waiting for $name at $url (up to ${limit}s)"
  until curl -sf -o /dev/null --max-time 5 "$url"; do
    if [ $# -gt 0 ] && ! alive "$@"; then die "$name stopped before it answered; see $LOGS and docker logs"; fi
    t=$((t + 10)); [ "$t" -ge "$limit" ] && die "$name did not come up in ${limit}s; see $LOGS"
    sleep 10
  done
  log "$name is up"
}

mkdir -p "$WORK" "$RECON_DATA_ROOT" "$CKPT" "$CACHE" "$HF_HOME" "$MODELS" "$JOBS" "$LOGS" "$STATE" 2>/dev/null \
  || die "cannot create folders under WORK=$WORK; create it (sudo mkdir -p $WORK && sudo chown \$USER $WORK) or set WORK"
