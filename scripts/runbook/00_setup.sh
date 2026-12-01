#!/bin/bash
# Step 0: machine setup on a fresh Ubuntu 22.04 or 24.04 GPU VM.
#   - checks the NVIDIA driver (GPU cloud images ship one; this script does not install drivers)
#   - installs curl, unzip, git, openssl and a Python 3.11/3.12 venv package
#   - installs Docker and the NVIDIA container toolkit if missing, and checks a container can see the GPUs
#   - creates the three Python environments: client ($VENV), classifier ($VENV_CLASSIFIER), gateway ($VENV_LITELLM)
#   - checks free disk space under WORK
# SETUP_SYSTEM=0 skips the apt and Docker parts (inside a container or a Kubernetes pod, where the cluster provides them).
# Safe to run again: every part checks before it changes anything.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

SUDO=""; [ "$(id -u)" -ne 0 ] && SUDO=sudo

if [ "${SETUP_SYSTEM:-1}" = 1 ]; then
  # ---- driver ----
  if ! command -v nvidia-smi >/dev/null || ! nvidia-smi >/dev/null 2>&1; then
    die "no working NVIDIA driver. Use your provider's GPU image (drivers preinstalled), or install one
       (for example: sudo apt-get install -y ubuntu-drivers-common && sudo ubuntu-drivers install --gpgpu) and reboot."
  fi
  nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv

  # ---- base packages ----
  log "installing base packages"
  $SUDO apt-get update -qq
  $SUDO apt-get install -y -qq curl unzip git ca-certificates gnupg openssl jq >/dev/null
  if [ -z "$PYTHON" ] && ! command -v python3.12 >/dev/null && ! command -v python3.11 >/dev/null; then
    $SUDO apt-get install -y -qq python3.12 python3.12-venv >/dev/null 2>&1 \
      || $SUDO apt-get install -y -qq python3.11 python3.11-venv >/dev/null 2>&1 \
      || die "could not install Python 3.11 or 3.12; install one and set PYTHON=/path/to/python3.x"
  fi
  for v in 3.12 3.11; do   # Ubuntu splits venv support into its own package
    command -v "python$v" >/dev/null && { $SUDO apt-get install -y -qq "python$v-venv" >/dev/null 2>&1 || true; }
  done

  # ---- Docker ----
  if ! command -v docker >/dev/null; then
    log "installing Docker"
    $SUDO apt-get install -y -qq docker.io >/dev/null
    $SUDO systemctl enable --now docker
  fi
  if [ -n "$SUDO" ] && ! id -nG | grep -qw docker; then
    $SUDO usermod -aG docker "$USER"
    log "added $USER to the docker group; log out and in again before step 2 (until then: DOCKER=\"sudo --preserve-env=HF_TOKEN docker\")"
  fi

  # ---- NVIDIA container toolkit ----
  if ! command -v nvidia-ctk >/dev/null; then
    log "installing the NVIDIA container toolkit"
    curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
      | $SUDO gpg --batch --yes --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
    curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
      | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
      | $SUDO tee /etc/apt/sources.list.d/nvidia-container-toolkit.list >/dev/null
    $SUDO apt-get update -qq
    $SUDO apt-get install -y -qq nvidia-container-toolkit >/dev/null
    $SUDO nvidia-ctk runtime configure --runtime=docker
    $SUDO systemctl restart docker
  fi
  log "checking that a container sees the GPUs"
  $SUDO docker run --rm --gpus all ubuntu:24.04 nvidia-smi -L \
    || die "containers cannot see the GPUs; check the NVIDIA container toolkit (nvidia-ctk runtime configure --runtime=docker)"
fi

# ---- Python ----
if [ -z "$PYTHON" ]; then
  PYTHON=$(command -v python3.12 || command -v python3.11 || true)
fi
[ -n "$PYTHON" ] || die "Python 3.11 or 3.12 not found; set PYTHON=/path/to/python3.x"
log "using $("$PYTHON" --version) at $PYTHON"

make_venv() {  # make_venv DIR MARKER PACKAGES...
  local dir=$1 marker=$2; shift 2
  if marked "$marker"; then log "$dir already set up"; return; fi
  [ -x "$dir/bin/python" ] || "$PYTHON" -m venv "$dir"
  PIP_CACHE_DIR=$CACHE/pip "$dir/bin/pip" install -q --upgrade pip
  PIP_CACHE_DIR=$CACHE/pip "$dir/bin/pip" install -q "$@"
  mark "$marker"
  log "$dir ready"
}
# client: the repo's requirements (data prep, row building, evaluation) plus the hf CLI
make_venv "$VENV" venv-client -r "$REPO/requirements.txt" "huggingface_hub[cli]==$HF_HUB_VERSION"
# fire classifier: the versions the classifier was tested with
make_venv "$VENV_CLASSIFIER" venv-classifier torch==2.9.1 transformers==5.18.0 peft==0.21.1 "accelerate>=1.0" \
  "pillow>=10.0" "tifffile>=2024.1" "numpy>=1.26" fastapi uvicorn
# LiteLLM gateway
make_venv "$VENV_LITELLM" venv-litellm "litellm[proxy]==$LITELLM_VERSION" pyyaml

# ---- disk ----
free_gb=$(df -BG --output=avail "$WORK" | tail -1 | tr -dc 0-9)
log "free space under $WORK: ${free_gb} GB"
[ "$free_gb" -ge 600 ] || log "WARNING: less than 600 GB free under WORK; see the disk table in docs/runbook.md"
if command -v docker >/dev/null; then
  docker_root=$($SUDO docker info --format '{{.DockerRootDir}}' 2>/dev/null || echo /var/lib/docker)
  log "Docker keeps images in $docker_root; the four images need several tens of GB, so move Docker's data-root to the big disk if that one is small"
fi
log "setup done"
