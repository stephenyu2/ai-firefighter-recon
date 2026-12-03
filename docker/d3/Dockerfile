# syntax=docker/dockerfile:1
# d3 decision model (serving/d3/model.py) behind serving/http_server.py on port 8030.
#
# No weights and no d3 code are in this image. serving/d3/model.py imports d3_runtime from the model package itself,
# so the package is mounted read-only at /weights/d3 (D3_PATH): a local copy of the public Hugging Face repository
# vllm-sr/d3 at revision 093cffbaa7be6f5dfe14252ae7e80c396c06dbd9 (the weights plus d3_runtime.py, d3_fast.py,
# d3_kernels.py and the tokenizer files), or a d3 package you trained yourself. The runtime loads it with
# local_files_only=True, so nothing is downloaded at start. Read the package's code before you mount a new revision:
# it runs at load.
#
# Build from the repo root:  docker build -f docker/d3/Dockerfile -t recon-d3:local .
#
# Base: torch 2.11.0 with CUDA 12.8, the torch version the d3 deployments and training/d3-sft ran with. This image
# ships Python 3.12 and gcc, which Triton needs to build the linear-attention kernels at start. Needs an NVIDIA driver
# from the 570 series or newer.
FROM pytorch/pytorch:2.11.0-cuda12.8-cudnn9-runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# The d3 runtime's requirements as pinned in deploy/models/d3-rtx6000/config.yaml and training/d3-sft/run.sh (torch
# 2.11.0, torchvision 0.26.0, transformers 5.17.0, flash-linear-attention 0.5.2, einops 0.8.2, huggingface_hub
# 1.33.0); the open ranges there (accelerate, safetensors, pillow) are pinned to the versions in the project's client
# environment, and fastapi and uvicorn to the gateway environment's. opencv is left out: the package needs it only
# for video, which serving/d3/model.py refuses. The base image's Python is the system one, so pip needs
# PIP_BREAK_SYSTEM_PACKAGES for this install (as in training/d3-sft/run.sh).
RUN PIP_BREAK_SYSTEM_PACKAGES=1 pip install \
        torch==2.11.0 \
        torchvision==0.26.0 \
        transformers==5.17.0 \
        accelerate==1.15.0 \
        safetensors==0.8.0 \
        huggingface_hub==1.33.0 \
        tokenizers==0.23.2 \
        flash-linear-attention==0.5.2 \
        fla-core==0.5.2 \
        einops==0.8.2 \
        pillow==12.3.0 \
        numpy==2.5.3 \
        fastapi==0.143.0 \
        starlette==1.7.0 \
        pydantic==2.14.0 \
        uvicorn==0.54.0 \
 && python -c "import torch, torchvision, sys; v = torch.__version__.split('+')[0]; c = torch.version.cuda; \
sys.exit(0 if (v, c) == ('2.11.0', '12.8') else f'torch {v} CUDA {c}, expected 2.11.0 CUDA 12.8')" \
 && python -c "import fla, einops, transformers; assert transformers.__version__ == '5.17.0', transformers.__version__"

# A fixed non-root user (uid 1000 is taken by the base image's ubuntu user). Its home keeps the Triton kernel cache;
# mount a volume at /home/recon/.triton to keep compiled kernels between restarts.
RUN useradd --create-home --uid 10001 --shell /usr/sbin/nologin recon \
 && mkdir -p /home/recon/.triton \
 && chown recon:recon /home/recon/.triton

WORKDIR /app
COPY serving/http_server.py serving/http_server.py
COPY serving/d3/model.py serving/d3/model.py

# D3_BATCH_SIZE: questions per forward pass. The cascade asks two questions per request, so 2 runs every request
# exactly as a larger value would, and keeps the start-up warm-up small enough to share one GPU.
ENV D3_PATH=/weights/d3 \
    D3_BATCH_SIZE=2 \
    D3_MAX_IMAGES=16 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    HF_HOME=/tmp/hf \
    HF_MODULES_CACHE=/tmp/hf-modules

USER recon
EXPOSE 8030

# start-period covers loading 52 GB of weights, the package's file check and the kernel warm-up
HEALTHCHECK --interval=15s --timeout=5s --start-period=1800s --retries=4 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8030/health', timeout=4)"]

CMD ["python", "serving/http_server.py", "d3", "--host", "0.0.0.0", "--port", "8030"]
