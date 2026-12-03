# syntax=docker/dockerfile:1
# Fire classifier (serving/fire_classifier/model.py) behind serving/http_server.py on port 8010.
#
# No weights are in this image. At run time it needs two read-only mounts:
#   /weights/detector  the DETECTOR_DIR that scripts/runbook/20_detector.sh writes (detector/ and, optionally,
#                      detector_giant/), copied with its links resolved (cp -rL)
#   /weights/hf        a Hugging Face cache (HF_HOME layout) that already holds the public base models the classifier
#                      loads by name: facebook/dinov2-base (facebook/dinov2-giant too, for detector_giant/) and
#                      openai/clip-vit-large-patch14
# The container runs offline (HF_HUB_OFFLINE=1), so a missing base model is an error at start, never a download.
#
# Build from the repo root:  docker build -f docker/classifier/Dockerfile -t recon-classifier:local .
#
# Base: torch 2.9.1 with CUDA 12.8, the torch version in scripts/runbook/00_setup.sh. CUDA 12.8 builds include
# Blackwell (RTX PRO 6000) kernels and need an NVIDIA driver from the 570 series or newer. This image ships Python 3.11.
FROM pytorch/pytorch:2.9.1-cuda12.8-cudnn9-runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# The classifier venv of scripts/runbook/00_setup.sh: torch 2.9.1, transformers 5.18.0 and peft 0.21.1 as pinned there.
# Its open ranges (accelerate, pillow, tifffile, numpy, fastapi, uvicorn) are pinned here to the versions in the
# project's client and gateway environments, except numpy and tifffile: their newest releases need Python 3.12, so
# these are the last ones that support the base image's Python 3.11. torch is listed so pip keeps the base image's
# CUDA build instead of resolving a different one; the check after the install fails the build if it changed.
RUN pip install \
        torch==2.9.1 \
        transformers==5.18.0 \
        peft==0.21.1 \
        accelerate==1.15.0 \
        huggingface_hub==1.33.0 \
        safetensors==0.8.0 \
        tokenizers==0.23.2 \
        pillow==12.3.0 \
        tifffile==2026.3.3 \
        numpy==2.4.6 \
        fastapi==0.143.0 \
        starlette==1.7.0 \
        pydantic==2.14.0 \
        uvicorn==0.54.0 \
 && python -c "import torch, sys; v = torch.__version__.split('+')[0]; c = torch.version.cuda; \
sys.exit(0 if (v, c) == ('2.9.1', '12.8') else f'torch {v} CUDA {c}, expected 2.9.1 CUDA 12.8')"

# A fixed non-root user. Model servers need no write access except their own home (PyTorch and Triton caches).
RUN useradd --create-home --uid 10001 --shell /usr/sbin/nologin recon

WORKDIR /app
# Only the two files the server runs, so nothing else under serving/ (a local weights/ folder, for example) can end
# up in the image, whatever the .dockerignore says.
COPY serving/http_server.py serving/http_server.py
COPY serving/fire_classifier/model.py serving/fire_classifier/model.py

ENV DETECTOR_DIR=/weights/detector \
    HF_HOME=/weights/hf \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    HF_MODULES_CACHE=/tmp/hf-modules

USER recon
EXPOSE 8010

# start-period covers the first start, when CUDA initializes and both base models load (minutes on a cold disk)
HEALTHCHECK --interval=15s --timeout=5s --start-period=900s --retries=4 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8010/health', timeout=4)"]

CMD ["python", "serving/http_server.py", "fire_classifier", "--host", "0.0.0.0", "--port", "8010"]
