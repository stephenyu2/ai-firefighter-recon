#!/bin/bash
# Serve groundhog-1, untouched or fine-tuned, as a System One decision model on one GPU, with the limits the tiles16
# view needs (16 images of 1280 x 1024 per request). Runs on any machine with Docker, an NVIDIA driver and the NVIDIA
# container toolkit; we tested an RTX PRO 6000 (96 GB). The BF16 weights are 52 GB, so an 80 GB card should also fit
# (untested).
#
#   serving/groundhog/serve.sh /path/to/model-folder [served-name]
#
# The model folder is a full checkpoint: the untouched model (hf download baselabs/groundhog-1 --revision
# f4e4a46e0f7f14499dc1e5b080e3b50f2333ded8 --local-dir groundhog-1) or the fine-tune's final/ folder from
# training/groundhog-sft. The gate then answers at http://HOST:${PORT}/v1/systemone; point RECON_GROUNDHOG_FT_TILES_URL
# (or the gateway route /recon/groundhog-ft-tiles) at it.
# Optional environment:
#   PORT=8000        host port
#   GPUS=all         a GPU index (for example 2) to pin the server to one GPU of a multi-GPU node
#   BIND=            host address to publish on (empty: every interface, as before; 127.0.0.1 keeps the unauthenticated
#                    server private to the machine, behind the gateway)
#   DOCKER_NAME=     container name, so the server can be stopped with docker stop
#   DOCKER=docker    the docker command, for example "sudo docker" when your user is not in the docker group
set -euo pipefail
WEIGHTS=$(cd "${1:?usage: serve.sh /path/to/model-folder [served-name]}" && pwd)
NAME=${2:-groundhog-1-ft-tiles}   # the name the gate sends (recon_gateway.deciders.ONEJEV)
PORT=${PORT:-8000}
GPUS=${GPUS:-all}
BIND=${BIND:-}
IMAGE=ghcr.io/michaelfeil/infinity_v3:nvidia-sha-f25b808   # the image every groundhog result was measured with
GPU_ARG=all; [ "$GPUS" != all ] && GPU_ARG="device=$GPUS"
NAME_ARG=(); [ -n "${DOCKER_NAME:-}" ] && NAME_ARG=(--name "$DOCKER_NAME")
# shellcheck disable=SC2086  # DOCKER is split on purpose, so "sudo docker" works
exec ${DOCKER:-docker} run --rm ${NAME_ARG[@]+"${NAME_ARG[@]}"} --gpus "$GPU_ARG" -p "${BIND:+$BIND:}$PORT":8000 \
  -e INFINITY_TORCH_INPUT_UPLOAD_MAX_BYTES=1073741824 \
  -e INFINITY_TORCH_PINNED_STAGING_MAX_BYTES=1073741824 \
  -v "$WEIGHTS":/models/groundhog:ro \
  --entrypoint /usr/local/bin/infinity_v3 "$IMAGE" \
  --model-id /models/groundhog --served-model-name "$NAME" --torch-device cuda --dtype bfloat16 \
  --max-batch-tokens 32768 --decision-protocol onejev --hostname 0.0.0.0 --port 8000 \
  --image-memory-budget-mib 8192 --payload-limit 64000000
