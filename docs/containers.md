# Running the recon stack in containers

Every component runs in its own container, orchestrated by [`compose.yaml`](../compose.yaml). The images hold code
only: weights, data and the gateway key are mounted or passed in at run time. Three scripts in
[`scripts/docker/`](../scripts/docker/) take you from an empty machine to a checked stack on one GPU.

```bash
bash scripts/docker/1_get_weights.sh   # public weights into weights/ (about 85 GB)
bash scripts/docker/2_up.sh            # build the images, start the stack, wait until healthy
bash scripts/docker/3_check.sh         # gateway routes + end-to-end smoke tests
bash scripts/docker/stop.sh            # stop everything
```

## What runs where

```mermaid
flowchart LR
    subgraph GPU["one NVIDIA GPU (96 GB)"]
        C["classifier<br/>DINOv2-B LoRA + CLIP"]
        G["gate: d3 (default)<br/>or groundhog-1"]
        Q["qwen<br/>Qwen3.8-27B FP8, vLLM"]
    end
    A["app<br/>brief CLI, burn monitor"] --> GW["gateway<br/>LiteLLM, 127.0.0.1:4000"]
    GW --> C & G & Q
    W["webapp<br/>replay console, 127.0.0.1:8080"]
```

| Service | Image | Profile | Port | Mounts (read-only unless noted) |
|---|---|---|---|---|
| `classifier` | `docker/classifier` (torch 2.9.1, CUDA 12.8) | `gpu` | 8010, internal | `weights/detector`, `weights/hf` |
| `d3` | `docker/d3` (torch 2.11.0, CUDA 12.8) | `d3` | 8030, internal | `weights/d3`, kernel cache volume (read-write) |
| `groundhog` | `ghcr.io/michaelfeil/infinity_v3:nvidia-sha-f25b808` | `groundhog` | 8000, internal | `weights/groundhog-1` |
| `qwen` | `vllm/vllm-openai:v0.31.0` | `gpu` | 8000, internal | `weights/qwen3.8-27b-fp8` |
| `gateway` | `docker/gateway` (LiteLLM 1.104.2) | always | 127.0.0.1:4000 | request-log volume (read-write) |
| `webapp` | `docker/webapp` (nginx, static files) | always | 127.0.0.1:8080 | none |
| `stub` | `docker/stub` (CPU mock of every model API) | `ci` | 127.0.0.1:9000 | none |
| `app` | `docker/app` (Python 3.12, CPU) | `app`, run on demand | none | `data/`, `out/` (read-write) |

Model servers publish no ports: the app reaches every model through the gateway, which needs its key. Every container
runs as a non-root user.

## Requirements

- Linux with an NVIDIA GPU of 96 GB (tested target: RTX PRO 6000), NVIDIA driver 570 or newer.
- Docker Engine with the compose plugin (v2.24 or newer) and the
  [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).
- About 200 GB of free disk: 85 GB of weights, about 30 GB of images, room for data.
- `MODE=ci` needs none of the GPU parts: it runs on any machine with Docker, including a laptop.

## Step 1: weights

`1_get_weights.sh` downloads the public weights at the revisions every result was measured with, using the Hugging
Face CLI inside a throwaway container (nothing to install on the host). Re-running it skips what is already there.

```
weights/
  qwen3.8-27b-fp8/   Qwen/Qwen3.8-27B-FP8 @ 017b9c7a
  d3/                vllm-sr/d3 @ 093cffba            (GATE=d3)
  groundhog-1/       baselabs/groundhog-1 @ f4e4a46e  (GATE=groundhog)
  hf/                Hugging Face cache: facebook/dinov2-base, openai/clip-vit-large-patch14
  detector/detector/ the trained fire detector (serving_config.json, adapter/, head.pt), copied from models/fire-detector
```

The fire detector is in the repo at [`models/fire-detector/`](../models/fire-detector/) (2.3 MB; I trained it on a
laptop CPU, see its README). To use another one, set `DETECTOR_DIR=<folder>` from
[`scripts/runbook/20_detector.sh`](../scripts/runbook/20_detector.sh) or `DETECTOR_REPO=<hf repo>`. Set `WEIGHTS_DIR` to keep the weights somewhere other than `weights/` in the repo.

d3 ships its own Python code (`d3_runtime.py`) and runs it at load, so read it before mounting a new revision.

## Step 2: start

`2_up.sh` checks the GPU, the NVIDIA runtime and the weights, writes a random gateway key to `docker/.env.stack`
(git-ignored, mode 600, never printed), builds the images and starts the stack. It waits until every service reports
healthy; the first start loads about 80 GB and compiles kernels, so allow 20 to 40 minutes.

Options (environment):

| Variable | Default | Meaning |
|---|---|---|
| `GATE` | `d3` | `d3` (full1280 view) or `groundhog` (untouched groundhog-1, tiles16 view) |
| `MODE` | `gpu` | `ci` swaps every model for the stub |
| `GPU_ID` | `0` | the GPU all three model servers share |
| `WEIGHTS_DIR`, `RECON_DATA_ROOT`, `OUT_DIR` | `weights/`, `data/`, `out/` in the repo | host folders |
| `QWEN_GPU_UTIL` | `0.34` | vLLM's share of GPU memory (about 33 GB: 28 GB of FP8 weights plus cache) |
| `QWEN_MAX_SEQS`, `QWEN_MAX_LEN` | `16`, `32768` | vLLM concurrency and context |

**Memory on one 96 GB card.** The gate (d3 or groundhog-1, about 52 GB in BF16) and the classifier start first; vLLM
starts after them and takes `QWEN_GPU_UTIL` of the card. Qwen3.8-27B in BF16 (about 54 GB) does not fit next to a
52 GB gate, which is why this stack serves the FP8 build (same brief accuracy in the gateway trials, 1.7x faster
decode). If vLLM reports too little free memory, lower `QWEN_GPU_UTIL` or `QWEN_MAX_LEN`. This one-card layout has not
yet been run end to end on an RTX PRO 6000; please report the memory you see (`nvidia-smi`).

## Step 3: check

`3_check.sh` runs inside the app container, against the gateway:

1. `recon check`: the gateway is up and lists its routes.
2. [`tests/test_containers_smoke.py`](../tests/test_containers_smoke.py): the gateway enforces its key; the classifier,
   the gate and the Qwen route answer in the shapes the code reads (plain reply, image log-probs, a tool call, JSON
   schema output); the brief CLI runs in agent mode; and the burn monitor processes two synthetic windows and writes an
   end-of-burn report. The frames are generated by the test, so no dataset is needed.

With `MODE=ci` the stub's answers are fixed, so the tests also check the exact outcome of each window.

## Running the pipeline

With the stack up and the FLAME 3 data prepared under `RECON_DATA_ROOT` (`scripts/runbook/10_data.sh` with
`PREP_1280=1` for the d3 view):

```bash
docker compose run --rm app monitor burn d3 --view full1280 --plots plot2     # results in out/monitor/
docker compose run --rm app monitor burn groundhog_self --view tiles16        # with GATE=groundhog
docker compose run --rm app brief --frames /data/... --tiffs /data/... --out /out/brief
```

Open http://127.0.0.1:8080 for the replay console. The gateway's request log is in the `gateway-logs` volume.

## CI

[`.github/workflows/ci.yml`](../.github/workflows/ci.yml) runs on pushes to `main` and `feature/**`, pull requests and
by hand:

- `smoke-test`: the offline pytest suite.
- `containers`: `2_up.sh` and `3_check.sh` with `MODE=ci`, once per gate. This builds and starts the gateway, console,
  app and stub images and runs the end-to-end smoke tests through the real LiteLLM gateway.
- `gpu-images`: builds the classifier and d3 images without a GPU and checks that the server code imports.

To run the CI check on a laptop without Docker: `bash scripts/docker/native_smoke.sh` (needs the client and LiteLLM
virtual environments).
