# Runbook: reproduce the results on your own GPUs

This runbook rebuilds the burn-monitor results of this repo from public inputs on one GPU node you rent yourself,
from any provider (for example Nebius or CoreWeave). It covers the data, training the fire detector and the
groundhog-1 gate, serving every model behind the LiteLLM gateway, the evaluation, and publishing the new weights to
Hugging Face.

It is for anyone who wants their own copy of the weights and numbers: a grader checking the results, a teammate
retraining after a change, or someone continuing the project. You need a shell on a Linux GPU machine and about a
working day. Nothing is specific to one cloud. The scripts use Docker, public container images, the public FLAME 3
data and public model weights, and every large download happens on the GPU machine itself, so nothing large passes
through your laptop.

The scripts are in [`scripts/runbook/`](../scripts/runbook/). Each one is numbered, can be run again after a failure
(it skips the work that is already done) and reads its settings from
[`scripts/runbook/env.sh`](../scripts/runbook/env.sh).

## What you need

**One node** with either

- 8 x H100 80 GB, or
- 4 x B200 (180 GB each).

The groundhog-1 fine-tune is a full fine-tune of a 26B model and needs the whole node: about 416 GB of weights,
gradients and optimizer state, so 8 GPUs of 80 GB or 4 of 180 GB. Every other step uses one GPU.

**Operating system:** Ubuntu 22.04 or 24.04 with an NVIDIA driver. Pick your provider's GPU image, which ships the
driver; `00_setup.sh` adds Docker, the NVIDIA container toolkit and Python. On Kubernetes, see
[Running on Kubernetes](#running-on-kubernetes).

**Disk:** one large volume, mounted at `WORK` (default `/mnt/work`), with 600 GB or more free. Docker keeps its
images on the root disk unless you move its data-root.

| What | Where | Size |
|---|---|---|
| FLAME 3 zips (deleted after unzipping unless `KEEP_ZIPS=1`) | `data/` | 41.7 GB |
| FLAME 3 unzipped (CV subset 7.5 GB, NADIR subset 32 GB) | `data/` | 39.5 GB |
| Prepared copies (crops, 2560 copies, Celsius TIFFs, sequences) | `data/` | 5.9 GB |
| groundhog-1 base weights | `cache/huggingface` | about 52 GB |
| groundhog fine-tune `final/` and its rows | `ckpt/groundhog`, `jobs/` | about 55 GB |
| Qwen3.8-27B base weights (shared by training and serving) | `cache/huggingface` | 55.6 GB |
| Qwen probe LoRA, merged (optional) | `ckpt/qwen-probe` | 56 GB |
| groundhog-1 as a plain folder, for `SERVE_GROUNDHOG_SELF=1` (optional) | `models/groundhog-1` | about 52 GB |
| DINOv2 base, DINOv2 giant, CLIP, detector checkpoints | `cache/huggingface`, `ckpt/detector` | under 10 GB |
| Container images (PyTorch x 2, vLLM, Infinity) | Docker data-root | several tens of GB |

The data peaks at about 87 GB while both zips are on disk and settles at about 46 GB. With every optional step the
volume holds roughly 330 GB; 600 GB leaves room for a second training run and for a partial run moved aside. The
scripts always keep the Hugging Face cache in `$WORK/cache/huggingface`, even when `HF_HOME` is set in your shell, so
training and serving share one copy of each base model.

**Accounts:** none are needed to download. The FLAME 3 mirrors on Kaggle download without a login. A Hugging Face
token (`HF_TOKEN`) is needed only to publish your weights, and helps if Hugging Face rate-limits anonymous downloads
or if a base model asks you to accept its terms. Steps 1 to 5 pass `HF_TOKEN` into training containers that run
third-party setup code (groundhog-1's `setup.sh` installs packages from GitHub), so for those steps use a read-only
token or none, and give the write token only to `60_publish_hf.sh` (see step 6).

## The steps

Clone the repo on the node and run the scripts in order. The branch you clone must contain this runbook and
`scripts/runbook/`, which are published together with this work; to use another branch or a fork, change
`-b feature/burn-monitor` or the URL (for example `git clone -b your-branch https://github.com/your-user/ai-firefighter-recon`).

```bash
git clone -b feature/burn-monitor https://github.com/stephenyu2/ai-firefighter-recon
cd ai-firefighter-recon
export WORK=/mnt/work                      # your large volume
bash scripts/runbook/00_setup.sh           # then log out and in once, so docker works without sudo
bash scripts/runbook/10_data.sh
bash scripts/runbook/20_detector.sh
bash scripts/runbook/30_groundhog.sh
bash scripts/runbook/35_qwen_probe.sh      # optional
bash scripts/runbook/40_serve.sh           # SERVE_QWEN_PROBE=1 to also serve the probe LoRA
bash scripts/runbook/50_eval.sh            # EVAL_QWEN_PROBE=1 to also run experiments/qwen-probe
(read -rs HF_TOKEN && export HF_TOKEN && HF_NAMESPACE=your-hf-user bash scripts/runbook/60_publish_hf.sh)   # optional
bash scripts/runbook/99_stop.sh
```

Run them inside `tmux` or `screen` so a dropped SSH session does not stop a long step. Every script logs to
`$WORK/logs/`.

| Script | What it does | GPUs | Time | Output |
|---|---|---|---|---|
| `00_setup.sh` | Driver check, Docker, NVIDIA container toolkit, three Python venvs | none | 10 to 20 min (estimate) | `$WORK/venv*` |
| `10_data.sh` | Download FLAME 3, unzip, prepare every folder the code reads, check the counts, run the offline tests | none | download: 7 min at 100 MB/s, 28 min at 25 MB/s; preparation: under 5 min on 8+ cores | `$WORK/data/` |
| `20_detector.sh` | DINOv2 fire detector: CV, day holdout and final checkpoint for the B and g variants | 1 | about 1 h on one H100 (estimate) | `$WORK/ckpt/detector/`, `$WORK/detector/` |
| `30_groundhog.sh` | groundhog-1 tiles16 rows, then the full fine-tune | all | about 1.5 h (estimate) | `$WORK/ckpt/groundhog/groundhog-fire-gate/final/` |
| `35_qwen_probe.sh` | Optional Qwen3.8-27B probe LoRA, merged into BF16 weights | 1 | 1 to 1.5 h on a B200, about twice that on an H100 (estimate; never run) | `$WORK/ckpt/qwen-probe/qwen-probe/final/` |
| `40_serve.sh` | Classifier, Qwen3.8-27B (vLLM 0.31.0), groundhog fine-tune (Infinity) and the gateway, one GPU each | 3 (4 with the probe) | 15 to 30 min, mostly downloading and loading weights | servers on 127.0.0.1 |
| `50_eval.sh` | `gate_eval.py`, `run_monitor.py`, `summarize.py`, and a comparison with the committed numbers | uses the servers | 1 to 2 h (the whole-burn monitor run took 32 min in the original) | `experiments/burn-monitor/results/` |
| `60_publish_hf.sh` | Private Hugging Face repos for your weights | none | depends on upload speed (about 55 GB without the probe, about 110 GB with it) | model repos |
| `99_stop.sh` | Stops every server | none | seconds | |

Measured numbers above come from the original runs: data sizes, the preparation times (29 s and 150 s on a 10-core
laptop), the 112 GB per GPU peak of the groundhog run on 4 x B200 and the 32-minute burn. The training times were
never recorded, so they are estimates, and so is everything else marked that way.

`20_detector.sh` reads only the CV subset, so it can start as soon as `10_data.sh` has unzipped it, and it can run at
the same time as `35_qwen_probe.sh` (GPU 0 and GPU 1 by default). `30_groundhog.sh` needs every GPU, so run it on its
own.

## What it costs

GPU clouds bill by the GPU-hour, and a rented node bills all of its GPUs for as long as it is up, busy or not. Adding
up the steps, the node is up about 6 to 8 hours without the optional probe:

- **8 x H100:** roughly 50 to 65 GPU-hours.
- **4 x B200:** roughly 25 to 35 GPU-hours.
- **The optional Qwen probe** adds about 1 to 2 hours of node time if it runs next to the detector: roughly 8 to 16
  more GPU-hours on 8 x H100, 4 to 8 on 4 x B200.

Two ways to spend less: prepare the data (about an hour, no GPU) on a cheap CPU machine that writes to the same
volume, if your provider lets you move a volume between machines; and stop the node as soon as `50_eval.sh` is done
(`99_stop.sh` stops the servers, not the machine). On the CPU machine run `SETUP_SYSTEM=0 bash
scripts/runbook/00_setup.sh` (without it the script stops for lack of `nvidia-smi`; install `curl unzip git` and a
Python 3.11 or 3.12 venv package first) and then `10_data.sh`. On the GPU node run `bash scripts/runbook/00_setup.sh`
again: it adds Docker and the container toolkit and skips the venvs, which are marked done. The venvs on the volume
point at the CPU machine's Python, so both machines need Python at the same path (for example `/usr/bin/python3.12`
on the same Ubuntu release). On Kubernetes, where each Job requests only
the GPUs it uses, the GPUs actually busy add up to roughly 15 to 25 GPU-hours.

## Step by step

### 0. Setup (`00_setup.sh`)

The script stops if `nvidia-smi` does not work: install the driver your provider recommends, or use its GPU image,
and reboot. It installs Docker (`docker.io`) and the NVIDIA container toolkit only if they are missing, configures
Docker for the GPUs and checks that a container sees them. It then creates three venvs under `WORK`:

- `venv`: the repo's `requirements.txt` plus the `hf` CLI, for data preparation, row building, evaluation and
  publishing;
- `venv-classifier`: the versions the fire classifier was tested with (torch 2.9.1, transformers 5.18.0, peft 0.21.1);
- `venv-litellm`: LiteLLM 1.104.2.

The script adds you to the `docker` group. Log out and in once before step 2. Until then, run the scripts with
`DOCKER="sudo --preserve-env=HF_TOKEN docker"`: plain `sudo docker` drops `HF_TOKEN` from the environment, so the
containers would get no token. `serving/groundhog/serve.sh` reads the same `DOCKER` setting, and `40_serve.sh` stops
at once if `$DOCKER info` fails.

### 1. Data (`10_data.sh`)

FLAME 3 (Hopkins et al. 2024) comes from two public Kaggle mirrors of the IEEE DataPort release (DOI
10.21227/w0mz-aq48):

- the Sycan Marsh computer-vision subset (6.7 GB zip), for the detector and the Sycan windows;
- the Hanna Hammock NADIR thermal plot subset (35 GB zip), for the Florida burn.

The script downloads both side by side and unzips the CV subset in full. From the NADIR subset it keeps only the RGB
JPGs and the raw thermal TIFFs, the files the code reads; that skips about 5.5 GB. If an anonymous download fails,
set `KAGGLE_USERNAME` and `KAGGLE_KEY` (a Kaggle API token) and run the script again; it then uses the `kaggle` CLI.

It then runs the repo's own preparation, in this order:

1. `experiments/full-burn-benchmark/prep_florida.py`: 1,353 Florida crops and full frames, and their labels in
   `flame3_nadir_prepped/index.csv`;
2. the Celsius TIFF cache, built with `fullburn_cascade.celsius` from `experiments/decision-cascade` (816 TIFFs in
   `florida_celsius/`). No other script creates this folder. Without it the burn set fails, and the groundhog rows
   would quietly lose their thermal facts;
3. `experiments/gateway-model-trials/make_sequences.py`: the 16 Florida test sequences in `recon_sequences/` (the 4
   Sycan sequences read the CV subset directly). The script also rewrites the committed `sequences.json`, with the
   same content; `10_data.sh` warns if git shows a difference;
4. `experiments/burn-monitor/prep_hires.py --width 2560 --all-sycan`: the 2560 x 2048 copies the tiles16 view reads.
   35 Sycan fire frames do not match their raw frame well enough and are skipped by design; the script lists them.

The step ends with a count check and the offline test suite:

| Folder | Files |
|---|---|
| `flame3_cv` | 2,952 |
| `flame3_nadir_prepped/crop`, `full`, `crop2560` | 1,353 each |
| `florida_celsius` | 816 |
| `recon_sequences` | 16 folders x 8 RGB frames (4 of them with 8 TIFFs) |
| `flame3_cv_2560` | 587 Fire + 116 No Fire |

`PREP_1280=1` also writes the 1280 x 1024 copies, which only the d3 comparisons read.

Three committed files act as data and are not rebuilt: `training/flame3-lora/index.csv` (the 738 Sycan frames with
their folds), `experiments/full-burn-benchmark/results/florida_index.csv` and
`experiments/gateway-model-trials/sequences.json`. The splits, and so the held-out sets, are therefore the same as in
the original runs.

### 2. Fire detector (`20_detector.sh`)

Runs `training/flame3-lora/run.sh` in `pytorch/pytorch:2.7.0-cuda12.8-cudnn9-runtime` on `GPU_DETECTOR_TRAIN`, once
per variant in `DETECTOR_VARIANTS`:

- `dinov2b_lora_strongaug` is the detector the classifier serves (`detector/`), and is required.
- `dinov2g_qlora` is optional (`detector_giant/`). The gateway does not read it; only the full-burn-benchmark
  DINOv2-g rows do.

Each variant runs purged cross-validation, the day holdout and its final checkpoint, so the final's recall-98
threshold comes from your own CV scores. `train_cv.py` writes a failure as a `FAILED` row and still prints `ALL DONE`,
so the script checks `results/summary.csv` and stops on a failure. At the end it links the finals into `DETECTOR_DIR`
(`$WORK/detector`).

No GPU needed: the repo already ships a detector trained on a laptop CPU in `models/fire-detector/`, and you can train
your own the same way (`DEV=cpu python train_cv.py dinov2b_lora_strongaug` in `training/flame3-lora`, about 95 minutes).

For a quick check first, `SMOKE=1 bash scripts/runbook/20_detector.sh` trains on 120 frames for one epoch into
`$WORK/ckpt/detector-smoke`.

### 3. groundhog-1 gate, tiles16 (`30_groundhog.sh`)

Two stages; `STAGE=rows` or `STAGE=train` runs one of them.

- **rows** builds the job folder `$WORK/jobs/groundhog-sft`: `run.sh` and `fsdp_setup_memory.patch` from
  `training/groundhog-sft/`, and `rows/` from `prepare_rows.py --view tiles16`. Expect 418 training rows from 149
  windows (129 fire, 20 no fire), 148 held-out rows, about 2 GB, and `"view": "tiles16"` in `rows/stats.json`.
- **train** runs `run.sh` in `pytorch/pytorch:2.11.0-cuda12.8-cudnn9-devel` on every GPU, with `NUM_GPUS` set to the
  GPU count and `ACCUM_ROWS=16`. `run.sh` downloads groundhog-1 at revision `f4e4a46e`, sets up Base Labs' OneJev
  trainer and runs the recipe groundhog-1 was trained with (full fine-tune, FSDP, one epoch, learning rate 1e-6),
  for 27 steps. `ACCUM_ROWS` is rows per optimizer step, independent of the GPU count, so 8 GPUs take the same steps
  as the original 4. `GROUNDHOG_TRAIN_GPUS=0,1,2,3` limits the run to those GPUs, and `NUM_GPUS` then follows the
  list.

The log shows the held-out scores before the first step and after the last. The original run went from accuracy
0.764 to 0.932, log loss 0.589 to 0.423 and ECE 0.142 to 0.065, with a final training loss of about 0.004. Expect
numbers close to these, not equal. The served model is `$WORK/ckpt/groundhog/groundhog-fire-gate/final/`.

### 3b. Qwen probe LoRA, optional (`35_qwen_probe.sh`)

Builds `$WORK/jobs/qwen-probe` (the trainer, a copy of `src/recon_gateway/tools.py` and `rows/` from
`training/qwen-probe/prepare_rows.py`: 2,024 training rows, 696 held-out rows), then runs `run.sh` on one GPU. It
downloads Qwen3.8-27B at revision `1d4bf0f2`, scores the held-out rows before and after training, merges the LoRA into
the BF16 weights and writes `final/` (55.6 GB, the folder that gets served). The hyperparameters are the
preregistered defaults in `run.sh`; leave them. This job has never been run, so treat its time and memory figures
(peak about 57 to 60 GB) as estimates. For a smoke run, use `EXTRA_ARGS="--max-train-rows 32 --max-eval-rows 16"`
with a separate `CKPT`.

### 4. Serving (`40_serve.sh`)

| Server | GPU (default) | Port | What runs |
|---|---|---|---|
| Fire classifier | 0 | 8010 | `serving/http_server.py fire_classifier` in `venv-classifier`, `DETECTOR_DIR=$WORK/detector` |
| Qwen3.8-27B BF16 | 1 | 8001 | `vllm/vllm-openai:v0.31.0`, the stock public weights at revision `1d4bf0f2`, the flags from `serving/README.md` |
| groundhog fine-tune | 2 | 8020 | `serving/groundhog/serve.sh` (Infinity, OneJev protocol), served name `groundhog-1-ft-tiles` |
| Qwen probe LoRA (`SERVE_QWEN_PROBE=1`) | 3 | 8006 | the same vLLM command on the merged `final/` folder, same served name |
| groundhog untouched (`SERVE_GROUNDHOG_SELF=1`) | 4 | 8021 | `serve.sh` on groundhog-1 at revision `f4e4a46e`, gate `groundhog_self` |
| LiteLLM gateway | none | 4000 | `gateway/litellm/run_proxy.sh` |

The default GPU indices fit both node shapes (serving on B200 is untested; see below). On 4 x B200 the untouched groundhog does not get a GPU of its own: set
`GPU_GROUNDHOG_SELF=0` to put it next to the classifier, which needs only a few GB. Never put a second server on the
Qwen GPU, because vLLM takes 90% of it.

The ports match `gateway/litellm/config.example.yaml`, so the script copies it to `config.yaml` as it is. If you
change a port in `env.sh`, the next run writes `config.yaml` again with the new port and keeps the old one as
`config.yaml.bak`; restart the gateway (`99_stop.sh`, then `40_serve.sh`) so it reads the new file. The script writes
`.env.local` with a new random master key, which is never printed, and `UPSTREAM_API_KEY=none`, because the
self-hosted servers have no keys. Both files are git-ignored. `GATEWAY_FILES_ONLY=1 bash scripts/runbook/40_serve.sh`
writes only these two files.

Before it starts anything, the script checks that Docker works and that every GPU index it will use exists on the
node. Then it waits for every health check; a server whose process or container stops while it loads ends the wait
at once with the log to read, instead of after the full 15 or 30 minutes. Last, it runs
`gateway/litellm/check_routes.py` (plain reply, image log-probs, tool call, JSON schema), which stops the script if
any check fails, and one classifier request through the gateway. The script returns when the servers are up, also
when its output goes to a pipe or over `ssh`.

None of these servers has auth of its own. Everything binds to 127.0.0.1; to reach the gateway from your laptop, use
`ssh -L 4000:127.0.0.1:4000 your-node`. Do not open the ports in the provider's firewall.

Every groundhog and Qwen result in the repo was measured on a 96 GB RTX PRO 6000. On an 80 GB H100 both should fit
(52 GB and 55 GB of BF16 weights) but have not been tested. If vLLM stops at start-up with a Mamba cache error,
lower `--max-num-seqs` in `40_serve.sh`; scored runs send one request at a time, so this does not change results.

### 5. Evaluation (`50_eval.sh`)

The committed results would hide a rerun: `gate_eval.py` skips every window already in `results/gates.jsonl` and
reuses the classifier measurements cached in `results/measurements.jsonl`. So on its first run the script moves
`experiments/burn-monitor/results` to `results.published` on the node. This is a local change; do not commit it.
Later runs resume where they stopped. After you retrain (`FORCE=1` on `20_detector.sh` or `30_groundhog.sh`), the
script sees that the weights are newer than its last run, moves the old results to `results.prev-<time>` (also local)
and starts over, so old answers never mix with the new model's. To start over by hand, empty
`experiments/burn-monitor/results/` (keep `results.published`); the script then also clears its markers
(`$WORK/state/eval-*.done`).

A gate request that fails (for example a server error) is recorded in `results/gates.jsonl` as a failed row. The
script counts those after each set and stops if any window has no answer; run it again once the server is fixed, and
only the failed windows are asked again.

It then runs, from `experiments/burn-monitor`, with the gateway's URLs from
`experiments/gateway-model-trials/gateway_env.sh`:

```bash
python gate_eval.py tests groundhog_ft_tiles --view tiles16
python gate_eval.py burn groundhog_ft_tiles --view tiles16
python run_monitor.py burn groundhog_ft_tiles --view tiles16
python run_monitor.py tests groundhog_ft_tiles --view tiles16
python summarize.py burn-groundhog_ft_tiles-tiles16 tests-groundhog_ft_tiles-tiles16
```

and prints your numbers next to the committed ones. The reference numbers from the original run:

| | Original run |
|---|---|
| Gate alone, test sequences right | 18 of 20 (14 of 16 held out; 5 of 7 small RGB-only fires) |
| Gate alone, burn windows right | 118 of 123 (71 of 76 on held-out plot 2) |
| Gate alone, confident errors | 2 on the tests; 5 on the burn, 0 with the thermal check |
| Whole workflow, burn windows right | 123 of 123 (76 of 76 on plot 2) |
| Whole workflow, test sequences right | 18 of 20 |
| Windows decided by the gate / by the deeper look | 155 / 15 |
| Median time per window / whole burn | 6.8 s / 32 min on one RTX PRO 6000 gate |

Only plot 2 and the four Sycan test sequences are held out from the groundhog training, so judge the fine-tune on the
held-out rows.

Options: `EVAL_GROUNDHOG_SELF=1` also scores the untouched groundhog-1 (needs `SERVE_GROUNDHOG_SELF=1`; the script
stops at once if that server does not answer).
`EVAL_QWEN_PROBE=1` runs `experiments/qwen-probe/probe_eval.py` and `deep_look_eval.py` (needs
`SERVE_QWEN_PROBE=1`). `deep_look_eval.py` reads the gate answers from the new `gates.jsonl`, so it runs after the gate
evaluation. The d3 rows need the d3 server (`serving/README.md`, `D3_PATH`, an 80 GB card) and the 1280 copies; they
are not scripted. The bison rows cannot be reproduced on your own hardware, because bison is only offered through Base
Labs' hosted System One API.

### 6. Publish your weights (`60_publish_hf.sh`)

Your weights come from your own run on public data and public base models, so you can put them on Hugging Face. The
script creates **private** model repos under `HF_NAMESPACE`:

| Repo (default name) | Folder |
|---|---|
| `flame3-dinov2b-lora-fire` | `final_dinov2b_lora_strongaug/` (adapter, `head.pt`, `serving_config.json`) |
| `flame3-dinov2g-qlora-fire` | `final_dinov2g_qlora/`, if trained |
| `groundhog-1-fire-gate-tiles16` | the groundhog `final/`, with groundhog-1's `LICENSE` and `NOTICE` files added |
| `qwen3.8-27b-flames-probe` | the merged probe `final/` (55.6 GB), only with `PUBLISH_QWEN_PROBE=1` |

```bash
# a write token, typed, not echoed and not in your shell history; the parentheses keep it in this one subshell
(read -rs HF_TOKEN && export HF_TOKEN && HF_NAMESPACE=your-hf-user bash scripts/runbook/60_publish_hf.sh)
```

Keep the write token out of the shell that runs steps 1 to 5: those steps pass `HF_TOKEN` into containers that run
third-party setup code.

The script never prints the token. It writes a short model card (`README.md`) into each folder that has none, naming
the base model and citing FLAME 3. The groundhog fine-tune is a derivative of groundhog-1, so the script copies
groundhog-1's `LICENSE` and `NOTICE` files into the upload, before it uploads anything. groundhog-1 at revision
`f4e4a46e` has both files (licence type "other", not gated). If they are missing, the script stops before the first
upload; read the terms on groundhog-1's model card and, if they allow sharing derived weights, run it again with
`GROUNDHOG_TERMS_READ=1`. The probe trainer already copies Qwen's licence. Read each base model's licence before you
make any repo public. To serve published weights later, pin the commit that `hf upload` printed.

## Running on Kubernetes

The same scripts run as Kubernetes Jobs that share one persistent volume mounted at `/work`, with the repo cloned
onto it (`/work/repo`). The cluster's GPU operator supplies the driver and container runtime, so skip the system part
of setup, and run training directly in the training image instead of through Docker (`RUNNER=local`).

Every command starts with `cd /work/repo && export WORK=/work &&`, so each script in it sees the shared volume (a
`WORK=/work` prefix would reach only the first script, and the others would fall back to `/mnt/work` on the
container's own disk):

| Step | Image | GPUs | Command, after `cd /work/repo && export WORK=/work &&` |
|---|---|---|---|
| setup, data, rows | `ubuntu:24.04` with `curl unzip git python3-venv` installed | 0 | `SETUP_SYSTEM=0 bash scripts/runbook/00_setup.sh && bash scripts/runbook/10_data.sh && STAGE=rows bash scripts/runbook/30_groundhog.sh && STAGE=rows bash scripts/runbook/35_qwen_probe.sh` |
| detector | `pytorch/pytorch:2.7.0-cuda12.8-cudnn9-runtime` | 1 | `RUNNER=local bash scripts/runbook/20_detector.sh` |
| groundhog | `pytorch/pytorch:2.11.0-cuda12.8-cudnn9-devel` | 8 x 80 GB or 4 x 180 GB | `RUNNER=local STAGE=train GROUNDHOG_NUM_GPUS=8 bash scripts/runbook/30_groundhog.sh` |
| probe LoRA | `pytorch/pytorch:2.11.0-cuda12.8-cudnn9-devel` | 1 | `RUNNER=local STAGE=train bash scripts/runbook/35_qwen_probe.sh` |

A training Job, for example the groundhog one:

```yaml
apiVersion: batch/v1
kind: Job
metadata:
  name: recon-groundhog
spec:
  backoffLimit: 0
  template:
    spec:
      restartPolicy: Never
      containers:
        - name: train
          image: pytorch/pytorch:2.11.0-cuda12.8-cudnn9-devel
          command: ["bash", "-c"]
          args: ["cd /work/repo && export WORK=/work && RUNNER=local STAGE=train GROUNDHOG_NUM_GPUS=8 bash scripts/runbook/30_groundhog.sh"]
          env:
            - name: HF_TOKEN
              valueFrom: {secretKeyRef: {name: hf-token, key: token, optional: true}}
          resources:
            limits: {nvidia.com/gpu: 8}
          volumeMounts:
            - {name: work, mountPath: /work}
            - {name: shm, mountPath: /dev/shm}
      volumes:
        - name: work
          persistentVolumeClaim: {claimName: recon-work}   # 1 TB; ReadWriteMany if Jobs overlap
        - name: shm
          emptyDir: {medium: Memory, sizeLimit: 64Gi}       # NCCL and data loaders need a large /dev/shm
```

For serving, put the four servers in **one Pod** as four containers, each with `nvidia.com/gpu: 1` (none for the
gateway). Containers in a Pod share `127.0.0.1`, so the gateway config works unchanged, but there is no port mapping:
start vLLM with `--port 8001` (and 8006 for the probe) and Infinity with `--port 8020`, with the other arguments as
in `40_serve.sh` and `serving/groundhog/serve.sh`. Run the classifier and gateway containers from the same image as
the setup Job, so the venvs on the volume work in them. Before the gateway starts, write its `config.yaml` and
`.env.local` (which `run_proxy.sh` and `50_eval.sh` read) with
`cd /work/repo && export WORK=/work && GATEWAY_FILES_ONLY=1 bash scripts/runbook/40_serve.sh`, for example at the
end of the setup Job. Run `50_eval.sh` in the gateway container with `kubectl exec`, again after
`export WORK=/work`. This path has not been tested end to end; the VM path above is the one the
scripts are written for.

## What is reproduced exactly, and what is not

The same:

- the data preparation. With the library versions of the original run, every prepared file was byte-identical to
  the team's copies; other versions of libjpeg can change JPEG bytes slightly, but not the labels or the index;
- the splits and held-out sets, which come from committed files;
- the base model revisions, the training recipes and their hyperparameters, and the evaluation code.

Different:

- **Fresh training gives new weights.** GPU training is not bit-for-bit deterministic, and the hardware differs from
  the original runs (groundhog trained on 4 x B200; 8 x H100 changes how FSDP shards it). Expect your numbers to land
  near the committed ones, within a window or two, not on them. The detector's threshold comes from your own CV
  scores.
- **The serving hardware differs.** The groundhog and Qwen results were measured on RTX PRO 6000 cards. vLLM
  log-probs can shift slightly with hardware and batch composition, which is why scored runs send one request at a
  time.
- **New measurements.** Moving the committed results aside means the thermal facts and detector scores are measured
  again with your classifier. The thermal facts are deterministic; the detector scores are from your detector.
- **Not reproducible here:** the bison rows (hosted API only). The d3 rows need extra steps (see step 5).

Untested before you run it: the groundhog fine-tune on 8 x H100, groundhog and Qwen BF16 serving on 80 GB cards,
groundhog (Infinity) and Qwen serving on B200 (whether the Infinity image runs on that GPU generation has not been
checked), and the Qwen probe job as a whole. The training times are estimates.

## When something goes wrong

- **A script stopped.** Fix the cause and run it again; finished work is skipped, and a step whose outputs are
  incomplete runs again. To redo one marked step, name it: `FORCE_STEPS="prep-hires-2560" bash
  scripts/runbook/10_data.sh` (the names are the files in `$WORK/state/` without `.done`), or delete that one marker
  file. `FORCE=1` redoes every step of the script it is given to; in `10_data.sh` it leaves the downloads alone, which
  only `FORCE_STEPS="unzip-cv"` or `"unzip-nadir"` fetches again.
- **`permission denied` on the Docker socket.** Log in again after `00_setup.sh`, or set
  `DOCKER="sudo --preserve-env=HF_TOKEN docker"`.
- **Files owned by root under `WORK`.** Training containers run as root; the scripts hand the output back to you with
  `sudo chown` when they can.
- **`FileNotFoundError` for `florida_celsius` or a 2560 copy.** `10_data.sh` did not finish; run it again.
- **A server does not come up.** See `$WORK/logs/` and `docker logs recon-qwen` (or `recon-groundhog-ft`). vLLM can
  take many minutes to start; `40_serve.sh` waits up to 30 minutes, and stops sooner if the server's container or
  process is gone. A wrong GPU index stops it before anything starts.
- **`gate_eval.py` printed nothing new.** Its windows were already in `results/gates.jsonl`; see step 5.
- **The bill.** `99_stop.sh` stops the servers, not the node. Stop or delete the node in your provider's console when
  you are done.
