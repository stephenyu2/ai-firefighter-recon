# Fine-tuning groundhog-1 as the cascade's fire-status gate

By Spencer Theissen-Vang.

The cascade's first step is a decision model that reads a window of frames plus the thermal facts and answers
"fire / smoke only / none / unclear" with probabilities. When its top probability is at least 0.80 the cascade takes
that answer; otherwise Qwen3.8-27B takes a deeper look. A confident wrong answer is the one mistake the cascade cannot
catch. groundhog-1 is a 26B mixture-of-experts decision model with about 4B active parameters, small enough to serve
on one RTX PRO 6000. Untouched and served the same way as the fine-tunes (`groundhog_self`), it made 6 confident
errors on the 20 test sequences, all on small fires seen in RGB only, and 14 on the Florida burn. This folder
fine-tunes it on our own windows.

I ran the fine-tune twice. The first run used the 640 x 512 frames the gate had always been sent and changed almost
nothing. The second used the `tiles16` view (below) and is the one that matches d3.

**Weights not released.** The fine-tuned weights from these runs are not published and are not part of this repo, so
the numbers below are experiment results you cannot load directly. To get a fine-tuned gate, retrain it on your own
GPUs with [`scripts/runbook/30_groundhog.sh`](../../scripts/runbook/30_groundhog.sh) (see `docs/runbook.md`). The
default stack ([`docs/containers.md`](../../docs/containers.md)) uses untouched public models only.

## Results

Held-out rows (Florida plot 2 and the Sycan test groups, never trained on; 148 rows, every window RGB-only and, where
it has TIFFs, again with its thermal facts), scored by the trainer before the first step and after the last:

| Run | Steps | Accuracy | Log loss | Calibration error (ECE) |
|---|---|---|---|---|
| 1, full 640 x 512 frames | 7 | 0.588 to 0.622 | 1.174 to 1.126 | 0.237 to 0.217 |
| 2, tiles16 | 27 | 0.764 to **0.932** | 0.589 to **0.423** | 0.142 to **0.065** |

The gate on its own (`experiments/burn-monitor/gate_eval.py`; the full workflow results are in
`experiments/burn-monitor/README.md`). "Confident errors" are accepted wrong calls; the second number applies the
thermal check described under Limits:

| Gate | Test sequences right (of 20) | Held-out tests (of 16) | Small RGB-only fires (of 7) | Burn windows right (of 123) | Plot 2 right (of 76) | Confident errors, tests | Confident errors, burn |
|---|---|---|---|---|---|---|---|
| groundhog untouched, 640 frames | 12 | 8 | 0 | 88 | 45 | 6 | 14 / 0 |
| groundhog run 1, 640 frames | 12 | 8 | 0 | 92 | 48 | 6 | 13 / 0 |
| groundhog untouched, tiles16 | 17 | 13 | 4 | 105 | 60 | 2 | 5 / 0 |
| **groundhog run 2, tiles16** | **18** | **14** | **5** | **118** | **71** | 2 | 5 / **0** |
| d3, 640 frames (the original gate) | 15 | 11 | 2 | 116 | 69 | 3 | 0 |
| d3, 1280 frames | 18 | 14 | 5 | 118 | 71 | 1 | 0 |
| bison, tiles16 | 18 | 14 | 5 | 120 | 73 | 0 | 0 |

Run 2 is as accurate as d3 at 1280 x 1024 and more accurate than d3 as the cascade used it before (640 x 512), with
about 4B active parameters against d3's 27B, served on one GPU. It is not as cautious as d3: see Limits.

Most of the gain is the view, not the training. Sending tiles instead of whole frames took the untouched model from 12
to 17 right on the tests and from 88 to 105 on the burn. Fine-tuning in that view added the rest: on the burn it fixed
every large-fire window the untouched model called "smoke only" (plot 2's late windows, where up to 40% of the frame is
above 80 C).

## The tiles16 view

groundhog's image processor resizes every image to the same budget of about 560 image tokens, roughly 1260 x 1010
pixels inside the model. A whole 640 x 512 frame is therefore enlarged and blurry, and a sharper 1280 x 1024 frame gets
no more tokens than the 640 one (both use 5,722 input tokens per window; the gate's answers barely moved). In the
`tiles16` view (`recon_gateway.cascade.VIEWS`) the gate gets frames 1, 3, 5 and 7 of the window, each cut into a 2 x 2
grid of 1280 x 1024 tiles from a 2560 x 2048 copy of the frame (`experiments/burn-monitor/prep_hires.py`), so each
quarter of a frame gets the whole budget: 16 images and about 10,400 input tokens. The state's first sentence says how
the images are laid out. d3 does not need tiles: its processor turns more pixels into more tokens, so it gets the same
benefit from whole 1280 x 1024 frames.

## What it trains on

`prepare_rows.py` turns windows into rows in the trainer's format, exactly as the gate sees them at run time:

- **State:** the first sentence of the view (`cascade.layout_sentence`) and the thermal facts, or `No thermal camera
  data is available.`, then one `<image:N>` placeholder per image.
- **Images:** `full640` (default): the 8 frames at 640 px on the long side. `tiles16` (`--view tiles16`): the 16 tiles
  above. The held-out rows decode to the same pixels the server is sent in that view (checked on every ninth held-out
  row).
- **Question:** the cascade's own status question, guidance text included (`recon_gateway.cascade.questions()`).
- **Target:** `fire` if any frame in the window has a pixel at or above 80 C, `none` if every frame is a clean
  negative. Windows with unlabeled frames (post-burn, plot 3) are not used.

`deploy/assemble.py` refuses to build a job from rows whose question or layout sentence no longer matches what the
cascade sends.

## What is held out

| Held out | Why |
|---|---|
| Florida plot 2, all of it | All seven small RGB-only fires in the test set, the takeoff-smoke sequence and two pre-burn sequences are on plot 2, and 91 of the 170 burn windows (64 fire, 12 no fire, 15 post-burn) |
| The four Sycan test groups | They are test sequences |
| Every other frame from the same Sycan flights, and anything within 120 s of a test group | Same scene and day as a test sequence; 291 frames dropped |

Training uses Florida plot 1 (pre-burn and during-burn) and the Sycan flights with no test group: 149 windows (129
fire, 20 no fire) in the tiles16 run, 155 in the first (6 Sycan fire windows have a frame that could not be located in
its raw frame closely enough for a 2560 copy, so they are left out rather than mixing sizes). Four test sequences
(FL-A, FL-D, FL-F, FL-N) come from plot 1; in the tables above they count among the 20, and the "held-out tests"
column leaves them out.

## Augmentation

Each training window is used several times, each time with one transform applied to all of its frames (in tiles16, to
the whole 2560 frame before it is cut, so the four tiles of a frame stay one image):

- identity, horizontal flip, vertical flip or 180 degree rotation (the frames stay landscape, as at run time);
- brightness and contrast between 0.85 and 1.15;
- sometimes a slight blur or a downscale to 60 to 100 percent and back;
- JPEG quality between 60 and 95 (the plain copy at the view's own quality: 90 for frames, 60 for tiles).

No hue or colour shifts, because they change what fire looks like, and no crops, because a small fire near the edge
would be cut out while its label stayed. One row in three keeps the thermal facts in the state; the rest are RGB-only,
because RGB-only small fires are where the gate fails.

## Guarding against overtraining

- **Copies are not new data.** 149 distinct windows sit behind 418 rows. Fire windows get 2 copies and no-fire windows
  8, so the rows are 62% fire instead of 87%, without leaning on the few no-fire scenes more than 8 times each.
- **The recipe:** Base Labs' groundhog-1 recipe (full fine-tune, one pass, learning rate 1e-6, vision encoder,
  routers, norms and embeddings frozen, cross-entropy plus a Brier term). The first run took 64 rows per step, which
  gave only 7 steps; the second took 16, for 27 steps. Both settings were fixed before the run they belong to.
- **Before and after on held-out rows,** in the job log, for every run.
- **Same serving for every groundhog:** the untouched model and both fine-tunes run on the same server and GPU
  (`deploy/models/groundhog-*`) and are asked the same questions on the same windows, so differences come from the
  weights and the view.
- **No tuning on the held-out set:** the held-out scores are reported, not used to pick a run. The one exception is
  the thermal check below, which I added after looking at the burn errors; it is reported separately.

## Limits

- **Overconfident.** Run 2 fits its training rows almost exactly (training loss 0.004 by the last step) and answers
  with probabilities near 1.00 almost everywhere. Its 5 burn errors are the first plot 2 fire windows, where the fire is
  a few hot pixels (0.001% to 0.04% of the frame): it calls them "no fire" at 0.95 to 1.00. d3 at 1280 also gets those
  five wrong, but below 0.80, so the cascade sends them to the deeper look. The thermal check (`cascade.accepted`: a
  call other than fire is not accepted while the thermal camera saw pixels at or above 80 C) escalates all five and
  changes nothing for d3 or bison. I added it after seeing these errors, so the burn numbers with it are not a clean
  held-out result; the table shows both.
- **Two small fires are still missed in RGB.** FL-H and FL-I (RGB only, no thermal) are confident "no fire" for every
  groundhog. d3 at 1280 is confident on FL-H and unsure on FL-I (0.72); bison leaves both below 0.80.
- **It leans toward fire after the burn.** On the 32 post-burn windows (no thermal, so no ground truth) it calls fire
  on 14; bison calls fire on 12 and d3 on 3. Those frames show burned ground and some smoke, and in our training data
  burned ground only ever appears in fire windows, because every Florida no-fire window is pre-burn. The fine-tune
  has partly learned "burned ground means fire". Post-burn and pre-burn frames of the same plot are not separable with
  this labelling; a post-burn negative would need its own thermal truth.
- **One site.** Plot 2 is the same site, day and camera as plot 1, so the held-out numbers say how it does on an
  unseen plot of the same burn, not on a new fire.

## Run it

On a GPU node of your own, `scripts/runbook/30_groundhog.sh` builds the same job folder and runs it with Docker
(see [`docs/runbook.md`](../../docs/runbook.md)). By hand:

```bash
export RECON_DATA_ROOT=...
python experiments/burn-monitor/prep_hires.py --width 2560 && python experiments/burn-monitor/prep_hires.py --width 2560 --sycan-only --all-sycan
python training/groundhog-sft/prepare_rows.py ROWS_DIR --view tiles16
python deploy/assemble.py groundhog-sft --rows ROWS_DIR     # then start the job as deploy/README.md describes
```

`run.sh` reads `OUTPUT_DIR` (checkpoints), `CACHE_DIR` (model downloads), `NUM_GPUS`, `LR` (default 1e-6) and
`ACCUM_ROWS` (rows per step; 16 for the tiles16 run). It needs no particular provider. On any machine with four
180 GB GPUs (or eight 80 GB) and the `pytorch/pytorch:2.11.0-cuda12.8-cudnn9-devel` image or an equivalent
environment, the folder `assemble.py` builds runs as is:

```bash
cd deploy/build/groundhog-sft
OUTPUT_DIR=/path/to/checkpoints CACHE_DIR=/path/to/cache NUM_GPUS=4 ACCUM_ROWS=16 bash run.sh
```

The served model is `$OUTPUT_DIR/groundhog-fire-gate/final/`; `serving/groundhog/serve.sh` serves it on one GPU. The
folder also holds the hosted job's `config.py` and wrapper, which this command does not use. A full fine-tune of the 26B model holds about 416 GB of weights,
gradients and optimizer state, so it needs 8 GPUs of 80 GB or 4 of 180 GB; the tiles16 run peaked at 112 GB per GPU on
4 of 180 GB. The tiles16 rows (about 2 GB with images) are uploaded with the job and are not in git.
