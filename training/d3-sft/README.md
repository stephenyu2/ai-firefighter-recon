# Fine-tuning d3 as the cascade's fire-status gate

d3 (vllm-sr/d3 at `093cffba`, a 27B Qwen3.5 decision model) is one of the gates the cascade can use: it reads the 8
frames of a window plus the thermal facts and answers the status question (fire / smoke only / none / unclear) with a
probability per option. At 1280 x 1024 it got 18 of the 20 test sequences right, against 15 at 640 x 512. This folder
fine-tunes it on our own windows at that resolution, and the result is served by the same code as the untouched model:
only the weights change.

By Spencer Theissen-Vang.

**Weights not released.** The fine-tuned weights from this run are not published and are not part of this repo; the
numbers below are an experiment result. The fine-tune was not used in the end (see Result), and the default stack
([`docs/containers.md`](../../docs/containers.md)) serves untouched d3.

## Result

I ran it once, with the settings below fixed before the run (LoRA rank 16, learning rate 1e-4, 8 rows per step, one
pass over 418 rows, 53 steps on one B200; peak memory 63 GB). Held-out rows (148: Florida plot 2 and the Sycan test
groups, every window RGB-only and, where it has TIFFs, with its thermal facts), scored with the cascade's 0.80 rule:

| | Accuracy | Log loss | Calibration error (ECE) | Rows the 0.80 rule accepts | Confident errors |
|---|---|---|---|---|---|
| d3 untouched, 1280 frames | 0.926 | **0.328** | **0.035** | 119 | **4** |
| d3 fine-tuned (trained weights) | **0.959** | 0.739 | 0.040 | 148 | 6 |
| d3 fine-tuned (merged package as served) | **0.959** | 0.741 | 0.045 | 146 | 6 |

The fine-tune is more accurate but worse for the cascade. The training loss reached zero by step 9 of 53: untouched
d3 already got most training rows right (loss 0.17 at the first step), and at this learning rate the adapters
memorized the rest. The result accepts every held-out row, so nothing would go to the deeper look, and its wrong
answers are now near certain (more confident errors, log loss doubled). In a cascade whose safety comes from sending
doubtful windows to a second look, untouched d3 is the better gate. A gentler run (a lower learning rate, or stopping
when held-out log loss stops falling on a split of the training rows) is the obvious next try; I did not run it, so
these numbers stay a single pre-registered run. Merging the adapters into BF16 weights moved one held-out row's
probabilities by up to 0.32, so the merge effect is not negligible for this model either.

Served and asked through the gate in the `full1280` view (`experiments/burn-monitor/gate_eval.py`), the fine-tune gets
18 of 20 test sequences right (as untouched d3 at 1280) with 2 confident errors (untouched: 1), and every burn window
with ground truth right (123 of 123; untouched: 118). But it calls fire on all 32 post-burn windows, against 3 for
untouched d3. Post-burn frames have no thermal truth, and the ones I looked at show burned ground and smoke rather
than flame. In our training data burned ground only appears in fire windows, so the fine-tune learned "burned ground
means fire": the same shortcut the groundhog fine-tune picked up partly, learned completely here.

## Files

| File | What it does |
|---|---|
| `cut_sycan_1280.py` | Cuts 1280 x 1024 copies of the Sycan training frames from the raw frames, with the template matching of `experiments/burn-monitor/prep_hires.py`, into `$RECON_DATA_ROOT/flame3_cv_train_1280/` |
| `prepare_rows.py` | Builds `train.jsonl`, `test.jsonl` and `img/` by running `training/groundhog-sft/prepare_rows.py` with the 1280 frames and d3's request format |
| `train_d3.py` | LoRA training, held-out scoring before and after, merge, package export, and a replay of the held-out rows through the saved package with d3's own runtime |
| `run.sh` | The training run: reads `OUTPUT_DIR`, `CACHE_DIR` and the settings below from the environment (the hosted job's config is in `deploy/training/d3-sft/`; 1 x B200 by default) |
| `../../tests/test_d3_sft.py` | CPU checks that need no weights (see "Checked without weights") |

## What it trains on, and what is held out

The windows, split, targets and augmentation are the groundhog recipe's, unchanged (`prepare_rows.py` imports that
module and only swaps the frame folders and the row format):

- **Training:** Florida plot 1 (pre-burn and during-burn) and the Sycan flights with no test group. 8-frame windows,
  stride 4. Target `fire` if any frame has a pixel at or above 80 C, `none` if every frame is a clean negative;
  windows with unlabeled frames are left out.
- **Held out, never trained on:** all of Florida plot 2, the four Sycan test groups, every other frame of the same
  flights, and any frame within 120 s of a test group. These are the rows in `test.jsonl`, each window both RGB-only
  and with its thermal facts.
- **Augmentation and balance:** fire windows get 2 copies and no-fire windows 8; copy 0 is the plain window; the other
  copies get one flip or 180 degree rotation, mild brightness and contrast, sometimes a slight blur or a
  downscale-upscale, and a JPEG quality between 60 and 95, applied to all 8 frames alike. One row in three keeps the
  thermal facts in the state.

What changes from the groundhog rows:

- **Frames at 1280 x 1024.** Florida frames come from `flame3_nadir_prepped/crop1280/`. The Sycan training frames only
  existed at 640, so `cut_sycan_1280.py` cuts them again from the raw frames with the same rule `prep_hires.py` uses
  for the test frames: a fire frame needs a template match of at least 0.9 so the labeled fire is inside the new crop,
  and a no-fire frame is cut at its best match. Of the 359 Sycan training frames, 341 got a copy; 18 fire frames
  matched below 0.9 (lowest 0.807). A window with any frame lacking a 1280 copy is left out instead of mixing sizes,
  as `gate_eval.py --res 1280` does at test time. That removes 6 Sycan fire windows.
- **The state is plain text** (`8 aerial frames from one drone flight, in time order. ` plus the thermal facts), the
  string `cascade.ask` sends; d3 takes the images as a separate list.
- **Each row carries the full served question set** (`cascade.questions()`: status and fire_visible), so the job can
  replay held-out rows exactly as the server receives them. Training uses only the status question.

Counts from our data: 149 distinct training windows (73 Florida fire, 19 Florida none, 56 Sycan fire, 1 Sycan none)
behind 418 rows (258 fire, 160 none; 80 with thermal facts), and 148 held-out rows from 79 windows. The rows take
1.7 GB, because every image is 1280 x 1024.

## How the training prompt stays the server's prompt

`train_d3.py` imports `d3_runtime` from the package directory, the way `serving/d3/model.py` does, and calls the
runtime's own functions for every step instead of copies of them. What the runtime does for one of our requests
(file:line in the package at `093cffba`):

**Rendering.**

- The request's questions are validated by `normalize_question` (`d3_runtime.py:181-238`); a choice question keeps its
  criteria in request order, so the status options are `fire`, `smoke_only`, `none`, `unclear`.
- Each question is its own prompt (`_prepare_images`, `d3_runtime.py:1469-1522`). Its messages are
  `image_messages` (`d3_runtime.py:249-266`): the system prompt `SYSTEM_PROMPT` (`d3_format.py:25-28`), then one user
  turn whose content is one image item per image, in request order, followed by the text of `user_prompt`
  (`d3_format.py:119-138`): `State:`, the state, `Question:`, the instructions, `Options:`, one `CODE: key: description`
  line per option, and `Reply with only the code of the best option.`
- `D3.image_text` (`d3_runtime.py:1300-1306`) renders them with the processor's chat template,
  `add_generation_prompt=True, enable_thinking=False`. The template (`chat_template.jinja:18`) writes each image as
  `<|vision_start|><|image_pad|><|vision_end|>`, adds no reasoning instructions when thinking is off (`:45-46`), and
  ends the prompt with `<|im_start|>assistant\n<think>\n\n</think>\n\n` (`:163-168`). The text path's
  `d3_format._chat_text` (`d3_format.py:80-86`) uses the same flags.
- The processor is `load_processor` (`d3_runtime.py:482-492`): the package's `Qwen3VLProcessor`, left padding, and an
  image budget of 65,536 to 1,638,400 pixels (`d3_runtime.py:115-116`). Images are resized to multiples of 32 within
  that budget, keeping the aspect ratio; 1280 x 1024 is already a multiple of 32 and under 1.6 MP, so it is not
  resized: a 64 x 80 grid of 16 px patches, merged 2 x 2 into 1,280 placeholder tokens per frame
  (`visual_tokens`, `d3_runtime.py:495-498`). Eight frames are 10,240 image tokens; with the text a status prompt is
  10,805 tokens RGB-only and 10,834 with thermal facts.
- Images arrive at the server as data URLs and go through the strict loader (`load_image(strict=True)`,
  `d3_runtime.py:446-461`: PNG, JPEG or WebP, at most 8 MB and 16 MP, decoded to RGB with no EXIF rotation).
  The training rows are JPEG files read with the same decoder (`load_image` on a path).

**Readout.**

- `D3.image_logits` (`d3_runtime.py:1714-1756`) tokenizes the prompts and processes the images with one processor
  call, giving every question its own copy of the images (`:1729`). On an NVIDIA GPU the forward pass is
  `image_embeddings` (`:1683-1712`: vision tower, image features scattered into the placeholder positions, multimodal
  RoPE positions from `compute_3d_position_ids`) and then `PromptEncoder` (`:985-1044`).
- `PromptEncoder` is where d3 differs from a causal LM: `decision_config.json` says
  `attention_mode: noncausal_full_attention`, so the 16 full-attention layers get a boolean key mask
  `[B, 1, 1, L]` that lets every position see the whole prompt (no causal mask; left padding masked out), while the
  48 Gated DeltaNet layers keep their causal scan with the recurrent padding mask. There is no KV cache.
- The readout takes the final-norm hidden state at the last position (`[:, -1]`, `:1745`), which with left padding is
  the last token of every prompt (the `\n\n` after `</think>`). It is not the LM head: `readout.safetensors` is a
  separate FP32 matrix of shape [255, 5120], one row per answer code, and the logits are `hidden.float() @ readout.T`
  (`:1750-1751`). Rows at or past the question's option count are masked to minus infinity (`:1754-1756`), then
  softmax at temperature 1.0 (`image_probabilities`, `:1758-1771`) and cut to the option count. Row i is the i-th
  code: A, B, C, D for the status options, so `fire` is A and `none` is C.
- The codes and their token ids in `decision_config.json` (A to Z as ids 32 to 57, then two-letter codes) are checked
  against the tokenizer at load time (`answer_codes`, `d3_format.py:89-116`, and `d3_runtime.py:1151-1158`). The token
  ids are not used in the readout itself; they only guarantee each code is one token in the prompt.
- The vision patch embedding runs as a matrix product (`linearize_patch_embed`, `d3_runtime.py:510-532`).
- `d3_fast.py` (fused kernels and graph replay) installs only on ROCm GPUs (`d3_fast.py:28-45`), so the RTX PRO 6000
  deployment takes the plain path above, the one training reproduces.

**Several questions in one request.** They share nothing but the inputs. `_run_images` (`d3_runtime.py:1773-1797`)
runs the questions `batch_size` (8) at a time in request order; each is a separate row of the batch with its own full
prompt and its own copy of the images, left-padded to the longest prompt, one forward pass per row. There is no
shared prefix or KV cache (the noncausal attention would not allow one: the image tokens attend to the question
text). Our requests have two questions; the status prompt is the longer one, so it is served without padding, the
same as a training row (batch of one). fire_visible gets 22 tokens of left padding.

What `train_d3.py` takes from the runtime: `load_processor`, `answer_codes`, `normalize_question`,
`D3.image_text`, the processor call of `D3.image_logits`, `load_image`, `D3.image_embeddings`, `PromptEncoder`,
`linearize_patch_embed`, `sdpa_backends`, `backbone_class`. The only lines it writes itself are the readout product,
the mask and the log-softmax, which are the three lines of `image_logits` and `image_probabilities` above.

## Method

- **LoRA** (peft) with rank 16 and alpha 32 on the language model's linear projections: attention q/k/v/o (16 layers),
  Gated DeltaNet `in_proj_qkv`, `in_proj_z` and `out_proj` (48 layers), and the MLP gate/up/down projections (64
  layers). 400 modules, 108.8M adapter parameters (0.4% of 26.1B). The vision tower, embeddings, norms, the small
  `in_proj_a`/`in_proj_b` gates and the readout stay frozen (`--train-readout` also trains the readout).
- **Loss:** cross-entropy on the target option plus a Brier term (weight 1.0), over the status question's four
  options, computed from the same masked readout softmax the server uses.
- **Optimizer:** AdamW, learning rate 1e-4, 8 rows per step, 10% linear warm-up then cosine decay, gradient clipping at
  1.0, one epoch (53 steps). BF16 base weights, FP32 adapters, the readout in FP32. Gradient checkpointing per decoder
  layer; the vision tower runs without gradients.
- **Before and after:** the held-out rows are scored before the first step and after the last: accuracy, log loss,
  Brier, top-label ECE (10 bins), and the confident errors the cascade cannot catch (top probability at least 0.80,
  not "unclear", wrong), overall and per source, label and thermal / RGB-only.
- **Merge and export:** each adapted weight becomes W + (alpha / r) B A, computed in FP32 and rounded once to BF16. The
  export keeps the Hub layout: the same 11 shard files and `model.safetensors.index.json`, with only the 400 adapted
  tensors changed and every other tensor copied bit for bit; `readout.safetensors`; and every non-weight file the
  runtime reads (`d3_*.py`, `modeling_d3.py`, `pipeline_d3.py`, `decision_config.json`, `config.json`, tokenizer,
  `preprocessor_config.json`, `video_preprocessor_config.json`, `chat_template.jinja`, licence). A new
  `MODEL_MANIFEST.json` lists the hash and size of every file, so the runtime's default package check
  (`verify="fast"`, `d3_runtime.py:858-886`, which `serving/d3/model.py` uses) passes; copying the old manifest would
  fail it. The manifest's `model_name` is `d3-fire-gate`, which the server returns as `model`.
- **Served replay:** the job then loads the package with `D3.from_pretrained` and answers every held-out row the way
  `serving/d3/model.py` does (data URLs, strict loading, both questions), and logs how far those probabilities are from
  the in-training scores (`eval_served.json`). This catches anything the merge or export changed.

Outputs under `$OUTPUT_DIR/d3-fire-gate/` (the job's checkpoint folder): `final/` (the package to serve), `adapter/`, `eval_before.json`,
`eval_after.json`, `eval_served.json`, `train_log.jsonl`.

## Memory and time

| Item | Size |
|---|---|
| Base weights, BF16 (26.09B parameters) | 52.2 GB |
| LoRA adapters FP32 (108.8M) + gradients + AdamW state | 1.7 GB |
| Saved layer inputs, 64 layers x 10,834 tokens x 5,120 x 2 bytes | 7.1 GB |
| One layer recomputed in the backward pass (MLP 17,408 wide, FP32 LoRA inputs, Gated DeltaNet chunks) | about 3 to 6 GB |
| Vision tower on 8 frames (40,960 patches), no gradients, freed before the text layers | a few GB, transient |
| Readout and logits (255 codes, not a 248k vocabulary) | negligible |

That is about 65 to 75 GB at peak, so one 180 GB B200 holds it with room for allocator overhead; an 80 GB H100 might
fit but is too close to rely on. Full attention uses PyTorch SDPA with a boolean mask (the memory-efficient kernel, no
L x L matrix). The merge works one shard at a time in CPU memory (about 10 GB), and the served replay loads the
package again only after the training copy is freed. A rough time budget at about 5 s per training row and 1 to 2 s
per scored row: 35 minutes of training, 10 to 15 minutes of scoring, plus the 54 GB download (cached for later runs)
and the export.

## Run it

```bash
export RECON_DATA_ROOT=...
python training/d3-sft/cut_sycan_1280.py
python training/d3-sft/prepare_rows.py ROWS_DIR
python deploy/assemble.py d3-sft --rows ROWS_DIR     # then start the job as deploy/README.md describes
```

`run.sh` runs anywhere with one 180 GB GPU: it reads `OUTPUT_DIR` (checkpoints), `CACHE_DIR` (model downloads) and the
settings below from the environment. `LR`, `EPOCHS`, `ACCUM`, `LORA_R`, `LORA_ALPHA` and `BRIER` are read by `run.sh`
(the hosted job's config passes them through from the environment it is started from); `EXTRA_ARGS` passes other
`train_d3.py` flags (for example `--max-train-rows 16 --max-eval-rows 8` for a smoke run). The settings above were
fixed before any run, and the held-out scores are reported, not used to pick a run.

## Deploy the result

`deploy/models/d3-ft-rtx6000/config.yaml` is `d3-rtx6000` with one change: instead of mounting the Hub weights at
`/models/d3`, it downloads the job's `rank-0/d3-fire-gate/final` checkpoint folder and points `D3_PATH` at it. Same
`serving/d3/model.py`, same requirements, same GPU and concurrency.

```bash
python deploy/assemble.py d3-ft-rtx6000 --training-job <job id>     # then deploy it as deploy/README.md describes
```

The gateway reaches it as the `d3_ft` gate (`RECON_D3_FT_URL`), with the same request format as d3. It must be asked
in the `full1280` view (`cascade.ask(..., view="full1280")`, `gate_eval.py --view full1280`, `run_monitor.py --view
full1280`), the frame size it was trained on: in the default `full640` view each frame would come to 320 image tokens
instead of 1,280, a size the fine-tune never saw. `d3_rtx` stays a cross-check of the untouched d3.

## Checked without weights

`tests/test_d3_sft.py` runs on CPU with only the package's non-weight files (`D3_PACKAGE_DIR`, default
`$RECON_DATA_ROOT/d3_package`) and skips cleanly without them.

1. Three real rows at 1280 x 1024 (a plot 1 fire window with thermal facts, the same window RGB-only, a plot 1
   no-fire window) go through `train_d3.Renderer` and through the serving path as it runs today: `cascade.ask`
   builds the request from the frames (the HTTP call is intercepted), `serving/d3/model.py` receives it, and
   `d3_runtime` prepares it up to the call that would run the backbone. Asserted equal: the state and questions, the
   decoded pixels of every frame, the token ids, `mm_token_type_ids`, `pixel_values` and `image_grid_thw`; the
   number of image tokens (8 x 1280); the prompt ending and the token the readout reads; the 255 codes and token ids
   on both sides, the A to D order of the status options and the target code.
2. A tiny random Qwen3.5 backbone (3 Gated DeltaNet layers and 1 full-attention layer, one vision block) with the real
   tokenizer, processor and runtime: the training forward pass matches `D3.system_one` (difference about 1e-7); one
   LoRA step gives gradients to adapters only; the exported package keeps the shard layout, changes exactly the
   adapted tensors (each equal to the FP32 merge rounded to BF16), copies every other file byte for byte, passes the
   runtime's full package check, and `D3.from_pretrained` serves it with the same probabilities as the training path
   on the merged weights.

Not checked without the real weights: the actual probabilities, memory and speed of the 27B model, the
flash-linear-attention kernels (the CPU runs use transformers' PyTorch reference for the Gated DeltaNet layers), and
the size of the BF16 merge effect on d3 itself (the job measures it in `eval_served.json`).

## Open points

- **Merge rounding.** An adapter update smaller than half a BF16 step of a weight is lost when merged, and the rest is
  rounded. The served model is therefore not exactly the trained one. The job reports the gap on every held-out row;
  if it is large, the fix is a larger learning rate or rank, not a serving change, since the runtime always loads
  BF16.
- **Training data is small and partly one flight.** 149 windows, 20 of them no-fire, most from one pre-burn flight;
  copies are not new evidence. The same label-follows-the-flight limit as the groundhog recipe applies to Florida.
- **Sycan coverage at 1280.** 6 Sycan fire windows are left out because a frame could not be located in its raw frame
  at a 0.9 match.
- **Library versions.** The job pins the deployment's transformers 5.17.0 and torch 2.11.0; the CPU checks ran with
  transformers 5.18.0 and torch 2.14.1. The processor class name differs between the two (`Qwen2VLImageProcessor`
  here, `...Fast` in the package config); the image tokens and pixel values were identical on both paths in 5.18.0,
  and the job's served replay checks it in 5.17.0.
- **Served view.** The fine-tune only matches its training rows in the `full1280` view (see Deploy the result).
- **Four test sequences are trained on.** FL-A, FL-D, FL-F and FL-N are Florida plot 1, which is training data. A
  before and after comparison on the 20 test sequences reports those four separately and counts only the 16 plot 2
  and Sycan sequences as held out.
- **Thermal facts nearly always mean fire in the training rows.** 77 of the 80 rows with thermal facts in the state are
  fire, because every Florida plot 1 (training) no-fire window is pre-burn and has no TIFFs; the other 3 are Sycan
  no-fire windows. The model could learn "thermal facts present means fire". Held-out results are therefore reported
  separately for RGB-only and thermal rows, and the two held-out no-fire rows with thermal facts (one plot 2
  during-burn window with no pixel at or above 80 C, one Sycan window) are too few to read as evidence either way.
- **Checkpoint path.** The deploy config expects the job's checkpoint folder at `rank-0/d3-fire-gate/final`. The same
  pattern served the groundhog fine-tune (`groundhog-ft-rtx6000`) without change; still check the finished job's
  listing before deploying.
