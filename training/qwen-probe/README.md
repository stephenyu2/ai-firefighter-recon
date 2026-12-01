# Fine-tuning Qwen3.8-27B for the deeper look's flames check

When the decision model is unsure, the cascade's deeper look (`recon_gateway.cascade.deep_look`) asks Qwen3.8-27B
about every frame of the window, one frame per request: "Are flames or glowing fire visible in this aerial image?",
answered as a letter and read from the log-probs of the first generated token. In the frame trials with the guidance
(`experiments/gateway-model-trials/results/frames_v2b_qwen38-27b-bf16+guide.csv`) the untouched BF16 model never called
fire on a no-fire frame, but answered "no" on 10 of 40 large Florida fires, 15 of 40 small ones and 31 of 40 Sycan fire
frames. This folder fine-tunes Qwen3.8-27B
with LoRA on exactly that request, on our own frames, and merges the adapters into the BF16 weights so that the existing
vLLM setup serves the result unchanged: same image, same flags, same served name, only the weights differ.

By Spencer Theissen-Vang.

## Status

The recipe is built and checked on CPU without the weights (see "Checked without weights"). No training job has been
started and nothing has been deployed, so there are no results yet. The settings below were fixed before any run.

## Files

| File | What it does |
|---|---|
| `prepare_rows.py` | One row per frame from groundhog's split, with the exact request the deeper look sends; writes `train.jsonl`, `test.jsonl`, `img/`, `stats.json` |
| `train_qwen_probe.py` | Held-out scoring before and after, LoRA training, the PEFT adapter, the merged model in the Hub layout, and a re-score of the merged copy |
| `run.sh` | The training run: reads `OUTPUT_DIR`, `CACHE_DIR` and the settings from the environment (the hosted job's config is in `deploy/training/qwen-probe/`; one B200 by default) |
| `../../experiments/qwen-probe/` | `probe_eval.py` (every held-out frame through the gateway, untouched against fine-tuned) and `deep_look_eval.py` (the full deeper look on the 20 test sequences) |
| `../../tests/test_qwen_probe.py` | CPU checks that need no weights |

## What it trains on, and what is held out

The split is groundhog's (`training/groundhog-sft/prepare_rows.py`, `split_frames`, imported, not copied), applied per
frame instead of per 8-frame window:

- **Training:** Florida plot 1 (pre-burn and during-burn) and the Sycan flights with no test group.
- **Held out, never trained on:** every Florida plot 2 frame with a label and every Sycan test-group frame. Sycan
  frames from the same flights as a test group, or within 120 s of one, are in neither set (291 frames).
- **Labels:** Florida y = 1 (a pixel at or above 80 C in the frame's Celsius TIFF) is "A" (yes); y = 0 (pre-burn, or a
  plot 2 during-burn frame with no pixel at or above 80 C) is "B" (no). Sycan's per-frame Fire / No Fire label likewise.
  Post-burn and plot 3 frames (y = -1) have no label and are left out. Only `flames_visible` is trained; the smoke
  question has no labels.
- **Images:** copy 0 of every frame and every held-out row is written from `Frame.rgb_b64(max_side=640)` itself, so it is
  the served JPEG byte for byte (640 x 512, quality 90). Other copies use groundhog's per-frame augmentation (`draw_params`,
  `augment`: a flip or 180 degree rotation, mild brightness and contrast, sometimes a slight blur or a
  downscale-upscale, JPEG quality 60 to 95; no colour shifts, no crops).
- **Balance:** fire frames get 2 copies (groundhog's `FIRE_COPIES`), no-fire frames 8 (enough to balance would be 15;
  groundhog's cap `MAX_NONE_COPIES` is 8).

Counts from our data:

| | Frames | Rows |
|---|---|---|
| Training, Florida plot 1 fire | 297 | 594 |
| Training, Florida plot 1 pre-burn (no fire) | 83 | 664 |
| Training, Sycan fire | 351 | 702 |
| Training, Sycan no fire | 8 | 64 |
| **Training total** | **739** | **2,024** (1,296 "A", 728 "B") |
| Held out, Florida plot 2 during-burn fire | 500 | 500 |
| Held out, Florida plot 2 pre-burn | 87 | 87 |
| Held out, Florida plot 2 during-burn, no pixel at or above 80 C | 21 | 21 |
| Held out, Sycan test groups fire / no fire | 55 / 33 | 88 |
| **Held out total** | **696** | **696** (555 fire, 141 no fire; 160 small fires) |

The rows take 244 MB. A small fire is a fire frame with 0 < hot fraction < 0.5% (the share of the thermal view at or
above 80 C, `frac_gt80` in the indexes): the "small" bucket of `experiments/gateway-model-trials/frame_eval.py`.

## How the training prompt stays the served prompt

`prepare_rows.py` does not write the prompt itself: it calls `tools.decide` with a recording client and stores the
system text, the user text and the request parameters it sends. `train_qwen_probe.py` turns each row back into that
request and renders it the way vLLM 0.31.0 does. The request, from the repo:

- `cascade.deep_look` runs `agent.run(..., guidance="decide", probe_all=True)` (`src/recon_gateway/cascade.py:136`).
  `guidance_flags("decide")` turns the guidance on for `decide` only (`src/recon_gateway/agent.py:48-55`), so every
  fixed probe on every frame (`agent.py:183-184`) and every planner probe (`agent.py:151`, `:190`) sends
  `prompts.WATCH_FOR` (`src/recon_gateway/prompts.py:6-27`) as the system message.
- `tools.decide` encodes the frame with `frame.rgb_b64(max_side=640)` (`src/recon_gateway/tools.py:219`): decode, shrink
  to fit 640 (never enlarged), JPEG quality 90 (`src/recon_gateway/sequence.py:23-32`). It sends one request per
  question (`tools.py:220-227`): the system message, then one user turn with the image as a `data:image/jpeg;base64,`
  URL followed by the text `Are flames or glowing fire visible in this aerial image?\nA. yes\nB. no\nAnswer with only the
  letter.` (`tools.py:186`, `:224-226`), with `max_tokens=1, logprobs=True, top_logprobs=20` (`tools.py:227`),
  temperature 0 and a fixed seed (`tools.py:55`).
- The gateway adds `chat_template_kwargs.enable_thinking=false` to every Qwen3.8 route
  (`gateway/litellm/config.example.yaml:11-13`). The answer is `score_options` on the first token's top 20 log-probs
  (`tools.py:228-230`, `:194-212`): a token counts for an option when, stripped of spaces and a trailing `.`, `)` or
  `:`, it is that option's letter.
- The server is vLLM 0.31.0 serving `Qwen/Qwen3.8-27B` at `1d4bf0f2` under that name, with `--reasoning-parser qwen3`
  and `--max-logprobs 20` (`deploy/models/llm-qwen38-27b-bf16/config.yaml:15-33`, `serving/README.md`).

What vLLM 0.31.0 does with it (file:line in the vLLM source at tag `v0.31.0`):

- **Content format.** The Qwen3.8 chat template loops over message content inside its `render_content` macro, and vLLM
  follows macro arguments bound to `message.content` (`vllm/renderers/hf.py:403-474`), so it detects the "openai"
  content format (`hf.py:488-507`; it logs "Detected the chat template content format to be 'openai'" at start,
  `hf.py:645-650`). A string content becomes one text part (`vllm/entrypoints/chat_utils.py:2020-2021`), a text part
  stays `{"type": "text", "text": ...}` (`chat_utils.py:1909-1912`) and an image_url part becomes `{"type": "image"}`
  (`chat_utils.py:1984-1992`). The "string" format would instead put the image placeholder in front of the text with a
  `\n` between them (`chat_utils.py:1568-1622`), one token more; the CPU check shows that difference.
- **Template.** The tokenizer applies the template with the request's `chat_template_kwargs` and tokenizes it
  (`hf.py:816-830`). In the template at `1d4bf0f2`, an image renders as `<|vision_start|><|image_pad|><|vision_end|>`
  directly before the text (`chat_template.jinja:18`, `:31`); no reasoning instructions are added when thinking is off
  (`:45-56`); the system turn is the trimmed guidance (`:77-80`); and the prompt ends with
  `<|im_start|>assistant\n<think>\n\n</think>\n\n` (`:163-166`).
- **Image.** The data URL is decoded with PIL, EXIF orientation applied, converted to RGB
  (`vllm/multimodal/media/image.py:79-101`, `vllm/multimodal/image.py:21-25`). The served JPEGs carry no EXIF. The
  processor keeps 640 x 512 as is (a multiple of 32, inside 65,536 to 16,777,216 pixels in `preprocessor_config.json`):
  32 x 40 patches of 16 px, merged 2 x 2, so the one placeholder becomes 320 image tokens. A whole prompt is 750 tokens.
- **Log-probs.** vLLM returns raw log-probs (`logprobs_mode` defaults to `raw_logprobs`, `vllm/config/model.py:259`):
  a log-softmax over the full vocabulary of the model's logits at the first generated position. Each top token is
  given as `tokenizer.decode([id])` (`vllm/tokenizers/detokenizer_utils.py:143-170`). "A" and "B" are single tokens
  (ids 32 and 33); " A" (357) and "A." also count for "A" in `score_options`. Recorded runs of the untouched model show
  the option letters holding at least 0.9998 of the probability mass on every one of the 240 frames
  (`experiments/gateway-model-trials/results/frames_v2b_qwen38-27b-bf16+guide.csv`).

So the trainer:

- rebuilds the request messages from the row (`request_messages`), converts them as vLLM does (`vllm_conversation`),
  decodes the image as vLLM does (`load_data_url`), renders with the processor's own chat template
  (`add_generation_prompt=True, enable_thinking=False`) and runs the processor on the text and the image;
- loads the class named in `config.json` (`Qwen3_5ForConditionalGeneration`, the layout vLLM loads) and takes the
  log-softmax over the full vocabulary at the last prompt position as the first token's distribution;
- scores held-out rows with the gateway's own `score_options` (it imports `src/recon_gateway/tools.py`; the hosted job
  ships it as `recon_gateway_tools.py`) on the top 20 tokens decoded the same way.

## Method

Settings fixed before any run, not to be changed after seeing results (`PREREGISTERED` in `train_qwen_probe.py`):

- **LoRA** (peft) rank 16, alpha 32, dropout 0.05, on every linear projection of the language model's 64 decoder
  layers: attention q/k/v/o in the 16 full-attention layers; `in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b` and
  `out_proj` in the 48 Gated DeltaNet layers; MLP gate/up/down in all 64. 496 modules, 116,727,808 adapter parameters
  (0.43% of 27.36B). The vision tower, embeddings, norms, `lm_head` and the multi-token-prediction weights stay frozen.
- **Loss:** cross-entropy of the target letter's token over the full vocabulary at the first generated position (the
  distribution the server's log-probs come from), averaged over the rows of a step.
- **Optimizer:** AdamW, learning rate 2e-5, 16 rows per step, 3% linear warm-up then cosine decay to 0, gradient
  clipping at 1.0, one epoch: 127 steps (the last has 8 rows), 4 of them warm-up. BF16 base weights, FP32 adapters,
  SDPA attention, gradient checkpointing; the vision tower runs without gradients. One row per forward pass, so there
  is no padding.
- **Before and after:** every held-out row is scored before the first step and after the last, two ways: as served
  (`score_options` on the top 20 tokens: the probability of yes among the option letters, and the answer, which is none
  when the letters hold under half the mass) and as a two-way softmax over the "A" and "B" logits. Reported overall, for
  small fires, large fires and per source: accuracy (a missing answer counts as wrong), balanced accuracy, recall on
  fire, false alarms on no-fire frames, AUROC, log loss and top-label ECE (10 bins). `eval_after.json` records the
  settings and whether they were the fixed ones.
- **Merge and export:** each adapted weight becomes W + (alpha / r) B A, computed in FP32 and rounded once to BF16. The
  export keeps the Hub layout: the same 18 shard files and `model.safetensors.index.json`, with only the 496 adapted
  tensors changed and every other tensor (the vision tower, embeddings, norms, `lm_head`, the 15 `mtp.*` tensors)
  written unchanged, and every non-weight file copied (`config.json`, `generation_config.json`, tokenizer files,
  `preprocessor_config.json`, `video_preprocessor_config.json`, `chat_template.jinja`, licence, README, `crc32.txt`).
  The adapters are also saved in PEFT's format (`adapter/`). The merged copy is then loaded again and every held-out
  row re-scored (`eval_merged.json`, and the gap to the adapted model in `merge.json`).

Outputs under `$OUTPUT_DIR/qwen-probe/`: `final/` (the model to serve), `adapter/`, `eval_before.json`,
`eval_after.json`, `eval_merged.json`, `merge.json`, `train_log.jsonl`.

## Memory and time

| Item | Size |
|---|---|
| Base weights loaded, BF16 (27.36B parameters; the `mtp.*` tensors are not loaded) | 54.7 GB |
| LoRA adapters FP32 (116.7M) + gradients + AdamW state | 1.9 GB |
| Saved layer inputs, 64 layers x 750 tokens x 5,120 x 2 bytes | 0.5 GB |
| One layer recomputed in the backward pass, FP32 LoRA inputs, the vision tower on 1,280 patches | well under 2 GB |
| Logits at one position (248,320 FP32) | 1 MB |

About 57 to 60 GB at peak, so one B200 (180 GB) has ample room and one 80 GB H100 fits with about 20 GB to spare.
The merge works one shard at a time in CPU memory (at most 4 GB per shard). Disk: 55.6 GB for the download (cached for
later runs), 55.6 GB for `final/`, 0.5 GB for the adapter.

Time is an estimate, not a measurement. One training row is about 110 TFLOP (forward, recomputed forward and backward
over the 24.4B parameters of the decoder layers and 750 tokens). At 0.5 to 1 s per row on a B200 that is 17 to 35 minutes for 2,024
rows; scoring 696 held-out rows three times takes a few minutes each. With the download (first run only), the merge
and the reload, about 1 to 1.5 hours on one B200, and roughly twice the training time on one H100.

## Run it

On a GPU node of your own, `scripts/runbook/35_qwen_probe.sh` builds the same job folder and runs it with Docker
(see [`docs/runbook.md`](../../docs/runbook.md)). By hand:

```bash
export RECON_DATA_ROOT=...
python training/qwen-probe/prepare_rows.py ROWS_DIR
python deploy/assemble.py qwen-probe --rows ROWS_DIR     # then start the job as deploy/README.md describes
```

`run.sh` runs anywhere with one GPU of 80 GB or more: it reads `OUTPUT_DIR` (checkpoints) and `CACHE_DIR` (model
downloads), pins transformers 5.17.0 (the newest release vLLM 0.31.0 accepts, `requirements/common.txt:10`:
`>=5.10.4, <5.18.0`, and the version the d3 job trained the same architecture with) and peft 0.21.1, and downloads
`Qwen/Qwen3.8-27B` at the revision the BF16 deployment serves. `LR`, `EPOCHS`, `ROWS_PER_STEP`, `WARMUP`, `LORA_R`,
`LORA_ALPHA` and `LORA_DROPOUT` default to the fixed settings; `EXTRA_ARGS` passes other flags (for example
`--max-train-rows 32 --max-eval-rows 16` for a smoke run, which is then marked as not the fixed settings).

## Serve and evaluate it

`deploy/models/llm-qwen38-27b-probe-lora/config.yaml` is the BF16 config with one change: instead of pulling the Hub
weights it downloads the job's `rank-0/qwen-probe/final` folder and serves that path. Same vLLM image, same flags, same
served name `Qwen/Qwen3.8-27B`, same GPU. The gateway reaches it as the route `qwen38-27b-probe-lora`
(`gateway/litellm/config.example.yaml`), with thinking off like the other Qwen3.8 routes. Run `check_routes.py` on the
new route first (gateway/README.md): the fine-tune also serves the planner and the writeup.

Then, from `experiments/qwen-probe/`: `probe_eval.py` asks the flames question on every held-out frame through both
routes, and `deep_look_eval.py` runs the whole deeper look on the 20 test sequences with the same recorded gate answers
for both routes (see that folder's README).

## Checked without weights

`tests/test_qwen_probe.py` runs on CPU with the checkpoint's non-weight files (`QWEN_META_DIR`, default
`$RECON_DATA_ROOT/qwen38_meta`: `config.json`, the index, tokenizer, processor and chat template files at `1d4bf0f2`)
and skips those parts cleanly without them.

1. `cascade.deep_look` on a small window with the HTTP client stubbed: its flames requests equal the rows' system text,
   user text and parameters, frame by frame.
2. Three real rows (a plot 1 fire frame, a plot 1 pre-burn frame, a Sycan test-group frame): the training path and the
   request `tools.decide` builds from the frame file, rendered the way vLLM does, give identical token ids (750),
   identical pixel values and image grid (`[1, 32, 40]`), 320 image tokens, the same prompt ending, and the stored JPEG
   equals the served one byte for byte. The "string" content format and a request without `enable_thinking=false` each
   give different tokens. "A" and "B" are single tokens 32 and 33.
3. The full-size model built on the meta device: 496 adapted modules, 116,727,808 adapter parameters, every adapted
   weight's key in the Hub index, and the only Hub tensors the model does not load are the 15 `mtp.*` ones.
4. A tiny random model of the same class (3 Gated DeltaNet layers, 1 full-attention layer, one vision block) with the
   real tokenizer, processor and chat template, in the Hub layout with a stand-in `mtp` tensor: one LoRA step gives
   gradients to adapters only; the PEFT adapter reproduces the adapted model when loaded with peft; the export keeps the
   shard files, keys, metadata and dtypes, changes exactly the adapted tensors (each equal to the FP32 merge rounded to
   BF16), and copies every other tensor and file unchanged; reloaded, it gives the adapted model's answers up to the
   BF16 rounding of the merge.
5. `deploy/assemble.py` refuses rows whose system text, question, parameters, target or image no longer match; the
   deployment config has exactly the BF16 config's flags and served name; the experiment scripts make no request on
   import.

A CPU smoke run of the whole `main()` on the tiny model with real rows wrote every output above.

Not checked without the real weights and vLLM: the actual probabilities, memory and speed of the 27B model; vLLM's own
image preprocessing and multimodal position ids (the check follows vLLM's source but does not run vLLM); and the size
of the BF16 merge effect on this model (the job measures it in `eval_merged.json`).

## Open risks

- **One model for the whole deeper look.** The merged weights also answer `smoke_visible`, plan the extra probes with
  tool calls and write the JSON brief. LoRA at this rate for 127 steps should leave those mostly intact, but only the
  flames question is trained. The flames answers also feed the measurement rule (`brief.evidence_status`), so a shift
  there changes policy corrections. `deep_look_eval.py` runs the whole pass to catch this, and `check_routes.py` must
  pass on the new route.
- **Labels from thermal, input from RGB.** A frame is "fire" when a pixel reaches 80 C, even if the fire is not visible
  in the RGB frame. The model can be pushed to say "yes" on frames that look like no fire, or to learn burned ground as
  a shortcut (the d3 fine-tune called fire on every post-burn window). Post-burn frames have no label, so the held-out
  scores do not show it; `probe_eval.py` with `PROBE_POSTBURN=1` reports the share of plot 2 post-burn frames called fire.
- **Few distinct no-fire frames.** 91 training no-fire frames, 83 of them from one pre-burn flight. The 8 copies each are
  the same frames seen differently, not new evidence.
- **Merge rounding.** The server loads BF16, so an adapter update smaller than half a BF16 step is lost and the rest is
  rounded. The d3 fine-tune moved one held-out row by up to 0.32 when merged. The job reports the gap on every held-out
  row. vLLM 0.31.0 also lists LoRA packing for this class (`vllm/model_executor/models/qwen3_5.py:483-486`), so the
  saved adapter could be served unmerged with `--enable-lora` if the gap is large, at the cost of changing the
  served flags and the model name the gateway sends.
- **Library versions.** The CPU checks ran with transformers 5.18.0; the job pins 5.17.0; the vLLM 0.31.0 image has its
  own version in the allowed range. The processor config names `Qwen2VLImageProcessorFast`; the image is not resized
  at 640 x 512, so only the normalization path could differ, by float rounding.
- **Kernels.** Training uses flash-linear-attention for the Gated DeltaNet layers and PyTorch SDPA; vLLM has its own
  kernels and multimodal RoPE code. Small numerical differences are expected; the held-out scores through the served
  route (`probe_eval.py`) are the numbers that count.
- **Nothing special should be needed for vLLM to load the merged model.** It has the same `config.json` (architecture
  `Qwen3_5ForConditionalGeneration`), the same tensor names, shapes and dtypes and the same tokenizer, template and
  generation config; vLLM skips the `mtp.*` tensors as it does for the Hub copy (`qwen3_5.py:478-481`). The differences
  are the path (`vllm serve` reads the downloaded checkpoint folder) and that 55.6 GB come from the job's checkpoint
  store instead of Hugging Face. Check the finished job's listing for `rank-0/qwen-probe/final` before deploying, and
  that the startup log reports the "openai" content format.
- **Four test sequences are trained on.** FL-A, FL-D, FL-F and FL-N are Florida plot 1. `deep_look_eval.py` reports
  them apart from the 16 held-out sequences.
