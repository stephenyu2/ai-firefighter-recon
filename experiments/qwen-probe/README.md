# Qwen3.8-27B flames probe: untouched against fine-tuned

Two scripts that compare the untouched Qwen3.8-27B with the flames-probe fine-tune from `training/qwen-probe/`, both
served by the same vLLM setup and reached through the gateway. Neither has been run yet: the fine-tune has not been
trained or deployed.

By Spencer Theissen-Vang.

| Script | What it asks | Output |
|---|---|---|
| `probe_eval.py` | The deeper look's flames question (`tools.decide`, `flames_visible`, observer guidance as system message, the frame at 640 x 512) on all 696 held-out labeled frames: Florida plot 2 (500 fire, 108 no fire) and the Sycan test groups (55 fire, 33 no fire). None was trained on | `results/probes.jsonl` (route, frame id, plot, phase, label, hot fraction, probability of yes, answer, coverage, raw top log-probs), `results/probes_summary.json` |
| `deep_look_eval.py` | The whole deeper look (`cascade.deep_look`: probes on every frame, planner, writeup, policy checks) on the 20 test sequences, with the decision model's first answer taken from the recorded `groundhog_ft_tiles@tiles16q60` gate run in `../burn-monitor/results/gates.jsonl`, so both routes see the same gate evidence | `results/deep_look.jsonl` (final status against truth per sequence, the status the cascade would have returned, the LLM's own and the measured status), full agent runs in `results/deep_look_runs/`, `results/deep_look_summary.json` |

`probe_eval.py` summary, per route: accuracy, balanced accuracy, AUROC (on log P(A) minus log P(B)), log loss, ECE,
false alarms on no-fire frames, and recall on small fires (fire frames with 0 < hot fraction < 0.5%, the bucket of
`../gateway-model-trials/frame_eval.py`) and large fires, overall and per source; plus how many frames only one route
gets right. The definitions are the ones the training job uses for its held-out rows (`train_qwen_probe.binary_metrics`).
`PROBE_POSTBURN=1` adds the 116 unlabeled plot 2 post-burn frames and reports only the share called fire there.

`deep_look_eval.py` summary, per route: sequences right for the deeper look and for the cascade as a whole, split into
fire and no fire, and into the 16 held-out sequences and the 4 Florida plot 1 ones (FL-A, FL-D, FL-F, FL-N), whose
frames the fine-tune trained on; plus the sequences whose status changed between routes.

## Run

```bash
source ../gateway-model-trials/gateway_env.sh    # RECON_LLM_URL, RECON_CLASSIFIER_URL, RECON_GATEWAY_KEY
python probe_eval.py                              # both routes, then the summary
python deep_look_eval.py
```

Routes are gateway model names: `PROBE_BASE_MODEL` (default `qwen38-27b-bf16`) and `PROBE_LORA_MODEL` (default
`qwen38-27b-probe-lora`, added to `gateway/litellm/config.example.yaml`), or names on the command line
(`python probe_eval.py run qwen38-27b-bf16`). Both scripts send one request at a time, because vLLM log-probs can shift
with batch composition, and skip what is already in their results file, so an interrupted run resumes. `summary` alone
rebuilds the summary. Images are read from `RECON_DATA_ROOT`. Importing either script makes no network call.
