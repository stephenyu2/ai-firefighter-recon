# Burn monitor: the cascade over a whole burn, live direction and an end-of-burn report

By Spencer Theissen-Vang.

This folder runs the decision-model cascade window by window over the recorded Florida burn and the 20 test
sequences, the way it would run during a live flight (`src/recon_gateway/monitor.py`; the flow is drawn in
`docs/gateway.md`). For every 8-frame window it makes the fire call, and when the call is fire it measures the spread
direction; it sends alerts, and when a flight ends it writes an end-of-burn report. It also holds the gate comparisons
that decided which decision model and which image view the monitor uses.

**Which gate to run.** The default gate is untouched d3 at 1280 x 1024 (18 of 20 test sequences, 118 of 123 burn
windows on the gate alone), which is what the container stack serves. The fine-tuned groundhog-1 rows below are
experiment results: its weights are not released, and `scripts/runbook/30_groundhog.sh` retrains it on your own GPUs.

## What I changed, and what it did

| Change | Effect on the held-out data (Florida plot 2 and the Sycan test sequences) |
|---|---|
| Show the gate sharper images: 1280 x 1024 frames for d3, 16 tiles (`tiles16`) for groundhog and bison | d3: 15 to 18 of 20 test sequences right; small RGB-only fires found 2 to 5 of 7. groundhog: 12 to 17; bison: 14 to 18 |
| Fine-tune groundhog-1 in the tiles16 view (`training/groundhog-sft`) | 17 to 18 of 20; burn windows right 105 to 118 of 123, equal to d3 at 1280 and above d3 as the cascade used it before (116) |
| Fine-tune d3 at 1280 (`training/d3-sft`) | Every burn window with ground truth right (123 of 123), but it calls fire on every post-burn window (32 of 32) and became overconfident (it accepts every held-out row; confident errors on the held-out rows 4 to 6): not used |
| Fire detected, then direction: every window called fire runs the burn tracker | A direction update on every fire window instead of every 5 minutes |
| Thermal check in the 0.80 rule: a call other than fire is not accepted while the thermal camera saw pixels at or above 80 C | groundhog's 5 confident burn errors (a few hot pixels, called "no fire" at 0.95 to 1.00) go to the deeper look instead; no effect on d3 or bison. Added after looking at those errors |
| End-of-burn report and direction tracker | See the full workflow below |

## The gate alone

`gate_eval.py` asks each decision model the cascade's status question on every window, with the same cached thermal
facts, and scores the call before any escalation. "Confident errors" are calls the 0.80 rule would accept that are
wrong: the cascade never looks at those again. The burn has 170 windows; 123 have ground truth (during-burn fire from
the thermal camera, pre-burn no fire), and 91 are on held-out plot 2.

| Gate and view | Tests right (of 20) | Held-out tests (of 16) | Small RGB-only fires (of 7) | Confident errors, tests | Burn right (of 123) | Plot 2 right (of 76) | Confident errors, burn (with the thermal check) |
|---|---|---|---|---|---|---|---|
| d3, 640 frames (the gate before this work) | 15 | 11 | 2 | 3 | 116 | 69 | 0 (0) |
| d3, 1280 frames | 18 | 14 | 5 | 1 | 118 | 71 | 0 (0) |
| bison, 640 frames | 14 | 10 | 1 | 0 | 115 | 68 | 0 (0) |
| bison, tiles16 | 18 | 14 | 5 | 0 | **120** | **73** | 0 (0) |
| groundhog, untouched, 640 frames | 12 | 8 | 0 | 6 | 88 | 45 | 14 (0) |
| groundhog, untouched, tiles16 | 17 | 13 | 4 | 2 | 105 | 60 | 5 (0) |
| groundhog, fine-tuned in tiles16 | 18 | 14 | 5 | 2 | 118 | 71 | 5 (0) |
| d3, fine-tuned at 1280 (not used) | 18 | 14 | 5 | 2 | 123 | 76 | 0 (0) |

(groundhog untouched here is the copy on our own GPU, served the same way as the fine-tune; the hosted copy scores
within two windows of it.) Four of the 20 test sequences (FL-A, FL-D, FL-F, FL-N) are on plot 1, which the groundhog
fine-tune trained on; the held-out column leaves them out. `results/summary.json` has every table, including the
partial ones by burn phase.

**Why the view matters.** groundhog and bison resize every image to one budget of about 560 image tokens (about 1260 x
1010 pixels inside the model), so a whole 640 frame is enlarged and blurry, and a sharper whole frame gets no more
tokens: at 1280 x 1024 both read exactly 5,722 input tokens per window and their answers barely moved. Cutting frames
1, 3, 5 and 7 into four tiles each gives every quarter frame the full budget (16 images, about 10,400 tokens). d3 turns
more pixels into more tokens, so whole 1280 frames are enough for it (21,600 tokens per window, about 8 s against 2 s).
The larger copies are cut from the original 8000 x 6000 (Florida) and 4000 x 3000 (Sycan) frames by `prep_hires.py`.

## The full workflow

`run_monitor.py` feeds the monitor one window at a time: each Florida plot is one burn (pre-burn, during-burn and
post-burn flights in capture order), and each test sequence is a burn of one window. The decision model also answers
`next_action` in the same request (continue, look_closer, track_spread, alert). The deeper look is Qwen3.8-27B with its
own decide and finish tool calls; the reports are written by Qwen under a strict schema and checked by code.

| | groundhog fine-tuned, tiles16 | bison, tiles16 |
|---|---|---|
| Burn windows right (of 123 with ground truth) | **123** | **123** |
| Held-out plot 2 right (of 76) | **76** | **76** |
| Test sequences right (of 20) | 18 | 17 |
| Windows without ground truth called fire (of 47: 32 post-burn, 15 plot 3) | 14, all post-burn | 12, all post-burn |
| Windows decided by the decision model / by the deeper look | 155 / 15 | 87 / 83 |
| Deeper looks that failed | 0 | 0 |
| Direction updates / with a named direction | 120 / 55 | 114 / 55 |
| Alerts sent | 6 | 5 |
| End-of-burn reports written by the model (of 8) | 8 | 8 |
| Median seconds per window / whole burn | 6.8 / 32 min | 7.8 / 81 min |
| GPU for the gate | one RTX PRO 6000 (ours) | hosted API |

Both got every burn window with ground truth right. With the fine-tuned groundhog the 5 tiny-fire windows it was sure
were "no fire" went to the deeper look through the thermal check, and the deeper look called them fire; it decided
the other 155 windows itself, so the burn took 32 minutes. bison hedges more (it sent 83 windows to the deeper look),
which costs time (81 minutes) but not accuracy on the burn. On the test sequences the fine-tuned groundhog missed
FL-H and FL-I at full confidence, so they never reached the deeper look; bison sent both to the deeper look, which
also said "no fire", and it lost FL-J the same way (bison leaned fire at 0.71, the deeper look said "no fire"). The
deeper look reads the 640 x 512 frames, where these fires are a few pixels, so for small RGB-only fires it is now the
weaker step. Its reports read like the plot 2 one in `results/monitor/burn-groundhog_ft_tiles-tiles16/reports/`: per
flight facts, a timeline of real clock times, spread in frame terms ("toward top of frame"), and the limits of what
was observed.

**Direction.** The tracker compares 8 frames spread over the last 10 minutes of the flight (at least 5), after
removing camera motion. On the burn it named a direction in about half of its updates; the rest are "unclear" (the
camera moved too much or the thermal history was too short) or "no clear movement". On single-window test sequences
there is never enough history, which is why no direction is named there.

## Limits

- **One burn, one site.** Plot 2 is an unseen plot of the same burn, day and camera as plot 1.
- **Post-burn calls are not scored.** Post-burn frames have no thermal truth. The fine-tuned groundhog and bison call
  fire on many of them where d3 does not; the frames I looked at show burned ground and some smoke. In the training
  data burned ground appears only in fire windows (every Florida no-fire window is pre-burn), so the fine-tune has
  partly learned "burned ground means fire".
- **The thermal check was added after seeing the errors it fixes,** so the burn numbers with it are not a clean
  held-out result; the gate table shows both.
- **Two small RGB-only fires (FL-H, FL-I) are still missed** by every gate, and the deeper look (Qwen on the 640
  frames) does not recover them; it also overturned bison's correct lean on FL-J. Giving the deeper look the same
  sharper view as the gate is the next step I would take.
- **The gate's confidence matters as much as its accuracy.** Both fine-tunes became more accurate and more certain.
  The d3 fine-tune is the clearest case: it scores every burn window with ground truth right, but it also calls fire
  on all 32 post-burn windows (untouched d3: 3), it accepts every held-out row, and it lost the hedging that sends hard
  windows to the deeper look. It learned the shortcut in the training labels too well, so it is not used.

## Files

| File | What it does |
|---|---|
| `florida.py` | The Florida burn as time-ordered 8-frame windows with real capture times |
| `prep_hires.py` | 1280 x 1024 and 2560 x 2048 copies of the frames, cut like the 640 ones (Sycan boxes found by template matching) |
| `gate_eval.py` | The gate alone, any decision model, `--view full640, full1280 or tiles16`; appends to `results/gates.jsonl` |
| `run_monitor.py` | The full workflow on the burn or the tests; writes `results/monitor/<run>/updates.jsonl`, `reports.jsonl`, `reports/*.md` |
| `summarize.py` | Every number above, from the results, into `results/summary.json` |

`results/monitor/burn-bison` and `tests-bison` are the first full-workflow run (bison on 640 frames, direction on a
5-minute timer), kept for comparison; the final runs are the `-tiles16` folders.

## Reproduce

```bash
export RECON_DATA_ROOT=...      # plus the gate, classifier and LLM endpoints (see the gateway README)
python prep_hires.py && python prep_hires.py --width 2560
python gate_eval.py tests d3 bison groundhog_self --view tiles16     # and burn; --view full1280 for d3
python run_monitor.py burn groundhog_ft_tiles --view tiles16 && python run_monitor.py tests groundhog_ft_tiles --view tiles16
python summarize.py burn-groundhog_ft_tiles-tiles16 tests-groundhog_ft_tiles-tiles16 burn-bison-tiles16 tests-bison-tiles16
```
