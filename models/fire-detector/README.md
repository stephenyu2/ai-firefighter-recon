# Fire detector: DINOv2-B with LoRA, trained on a laptop CPU

By Spencer Theissen-Vang.

The fire/no-fire detector the fire classifier serves as `dinov2_lora` (`serving/fire_classifier`). It reads one RGB
frame and returns a fire probability. The container stack copies this folder into `weights/detector/detector/` in
step 1 (`scripts/docker/1_get_weights.sh`).

| File | What it is |
|---|---|
| `adapter/` | LoRA adapter for `facebook/dinov2-base` (rank 16 on the query and value projections, 2.3 MB) |
| `head.pt` | Linear head on the concatenated CLS token and mean patch token |
| `serving_config.json` | Base model, input size (308 x 252), normalization and the two thresholds |
| `results/` | Cross-validation scores from the same run (summary and one row per frame) |

The base model (`facebook/dinov2-base`) is downloaded from Hugging Face at load time; it is not in this folder.

## How I trained it

`training/flame3-lora/train_cv.py dinov2b_lora_strongaug` on all 738 frames of the FLAME 3 CV subset (Sycan Marsh),
8 epochs, batch 16, learning rate 3e-4, strong augmentation, in FP32 on a laptop CPU (Apple M5 Pro, no GPU). The whole
protocol (purged 5-fold CV, the day holdout and this final checkpoint) took about 95 minutes and 3.3 GB of memory.

```bash
cd training/flame3-lora
DEV=cpu RECON_DATA_ROOT=/path/to/data OUTPUT_DIR=/path/to/out python train_cv.py dinov2b_lora_strongaug
# the checkpoint is $OUTPUT_DIR/final_dinov2b_lora_strongaug/
```

## Results

Scored on frames the model did not train on in each split (`results/summary.csv`):

| Protocol | Frames | Recall at 0.5 | False alarms | Missed fires | Small-fire recall | ROC AUC |
|---|---|---|---|---|---|---|
| Purged 5-fold CV (30 s purge around each test window) | 738 | 0.994 | 0 | 4 | 0.945 | 0.998 |
| Day holdout (every frame has fire) | 364 | 0.995 | 0 | 2 | 1.00 | n/a |

The recall-98 threshold from this run's CV scores is 0.551; the server uses the lower of it and 0.5, so 0.5.

## Limits

- Trained and scored on one site (Sycan Marsh). On the unseen Florida burn the earlier detector of the same recipe
  missed small fires the thermal camera saw (see `experiments/full-burn-benchmark`); thermal stays the authority when
  it exists.
- RGB only. Thermal frames go through the thermal tools, not this model.

## Data

FLAME 3 CV subset (Sycan Marsh), MIT license. Cite: Hopkins et al., *FLAME 3 Dataset: Unleashing the Power of
Radiometric Thermal UAV Imagery for Wildfire Management*, arXiv:2412.02831 (2024).
