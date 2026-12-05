# Burn windows: first frame and thermal overlay

The first drone frame of every 8-frame window of the two FLAME 3 burns this project uses, with the thermal camera's
hot pixels drawn on top. Both burns are cut the same way: consecutive 8-frame windows in capture order, with a
trailing window of fewer than 4 frames skipped.

| Burn | Folder | Windows | Labels | With an overlay | Size |
|---|---|---|---|---|---|
| Hanna Hammock, Florida (FLAME 3 NADIR, plots 1 to 3) | `hanna-hammock/` | 170 | 101 fire, 22 no fire, 47 unscored | 100 | 40 MB |
| Sycan Marsh, Oregon (FLAME 3 CV subset) | `sycan-marsh/` | 101 | 90 fire, 11 no fire | 87 | 13 MB |

Each window folder has:

| File | What it is |
|---|---|
| `frame.jpg` | The first RGB frame of the window, 640 x 512: the RGB view that matches the thermal camera, metadata stripped |
| `hot.png` | Transparent overlay of the thermal pixels at or above 80 C (the gateway's fire threshold), orange at 80 C to pale yellow at 400 C and above, same size as the frame |
| `overlay.jpg` | `frame.jpg` with `hot.png` drawn on top |

`hot.png` and `overlay.jpg` exist only when the first frame has a thermal image with at least one hot pixel.

Each burn's `index.csv` has one row per window: where it sits in the burn, its label, the number of frames in the
window, the source frame and its capture time, whether it has a thermal image, the hot share of the frame (percent)
and the hottest pixel (C).

## Hanna Hammock (Florida)

Windows run per plot and phase and are named `<plot>_<phase>_<first frame number>`. They are the windows the decision
cascade and the burn monitor score (`experiments/decision-cascade/fullburn_cascade.py`).

| Label | Windows | Meaning |
|---|---|---|
| `fire` | 101 | during the burn, at least one frame in the window has thermal pixels at or above 80 C |
| `no_fire` | 22 | before ignition (21 pre-burn windows, no thermal flown), or during the burn with no frame reaching 80 C (1) |
| `unscored` | 47 | after the burn (thermal not flown, some frames still show smoke or flame) or plot 3 (RGB only), so no ground truth |

The 123 labeled windows (`fire` plus `no_fire`) are the burn windows the results in `experiments/` score.

## Sycan Marsh (Oregon)

Windows run per group of `training/flame3-lora/index.csv` (a group is about a minute of one flight) and are named
`flight<NN>_group<group>_<offset in the group>`. The test sequences in `experiments/` take the first 8 frames of a
group, so they match the `_00` windows here. The 712 frames in these windows are 712 of the subset's 738; the other
26 sit in short trailing pieces of fewer than 4 frames.

Labels come from the dataset's own Fire and No Fire folders. A window is `fire` when any of its frames is; 7 windows
mix fire and no-fire frames (`fire_frames` in `index.csv` counts them). In 3 of those the first frame is a no-fire
frame, so the window is labeled `fire` but has no overlay.

## Rebuild

These are samples for looking at the burns. The full frames come from the datasets (see `docs/runbook.md`). To
rebuild this folder from the data:

```bash
RECON_DATA_ROOT=/path/to/data python experiments/burn-monitor/export_windows.py
```

## Data

FLAME 3, MIT license. Cite: Hopkins et al., *FLAME 3 Dataset: Unleashing the Power of Radiometric Thermal UAV Imagery
for Wildfire Management*, arXiv:2412.02831 (2024).
