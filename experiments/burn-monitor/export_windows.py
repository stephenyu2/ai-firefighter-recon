"""Export the first frame of every 8-frame window of both burns, with its thermal overlay, to examples/burn-windows/.

Both burns are cut the same way: consecutive 8-frame windows in capture order, a trailing window under 4 frames
skipped.

- hanna-hammock (Florida, FLAME 3 NADIR): windows per plot and phase, the ones the decision cascade and the burn
  monitor score (../decision-cascade/fullburn_cascade.py).
- sycan-marsh (Oregon, FLAME 3 CV subset): windows per group of training/flame3-lora/index.csv (one group is about a
  minute of one flight; the test sequences take the first 8 frames of a group).

For each window this writes, under examples/burn-windows/<burn>/<window_id>/:

  frame.jpg      the first RGB frame of the window (640 x 512, the RGB view that matches the thermal camera,
                 metadata stripped)
  hot.png        a transparent overlay of the thermal pixels at or above 80 C, same size as the frame
                 (only when the frame has a thermal image with at least one hot pixel)
  overlay.jpg    frame.jpg with hot.png drawn on top, for viewing without an image editor

and examples/burn-windows/<burn>/index.csv with one row per window: where it is in the burn, its label, the source
frame, its capture time and the hot area measured from the thermal image.

Needs both datasets under RECON_DATA_ROOT (default: the repo's data/ folder). Run:
  python experiments/burn-monitor/export_windows.py
"""
import csv
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "decision-cascade"))
sys.path.insert(0, str(REPO / "webapp"))
import fullburn_cascade as fb  # noqa: E402
from export_frames import HOT_C, hot_stats, save_overlay  # noqa: E402

OUT = REPO / "examples" / "burn-windows"
WINDOW = fb.WINDOW
SYCAN_INDEX = REPO / "training/flame3-lora/index.csv"
SYCAN = fb.DATA / "flame3_cv/FLAME 3 CV Dataset (Sycan Marsh)"


def hanna_hammock():
    for wid, plot, phase, truth, w in fb.windows():
        r = next(w.itertuples())
        yield {"window_id": wid, "plot": plot, "phase": phase, "label": truth, "frames_in_window": len(w),
               "source_frame": r.uid, "capture_time": r.ts}, fb.CROPS / f"{r.uid}.jpg", fb.celsius(r)


def sycan_marsh():
    idx = pd.read_csv(SYCAN_INDEX).sort_values("ts")
    order = {g: i for i, g in enumerate(idx.groupby("group").ts.min().sort_values().index)}
    for group, g in sorted(idx.groupby("group"), key=lambda x: order[x[0]]):
        g = g.reset_index(drop=True)
        for start in range(0, len(g), WINDOW):
            w = g.iloc[start:start + WINDOW]
            if len(w) < 4:
                continue
            r = next(w.itertuples())
            folder = "Fire" if r.y == 1 else "No Fire"
            stem = f"{int(r.uid.split('_')[1]):05d}"
            ys = set(w.y)
            row = {"window_id": f"flight{int(r.flight):02d}_group{group}_{start:02d}", "flight": int(r.flight),
                   "group": group, "label": "fire" if 1 in ys else "no_fire", "frames_in_window": len(w),
                   "fire_frames": int(w.y.sum()), "source_frame": r.uid, "capture_time": r.ts}
            yield row, SYCAN / folder / "RGB/Corrected FOV" / f"{stem}.JPG", SYCAN / folder / "Thermal/Celsius TIFF" / f"{stem}.TIFF"


def export(name, windows):
    out = OUT / name
    out.mkdir(parents=True)
    rows = []
    for row, rgb, tiff in windows:
        folder = out / row["window_id"]
        folder.mkdir()
        im = Image.open(rgb).convert("RGB")
        if im.size != (640, 512):
            im = im.resize((640, 512), Image.BICUBIC)
        im.save(folder / "frame.jpg", format="JPEG", quality=88)  # a fresh save carries no EXIF
        row.update(thermal="no", hot_percent="", max_c="")
        if tiff is not None and Path(tiff).exists():
            celsius = tifffile.imread(tiff).astype(np.float32)
            mask, stats = hot_stats(celsius)
            row.update(thermal="yes", hot_percent=stats["hot_percent"], max_c=stats["max_c"])
            if mask.any():
                save_overlay(celsius, mask, im.size, folder / "hot.png")
                hot = Image.open(folder / "hot.png").convert("RGBA")
                Image.alpha_composite(im.convert("RGBA"), hot).convert("RGB").save(
                    folder / "overlay.jpg", format="JPEG", quality=88)
        rows.append(row)
    with open(out / "index.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    labels = pd.Series([r["label"] for r in rows]).value_counts().to_dict()
    hot = sum(1 for r in rows if (out / r["window_id"] / "hot.png").exists())
    print(f"{name}: {len(rows)} windows {labels}, {sum(r['thermal'] == 'yes' for r in rows)} with thermal, "
          f"{hot} with hot pixels (>= {HOT_C:.0f} C)")


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    export("hanna-hammock", hanna_hammock())
    export("sycan-marsh", sycan_marsh())


if __name__ == "__main__":
    main()
