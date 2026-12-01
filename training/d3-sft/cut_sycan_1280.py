"""1280 x 1024 copies of the Sycan training frames, cut the same way as the test frames in
experiments/burn-monitor/prep_hires.py.

The Sycan frames the gate is trained on only exist at 640 x 512 (the dataset's "Corrected FOV" folder). d3 is served
1280 x 1024 frames, so training on 640 frames would teach it on a different input than it gets at run time. This finds
each training frame's crop box in its raw 4000 x 3000 frame with prep_hires.sycan_box (normalized template matching,
scale searched in 0.001 steps) and cuts it again at 1280 x 1024, with the same match rule as prep_hires.py: a fire
frame must match at 0.9 or better (so the labeled fire is inside the new crop), a no-fire frame is cut at its best
match. A fire frame below 0.9 gets no copy; prepare_rows.py then leaves out every window that contains it instead of
mixing 640 and 1280 frames in one window (gate_eval.py --res 1280 does the same).

Only frames in the groundhog training split are cut (Florida plot 1 has 1280 copies already; the held-out Sycan test
frames have theirs in flame3_cv_1280/ from prep_hires.py). Output goes to a separate folder so nothing prep_hires.py
wrote is touched: $RECON_DATA_ROOT/flame3_cv_train_1280/<Fire|No Fire>/<stem>.jpg, plus match_scores.csv.

Usage: RECON_DATA_ROOT=... python cut_sycan_1280.py [--workers 8]
"""
import csv
import importlib.util
import os
import sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("RECON_DATA_ROOT", ROOT / "data"))
OUT = DATA / "flame3_cv_train_1280"
WIDTH = 1280


def load_by_path(name, path):
    """Import a repo script by its path under a unique module name (the d3 and groundhog folders both have a
    prepare_rows.py, so a plain import could pick up the wrong one)."""
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def prep_hires():
    return load_by_path("burn_monitor_prep_hires", ROOT / "experiments/burn-monitor/prep_hires.py")


def groundhog_rows():
    return load_by_path("groundhog_prepare_rows", ROOT / "training/groundhog-sft/prepare_rows.py")


def out_path(corrected):
    corrected = Path(corrected)
    return OUT / corrected.parts[-4] / f"{corrected.stem}.jpg"  # parts[-4] is "Fire" or "No Fire"


def cut_one(corrected, out_dir=OUT):
    P = prep_hires()
    corrected = Path(corrected)
    kind = corrected.parts[-4]
    out = Path(out_dir) / kind / f"{corrected.stem}.jpg"
    raw = P.CV / kind / "RGB" / "Raw" / corrected.name
    v, box = P.sycan_box(corrected, raw)
    if v >= P.MIN_MATCH or kind == "No Fire":
        out.parent.mkdir(parents=True, exist_ok=True)
        Image.open(raw).convert("RGB").crop(tuple(round(b) for b in box)).resize(P.size_of(WIDTH), Image.BICUBIC).save(
            out, quality=92)  # as prep_hires.sycan_one
        return str(corrected), round(float(v), 4), True
    return str(corrected), round(float(v), 4), False


def training_frames():
    train, _, _ = groundhog_rows().split_frames()
    return [str(p) for p in train["sycan"].rgb]


def main(workers=8):
    frames = training_frames()
    todo = [f for f in frames if not out_path(f).exists()]
    with Pool(workers) as pool:
        res = pool.map(partial(cut_one, out_dir=OUT), todo, chunksize=4)
    OUT.mkdir(parents=True, exist_ok=True)
    log = OUT / "match_scores.csv"
    old = {}
    if log.exists():
        with open(log) as fh:
            old = {r["corrected"]: r for r in csv.DictReader(fh)}
    for c, v, ok in res:
        old[c] = {"corrected": c, "match": v, "cut": int(ok)}
    with open(log, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["corrected", "match", "cut"])
        w.writeheader()
        w.writerows(old[k] for k in sorted(old))
    skipped = [Path(c).name for c, v, ok in res if not ok]
    have = sum(out_path(f).exists() for f in frames)
    print(f"sycan training frames: {len(frames)}; with a 1280 copy: {have}; cut now: {len(res)}; "
          f"fire frames below the {prep_hires().MIN_MATCH} match (no copy): {skipped}; "
          f"lowest match this run: {min((v for _, v, _ in res), default=None)}")


if __name__ == "__main__":
    a = sys.argv[1:]
    main(int(a[a.index("--workers") + 1]) if "--workers" in a else 8)
