"""Larger copies of the frames the gates read, cut the same way as the 640 x 512 ones.

The gate has always read 640 x 512 frames: the thermal camera's field of view cropped out of the RGB frame (Florida:
8000 x 6000 originals; Sycan: 4000 x 3000) and shrunk about 5x per side. A fire a few metres across is then a handful
of pixels. This writes the same crops at a larger size (1280 x 1024 by default, for the full1280 view; 2560 x 2048
for the tiles16 view, which cuts each one into four 1280 x 1024 tiles) so the gates can be asked again with more
detail (gate_eval.py and run_monitor.py --view, training/groundhog-sft/prepare_rows.py --view tiles16).

Florida  the centered FOV crop of ../full-burn-benchmark/prep_florida.py (0.44 x 0.469 of the frame), decoded at
         half size when that still leaves more pixels than the target (1280) and at full size otherwise (2560), into
         $RECON_DATA_ROOT/flame3_nadir_prepped/crop<W>/<uid>.jpg.
Sycan    the dataset's own "Corrected FOV" images are crops of the raw frames whose box is not published, so each one is
         located in its raw frame by template matching (normalized correlation, scale searched in 0.001 steps) and cut
         again from the raw frame, into $RECON_DATA_ROOT/flame3_cv_<W>/<Fire|No Fire>/<name>.jpg.
         A fire frame must match at 0.9 or better, so the labeled fire is inside the new crop. One that does not gets
         no larger copy: a window that needs it fails in gate_eval.py and run_monitor.py (sizes are never mixed) and
         is left out of the fine-tuning rows. No-fire frames are cut at their best match whatever the score (some
         match only at 0.67 to 0.9, so their crop is close to, but not exactly, the dataset's field of view); nothing
         in a no-fire frame is on fire, so the label holds for any crop of it. Only the Sycan test frames are cut, unless
         --all-sycan is given (every Sycan frame, for the fine-tuning rows of training/groundhog-sft --view tiles16).
Usage: python prep_hires.py [--width 1280|2560] [--sycan-only] [--tests-only] [--all-sycan]"""
import os
import sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("RECON_DATA_ROOT", HERE.parents[1] / "data"))
NADIR = DATA / "flame3_nadir_prepped"
CV = DATA / "flame3_cv" / "FLAME 3 CV Dataset (Sycan Marsh)"
RAW_NADIR = DATA / "flame3_nadir" / "Hanna Hammock"  # index.csv's rgb paths are relative to it (prep_florida.py)
FOV_W, FOV_H = 0.44, 0.469  # as in prep_florida.py
MIN_MATCH = 0.9


def size_of(width):
    return (width, width * 4 // 5)


def florida_dir(width):
    return NADIR / f"crop{width}"


def sycan_dir(width):
    return DATA / f"flame3_cv_{width}"


def florida_one(uid, rgb, width):
    out = florida_dir(width) / f"{uid}.jpg"
    if out.exists():
        return uid
    im = Image.open(rgb)
    W, H = im.size
    if int(W // 2 * FOV_W) >= width:
        im.draft("RGB", (W // 2, H // 2))  # half-size JPEG decode; the crop still has more pixels than the target
    im = im.convert("RGB")
    w, h = im.size
    cw, ch = int(w * FOV_W), int(h * FOV_H)
    im.crop(((w - cw) // 2, (h - ch) // 2, (w + cw) // 2, (h + ch) // 2)).resize(size_of(width), Image.BICUBIC).save(
        out, quality=92)
    return uid


def sycan_box(corrected, raw):
    import cv2
    c = np.asarray(Image.open(corrected).convert("L"), np.float32)
    r = Image.open(raw).convert("L")
    best = (-1, None, None)
    for s in np.arange(0.235, 0.265, 0.001):
        R = np.asarray(r.resize((round(r.width * s), round(r.height * s)), Image.BILINEAR), np.float32)
        _, v, _, loc = cv2.minMaxLoc(cv2.matchTemplate(R, c, cv2.TM_CCOEFF_NORMED))
        if v > best[0]:
            best = (v, s, loc)
    v, s, (x, y) = best
    return v, (x / s, y / s, (x + c.shape[1]) / s, (y + c.shape[0]) / s)


def sycan_one(corrected, width):
    corrected = Path(corrected)
    kind = corrected.parts[-4]  # "Fire" or "No Fire"
    out = sycan_dir(width) / kind / f"{corrected.stem}.jpg"
    if out.exists():
        return str(corrected), 1.0
    raw = CV / kind / "RGB" / "Raw" / corrected.name
    v, box = sycan_box(corrected, raw)
    if v >= MIN_MATCH or kind == "No Fire":
        out.parent.mkdir(parents=True, exist_ok=True)
        Image.open(raw).convert("RGB").crop(tuple(round(b) for b in box)).resize(size_of(width), Image.BICUBIC).save(
            out, quality=92)
    return str(corrected), round(float(v), 3)


def test_frames():
    sys.path.insert(0, str(HERE.parent / "gateway-model-trials"))
    sys.path.insert(0, str(HERE.parents[1] / "src"))
    from run_briefs import SEQS, load
    seqs = [load(s) for s in SEQS]
    sycan = [str(f.rgb_path) for s, q in zip(SEQS, seqs) if s["kind"] == "flame" for f in q.frames]
    florida = {Path(f.rgb_path).stem for s, q in zip(SEQS, seqs) if s["kind"] != "flame" for f in q.frames}
    return sycan, florida


def all_sycan_frames():
    idx = pd.read_csv(HERE.parents[1] / "training/flame3-lora/index.csv")
    return [str(CV / ("Fire" if y == 1 else "No Fire") / "RGB/Corrected FOV" / f"{int(u.split('_')[1]):05d}.JPG")
            for u, y in zip(idx.uid, idx.y)]


def main(width=1280, sycan_only=False, tests_only=False, all_sycan=False):
    sycan, florida_tests = test_frames()
    if all_sycan:
        sycan = sorted(set(sycan) | set(all_sycan_frames()))
    if not sycan_only:
        florida_dir(width).mkdir(parents=True, exist_ok=True)
        idx = pd.read_csv(NADIR / "index.csv")
        if tests_only:
            idx = idx[idx.uid.isin(florida_tests)]
        with Pool(8) as pool:
            # an older index held absolute paths; joining keeps those unchanged
            rgbs = [RAW_NADIR / r for r in idx.rgb]
            done = pool.starmap(partial(florida_one, width=width), zip(idx.uid, rgbs), chunksize=4)
        print(f"florida: {len(done)} frames in {florida_dir(width)}")
    with Pool(8) as pool:
        res = pool.map(partial(sycan_one, width=width), sycan)
    low = [(p, v) for p, v in res if v < MIN_MATCH and "/No Fire/" not in p]
    print(f"sycan: {len(res) - len(low)} of {len(res)} frames cut (min match {min(v for _, v in res):.3f}); "
          f"fire frames skipped: {low}")


if __name__ == "__main__":
    a = sys.argv[1:]
    main(int(a[a.index("--width") + 1]) if "--width" in a else 1280, "--sycan-only" in a, "--tests-only" in a,
         "--all-sycan" in a)
