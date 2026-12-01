"""Training and held-out rows for fine-tuning groundhog-1 as the cascade's fire-status gate.

Each row is one 8-frame window, exactly as the gate sees it at run time: the state text (frame count plus the thermal
facts, or "No thermal camera data is available."), one <image:N> placeholder per frame, the 8 frames resized to 640 px
on the long side, and the cascade's own status question (recon_gateway.cascade.questions(), guidance included). The
target is one-hot: "fire" if any frame in the window is thermal-labeled fire (a pixel at or above 80 C), "none" if
every frame is a clean negative. Windows with unlabeled frames (post-burn, plot 3) are left out.

What is held out, so the fine-tune is never scored on what it trained on (or on frames next to them):
- Florida plot 2, all of it. Plot 2 holds all seven small RGB-only fires of the 20 test sequences, its takeoff smoke
  sequence and two of the four pre-burn sequences, and 91 of the 170 full-burn windows (64 fire, 12 no fire, 15 post-burn).
- The four Sycan test groups, every other frame from the same flights (same scene, same day), and any frame within
  PURGE_S seconds of a test group.
Training uses Florida plot 1 (pre-burn and during-burn) and the rest of Sycan. Plot 1 also holds four of the test
sequences, so those four are reported separately as "seen location", never as held-out results.

Augmentation (training rows only; the held-out rows are the plain frames):
- One transform per row, applied identically to all 8 frames, so the window stays one consistent flight: identity,
  horizontal flip, vertical flip or 180 degree rotation (landscape-preserving, like the frames at run time), then mild
  brightness and contrast change, sometimes a slight blur or a downscale-upscale, and a JPEG quality between 60 and 95.
- No hue or colour shifts (they change what fire looks like) and no crops (a small fire at the frame edge would be cut
  out, and its label with it).
- Copy 0 of every window is the plain window. No-fire windows get more copies than fire windows so the classes are
  roughly balanced.
- One in three rows keeps the thermal facts in the state; the rest are RGB-only, because RGB-only small fires are the
  gate's weak spot and with thermal facts the call is easy.
Augmented copies are not new evidence: they are the same windows seen differently. The counts printed at the end give
the number of distinct windows separately from the number of rows.

Views (how the gate is shown a window, recon_gateway.cascade.VIEWS):
- full640 (default): the 8 frames at 640 px, as above.
- tiles16: frames 1, 3, 5 and 7, each cut into a 2 x 2 grid of 1280 x 1024 tiles from its 2560 x 2048 copy
  (experiments/burn-monitor/prep_hires.py --width 2560, and --all-sycan for the Sycan training frames), with the
  cascade's tile layout sentence in the state: exactly what cascade.ask sends in that view. The augmentation is applied
  to the whole 2560 frame before it is cut, so the four tiles of a frame stay one image. The plain copy is saved at
  the view's JPEG quality (cascade.TILE_QUALITY), the augmented copies at 60 to 95 as before. A window whose shown
  frames lack a 2560 copy (a Sycan fire frame that did not match its raw frame well) is left out.

Usage: RECON_DATA_ROOT=... python prepare_rows.py OUT_DIR [--view tiles16]   (writes train.jsonl, test.jsonl, img/)
"""
import io
import json
import math
import os
import random
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from PIL import Image, ImageEnhance, ImageFilter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from recon_gateway import cascade  # noqa: E402
from recon_gateway.burn_tracker import thermal_stats  # noqa: E402
from recon_gateway.deciders import onejev_state  # noqa: E402

DATA = Path(os.environ.get("RECON_DATA_ROOT", ROOT / "data"))
FL_INDEX = ROOT / "experiments/full-burn-benchmark/results/florida_index.csv"
FL_CROPS = DATA / "flame3_nadir_prepped/crop"
FL_CELSIUS = DATA / "florida_celsius"
SY_INDEX = ROOT / "training/flame3-lora/index.csv"
SY_ROOT = DATA / "flame3_cv/FLAME 3 CV Dataset (Sycan Marsh)"
SEQUENCES = json.loads((ROOT / "experiments/gateway-model-trials/sequences.json").read_text())
SY_TEST_GROUPS = [s["group"] for s in SEQUENCES if s["kind"] == "flame"]

WINDOW, STRIDE = 8, 4      # training windows overlap by half; held-out Florida windows are the full-burn windows
PURGE_S = 120              # Sycan frames this close in time to a test group are dropped from training
FIRE_COPIES = 2            # rows per fire window (copy 0 plain); no-fire windows get enough copies to balance
MAX_NONE_COPIES = 8 
THERMAL_SHARE = 1 / 3
MAX_SIDE = 640
SEED = 0
VIEW = "full640"            # set by --view
FL_2560 = DATA / "flame3_nadir_prepped/crop2560"
SY_2560 = DATA / "flame3_cv_2560"


# ---------------- frames ----------------

def fl_frames():
    idx = pd.read_csv(FL_INDEX)
    idx["t"] = [datetime.strptime(s, "%Y:%m:%d %H:%M:%S").timestamp() for s in idx.ts]
    out = []
    for r in idx.itertuples():
        tiff = FL_CELSIUS / f"{r.uid}.tiff"
        out.append(dict(uid=r.uid, src="florida", plot=r.plot, phase=r.phase, t=r.t, y=int(r.y),
                        rgb=FL_CROPS / f"{r.uid}.jpg", tiff=tiff if isinstance(r.thermal, str) and tiff.exists() else None))
    return pd.DataFrame(out)


def sy_frames():
    idx = pd.read_csv(SY_INDEX, parse_dates=["ts"])
    out = []
    for r in idx.itertuples():
        lab = "Fire" if r.y == 1 else "No Fire"
        stem = f"{int(r.uid.split('_')[1]):05d}"
        out.append(dict(uid=r.uid, src="sycan", group=r.group, flight=r.flight, t=r.ts.timestamp(), y=int(r.y),
                        rgb=SY_ROOT / lab / "RGB/Corrected FOV" / f"{stem}.JPG",
                        tiff=SY_ROOT / lab / "Thermal/Celsius TIFF" / f"{stem}.TIFF"))
    return pd.DataFrame(out)


def windows(df, stride):
    df = df.sort_values("t").reset_index(drop=True)
    for start in range(0, len(df), stride):
        w = df.iloc[start:start + WINDOW]
        if len(w) < WINDOW:
            break
        yield w


def label(w):
    ys = set(w.y)
    return None if -1 in ys else ("fire" if 1 in ys else "none")


# ---------------- state and images ----------------

def det_like(w, with_thermal):
    """The two numbers thermal_facts reads, computed from the Celsius TIFFs the same way as the classifier server."""
    if not with_thermal or any(t is None for t in w.tiff):
        return {"thermal_frames": 0, "frames": []}
    th = [thermal_stats(tifffile.imread(p)) for p in w.tiff]
    return {"thermal_frames": len(th), "thermal_fire_frames": sum(t["fire_present"] for t in th),
            "frames": [{"thermal_hot_percent": round(100 * t["hot_fraction"], 4)} for t in th]}


def state_text(w, with_thermal, view="full640"):
    return f"{cascade.layout_sentence(view, len(w))} {cascade.thermal_facts(det_like(w, with_thermal))}"


def copy_2560(path):
    """The 2560 x 2048 copy of a 640 x 512 frame, or None."""
    path = Path(path)
    q = (SY_2560 / path.parts[-4] / f"{path.stem}.jpg" if "FLAME 3 CV Dataset (Sycan Marsh)" in path.parts
         else FL_2560 / f"{path.stem}.jpg")
    return q if q.exists() else None


def has_tiles(w):
    return all(copy_2560(p) for p in cascade.tile_frames(w.rgb))


def plain(path):
    im = Image.open(path).convert("RGB")
    im.thumbnail((MAX_SIDE, MAX_SIDE))
    return im


def augment(im, p):
    if p["geo"] == "hflip":
        im = im.transpose(Image.FLIP_LEFT_RIGHT)
    elif p["geo"] == "vflip":
        im = im.transpose(Image.FLIP_TOP_BOTTOM)
    elif p["geo"] == "rot180":
        im = im.transpose(Image.ROTATE_180)
    im = ImageEnhance.Brightness(im).enhance(p["brightness"])
    im = ImageEnhance.Contrast(im).enhance(p["contrast"])
    if p["blur"]:
        im = im.filter(ImageFilter.GaussianBlur(p["blur"]))
    if p["rescale"] < 1.0:
        w, h = im.size
        im = im.resize((max(1, int(w * p["rescale"])), max(1, int(h * p["rescale"]))), Image.BILINEAR).resize((w, h), Image.BILINEAR)
    return im


def draw_params(rng, copy):
    if copy == 0:
        return {"geo": "identity", "brightness": 1.0, "contrast": 1.0, "blur": 0.0, "rescale": 1.0, "quality": 90}
    return {"geo": rng.choice(["identity", "hflip", "vflip", "rot180"]),
            "brightness": round(rng.uniform(0.85, 1.15), 3), "contrast": round(rng.uniform(0.85, 1.15), 3),
            "blur": rng.choice([0.0, 0.0, 0.5, 1.0]), "rescale": round(rng.uniform(0.6, 1.0), 2) if rng.random() < 0.3 else 1.0,
            "quality": rng.randint(60, 95)}


def save(im, dst, quality):
    dst.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    dst.write_bytes(buf.getvalue())


def tile_row(out, rid, w, lab, with_thermal, p):
    """One row in the tiles16 view: 16 tiles, cut after augmenting the whole 2560 frame (see the module docstring)."""
    with_thermal = with_thermal and all(t is not None for t in w.tiff)
    media = []
    for k, path in enumerate(cascade.tile_frames(w.rgb)):
        im = Image.open(copy_2560(path)).convert("RGB")
        im.thumbnail((2560, 2560))
        im = augment(im, p)
        W, H = im.size
        for j, (x, y) in enumerate(((0, 0), (W // 2, 0), (0, H // 2), (W // 2, H // 2))):
            tile = im.crop((x, y, x + W // 2, y + H // 2))
            rel = Path("img") / rid / f"{k + 1}-{j + 1}.jpg"
            save(tile, out / rel, p["quality"])
            media.append({"type": "image", "path": str(rel), "h": tile.height, "w": tile.width})
    return {"id": rid, "state": onejev_state(state_text(w, with_thermal, "tiles16"), len(media)), "media": media,
            "question": cascade.questions()["status"], "target": {lab: 1.0},
            "meta": {"frames": list(w.uid), "label": lab, "thermal_in_state": with_thermal, "augment": p,
                     "view": "tiles16"}}


def row(out, rid, w, lab, with_thermal, p):
    if VIEW == "tiles16":
        if p == draw_params(None, 0):
            p = {**p, "quality": cascade.TILE_QUALITY}  # the plain copy is what the server is sent
        return tile_row(out, rid, w, lab, with_thermal, p)
    with_thermal = with_thermal and all(t is not None for t in w.tiff)  # a window without TIFFs has no thermal facts
    media = []
    for k, path in enumerate(w.rgb):
        rel = Path("img") / rid / f"{k + 1}.jpg"
        im = augment(plain(path), p)
        save(im, out / rel, p["quality"])
        # the trainer counts image tokens from the stored size before it opens the file
        media.append({"type": "image", "path": str(rel), "h": im.height, "w": im.width})
    return {"id": rid, "state": onejev_state(state_text(w, with_thermal), len(media)), "media": media,
            "question": cascade.questions()["status"], "target": {lab: 1.0},
            "meta": {"frames": list(w.uid), "label": lab, "thermal_in_state": with_thermal, "augment": p}}


# ---------------- splits ----------------

def split_frames():
    fl, sy = fl_frames(), sy_frames()
    is_test = sy.group.isin(SY_TEST_GROUPS)
    test_t = sy[is_test].t.values
    test_flights = set(sy[is_test].flight)
    drop = sy.flight.isin(test_flights) | sy.t.apply(lambda t: bool(np.any(np.abs(test_t - t) <= PURGE_S)))
    train = {"florida plot1": fl[fl["plot"] == "plot1"], "sycan": sy[~drop]}
    held = {"florida plot2": fl[fl["plot"] == "plot2"], "sycan test groups": sy[is_test]}
    purged = int(drop.sum() - is_test.sum())
    return train, held, purged


def main(out):
    out = Path(out)
    rng = random.Random(SEED)
    train_src, held_src, purged = split_frames()
    train_w, held_w = [], []
    for name, df in train_src.items():
        keys = ["plot", "phase"] if name.startswith("florida") else ["group"]
        for _, g in df.groupby(keys):
            for w in windows(g, STRIDE):
                lab = label(w)
                if lab and (VIEW != "tiles16" or has_tiles(w)):
                    train_w.append((name, w, lab))
    for name, df in held_src.items():
        keys = ["plot", "phase"] if name.startswith("florida") else ["group"]
        for _, g in df.groupby(keys):
            for w in windows(g, WINDOW if name.startswith("florida") else len(g)):
                lab = label(w.iloc[:WINDOW])
                if lab and (VIEW != "tiles16" or has_tiles(w.iloc[:WINDOW])):
                    held_w.append((name, w.iloc[:WINDOW], lab))
    n = Counter(lab for _, _, lab in train_w)
    none_copies = min(MAX_NONE_COPIES, max(FIRE_COPIES, math.ceil(FIRE_COPIES * n["fire"] / max(1, n["none"]))))
    train_rows = []
    for i, (name, w, lab) in enumerate(train_w):
        for c in range(FIRE_COPIES if lab == "fire" else none_copies):
            train_rows.append(row(out, f"train/{i:04d}-{c}", w, lab, rng.random() < THERMAL_SHARE, draw_params(rng, c)))
    rng.shuffle(train_rows)
    held_rows = []
    for i, (name, w, lab) in enumerate(held_w):
        for with_thermal in (False, True):  # every held-out window both RGB-only and with its thermal facts
            if with_thermal and any(t is None for t in w.tiff):
                continue
            r = row(out, f"test/{i:04d}-{'th' if with_thermal else 'rgb'}", w, lab, with_thermal, draw_params(rng, 0))
            r["meta"]["source"] = name
            held_rows.append(r)
    for name, rows in (("train", train_rows), ("test", held_rows)):
        with open(out / f"{name}.jsonl", "w") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
    stats = {
        "train_windows": dict(Counter((s, lab) for s, _, lab in train_w)),
        "train_rows": dict(Counter(r["meta"]["label"] for r in train_rows)),
        "train_rows_with_thermal": sum(r["meta"]["thermal_in_state"] for r in train_rows),
        "copies": {"fire": FIRE_COPIES, "none": none_copies},
        "held_windows": dict(Counter((s, lab) for s, _, lab in held_w)),
        "held_rows": dict(Counter((r["meta"]["source"], r["meta"]["label"], r["meta"]["thermal_in_state"]) for r in held_rows)),
        "sycan_frames_dropped_same_flight_or_near_test_groups": purged,
        "view": VIEW,
        "fire_share_of_rows": round(sum(r["meta"]["label"] == "fire" for r in train_rows) / len(train_rows), 3),
        "megabytes": round(sum(p.stat().st_size for p in (out / "img").rglob("*.jpg")) / 1e6, 1),
    }
    (out / "stats.json").write_text(json.dumps({k: {str(kk): vv for kk, vv in v.items()} if isinstance(v, dict) else v
                                                for k, v in stats.items()}, indent=1))
    print(json.dumps({k: {str(kk): vv for kk, vv in v.items()} if isinstance(v, dict) else v for k, v in stats.items()}, indent=1))


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--view" in args:
        i = args.index("--view"); VIEW = args[i + 1]; del args[i:i + 2]
        assert VIEW in ("full640", "tiles16"), VIEW
    main(args[0])
