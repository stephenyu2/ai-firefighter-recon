"""Training and held-out rows for fine-tuning d3 as the cascade's fire-status gate.

This reuses training/groundhog-sft/prepare_rows.py unchanged for everything that decides what the model learns: the
same 8-frame windows (stride 4 for training), the same split (train on Florida plot 1 and the Sycan flights with no
test group; Florida plot 2, the Sycan test groups, every other frame of their flights and anything within 120 s of a
test group are held out and never trained on), the same fire / none targets, the same augmentation and copy counts,
and the same one-in-three share of rows with thermal facts. Three things differ, all to match how d3 is served:

- Frames are the 1280 x 1024 copies, because d3 does better on them (18/20 test sequences against 15/20 at 640) and is
  served at that size: Florida from flame3_nadir_prepped/crop1280/, Sycan training frames from flame3_cv_train_1280/
  (cut by cut_sycan_1280.py), Sycan test frames from flame3_cv_1280/ (cut by experiments/burn-monitor/prep_hires.py).
  A window with any frame that has no 1280 copy is left out rather than mixing sizes in one window. That only happens
  for Sycan fire frames whose crop box could not be found at a 0.9 template match.
- The state is the plain text the gate sends to d3 (cascade.ask: "8 aerial frames from one drone flight, in time
  order. " plus the thermal facts). d3 takes the images in a separate list, so there are no <image:N> placeholders.
- Each row also carries the full question set of a served request (cascade.questions(): status and fire_visible),
  so the job can replay held-out rows through d3's own runtime exactly as the server receives them. Training uses
  only the status question ("question_id").

Images are saved as JPEG; copy 0 of a window (and every held-out row) is the frame decoded, left at 1280 x 1024 and
saved at quality 90, which is what Frame.rgb_b64(max_side=1280) sends at run time.

Usage: RECON_DATA_ROOT=... python prepare_rows.py OUT_DIR      (writes OUT_DIR/train.jsonl, test.jsonl, img/,
stats.json and resolution.json). Run cut_sycan_1280.py first.
"""
import importlib.util
import json
import os
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from recon_gateway import cascade  # noqa: E402

DATA = Path(os.environ.get("RECON_DATA_ROOT", ROOT / "data"))
FL_1280 = DATA / "flame3_nadir_prepped/crop1280"
SY_TRAIN_1280 = DATA / "flame3_cv_train_1280"   # cut_sycan_1280.py
SY_TEST_1280 = DATA / "flame3_cv_1280"          # experiments/burn-monitor/prep_hires.py
SIDE = 1280
QUESTION_ID = "status"


def groundhog():
    """training/groundhog-sft/prepare_rows.py, imported by path (both folders have a prepare_rows.py)."""
    name = "groundhog_prepare_rows"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, ROOT / "training/groundhog-sft/prepare_rows.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def sycan_1280(path):
    """The 1280 copy of a Sycan 'Corrected FOV' frame, or None."""
    path = Path(path)
    for d in (SY_TRAIN_1280, SY_TEST_1280):
        q = d / path.parts[-4] / f"{path.stem}.jpg"  # parts[-4] is "Fire" or "No Fire"
        if q.exists():
            return q
    return None


def d3_state(w, with_thermal):
    return groundhog().state_text(w, with_thermal)  # the same sentence cascade.ask builds


def d3_row(out, rid, w, lab, with_thermal, p):
    G = groundhog()
    with_thermal = with_thermal and all(t is not None for t in w.tiff)  # a window without TIFFs has no thermal facts
    media = []
    for k, path in enumerate(w.rgb):
        rel = Path("img") / rid / f"{k + 1}.jpg"
        im = G.augment(G.plain(path), p)
        G.save(im, out / rel, p["quality"])
        media.append({"type": "image", "path": str(rel), "h": im.height, "w": im.width})
    questions = cascade.questions()
    return {"id": rid, "state": d3_state(w, with_thermal), "media": media,
            "question_id": QUESTION_ID, "questions": questions, "target": {lab: 1.0},
            "meta": {"frames": list(w.uid), "label": lab, "thermal_in_state": with_thermal, "augment": p}}


def install():
    """Point the groundhog module at the 1280 frames and the d3 row format. Call once before using it."""
    G = groundhog()
    if getattr(G, "_d3_installed", False):
        return G
    G.MAX_SIDE = SIDE
    G.FL_CROPS = FL_1280
    sy_frames_640 = G.sy_frames
    label_any = G.label

    def sy_frames():
        df = sy_frames_640()
        df["rgb"] = [sycan_1280(p) for p in df.rgb]
        return df

    def fl_frames_checked():
        df = fl_frames_640()
        df["rgb"] = [p if Path(p).exists() else None for p in df.rgb]
        return df

    def label(w):
        if any(p is None for p in w.rgb):
            G._d3_dropped.append(list(w.uid))
            return None
        return label_any(w)

    fl_frames_640 = G.fl_frames
    G.fl_frames, G.sy_frames, G.label, G.row = fl_frames_checked, sy_frames, label, d3_row
    G._d3_dropped = []
    G._d3_installed = True
    return G


def main(out):
    out = Path(out)
    G = install()
    G.main(out)
    from PIL import Image
    sizes, checked = Counter(), 0
    for name in ("train", "test"):
        for line in open(out / f"{name}.jsonl"):
            r = json.loads(line)
            for m in r["media"]:
                sizes[(name, m["w"], m["h"])] += 1
                if checked < 200:  # spot check that the recorded size is the file's size
                    with Image.open(out / m["path"]) as im:
                        assert im.size == (m["w"], m["h"]), m["path"]
                    checked += 1
    dropped = G._d3_dropped
    info = {"image_sizes": {f"{n} {w}x{h}": c for (n, w, h), c in sorted(sizes.items())},
            "windows_left_out_for_a_frame_without_a_1280_copy": len(dropped),
            "frames_in_those_windows": sorted({u for w in dropped for u in w})}
    (out / "resolution.json").write_text(json.dumps(info, indent=1))
    print(json.dumps({k: v for k, v in info.items() if k != "frames_in_those_windows"}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
