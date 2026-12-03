"""Training and held-out rows for fine-tuning Qwen3.8-27B on the deeper look's per-frame flames check.

In the cascade's deeper look (recon_gateway.cascade.deep_look), Qwen3.8-27B is asked about every frame of the window, one
frame per request, through recon_gateway.tools.decide. One row here is one such request for the flames_visible question,
built by calling tools.decide itself with a recording client, so the text cannot drift from what the gateway sends:

- system: the observer guidance (prompts.WATCH_FOR). deep_look runs agent.run with guidance="decide", which turns the
  guidance on for every image probe (agent.py: guidance_flags, and the fixed probes and planner probes pass it to decide);
- user: the frame as a data URL (JPEG quality 90, 640 px on the long side), then the text
  "Are flames or glowing fire visible in this aerial image?\\nA. yes\\nB. no\\nAnswer with only the letter.";
- target: the letter, "A" (yes) or "B" (no).
The smoke question has no labels, so it is not trained.

The split is groundhog's (training/groundhog-sft/prepare_rows.py: split_frames), applied per frame instead of per
window:
- training: Florida plot 1 (pre-burn and during-burn) and the Sycan flights with no test group;
- held out, never trained on: every Florida plot 2 frame with a label and every Sycan test-group frame. The Sycan frames
  of the same flights and any frame within 120 s of a test group are in neither set.
Labels: Florida y = 1 (a pixel at or above 80 C in the frame's Celsius TIFF) is "A", y = 0 (pre-burn, or a plot 2
during-burn frame with no pixel at or above 80 C) is "B"; Sycan's per-frame Fire / No Fire label likewise. Frames with
y = -1 (post-burn, plot 3) are left out.

Images: copy 0 of every frame, and every held-out row, is the frame exactly as Frame.rgb_b64(max_side=640) encodes it
(decode, shrink to fit 640, JPEG quality 90; the frames are 640 x 512, so nothing is resized), byte for byte: it is
written from that call's output. The other
copies use groundhog's per-frame augmentation (one flip or 180 degree rotation, mild brightness and contrast, sometimes a
slight blur or a downscale-upscale, JPEG quality 60 to 95; no colour shifts, no crops). Fire frames get
groundhog.FIRE_COPIES copies and no-fire frames enough copies to balance, capped at groundhog.MAX_NONE_COPIES.

Each row also records the frame's 80 C hot fraction (the index's frac_gt80) and whether it is a small fire
(0 < hot fraction < SMALL_HOT, the "small" bucket of experiments/gateway-model-trials/frame_eval.py).

Usage: RECON_DATA_ROOT=... python prepare_rows.py OUT_DIR     (writes train.jsonl, test.jsonl, img/, stats.json)
"""
import base64
import importlib.util
import io
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from recon_gateway import agent, tools as T  # noqa: E402
from recon_gateway.prompts import WATCH_FOR  # noqa: E402
from recon_gateway.sequence import Frame  # noqa: E402

QUESTION_KEY = "flames_visible"
MAX_SIDE = 640          # tools.decide sends frame.rgb_b64(max_side=640)
PLAIN_QUALITY = 90      # Frame.rgb_b64 saves JPEG quality 90
SMALL_HOT = 0.005       # small fire: under 0.5% of the thermal view at or above 80 C (frame_eval.py's bucket)
SEED = 0
FL_INDEX = ROOT / "experiments/full-burn-benchmark/results/florida_index.csv"
SY_INDEX = ROOT / "training/flame3-lora/index.csv"


def groundhog():
    """training/groundhog-sft/prepare_rows.py, imported by path (several folders have a prepare_rows.py)."""
    name = "groundhog_prepare_rows"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, ROOT / "training/groundhog-sft/prepare_rows.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


# ---------------- the request the deeper look sends ----------------

def deep_look_system():
    """The system message of the deeper look's image probes (cascade.deep_look passes guidance="decide")."""
    return WATCH_FOR if agent.guidance_flags("decide")["decide"] else None


class _Recorder:
    """Stands in for tools.Endpoints: records the chat call and answers "A"."""

    def __init__(self):
        self.calls = []

    def chat(self, messages, **kw):
        self.calls.append((messages, kw))
        return {"choices": [{"logprobs": {"content": [{"top_logprobs": [{"token": "A", "logprob": 0.0}]}]}}]}


class _EncodedFrame:
    def __init__(self, b64):
        self.b64 = b64

    def rgb_b64(self, max_side=None):
        if max_side != MAX_SIDE:
            raise RuntimeError(f"tools.decide now asks for max_side={max_side}; the rows assume {MAX_SIDE}")
        return self.b64


def served_request(b64):
    """(messages, parameters) of the flames_visible request tools.decide sends for one frame, given as base64 JPEG."""
    rec = _Recorder()
    T.decide(rec, _EncodedFrame(b64), [QUESTION_KEY], system=deep_look_system())
    if len(rec.calls) != 1:
        raise RuntimeError(f"expected one request for {QUESTION_KEY}, got {len(rec.calls)}")
    return rec.calls[0]


def prompt():
    """The system text, the user text and the request parameters, as tools.decide builds them."""
    messages, params = served_request("")
    system = messages[0]["content"] if messages[0]["role"] == "system" else None
    parts = messages[-1]["content"]
    if [p["type"] for p in parts] != ["image_url", "text"]:
        raise RuntimeError(f"unexpected user content layout {[p['type'] for p in parts]}")
    return system, parts[1]["text"], params


def target_letter(y):
    """The answer letter of the flames_visible option for a frame label (1 fire, 0 no fire)."""
    _, choices = T.QUESTION_BANK[QUESTION_KEY]
    return T.LETTERS[choices.index("yes" if y == 1 else "no")]


# ---------------- frames ----------------

def hot_fractions():
    """uid -> share of the thermal view at or above 80 C, from the two indexes."""
    fl = pd.read_csv(FL_INDEX)[["uid", "frac_gt80"]]
    sy = pd.read_csv(SY_INDEX)[["uid", "frac_gt80"]]
    return {u: (None if pd.isna(f) else float(f)) for u, f in pd.concat([fl, sy]).itertuples(index=False)}


def labeled_frames():
    """(training frames, held-out frames) as lists of dicts, labeled frames only, in capture order per source."""
    G = groundhog()
    train_src, held_src, purged = G.split_frames()
    hot = hot_fractions()

    def frames(sources):
        out = []
        for name, df in sources.items():
            for r in df.sort_values("t").itertuples():
                if r.y not in (0, 1):
                    continue
                place = r.plot if r.src == "florida" else f"sycan {r.group}"
                phase = r.phase if r.src == "florida" else ("fire" if r.y == 1 else "no fire")
                h = hot.get(r.uid)
                out.append({"uid": r.uid, "source": name, "plot": place, "phase": phase, "y": int(r.y),
                            "rgb": str(r.rgb), "hot_fraction": h,
                            "small_hot": bool(r.y == 1 and h is not None and 0 < h < SMALL_HOT)})
        return out
    return frames(train_src), frames(held_src), purged


# ---------------- rows ----------------

def frame_image(out, rel, path, p):
    """Save the image a row carries. Copy 0 (groundhog's plain draw) is written from Frame.rgb_b64(max_side=640)
    itself, so it is the served JPEG byte for byte (including the source file's comment segment, which decoders
    ignore); the other copies are groundhog's augmentation."""
    G = groundhog()
    if p == G.draw_params(None, 0):
        data = base64.b64decode(Frame(id="f", rgb_path=Path(path)).rgb_b64(max_side=MAX_SIDE))
        (out / rel).parent.mkdir(parents=True, exist_ok=True)
        (out / rel).write_bytes(data)
        with Image.open(io.BytesIO(data)) as im:
            return im.size
    im = G.augment(G.plain(path), p)
    G.save(im, out / rel, p["quality"])
    return im.size


def frame_row(out, rid, f, p, system, text, params):
    rel = Path("img") / f"{rid}.jpg"
    w, h = frame_image(out, rel, f["rgb"], p)
    return {"id": rid, "question_key": QUESTION_KEY, "system": system, "user_text": text, "params": params,
            "image": str(rel), "w": w, "h": h, "target": target_letter(f["y"]),
            "meta": {k: f[k] for k in ("uid", "source", "plot", "phase", "y", "hot_fraction", "small_hot")}
            | {"label": "fire" if f["y"] == 1 else "none", "augment": p}}


def main(out):
    out = Path(out)
    G = groundhog()
    if G.MAX_SIDE != MAX_SIDE or G.draw_params(None, 0)["quality"] != PLAIN_QUALITY:
        raise RuntimeError("groundhog's plain copy no longer matches Frame.rgb_b64(max_side=640)")
    rng = random.Random(SEED)
    system, text, params = prompt()
    train_f, held_f, purged = labeled_frames()
    n = Counter(f["y"] for f in train_f)
    none_copies = min(G.MAX_NONE_COPIES, max(G.FIRE_COPIES, math.ceil(G.FIRE_COPIES * n[1] / max(1, n[0]))))
    train_rows = []
    for i, f in enumerate(train_f):
        for c in range(G.FIRE_COPIES if f["y"] == 1 else none_copies):
            train_rows.append(frame_row(out, f"train/{i:04d}-{c}", f, G.draw_params(rng, c), system, text, params))
    rng.shuffle(train_rows)
    held_rows = [frame_row(out, f"test/{i:04d}", f, G.draw_params(rng, 0), system, text, params)
                 for i, f in enumerate(held_f)]
    for name, rows in (("train", train_rows), ("test", held_rows)):
        with open(out / f"{name}.jsonl", "w") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
    stats = {
        "train_frames": dict(Counter(f"{f['source']} / {'fire' if f['y'] else 'none'}" for f in train_f)),
        "train_rows": dict(Counter(r["target"] for r in train_rows)),
        "copies": {"fire": G.FIRE_COPIES, "none": none_copies},
        "held_out_rows": dict(Counter((f"{f['plot']} {f['phase']}" if f["source"].startswith("florida") else f["source"])
                                      + f" / {'fire' if f['y'] else 'none'}" for f in held_f)),
        "held_out_small_fire_rows": sum(f["small_hot"] for f in held_f),
        "held_out_fire_rows_without_hot_fraction": sum(f["y"] == 1 and f["hot_fraction"] is None for f in held_f),
        "sycan_frames_dropped_same_flight_or_near_test_groups": purged,
        "image_sizes": dict(Counter(f"{r['w']}x{r['h']}" for r in train_rows + held_rows)),
        "megabytes": round(sum(p.stat().st_size for p in (out / "img").rglob("*.jpg")) / 1e6, 1),
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
