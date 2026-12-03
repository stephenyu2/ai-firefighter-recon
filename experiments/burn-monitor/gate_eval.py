"""The cascade's first step (the decision model's fire call) for several decision models on the same windows.

Runs only the gate: measure every frame (detector, CLIP, 80 C thermal), then ask the decision model the cascade's
status and fire_visible questions with the window's frames and the thermal facts. Nothing escalates. This is how the
gate models are compared before one is put in the burn monitor: accuracy, how often the 0.80 rule accepts the call,
and how often an accepted call is wrong (a confident error the cascade cannot catch).

Sets: "tests" (the 20 test sequences, ../gateway-model-trials/sequences.json) and "burn" (the 170 Florida windows of
../decision-cascade/fullburn_cascade.py). The classifier's measurements are cached per window in
results/measurements.jsonl, so every model reads identical thermal facts.

--view picks how the decision model sees the window (recon_gateway.cascade.VIEWS):
  full640   the 640 x 512 frames (default; recorded as GATE)
  full1280  the 1280 x 1024 copies from prep_hires.py (recorded as GATE@1280)
  tiles16   frames 1, 3, 5, 7 as 2 x 2 tiles of their 2560 x 2048 copies (prep_hires.py --width 2560), JPEG quality 60
            (recorded as GATE@tiles16q60)
The thermal facts are the same cached measurements in every view, so the images are the only change. A frame with no
larger copy fails the window rather than mixing sizes. (--res 1280 is the older spelling of --view full1280.)
Usage: python gate_eval.py SET GATE [GATE ...] [--view full640|full1280|tiles16]
Appends to results/gates.jsonl; a (set, window, gate) already there is skipped."""
import json, os, re, sys, traceback
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
sys.path.insert(0, str(HERE.parent / "gateway-model-trials"))
sys.path.insert(0, str(HERE))
from recon_gateway import cascade, tools as T  # noqa: E402
from recon_gateway.sequence import Sequence, alias  # noqa: E402

RES = HERE / "results"
DATA = Path(os.environ.get("RECON_DATA_ROOT", HERE.parents[1] / "data"))
OUT, MEAS = RES / "gates.jsonl", RES / "measurements.jsonl"
TAG = {"full640": "", "full1280": "@1280", "tiles16": "@tiles16q60"}
COPY_WIDTH = {"full1280": 1280, "tiles16": 2560}


def larger_copy(p, width):
    """The width-wide copy of a 640 x 512 frame (prep_hires.py), or an error if there is none."""
    p = Path(p)
    if "FLAME 3 CV Dataset (Sycan Marsh)" in p.parts:  # .../<Fire|No Fire>/RGB/Corrected FOV/<name>.JPG
        q = DATA / f"flame3_cv_{width}" / p.parts[-4] / f"{p.stem}.jpg"
    else:  # Florida frames are named by uid, in recon_sequences/ and flame3_nadir_prepped/crop/
        q = DATA / "flame3_nadir_prepped" / f"crop{width}" / f"{p.stem}.jpg"
    if not q.exists():
        raise FileNotFoundError(f"no {width} copy of {p.name}")
    return q


def with_view(seq, view):
    """The sequence with each frame's larger copy attached (Frame.hires_path) for views that read one."""
    if view not in COPY_WIDTH:
        return seq
    return Sequence(id=seq.id, frames=[replace(f, hires_path=larger_copy(f.rgb_path, COPY_WIDTH[view]))
                                       for f in seq.frames])


def jl(p):
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def windows(which):
    if which == "tests":
        from run_briefs import SEQS, load
        for s in SEQS:
            plot = re.search(r"plot\d", s["id"]).group(0) if s["id"].startswith("FL") else "sycan"
            yield s["id"], {"truth": s["truth"], "thermal": s["thermal"], "plot": plot}, load(s)
    else:
        import florida
        for wid, plot, phase, truth, seq in florida.stream():
            yield wid, {"truth": truth, "plot": plot, "phase": phase}, seq


def main(which, gates, view="full640"):
    if view not in cascade.VIEWS:
        raise SystemExit(f"unknown view {view}; expected one of {cascade.VIEWS}")
    RES.mkdir(exist_ok=True)
    done = {(r["set"], r["id"], r["gate"]) for r in jl(OUT) if r.get("ok")}
    meas = {(r["set"], r["id"]): r["det"] for r in jl(MEAS)}
    ep = T.Endpoints(run_tag=f"gate-eval/{which}/{view}")
    for wid, meta, seq in windows(which):
        aliased, _ = alias(seq)
        if (which, wid) not in meas:
            meas[(which, wid)] = T.detect_fire(ep, aliased, {})
            with open(MEAS, "a") as fh:
                fh.write(json.dumps({"set": which, "id": wid, "det": meas[(which, wid)]}) + "\n")
        det = meas[(which, wid)]
        for g in gates:
            tag = g + TAG[view]
            if (which, wid, tag) in done:
                continue
            try:
                a = cascade.ask(g, alias(with_view(seq, view))[0], det, ep.h, view=view)
                row = dict(set=which, id=wid, gate=tag, view=view, ok=True, **meta,
                           thermal_frames=det.get("thermal_frames", 0), status=a["status"], top_p=a["top_p"],
                           probs=a["status_probabilities"], p_fire_visible=a["p_fire_visible"],
                           accepted=cascade.accepted(a), thermal_conflict=cascade.thermal_conflict(a, det),
                           seconds=a["seconds"],
                           input_tokens=(a.get("usage") or {}).get("input_tokens"))
            except Exception as e:  # noqa: BLE001 - recorded, the next one still runs
                row = dict(set=which, id=wid, gate=tag, view=view, ok=False, error=f"{type(e).__name__}: {str(e)[:300]}",
                           trace=traceback.format_exc()[-400:].replace(str(HERE.parents[1]) + "/", ""))
            with open(OUT, "a") as fh:
                fh.write(json.dumps(row) + "\n")
            print(which, wid, tag, row.get("status"), row.get("top_p"), row.get("truth"), row.get("error", ""), flush=True)
    print("GATE_EVAL_DONE", which, view, gates)


if __name__ == "__main__":
    args = sys.argv[1:]
    view = "full640"
    if "--res" in args:
        i = args.index("--res"); view = {"640": "full640", "1280": "full1280"}[args[i + 1]]; del args[i:i + 2]
    if "--view" in args:
        i = args.index("--view"); view = args[i + 1]; del args[i:i + 2]
    main(args[0], args[1:], view)
