"""The deeper look's per-frame flames check on every held-out labeled frame, for the untouched Qwen3.8-27B and the
flames-probe LoRA (training/qwen-probe), through the gateway.

Each frame is asked exactly as the deeper look asks it: recon_gateway.tools.decide with the flames_visible question and
the observer guidance as system message, the frame at 640 x 512 (Frame.rgb_b64(max_side=640), JPEG quality 90), one
request at a time, answer read by score_options from the first token's top 20 log-probs. Frames: the held-out set of
training/qwen-probe/prepare_rows.py (every labeled Florida plot 2 frame and every Sycan test-group frame; none of them
was trained on). PROBE_POSTBURN=1 also asks about the 116 Florida plot 2 post-burn frames, which have no label: the
summary reports only the share called fire there, the place a "burned ground means fire" shortcut would show.

Routes are gateway model names (gateway/litellm/config.example.yaml), set with PROBE_BASE_MODEL (default
qwen38-27b-bf16) and PROBE_LORA_MODEL (default qwen38-27b-probe-lora), or given on the command line. The gateway turns
thinking off on both. Gateway URL and key: RECON_LLM_URL, RECON_CLASSIFIER_URL (required by the client, not called
here) and RECON_GATEWAY_KEY, as for every other experiment (gateway/README.md).

Usage: python probe_eval.py [run|summary] [ROUTE ...]
run appends one line per (route, frame) to results/probes.jsonl and skips pairs already there, so an interrupted run
resumes; summary writes results/probes_summary.json. With no command it does both.
"""
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
from recon_gateway import tools as T  # noqa: E402
from recon_gateway.sequence import Frame  # noqa: E402

RES = HERE / "results"
OUT, SUMMARY = RES / "probes.jsonl", RES / "probes_summary.json"
QUESTION = "flames_visible"


def routes(argv=()):
    return list(argv) or [os.environ.get("PROBE_BASE_MODEL", "qwen38-27b-bf16"),
                          os.environ.get("PROBE_LORA_MODEL", "qwen38-27b-probe-lora")]


def load(name, path):
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def prep():
    return load("qwen_probe_prepare_rows", ROOT / "training/qwen-probe/prepare_rows.py")


def trainer():
    """For the metric definitions (the job reports the same ones on its held-out rows)."""
    return load("qwen_probe_train", ROOT / "training/qwen-probe/train_qwen_probe.py")


def jl(p):
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()] if p.exists() else []


def log_odds(raw_top):
    """log P(A) - log P(B) from the raw top log-probs (exact "A" and "B" tokens). A letter outside the top 20 gets the
    20th log-prob, an upper bound, so the ranking stays usable for AUROC."""
    lp = dict((t, v) for t, v in raw_top)
    floor = min(v for _, v in raw_top)
    return lp.get("A", floor) - lp.get("B", floor)


def postburn_frames():
    """Florida plot 2 post-burn frames (no label, never trained on), in the same shape as prepare_rows' frames."""
    G = prep().groundhog()
    _, held_src, _ = G.split_frames()
    fl = held_src["florida plot2"]
    return [{"uid": r.uid, "source": "florida plot2", "plot": r.plot, "phase": r.phase, "y": None, "rgb": str(r.rgb),
             "hot_fraction": None, "small_hot": False} for r in fl[fl.y == -1].sort_values("t").itertuples()]


def run(names):
    RES.mkdir(exist_ok=True)
    P = prep()
    system = P.deep_look_system()
    _, held, _ = P.labeled_frames()
    if os.environ.get("PROBE_POSTBURN") == "1":
        held = held + postburn_frames()
    done = {(r["route"], r["uid"]) for r in jl(OUT) if r.get("ok")}
    for route in names:
        ep = T.Endpoints(llm_model=route, run_tag=f"qwen-probe/frames/{route}")
        for f in held:
            if (route, f["uid"]) in done:
                continue
            base = {"route": route, "uid": f["uid"], "source": f["source"], "plot": f["plot"], "phase": f["phase"],
                    "y": f["y"], "hot_fraction": f["hot_fraction"], "small_hot": f["small_hot"]}
            t0 = time.perf_counter()
            try:
                a = T.decide(ep, Frame(id="f01", rgb_path=Path(f["rgb"])), [QUESTION], system=system)[QUESTION]
                row = {**base, "ok": True, "p_yes": a["probabilities"]["yes"], "answer": a["answer"],
                       "coverage": a["coverage"], "raw_top_logprobs": a["raw_top_logprobs"],
                       "seconds": round(time.perf_counter() - t0, 3)}
            except Exception as e:  # noqa: BLE001 - recorded, the next frame still runs
                row = {**base, "ok": False, "error": f"{type(e).__name__}: {str(e)[:300]}"}
            with open(OUT, "a") as fh:
                fh.write(json.dumps(row) + "\n")
            print(route, f["uid"], row.get("answer"), row.get("p_yes"), f["y"], row.get("error", ""), flush=True)
    print("PROBE_EVAL_DONE", names)


def summarize(names):
    M = trainer()
    latest = {}
    for r in jl(OUT):
        if r.get("ok"):
            latest[(r["route"], r["uid"])] = r
    out = {"question": QUESTION, "small_fire": "fire frame with 0 < hot fraction < 0.005 (80 C)", "routes": {}}
    for route in names:
        every = [r for (rt, _), r in latest.items() if rt == route]
        rs = [r for r in every if r["y"] in (0, 1)]
        unlabeled = [r for r in every if r["y"] is None]
        if not rs:
            continue

        def m(sub):
            ys = [r["y"] for r in sub]
            return M.binary_metrics([r["p_yes"] if r["coverage"] > 0 else None for r in sub],
                                    [None if r["answer"] is None else int(r["answer"] == "yes") for r in sub], ys,
                                    [log_odds(r["raw_top_logprobs"]) for r in sub])
        groups = {"all": rs, "small fire": [r for r in rs if r["small_hot"]],
                  "large fire": [r for r in rs if r["y"] == 1 and not r["small_hot"]]}
        for r in rs:
            groups.setdefault(f"{r['source']} / {r['plot']} / {r['phase']}", []).append(r)
        out["routes"][route] = {k: m(v) for k, v in groups.items() if v}
        if unlabeled:
            out["routes"][route]["post-burn (no label) called fire"] = \
                f"{sum(r['answer'] == 'yes' for r in unlabeled)}/{len(unlabeled)}"
    if len(names) == 2 and all(n in out["routes"] for n in names):
        a, b = names
        common = sorted({u for rt, u in latest if rt == a and latest[(rt, u)]["y"] in (0, 1)}
                        & {u for rt, u in latest if rt == b and latest[(rt, u)]["y"] in (0, 1)})
        right = {(rt, u): (latest[(rt, u)]["answer"] == ("yes" if latest[(rt, u)]["y"] else "no")) for rt in names
                 for u in common}
        out["paired"] = {"frames": len(common),
                         f"right with {a} only": sum(right[(a, u)] and not right[(b, u)] for u in common),
                         f"right with {b} only": sum(right[(b, u)] and not right[(a, u)] for u in common)}
    RES.mkdir(exist_ok=True)
    SUMMARY.write_text(json.dumps(out, indent=1))
    print(json.dumps({rt: v["all"] for rt, v in out["routes"].items()}, indent=1))
    return out


if __name__ == "__main__":
    args = sys.argv[1:]
    cmd = args.pop(0) if args and args[0] in ("run", "summary") else "both"
    names = routes(args)
    if cmd in ("run", "both"):
        run(names)
    if cmd in ("summary", "both"):
        summarize(names)
