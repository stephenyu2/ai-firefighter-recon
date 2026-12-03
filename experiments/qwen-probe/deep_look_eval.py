"""The cascade's deeper look on the 20 test sequences with a given Qwen3.8-27B route, on the same evidence for every route.

For each test sequence (../gateway-model-trials/sequences.json) this runs recon_gateway.cascade.deep_look: guided image
probes on every frame (smoke_visible and flames_visible at 640 x 512), the planner, the writeup and the policy checks,
with the decision model's answer attached as evidence. The decision model's answer is not asked again: it is the
recorded first answer of the groundhog_ft_tiles gate in the tiles16 view (GATE, from
../burn-monitor/results/gates.jsonl), so both LLM routes see the same gate evidence, and the "thermal camera disagrees"
note is added exactly when cascade.run would add it (from the cached measurements in
../burn-monitor/results/measurements.jsonl). Every sequence gets the deeper look, including the ones the 0.80 rule
would have accepted; the record keeps both the deeper look's status and the status the cascade would have returned.

Routes are gateway model names (PROBE_BASE_MODEL, default qwen38-27b-bf16; PROBE_LORA_MODEL, default
qwen38-27b-probe-lora), or given on the command line. Needs the gateway (RECON_LLM_URL, RECON_CLASSIFIER_URL,
RECON_GATEWAY_KEY), because the deeper look also runs the classifier on every frame.

Four test sequences (FL-A, FL-D, FL-F, FL-N) are Florida plot 1, which the probe LoRA trained on; they are reported
separately from the 16 held-out ones.

Usage: python deep_look_eval.py [run|summary] [ROUTE ...]
run appends one line per (route, sequence) to results/deep_look.jsonl (full agent runs in results/deep_look_runs/) and
skips pairs already there; summary writes results/deep_look_summary.json. With no command it does both.
"""
import json
import os
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE.parent / "gateway-model-trials"))
from recon_gateway import cascade  # noqa: E402

RES = HERE / "results"
OUT, RUNS, SUMMARY = RES / "deep_look.jsonl", RES / "deep_look_runs", RES / "deep_look_summary.json"
GATES = HERE.parent / "burn-monitor/results/gates.jsonl"
MEAS = HERE.parent / "burn-monitor/results/measurements.jsonl"
GATE = "groundhog_ft_tiles@tiles16q60"
DECIDER = "groundhog_ft_tiles"


def routes(argv=()):
    return list(argv) or [os.environ.get("PROBE_BASE_MODEL", "qwen38-27b-bf16"),
                          os.environ.get("PROBE_LORA_MODEL", "qwen38-27b-probe-lora")]


def jl(p):
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()] if p.exists() else []


def right(status, truth):
    """As experiments/burn-monitor/summarize.py: fire must be called fire; no fire may be "no fire or smoke" or "smoke only"."""
    return status == "fire" if truth == "fire" else status in ("no fire or smoke", "smoke only")


def first_answers():
    """Sequence id -> the gate's recorded first answer, in the shape cascade.ask returns."""
    out = {}
    for r in jl(GATES):
        if r.get("set") == "tests" and r.get("gate") == GATE and r.get("ok"):
            out[r["id"]] = {"decider": DECIDER, "status": r["status"], "status_probabilities": r["probs"],
                            "top_p": r["top_p"], "p_fire_visible": r["p_fire_visible"]}
    return out


def measurements():
    return {r["id"]: r["det"] for r in jl(MEAS) if r.get("set") == "tests"}


def run(names):
    from run_briefs import SEQS, load  # ../gateway-model-trials: the test sequences and their loader
    RES.mkdir(exist_ok=True)
    firsts, dets = first_answers(), measurements()
    missing = [s["id"] for s in SEQS if s["id"] not in firsts or s["id"] not in dets]
    if missing:
        raise SystemExit(f"no recorded {GATE} answer or measurements for {missing}")
    done = {(r["route"], r["id"]) for r in jl(OUT) if r.get("ok")}
    for route in names:
        for s in SEQS:
            sid = s["id"]
            if (route, sid) in done:
                continue
            first, det = firsts[sid], dets[sid]
            why = ("the thermal camera saw pixels at or above 80 C but the decision model did not call fire"
                   if cascade.thermal_conflict(first, det) else None)
            accepted = cascade.accepted(first, det=det)
            t0 = time.time()
            res = cascade.deep_look(load(s), first, DECIDER, llm_model=route, run_tag=f"qwen-probe/deep/{route}/{sid}",
                                    why=why)
            plot = re.search(r"plot\d", sid).group(0) if sid.startswith("FL") else "sycan"
            cascade_status = first["status"] if accepted else res["status"]
            row = {"route": route, "id": sid, "truth": s["truth"], "plot": plot, "held_out": plot != "plot1",
                   "ok": "run" in res,  # every attempt failed: recorded, and tried again on the next run
                   "gate": GATE, "gate_status": first["status"], "gate_top_p": first["top_p"], "gate_accepted": accepted,
                   "why_escalated": why, "status": res["status"], "right": right(res["status"], s["truth"]),
                   "llm_status": res.get("llm_status"), "measured_status": res.get("measured_status"),
                   "policy_corrections": res.get("policy_corrections"), "failed_attempts": res["failed_attempts"],
                   "cascade_status": cascade_status, "cascade_right": right(cascade_status, s["truth"]),
                   "seconds": round(time.time() - t0, 1)}
            if "run" in res:
                probes = res["run"]["evidence"]["probes"]
                row["flames_yes_frames"] = sum(p["flames_visible"]["answer"] == "yes" for p in probes.values()
                                               if "flames_visible" in p)
                (RUNS / route).mkdir(parents=True, exist_ok=True)
                (RUNS / route / f"{sid}.json").write_text(json.dumps(res["run"], indent=1))
            with open(OUT, "a") as fh:
                fh.write(json.dumps(row) + "\n")
            print(route, sid, s["truth"], res["status"], "cascade:", cascade_status, flush=True)
    print("DEEP_LOOK_EVAL_DONE", names)


def summarize(names):
    latest = {}
    for r in jl(OUT):
        if r.get("ok"):
            latest[(r["route"], r["id"])] = r
    out = {"gate": GATE, "routes": {}}
    for route in names:
        rs = [r for (rt, _), r in latest.items() if rt == route]
        if not rs:
            continue

        def counts(sub, key):
            return {"right": sum(r[key] for r in sub), "of": len(sub),
                    "fire_right": sum(r[key] for r in sub if r["truth"] == "fire"),
                    "fire": sum(r["truth"] == "fire" for r in sub),
                    "no_fire_right": sum(r[key] for r in sub if r["truth"] == "no_fire"),
                    "no_fire": sum(r["truth"] == "no_fire" for r in sub)}
        held = [r for r in rs if r["held_out"]]
        seen = [r for r in rs if not r["held_out"]]
        out["routes"][route] = {
            "deep_look": {"all": counts(rs, "right"), "held_out": counts(held, "right"), "seen_plot1": counts(seen, "right")},
            "cascade": {"all": counts(rs, "cascade_right"), "held_out": counts(held, "cascade_right")},
            "indeterminate": sum(r["status"] == "indeterminate" for r in rs),
            "sequences_without_a_finished_deep_look": 20 - len(rs),
            "failed_attempts": sum(len(r["failed_attempts"]) for r in rs)}
    if len(names) == 2:
        a, b = names
        common = sorted({i for rt, i in latest if rt == a} & {i for rt, i in latest if rt == b})
        out["status_changed"] = [{"id": i, a: latest[(a, i)]["status"], b: latest[(b, i)]["status"],
                                  "truth": latest[(a, i)]["truth"]}
                                 for i in common if latest[(a, i)]["status"] != latest[(b, i)]["status"]]
    RES.mkdir(exist_ok=True)
    SUMMARY.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    args = sys.argv[1:]
    cmd = args.pop(0) if args and args[0] in ("run", "summary") else "both"
    names = routes(args)
    if cmd in ("run", "both"):
        run(names)
    if cmd in ("summary", "both"):
        summarize(names)
