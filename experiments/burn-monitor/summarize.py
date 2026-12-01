"""Numbers for the burn-monitor writeup, from results/gates.jsonl and results/monitor/<tag>/.

Gate scoring (the decision model's call alone, before any escalation):
  right               fire sequences called "fire"; no-fire sequences called "no fire or smoke" or "smoke only"
  fire_recall         fire windows called fire;  no_fire_specificity  no-fire windows not called fire
  balanced_accuracy   the mean of the two, so a model that leans toward "fire" is not rewarded for the many fire windows
  accepted            the 0.80 rule takes the call (no escalation)
  confident_errors    accepted and wrong: the cascade has no second look at these, so they are its real misses
  confident_errors_with_thermal_check  the same with the thermal check of cascade.accepted (a call other than fire
                      while the thermal camera saw pixels at or above 80 C is escalated, not accepted), computed from
                      the cached measurements so older rows are scored the same way
  complete            the gate has a result for every window in the table (a partial run is flagged, not hidden)
Views: GATE is the 640 x 512 frames, GATE@1280 the 1280 x 1024 frames, GATE@tiles16q60 the tiles16 view.
On the burn, windows are scored only where the truth is known (during-burn fire, pre-burn no fire); post-burn and plot 3
have no ground truth, so for those only the share called fire is reported.

Held out: the fine-tuned groundhog trained on Florida plot 1 and on Sycan flights without a test group, so every table
used to judge it covers only plot 2 and the four Sycan test sequences ("held_out" tables). The "all" tables include
plot 1 and are for the models that never trained on any of it. RGB-only rows are split out, because with thermal the
call is easy for every model.
Usage: python summarize.py [TAG ...]    (monitor runs to summarize; gates are always summarized)"""
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
SMALL_RGB = {f"FL-{c}_plot2_smallfire_rgb" for c in "GHIJKLM"}


def jl(p):
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def right(status, truth):
    return status == "fire" if truth == "fire" else status in ("no fire or smoke", "smoke only")


def held_out(r):
    return r.get("plot") in ("plot2", "sycan")


def _frac(xs):
    return round(sum(xs) / len(xs), 3) if xs else None


CURRENT_VIEWS = ("", "@1280", "@tiles16q60")
MEAS = {(r["set"], r["id"]): r["det"] for r in jl(RES / "measurements.jsonl")}


def current(gate):
    return "@" not in gate or any(gate.endswith(v) for v in CURRENT_VIEWS if v)


def conflict(r):
    return r["status"] != "fire" and MEAS.get((r["set"], r["id"]), {}).get("thermal_fire_frames", 0) > 0


def gate_table(rows, where=lambda r: True):
    out = {}
    ref = {r["id"] for r in rows if where(r)}
    for g in sorted({r["gate"] for r in rows if current(r["gate"])}):
        rs = {r["id"]: r for r in rows if r["gate"] == g and r.get("ok") and where(r)}.values()  # last result per window
        scored = [r for r in rs if r["truth"] in ("fire", "no_fire")]
        if not rs:
            continue
        acc = [r for r in scored if r["accepted"]]
        fire = [right(r["status"], r["truth"]) for r in scored if r["truth"] == "fire"]
        none = [right(r["status"], r["truth"]) for r in scored if r["truth"] == "no_fire"]
        rec, spec = _frac(fire), _frac(none)
        sec = sorted(r["seconds"] for r in rs)
        out[g] = {"complete": {r["id"] for r in rs} >= ref, "n": len(scored), "right": sum(fire) + sum(none),
                  "fire_recall": f"{sum(fire)}/{len(fire)}" if fire else None,
                  "no_fire_specificity": f"{sum(none)}/{len(none)}" if none else None,
                  "balanced_accuracy": round((rec + spec) / 2, 3) if rec is not None and spec is not None else None,
                  "accepted": len(acc), "confident_errors": sum(not right(r["status"], r["truth"]) for r in acc),
                  "confident_errors_with_thermal_check": sum(not right(r["status"], r["truth"]) and not conflict(r)
                                                             for r in acc),
                  "escalated": len(scored) - len(acc), "median_s": sec[len(sec) // 2]}
        small = [r for r in rs if r["id"] in SMALL_RGB]
        if small:
            out[g]["small_rgb_right"] = sum(right(r["status"], r["truth"]) for r in small)
            out[g]["small_rgb_confident_errors"] = sum(r["accepted"] and not right(r["status"], r["truth"]) for r in small)
        uns = [r for r in rs if r["truth"] == "unscored"]
        if uns:
            out[g]["no_truth_called_fire"] = f"{sum(r['status'] == 'fire' for r in uns)}/{len(uns)}"
    return out


def monitor_summary(tag, where=lambda u: True):
    ups = [u for u in jl(RES / "monitor" / tag / "updates.jsonl") if where(u)]
    reps = jl(RES / "monitor" / tag / "reports.jsonl")
    scored = [u for u in ups if u.get("truth") in ("fire", "no_fire")]
    tools = Counter((c["tool"], c["by"]) for u in ups for c in u["tools_called"] if c["by"] != "always")
    esc = Counter(u.get("escalated_by") for u in ups)
    names = {"fire": "fire", "smoke_only": "smoke only", "none": "no fire or smoke", "unclear": "indeterminate"}
    # on windows the model sent to a second look, what the plain rule would have answered (the decision model's call)
    model_esc = [u for u in scored if u.get("escalated_by") == "model" and u.get("status_probabilities")]
    gate_call = lambda u: names[max(u["status_probabilities"], key=u["status_probabilities"].get)]
    changed = [(u["source_id"], gate_call(u), u["status"], u["truth"]) for u in model_esc if gate_call(u) != u["status"]]
    fire = [right(u["status"], u["truth"]) for u in scored if u["truth"] == "fire"]
    none = [right(u["status"], u["truth"]) for u in scored if u["truth"] == "no_fire"]
    secs = sorted(u["seconds"] for u in ups)
    dirs = [u["direction"] for u in ups if u.get("direction")]
    return {
        "windows": len(ups), "scored": len(scored), "right": sum(fire) + sum(none),
        "fire_recall": f"{sum(fire)}/{len(fire)}" if fire else None,
        "no_fire_specificity": f"{sum(none)}/{len(none)}" if none else None,
        "no_truth_called_fire": f"{sum(u['status'] == 'fire' for u in ups if u.get('truth') == 'unscored')}/"
                                f"{sum(1 for u in ups if u.get('truth') == 'unscored')}",
        "decided_by": dict(Counter(u["decided_by"] for u in ups)),
        "deep_looks": {"rule": esc.get("rule", 0), "model": esc.get("model", 0)},
        "deep_look_failed": sum(1 for u in ups if u.get("deep_look_failed")),
        "model_second_looks_that_changed_the_call": changed,
        "next_action": dict(Counter((u.get("next_action") or {}).get("choice") for u in ups)),
        "tool_calls": {f"{t} by {b}": n for (t, b), n in sorted(tools.items())},
        "alerts": [(u["burn"], u["clock"], a["by"], a["why"]) for u in ups for a in u.get("alerts", [])],
        "direction_updates": len(dirs),
        "direction_named": sum(1 for d in dirs if d["direction_supported"]
                               and d["direction"] not in ("indeterminate", "no clear movement")),
        "seconds_median": secs[len(secs) // 2] if secs else None, "seconds_total": round(sum(secs)),
        "reports": [(r["burn"], r["trigger"], r["narrative_by"], r["windows_covered"], len(r["policy_corrections"]))
                    for r in reps if where({"burn": r["burn"], "plot": r["burn"]})],
    }


def main(tags):
    gates = jl(RES / "gates.jsonl")
    tests = [r for r in gates if r["set"] == "tests"]
    burn = [r for r in gates if r["set"] == "burn"]
    rgb = lambda r: not r.get("thermal") and not r.get("thermal_frames")
    out = {
        "tests_all_20": gate_table(tests),
        "tests_held_out_16": gate_table(tests, held_out),
        "tests_held_out_rgb_only": gate_table(tests, lambda r: held_out(r) and rgb(r)),
        "burn_all": gate_table(burn),
        "burn_held_out_plot2": gate_table(burn, held_out),
        "burn_held_out_plot2_by_phase": {ph: gate_table(burn, lambda r, ph=ph: held_out(r) and r.get("phase") == ph)
                                         for ph in ("preburn", "duringburn", "postburn")},
    }
    for t in tags:
        out[f"monitor:{t}"] = monitor_summary(t)
        out[f"monitor:{t}:held_out"] = monitor_summary(t, lambda u: u.get("burn") == "plot2" or u.get("plot") == "plot2"
                                                       or str(u.get("burn", "")).startswith(("FL-B", "FL-C", "FL-E", "FL-G", "FL-H",
                                                                                            "FL-I", "FL-J", "FL-K", "FL-L", "FL-M",
                                                                                            "FL-O", "FL-P", "SY-")))
    print(json.dumps(out, indent=1))
    (RES / "summary.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
