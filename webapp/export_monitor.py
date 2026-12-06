#!/usr/bin/env python3
"""Write the burn-monitor replay data the console reads.

Reads the committed burn-monitor runs (updates.jsonl + reports.jsonl) and writes
webapp/monitor_data.js, which defines window.MONITOR for monitor.html. Same idea
as export_demo.py: the page only reads saved pipeline output, no server or GPU.

One entry per gate in RUNS, so the console can toggle between gates. For each gate
the whole-burn run is split into flights (one capture flight each: pre-burn,
during-burn, post-burn), on a >=120 s gap, which is the monitor's own idle rule.
updates.jsonl concatenates three independent runs, one per Florida plot (plot1,
plot2, plot3); each restarts its window numbering at 1. Each flight's end-of-burn
report (cumulative) is attached.

    python3 webapp/export_monitor.py
"""
import json
import shutil
import sys
from datetime import datetime, timezone
from itertools import groupby
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
MONDIR = REPO / "experiments/burn-monitor/results/monitor"
OUT = REPO / "webapp/monitor_data.js"
FRAMES_SRC = REPO / "examples/burn-windows/hanna-hammock"   # frame per window, keyed by source_id
FRAMES_OUT = REPO / "webapp/frames/monitor"                 # served copy, one image per window
IDLE_S = 120.0  # same gap the monitor uses to end a flight

PHASE_LABEL = {"preburn": "pre-burn", "duringburn": "during burn", "postburn": "post-burn", "unknown": "flight"}

# One toggle option per gate. Both runs below have the full workflow (direction, alerts, reports). d3 and untouched
# groundhog only have gate-alone calls (no direction/reports), so they are not offered here.
RUNS = [
    {"id": "groundhog_ft", "dir": "burn-groundhog_ft_tiles-tiles16", "label": "groundhog-1 fine-tuned",
     "gate_note": "Our best gate (123/123 burn windows). Fine-tuned weights are not released.", "deployable": False},
    {"id": "bison", "dir": "burn-bison-tiles16", "label": "bison",
     "gate_note": "Base Labs hosted model, called via API. Not self-hostable.", "deployable": False},
]
DEFAULT_GATE = "groundhog_ft"


def load(run_dir, name):
    return [json.loads(l) for l in (run_dir / name).read_text().splitlines() if l.strip()]


def split_flights(windows):
    """Within one plot, break the windows into flights on the idle gap (timing is monotonic within a plot)."""
    flights, start = [], 0
    for k in range(1, len(windows) + 1):
        gap = k < len(windows) and (windows[k]["t_start"] - windows[k - 1]["t_end"] >= IDLE_S)
        if k == len(windows) or gap:
            flights.append((start, k))
            start = k
    return flights


def build_flights(run_dir):
    updates = load(run_dir, "updates.jsonl")
    reports = load(run_dir, "reports.jsonl")
    out, nseen = [], {}
    for burn, group in groupby(updates, key=lambda u: u.get("burn", "")):
        windows = list(group)
        preps = {r.get("generated_after_window"): r for r in reports if r.get("burn") == burn}
        for start, end in split_flights(windows):
            seg = windows[start:end]
            nseen[burn] = nseen.get(burn, 0) + 1
            counts = {}
            for u in seg:
                counts[u["status"]] = counts.get(u["status"], 0) + 1
            named = sum(1 for u in seg if (u.get("direction") or {}).get("direction_supported")
                        and (u.get("direction") or {}).get("direction") not in ("indeterminate", "no clear movement"))
            out.append({
                "plot": burn, "flight_no": nseen[burn], "phase": seg[0].get("phase", ""),
                "label": burn + " · flight " + str(nseen[burn]),
                "phase_label": PHASE_LABEL.get(seg[0].get("phase", ""), seg[0].get("phase", "")),
                "n_windows": len(seg), "clock_start": seg[0]["clock"], "clock_end": seg[-1]["clock"],
                "fire_windows": counts.get("fire", 0),
                "alerts": sum(len(u.get("alerts", [])) for u in seg),
                "named_directions": named,
                "windows": seg,
                "report": preps.get(seg[-1]["window"]),
            })
    return out


def copy_frames(gates):
    """Copy the best image per window (thermal overlay if present, else the plain frame) into webapp/frames/monitor/,
    named by source_id so the page can load frames/monitor/<source_id>.jpg. Returns the number copied."""
    if not FRAMES_SRC.exists():
        return 0
    sids = {u["source_id"] for g in gates for f in g["flights"] for u in f["windows"] if u.get("source_id")}
    if FRAMES_OUT.exists():
        shutil.rmtree(FRAMES_OUT)
    FRAMES_OUT.mkdir(parents=True)
    n = 0
    for sid in sorted(sids):
        d = FRAMES_SRC / sid
        if (d / "frame.jpg").exists():
            shutil.copyfile(d / "frame.jpg", FRAMES_OUT / (sid + ".jpg"))        # plain RGB (thermal off)
            n += 1
        if (d / "overlay.jpg").exists():
            shutil.copyfile(d / "overlay.jpg", FRAMES_OUT / (sid + ".hot.jpg"))  # thermal overlay (thermal on)
    return n


def build():
    gates = []
    for r in RUNS:
        run_dir = MONDIR / r["dir"]
        if not (run_dir / "updates.jsonl").exists():
            print(f"skip {r['id']}: {run_dir} not found", file=sys.stderr)
            continue
        flights = build_flights(run_dir)
        gates.append({
            "id": r["id"], "label": r["label"], "gate_note": r["gate_note"], "deployable": r["deployable"],
            "source": str(run_dir.relative_to(REPO)),
            "n_windows": sum(f["n_windows"] for f in flights),
            "flights": flights,
        })
    n_frames = copy_frames(gates)
    return {
        "generated": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%MZ"),
        "footage": "real" if n_frames else "standin",
        "frames_dir": "frames/monitor",
        "idle_s": IDLE_S,
        "default_gate": DEFAULT_GATE if any(g["id"] == DEFAULT_GATE for g in gates) else (gates[0]["id"] if gates else None),
        "gates": gates,
    }


def main():
    data = build()
    payload = json.dumps(data, default=str, separators=(",", ":"))
    OUT.write_text("// Generated by export_monitor.py. Do not edit by hand.\n"
                   "window.MONITOR = " + payload + ";\n")
    n_frames = len(list(FRAMES_OUT.glob("*.jpg"))) if FRAMES_OUT.exists() else 0
    print(f"wrote {OUT.relative_to(REPO)} · {len(data['gates'])} gates, {OUT.stat().st_size // 1024} KB "
          f"· footage={data['footage']} ({n_frames} frames)")
    for g in data["gates"]:
        print(f"  [{g['id']}] {g['label']}: {len(g['flights'])} flights, {g['n_windows']} windows"
              + ("  (default)" if g["id"] == data["default_gate"] else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
