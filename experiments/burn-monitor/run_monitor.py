"""The whole workflow on recorded flights: the burn monitor (src/recon_gateway/monitor.py) fed one window at a time.

burn   Each Florida plot is one burn: its pre-burn, during-burn and post-burn flights in capture order, one monitor per
       plot. The flights are hours apart, so the monitor's idle trigger fires between them and writes an end-of-burn
       report from what it has seen so far; the last report (end of stream) covers the whole plot.
tests  The 20 test sequences, each as its own one-window burn (accuracy of the call with model-chosen routing).

Usage: python run_monitor.py SET GATE [--view full640|full1280|tiles16] [--rule-only] [--plots plot1,plot2] [--tag NAME]
                            [--llm ROUTE]
--llm is the gateway route of the deeper look and the reports (default: RECON_LLM_MODEL, else qwen38-27b-bf16; the
one-GPU container stack serves qwen38-27b-fp8).
--view is how the decision model sees each window (recon_gateway.cascade.VIEWS; the larger copies come from
prep_hires.py, as in gate_eval.py). The classifier, the thermal facts and the deeper look always use the 640 frames.
Writes results/monitor/<tag>/updates.jsonl (one status update per window, the JSON the console reads),
reports.jsonl and reports/<plot>-<n>.md. Re-running a tag starts it over."""
import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
sys.path.insert(0, str(HERE.parent / "gateway-model-trials"))
sys.path.insert(0, str(HERE))
from recon_gateway import burn_report  # noqa: E402
from recon_gateway.monitor import BurnMonitor, to_json  # noqa: E402
from gate_eval import with_view  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("set", choices=["burn", "tests"])
    p.add_argument("gate")
    p.add_argument("--view", default="full640", choices=["full640", "full1280", "tiles16"])
    p.add_argument("--rule-only", action="store_true", help="no next_action question: the plain cascade rule")
    p.add_argument("--plots", default="plot1,plot2,plot3")
    p.add_argument("--tag", default=None)
    p.add_argument("--llm", default=os.environ.get("RECON_LLM_MODEL") or "qwen38-27b-bf16")
    a = p.parse_args()
    tag = a.tag or f"{a.set}-{a.gate}{'' if a.view == 'full640' else '-' + a.view}{'-rule' if a.rule_only else ''}"
    out = HERE / "results" / "monitor" / tag
    if out.exists():
        shutil.rmtree(out)
    (out / "reports").mkdir(parents=True)

    def write_update(meta):
        def f(u):
            with open(out / "updates.jsonl", "a") as fh:
                fh.write(to_json({**meta, **u}) + "\n")
            print(meta.get("source_id", ""), u["message"], "| tools:", ",".join(f"{c['tool']}({c['by']})" for c in u["tools_called"][2:]),
                  f"| {u['seconds']}s", flush=True)
        return f

    def write_report(plot):
        def f(r):
            with open(out / "reports.jsonl", "a") as fh:
                fh.write(to_json({"burn": plot, **r}) + "\n")
            n = sum(1 for _ in open(out / "reports.jsonl"))
            (out / "reports" / f"{plot}-{n}.md").write_text(burn_report.markdown(r))
            print(f"REPORT {plot} ({r['trigger']}, by {r['narrative_by']}): {r['narrative']['headline']}", flush=True)
        return f

    t0 = time.time()
    if a.set == "burn":
        import florida
        for plot in a.plots.split(","):
            mon = BurnMonitor(gate=a.gate, view=a.view, ai_routing=not a.rule_only, run_tag=f"monitor/{tag}/{plot}", llm_model=a.llm,
                              on_report=write_report(plot))
            try:
                for wid, _, phase, truth, seq in florida.stream(plots=[plot]):
                    mon.on_update = write_update({"burn": plot, "phase": phase, "truth": truth, "source_id": wid})
                    mon.process(with_view(seq, a.view))
            finally:
                mon.finish()  # the report is written even if the run stops early
    else:
        from run_briefs import SEQS, load
        for s in SEQS:
            mon = BurnMonitor(gate=a.gate, view=a.view, ai_routing=not a.rule_only, run_tag=f"monitor/{tag}/{s['id']}", llm_model=a.llm,
                              on_update=write_update({"burn": s["id"], "truth": s["truth"], "source_id": s["id"],
                                                      "thermal_given": s["thermal"]}))
            mon.process(with_view(load(s), a.view))
    print(f"MONITOR_DONE {tag} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
