#!/bin/bash
# Step 5: score the new weights with the repo's own evaluation, through the gateway started by 40_serve.sh.
#   gate_eval.py   tests and burn, gate groundhog_ft_tiles, view tiles16 (the gate alone)
#   run_monitor.py burn and tests, same gate and view (the whole workflow: gate, deeper look, alerts, reports)
#   summarize.py   results/summary.json, then a side-by-side with the committed numbers
# The committed results would hide a rerun (gate_eval.py skips every window already in results/gates.jsonl and reuses
# the cached classifier measurements), so the first run moves experiments/burn-monitor/results to
# results.published on this machine (a local change; do not commit it). Later runs resume where they stopped, unless
# the weights changed: when the groundhog fine-tune or the detector is newer than the last evaluation (FORCE=1 on 20 or
# 30), the old results are moved to results.prev-<time> and the evaluation starts over.
# A gate window that failed (server error) stops the script after that set; run it again once the server is fixed,
# and only the failed windows are asked again.
# Optional: EVAL_GROUNDHOG_SELF=1 (needs SERVE_GROUNDHOG_SELF=1) also scores the untouched groundhog-1 gate;
# EVAL_QWEN_PROBE=1 (needs SERVE_QWEN_PROBE=1) runs experiments/qwen-probe probe_eval.py and deep_look_eval.py.
# Time: about 32 minutes for the burn in the whole workflow on one gate GPU in the original run; plan 1 to 2 hours.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
PY=$VENV/bin/python
BM=$REPO/experiments/burn-monitor
[ -f "$REPO/gateway/litellm/.env.local" ] || die "no gateway key file; run 40_serve.sh first"
for u in "http://127.0.0.1:$PORT_GATEWAY/health/liveliness" "http://127.0.0.1:$PORT_CLASSIFIER/health" \
         "http://127.0.0.1:$PORT_QWEN/v1/models" "http://127.0.0.1:$PORT_GROUNDHOG/health"; do
  curl -sf -o /dev/null --max-time 5 "$u" || die "$u is not answering; run 40_serve.sh first"
done
if [ "${EVAL_GROUNDHOG_SELF:-0}" = 1 ]; then
  curl -sf -o /dev/null --max-time 5 "http://127.0.0.1:$PORT_GROUNDHOG_SELF/health" \
    || die "the untouched groundhog is not up on port $PORT_GROUNDHOG_SELF; run 40_serve.sh with SERVE_GROUNDHOG_SELF=1"
fi

# the gateway's URLs and key (gateway_env.sh reads gateway/litellm/.env.local; nothing is printed)
set +u; source "$REPO/experiments/gateway-model-trials/gateway_env.sh"; set -u
export RECON_GROUNDHOG_FT_TILES_URL=http://127.0.0.1:$PORT_GATEWAY/recon/groundhog-ft-tiles
[ "${EVAL_GROUNDHOG_SELF:-0}" = 1 ] && export RECON_GROUNDHOG_SELF_URL=http://127.0.0.1:$PORT_GROUNDHOG_SELF/v1/systemone

if [ ! -d "$BM/results.published" ]; then
  log "moving the committed burn-monitor results to experiments/burn-monitor/results.published"
  mv "$BM/results" "$BM/results.published"
  mkdir -p "$BM/results"
fi
# which weights the results in results/ belong to: the modification times of the fine-tune's weight files and of the
# detector's head (README, LICENSE and NOTICE files added by 60_publish_hf.sh do not count)
weights=$("$PY" - "$CKPT/groundhog/groundhog-fire-gate/final" "$DETECTOR_DIR/detector" <<'EOF'
import sys
from pathlib import Path
gh, det = (Path(a) for a in sys.argv[1:])
files = [*gh.glob("*.safetensors"), *gh.glob("config.json"), *det.glob("head.pt")]
print(max((int(f.stat().st_mtime) for f in files), default=0), len(files))
EOF
)
if [ -f "$STATE/eval-weights" ] && [ "$(cat "$STATE/eval-weights")" != "$weights" ] && [ -n "$(ls -A "$BM/results")" ]; then
  prev=$BM/results.prev-$(date -u +%Y%m%d-%H%M%S)
  log "the weights changed since the last evaluation; moving its results to ${prev#"$REPO"/} and starting over"
  mv "$BM/results" "$prev"; mkdir -p "$BM/results"
fi
# no results (new weights, or results/ emptied by hand): the run_monitor markers no longer apply
[ -n "$(ls -A "$BM/results")" ] || rm -f "$STATE"/eval-*.done
echo "$weights" >"$STATE/eval-weights"

cd "$BM"
step() {  # step MARKER COMMAND...: run once, log to $LOGS/eval-MARKER.log
  local m=$1; shift
  if marked "eval-$m"; then log "$m already done"; return; fi
  log "$m: $* (log: $LOGS/eval-$m.log)"
  "$@" 2>&1 | tee "$LOGS/eval-$m.log"
  mark "eval-$m"
}
# gate_eval.py resumes by itself (it skips windows already in results/gates.jsonl), so it simply runs again. It records
# a failed request as an ok=false row and still exits 0, so count the windows that have no answer yet.
gate() {  # gate SET GATE LOG
  log "gate_eval $1 $2"
  "$PY" gate_eval.py "$1" "$2" --view tiles16 2>&1 | tee -a "$LOGS/$3"
  local failed
  failed=$("$PY" - "$1" "$2@tiles16q60" <<'EOF'
import json, sys
rows = [json.loads(l) for l in open("results/gates.jsonl") if l.strip()]
mine = [r for r in rows if r["set"] == sys.argv[1] and r["gate"] == sys.argv[2]]
ok = {r["id"] for r in mine if r.get("ok")}
print(len({r["id"] for r in mine if not r.get("ok")} - ok))
EOF
)
  [ "$failed" = 0 ] || die "$failed $1 windows of $2 failed (errors in results/gates.jsonl and $LOGS/$3). Check the server
       (40_serve.sh, $LOGS), then run this script again: only the failed windows are asked again"
}
gate tests groundhog_ft_tiles eval-gate-tests.log
gate burn groundhog_ft_tiles eval-gate-burn.log
if [ "${EVAL_GROUNDHOG_SELF:-0}" = 1 ]; then
  gate tests groundhog_self eval-gate-self.log
  gate burn groundhog_self eval-gate-self.log
fi
# run_monitor.py starts a tag over each time, so each run is marked done once it finishes
step monitor-burn "$PY" run_monitor.py burn groundhog_ft_tiles --view tiles16
step monitor-tests "$PY" run_monitor.py tests groundhog_ft_tiles --view tiles16
"$PY" summarize.py burn-groundhog_ft_tiles-tiles16 tests-groundhog_ft_tiles-tiles16 >"$LOGS/eval-summary.json"
log "wrote experiments/burn-monitor/results/summary.json"

# ---- new run next to the committed one ----
"$PY" - <<'EOF'
import json
new = json.load(open("results/summary.json"))
pub = json.load(open("results.published/summary.json"))
G = "groundhog_ft_tiles@tiles16q60"
def gate(d, table, key):
    r = d.get(table, {}).get(G)
    return "-" if r is None else str(r.get(key))
print(f"\n{'gate alone (' + G + ')':58} {'this run':>12} {'committed':>12}")
for table, key in [("tests_all_20", "right"), ("tests_held_out_16", "right"), ("tests_all_20", "small_rgb_right"),
                   ("tests_all_20", "confident_errors"), ("burn_all", "right"), ("burn_held_out_plot2", "right"),
                   ("burn_all", "confident_errors"), ("burn_all", "confident_errors_with_thermal_check")]:
    print(f"  {table + ' ' + key:56} {gate(new, table, key):>12} {gate(pub, table, key):>12}")
print(f"\n{'whole workflow':58} {'this run':>12} {'committed':>12}")
for tag in ("burn-groundhog_ft_tiles-tiles16", "tests-groundhog_ft_tiles-tiles16"):
    for key in ("scored", "right", "decided_by", "seconds_median"):
        a = new.get("monitor:" + tag, {}).get(key, "-")
        b = pub.get("monitor:" + tag, {}).get(key, "-")
        print(f"  {tag + ' ' + key:56} {str(a):>12} {str(b):>12}")
EOF

if [ "${EVAL_QWEN_PROBE:-0}" = 1 ]; then
  curl -sf -o /dev/null "http://127.0.0.1:$PORT_QWEN_PROBE/v1/models" || die "the probe LoRA server is not up (SERVE_QWEN_PROBE=1 40_serve.sh)"
  QP=$REPO/experiments/qwen-probe
  cd "$QP"
  log "probe_eval.py (resumes by itself)"; "$PY" probe_eval.py 2>&1 | tee -a "$LOGS/eval-probe.log"
  log "deep_look_eval.py (resumes by itself)"; "$PY" deep_look_eval.py 2>&1 | tee -a "$LOGS/eval-deep-look.log"
fi
log "evaluation done; logs in $LOGS, results in experiments/burn-monitor/results"
