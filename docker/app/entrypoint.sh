#!/bin/sh
# Runs the recon pipeline inside its container (docker/app/Dockerfile). Every model call goes through the gateway.
# Commands:
#   brief ARGS...    one reconnaissance brief: python -m recon_gateway ARGS (writes brief.json/.md under OUT_DIR
#                    unless --out says otherwise)
#   monitor ARGS...  the burn monitor on recorded flights: experiments/burn-monitor/run_monitor.py ARGS
#                    (results in /out/monitor/<tag>, the image links them there)
#   check            checks that the gateway answers and lists the model routes it serves
#   help             this text
#   anything else    run as a command, for example: python, sh
# Settings (environment):
#   LITELLM_MASTER_KEY or RECON_GATEWAY_KEY   the gateway key (from the env file)
#   GATEWAY_URL      default http://gateway:4000; the RECON_*_URL variables below default to routes on it
#   RECON_LLM_MODEL  gateway route for the LLM in a brief (default qwen38-27b-bf16)
#   RECON_DATA_ROOT  the prepared data, mounted read-only (default /data)
#   OUT_DIR          where results go (default /out)
set -eu
APP_HOME=${APP_HOME:-/app}
OUT_DIR=${OUT_DIR:-/out}
GATEWAY_URL=${GATEWAY_URL:-http://gateway:4000}
GATEWAY_URL=${GATEWAY_URL%/}
die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

# the same routes as experiments/gateway-model-trials/gateway_env.sh, on the gateway service
RECON_GATEWAY_KEY=${RECON_GATEWAY_KEY:-${LITELLM_MASTER_KEY:-}}
RECON_LLM_URL=${RECON_LLM_URL:-$GATEWAY_URL/v1}
RECON_LLM_MODEL=${RECON_LLM_MODEL:-qwen38-27b-bf16}
RECON_CLASSIFIER_URL=${RECON_CLASSIFIER_URL:-$GATEWAY_URL/recon/classifier}
RECON_D3_URL=${RECON_D3_URL:-$GATEWAY_URL/recon/d3}
RECON_GROUNDHOG_FT_TILES_URL=${RECON_GROUNDHOG_FT_TILES_URL:-$GATEWAY_URL/recon/groundhog-ft-tiles}
RECON_GROUNDHOG_SELF_URL=${RECON_GROUNDHOG_SELF_URL:-$GATEWAY_URL/recon/groundhog-self}
RECON_DATA_ROOT=${RECON_DATA_ROOT:-/data}
export RECON_GATEWAY_KEY RECON_LLM_URL RECON_LLM_MODEL RECON_CLASSIFIER_URL RECON_D3_URL \
  RECON_GROUNDHOG_FT_TILES_URL RECON_GROUNDHOG_SELF_URL RECON_DATA_ROOT

need_key() { [ -n "$RECON_GATEWAY_KEY" ] || die "no gateway key: set LITELLM_MASTER_KEY (the env file) or RECON_GATEWAY_KEY"; }
need_out() {
  mkdir -p "$OUT_DIR/monitor" 2>/dev/null && [ -w "$OUT_DIR/monitor" ] \
    || die "cannot write to $OUT_DIR; a mounted results folder must be writable by uid $(id -u)"
}

cmd=${1:-help}
[ $# -gt 0 ] && shift
case $cmd in
  brief)
    need_key; need_out
    cd "$OUT_DIR"
    exec python -m recon_gateway "$@"
    ;;
  monitor)
    need_key; need_out
    # run_monitor.py writes to experiments/burn-monitor/results, which the image links to OUT_DIR/monitor
    exec python "$APP_HOME/experiments/burn-monitor/run_monitor.py" "$@"
    ;;
  check)
    need_key
    exec python - <<'EOF'
import json, os, sys, urllib.error, urllib.request

base = os.environ["RECON_LLM_URL"].rsplit("/v1", 1)[0]
try:
    urllib.request.urlopen(base + "/health/liveliness", timeout=10).read()
    req = urllib.request.Request(os.environ["RECON_LLM_URL"] + "/models",
                                 headers={"Authorization": "Bearer " + os.environ["RECON_GATEWAY_KEY"]})
    models = [m["id"] for m in json.load(urllib.request.urlopen(req, timeout=10))["data"]]
except (urllib.error.URLError, OSError, KeyError, ValueError) as e:
    sys.exit(f"gateway check failed at {base}: {e}")
print(f"gateway up at {base}; model routes: {', '.join(models) or 'none'}")
EOF
    ;;
  help|-h|--help)
    sed -n '2,/^set -eu/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'
    ;;
  *)
    exec "$cmd" "$@"
    ;;
esac
