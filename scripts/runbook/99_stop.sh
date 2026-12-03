#!/bin/bash
# Stops everything 40_serve.sh started: the gateway, the classifier and the vLLM and groundhog containers.
# Training containers run in the foreground of their scripts; stop those with Ctrl-C.
# Nothing on disk is removed. Remember to stop or delete the cloud VM itself: it bills while it is up.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

# port_pids PORT: pids listening on PORT (empty when neither lsof nor fuser is installed)
port_pids() {
  if command -v lsof >/dev/null; then lsof -t -iTCP:"$1" -sTCP:LISTEN 2>/dev/null || true
  elif command -v fuser >/dev/null; then fuser "$1/tcp" 2>/dev/null || true; fi
}

# stop_svc NAME PORT PATTERN: stops the pid in $STATE/NAME.pid and its children, then, as a fallback, whatever still
# listens on PORT with PATTERN in its command line (in case the pid file is stale or missing)
stop_svc() {
  local name=$1 port=$2 pattern=$3 pidfile=$STATE/$1.pid pid t
  if [ -f "$pidfile" ]; then
    pid=$(cat "$pidfile")
    if kill -0 "$pid" 2>/dev/null; then
      log "stopping $name (pid $pid)"
      pkill -TERM -P "$pid" 2>/dev/null || true
      kill -TERM "$pid" 2>/dev/null || true
    fi
    rm -f "$pidfile"
  fi
  for pid in $(port_pids "$port"); do
    if ps -o args= -p "$pid" 2>/dev/null | grep -q -- "$pattern"; then
      log "stopping $name (pid $pid, still listening on port $port)"
      kill -TERM "$pid" 2>/dev/null || true
    fi
  done
  for t in 1 2 3 4 5 6 7 8 9 10; do
    curl -s -o /dev/null --max-time 2 "http://127.0.0.1:$port/" || return 0
    [ "$t" = 10 ] || sleep 1
  done
  log "WARNING: something still answers on port $port ($name); find it with: lsof -i :$port (or ss -ltnp), and stop it"
}

stop_svc litellm "$PORT_GATEWAY" litellm
stop_svc classifier "$PORT_CLASSIFIER" http_server.py
for c in recon-qwen recon-qwen-probe recon-groundhog-ft recon-groundhog-self; do
  if [ -n "$($DOCKER ps -aq -f "name=^$c\$")" ]; then
    log "stopping $c"
    $DOCKER stop "$c" >/dev/null || true
    $DOCKER rm -f "$c" >/dev/null 2>&1 || true
  fi
  rm -f "$STATE/$c.pid"
done
log "stopped. GPUs in use now:"
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv 2>/dev/null || true
