#!/bin/bash
# Stops and removes every container of the stack, in any profile. Images, weights, results and the gateway key are
# kept; the d3 kernel cache and the gateway request log volumes are kept too unless you pass --volumes.
#
#   bash scripts/docker/stop.sh [--volumes]
set -euo pipefail
# shellcheck source=scripts/docker/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
need_docker
compose --profile '*' down --remove-orphans "$@"
rm -f "$SETTINGS"
log "stopped"
