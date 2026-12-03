#!/bin/sh
# Starts the LiteLLM gateway inside its container (docker/gateway/Dockerfile).
#   1. checks LITELLM_MASTER_KEY (from the env file; never baked into the image)
#   2. writes config.yaml from gateway/litellm/config.example.yaml, pointing each route at the compose service named
#      in its UPSTREAM_* variable (render_config.py; routes without one are left out)
#   3. runs litellm on 0.0.0.0:GATEWAY_PORT (4000). Compose publishes it on 127.0.0.1 only.
# The request log (custom_callbacks.py) goes to $GATEWAY_HOME/logs/requests.jsonl; mount a folder there to keep it.
set -eu
GATEWAY_HOME=${GATEWAY_HOME:-/srv/gateway}
die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

key=${LITELLM_MASTER_KEY:-}
[ -n "$key" ] || die "LITELLM_MASTER_KEY is not set; put it in the env file (scripts/docker writes one with a random key)"
case $key in
  sk-change-me*) die "LITELLM_MASTER_KEY is still the placeholder; set a random key" ;;
  sk-*) ;;
  *) die "LITELLM_MASTER_KEY must start with sk-" ;;
esac
# the model servers have no auth; the config still sends this header, so it needs a value
export UPSTREAM_API_KEY="${UPSTREAM_API_KEY:-none}"

# custom_callbacks.py reads the pass-through routes from LITELLM_CONFIG and logs next to itself, and litellm loads
# the callback module from the folder that holds the config, so config, callbacks and logs all live in GATEWAY_HOME
export LITELLM_CONFIG="$GATEWAY_HOME/config.yaml"
mkdir -p "$GATEWAY_HOME/logs" || die "cannot create $GATEWAY_HOME/logs; a mounted log folder must be writable by uid $(id -u)"
python "$GATEWAY_HOME/render_config.py" "$GATEWAY_HOME/config.example.yaml" "$LITELLM_CONFIG"

exec litellm --config "$LITELLM_CONFIG" --host 0.0.0.0 --port "${GATEWAY_PORT:-4000}" --num_workers 1
