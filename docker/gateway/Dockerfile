# LiteLLM gateway: the one endpoint (and the one key) the app uses for every model.
# Build from the repo root:  docker build -f docker/gateway/Dockerfile -t recon-gateway .
# Run-time settings, all from the environment (compose.yaml and the git-ignored env file):
#   LITELLM_MASTER_KEY   required, starts with sk-; clients send it as "Authorization: Bearer <key>"
#   UPSTREAM_*           base URL of each model service, for example UPSTREAM_QWEN=http://qwen:8000,
#                        UPSTREAM_CLASSIFIER=http://classifier:8010, UPSTREAM_D3=http://d3:8030,
#                        UPSTREAM_GROUNDHOG=http://groundhog:8000 (full list in render_config.py).
#                        A route whose variable is unset is left out, so it fails fast instead of timing out.
#   UPSTREAM_API_KEY     sent to the model servers (default "none"; they have no auth)
# No model weights and no keys are in this image.
FROM python:3.12.12-slim-bookworm

# keep in step with LITELLM_VERSION in scripts/runbook/env.sh and the litellm line in requirements.lock
ARG LITELLM_VERSION=1.104.2
# the uid that owns the log folder; match your own uid if you bind-mount a host folder there
ARG GATEWAY_UID=1000

# LITELLM_LOCAL_MODEL_COST_MAP: use the price map bundled with litellm instead of fetching it at start
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    LITELLM_LOCAL_MODEL_COST_MAP=True \
    GATEWAY_HOME=/srv/gateway \
    GATEWAY_PORT=4000

COPY docker/gateway/requirements.lock /tmp/requirements.lock
RUN pip install -c /tmp/requirements.lock "litellm[proxy]==${LITELLM_VERSION}" "pyyaml==6.0.3" \
    && rm /tmp/requirements.lock

RUN useradd --create-home --uid "${GATEWAY_UID}" --shell /usr/sbin/nologin gateway \
    && mkdir -p /srv/gateway/logs && chown -R gateway:gateway /srv/gateway

# the committed config and callbacks, read-only; config.yaml is written next to them at start
COPY --chmod=0644 gateway/litellm/config.example.yaml gateway/litellm/custom_callbacks.py /srv/gateway/
COPY --chmod=0644 docker/gateway/render_config.py /srv/gateway/
COPY --chmod=0755 docker/gateway/entrypoint.sh /usr/local/bin/gateway-entrypoint

USER gateway
WORKDIR /srv/gateway
EXPOSE 4000
HEALTHCHECK --interval=15s --timeout=5s --start-period=60s --retries=5 \
    CMD ["python", "-c", "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/health/liveliness' % os.environ.get('GATEWAY_PORT', '4000'), timeout=4)"]
ENTRYPOINT ["gateway-entrypoint"]
