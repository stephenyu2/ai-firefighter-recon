# The recon pipeline client: the brief CLI (python -m recon_gateway) and the burn monitor
# (experiments/burn-monitor/run_monitor.py). CPU only; every model call goes through the gateway service.
# Build from the repo root:  docker build -f docker/app/Dockerfile -t recon-app .
# Run-time mounts (compose.yaml): RECON_DATA_ROOT read-only at /data, a results folder at /out.
# Commands: brief, monitor, check, help (docker/app/entrypoint.sh). No model weights and no keys are in this image.
FROM python:3.12.12-slim-bookworm

# the uid that writes results; match your own uid (id -u) when /out is a host folder
ARG APP_UID=1000

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app/src \
    APP_HOME=/app \
    OUT_DIR=/out \
    RECON_DATA_ROOT=/data

# requirements.txt with every version fixed by constraints.txt
COPY requirements.txt docker/app/constraints.txt /tmp/
RUN pip install -r /tmp/requirements.txt -c /tmp/constraints.txt && rm /tmp/requirements.txt /tmp/constraints.txt

RUN useradd --create-home --uid "${APP_UID}" --shell /usr/sbin/nologin recon \
    && mkdir -p /out /data && chown recon:recon /out

WORKDIR /app
# only the code the CLI and the burn monitor import, plus the two index files they read
COPY src/ src/
COPY experiments/burn-monitor/*.py experiments/burn-monitor/
COPY experiments/decision-cascade/fullburn_cascade.py experiments/decision-cascade/
COPY experiments/gateway-model-trials/run_briefs.py experiments/gateway-model-trials/sequences.json experiments/gateway-model-trials/
COPY experiments/full-burn-benchmark/results/florida_index.csv experiments/full-burn-benchmark/results/
COPY training/flame3-lora/index.csv training/flame3-lora/
# run_monitor.py writes next to itself (results/monitor/<tag>); send that to the mounted results folder
RUN ln -s /out experiments/burn-monitor/results
COPY --chmod=0755 docker/app/entrypoint.sh /usr/local/bin/recon

USER recon
WORKDIR /out
ENTRYPOINT ["recon"]
CMD ["help"]
