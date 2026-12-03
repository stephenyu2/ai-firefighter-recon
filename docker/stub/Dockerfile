# CI-only mock upstream (compose profile "ci"): answers the classifier, d3, groundhog (Infinity) and Qwen (vLLM) APIs
# with deterministic canned answers, so the gateway and the recon code can be tested on a CPU runner with no weights.
# It is never part of the real stack. Build context: the repo root.
#   docker build -f docker/stub/Dockerfile -t recon-stub .
FROM python:3.12.13-slim-trixie

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1

# fastapi and uvicorn at the versions the gateway image pins; the gateway's lock file pins their dependencies too
COPY docker/gateway/requirements.lock /tmp/requirements.lock
RUN pip install -c /tmp/requirements.lock fastapi==0.143.0 uvicorn==0.54.0 && rm /tmp/requirements.lock

WORKDIR /app
COPY docker/stub/stub_server.py /app/stub_server.py

USER nobody
EXPOSE 9000
HEALTHCHECK --interval=5s --timeout=3s --start-period=5s --retries=10 \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:9000/health', timeout=2)"]
CMD ["python", "/app/stub_server.py", "--host", "0.0.0.0", "--port", "9000"]
