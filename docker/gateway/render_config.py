"""Writes the config the gateway container runs with, from gateway/litellm/config.example.yaml (which stays unchanged).

The example config sends each route to a server on 127.0.0.1:PORT. In the container every server is another compose
service, so each port has an UPSTREAM_* variable holding that service's base URL (scheme, host and port, no path):

    UPSTREAM_QWEN=http://qwen:8000   turns   http://127.0.0.1:8001/v1   into   http://qwen:8000/v1

A route whose variable is empty or unset is left out of the written config. A call to it then fails at once (404 for a
pass-through path, 400 for a model name) instead of being retried against an address where nothing listens.
UPSTREAM_GROUNDHOG_SELF adds one route the example config does not have: /recon/groundhog-self, the untouched
groundhog-1 (the groundhog_self gate), which the runbook calls directly instead of through the gateway.

Usage: python render_config.py SRC DEST   (prints one line per route it kept and per route it left out)"""
import os
import re
import sys

import yaml

# port in config.example.yaml -> variable with the base URL of the service that answers on it
PORTS = {
    8001: "UPSTREAM_QWEN",          # qwen38-27b-bf16 (the route the burn monitor and cascade call by default)
    8002: "UPSTREAM_QWEN_FP8",      # qwen38-27b-fp8
    8003: "UPSTREAM_QWEN_INT4",     # qwen38-27b-int4
    8004: "UPSTREAM_QWEN_NVFP4",    # qwen38-27b-nvfp4
    8005: "UPSTREAM_QWEN_VL",       # qwen3vl-4b
    8006: "UPSTREAM_QWEN_PROBE",    # qwen38-27b-probe-lora
    8010: "UPSTREAM_CLASSIFIER",    # /recon/classifier
    8011: "UPSTREAM_KAI",           # /recon/kai
    8012: "UPSTREAM_CLEF",          # /recon/clef
    8013: "UPSTREAM_CLEF_FLASH",    # /recon/clef-flash
    8014: "UPSTREAM_D3",            # /recon/d3
    8015: "UPSTREAM_D3_RTX",        # /recon/d3-rtx
    8016: "UPSTREAM_D3_MINI",       # /recon/d3-mini
    8017: "UPSTREAM_D3_FLASH",      # /recon/d3-flash
    8020: "UPSTREAM_GROUNDHOG",     # /recon/groundhog-ft-tiles
}
LOCAL = re.compile(r"^http://127\.0\.0\.1:(\d+)(/.*)?$")
BASE = re.compile(r"^https?://[^/\s]+$")


def upstream(var, env):
    """The base URL in var, or None when it is empty or unset. Anything other than scheme://host[:port] is an error."""
    v = (env.get(var) or "").strip().rstrip("/")
    if not v:
        return None
    if not BASE.match(v):
        raise SystemExit(f"{var}={v!r} must be a base URL such as http://qwen:8000 (no path)")
    return v


def rewrite(url, env):
    """(new_url, None), or (None, reason) when the route has no upstream in this container."""
    m = LOCAL.match(str(url))
    if not m:
        return url, None  # already points somewhere other than 127.0.0.1: keep it as written
    var = PORTS.get(int(m.group(1)))
    if var is None:
        return None, f"no UPSTREAM_* variable for port {m.group(1)}; add it to PORTS in docker/gateway/render_config.py"
    base = upstream(var, env)
    return (base + (m.group(2) or ""), None) if base else (None, f"{var} not set")


def render(cfg, env):
    """Returns (config, kept, dropped): kept and dropped are lists of (route, target or reason) for the log."""
    kept, dropped = [], []
    models = []
    for m in cfg.get("model_list") or []:
        params = m.get("litellm_params") or {}
        new, why = rewrite(params.get("api_base", ""), env)
        if new is None:
            dropped.append((m["model_name"], why))
            continue
        models.append({**m, "litellm_params": {**params, "api_base": new}})
        kept.append((m["model_name"], new))
    general = dict(cfg.get("general_settings") or {})
    routes = []
    for ep in general.get("pass_through_endpoints") or []:
        new, why = rewrite(ep.get("target", ""), env)
        if new is None:
            dropped.append((ep["path"], why))
            continue
        routes.append({**ep, "target": new})
        kept.append((ep["path"], new))
    self_base = upstream("UPSTREAM_GROUNDHOG_SELF", env)
    if self_base:
        template = next((ep for ep in routes if ep["path"] == "/recon/groundhog-ft-tiles"), None)
        headers = (template or {}).get("headers") or {"Authorization": "Bearer os.environ/UPSTREAM_API_KEY",
                                                      "content-type": "application/json"}
        routes.append({"path": "/recon/groundhog-self", "target": f"{self_base}/v1/systemone", "headers": headers})
        kept.append(("/recon/groundhog-self", f"{self_base}/v1/systemone"))
    general["pass_through_endpoints"] = routes
    return {**cfg, "model_list": models, "general_settings": general}, kept, dropped


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: render_config.py SRC DEST")
    src, dest = sys.argv[1:]
    with open(src) as fh:
        cfg = yaml.safe_load(fh)
    out, kept, dropped = render(cfg, os.environ)
    if not kept:
        raise SystemExit("no gateway route has an upstream: set at least one UPSTREAM_* variable (see docker/gateway/Dockerfile)")
    with open(dest, "w") as fh:
        fh.write("# Written by docker/gateway/render_config.py at container start from gateway/litellm/config.example.yaml.\n")
        yaml.safe_dump(out, fh, sort_keys=False)
    for route, target in kept:
        print(f"route on   {route} -> {target}")
    for route, why in dropped:
        print(f"route off  {route} ({why})")


if __name__ == "__main__":
    main()
