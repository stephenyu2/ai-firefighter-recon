"""
Smoke tests for a running stack: the gateway in front of the model servers, as the containers (or
scripts/docker/native_smoke.sh) start it. Skipped unless RECON_SMOKE_GATEWAY is set, so a plain `pytest` run stays
offline.

In CI the upstream behind the gateway is the CPU-only stub (docker/stub/stub_server.py, compose profile "ci"); on a GPU
box the same tests run against the real servers. They check that the gateway is alive and enforces its key, that
every route answers in the shape the recon code reads, and then run the recon code itself through the gateway: the CLI
in agent mode on a synthetic 8-frame sequence, and the burn monitor over two synthetic windows (one with hot thermal
frames, one RGB-only, which the stub's decision model calls "unclear" so the deeper Qwen look runs), ending in the
end-of-burn report. Frames and thermal images are generated in the test, so no dataset is needed.

Settings (environment):
  RECON_SMOKE_GATEWAY   gateway base URL, for example http://127.0.0.1:4000 (required; unset skips every test)
  RECON_SMOKE_KEY       the gateway's master key (falls back to RECON_GATEWAY_KEY, then LITELLM_MASTER_KEY)
  RECON_SMOKE_LLM       chat route (default qwen38-27b-bf16)
  RECON_SMOKE_GATE      decision-model gate the monitor uses (default groundhog_ft_tiles; groundhog_self for the
                        untouched weights). Its gateway route is /recon/<gate with dashes>.
  RECON_SMOKE_DECIDER   decision model the CLI asks next to the brief (default d3; empty to skip)
  RECON_SMOKE_STUB      the stub's base URL; when set, the tests also check which upstream calls it answered
"""
import base64
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import requests
import tifffile
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

GATEWAY = os.environ.get("RECON_SMOKE_GATEWAY", "").rstrip("/")
pytestmark = pytest.mark.skipif(not GATEWAY, reason="RECON_SMOKE_GATEWAY not set (no running stack to test)")

KEY = os.environ.get("RECON_SMOKE_KEY") or os.environ.get("RECON_GATEWAY_KEY") or os.environ.get("LITELLM_MASTER_KEY", "")
LLM = os.environ.get("RECON_SMOKE_LLM", "qwen38-27b-bf16")
GATE = os.environ.get("RECON_SMOKE_GATE", "groundhog_ft_tiles")
DECIDER = os.environ.get("RECON_SMOKE_DECIDER", "d3")
STUB = os.environ.get("RECON_SMOKE_STUB", "").rstrip("/")
H = {"Authorization": f"Bearer {KEY}"}
T0 = 1_700_000_000.0


def route(name):
    """Gateway URL of a decision model's pass-through route (deciders d3 -> /recon/d3, groundhog_self -> ...)."""
    return f"{GATEWAY}/recon/{name.replace('_', '-')}"


# ---------------- synthetic frames ----------------

def jpeg_b64(color=(120, 110, 90), size=(320, 256)):
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode()


def tiff_b64(hot=True):
    c = np.full((256, 320), 25.0, np.float32)
    if hot:
        c[100:120, 140:170] = 350.0
    buf = io.BytesIO()
    tifffile.imwrite(buf, c)
    return base64.b64encode(buf.getvalue()).decode()


def write_frames(folder, n, start, thermal, step_s=5.0):
    """n frames of one textured, unmoving scene; with thermal, a Celsius TIFF per frame with a hot patch that drifts
    right. Returns recon_gateway.sequence Frames."""
    from recon_gateway.sequence import Frame
    rgb_dir, tif_dir = folder / "rgb", folder / "tiff"
    rgb_dir.mkdir(parents=True, exist_ok=True)
    tif_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    scene = (rng.random((256, 320, 3)) * 255).astype(np.uint8)
    frames = []
    for i in range(start, start + n):
        rgb = rgb_dir / f"frame{i:03d}.jpg"
        Image.fromarray(scene).save(rgb, quality=90)
        tif = None
        if thermal:
            c = np.full((256, 320), 25.0, np.float32)
            x = 100 + 4 * i
            c[110:130, x:x + 24] = 300.0 + i
            tif = tif_dir / f"frame{i:03d}.tiff"
            tifffile.imwrite(tif, c)
        frames.append(Frame(id=f"frame{i:03d}", rgb_path=rgb, tiff_path=tif, t=T0 + i * step_s))
    return frames


def stub_calls():
    if not STUB:
        return None
    r = requests.get(f"{STUB}/stub/calls", timeout=10)
    r.raise_for_status()
    return r.json()


def grew(before, after, kind):
    return (after or {}).get(kind, 0) - (before or {}).get(kind, 0)


@pytest.fixture
def recon_env(monkeypatch):
    """The environment the recon code reads, pointed at the gateway."""
    env = {"RECON_GATEWAY_KEY": KEY, "RECON_CLASSIFIER_URL": f"{GATEWAY}/recon/classifier",
           "RECON_LLM_URL": f"{GATEWAY}/v1", "RECON_LLM_MODEL": LLM}
    from recon_gateway import deciders as D
    env[D.URLS[GATE]] = route(GATE)
    if DECIDER:
        env[D.URLS[DECIDER]] = route(DECIDER)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    for k in ("RECON_API_KEY", "RECON_ALERT_WEBHOOK", "RECON_GUIDANCE", "RECON_RUN_TAG"):
        monkeypatch.delenv(k, raising=False)
    return env


# ---------------- gateway ----------------

def test_gateway_is_alive():
    r = requests.get(f"{GATEWAY}/health/liveliness", timeout=10)
    assert r.status_code == 200, r.text


def test_gateway_needs_its_key():
    body = {"model": LLM, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 4}
    r = requests.post(f"{GATEWAY}/v1/chat/completions", json=body, headers={"Authorization": "Bearer wrong-key"}, timeout=30)
    assert r.status_code in (400, 401, 403), r.text


def test_gateway_lists_the_chat_route():
    r = requests.get(f"{GATEWAY}/v1/models", headers=H, timeout=30)
    assert r.status_code == 200, r.text
    assert LLM in [m["id"] for m in r.json()["data"]]


# ---------------- each route answers in the shape the recon code reads ----------------

def test_chat_route_passes_check_routes(tmp_path):
    """gateway/litellm/check_routes.py, the check the runbook runs on real servers: plain reply, image log-probs, a
    tool call and JSON-schema output."""
    img = tmp_path / "frame.jpg"
    img.write_bytes(base64.b64decode(jpeg_b64()))
    env = {**os.environ, "SMOKE_IMAGE": str(img), "RECON_LLM_URL": f"{GATEWAY}/v1", "LITELLM_MASTER_KEY": KEY}
    p = subprocess.run([sys.executable, str(ROOT / "gateway" / "litellm" / "check_routes.py"), LLM], env=env,
                       capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stdout + p.stderr
    out = json.loads(p.stdout.strip().splitlines()[-1])
    assert out["plain"][0] == 200 and out["image_logprobs"][0] == 200
    assert out["tool_call"][1][0][0] == "detect_fire"
    assert set(out["json_schema"][1]) == {"status", "why"}


def test_classifier_route():
    body = {"frames": [{"id": "hot", "rgb_b64": jpeg_b64(), "tiff_b64": tiff_b64(True)},
                       {"id": "cold", "rgb_b64": jpeg_b64(), "tiff_b64": tiff_b64(False)},
                       {"id": "rgb", "rgb_b64": jpeg_b64()}], "models": ["dinov2_lora", "clip"]}
    r = requests.post(f"{GATEWAY}/recon/classifier", json=body, headers=H, timeout=300)
    assert r.status_code == 200, r.text
    frames = {f["id"]: f for f in r.json()["frames"]}
    assert set(frames) == {"hot", "cold", "rgb"}
    for f in frames.values():
        assert 0 <= f["dinov2_lora"]["p_fire"] <= 1 and isinstance(f["dinov2_lora"]["fire_recall_tuned"], bool)
        assert 0 <= f["clip"]["p_fire"] <= 1 and isinstance(f["clip"]["fire_default"], bool)
    # the thermal tool is arithmetic, so its numbers are exact whichever server answers
    hot = frames["hot"]["thermal"]
    assert hot["fire_present"] and hot["hot_pixels"] == 600 and hot["max_c"] == 350.0
    assert hot["centroid_xy"] == [round(154.5 / 320, 4), round(109.5 / 256, 4)]
    assert frames["cold"]["thermal"]["fire_present"] is False and frames["rgb"]["thermal"] is None


@pytest.mark.parametrize("name", sorted({GATE, DECIDER} - {""}))
def test_decision_model_route(name):
    from recon_gateway import cascade, deciders as D
    state = "8 aerial frames from one drone flight, in time order. " + \
            "The thermal camera covers 8 of the frames; 8 of them show pixels at or above 80 C."
    body = D.request_body(name, state, cascade.questions(), [jpeg_b64(), jpeg_b64()])
    r = requests.post(route(name), json=body, headers=H, timeout=900)
    assert r.status_code == 200, r.text
    a = r.json()["answers"]
    assert a["status"]["choice"] in D.STATUS_TO_BRIEF
    assert set(a["status"]["probabilities"]) == {"fire", "smoke_only", "none", "unclear"}
    assert 0 <= a["fire_visible"]["noul"] <= 1


# ---------------- the recon code through the gateway ----------------

def test_cli_agent_writes_a_brief(tmp_path, recon_env):
    """python -m recon_gateway in agent mode: classifier, fixed image probes, the planner's tool calls, the JSON
    writeup and (with RECON_SMOKE_DECIDER) a decision model, all through the gateway."""
    write_frames(tmp_path / "seq", 8, 0, thermal=True)
    before = stub_calls()
    cmd = [sys.executable, "-m", "recon_gateway", "--frames", str(tmp_path / "seq" / "rgb"), "--tiffs",
           str(tmp_path / "seq" / "tiff"), "--mode", "agent", "--model", LLM, "--out", str(tmp_path / "brief")]
    if DECIDER:
        cmd += ["--deciders", DECIDER]
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    p = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=900)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-4000:]
    md = (tmp_path / "brief.md").read_text()
    assert md.startswith("# Reconnaissance brief") and "| Fire / smoke |" in md
    res = json.loads((tmp_path / "brief.json").read_text())
    assert res["evidence"]["detection"]["thermal_frames"] == 8
    assert res["evidence"]["detection"]["thermal_fire_frames"] == 8
    assert res["planner"]["finished"] and res["planner"]["turns"][0]["tool_calls"]
    assert [t["tool"] for t in res["trace"]][:4] == ["detect_fire", "track_spread", "fixed_probes", "planner"]
    assert res["brief"]["fire_smoke"]["status"] in ("fire", "smoke only", "no fire or smoke", "indeterminate")
    if DECIDER:
        assert res["deciders"][DECIDER]["status"] in ("fire", "smoke only", "no fire or smoke", "indeterminate")
    after = stub_calls()
    if after is not None:
        assert grew(before, after, "classifier") >= 1 and grew(before, after, "chat_logprobs") >= 3
        assert grew(before, after, "chat_tools") >= 1 and grew(before, after, "chat_json") >= 1
        if DECIDER:
            assert grew(before, after, "d3" if DECIDER.startswith("d3") else "systemone") >= 1


def test_burn_monitor_over_two_windows(tmp_path, recon_env, monkeypatch):
    """The burn monitor: a window with hot thermal frames (the decision model's call stands, the tracker runs, the
    first-fire alert goes out), then an RGB-only window (no thermal facts; with the stub the decision model says
    "unclear" and the deeper Qwen look decides), then the end-of-burn report written by the LLM."""
    from recon_gateway import monitor as M
    from recon_gateway.sequence import Sequence
    monkeypatch.setattr(M.time, "sleep", lambda s: None)  # a failing route fails the test at once instead of retrying
    hot = write_frames(tmp_path / "w1", 8, 0, thermal=True)
    rgb_only = write_frames(tmp_path / "w2", 8, 8, thermal=False)
    before = stub_calls()
    mon = M.BurnMonitor(gate=GATE, view="tiles16", llm_model=LLM, run_tag="smoke/monitor")
    u1 = mon.process(Sequence(id="w1", frames=hot))
    u2 = mon.process(Sequence(id="w2", frames=rgb_only))
    rep = mon.finish()

    for u in (u1, u2):
        assert u["decided_by"] != "error", u.get("error")
        assert not u.get("deep_look_failed"), u.get("deep_look")
        assert u["message"].startswith(u["clock"])
    assert u1["thermal"]["frames"] == 8 and u1["thermal"]["max_c"] >= 300
    tools1 = [c["tool"] for c in u1["tools_called"]]
    if STUB:  # canned answers: the outcome of each window is known
        assert u1["status"] == "fire" and u1["decided_by"] == "decision model"
        assert "track_burn" in tools1 and u1["alerts"] and u1["alerts"][0]["delivered"]
        assert u2["decided_by"] == "deep look" and u2["escalated_by"] == "rule"
        planner = [c["tool"] for c in u2["tools_called"] if c["by"] == "qwen planner"]
        assert planner and planner[-1] == "finish"
    assert rep is not None and rep["windows_covered"] == [1, 2]
    assert rep["narrative_by"] == "model", rep.get("model_error")
    from recon_gateway import burn_report
    assert burn_report.markdown(rep).startswith("# ")
    after = stub_calls()
    if after is not None:
        assert grew(before, after, "systemone" if GATE.startswith("groundhog") else "d3") == 2
        assert grew(before, after, "classifier") >= 2 and grew(before, after, "chat_json") >= 2
