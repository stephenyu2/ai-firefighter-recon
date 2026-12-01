"""
Offline tests for the burn monitor (src/recon_gateway/monitor.py), the live spread tracker (burn_tracker.py), the
end-of-burn report (burn_report.py), the System One request formats for the Gemma-based decision models, and the
groundhog fine-tuning rows. No network, no GPU, no dataset images: frames and thermal images are synthetic, and the
decision model, the deeper look and the LLM are stubbed.
"""
import json
import os
import random
import re
import sys
from pathlib import Path

import numpy as np
import pytest
import tifffile
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "training" / "groundhog-sft"))

from recon_gateway import burn_report, cascade, deciders as D, monitor as M  # noqa: E402
from recon_gateway.burn_tracker import BurnTracker, angular_gap, thermal_stats  # noqa: E402
from recon_gateway.sequence import Frame, Sequence, alias  # noqa: E402

T0 = 1_700_000_000.0


# ---------------- synthetic burn ----------------

def make_frames(tmp_path, n, step_s, centers, start=0):
    """n frames step_s apart over one textured, unmoving scene; frame i has a hot square centred at centers(i)."""
    rng = np.random.default_rng(0)
    scene = (rng.random((128, 160, 3)) * 255).astype(np.uint8)
    frames = []
    for i in range(start, start + n):
        rgb = tmp_path / f"f{i:03d}.jpg"
        if not rgb.exists():
            Image.fromarray(scene).save(rgb, quality=95)
        c = np.full((128, 160), 25.0, np.float32)
        cx, cy = centers(i)
        if cx is not None:
            x, y = int(cx * 160), int(cy * 128)
            c[max(0, y - 4):y + 4, max(0, x - 4):x + 4] = 300.0
        tif = tmp_path / f"f{i:03d}.tiff"
        tifffile.imwrite(tif, c)
        frames.append(Frame(id=f"plot9_duringburn_{i:04d}", rgb_path=rgb, tiff_path=tif, t=T0 + i * step_s,
                            src_id=f"plot9_duringburn_{i:04d}"))
    return frames


def test_thermal_stats_match_the_server_rules():
    c = np.full((100, 200), 20.0, np.float32)
    c[10:20, 150:170] = 120.0
    s = thermal_stats(c)
    assert s["fire_present"] and s["hot_pixels"] == 200 and s["hot_fraction"] == 0.01 and s["max_c"] == 120.0
    assert s["centroid_xy"] == [round(159.5 / 200, 4), round(14.5 / 100, 4)]
    assert thermal_stats(np.zeros((4, 4)))["centroid_xy"] is None


def test_tracker_names_a_direction_only_over_a_long_enough_baseline(tmp_path):
    # the hot square crosses from left to right over 10 minutes, one frame every 30 s
    frames = make_frames(tmp_path, 21, 30.0, lambda i: (0.2 + 0.03 * i, 0.5))
    bt = BurnTracker()
    bt.add(frames[:6])  # 2.5 min of history: too short
    early = bt.assess(frames[5].t)
    assert not early["direction_supported"] and "needs at least" in early["reason"]
    bt.add(frames)
    a = bt.assess(frames[-1].t)
    assert a["direction_supported"] and a["direction"] == "toward right of frame"
    assert a["compared_span_s"] == pytest.approx(600.0)
    assert "toward right of frame" in a["display"]


def test_tracker_remembers_the_last_direction_when_the_fire_leaves_the_frame(tmp_path):
    frames = make_frames(tmp_path, 21, 30.0, lambda i: (0.5, 0.8 - 0.03 * i))  # moving up
    bt = BurnTracker()
    bt.add(frames)
    assert bt.assess(frames[-1].t)["direction"] == "toward top of frame"
    gone = make_frames(tmp_path, 25, 30.0, lambda i: (None, None), start=21)  # no hot pixels any more
    bt.add(gone)
    a = bt.assess(gone[-1].t)
    assert not a["direction_supported"]
    assert a["last_supported"]["direction"] == "toward top of frame"
    assert a["display"].startswith("Last seen spreading toward top of frame")
    assert bt.segments and bt.segments[0]["direction"] == "toward top of frame"


def test_tracker_ignores_frames_without_thermal_and_duplicates(tmp_path):
    frames = make_frames(tmp_path, 3, 30.0, lambda i: (0.5, 0.5))
    bt = BurnTracker()
    bt.add(frames + frames)
    bt.add([Frame(id="x", rgb_path=frames[0].rgb_path, tiff_path=None, t=T0 + 999)])
    assert len(bt.history) == 3


def test_angular_gap():
    assert angular_gap("toward top of frame", "toward top-left of frame") == 45
    assert angular_gap("toward right of frame", "toward left of frame") == 180
    assert angular_gap("toward right of frame", "no clear movement") is None


# ---------------- request formats ----------------

def test_request_formats_per_model_family():
    q = cascade.questions()
    d3 = D.request_body("d3", "facts", q, ["AAA"])
    assert d3["state"] == "facts" and d3["images"] == ["data:image/jpeg;base64,AAA"]
    gh = D.request_body("groundhog", "facts", q, ["AAA", "BBB"])
    content = gh["state"]["messages"][0]["content"]
    assert gh["model"] == D.MODEL_NAMES["groundhog"] and "images" not in gh
    assert content[0] == {"type": "text", "text": "facts"} and content[2]["image_url"]["url"] == "data:image/jpeg;base64,BBB"
    ft = D.request_body("groundhog_ft", "facts", q, ["AAA", "BBB"])
    assert ft["model"] == "groundhog-1-ft" and ft["state"]["messages"] == gh["state"]["messages"]


def test_training_state_is_what_the_server_renders():
    """The OneJev protocol puts a request with images in the prompt as the pretty JSON of its messages, each image URL
    replaced by <image:N>. The fine-tuning rows' state must be exactly that text."""
    text = "8 aerial frames from one drone flight, in time order. No thermal camera data is available."
    body = D.request_body("groundhog_ft", text, {}, ["AAA", "BBB"])
    msgs = json.loads(json.dumps(body["state"]))
    for k, part in enumerate(p for p in msgs["messages"][0]["content"] if p["type"] == "image_url"):
        part["image_url"]["url"] = f"<image:{k + 1}>"
    rendered = json.dumps(msgs, indent=2)
    assert D.onejev_state(text, 2) == rendered
    assert rendered.startswith('{\n  "messages": [\n    {\n      "role": "user",') and '"url": "<image:2>"' in rendered


def test_every_decision_model_url_comes_from_the_environment(monkeypatch):
    for k in ("RECON_SYSTEMONE_URL", "RECON_GROUNDHOG_FT_URL"):
        monkeypatch.delenv(k, raising=False)
    for name in ("bison", "groundhog", "groundhog_ft"):
        with pytest.raises(KeyError):
            D.url(name)
    monkeypatch.setenv("RECON_SYSTEMONE_URL", "http://s1.test")
    assert D.url("bison") == D.url("groundhog") == "http://s1.test"


def test_no_hosting_names_or_urls_in_the_gateway_source():
    """The public repo names the hosting platform only under deploy/ (so this test reads the name from there); the
    gateway reads endpoints from the environment. The training folders read the host's variables only through the
    wrapper in deploy/training/."""
    host = (ROOT / "deploy" / "README.md").read_text().splitlines()[0].rsplit(" ", 1)[-1].lower()
    assert len(host) > 3
    for p in (ROOT / "src" / "recon_gateway").glob("*.py"):
        text = p.read_text().lower()
        assert host not in text and "https://" not in text, p.name
    for p in [q for d in ("training/groundhog-sft", "training/d3-sft", "training/qwen-probe", "experiments/qwen-probe")
              for q in (ROOT / d).glob("*")]:
        if p.suffix in (".py", ".sh", ".md"):
            text = p.read_text()
            assert host not in text.lower() and "BT_" not in text, p.name
    # the provider-neutral runbook must work without deploy/ and the hosting platform's CLI (named there too)
    cli = re.search(r"(\w+) train push", (ROOT / "deploy" / "README.md").read_text()).group(1).lower()
    for p in [ROOT / "docs" / "runbook.md", *sorted((ROOT / "scripts" / "runbook").glob("*.sh"))]:
        text = p.read_text()
        assert host not in text.lower() and cli not in text.lower() and "BT_" not in text, p.name
        assert "deploy/" not in text and "\u2014" not in text, p.name


# ---------------- monitor (stubbed) ----------------

@pytest.fixture
def env(monkeypatch):
    for k, v in {"RECON_CLASSIFIER_URL": "http://classifier.test", "RECON_LLM_URL": "http://llm.test/v1"}.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(M.T, "detect_fire", lambda ep, seq, cache: {"thermal_frames": 8, "frames": [
        {"thermal_hot_percent": 0.4, "thermal_max_c": 210.0}] * 8})
    # no test reaches an LLM: a report falls back to its template at once
    monkeypatch.setattr(M.T.Endpoints, "chat", lambda self, *a, **k: (_ for _ in ()).throw(RuntimeError("no llm")))
    return monkeypatch


def window(tmp_path, k, start_t, fire=True):
    frames = make_frames(tmp_path, 8, 5.0, (lambda i: (0.5, 0.5)) if fire else (lambda i: (None, None)), start=k * 8)
    for j, f in enumerate(frames):
        f.t = start_t + 5.0 * j
    return Sequence(id=f"w{k}", frames=frames)


def stub_gate(monkeypatch, plan, sent=None):
    """plan: list of (status_probs, next_action_choice) per call."""
    it = iter(plan)

    def ask(name, seq, det, headers, extra_questions=None, view="full640"):
        probs, choice = next(it)
        if sent is not None:
            sent.append(extra_questions)
        return {"decider": name, "status": D.STATUS_TO_BRIEF[max(probs, key=probs.get)], "status_probabilities": probs,
                "top_p": max(probs.values()), "p_fire_visible": 0.5, "seconds": 0.1,
                "extra": {"next_action": {"choice": choice, "probabilities": {choice: 0.9}}} if extra_questions else {}}
    monkeypatch.setattr(M.cascade, "ask", ask)


FIRE = {"fire": 0.95, "smoke_only": 0.02, "none": 0.02, "unclear": 0.01}
UNSURE = {"fire": 0.6, "smoke_only": 0.1, "none": 0.25, "unclear": 0.05}
NONE = {"fire": 0.02, "smoke_only": 0.02, "none": 0.95, "unclear": 0.01}


def stub_deep(monkeypatch, calls):
    def deep(seq, first, decider, llm_model=None, run_tag=None, why=None):
        calls.append(why)
        return {"path": "escalated", "status": "fire", "llm_status": "fire", "measured_status": "fire",
                "policy_corrections": [], "failed_attempts": [],
                "run": {"brief": {"summary": "s"}, "planner": {"turns": [{"tool_calls": [
                    {"name": "decide", "args": {"frame_id": "f03", "questions": ["flames_visible"]}, "error": None},
                    {"name": "finish", "args": {}, "error": None}]}]}}}
    monkeypatch.setattr(M.cascade, "deep_look", deep)


def test_the_model_chooses_the_branch_and_the_rule_still_holds(env, tmp_path):
    deep = []
    sent = []
    stub_gate(env, [(NONE, "continue"), (FIRE, "look_closer"), (UNSURE, "continue"), (FIRE, "track_spread")], sent)
    stub_deep(env, deep)
    mon = M.BurnMonitor(gate="groundhog")
    u1 = mon.process(window(tmp_path, 0, T0, fire=False))
    assert u1["decided_by"] == "decision model" and u1["status"] == "no fire or smoke" and "direction" not in u1
    u2 = mon.process(window(tmp_path, 1, T0 + 40))
    assert u2["decided_by"] == "deep look" and u2["escalated_by"] == "model"
    assert [c["tool"] for c in u2["tools_called"]][2:5] == ["deep_look", "decide", "finish"]
    u3 = mon.process(window(tmp_path, 2, T0 + 80))
    assert u3["escalated_by"] == "rule"
    u4 = mon.process(window(tmp_path, 3, T0 + 120))
    assert u4["decided_by"] == "decision model" and u4["direction"] is not None
    # the call is fire, so the direction step runs by rule (the model also asked; it runs once)
    assert [c["by"] for c in u4["tools_called"] if c["tool"] == "track_burn"] == ["rule"]
    assert len(deep) == 2
    # the next_action question rides in the same request, and its text carries the burn so far
    assert set(sent[0]) == {"next_action"} and "first window" in sent[0]["next_action"]["instructions"]
    assert "Previous window" in sent[1]["next_action"]["instructions"]
    assert set(sent[0]["next_action"]["criteria"]) == {"continue", "look_closer", "track_spread", "alert"}


def test_rule_only_mode_asks_no_extra_question(env, tmp_path):
    sent = []
    stub_gate(env, [(FIRE, None)], sent)
    u = M.BurnMonitor(ai_routing=False).process(window(tmp_path, 0, T0))
    assert sent == [None] and u["next_action"] is None and u["decided_by"] == "decision model"


def test_alerts_first_fire_rule_model_choice_cooldown_and_suppression(env, tmp_path):
    stub_gate(env, [(NONE, "alert"), (FIRE, "continue"), (FIRE, "alert"), (FIRE, "alert")])
    mon = M.BurnMonitor(alert_cooldown_s=300, idle_s=1e9)  # one flight
    u0 = mon.process(window(tmp_path, 0, T0, fire=False))
    assert not u0.get("alerts") and any(c.get("suppressed") == "status is no fire or smoke" for c in u0["tools_called"])
    u1 = mon.process(window(tmp_path, 1, T0 + 40))
    assert [a["by"] for a in u1["alerts"]] == ["rule"]  # first fire alerts even though the model said continue
    u2 = mon.process(window(tmp_path, 2, T0 + 80))
    assert not u2.get("alerts")  # within the cooldown, same status
    assert any(c["tool"] == "notify" and "suppressed" in c for c in u2["tools_called"])
    u3 = mon.process(window(tmp_path, 3, T0 + 500))
    assert [a["by"] for a in u3["alerts"]] == ["model"] and "ALERT" in u3["message"]


SMOKE_ONLY = {"fire": 0.03, "smoke_only": 0.9, "none": 0.05, "unclear": 0.02}


def test_fire_detected_always_runs_the_direction_step(env, tmp_path):
    # fire -> yes: the tracker runs on every fire window whatever the model chose; otherwise only when it asks
    stub_gate(env, [(FIRE, "continue"), (FIRE, "continue"), (SMOKE_ONLY, "continue"), (SMOKE_ONLY, "track_spread"),
                    (NONE, "continue"), (FIRE, "alert")])
    mon = M.BurnMonitor(idle_s=1e9)
    u = [mon.process(window(tmp_path, k, T0 + 40 * k, fire=k in (0, 1, 5))) for k in range(6)]
    assert [x["status"] for x in u] == ["fire", "fire", "smoke only", "smoke only", "no fire or smoke", "fire"]
    by = [[c["by"] for c in x["tools_called"] if c["tool"] == "track_burn"] for x in u]
    assert by == [["rule"], ["rule"], [], ["model"], [], ["rule"]]
    assert all(x.get("direction") for x in (u[0], u[1], u[3], u[5])) and "direction" not in u[2]


def test_idle_gap_writes_the_report_and_end_of_stream_covers_the_rest(env, tmp_path):
    stub_gate(env, [(FIRE, "continue")] * 3)
    reports = []
    mon = M.BurnMonitor(idle_s=120, on_report=reports.append)
    mon.process(window(tmp_path, 0, T0))
    mon.process(window(tmp_path, 1, T0 + 40))
    assert mon.tick(T0 + 100) is None  # not idle long enough
    mon.process(window(tmp_path, 2, T0 + 4000))  # an hour later: the gap triggers the report first
    assert len(reports) == 1 and reports[0]["windows_covered"] == [1, 2] and "no new frames" in reports[0]["trigger"]
    assert reports[0]["narrative_by"] == "template" and "model_error" in reports[0]
    final = mon.finish()
    assert final["windows_covered"] == [1, 3] and final["trigger"] == "end of stream"
    assert mon.finish() is None


# ---------------- end-of-burn report ----------------

def upd(i, status, t, hot=None, maxc=None, direction=None, alerts=(), decided="decision model", by=None):
    return {"window": i, "t_start": t, "t_end": t + 35, "status": status, "decided_by": decided, "escalated_by": by,
            "thermal": {"frames": 8 if hot is not None else 0, "hot_percent_max": hot, "max_c": maxc},
            "direction": {"display": direction} if direction else None, "alerts": list(alerts),
            "next_action": {"choice": "continue"}, "tools_called": [{"tool": "detect_fire", "by": "always"}]}


def test_facts_are_computed_from_the_updates():
    ups = [upd(1, "no fire or smoke", T0), upd(2, "fire", T0 + 60, 0.5, 200.0),
           upd(3, "fire", T0 + 120, 2.5, 410.0, "Spread toward top of frame", [{"why": "fire detected", "by": "rule"}]),
           upd(4, "smoke only", T0 + 180, 0.0, 60.0, decided="deep look", by="model")]
    f = burn_report.facts(ups, [{"direction": "toward top of frame", "from_t": T0 + 120, "to_t": T0 + 155}])
    assert f["fire_windows"] == 2 and f["smoke_only_windows"] == 1 and not f["fire_at_start_of_observation"]
    assert f["peak_hot_area"]["percent_of_frame"] == 2.5 and f["hottest_pixel"]["celsius"] == 410.0
    assert f["longest_fire_stretch"]["minutes"] == pytest.approx((155 - 60) / 60, abs=0.05)
    assert f["deep_looks"] == {"by_rule": 0, "chosen_by_model": 1}
    assert f["alerts"][0]["by"] == "rule" and f["direction_history"][0]["direction"] == "toward top of frame"


def test_policy_drops_unknown_times_banned_words_and_unobservable_claims():
    ups = [upd(1, "fire", T0, 1.0, 300.0), upd(2, "fire", T0 + 60, 1.2, 310.0)]
    f = burn_report.facts(ups)
    good = f["observed_from"]
    narr = {"headline": "Fire ignited before the flight", "summary": "Evacuate the area; about 3 acres burned.",
            "timeline": [{"time": good, "event": "ok"}, {"time": "23:59:59", "event": "made up"}],
            "spread": "unknown", "confidence": "high", "limitations": []}
    out, fixes = burn_report.policy(narr, f)
    assert [e["time"] for e in out["timeline"]] == [good]
    assert "ignited" not in out["headline"] and "acres" not in out["summary"] and "Evacuate" not in out["summary"]
    assert any("already burning" in x for x in out["limitations"])
    assert any("still present" in x for x in out["limitations"])
    assert len(fixes) >= 3


def test_report_uses_the_model_then_the_policy(monkeypatch):
    ups = [upd(1, "fire", T0, 1.0, 300.0)]

    class Ep:
        def chat(self, messages, **kw):
            assert kw["response_format"]["json_schema"]["strict"] is True
            assert "Facts:" in messages[1]["content"]
            narr = {"headline": "h", "summary": "s", "timeline": [], "spread": "x", "confidence": "medium", "limitations": []}
            return {"choices": [{"message": {"content": json.dumps(narr)}}]}
    r = burn_report.write(ups, None, Ep())
    assert r["narrative_by"] == "model" and r["narrative"]["headline"] == "h"
    assert "# h" in burn_report.markdown(r)


def test_empty_burn_gets_a_template_report():
    r = burn_report.write([], None, None)
    assert r["facts"] == {"windows": 0} and r["narrative_by"] == "template"


# ---------------- fine-tuning rows ----------------

def test_augmentation_keeps_size_and_copy_zero_is_plain(tmp_path):
    import prepare_rows as P
    rng = random.Random(0)
    assert P.draw_params(rng, 0)["geo"] == "identity" and P.draw_params(rng, 0)["quality"] == 90
    im = Image.new("RGB", (640, 512), (10, 120, 30))
    for c in range(1, 30):
        p = P.draw_params(rng, c)
        assert p["geo"] in ("identity", "hflip", "vflip", "rot180")  # landscape-preserving, no crops
        assert 0.85 <= p["brightness"] <= 1.15 and 0.85 <= p["contrast"] <= 1.15 and 60 <= p["quality"] <= 95
        assert P.augment(im, p).size == (640, 512)


def test_rows_use_the_gate_question_and_state_format():
    import prepare_rows as P
    assert P.cascade.questions()["status"] == cascade.questions()["status"]
    assert P.onejev_state("x", 8).count("<image:") == 8 and P.onejev_state("x", 8).startswith("{")


def test_row_media_carry_the_saved_image_size(tmp_path, monkeypatch):
    # the trainer counts image tokens from media[i]["h"] and ["w"] before opening the file (the first B200 run died on it)
    import prepare_rows as P
    from types import SimpleNamespace
    monkeypatch.setattr(P, "plain", lambda path: Image.new("RGB", (640, 512), (90, 60, 30)))
    monkeypatch.setattr(P, "state_text", lambda w, with_thermal: "x")
    w = SimpleNamespace(rgb=["a.jpg", "b.jpg"], tiff=[None, None], uid=("u1", "u2"))
    r = P.row(tmp_path, "r1", w, "fire", False, P.draw_params(random.Random(0), 0))
    for m in r["media"]:
        assert m["type"] == "image" and (m["w"], m["h"]) == Image.open(tmp_path / m["path"]).size == (640, 512)


DATA = Path(os.environ.get("RECON_DATA_ROOT", ROOT / "data"))


@pytest.mark.skipif(not (DATA / "flame3_nadir_prepped").exists(), reason="needs the FLAME 3 data under RECON_DATA_ROOT")
def test_held_out_frames_never_reach_training():
    import prepare_rows as P
    train, held, _ = P.split_frames()
    tr = set().union(*(set(df.uid) for df in train.values()))
    he = set().union(*(set(df.uid) for df in held.values()))
    assert not tr & he
    assert all(df["plot"].eq("plot1").all() for k, df in train.items() if k.startswith("florida"))
    sy_test_t = held["sycan test groups"].t.values
    assert np.min(np.abs(train["sycan"].t.values[:, None] - sy_test_t[None, :])) > P.PURGE_S
    # no training frame shares a flight (same scene, same day) with a Sycan test sequence
    assert not set(train["sycan"].flight) & set(held["sycan test groups"].flight)


# ---------------- regressions from the code review ----------------

SMOKE = {"fire": 0.05, "smoke_only": 0.9, "none": 0.04, "unclear": 0.01}


def stub_deep_result(monkeypatch, status=None):
    """A deeper look that fails (status None) or answers `status`."""
    def deep(seq, first, decider, llm_model=None, run_tag=None, why=None):
        if status is None:
            return {"path": "escalated", "status": "indeterminate", "failed_attempts": ["HTTPError: 500"] * 3}
        return {"path": "escalated", "status": status, "llm_status": status, "measured_status": status,
                "policy_corrections": [], "failed_attempts": [], "run": {"brief": {"summary": "s"}, "planner": {"turns": []}}}
    monkeypatch.setattr(M.cascade, "deep_look", deep)


def test_a_failed_second_look_keeps_the_accepted_fire_call_and_its_alert(env, tmp_path):
    stub_gate(env, [(FIRE, "look_closer")])
    stub_deep_result(env, None)
    u = M.BurnMonitor().process(window(tmp_path, 0, T0))
    assert u["status"] == "fire" and u["deep_look_failed"] and u["decided_by"] == "decision model"
    assert [a["by"] for a in u["alerts"]] == ["rule"] and "the deeper look failed" in u["message"]


def test_a_second_look_the_model_asked_for_cannot_remove_an_accepted_fire(env, tmp_path):
    stub_gate(env, [(FIRE, "look_closer"), (NONE, "look_closer")])
    stub_deep_result(env, "no fire or smoke")
    mon = M.BurnMonitor()
    u = mon.process(window(tmp_path, 0, T0))
    assert u["status"] == "fire" and u["deep_look_disagreed"] == "no fire or smoke"
    stub_deep_result(env, "fire")  # but it can add one
    u2 = mon.process(window(tmp_path, 1, T0 + 40))
    assert u2["status"] == "fire" and u2["decided_by"] == "deep look" and u2["escalated_by"] == "model"


def test_a_rule_escalation_that_fails_is_unclear_not_a_negative(env, tmp_path):
    stub_gate(env, [(UNSURE, "continue")])
    stub_deep_result(env, None)
    u = M.BurnMonitor().process(window(tmp_path, 0, T0))
    assert u["status"] == "indeterminate" and u["deep_look_failed"] and u["escalated_by"] == "rule"


def test_a_window_that_cannot_be_measured_does_not_stop_the_burn(env, tmp_path):
    calls = iter([RuntimeError("gate down"), None])

    def ask(*a, **k):
        e = next(calls)
        if e:
            raise e
        return {"status": "fire", "status_probabilities": FIRE, "top_p": 0.95, "p_fire_visible": 0.9, "seconds": 0.1,
                "extra": {"next_action": {"choice": "continue", "probabilities": {"continue": 1.0}}}}
    env.setattr(M.cascade, "ask", ask)
    mon = M.BurnMonitor()
    u1 = mon.process(window(tmp_path, 0, T0))
    assert u1["decided_by"] == "error" and u1["status"] == "indeterminate" and "gate down" in u1["message"]
    u2 = mon.process(window(tmp_path, 1, T0 + 40))
    assert u2["status"] == "fire" and mon.finish()["facts"]["windows_not_analysed"] == 1


class _Resp:
    def __init__(self, ok):
        self.ok, self.status_code = ok, 200 if ok else 503


def test_an_undelivered_alert_says_so_and_is_retried_next_window(env, tmp_path):
    sent = []
    env.setenv("RECON_ALERT_WEBHOOK", "http://hook.test")
    env.setattr(M.requests, "post", lambda url, json, timeout: (sent.append(json), _Resp(len(sent) > 1))[1])
    stub_gate(env, [(FIRE, "continue"), (FIRE, "alert")])
    mon = M.BurnMonitor()
    u1 = mon.process(window(tmp_path, 0, T0))
    assert u1["alerts"][0]["delivered"] is False and "NOT DELIVERED" in u1["message"]
    u2 = mon.process(window(tmp_path, 1, T0 + 40))  # no cooldown started, so the model's alert goes out
    assert u2["alerts"][0]["delivered"] is True and len(sent) == 2


def test_a_flapping_status_does_not_send_an_alert_every_window(env, tmp_path):
    stub_gate(env, [(FIRE, "alert"), (SMOKE, "alert"), (FIRE, "alert"), (SMOKE, "alert")])
    mon = M.BurnMonitor(alert_cooldown_s=300)
    us = [mon.process(window(tmp_path, k, T0 + 40 * k)) for k in range(4)]
    assert [len(u.get("alerts", [])) for u in us] == [1, 0, 0, 0]


def test_a_smoke_alert_does_not_say_fire(env, tmp_path):
    stub_gate(env, [(SMOKE, "alert")])
    u = M.BurnMonitor().process(window(tmp_path, 0, T0, fire=False))
    assert u["alerts"][0]["why"] == "the decision model flagged smoke; no fire seen"


def test_a_new_flight_starts_alerts_and_direction_over(env, tmp_path):
    stub_gate(env, [(FIRE, "continue"), (FIRE, "continue"), (FIRE, "continue")])
    reports = []
    mon = M.BurnMonitor(idle_s=120, on_report=reports.append)
    mon.process(window(tmp_path, 0, T0))
    mon.process(window(tmp_path, 1, T0 + 40))
    mon.tracker.last_supported = {"direction": "toward top of frame", "t": T0 + 60, "held_since_t": T0}
    u = mon.process(window(tmp_path, 2, T0 + 3 * 3600))  # three hours later, still fire
    assert [a["by"] for a in u["alerts"]] == ["rule"]      # the first fire of the new flight alerts again
    assert "toward top of frame" not in u["message"] and len(reports) == 1


def test_facts_never_run_across_the_gap_between_flights():
    ups = [upd(1, "fire", T0, 1.0, 300.0), upd(2, "fire", T0 + 40, 1.0, 300.0),
           upd(3, "fire", T0 + 3 * 3600, 0.5, 200.0), upd(4, "no fire or smoke", T0 + 3 * 3600 + 40)]
    f = burn_report.facts(ups, idle_s=120)
    assert len(f["flights"]) == 2 and f["observed_minutes"] == pytest.approx((75 + 75) / 60, abs=0.05)
    assert f["longest_fire_stretch"]["minutes"] == pytest.approx(75 / 60, abs=0.06)
    assert f["flights"][1]["fire_at_start"] and not f["flights"][1]["fire_at_end"]
    assert any("2 separate flights" in x for x in burn_report.data_limitations(f))


def test_policy_scrubs_every_field_and_wider_phrasing():
    ups = [upd(1, "fire", T0, 1.0, 300.0)]
    f = burn_report.facts(ups)
    ok = f["observed_from"]
    narr = {"headline": "Fire started at 09:01:02 heading northeast",
            "summary": f"Seen at {ok}; it spread 2 m/min to the south-west and went out by 11:00.",
            "timeline": [{"time": ok, "event": "Ignition crew lit the fire; 5 acres burned"},
                         {"time": f"{ok} to 23:59:59", "event": "made up range"}],
            "spread": "north-east at 3 meters per minute", "confidence": "medium",
            "limitations": ["Roughly 12 acres; fire was extinguished"]}
    out, fixes = burn_report.policy(narr, f)
    text = json.dumps(out).lower()
    for bad in ("started", "northeast", "south-west", "north-east", "2 m/min", "meters per minute", "acres",
                "ignition", "extinguished", "09:01:02", "11:00", "went out"):
        assert bad not in text, bad
    assert [e["time"] for e in out["timeline"]] == [ok] and ok in out["summary"]


def test_last_direction_is_the_last_one_measured_and_no_clear_movement_is_not_a_direction(tmp_path):
    ups = [upd(1, "fire", T0, 1.0, 300.0, "Spread toward top of frame"), upd(2, "fire", T0 + 40, 1.0, 300.0)]
    f = burn_report.facts(ups)
    assert f["last_direction"]["display"] == "Spread toward top of frame"
    from recon_gateway.burn_tracker import display
    a = {"direction": "no clear movement", "direction_supported": True}
    assert display(a) == "No clear spread movement"
    frames = make_frames(tmp_path, 21, 30.0, lambda i: (0.5, 0.5))  # hot area that does not move
    bt = BurnTracker()
    bt.add(frames)
    r = bt.assess(frames[-1].t)
    assert r["direction"] == "no clear movement" and bt.last_supported is None and not bt.segments


def test_percent_display_never_uses_exponents():
    assert M.pct(99.6) == "100" and M.pct(0.35) == "0.35" and burn_report.pct(12.4) == "12"


# ---------------- decision-model views ----------------

def test_views_send_full_frames_or_sixteen_tiles_from_the_larger_copy(tmp_path):
    from recon_gateway.sequence import Frame
    import base64 as b64
    import io as _io
    frames = []
    for i in range(8):
        small, big = tmp_path / f"s{i}.jpg", tmp_path / f"b{i}.jpg"
        Image.new("RGB", (640, 512), (i * 20, 50, 50)).save(small)
        Image.new("RGB", (2560, 2048), (i * 20, 90, 90)).save(big)
        frames.append(Frame(id=f"f{i + 1:02d}", rgb_path=small, hires_path=big, t=float(i)))
    seq = Sequence(id="S", frames=frames)
    size = lambda s: Image.open(_io.BytesIO(b64.b64decode(s))).size
    imgs, lay = cascade.view_images(seq, "full640")
    assert len(imgs) == 8 and size(imgs[0]) == (640, 512) and lay.startswith("8 aerial frames")
    imgs, _ = cascade.view_images(seq, "full1280")
    assert len(imgs) == 8 and size(imgs[0]) == (1280, 1024)  # the larger copy, shrunk to 1280
    imgs, lay = cascade.view_images(seq, "tiles16")
    assert len(imgs) == 16 and {size(x) for x in imgs} == {(1280, 1024)}
    assert "4 of them are shown, each split into four tiles" in lay and "16 images" in lay
    # frames 1, 3, 5, 7: the second group of four tiles comes from the third frame
    assert Image.open(_io.BytesIO(b64.b64decode(imgs[4]))).getpixel((10, 10))[0] in range(35, 46)
    # no larger copy: the views fall back to the frame itself, never enlarged
    plain = Sequence(id="S", frames=[Frame(id=f.id, rgb_path=f.rgb_path, t=f.t) for f in frames])
    assert size(cascade.view_images(plain, "full1280")[0][0]) == (640, 512)
    assert size(cascade.view_images(plain, "tiles16")[0][0]) == (320, 256)
    with pytest.raises(ValueError):
        cascade.view_images(seq, "tiles32")
    # alias keeps the larger copy
    assert alias(seq)[0].frames[0].hires_path == frames[0].hires_path


def test_assemble_refuses_rows_whose_prompt_no_longer_matches_the_gate(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("assemble", ROOT / "deploy/assemble.py")
    asm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(asm)
    from recon_gateway.deciders import onejev_state
    good = {"state": onejev_state(cascade.layout_sentence("tiles16", 8) + " No thermal camera data is available.", 16),
            "question": cascade.questions()["status"], "meta": {"view": "tiles16"}}
    for name in ("train.jsonl", "test.jsonl"):
        (tmp_path / name).write_text(json.dumps(good) + "\n")
    asm.check_rows_match_the_gate(tmp_path)  # passes
    stale = {**good, "question": {**good["question"], "instructions": "an older question"}}
    (tmp_path / "train.jsonl").write_text(json.dumps(stale) + "\n")
    with pytest.raises(SystemExit):
        asm.check_rows_match_the_gate(tmp_path)
    wrong_view = {**good, "meta": {"view": "full640"}}
    (tmp_path / "train.jsonl").write_text(json.dumps(wrong_view) + "\n")
    with pytest.raises(SystemExit):
        asm.check_rows_match_the_gate(tmp_path)


# ---------------- regressions from the final review ----------------

def test_a_failing_deep_look_or_tracker_still_gives_the_window_an_update(env, tmp_path):
    stub_gate(env, [(UNSURE, "continue"), (FIRE, "continue"), (FIRE, "continue")])
    env.setattr(M.cascade, "deep_look", lambda *a, **k: (_ for _ in ()).throw(KeyError("brief")))
    mon = M.BurnMonitor(idle_s=1e9)
    u0 = mon.process(window(tmp_path, 0, T0))  # rule escalation, deep look raises
    assert u0["deep_look_failed"] and u0["status"] == "indeterminate" and u0["escalated_by"] == "rule"
    env.setattr(mon.tracker, "assess", lambda t: (_ for _ in ()).throw(OSError("truncated file")))
    u1 = mon.process(window(tmp_path, 1, T0 + 40))  # accepted fire, tracker raises
    assert u1["status"] == "fire" and u1["direction"]["direction"] == "indeterminate"
    assert any(c["tool"] == "track_burn" and "error" in c for c in u1["tools_called"])
    assert [a["by"] for a in u1["alerts"]] == ["rule"]  # the first-fire alert still went out
    u2 = mon.process(window(tmp_path, 2, T0 + 80))
    assert len(mon.updates) == 3 and u2["message"]


def test_a_new_flight_does_not_compare_frames_from_before_the_gap(tmp_path):
    bt = BurnTracker()
    bt.add(make_frames(tmp_path, 9, 50.0, lambda i: (0.2 + 0.07 * i, 0.5)))  # moving right over 400 s
    assert bt.assess(T0 + 400)["direction"] == "toward right of frame"
    bt.new_flight()
    late = make_frames(tmp_path, 8, 5.0, lambda i: (0.5, 0.5), start=100)  # resumes 200 s later, static
    for f in late:
        f.t = T0 + 600 + (f.t - late[0].t)
    bt.add(late)
    a = bt.assess(late[-1].t)
    # only the new flight's 35 s of frames are compared, so there is no direction yet (not one made across the gap)
    assert not a["direction_supported"] and "needs at least" in a["reason"] and a["compared_span_s"] <= 35


def test_an_undelivered_first_fire_alert_is_retried_until_it_goes_out(env, tmp_path):
    stub_gate(env, [(FIRE, "continue")] * 3)
    calls = []

    class R:
        def __init__(self, ok):
            self.ok, self.status_code = ok, 200 if ok else 503

    env.setenv("RECON_ALERT_WEBHOOK", "http://hook.test")
    env.setattr(M.requests, "post", lambda *a, **k: (calls.append(1), R(len(calls) > 1))[1])
    mon = M.BurnMonitor(idle_s=1e9)
    u = [mon.process(window(tmp_path, k, T0 + 40 * k)) for k in range(3)]
    assert [x["alerts"][0]["delivered"] for x in u[:2]] == [False, True] and not u[2].get("alerts")


def test_report_scrub_catches_capitalised_compass_words_units_and_am_pm():
    f = {"observed_from": "11:46:19", "observed_to": "12:10:00", "windows": 3}
    narr = {"headline": "Fire spread North-East", "summary": "About 3 m2 burned by 2 pm; it moved toward top of frame.",
            "timeline": [], "spread": "Westward", "confidence": "medium", "limitations": []}
    out, fixes = burn_report.policy(narr, f)
    text = json.dumps(out)
    for bad in ("North-East", "Westward", "m2", "2 pm"):
        assert bad not in text
    assert "toward top of frame" in text and fixes


def test_no_clear_movement_resets_how_long_a_direction_has_held(tmp_path):
    def pos(i):
        if i < 9:
            return (0.5, 0.8 - 0.05 * i)      # moving up for 400 s
        if i < 23:
            return (0.5, 0.4)                 # still for 700 s
        return (0.5, 0.4 - 0.03 * (i - 22))   # moving up again
    bt = BurnTracker()
    bt.add(make_frames(tmp_path, 34, 50.0, pos))
    a1 = bt.assess(T0 + 400)
    assert a1["direction"] == "toward top of frame" and a1["held_for_s"] == 0.0
    a2 = bt.assess(T0 + 1100)
    assert a2["direction"] == "no clear movement" and a2["direction_supported"]
    a3 = bt.assess(T0 + 1650)
    assert a3["direction"] == "toward top of frame"
    assert a3["held_for_s"] == 0.0  # a new hold, not 1250 s counted from before the pause
