"""Decision-model-first cascade for fire status.

1. The gateway measures the sequence (detector, CLIP, thermal, spread) as usual.
2. A SystemOne decision model (d3 or d3-mini) reads every frame, the observer guidance, and the thermal facts only. The
   RGB detector's counts are left out: in the d3 trials they anchored the model toward "no fire" on small fires.
3. If the decision model's top status probability is at least ACCEPT_P, the status is not "unclear", and the call does
   not contradict the thermal camera (pixels at or above 80 C in the window, the project's definition of fire, but a
   call other than fire), its answer is the call. The thermal check was added after the burn error analysis: the
   fine-tuned groundhog called the first plot 2 fire windows (a few hot pixels) "no fire" at 0.95 to 1.00. It changes
   nothing for d3 or bison on the recorded runs.
4. Otherwise Qwen3.8-27B runs a deeper agent pass: guided image checks on every frame (not just first, middle, last),
   the decision model's probabilities attached as evidence, the planner, the writeup and the policy checks. A failed
   pass (HTTP error, unparsable writeup) is retried up to RETRIES times.
ACCEPT_P and RETRIES were fixed before any cascade run, not tuned on the test sequences.

The decision model can be shown a window in three ways (VIEWS), chosen per gate:
  full640   every frame at 640 x 512, the original setup
  full1280  every frame at 1280 x 1024 from the frame's larger copy (Frame.hires_path); models that turn more pixels
            into more image tokens (d3) see more detail
  tiles16   frames 1, 3, 5 and 7, each cut into a 2 x 2 grid of 1280 x 1024 tiles from a 2560 x 2048 copy, 16 images:
            models that resize every image to one fixed budget (groundhog, bison) get each quarter frame at full budget
Only the decision model's images change; the classifier, the thermal facts and the deeper look use the 640 frames."""
import os
import time

import requests

from . import agent, deciders as D, tools as T
from .kai_decider import QUESTIONS
from .prompts import WATCH_FOR
from .sequence import alias

ACCEPT_P = 0.80
RETRIES = 2
FRAMES_NOTE = "The images are the frames of one drone flight, in time order."
VIEWS = ("full640", "full1280", "tiles16")
TILE_FRAMES = 4      # tiles16: every other frame, at most this many
TILE_QUALITY = 60    # tiles16: JPEG quality; at 90 a Florida window is 9 to 14 MB and request limits refuse it
POS = ("top-left", "top-right", "bottom-left", "bottom-right")


def thermal_facts(det):
    n_th, f_th = det.get("thermal_frames", 0), det.get("thermal_fire_frames", 0)
    if not n_th:
        return "No thermal camera data is available."
    hot = [f["thermal_hot_percent"] for f in det.get("frames", []) if f.get("thermal_hot_percent")]
    return (f"The thermal camera covers {n_th} of the frames; {f_th} of them show pixels at or above 80 C"
            + (f", covering up to {max(hot):.2g}% of the frame." if hot else "."))


def questions():
    guide = f"\n{FRAMES_NOTE}\n\nObserver guidance:\n{WATCH_FOR}"
    status = dict(QUESTIONS["status"], instructions=QUESTIONS["status"]["instructions"] + guide)
    visible = {"type": "noul", "instructions": "Is active fire (flame, glow or embers) visible in any of the images?" + guide}
    return {"status": status, "fire_visible": visible}


def tile_frames(frames):
    """The frames the tiles16 view shows: every other frame, at most TILE_FRAMES."""
    return list(frames)[::2][:TILE_FRAMES]


def layout_sentence(view, n_frames):
    """The first sentence of the state: how the window's images are laid out. Fine-tuning rows use it too."""
    if view in ("full640", "full1280"):
        return f"{n_frames} aerial frames from one drone flight, in time order."
    if view == "tiles16":
        shown = len(tile_frames(range(n_frames)))
        return (f"{n_frames} aerial frames from one drone flight, in time order; {shown} of them are shown, each split "
                f"into four tiles ({', '.join(POS)}), so the {4 * shown} images are the first frame's four tiles, "
                "then the next frame's, and so on.")
    raise ValueError(f"unknown view {view!r}; expected one of {VIEWS}")


def view_images(seq, view="full640"):
    """The images and the first sentence of the state for one window in the given view (see VIEWS)."""
    layout = layout_sentence(view, len(seq.frames))
    if view == "full640":
        return [f.rgb_b64(max_side=640) for f in seq.frames], layout
    if view == "full1280":
        return [f.rgb_b64(max_side=1280, hires=True) for f in seq.frames], layout
    return [t for f in tile_frames(seq.frames) for t in f.tiles_b64(quality=TILE_QUALITY)], layout


def ask(name, seq, det, headers, extra_questions=None, view="full640"):
    """The decision model's call on one window: the frames in the given view (see VIEWS) plus the thermal facts.
    extra_questions are asked in the same request (one shared prefill, so they add almost no time) and returned raw
    under "extra"; the status and fire_visible questions, and therefore the fire call, are unchanged by them."""
    images, layout = view_images(seq, view)
    state = f"{layout} {thermal_facts(det)}"
    body = D.request_body(name, state, {**questions(), **(extra_questions or {})}, images)
    r, t0 = None, time.perf_counter()
    for _ in range(30):  # cold starts and 408/429/5xx only
        try:
            r = requests.post(D.url(name), headers=headers, json=body, timeout=900)
            if r.status_code not in (408, 429) and r.status_code < 500:
                break
        except requests.RequestException:
            pass
        time.sleep(10)
    if r is None or r.status_code != 200:
        raise RuntimeError(f"{name}: {None if r is None else (r.status_code, r.text[:300])}")
    a = r.json()["answers"]
    probs = a["status"]["probabilities"]
    out = {"decider": name, "status": D.STATUS_TO_BRIEF[a["status"]["choice"]],
           "status_probabilities": {k: round(v, 4) for k, v in probs.items()}, "top_p": round(max(probs.values()), 4),
           "p_fire_visible": round(a["fire_visible"]["noul"], 4), "seconds": round(time.perf_counter() - t0, 3),
           "server_ms": r.json().get("timing_ms"), "usage": r.json().get("usage")}
    if extra_questions:
        out["extra"] = {k: a[k] for k in extra_questions if k in a}
    return out


def thermal_conflict(first, det):
    """The thermal camera saw pixels at or above 80 C in the window, but the decision model did not call fire."""
    return det is not None and first["status"] != "fire" and det.get("thermal_fire_frames", 0) > 0


def accepted(first, accept_p=ACCEPT_P, det=None):
    """The fixed rule: the decision model's answer is the call when its top status probability clears accept_p, it is
    not "unclear", and (when the measurements are given) it does not contradict the thermal camera."""
    return first["top_p"] >= accept_p and first["status"] != "indeterminate" and not thermal_conflict(first, det)


def deep_look(seq, first, decider, llm_model="qwen38-27b-bf16", run_tag=None, why=None):
    """The deeper Qwen3.8-27B pass: guided image checks on every frame, the planner's decide/finish tool calls, the
    writeup and the policy checks, with the decision model's probabilities attached as evidence. Retried up to
    RETRIES times. Returns the escalated part of a cascade result."""
    extra = {"decision_model": {"name": decider, "status_probabilities": first["status_probabilities"],
                                "p_active_fire_visible": first["p_fire_visible"]}}
    if why:
        extra["why_escalated"] = why
    attempts, res = [], None
    for attempt in range(1 + RETRIES):
        try:
            res = agent.run(seq, mode="agent", llm_model=llm_model, guidance="decide", run_tag=run_tag,
                            probe_all=True, extra_evidence=extra)
            break
        except Exception as e:  # noqa: BLE001 - recorded and retried
            attempts.append(f"{type(e).__name__}: {str(e)[:200]}")
            res = None
    if res is None:
        return {"path": "escalated", "status": "indeterminate", "failed_attempts": attempts}
    return {"path": "escalated", "status": res["brief"]["fire_smoke"]["status"],
            "llm_status": res["llm_decision"]["status"], "measured_status": res["measured_decision"]["status"],
            "policy_corrections": res["policy_corrections"], "failed_attempts": attempts, "run": res}


def run(seq, decider="d3", llm_model="qwen38-27b-bf16", run_tag=None, accept_p=ACCEPT_P, view="full640"):
    """One window through the cascade. Returns the decider's answer, the path ("decision" or "escalated"), the final
    status and, when escalated, the LLM's own status, the measured status and the full agent run under "run"."""
    t0 = time.time()
    aliased, _ = alias(seq)
    ep = T.Endpoints(llm_model=llm_model, run_tag=run_tag)
    det = T.detect_fire(ep, aliased, {})
    first = ask(decider, aliased, det, ep.h, view=view)
    out = {"decider": first, "view": view, "accept_p": accept_p, "thermal_frames": det.get("thermal_frames", 0)}
    if accepted(first, accept_p, det):
        return {**out, "path": "decision", "status": first["status"], "seconds": round(time.time() - t0, 1)}
    why = ("the thermal camera saw pixels at or above 80 C but the decision model did not call fire"
           if thermal_conflict(first, det) else None)
    return {**out, **deep_look(seq, first, decider, llm_model=llm_model, run_tag=run_tag, why=why),
            "seconds": round(time.time() - t0, 1)}
