"""Burn monitor: runs the cascade window by window over a whole burn and lets the decision model choose the next step.

For every new 8-frame window:
1. The gateway measures every frame (detector, CLIP, 80 C thermal), as in the cascade.
2. The decision model answers, in one request, the cascade's fire status questions and one more choice question,
   next_action: continue, look_closer, track_spread or alert. Every question shares one prefill, so the extra
   question adds almost no time, and the status answer (the fire call) does not depend on it.
3. The fire call keeps its fixed rule: the decision model's answer stands when its top status probability is at least
   0.80, it is not "unclear", and it does not contradict the thermal camera (cascade.accepted); otherwise the deeper
   Qwen3.8-27B look runs (the cascade's escalation, with its own decide and finish tool calls) and its answer is the
   call.
4. Fire detected? Yes: the burn tracker runs on this window (spread direction over the last 10 minutes of frames),
   every time, whatever the model chose. It is local arithmetic on the thermal frames with no model call, so it adds
   no meaningful time. No: the tracker runs only if the model asks for it (step 5), for example on smoke.
5. The model's next_action picks which tools run on top of that:
     look_closer   run the deeper look even though the rule accepted the call. Its answer replaces the accepted one,
                   with one exception: it can never turn an accepted "fire" into something else, and if it fails the
                   accepted call stands. A disagreement is recorded on the update.
     track_spread  run the burn tracker (already done in step 4 when the call is fire)
     alert         run the tracker and send an alert through the notify tool
     continue      nothing extra
   A fixed rule backs it up: the first fire window of a flight always alerts, so a missed choice cannot hide a new
   fire.
6. A status update (JSON, one per window) goes to the console: the call, who made it, the tools that ran and why, the
   thermal numbers, the direction and a one-line message from a fixed formatter.
A gap of IDLE_S seconds with no new window ends a flight: the end-of-burn report is written (burn_report) and the
alert and direction state starts over for the next flight. The stream ending writes the final report.
If a window cannot be measured or the decision model cannot be reached, its update says so (status "indeterminate",
decided_by "error") and the monitor carries on with the next window.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from datetime import datetime

import requests

from . import burn_report, cascade, tools as T
from .burn_tracker import BurnTracker
from .sequence import alias

IDLE_S = 120.0           # no new frames for this long ends a flight and writes the report
ALERT_COOLDOWN_S = 300.0  # at most one alert per 5 minutes unless the status gets worse

NEXT_ACTION_OPTIONS = {
    "continue": "Nothing needs attention beyond the routine call: no fire, or the same fire as before with nothing new",
    "look_closer": "The images are hard to judge: a possible small or partly hidden fire, smoke that may hide fire, or "
                   "signs that conflict",
    "track_spread": "Fire is visible and has been burning; its spread direction should be updated",
    "alert": "Fire has just appeared or grown sharply since the last window, and the crew should be told now",
}
STATUS_WORDS = {"fire": "Fire", "smoke only": "Smoke, no fire seen", "no fire or smoke": "No fire or smoke",
                "indeterminate": "Unclear"}
SEVERITY = {"fire": 2, "smoke only": 1}  # anything else is 0


def next_action_question(context):
    return {"type": "choice",
            "instructions": ("You are monitoring a prescribed burn from a drone, one short window of frames at a time. "
                             f"{context} What should the monitoring system do next with this window?"),
            "criteria": dict(NEXT_ACTION_OPTIONS)}


def clock(t):
    return datetime.fromtimestamp(t).strftime("%H:%M:%S")


def pct(x):
    """Percent for display: two significant figures below 10, whole numbers above (no '1e+02')."""
    return f"{x:.0f}" if x >= 10 else f"{x:.2g}"


def message(u):
    """Fixed formatter over the closed outputs: no model writes the per-window line."""
    if u["decided_by"] == "error":
        return f"{u['clock']} Unclear: the window could not be analysed ({u.get('error', 'error')})."
    if u["decided_by"] == "decision model":
        who = f"decision model, {100 * u['confidence']:.0f}%"
    else:
        who = "deeper look" + (" chosen by the model" if u.get("escalated_by") == "model" else "")
    if u.get("deep_look_failed"):
        who += "; the deeper look failed"
    parts = [f"{u['clock']} {STATUS_WORDS.get(u['status'], u['status'])} ({who})."]
    if u.get("deep_look_disagreed"):
        parts.append(f"The deeper look said {u['deep_look_disagreed']}; the fire call stands.")
    th = u.get("thermal") or {}
    if th.get("hot_percent_max"):
        parts.append(f"Hot area {pct(th['hot_percent_max'])}% of the frame, hottest {th['max_c']:.0f} C.")
    if u.get("direction"):
        parts.append(u["direction"]["display"] + ".")
    for a in u.get("alerts", []):
        parts.append(f"ALERT{'' if a.get('delivered', True) else ' (NOT DELIVERED)'}: {a['why']}.")
    return " ".join(parts)


@dataclass
class BurnMonitor:
    gate: str = "groundhog_ft_tiles"   # the chosen gate: groundhog-1 fine-tuned in the tiles16 view
    view: str = "tiles16"              # how the decision model sees each window (cascade.VIEWS)
    llm_model: str = "qwen38-27b-bf16"
    accept_p: float = cascade.ACCEPT_P
    ai_routing: bool = True            # False: the plain cascade (rule only), for comparison
    idle_s: float = IDLE_S
    alert_cooldown_s: float = ALERT_COOLDOWN_S
    run_tag: str | None = None
    on_update: object = None           # callable(update) for streaming to a console
    on_report: object = None           # callable(report)
    tracker: BurnTracker = field(default_factory=BurnTracker)
    updates: list = field(default_factory=list)
    reports: list = field(default_factory=list)
    _last_assess_t: float | None = None
    _last_alert: dict | None = None
    _reported_upto: int = 0
    _flight_start: int = 0             # index of the first update of the current flight
    _fire_alert_owed: bool = False     # the flight's first-fire alert has not been delivered yet

    # ---------------- tools ----------------

    def notify(self, u, why, by):
        """Alert tool: records the alert on the status update and, if RECON_ALERT_WEBHOOK is set, posts it there. A
        repeat within alert_cooldown_s is suppressed unless the status got worse (to smoke, or to fire). The cooldown
        starts only when the alert was delivered (or there is no webhook), so a failed post is retried next window."""
        last = self._last_alert
        worse = last is None or SEVERITY.get(u["status"], 0) > SEVERITY.get(last["status"], 0)
        if last and not worse and u["t_end"] - last["t"] < self.alert_cooldown_s:
            return {"tool": "notify", "by": by, "sent": False, "why": why,
                    "suppressed": f"an alert went out {u['t_end'] - last['t']:.0f} s ago"}
        alert = {"why": why, "by": by, "at": u["clock"], "status": u["status"], "delivered": True}
        hook = os.environ.get("RECON_ALERT_WEBHOOK")
        if hook:
            try:
                r = requests.post(hook, json={"alert": alert, "message": message({**u, "alerts": [alert]})}, timeout=10)
                if not r.ok:
                    alert.update(delivered=False, error=f"HTTP {r.status_code}")
            except requests.RequestException as e:
                alert.update(delivered=False, error=type(e).__name__)
        u.setdefault("alerts", []).append(alert)
        if alert["delivered"]:
            self._last_alert = {"t": u["t_end"], "status": u["status"]}
            if u["status"] == "fire":
                self._fire_alert_owed = False
        return {"tool": "notify", "by": by, "sent": alert["delivered"], "why": why,
                **({"error": alert["error"]} if not alert["delivered"] else {})}

    def track_burn(self, t, by):
        a = self.tracker.assess(t)
        self._last_assess_t = t
        return a, {"tool": "track_burn", "by": by, "direction": a["direction"], "supported": a["direction_supported"]}

    # ---------------- per window ----------------

    def _flight(self):
        return self.updates[self._flight_start:]

    def _context(self, t_start):
        prev = self._flight()[-1] if self._flight() else None
        bits = [f"Previous window ({t_start - prev['t_end']:.0f} s earlier): {prev['status']}." if prev
                else "This is the first window of the flight."]
        bits.append(f"Spread direction last updated {(t_start - self._last_assess_t) / 60:.0f} min ago."
                    if self._last_assess_t is not None else "Spread direction has not been measured yet.")
        bits.append(f"Last alert {(t_start - self._last_alert['t']) / 60:.0f} min ago." if self._last_alert
                    else "No alert has been sent.")
        return " ".join(bits)

    def _new_flight_if_gap(self, t_start):
        if self.updates and t_start - self.updates[-1]["t_end"] >= self.idle_s:
            self.tick(t_start)  # writes the report for what came before
            self._flight_start = len(self.updates)
            self._last_alert = None
            self._last_assess_t = None
            self._fire_alert_owed = False
            self.tracker.new_flight()

    def process(self, seq):
        """One new window. Returns its status update."""
        t_start, t_end = seq.frames[0].t, seq.frames[-1].t
        self._new_flight_if_gap(t_start)
        t0 = time.time()
        u = {"window": len(self.updates) + 1, "t_start": t_start, "t_end": t_end, "clock": clock(t_end), "gate": self.gate,
             "view": self.view,
             "tools_called": [{"tool": "detect_fire", "by": "always"}, {"tool": "decision_model", "by": "always"}]}
        try:
            aliased, _ = alias(seq)
            ep = T.Endpoints(llm_model=self.llm_model, run_tag=self.run_tag)
            det = T.detect_fire(ep, aliased, {})
            self.tracker.add(seq.frames)
            extra = {"next_action": next_action_question(self._context(t_start))} if self.ai_routing else None
            first = cascade.ask(self.gate, aliased, det, ep.h, extra_questions=extra, view=self.view)
        except Exception as e:  # noqa: BLE001 - the burn goes on; this window says what failed
            u.update(status="indeterminate", decided_by="error", escalated_by=None, next_action=None, confidence=None,
                     status_probabilities=None, thermal=None, error=f"{type(e).__name__}: {str(e)[:200]}")
            return self._emit(u, t0)
        na = (first.get("extra") or {}).get("next_action")
        choice = na["choice"] if na else None
        hot = [f["thermal_hot_percent"] for f in det.get("frames", []) if f.get("thermal_hot_percent") is not None]
        mx = [f["thermal_max_c"] for f in det.get("frames", []) if f.get("thermal_max_c") is not None]
        u.update(status_probabilities=first["status_probabilities"], confidence=first["top_p"],
                 next_action=({"choice": choice, "probabilities": {k: round(v, 4) for k, v in na["probabilities"].items()}}
                              if na else None),
                 thermal={"frames": det.get("thermal_frames", 0), "hot_percent_max": max(hot) if hot else None,
                          "max_c": max(mx) if mx else None})
        rule_ok = cascade.accepted(first, self.accept_p, det)
        if not rule_ok or choice == "look_closer":
            try:
                self._deep_look(u, seq, first, rule_ok, cascade.thermal_conflict(first, det))
            except Exception as e:  # noqa: BLE001 - handled like a failed deeper look; the window still gets an update
                by = "rule" if not rule_ok else "model"
                u["tools_called"].append({"tool": "deep_look", "by": by, "error": f"{type(e).__name__}: {str(e)[:200]}"})
                u["deep_look_failed"] = True
                if rule_ok:  # the accepted call stands
                    u.update(status=first["status"], decided_by="decision model", escalated_by="model")
                else:
                    u.update(status="indeterminate", decided_by="deep look", escalated_by="rule")
        else:
            u.update(status=first["status"], decided_by="decision model", escalated_by=None)
        # spread direction: every window called fire (the "fire detected -> yes" step), otherwise only on the model's ask
        if u["status"] == "fire" or choice in ("track_spread", "alert"):
            by = "rule" if u["status"] == "fire" else "model"
            try:
                a, call = self.track_burn(t_end, by)
            except Exception as e:  # noqa: BLE001 - a tracker failure costs this window its direction, nothing else
                why = f"burn tracker failed: {type(e).__name__}: {str(e)[:200]}"
                a = {"direction": "indeterminate", "direction_supported": False, "trend": "indeterminate", "reason": why,
                     "display": "Spread direction unavailable (tracker error)"}
                call = {"tool": "track_burn", "by": by, "error": why}
            u["direction"] = {k: a.get(k) for k in ("direction", "direction_supported", "trend", "reason", "compared_span_s",
                                                    "held_for_s", "last_supported", "display")}
            u["tools_called"].append(call)
        # alerts: the fixed first-fire rule (per flight, retried each fire window until delivered), plus the model's choice
        recent = [x for x in self._flight()[-3:] if t_start - x["t_end"] < self.idle_s]
        if u["status"] == "fire" and not any(x["status"] == "fire" for x in recent):
            self._fire_alert_owed = True
        if u["status"] == "fire" and self._fire_alert_owed:
            u["tools_called"].append(self.notify(u, "fire detected", "rule"))
        if choice == "alert":
            if u["status"] in ("fire", "smoke only"):
                why = ("the decision model flagged a new or growing fire" if u["status"] == "fire"
                       else "the decision model flagged smoke; no fire seen")
                u["tools_called"].append(self.notify(u, why, "model"))
            else:
                u["tools_called"].append({"tool": "notify", "by": "model", "sent": False,
                                          "suppressed": f"status is {u['status']}"})
        return self._emit(u, t0)

    def _deep_look(self, u, seq, first, rule_ok, thermal_conflict=False):
        by = "rule" if not rule_ok else "model"
        why = ("the decision model chose to look closer" if by == "model"
               else "the thermal camera saw pixels at or above 80 C but the decision model did not call fire"
               if thermal_conflict else "the decision model's top status probability was below 0.80 or unclear")
        deep = cascade.deep_look(seq, first, self.gate, llm_model=self.llm_model, run_tag=self.run_tag, why=why)
        run = deep.pop("run", None)
        planner = [c for t in ((run or {}).get("planner") or {}).get("turns", []) for c in t["tool_calls"]]
        u["deep_look"] = {k: deep.get(k) for k in ("status", "llm_status", "measured_status", "policy_corrections",
                                                   "failed_attempts")}
        u["summary"] = ((run or {}).get("brief") or {}).get("summary")
        u["tools_called"].append({"tool": "deep_look", "by": by, "why": why})
        u["tools_called"] += [{"tool": c["name"], "by": "qwen planner",
                               **({"frame": c["args"].get("frame_id")} if isinstance(c.get("args"), dict) and c["name"] == "decide" else {}),
                               **({"error": c["error"]} if c.get("error") else {})} for c in planner]
        if run is None:
            u["deep_look_failed"] = True
        if by == "model" and run is None:
            # the rule had accepted the decision model's call; a failed second look does not undo it
            u.update(status=first["status"], decided_by="decision model", escalated_by="model")
        elif by == "model" and first["status"] == "fire" and deep["status"] != "fire":
            # a second look the model asked for can confirm or add a fire, never remove an accepted one
            u.update(status="fire", decided_by="decision model", escalated_by="model", deep_look_disagreed=deep["status"])
        else:
            u.update(status=deep["status"], decided_by="deep look", escalated_by=by)

    def _emit(self, u, t0):
        u["message"] = message(u)
        u["seconds"] = round(time.time() - t0, 2)
        self.updates.append(u)
        if self.on_update:
            self.on_update(u)
        return u

    # ---------------- end of burn ----------------

    def tick(self, now_t):
        """Call with the current time when no window arrived; writes the report once frames have stopped for idle_s."""
        if self.updates and len(self.updates) > self._reported_upto and now_t - self.updates[-1]["t_end"] >= self.idle_s:
            return self._report("no new frames for %.0f s" % (now_t - self.updates[-1]["t_end"]))
        return None

    def finish(self):
        """End of stream: writes the report if the last windows are not covered yet."""
        if self.updates and len(self.updates) > self._reported_upto:
            return self._report("end of stream")
        return None

    def _report(self, trigger):
        try:
            ep = T.Endpoints(llm_model=self.llm_model, run_tag=self.run_tag)
        except SystemExit:
            ep = None  # no LLM configured: the template writes the narrative
        rep = burn_report.write(self.updates, self.tracker.segments, ep, idle_s=self.idle_s)
        rep.update(trigger=trigger, windows_covered=[1, len(self.updates)], generated_after_window=len(self.updates))
        self._reported_upto = len(self.updates)
        self.reports.append(rep)
        if self.on_report:
            self.on_report(rep)
        return rep


def to_json(obj):
    return json.dumps(obj, default=str)
