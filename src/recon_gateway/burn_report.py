"""End-of-burn report: what the monitor saw over a whole burn, written once frames stop arriving.

The facts are computed in code from the monitor's per-window status updates. A burn can span several flights hours
apart (pre-burn, during-burn, post-burn), so the updates are first split into flights wherever no window arrived for
idle_s seconds; observed time, fire stretches and "fire at the start/end of observation" are computed per flight and
never run across a gap. The facts also hold the peak hot area, the spread-direction history from the burn tracker,
how many windows the decision model settled and how many went to the deeper look, and every alert.

Qwen3.8-27B then writes the narrative from those facts only (text, no images), into a strict JSON schema. The policy
checks go over every field the model wrote (headline, summary, spread, each timeline event, each limitation): banned
wording (areas, speeds, coordinates, crew instructions), compass directions, claims about when the fire started or
ended (never observed), and any clock time that is not in the facts are removed, and the timeline keeps only entries
whose times are in the facts. The limitations that follow from the data are added by code. If the model call fails,
a fixed template writes the narrative from the same facts, so a report always exists."""
from __future__ import annotations

import json
import re
from collections import Counter
from datetime import datetime

from .brief import BANNED

CONF = ["high", "medium", "low"]
REPORT_SCHEMA = {
    "type": "object",
    "properties": {
        "headline": {"type": "string"},
        "summary": {"type": "string"},
        "timeline": {"type": "array", "items": {"type": "object", "properties": {
            "time": {"type": "string"}, "event": {"type": "string"}}, "required": ["time", "event"],
            "additionalProperties": False}},
        "spread": {"type": "string"},
        "confidence": {"type": "string", "enum": CONF},
        "limitations": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["headline", "summary", "timeline", "spread", "confidence", "limitations"],
    "additionalProperties": False,
}
# claims the data cannot support: the flights never see the fire start or end
UNOBSERVABLE = re.compile(
    r"\b(ignit\w*|extinguish\w*|put out|went out|died (out|down)|burn(ed|t)?[- ]?out|(fully )?contained|containment)\b"
    r"|\b(fire|burn|blaze|flames?)\b[^.;]{0,40}?\b(start(ed|s)?|began|begun|end(ed|s)?|went out|died (out|down)|stopped|ceased)\b",
    re.I)
# compass words in any case ("North-East", "westward"); the abbreviations only in capitals, so "ne" or "se" in a word
# or a sentence is left alone
COMPASS = re.compile(r"\b(north|south)(-?\s?(east|west))?(ward|erly|ern)?s?\b|\b(east|west)(ward|erly|ern)?s?\b", re.I)
COMPASS_ABBR = re.compile(r"\b(N|S|E|W|NE|NW|SE|SW|NNE|ENE|ESE|SSE|SSW|WSW|WNW|NNW)\b(?=\s|[.,;)]|$)")
SPEED = re.compile(r"\b\d+(\.\d+)?\s*(m|ft|km|mi|meters?|metres?|feet|miles?)\s*(/|per)\s*(s|sec|second|min|minute|h|hr|hour)s?\b", re.I)
AREA = re.compile(r"\b(acreage|acres?|hectares?|square (meters?|metres?|feet|miles?|kilometers?)|sq\.? ?(m|ft|km|mi)"
                  r"|\d+(\.\d+)?\s*(ha|(m|km|ft|mi)(\u00b2|2|\^2)))(?!\w)", re.I)
AMPM = re.compile(r"\b\d{1,2}(:\d{2})?\s*[ap]\.?\s?m\b\.?", re.I)  # the facts use 24-hour HH:MM:SS only
CHECKS = ((BANNED, "banned wording"), (UNOBSERVABLE, "a claim about when the fire started or ended"),
          (COMPASS, "a compass direction"), (COMPASS_ABBR, "a compass direction"), (SPEED, "a speed"), (AREA, "an area"),
          (AMPM, "a clock time not in the facts"))
TIME = re.compile(r"\b(\d{1,2}):(\d{2})(?::(\d{2}))?\s*([AaPp]\.?[Mm]\.?)?")

SYSTEM = """You write the end-of-burn report for an air attack supervisor from facts a drone monitoring system computed.
Rules:
- Use only the facts given. Every time you mention must be one of the clock times in the facts, written as HH:MM:SS.
- Observation is not the whole burn: say what was observed in each flight. Do not claim when the fire started or
  ended. The flights are separate; time between flights was not observed.
- Spread directions are relative to the camera frame (for example "toward top of frame"), not compass directions.
- No areas, GPS, speeds, or instructions to crews.
- Count windows by their final status (windows_by_status); an "indeterminate" window is unclear, not a negative.
- The routing fields (decided_by, next_actions_chosen, tool_calls) describe how the system worked; mention them in at
  most one sentence.
- Keep the summary under 120 words and the timeline to the events that matter (at most 8 entries)."""


def clock(t):
    return datetime.fromtimestamp(t).strftime("%H:%M:%S") if t is not None else None


def pct(x):
    return f"{x:.0f}" if x >= 10 else f"{x:.2g}"


def flights(updates, idle_s):
    """Split the updates where no window arrived for idle_s seconds."""
    out = []
    for u in updates:
        if not out or u["t_start"] - out[-1][-1]["t_end"] >= idle_s:
            out.append([])
        out[-1].append(u)
    return out


def _fire_runs(fl):
    runs, cur = [], None
    for u in fl:
        if u["status"] == "fire":
            cur = cur or {"from_t": u["t_start"]}
            cur["to_t"] = u["t_end"]
        elif cur:
            runs.append(cur); cur = None
    return runs + ([cur] if cur else [])


def facts(updates, segments=None, idle_s=120.0):
    """Facts for the report from the monitor's status updates (in time order) and the tracker's direction segments."""
    if not updates:
        return {"windows": 0}
    fls = flights(updates, idle_s)
    fire = [u for u in updates if u["status"] == "fire"]
    thermal = [u for u in updates if (u.get("thermal") or {}).get("frames")]
    peak = max(thermal, key=lambda u: u["thermal"].get("hot_percent_max") or 0, default=None)
    hottest = max(thermal, key=lambda u: u["thermal"].get("max_c") or -1e9, default=None)
    runs = [r for fl in fls for r in _fire_runs(fl)]
    longest = max(runs, key=lambda r: r["to_t"] - r["from_t"], default=None)
    dirs = [dict(direction=s["direction"], since=clock(s["from_t"]), until=clock(s["to_t"]),
                 minutes=round((s["to_t"] - s["from_t"]) / 60, 1)) for s in (segments or [])]
    last_dir = next((u["direction"] for u in reversed(updates) if u.get("direction")), None)
    last_dir_u = next((u for u in reversed(updates) if u.get("direction")), None)
    tools = Counter(c["tool"] for u in updates for c in u.get("tools_called", []))
    chosen = Counter(u["next_action"]["choice"] for u in updates if u.get("next_action"))
    return {
        "windows": len(updates),
        "flights": [{"from": clock(fl[0]["t_start"]), "to": clock(fl[-1]["t_end"]), "windows": len(fl),
                     "minutes": round((fl[-1]["t_end"] - fl[0]["t_start"]) / 60, 1),
                     "fire_windows": sum(u["status"] == "fire" for u in fl),
                     "fire_at_start": fl[0]["status"] == "fire", "fire_at_end": fl[-1]["status"] == "fire"} for fl in fls],
        "observed_from": clock(updates[0]["t_start"]), "observed_to": clock(updates[-1]["t_end"]),
        "observed_minutes": round(sum((fl[-1]["t_end"] - fl[0]["t_start"]) for fl in fls) / 60, 1),
        "windows_with_thermal": len(thermal),
        "fire_windows": len(fire), "smoke_only_windows": sum(u["status"] == "smoke only" for u in updates),
        "windows_by_status": dict(Counter(u["status"] for u in updates)),
        "deep_look_results": dict(Counter(u["status"] for u in updates if u.get("decided_by") == "deep look")),
        "first_fire": clock(fire[0]["t_start"]) if fire else None, "last_fire": clock(fire[-1]["t_end"]) if fire else None,
        "fire_at_start_of_observation": fls[0][0]["status"] == "fire",
        "fire_at_end_of_observation": fls[-1][-1]["status"] == "fire",
        "longest_fire_stretch": ({"from": clock(longest["from_t"]), "to": clock(longest["to_t"]),
                                  "minutes": round((longest["to_t"] - longest["from_t"]) / 60, 1)} if longest else None),
        "peak_hot_area": ({"percent_of_frame": peak["thermal"]["hot_percent_max"], "at": clock(peak["t_end"])}
                          if peak and peak["thermal"].get("hot_percent_max") else None),
        "hottest_pixel": ({"celsius": hottest["thermal"]["max_c"], "at": clock(hottest["t_end"])}
                          if hottest and hottest["thermal"].get("max_c") is not None else None),
        "direction_history": dirs,
        "last_direction": ({"display": last_dir["display"], "at": clock(last_dir_u["t_end"])} if last_dir else None),
        "decided_by": dict(Counter(u["decided_by"] for u in updates)),
        "deep_looks": {"by_rule": sum(1 for u in updates if u.get("escalated_by") == "rule"),
                       "chosen_by_model": sum(1 for u in updates if u.get("escalated_by") == "model")},
        "next_actions_chosen": dict(chosen),
        "tool_calls": dict(tools),
        "alerts": [{"at": clock(u["t_end"]), "why": a["why"], "by": a["by"], "delivered": a.get("delivered", True)}
                   for u in updates for a in u.get("alerts", [])],
        "windows_not_analysed": sum(1 for u in updates if u.get("decided_by") == "error"),
    }


def known_clocks(f):
    """Every clock time that appears anywhere in the facts."""
    return set(re.findall(r"\b\d\d:\d\d:\d\d\b", json.dumps(f)))


def _times_ok(text, ok):
    """True when every clock time in the text is one of the facts' times (HH:MM must start one; AM/PM is never used)."""
    for m in TIME.finditer(text):
        h, mi, s, ampm = m.groups()
        if ampm:
            return False
        t = f"{int(h):02d}:{mi}" + (f":{s}" if s else "")
        if not any(k == t or (s is None and k.startswith(t + ":")) for k in ok):
            return False
    return True


def _scrub(text, ok, where, fixes):
    for rx, what in CHECKS:
        if rx.search(text):
            text = rx.sub("[removed]", text)
            fixes.append(f"removed {what} from {where}")
    if not _times_ok(text, ok):
        text = TIME.sub(lambda m: m.group(0) if _times_ok(m.group(0), ok) else "[time removed]", text)
        fixes.append(f"removed a time not in the facts from {where}")
    return text


def data_limitations(f):
    out = []
    if f.get("fire_at_start_of_observation"):
        out.append(f"Fire was already burning when observation began at {f['observed_from']}, so its start was not observed.")
    if f.get("fire_at_end_of_observation"):
        out.append(f"Fire was still present at the last window ({f['observed_to']}), so its end was not observed.")
    if len(f.get("flights") or []) > 1:
        out.append(f"Observation came from {len(f['flights'])} separate flights; the time between them was not observed.")
    if f.get("windows") and f.get("windows_with_thermal", 0) == 0:
        out.append("No thermal data was available, so there is no hot area or spread direction.")
    elif f.get("windows") and f.get("windows_with_thermal", 0) < f["windows"]:
        out.append(f"Thermal data covered {f['windows_with_thermal']} of {f['windows']} windows; hot area and direction "
                   "come only from those.")
    if not f.get("direction_history") and f.get("windows_with_thermal", 0):
        out.append("No spread direction could be measured: the thermal history was too short or the camera moved.")
    if f.get("windows_not_analysed"):
        out.append(f"{f['windows_not_analysed']} windows could not be analysed.")
    return out


def policy(narr, f):
    """Checks on the model's narrative. Returns (narrative, corrections)."""
    fixes, ok = [], known_clocks(f)
    keep = []
    for k, e in enumerate(narr.get("timeline", [])):
        t = e.get("time", "")
        if not TIME.search(t) or not _times_ok(t, ok):
            fixes.append(f"dropped a timeline entry at '{t}', a time not in the facts")
            continue
        e["event"] = _scrub(e.get("event", ""), ok, f"timeline entry {k + 1}", fixes)
        keep.append(e)
    narr["timeline"] = keep
    for key in ("headline", "summary", "spread"):
        narr[key] = _scrub(narr.get(key, ""), ok, key, fixes)
    narr["limitations"] = [_scrub(x, ok, f"limitation {k + 1}", fixes) for k, x in enumerate(narr.get("limitations", []))]
    for lim in data_limitations(f):
        if lim not in narr["limitations"]:
            narr["limitations"].append(lim)
    if f.get("fire_windows", 0) == 0 and narr.get("confidence") == "high" and f.get("windows_with_thermal", 0) == 0:
        narr["confidence"] = "medium"
        fixes.append("lowered confidence: no fire was seen and no thermal data was available")
    return narr, fixes


def template(f):
    """Narrative without a model, from the same facts."""
    if not f.get("windows"):
        return {"headline": "No frames were received.", "summary": "", "timeline": [], "spread": "", "confidence": "low",
                "limitations": []}
    fire = f["fire_windows"]
    head = (f"Fire seen in {fire} of {f['windows']} windows between {f['observed_from']} and {f['observed_to']}"
            if fire else f"No fire seen in {f['windows']} windows between {f['observed_from']} and {f['observed_to']}")
    tl = [{"time": fl["from"], "event": f"Flight began ({fl['windows']} windows)"} for fl in f.get("flights", [])]
    if f.get("first_fire"):
        tl.append({"time": f["first_fire"], "event": "First window with fire"})
    if f.get("peak_hot_area"):
        tl.append({"time": f["peak_hot_area"]["at"], "event": f"Largest hot area, {pct(f['peak_hot_area']['percent_of_frame'])}% of the frame"})
    tl += [{"time": a["at"], "event": f"Alert: {a['why']}"} for a in f.get("alerts", [])[:3]]
    tl.append({"time": f["observed_to"], "event": "Last window"})
    tl.sort(key=lambda e: e["time"])
    moves = [d for d in f.get("direction_history", []) if d["direction"] != "no clear movement"]
    spread = "; ".join(f"{d['direction']} from {d['since']} to {d['until']}" for d in moves) \
        or "No spread direction could be measured."
    last = (f.get("last_direction") or {}).get("display") or "not measured"
    return {"headline": head + ".", "summary": head + f". Last direction: {last}.",
            "timeline": tl, "spread": spread, "confidence": "medium", "limitations": []}


def write(updates, segments=None, ep=None, idle_s=120.0):
    """The report: facts, narrative, policy corrections and who wrote the narrative ("model" or "template")."""
    f = facts(updates, segments, idle_s)
    narr, by, err = None, "template", None
    if ep is not None and f.get("windows"):
        try:
            r = ep.chat([{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": "Facts:\n" + json.dumps(f, indent=1)}], max_tokens=1200,
                        response_format={"type": "json_schema", "json_schema": {"name": "burn_report", "schema": REPORT_SCHEMA,
                                                                               "strict": True}})
            narr, by = json.loads(r["choices"][0]["message"]["content"]), "model"
        except Exception as e:  # noqa: BLE001 - the template still writes a report
            err = f"{type(e).__name__}: {str(e)[:200]}"
    narr = narr or template(f)
    narr, fixes = policy(narr, f)
    return {"facts": f, "narrative": narr, "narrative_by": by, "policy_corrections": fixes,
            **({"model_error": err} if err else {})}


def markdown(report):
    n, f = report["narrative"], report["facts"]
    lines = [f"# {n['headline']}", "", n["summary"], "", "## Timeline", ""]
    lines += [f"- {e['time']}: {e['event']}" for e in n["timeline"]]
    lines += ["", "## Spread", "", n["spread"], "", f"Confidence: {n['confidence']}", "", "## Limitations", ""]
    lines += [f"- {x}" for x in n["limitations"]]
    fl = f.get("flights") or []
    lines += ["", f"Observed in {len(fl)} flight{'s' if len(fl) != 1 else ''} between {f.get('observed_from')} and "
                  f"{f.get('observed_to')} ({f.get('observed_minutes')} min observed, {f.get('windows')} windows)."]
    return "\n".join(lines) + "\n"
