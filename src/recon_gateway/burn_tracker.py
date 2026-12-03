"""Live spread direction across a whole burn.

The per-window tracker (tools.track_spread) compares the first and last frame of one 8-frame window, about 35 s apart.
On the Florida burn that is too short for the fire to move further than the camera-stability margin, so it almost
always says "indeterminate". This tracker keeps every thermal frame it has seen during the burn and, after each new
window, runs the same track_spread math on 8 frames spread evenly over the last BASELINE_S seconds. Nothing about the
direction math changes; only the time between the frames being compared does.

It also remembers the last direction it could support, so a window where the camera moved or the hot area left the
frame reports "last seen toward X, N min ago" instead of dropping back to "indeterminate".

Thermal statistics are computed here from the Celsius TIFFs with the same rules as the classifier server's thermal
tool (serving/fire_classifier/model.py): pixels at or above 80 C, centroid normalized to the frame, origin top-left.
That keeps the tracker usable offline and makes it a pure function of the frames it is given.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import tifffile

from . import tools as T
from .sequence import Frame, Sequence

HOT_C = 80.0
BASELINE_S = 600.0     # compare frames up to 10 minutes apart
MIN_SPAN_S = 300.0     # do not report a direction until the thermal history covers at least 5 minutes
N_FRAMES = 8           # frames handed to track_spread, spread evenly over the baseline


def thermal_stats(celsius, thr_c=HOT_C):
    """Same fields and rounding as the classifier server's thermal tool, from a Celsius array."""
    t = np.asarray(celsius, dtype=np.float32)
    m = t >= thr_c
    h, w = t.shape
    out = dict(max_c=round(float(np.nanmax(t)), 1), hot_fraction=round(float(m.mean()), 5), hot_pixels=int(m.sum()),
               fire_present=bool(m.any()), centroid_xy=None)
    if m.any():
        ys, xs = np.nonzero(m)
        out["centroid_xy"] = [round(float(xs.mean() / w), 4), round(float(ys.mean() / h), 4)]
    return out


@dataclass
class _Seen:
    t: float
    frame: Frame
    thermal: dict


@dataclass
class BurnTracker:
    baseline_s: float = BASELINE_S
    min_span_s: float = MIN_SPAN_S
    n_frames: int = N_FRAMES
    history: list = field(default_factory=list)      # _Seen, in time order, thermal frames only
    last_supported: dict | None = None               # the most recent direction the tracker could support
    segments: list = field(default_factory=list)     # [{direction, from_t, to_t}] for the end-of-burn report

    def add(self, frames):
        """Record the thermal frames of a new window. Frames without a TIFF are ignored (no thermal, no direction).
        A frame already seen (same rgb_path and time) is not added twice."""
        seen = {(str(s.frame.rgb_path), s.t) for s in self.history}
        for f in frames:
            if f.tiff_path is None or (str(f.rgb_path), f.t) in seen:
                continue
            seen.add((str(f.rgb_path), f.t))
            th = thermal_stats(tifffile.imread(f.tiff_path))
            self.history.append(_Seen(t=f.t, frame=Frame(id=f.src_id or f.id, rgb_path=f.rgb_path, tiff_path=f.tiff_path,
                                                          t=f.t), thermal=th))
        self.history.sort(key=lambda s: s.t)

    def _pick(self, now_t):
        recent = [s for s in self.history if now_t - self.baseline_s <= s.t <= now_t]
        if len(recent) <= self.n_frames:
            return recent
        idx = np.linspace(0, len(recent) - 1, self.n_frames).round().astype(int)
        return [recent[i] for i in sorted(set(idx.tolist()))]

    def assess(self, now_t):
        """Direction and trend at time now_t from frames up to baseline_s earlier. Returns a dict ready for a status
        update: direction, supported, reason, the span compared, the last supported direction and its age, and how
        long the current direction has held."""
        picked = self._pick(now_t)
        span = picked[-1].t - picked[0].t if len(picked) > 1 else 0.0
        out = {"direction": "indeterminate", "direction_supported": False, "trend": "indeterminate",
               "trend_supported": False, "compared_span_s": round(span, 1), "frames_compared": len(picked)}
        if len(picked) < 3 or span < self.min_span_s:
            out["reason"] = (f"thermal history covers {span / 60:.1f} min; a direction needs at least "
                             f"{self.min_span_s / 60:.0f} min")
        else:
            seq = Sequence(id="burn", frames=[s.frame for s in picked])
            sp = T.track_spread(seq, {s.frame.id: {"thermal": s.thermal} for s in picked})
            out.update(direction=sp["direction"], direction_supported=sp["direction_supported"], trend=sp["trend"],
                       trend_supported=sp["trend_supported"], reason=sp.get("direction_reason"),
                       camera_shift_fraction=sp.get("camera_shift_fraction"), centroid_shift=sp.get("centroid_shift"),
                       hot_percent_start=sp.get("hot_percent_start"), hot_percent_end=sp.get("hot_percent_end"))
        named = out["direction_supported"] and out["direction"] not in ("indeterminate", "no clear movement")
        last_seg = self.segments[-1] if self.segments else None
        if last_seg and (not out["direction_supported"] or now_t - last_seg["to_t"] > self.baseline_s):
            last_seg["closed"] = True  # a direction holds only while it keeps being measured
            if self.last_supported:
                self.last_supported["held_since_t"] = None
        if named:
            prev = self.last_supported
            same = prev and prev["direction"] == out["direction"] and prev.get("held_since_t") is not None
            held_since = prev["held_since_t"] if same else now_t
            self.last_supported = {"direction": out["direction"], "t": now_t, "held_since_t": held_since}
            if last_seg and not last_seg.get("closed") and last_seg["direction"] == out["direction"]:
                last_seg["to_t"] = now_t
            else:
                self.segments.append({"direction": out["direction"], "from_t": now_t, "to_t": now_t})
            out["held_for_s"] = round(now_t - held_since, 1)
        elif out["direction_supported"] and last_seg and not last_seg.get("closed"):
            last_seg["closed"] = True  # "no clear movement" ends a named direction
            if self.last_supported:
                self.last_supported["held_since_t"] = None
        if self.last_supported:
            out["last_supported"] = {"direction": self.last_supported["direction"],
                                     "age_s": round(now_t - self.last_supported["t"], 1)}
        out["display"] = display(out)
        return out

    def new_flight(self):
        """A gap long enough to start a new flight (the monitor's idle_s, 2 minutes): forget the last direction and the
        thermal history, so the new flight's direction is measured only from its own frames. The baseline is 10
        minutes, so keeping the history would let a flight that resumes 2 to 10 minutes later be compared with frames
        from before the gap."""
        self.history = []
        self.last_supported = None
        if self.segments:
            self.segments[-1]["closed"] = True


def display(a):
    """One line for the console: the current direction, or the last one the tracker could support."""
    if a["direction_supported"] and a["direction"] == "no clear movement":
        return "No clear spread movement"
    if a["direction_supported"] and a["direction"] != "indeterminate":
        held = a.get("held_for_s") or 0
        return f"Spread {a['direction']}" + (f" (held {held / 60:.0f} min)" if held >= 60 else "")
    last = a.get("last_supported")
    if last:
        return f"Last seen spreading {last['direction']}, {last['age_s'] / 60:.0f} min ago ({a.get('reason') or 'not measurable now'})"
    return f"Direction not yet measurable: {a.get('reason') or 'no thermal history'}"


def angle_deg(direction):
    """Compass-style angle of a direction label (0 = right of frame, counter-clockwise), or None."""
    names = ["toward right of frame", "toward top-right of frame", "toward top of frame", "toward top-left of frame",
             "toward left of frame", "toward bottom-left of frame", "toward bottom of frame", "toward bottom-right of frame"]
    return 45.0 * names.index(direction) if direction in names else None


def angular_gap(a, b):
    x, y = angle_deg(a), angle_deg(b)
    if x is None or y is None:
        return None
    d = abs(x - y) % 360
    return min(d, 360 - d)

