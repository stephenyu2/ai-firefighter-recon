"""The Florida burn (FLAME 3 NADIR, Hanna Hammock) as a time-ordered stream of 8-frame windows with real capture times.

Same windows as ../decision-cascade/fullburn_cascade.py (consecutive 8-frame windows per plot and phase, a trailing
window under 4 frames skipped), but each frame carries its EXIF capture time instead of a fixed 5 s step, so the
burn monitor can measure time between windows. Frames and Celsius TIFFs come from RECON_DATA_ROOT (see
fullburn_cascade.py for how they are prepared)."""
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
sys.path.insert(0, str(HERE.parent / "decision-cascade"))
import fullburn_cascade as fb  # noqa: E402
from recon_gateway.sequence import Frame, Sequence  # noqa: E402


def capture_time(ts):
    return datetime.strptime(ts, "%Y:%m:%d %H:%M:%S").timestamp()


def stream(plots=None, phases=None):
    """Yields (window_id, plot, phase, truth, Sequence) plot by plot, each plot in capture order (pre-burn, during-burn,
    post-burn), so one plot plays as one burn."""
    out = []
    for wid, plot, phase, truth, w in fb.windows():
        if (plots and plot not in plots) or (phases and phase not in phases):
            continue
        frames = [Frame(id=r.uid, rgb_path=fb.CROPS / f"{r.uid}.jpg", tiff_path=fb.celsius(r), t=capture_time(r.ts),
                        label=int(r.y), src_id=r.uid) for r in w.itertuples()]
        out.append((wid, plot, phase, truth, Sequence(id=wid, frames=frames)))
    out.sort(key=lambda x: (x[1], x[4].frames[0].t))
    yield from out
