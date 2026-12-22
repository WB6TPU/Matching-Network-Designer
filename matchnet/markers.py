"""Plot markers for the frequency-response plots (adapted from RF Filter Designer).

Up to six markers M1…M6.  Each is set by
* a frequency: "145" (in the plot's unit), "145M", "2.4 GHz", "900k"; or
* a level on a trace: "RL=10" puts the marker where the return loss crosses
  10 dB, "IL=0.5:2" picks the second crossing of 0.5 dB total loss (counting up
  in frequency).  '@' may replace '=', a trailing "dB" is allowed.

Traces (all in dB):
    RL   return loss, −20·log|Γ|          (top plot)
    IL   total (transducer) loss, −10·log GT (bottom plot)
    ML   mismatch loss, −10·log(1 − |Γ|²)  (bottom plot)
    S11  20·log|Γ| = −RL                   (as in RF Filter Designer)
    S21  10·log GT = −IL  (S12 is the same)

Readings are computed exactly at the marker frequency; level crossings are found
on the sweep grid and refined by bisection.
"""
from __future__ import annotations

import math
import re
from typing import Dict, List, Optional, Sequence

import numpy as np

MAX_MARKERS = 6
MARKER_COLORS = ("#111111", "#e07b00", "#8e44ad", "#00838f", "#c2185b", "#5d6d00")
LEVEL_TRACES = ("RL", "IL", "ML", "S11", "S21")
TRACE_PANEL = {"RL": "rl", "S11": "rl", "IL": "loss", "ML": "loss", "S21": "loss"}

_NUM = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
_LEVEL_SPEC = re.compile(
    rf"^\s*(RL|IL|ML|S\s*1\s*1|S\s*2\s*1|S\s*1\s*2)\s*[=@]\s*({_NUM})\s*(?:dB)?"
    r"\s*(?:[:#]\s*(\d+))?\s*$", re.IGNORECASE)
_FREQ_SPEC = re.compile(rf"^\s*({_NUM})\s*([kKMG]?)\s*(?:Hz)?\s*$")
_PREFIX = {"": None, "k": 1e3, "K": 1e3, "M": 1e6, "G": 1e9}


class MarkerError(ValueError):
    pass


def parse_marker_spec(text: str, unit_scale: float = 1e6) -> dict:
    """Parse one marker entry.  A bare frequency is in units of ``unit_scale``
    Hz (the plot's unit).  Returns {"kind": "freq", "f": Hz} or
    {"kind": "level", "key", "name", "level", "n"}; raises MarkerError."""
    txt = str(text).strip()
    m = _FREQ_SPEC.match(txt)
    if m:
        scale = _PREFIX[m.group(2)] or unit_scale
        f = float(m.group(1)) * scale
        if not f > 0:
            raise MarkerError("frequency must be positive")
        return {"kind": "freq", "f": f}
    m = _LEVEL_SPEC.match(txt)
    if not m:
        raise MarkerError(f"'{txt}' is neither a frequency nor a level such as RL=10 or S21=-1")
    name = re.sub(r"\s+", "", m.group(1)).upper()
    key = "S21" if name == "S12" else name
    n = int(m.group(3)) if m.group(3) else None
    if n is not None and n < 1:
        raise MarkerError("the crossing number after ':' starts at 1")
    return {"kind": "level", "key": key, "name": name, "level": float(m.group(2)), "n": n}


def trace_db(net, key: str, f):
    """The trace ``key`` of network ``net`` at frequency/ies f, in dB."""
    f = np.asarray(f, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        if key in ("RL", "S11", "ML"):
            g = np.abs(np.asarray(net.gamma(f)))
            if key == "ML":
                return -10 * np.log10(np.maximum(1 - g ** 2, 1e-30))
            s11 = 20 * np.log10(np.maximum(g, 1e-15))
            return -s11 if key == "RL" else s11
        gt = np.asarray(net.transducer_gain(f), dtype=float)
        s21 = 10 * np.log10(np.maximum(gt, 1e-30))
        return s21 if key == "S21" else -s21


def level_crossings(net, key: str, level_db: float, freqs: Sequence[float]) -> List[float]:
    """Frequencies (Hz, ascending) within the sweep where the trace crosses
    level_db.  Sign changes on the grid are refined by bisection on the exact
    response (crossings closer than one sweep step can be missed)."""
    freqs = np.asarray(freqs, dtype=float)
    g = np.asarray(trace_db(net, key, freqs), dtype=float) - level_db

    def exact(f):
        return float(trace_db(net, key, f)) - level_db

    out = []
    for k in range(len(freqs) - 1):
        a, b = g[k], g[k + 1]
        if not (math.isfinite(a) and math.isfinite(b)):
            continue
        if a == 0:
            out.append(float(freqs[k]))
        elif a * b < 0:
            lo, hi, glo = freqs[k], freqs[k + 1], a
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                gm = exact(mid)
                if gm == 0 or not math.isfinite(gm):
                    lo = hi = mid
                    break
                if (gm < 0) == (glo < 0):
                    lo, glo = mid, gm
                else:
                    hi = mid
                if hi - lo < 1e-12 * hi:
                    break
            out.append(float(0.5 * (lo + hi)))
    if len(g) and g[-1] == 0:
        out.append(float(freqs[-1]))
    return out


def freq_text(f: float, unit_scale: float) -> str:
    return f"{f / unit_scale:.6g}"


def resolve_markers(texts: Sequence[str], net, freqs: Sequence[float],
                    unit_scale: float = 1e6, unit: str = "") -> List[Optional[dict]]:
    """One item per slot: None for a blank slot, else a dict with label,
    colour, spec, desc (what defines it), f (Hz, or None if a level is not
    reached in the sweep), note and k (slot index).  Raises MarkerError
    naming the slot for bad input."""
    out, cache = [], {}
    for k, text in enumerate(list(texts)[:MAX_MARKERS]):
        if text is None or not str(text).strip():
            out.append(None)
            continue
        label = f"M{k + 1}"
        try:
            spec = parse_marker_spec(text, unit_scale)
        except MarkerError as exc:
            raise MarkerError(f"Marker {label}: {exc}.") from None
        item = {"label": label, "colour": MARKER_COLORS[k % len(MARKER_COLORS)],
                "spec": spec, "note": "", "k": k}
        if spec["kind"] == "freq":
            item.update(f=spec["f"], desc=f"{freq_text(spec['f'], unit_scale)} {unit}".strip()
                        if unit else "frequency")
        else:
            ck = (spec["key"], spec["level"])
            if ck not in cache:
                cache[ck] = level_crossings(net, spec["key"], spec["level"], freqs)
            hits = cache[ck]
            n = spec["n"] or 1
            desc = f"{spec['name']} = {spec['level']:g} dB"
            if spec["n"] or len(hits) > 1:
                desc += f" #{n}"
            item["desc"] = desc
            if n <= len(hits):
                item["f"] = hits[n - 1]
            else:
                item["f"] = None
                item["note"] = ("not reached in sweep" if not hits
                                else f"only {len(hits)} crossing{'s' if len(hits) > 1 else ''}")
        out.append(item)
    return out


def readout(net, f: float) -> Dict[str, object]:
    """Exact values at one frequency: Zin, |Γ|, RL, VSWR and the losses (dB)."""
    zin = complex(np.asarray(net.zin(np.array([f])))[0])
    g = float(np.abs(np.asarray(net.gamma(np.array([f])))[0]))
    lo = net.losses_db(np.array([f]))
    vswr = math.inf if g >= 1 - 1e-12 else (1 + g) / (1 - g)
    return {"zin": zin, "gamma": g,
            "rl": -20 * math.log10(max(g, 1e-15)),
            "vswr": vswr,
            "total": float(np.asarray(lo["total"])[0]),
            "mismatch": float(np.asarray(lo["mismatch"])[0]),
            "dissipative": float(np.asarray(lo["dissipative"])[0])}


def free_slots(texts: Sequence[str]) -> List[int]:
    return [k for k, t in enumerate(list(texts)[:MAX_MARKERS]) if not str(t).strip()]
