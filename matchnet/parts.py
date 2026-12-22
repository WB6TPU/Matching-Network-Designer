"""Standard (E-series) component values and network realisation.

``realise()`` turns an ideal design into one built from purchasable parts with
finite Q.  With ``optimise=True`` it tries the standard value just below and
just above every ideal value and keeps the combination that delivers the
most power to the load at f0 (max transducer gain), which accounts for both
residual mismatch and component loss.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import replace
from typing import Dict, List, Optional, Sequence

from .networks import MatchNetwork

E6 = [1.0, 1.5, 2.2, 3.3, 4.7, 6.8]
E12 = [1.0, 1.2, 1.5, 1.8, 2.2, 2.7, 3.3, 3.9, 4.7, 5.6, 6.8, 8.2]
E24 = [1.0, 1.1, 1.2, 1.3, 1.5, 1.6, 1.8, 2.0, 2.2, 2.4, 2.7, 3.0,
       3.3, 3.6, 3.9, 4.3, 4.7, 5.1, 5.6, 6.2, 6.8, 7.5, 8.2, 9.1]


def _computed(n: int) -> List[float]:
    vals = [round(10 ** (i / n), 2) for i in range(n)]
    if n == 192:
        vals[185] = 9.20   # the one irregular E192 value
    return vals


E_SERIES: Dict[str, List[float]] = {
    "E6": E6, "E12": E12, "E24": E24,
    "E48": _computed(48), "E96": _computed(96), "E192": _computed(192),
}

SERIES_NAMES = ["Exact"] + list(E_SERIES)


def bracket(value: float, series: str) -> List[float]:
    """Standard values immediately below and above ``value`` (1 or 2 items)."""
    if value <= 0 or not math.isfinite(value):
        raise ValueError("Component value must be positive.")
    mant = E_SERIES[series]
    decade = math.floor(math.log10(value))
    cands = sorted({round(m * 10 ** d, 15) for d in (decade - 1, decade, decade + 1) for m in mant})
    lo = max((c for c in cands if c <= value * (1 + 1e-9)), default=cands[0])
    hi = min((c for c in cands if c >= value * (1 - 1e-9)), default=cands[-1])
    return [lo] if math.isclose(lo, hi, rel_tol=1e-9) else [lo, hi]


def nearest(value: float, series: str) -> float:
    """Nearest standard value on a logarithmic scale."""
    return min(bracket(value, series), key=lambda c: abs(math.log(c / value)))


def compensate_esr(net: MatchNetwork, q_l: Optional[float], q_c: Optional[float],
                   tol: float = 1e-10, max_iter: int = 60) -> dict:
    """Loss-aware redesign: adjust the lumped values of ``net`` so that, with
    constant-Q ESR on every part, Zin = ZS* again at f0 (|Γ| → 0).

    Unknowns are log(L), log(C) of the lumped parts (lines and stubs are left
    alone).  The step is the minimum-norm Gauss–Newton step from the ideal
    values, so with spare degrees of freedom (Pi, T, Multi-L) the result is
    the smallest relative change that restores the match, which keeps the
    designer's loaded Q.  An L network (2 parts, 2 equations) is solved exactly.

    Returns {"ok", "values" (H/F per element, None for distributed),
    "gamma_before", "gamma_after", "changes" (fractional, per element),
    "uncompensated" (the lossy network at the ideal values), "message"}."""
    import numpy as np
    q_l = q_l or None
    q_c = q_c or None
    f0 = net.f0
    idx = [i for i, e in enumerate(net.elements) if e.is_lc]
    v0 = {i: net.elements[i].ideal_value(f0) for i in idx}

    def build(vals):
        els = [e.with_part(vals.get(i), q_l if e.is_inductor else q_c) if i in vals
               else e.with_part(None, None) for i, e in enumerate(net.elements)]
        return replace(net, elements=els, ideal=net, comp=None)

    def resid(x):
        g = complex(build({i: math.exp(xi) for i, xi in zip(idx, x)}).gamma())
        return np.array([g.real, g.imag])

    unc = build(dict(v0))
    g0 = abs(complex(unc.gamma()))
    out = {"ok": False, "values": [None] * len(net.elements), "gamma_before": g0,
           "gamma_after": g0, "changes": [0.0] * len(net.elements), "uncompensated": unc,
           "message": ""}
    if not idx:
        out["message"] = "No lumped parts to compensate."
        return out
    if not (q_l or q_c):
        out.update(ok=True, gamma_after=g0, message="Lossless parts: nothing to compensate.")
        for i in idx:
            out["values"][i] = v0[i]
        return out
    x = np.log(np.array([v0[i] for i in idx]))
    r = resid(x)
    h = 1e-6
    for _ in range(max_iter):
        if np.hypot(*r) < tol:
            break
        jac = np.empty((2, len(idx)))
        for k in range(len(idx)):
            d = np.zeros(len(idx))
            d[k] = h
            jac[:, k] = (resid(x + d) - resid(x - d)) / (2 * h)
        step = -np.linalg.pinv(jac, rcond=1e-10) @ r
        big = np.max(np.abs(step))
        if big > 0.5:                       # at most ×1.65 per iteration
            step *= 0.5 / big
        t, n0 = 1.0, np.hypot(*r)
        while t > 1e-4:                     # backtracking: never accept a worse match
            r_new = resid(x + t * step)
            if np.all(np.isfinite(r_new)) and np.hypot(*r_new) < n0:
                break
            t *= 0.5
        else:
            break
        x = x + t * step
        r = r_new
    g1 = float(np.hypot(*r))
    ok = g1 < max(1e-6, 1e-3 * g0)
    if ok:
        for i, xi in zip(idx, x):
            out["values"][i] = float(math.exp(xi))
            out["changes"][i] = math.exp(xi) / v0[i] - 1.0
        out.update(ok=True, gamma_after=g1)
        worst = max((c for c in out["changes"]), key=abs)
        if abs(worst) > 0.25:
            out["message"] = (f"Large corrections (up to {100 * worst:+.0f} %): the parts' Q is low "
                              "for this loaded Q. A lower-Q design will lose less.")
    else:
        out["message"] = ("Could not restore the match with these Q values; the ideal "
                          "values are used.")
    return out


def realise(net: MatchNetwork,
            l_series: Optional[str] = None, c_series: Optional[str] = None,
            q_l: Optional[float] = None, q_c: Optional[float] = None,
            optimise: bool = True, compensate: bool = False) -> MatchNetwork:
    """Return a copy of ``net`` built from standard parts with finite Q.

    ``l_series`` / ``c_series``: E-series name or None / "Exact" for ideal values.
    ``q_l`` / ``q_c``: component unloaded Q, None or 0 for lossless.
    ``compensate``: first re-solve the values for the part ESR
    (``compensate_esr``) so the lossy network matches at f0; standard values
    are then chosen around the compensated values.  The result's ``comp``
    holds the compensation details."""
    ideal = net.ideal or net
    q_l = q_l or None
    q_c = q_c or None
    l_series = None if l_series in (None, "", "Exact") else l_series
    c_series = None if c_series in (None, "", "Exact") else c_series
    comp = compensate_esr(ideal, q_l, q_c) if compensate and (q_l or q_c) else None
    use_comp = comp is not None and comp["ok"]

    options: List[Sequence[Optional[float]]] = []
    for i, e in enumerate(ideal.elements):
        if not e.is_lc:                   # lines/stubs, transformers, S-blocks: no part values
            options.append([None])
            continue
        series = l_series if e.is_inductor else c_series
        v = comp["values"][i] if use_comp else e.ideal_value(ideal.f0)
        if series is None:
            options.append([v] if use_comp else [None])
        elif optimise:
            options.append(bracket(v, series))
        else:
            options.append([nearest(v, series)])

    def build(choice) -> MatchNetwork:
        els = [e.with_part(pv, q_l if e.is_inductor else q_c)
               for e, pv in zip(ideal.elements, choice)]
        return replace(ideal, elements=els, ideal=ideal)

    # Standard-value choice: maximum power to the load, or, when compensating
    # (the goal is the input match), the smallest |Γ| at f0.
    def score(cand) -> float:
        return -abs(complex(cand.gamma())) if use_comp else float(cand.transducer_gain())

    best, best_s = None, -math.inf
    for choice in itertools.product(*options):
        cand = build(choice)
        sc = score(cand)
        if sc > best_s + 1e-15:
            best, best_s = cand, sc
    if comp is not None:
        best = replace(best, comp=comp)
    return best
