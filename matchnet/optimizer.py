"""Broadband optimisation of matching-network component values.

The closed-form designs in ``networks`` are exact at a single frequency f0.
``optimise_band`` instead tunes the actual component values (L in H, C in F)
so the network performs best over a band [f_lo, f_hi].  The evaluation
uses the same model as the rest of the app, so component Q (ESR), the
measured load ZL(f) when a Touchstone file is attached, and power-wave
mismatch at the source are all included.

Goals
-----
* ``worst_loss``: minimise the worst-case total (transducer) loss in the band,
  i.e. maximise the minimum efficiency.  Usually the best choice.
* ``avg_loss``: maximise the band-average efficiency (average power delivered).
* ``worst_rl``: maximise the worst-case return loss (minimise max |Γ|),
  ignoring dissipation.

Method
------
1. Continuous search: Nelder–Mead on log(component values), starting from
   the closed-form solutions.  For Pi and T it also starts from several loaded
   Q values, because a lower Q usually gives a wider band.
2. Results are grouped by their component-type pattern (which positions are
   L and which are C).  Only the best result for each pattern is kept.
3. Optionally, a discrete search over standard E-series values: the two
   standard values either side of each continuous optimum (4ⁿ combinations).
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, replace
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize

from .networks import MatchingError, MatchNetwork, attach_substrate, design, min_q
from .parts import E_SERIES

GOALS: Dict[str, str] = {
    "worst_loss": "Max worst-case efficiency",
    "avg_loss": "Max average efficiency",
    "worst_rl": "Max worst-case return loss",
}


@dataclass
class BandSpec:
    f_lo: float
    f_hi: float
    n: int = 41
    goal: str = "worst_loss"

    def __post_init__(self):
        if not (0 < self.f_lo < self.f_hi):
            raise MatchingError("Band must satisfy 0 < f_lo < f_hi.")
        if self.goal not in GOALS:
            raise MatchingError(f"Unknown goal {self.goal!r}")

    @property
    def freqs(self) -> np.ndarray:
        return np.geomspace(self.f_lo, self.f_hi, self.n)


# ---------------------------------------------------------------- metrics
def band_metrics(net: MatchNetwork, spec: BandSpec) -> Dict[str, float]:
    """Worst / average performance of ``net`` across the band."""
    f = spec.freqs
    gt = np.asarray(net.transducer_gain(f), dtype=float)
    g = np.abs(np.asarray(net.gamma(f)))
    if not (np.all(np.isfinite(gt)) and np.all(np.isfinite(g))):
        return {"valid": False, "worst_loss_db": math.inf, "avg_eff": 0.0,
                "worst_rl_db": 0.0, "min_eff": 0.0}
    return {
        "valid": True,
        "worst_loss_db": max(float(-10 * np.log10(max(gt.min(), 1e-15))), 0.0),
        "min_eff": float(gt.min()),
        "avg_eff": float(gt.mean()),
        "worst_rl_db": float(-20 * np.log10(max(g.max(), 1e-15))),
    }


def _vec_fn(spec: BandSpec) -> Callable[[MatchNetwork], np.ndarray]:
    """Per-frequency quantity whose maximum is the minimax goal (dB)."""
    f = spec.freqs

    def vec(net: MatchNetwork) -> np.ndarray:
        if spec.goal == "worst_rl":
            g = np.abs(np.asarray(net.gamma(f)))
            return 20 * np.log10(np.maximum(g, 1e-15))
        gt = np.asarray(net.transducer_gain(f), dtype=float)
        return -10 * np.log10(np.maximum(gt, 1e-15))

    return vec


def _cost_fn(spec: BandSpec) -> Callable[[MatchNetwork], float]:
    f = spec.freqs

    def cost(net: MatchNetwork) -> float:
        if spec.goal == "worst_rl":
            g = np.abs(np.asarray(net.gamma(f)))
            if not np.all(np.isfinite(g)):
                return math.inf
            return float(20 * np.log10(max(g.max(), 1e-15)))       # = −(worst RL)
        gt = np.asarray(net.transducer_gain(f), dtype=float)
        if not np.all(np.isfinite(gt)):
            return math.inf
        v = gt.min() if spec.goal == "worst_loss" else gt.mean()
        return float(-10 * np.log10(max(v, 1e-15)))                 # loss in dB

    return cost


# ---------------------------------------------------------------- helpers
def _with_values(net: MatchNetwork, values: Sequence[float]) -> MatchNetwork:
    """Set each element's tunable value (L/C in H/F, or line θ in rad)."""
    els = [e.with_tune(float(v)) for e, v in zip(net.elements, values)]
    return replace(net, elements=els)


# Parameter encoding for the continuous search ------------------------------
_TH_MIN, _TH_MAX = 0.02, math.pi - 0.02      # ≈ 1° … 179°


def _encode(net: MatchNetwork, zc_range: Optional[Tuple[float, float]]):
    """Flatten the network into (x0, lo, hi, degenerate_mask).

    Lumped: log(L or C), bounded ×/÷100 around the start.
    Line/stub: θ in (1°, 179°) and, if zc_range is given, log(Zc) within it.
    degenerate_mask flags parameters whose bound means 'element not needed'."""
    x, lo, hi, deg = [], [], [], []
    for e in net.elements:
        if e.fixed or e.lock:
            continue
        if e.is_distributed:
            x.append(min(max(e.theta, _TH_MIN), _TH_MAX))
            lo.append(_TH_MIN)
            hi.append(_TH_MAX)
            deg.append(True)
            if zc_range:
                zmin, zmax = zc_range
                x.append(math.log(min(max(e.zc, zmin), zmax)))
                lo.append(math.log(zmin))
                hi.append(math.log(zmax))
                deg.append(False)            # hitting a Zc limit is a realisability limit
        else:
            v = math.log(e.component_value(net.f0))
            x.append(v)
            lo.append(v - math.log(100))
            hi.append(v + math.log(100))
            deg.append(True)
    if _fixed_group(net):                           # one length scale for fixed groups (taper)
        x.append(0.0)
        lo.append(-math.log(3))
        hi.append(math.log(3))
        deg.append(False)
    return np.array(x), np.array(lo), np.array(hi), np.array(deg)


def _fixed_group(net: MatchNetwork) -> bool:
    """A fixed line group (taper) gets one shared length scale.  Other fixed
    elements (an S-parameter block) are simply held."""
    return any(e.fixed and e.is_distributed for e in net.elements)


def _decode(net: MatchNetwork, x: np.ndarray, zc_range) -> MatchNetwork:
    els, i = [], 0
    scale = math.exp(float(x[-1])) if _fixed_group(net) else 1.0
    for e in net.elements:
        if e.lock:
            els.append(e)
            continue
        if e.fixed:
            els.append(replace(e, theta=e.theta * scale) if e.is_distributed else e)
            continue
        if e.is_distributed:
            th = float(x[i])
            i += 1
            zc = e.zc
            if zc_range:
                zc = float(math.exp(x[i]))
                i += 1
            els.append(replace(e, theta=th, zc=zc))
        else:
            els.append(e.with_tune(float(math.exp(x[i]))))
            i += 1
    return replace(net, elements=els)


def _signature(net: MatchNetwork) -> tuple:
    return tuple((e.kind, e.component_type) for e in net.elements)


def _std_candidates(value: float, series: str, k: int = 2) -> List[float]:
    """k standard values below and k above ``value``."""
    mant = E_SERIES[series]
    d = math.floor(math.log10(value))
    vals = sorted({round(m * 10 ** e, 15) for e in range(d - 2, d + 3) for m in mant})
    below = [v for v in vals if v <= value][-k:]
    above = [v for v in vals if v > value][:k]
    return below + above


def _minimax_refine(net, x, lo, hi, vec, obj, zc_range):
    """Epigraph minimax: minimise t subject to v_i(x) ≤ t for every band
    frequency, with SLSQP.  Gradient-based, so it converges much better than
    Nelder–Mead when there are many parameters (multi-section networks).
    Returns the better of the input and the refined point."""
    x = np.clip(x, lo, hi)

    def v(xx):
        out = vec(_decode(net, np.clip(xx, lo, hi), zc_range))
        return np.where(np.isfinite(out), out, 1e3)

    t0 = float(np.max(v(x)))
    z0 = np.append(x, t0)
    cons = {"type": "ineq", "fun": lambda z: z[-1] - v(z[:-1])}
    bounds = list(zip(lo, hi)) + [(None, None)]
    try:
        res = minimize(lambda z: z[-1], z0, method="SLSQP", constraints=[cons], bounds=bounds,
                       jac=lambda z: np.append(np.zeros(len(z) - 1), 1.0),
                       options=dict(maxiter=300, ftol=1e-9))
        xr = np.clip(res.x[:-1], lo, hi)
    except (ValueError, np.linalg.LinAlgError):
        return x
    return xr if obj(xr) < obj(x) else x


def _continuous(net: MatchNetwork, cost, zc_range=None, vec=None):
    """Nelder–Mead on log(values) with one restart; values bounded to
    ×/÷ 100 of the start so the search cannot run away.

    Returns (network, hit_bound).  hit_bound means some element was pushed to
    its limit, i.e. it effectively wants to be removed, so the result is a
    degenerate (fewer-element) network."""
    if not net.elements:
        return net, False
    x0, lo, hi, deg = _encode(net, zc_range)
    if not len(x0):                         # every part locked
        return net, False

    def obj(x):
        if np.any(x < lo) or np.any(x > hi):
            return 1e9
        c = cost(_decode(net, x, zc_range))
        return c if math.isfinite(c) else 1e9

    x = x0
    for _ in range(2):  # restart once to escape simplex collapse
        res = minimize(obj, x, method="Nelder-Mead",
                       options=dict(xatol=1e-5, fatol=1e-7, maxiter=600 * len(x0),
                                    adaptive=len(x0) > 2))
        x = res.x
    if vec is not None:
        x = _minimax_refine(net, x, lo, hi, vec, obj, zc_range)
    # lumped: within ×1.5 of the ×/÷100 limit; θ: within ~2° of 1° or 179°
    margin = np.array([math.log(1.5)] * len(x))
    i = 0
    for e in net.elements:
        if e.fixed or e.lock:
            continue
        if e.is_distributed:
            margin[i] = 0.035
            i += 2 if zc_range else 1
        else:
            i += 1
    near = (x < lo + margin) | (x > hi - margin)
    hit = bool(np.any(near & deg))
    return _decode(net, x, zc_range), hit


def negligible_elements(net: MatchNetwork, spec: "BandSpec", tol_db: float = 0.05) -> List[int]:
    """Indices (load → source order) of elements whose removal changes the
    band cost by less than tol_db: parts the network does not really need."""
    cost = _cost_fn(spec)
    c = cost(net)
    out = []
    for i in range(len(net.elements)):
        reduced = replace(net, elements=net.elements[:i] + net.elements[i + 1:])
        if abs(cost(reduced) - c) < tol_db:
            out.append(i)
    return out


def _has_negligible_element(net: MatchNetwork, cost, tol_db: float = 0.05) -> bool:
    """True if removing any single element changes the band cost by less
    than tol_db, i.e. the network is really a smaller topology in disguise."""
    if len(net.elements) < 2:
        return False
    c = cost(net)
    for i in range(len(net.elements)):
        if net.elements[i].fixed or net.elements[i].lock:
            continue
        reduced = replace(net, elements=net.elements[:i] + net.elements[i + 1:])
        if abs(cost(reduced) - c) < tol_db:
            return True
    return False


def _discrete(net: MatchNetwork, cost, l_series: Optional[str], c_series: Optional[str]
              ) -> MatchNetwork:
    options = []
    for e in net.elements:
        v = e.tune_value(net.f0)
        if not e.is_lc or e.lock:                  # lines, transformers, S-blocks
            options.append([v])
            continue
        series = l_series if e.is_inductor else c_series
        options.append(_std_candidates(v, series) if series else [v])
    best, best_c = net, math.inf
    for combo in itertools.product(*options):
        cand = _with_values(net, combo)
        c = cost(cand)
        if c < best_c:
            best, best_c = cand, c
    return best


# ---------------------------------------------------------------- public API
def optimise_band(topology: str, zs: complex, zl0: complex, f0: float, spec: BandSpec,
                  q: Optional[float] = None, load=None, source=None,
                  l_series: Optional[str] = None, c_series: Optional[str] = None,
                  q_l: Optional[float] = None, q_c: Optional[float] = None,
                  opts: Optional[dict] = None,
                  zc_range: Optional[Tuple[float, float]] = (10.0, 150.0),
                  substrate=None, disc: Optional[str] = None,
                  start: Optional[MatchNetwork] = None) -> List[MatchNetwork]:
    """Band-optimised networks of the given topology, best first.

    ``zl0`` is the load at f0 (used for the closed-form starting points);
    ``load`` is an optional ZL(f) callable used during optimisation, and
    ``source`` an optional ZS(f) callable (``zs`` is then its value at f0).
    ``opts`` are passed to ``networks.design`` (sections, taper, line Zc …).
    ``zc_range`` bounds line/stub characteristic impedances during the search
    (None keeps every line's Zc fixed).
    ``start`` optimises that network (e.g. a manual topology) instead of the
    closed-form designs; its locked elements (``lock``) are held constant.
    Each returned network has ``ideal`` set to its closed-form f0 design and
    ``notes`` describing its band performance."""
    opts = dict(opts or {})
    zs, zl0 = complex(zs), complex(zl0)
    l_series = None if l_series in (None, "", "Exact") else l_series
    c_series = None if c_series in (None, "", "Exact") else c_series
    q_l, q_c = (q_l or None), (q_c or None)
    if load is not None:
        f = spec.freqs
        if not np.all(np.isfinite(np.asarray(load(f)))):
            raise MatchingError("Optimisation band extends outside the measured load data.")
    if source is not None:
        f = spec.freqs
        if not np.all(np.isfinite(np.asarray(source(f)))):
            raise MatchingError("Optimisation band extends outside the measured source data.")
    cost = _cost_fn(spec)
    vec = _vec_fn(spec) if spec.goal in ("worst_loss", "worst_rl") else None

    # starting points
    starts: List[MatchNetwork] = []
    if start is not None:
        if not start.elements:
            raise MatchingError("Add some parts before optimising.")
        starts = [replace(start)]
    elif topology not in ("Pi", "T"):
        starts = design(topology, zs, zl0, f0, **opts)
        if topology == "QWT" and opts.get("n_sections", 1) > 1:     # try both tapers
            other = "Chebyshev" if opts.get("taper", "Binomial") == "Binomial" else "Binomial"
            starts += design(topology, zs, zl0, f0, **{**opts, "taper": other,
                                                       "frac_bw": (spec.f_hi - spec.f_lo) / f0})
    else:
        qmin = min_q(zs, zl0, topology)
        qs = {round(qmin * 1.02 + 0.05, 6), round((qmin + 0.1) * 1.6, 6),
              round((qmin + 0.1) * 3.0, 6)}
        if q is not None and q >= qmin:
            qs.add(q)
        for qq in sorted(qs):
            starts.extend(design(topology, zs, zl0, f0, qq))

    best_by_sig: Dict[tuple, tuple] = {}
    degenerate: Dict[tuple, tuple] = {}
    for s in starts:
        s.load = load
        s.source = source
        lossy = replace(s, elements=[e.with_part(None, q_l if e.is_inductor else q_c)
                                     for e in s.elements], ideal=s)
        if substrate is not None:
            lossy = replace(attach_substrate(lossy, substrate), disc=disc)
        opt, hit = _continuous(lossy, cost, zc_range, vec)
        # never return something worse than a feasible (in-range) starting point
        in_range = all(not e.is_distributed or zc_range is None
                       or zc_range[0] <= e.zc <= zc_range[1] for e in lossy.elements)
        if in_range and cost(lossy) < cost(opt):
            opt = lossy
        hit = hit or _has_negligible_element(opt, cost)
        if l_series or c_series:
            opt = _discrete(opt, cost, l_series, c_series)
        c = cost(opt)
        sig = _signature(opt)
        bucket = degenerate if hit else best_by_sig
        if sig not in bucket or c < bucket[sig][0]:
            bucket[sig] = (c, opt)

    pool = best_by_sig or degenerate       # fall back if every result is degenerate
    results = [v[1] for v in sorted(pool.values(), key=lambda t: t[0])]
    for i, n in enumerate(results, 1):
        m = band_metrics(n, spec)
        n.label = f"{topology} opt #{i}"
        n.notes = [f"Band {spec.f_lo:.6g}–{spec.f_hi:.6g} Hz, goal: {GOALS[spec.goal]}",
                   f"worst loss {m['worst_loss_db']:.3f} dB, avg eff {m['avg_eff'] * 100:.1f} %, "
                   f"worst RL {m['worst_rl_db']:.1f} dB"]
        n.band = spec
        n.q = n.node_q()
        n.r_virtual = None
    return results
