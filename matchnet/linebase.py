"""Common interface for physical transmission-line models.

A line model is a frozen dataclass (hashable, so synthesis results can be
cached) that knows how to analyse a cross-section parameterised by one free
dimension ``w``.  ``w`` is the strip width for microstrip, stripline and CPW,
and the inner-conductor diameter for coax.  Subclasses implement:

    static(w)          -> (Zc0, εeff0)        quasi-static values
    eeff(w, f)         -> εeff(f)
    zc(w, f)           -> Zc(f)
    alpha(w, f)        -> (αc, αd) in Np/m
    open_end_dl(w, f0) -> open-end length extension (m)
    _w_bounds()        -> (w_min, w_max) search range for synthesis

The base class provides synthesis (Zc → w), physical length, γ, geometry and
loss per metre.
"""
from __future__ import annotations

import math
from functools import lru_cache
from typing import Tuple

import numpy as np
from scipy.optimize import brentq

C0 = 299_792_458.0
MU0 = 4e-7 * math.pi
ETA0 = 376.730313668


def surface_resistance(f, sigma: float):
    f = np.asarray(f, dtype=float)
    return np.sqrt(math.pi * f * MU0 / sigma) if sigma else 0 * f


class LineModel:
    kind = "line"            # short identifier, e.g. "microstrip"
    label = "Line"           # human-readable
    dim_name = "w"           # name of the synthesised dimension
    planar = True            # can be laid out as a PCB pattern
    series_stub_ok = False   # series stubs physically realisable?

    # -- to be provided by subclasses -------------------------------------
    def static(self, w) -> Tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError

    def eeff(self, w, f):
        raise NotImplementedError

    def zc(self, w, f):
        raise NotImplementedError

    def alpha(self, w, f):
        raise NotImplementedError

    def open_end_dl(self, w: float, f0: float) -> float:
        return 0.0

    def _w_bounds(self) -> Tuple[float, float]:
        raise NotImplementedError

    # -- generic -----------------------------------------------------------
    def gamma(self, w, f):
        """Complex propagation constant α + jβ (1/m)."""
        f = np.asarray(f, dtype=float)
        ac, ad = self.alpha(w, f)
        beta = 2 * math.pi * f * np.sqrt(self.eeff(w, f)) / C0
        return (ac + ad) + 1j * beta

    def loss_db_per_m(self, w, f):
        ac, ad = self.alpha(w, f)
        return 8.685889638 * (ac + ad)

    def width_for_zc(self, zc: float, f0: float) -> float:
        """Free dimension whose Zc at f0 equals ``zc`` (clamped to the
        realisable range)."""
        return _dim_cached(self, round(float(zc), 10), float(f0))

    def length_for_theta(self, w: float, theta: float, f0: float) -> float:
        beta = 2 * math.pi * f0 * math.sqrt(float(self.eeff(w, f0))) / C0
        return theta / beta

    def geometry(self, zc: float, theta: float, f0: float) -> Tuple[float, float]:
        w = self.width_for_zc(zc, f0)
        return w, self.length_for_theta(w, theta, f0)

    def zc_range(self, f0: float) -> Tuple[float, float]:
        lo, hi = self._w_bounds()
        a, b = float(self.zc(lo, f0)), float(self.zc(hi, f0))
        return min(a, b), max(a, b)

    def realisable(self, zc: float, f0: float, tol: float = 0.01) -> bool:
        w = self.width_for_zc(zc, f0)
        return abs(float(self.zc(w, f0)) - zc) <= tol * zc

    def describe(self) -> str:
        return self.label


@lru_cache(maxsize=8192)
def _dim_cached(model: LineModel, zc: float, f0: float) -> float:
    lo, hi = (math.log(v) for v in model._w_bounds())

    def err(lw):
        return float(model.zc(math.exp(lw), f0)) - zc

    elo, ehi = err(lo), err(hi)
    if elo * ehi > 0:   # outside the realisable range: clamp to the nearer end
        return math.exp(lo) if abs(elo) < abs(ehi) else math.exp(hi)
    return math.exp(brentq(err, lo, hi, xtol=1e-12))
