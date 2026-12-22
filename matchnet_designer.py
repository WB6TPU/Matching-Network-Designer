#!/usr/bin/env python3
"""
@author: wb6tpu

matchnet_designer.py
2026-12-13  version 0.10.7

Developed by Ray Anderson WB6TPU with assistance from Claude.ai
wb6tpu@gmail.com


    Copyright (C) 2026  Raymond E. Anderson

    This program is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    This program is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with this program.  If not, see <https://www.gnu.org/licenses/>.


Matching Network Designer 0.10.7 — single-file edition.

Design lumped (L, Pi, T, multi-section L) and distributed (single/series/
double stub, N-section quarter-wave, Klopfenstein taper) impedance-matching
networks, view them on an interactive Smith chart, optimise them over a band,
model lossy microstrip/stripline/CPW/coax lines with discontinuities, and
export PCB layouts (DXF, Gerber, Excellon).

Requirements:  pip install PySide6 matplotlib numpy scipy
Run:           python matchnet_designer.py [load.s1p]
Library use:   import matchnet_designer as mn; mn.design("L", 50, 10-15j, 100e6)

This file is generated from the matchnet package by tools/build_single.py.
"""
from __future__ import annotations

import cmath
import itertools
import math
import os
import re
import sys
from dataclasses import asdict, dataclass, field, replace
from functools import lru_cache
from math import comb
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import copy
import json
import numpy as np
import time
from PySide6.QtCore import QEvent, QObject, Qt, QTimer, Signal
from PySide6.QtGui import (QAction,
    QColor,
    QCursor,
    QFont,
    QFontDatabase,
    QImage,
    QKeySequence,
    QValidator)
from PySide6.QtWidgets import (QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget)
from matplotlib.axes import Axes
from matplotlib.backends.backend_qtagg import (FigureCanvasQTAgg as FigureCanvas,
    NavigationToolbar2QT)
from matplotlib.figure import Figure
from matplotlib.patches import Arc, Circle, Polygon, Rectangle
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
from numpy.polynomial import chebyshev as npcheb
from scipy.optimize import brentq, minimize
from scipy.special import ellipk


__version__ = "0.10.7"


# ============================================================================
# rf.py
# ============================================================================
# Basic RF helper functions: reflection coefficients, VSWR, unit formatting.

def gamma_from_z(z, z0: float = 50.0):
    """Reflection coefficient of impedance z referenced to real z0."""
    z = np.asarray(z, dtype=complex)
    with np.errstate(divide="ignore", invalid="ignore"):
        g = (z - z0) / (z + z0)
    # an open circuit (inf) maps to Gamma = 1
    g = np.where(np.isinf(z), 1.0 + 0j, g)
    return g.item() if g.ndim == 0 else g


def z_from_gamma(g, z0: float = 50.0):
    """Impedance corresponding to reflection coefficient g (reference z0)."""
    g = np.asarray(g, dtype=complex)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = z0 * (1 + g) / (1 - g)
    return z.item() if z.ndim == 0 else z


def power_wave_gamma(z_in, z_s):
    """Power-wave (Kurokawa) reflection coefficient seen by a source of
    impedance z_s looking into z_in.  Zero when z_in == conj(z_s)."""
    z_in = np.asarray(z_in, dtype=complex)
    with np.errstate(invalid="ignore", divide="ignore"):
        g = (z_in - np.conj(z_s)) / (z_in + z_s)
    return g.item() if g.ndim == 0 else g


def vswr(gamma_mag):
    gm = np.asarray(gamma_mag, dtype=float)
    with np.errstate(divide="ignore"):
        v = (1 + gm) / (1 - gm)
    return np.where(gm >= 1, np.inf, v)


def return_loss_db(gamma_mag):
    gm = np.maximum(np.asarray(gamma_mag, dtype=float), 1e-12)
    return -20 * np.log10(gm)


def mismatch_loss_db(gamma_mag):
    gm = np.minimum(np.asarray(gamma_mag, dtype=float), 1 - 1e-12)
    return -10 * np.log10(1 - gm ** 2)


_PREFIXES = [(1e12, "T"), (1e9, "G"), (1e6, "M"), (1e3, "k"), (1, ""),
             (1e-3, "m"), (1e-6, "µ"), (1e-9, "n"), (1e-12, "p"), (1e-15, "f")]


def eng(value: float, unit: str = "", digits: int = 4) -> str:
    """Format a number with an engineering SI prefix, e.g. 1.5e-9 -> '1.5 nH'."""
    if value == 0 or not math.isfinite(value):
        return f"{value:g} {unit}".strip()
    a = abs(value)
    for scale, prefix in _PREFIXES:
        if a >= scale * 0.9995:
            return f"{value / scale:.{digits}g} {prefix}{unit}".strip()
    scale, prefix = _PREFIXES[-1]
    return f"{value / scale:.{digits}g} {prefix}{unit}".strip()


def fmt_z(z: complex, unit: str = "Ω", digits: int = 4) -> str:
    """Format a complex impedance as 'R ± jX Ω'."""
    if cmath.isinf(z):
        return "∞"
    tol = 1e-9 * max(abs(z), 1e-30)
    z = complex(0.0 if abs(z.real) < tol else z.real, 0.0 if abs(z.imag) < tol else z.imag)
    sign = "+" if z.imag >= 0 else "−"
    return f"{z.real:.{digits}g} {sign} j{abs(z.imag):.{digits}g} {unit}".strip()


# ============================================================================
# linebase.py
# ============================================================================
# Common interface for physical transmission-line models.
#
# A line model is a frozen dataclass (hashable, so synthesis results can be
# cached) that knows how to analyse a cross-section parameterised by one free
# dimension ``w``.  ``w`` is the strip width for microstrip, stripline and CPW,
# and the inner-conductor diameter for coax.  Subclasses implement:
#
#     static(w)          -> (Zc0, εeff0)        quasi-static values
#     eeff(w, f)         -> εeff(f)
#     zc(w, f)           -> Zc(f)
#     alpha(w, f)        -> (αc, αd) in Np/m
#     open_end_dl(w, f0) -> open-end length extension (m)
#     _w_bounds()        -> (w_min, w_max) search range for synthesis
#
# The base class provides synthesis (Zc → w), physical length, γ, geometry and
# loss per metre.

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


# ============================================================================
# networks.py
# ============================================================================
# Lumped-element matching network synthesis (L, Pi and T topologies).
#
# Conventions
# -----------
# * The network sits between a source (impedance ZS) and a load (impedance ZL).
# * "Matched" means a conjugate match: looking from the source into the
#   network (terminated by ZL) one sees ZS*.  Maximum power is then delivered.
# * ``MatchNetwork.elements`` is ordered **from the load toward the source**
#   (index 0 touches the load).  ``elements_source_to_load`` gives the reverse
#   order, which is how schematics are usually drawn.
# * A series element is stored by its reactance X (Ω) at f0; a shunt element by
#   its susceptance B (S) at f0.  Positive X / B means inductor / capacitor
#   respectively; the sign convention is the usual jX and jB.

SERIES = "series"
SHUNT = "shunt"
LINE = "line"
XFMR = "xfmr"        # ideal transformer (used only inside discontinuity models)
TRANSFORMER = "transformer"  # Manual mode: ideal transformer, turns ratio n = N_src : N_load
SPARAM = "sparam"    # Manual mode: two-port S-parameter block from a .s2p file
SPECIAL_KINDS = (TRANSFORMER, SPARAM)
OPEN = "open"
SHORT = "short"

TOPOLOGIES = ("L", "Pi", "T", "Multi-L", "Stub", "QWT", "Series stub", "Double stub", "Taper")

_EPS = 1e-12


class MatchingError(ValueError):
    """Raised when a requested match cannot be synthesised."""


# ---------------------------------------------------------------------------
# Elements
# ---------------------------------------------------------------------------
@dataclass
class Element:
    """One element of a ladder network.

    Lumped (``theta is None``)
        A series or shunt L / C.  ``value`` is the *ideal design* reactance
        (series, Ω) or susceptance (shunt, S) at f0 and fixes whether the
        part is an L or a C.  A realised element may carry ``part_value``
        (H or F, e.g. a standard E-series value) and ``qu`` (unloaded Q).

    Distributed (``theta`` set)
        * ``kind == LINE``: a series transmission-line section of
          characteristic impedance ``zc`` and electrical length ``theta``
          (radians at f0).
        * ``kind == SHUNT`` with ``stub`` = 'open' / 'short': a shunt stub.

        Lines are lossless TEM: θ(f) = θ0·f/f0.
    """
    kind: str                           # SERIES, SHUNT or LINE
    value: float = 0.0                  # ideal X (Ω) / B (S) at f0 (lumped)
    part_value: Optional[float] = None  # H or F actually used (None = ideal)
    qu: Optional[float] = None          # component unloaded Q (constant-Q model)
    zc: Optional[float] = None          # line / stub characteristic impedance, Ω
    theta: Optional[float] = None       # electrical length at f0, rad
    stub: Optional[str] = None          # OPEN / SHORT for shunt or series stubs
    sub: Optional[object] = None        # microstrip.Substrate → lossy, dispersive line
    fixed: bool = False                 # excluded from tuning / optimisation
    group: Optional[str] = None         # e.g. "taper": drawn / listed as one block
    dlen: float = 0.0                   # physical length change (m), discontinuity models
    xfmr: Optional[tuple] = None        # (coeff, invert): n² = 1 − coeff·f² (XFMR kind)
    lock: bool = False                  # held constant by the band optimiser (manual parts)
    phys: Optional[tuple] = None        # fixed drawn (width, length) in m: overrides synthesis
    sblock: Optional[object] = None     # touchstone.TwoPort (SPARAM kind)
    flip: bool = False                  # SPARAM: port 2 toward the source instead of port 1

    # -- constructors -----------------------------------------------------------
    @classmethod
    def line(cls, zc: float, theta: float) -> "Element":
        return cls(LINE, 0.0, zc=float(zc), theta=float(theta))

    @classmethod
    def shunt_stub(cls, zc: float, theta: float, termination: str) -> "Element":
        e = cls(SHUNT, 0.0, zc=float(zc), theta=float(theta), stub=termination)
        e.value = float(np.imag(1.0 / e.z_component(None, 1.0))) if theta else 0.0
        return e

    @classmethod
    def series_stub(cls, zc: float, theta: float, termination: str) -> "Element":
        e = cls(SERIES, 0.0, zc=float(zc), theta=float(theta), stub=termination)
        with np.errstate(divide="ignore"):
            e.value = float(np.imag(e.z_component(None, 1.0))) if theta else 0.0
        return e

    @classmethod
    def transformer(cls, n: float) -> "Element":
        """Ideal transformer, turns ratio n = N_source : N_load (n : 1).  Seen from
        the source side an impedance Z becomes n²·Z."""
        return cls(TRANSFORMER, float(n))

    @classmethod
    def sparam_block(cls, block, flip: bool = False) -> "Element":
        """Two-port from measured or simulated S-parameters (touchstone.TwoPort).
        Port 1 faces the source unless ``flip``.  Never tuned or optimised."""
        return cls(SPARAM, 0.0, sblock=block, flip=bool(flip), fixed=True)

    # -- identification -----------------------------------------------------------
    @property
    def is_distributed(self) -> bool:
        return self.theta is not None

    @property
    def is_special(self) -> bool:
        """Ideal transformer or S-parameter block: neither an L/C nor a line."""
        return self.kind in SPECIAL_KINDS

    @property
    def is_lc(self) -> bool:
        """A lumped inductor or capacitor (takes part values and Q)."""
        return not self.is_distributed and not self.is_special and self.kind != XFMR

    @property
    def is_inductor(self) -> bool:
        if self.is_distributed or self.is_special:
            return False
        return (self.value > 0) if self.kind == SERIES else (self.value < 0)

    @property
    def component_type(self) -> str:
        if self.kind == TRANSFORMER:
            return "T"
        if self.kind == SPARAM:
            return "SP"
        if self.is_distributed:
            return "TL" if self.kind == LINE else ("OS" if self.stub == OPEN else "SS")
        return "L" if self.is_inductor else "C"

    @property
    def position(self) -> str:
        """Human-readable placement, e.g. 'series', 'shunt', 'line', 'open stub'."""
        if self.kind == LINE:
            return "line"
        if self.kind == TRANSFORMER:
            return "transformer"
        if self.kind == SPARAM:
            return "2-port"
        if self.stub:
            return f"{self.stub} stub" if self.kind == SHUNT else f"series {self.stub} stub"
        return self.kind

    def ideal_value(self, f0: float) -> float:
        """Exact L (H) or C (F) for the ideal design; θ (rad) if distributed;
        the turns ratio n for a transformer (0 for an S-parameter block)."""
        if self.is_special:
            return float(self.value)
        if self.is_distributed:
            return self.theta
        w = 2 * math.pi * f0
        v = self.value
        if self.kind == SERIES:
            return v / w if v > 0 else -1.0 / (w * v)
        return -1.0 / (w * v) if v < 0 else v / w

    def component_value(self, f0: float) -> float:
        """L (H) or C (F) actually used; θ at f0 (rad) if distributed."""
        if self.is_special:
            return float(self.value)
        if self.is_distributed:
            return self.theta
        return self.part_value if self.part_value is not None else self.ideal_value(f0)

    def _dist_str(self, theta: float) -> str:
        return f"{self.zc:.4g} Ω {math.degrees(theta):.4g}°"

    def _special_str(self) -> str:
        if self.kind == TRANSFORMER:
            return f"{self.value:.4g} : 1"
        name = getattr(self.sblock, "name", "") or "S-parameters"
        return name + (" (flipped)" if self.flip else "")

    def component_str(self, f0: float) -> str:
        if self.is_special:
            return self._special_str()
        if self.is_distributed:
            return self._dist_str(self.theta)
        unit = "H" if self.is_inductor else "F"
        return eng(self.component_value(f0), unit)

    def ideal_str(self, f0: float) -> str:
        if self.is_special:
            return self._special_str()
        if self.is_distributed:
            return self._dist_str(self.theta)
        return eng(self.ideal_value(f0), "H" if self.is_inductor else "F")

    def reactance_str(self) -> str:
        if self.kind == TRANSFORMER:
            return f"Z ratio n² = {self.value ** 2:.4g}"
        if self.kind == SPARAM:
            b = self.sblock
            return (f"port {'2' if self.flip else '1'} toward the source, "
                    f"{eng(b.f_min, 'Hz')}–{eng(b.f_max, 'Hz')}, Z₀ = {b.z_ref:g} Ω")
        if self.is_distributed:
            return f"θ = {math.degrees(self.theta):.4g}° = {self.theta / (2 * math.pi):.4f} λ"
        if self.kind == SERIES:
            return f"X = {self.value:+.4g} Ω"
        return f"B = {self.value * 1e3:+.4g} mS"

    def with_part(self, part_value: Optional[float], qu: Optional[float]) -> "Element":
        if self.is_distributed or self.is_special:   # no part values
            return replace(self)
        return replace(self, part_value=part_value, qu=qu)

    # -- generic tuning interface (used by the tuner and the optimiser) -------
    def tune_value(self, f0: float) -> float:
        return self.component_value(f0)

    def with_tune(self, v: float) -> "Element":
        if self.is_special:
            return replace(self, value=float(v))
        if self.is_distributed:
            return replace(self, theta=float(v))
        return replace(self, part_value=float(v))

    def tune_str(self, v: float) -> str:
        if self.kind == TRANSFORMER:
            return f"{v:.4g} : 1"
        if self.is_distributed:
            return f"{math.degrees(v):.2f}°"
        return eng(v, "H" if self.is_inductor else "F")

    # -- frequency behaviour --------------------------------------------------
    def theta_at(self, f, f0: float):
        f = np.asarray(f0 if f is None else f, dtype=float)
        return self.theta * f / f0

    def z_component(self, f, f0: float):
        """Complex impedance of a lumped part (incl. ESR) or of a stub, at f."""
        if self.stub is not None:
            if self.sub is not None:                       # lossy, dispersive stub
                zcf, gl = self._physical(f, f0)
                with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                    return zcf / np.tanh(gl) if self.stub == OPEN else zcf * np.tanh(gl)
            t = np.tan(self.theta_at(f, f0))
            with np.errstate(divide="ignore", invalid="ignore"):
                return (-1j * self.zc / t) if self.stub == OPEN else (1j * self.zc * t)
        f = np.asarray(f0 if f is None else f, dtype=float)
        w = 2 * math.pi * f
        v = self.component_value(f0)
        if self.is_inductor:
            x = w * v
            z = 1j * x
        else:
            x = 1.0 / (w * v)
            z = -1j * x
        if self.qu:
            z = z + x / self.qu
        return z

    def geometry(self, f0: float):
        """(width, length) in metres when a substrate is attached, else None.
        Width gives Zc(f0) = zc exactly; length gives β(f0)·ℓ = θ."""
        if self.sub is None or not self.is_distributed:
            return None
        if self.phys is not None:        # as drawn (Monte Carlo: a perturbed board, fixed artwork)
            w, length = self.phys
        else:
            w, length = self.sub.geometry(self.zc, self.theta, f0)
        return w, length + (self.dlen or 0.0)

    def _physical(self, f, f0, scale=1.0):
        """(Zc(f), γ(f)·ℓ·scale) for a line/stub on its substrate."""
        w, length = self.geometry(f0)
        ff = np.asarray(f0 if f is None else f, dtype=float)
        return self.sub.zc(w, ff), self.sub.gamma(w, ff) * length * scale

    def _line_abcd(self, f, f0, scale=1.0):
        if self.sub is not None:
            zcf, gl = self._physical(f, f0, scale)
            ch, sh = np.cosh(gl), np.sinh(gl)
            return ch + 0j, zcf * sh, sh / zcf, ch + 0j
        th = self.theta_at(f, f0) * scale
        c, s = np.cos(th), np.sin(th)
        return c + 0j, 1j * self.zc * s, 1j * s / self.zc, c + 0j

    def apply(self, z, f=None, f0: Optional[float] = None, scale=1.0):
        """Impedance seen after adding this element in front of impedance z.

        ``scale`` (0..1) shrinks the element toward 'absent' (zero series
        impedance / zero shunt admittance / zero line length); used to draw
        Smith chart paths."""
        z = np.asarray(z, dtype=complex)
        if self.kind == XFMR:
            return z * self._xfmr_factor(f, f0)
        if self.kind == TRANSFORMER:     # the path grows n² geometrically from 1
            return z * np.float64(self.value) ** (2 * np.asarray(scale, dtype=float))
        if self.kind == SPARAM:
            a, b, c, d = self.abcd(f, f0)
            with np.errstate(divide="ignore", invalid="ignore"):
                zf = (a * z + b) / (c * z + d)
            sc = np.asarray(scale, dtype=float)
            if np.all(sc == 1.0):
                return zf
            # chart path: a straight step in Γ (the block has no "partial" value)
            r = self.sblock.z_ref
            with np.errstate(divide="ignore", invalid="ignore"):
                g0, g1 = (z - r) / (z + r), (zf - r) / (zf + r)
                g = g0 + (g1 - g0) * sc
                return r * (1 + g) / (1 - g)
        with np.errstate(divide="ignore", invalid="ignore"):
            if self.kind == LINE:
                a, b, c, d = self._line_abcd(f, f0, scale)
                return (a * z + b) / (c * z + d)
            zc = self.z_component(f, f0)
            if self.kind == SERIES:
                return z + scale * zc
            return 1.0 / (1.0 / z + scale / zc)

    def value_for_node(self, z_prev: complex, z_target: complex, f0: float) -> Optional[float]:
        """Tune value (L/C in H/F, or θ in rad) that moves the node after this
        element as close as possible to ``z_target``, given the impedance
        ``z_prev`` it is connected to.  Uses the lossless relations; the part
        keeps its type (an L stays an L, a stub keeps its termination).
        Used for dragging network nodes on the Smith chart."""
        w = 2 * math.pi * f0
        zp, zt = complex(z_prev), complex(z_target)
        if self.kind == SPARAM:
            return None
        if self.kind == TRANSFORMER:     # best real n²: least squares along z ↦ n²·z
            if abs(zp) < 1e-12:
                return None
            n2 = (zt * zp.conjugate()).real / abs(zp) ** 2
            return math.sqrt(max(n2, 1e-6))
        if self.kind == LINE:
            gp, gt = (zp - self.zc) / (zp + self.zc), (zt - self.zc) / (zt + self.zc)
            th = ((cmath.phase(gp) - cmath.phase(gt)) / 2) % math.pi
            return max(th, 1e-3)
        if self.kind == SERIES:
            x = (zt - zp).imag
            if self.stub:
                return stub_length_for(x, self.zc, self.stub, SERIES)
            sign = 1 if self.is_inductor else -1
            x = sign * max(sign * x, 1e-6 * max(abs(self.value), 1.0))
            return x / w if sign > 0 else -1 / (w * x)
        if abs(zt) < 1e-12:
            return None
        b = (1 / zt - 1 / zp).imag
        if self.stub:
            return stub_length_for(b, self.zc, self.stub, SHUNT)
        sign = -1 if self.is_inductor else 1        # shunt L has B < 0
        b = sign * max(sign * b, 1e-9 * max(abs(self.value), 1e-3))
        return -1 / (w * b) if sign < 0 else b / w

    def _xfmr_factor(self, f, f0):
        """Impedance multiplier of the ideal transformer at f."""
        coeff, invert = self.xfmr
        ff = np.asarray(f0 if f is None else f, dtype=float)
        n2 = np.maximum(1 - coeff * ff ** 2, 0.05)
        return 1 / n2 if invert else n2

    def abcd(self, f, f0: float):
        if self.kind == TRANSFORMER:
            ff = np.asarray(f0 if f is None else f, dtype=float)
            n = np.full(ff.shape, self.value, dtype=complex)
            return n, 0 * n, 0 * n, 1 / n
        if self.kind == SPARAM:
            ff = np.asarray(f0 if f is None else f, dtype=float)
            return self.sblock.abcd(ff, self.flip)
        if self.kind == XFMR:
            k = np.sqrt(self._xfmr_factor(f, f0)) + 0j
            return k, 0 * k, 0 * k, 1 / k
        if self.kind == LINE:
            a, b, c, d = self._line_abcd(f if f is not None else f0, f0)
            return a, b, c, d
        zc = self.z_component(f, f0)
        one, zero = np.ones_like(zc), np.zeros_like(zc)
        if self.kind == SERIES:
            return one, zc, zero, one
        with np.errstate(divide="ignore"):
            return one, zero, 1.0 / zc, one


# ---------------------------------------------------------------------------
# Network
# ---------------------------------------------------------------------------
@dataclass
class MatchNetwork:
    topology: str
    elements: List[Element]
    f0: float
    zs: complex
    zl: complex                        # load impedance at f0
    q: Optional[float] = None          # design Q (Pi / T) or L-section Q
    r_virtual: Optional[float] = None  # intermediate resistance (Pi / T)
    label: str = ""
    notes: List[str] = field(default_factory=list)
    load: Optional[Callable] = None    # optional ZL(f) model (e.g. Touchstone data)
    source: Optional[Callable] = None  # optional ZS(f) model; zs stays the value at f0
    ideal: Optional["MatchNetwork"] = None  # set on realised (snapped / lossy) copies
    band: Optional[object] = None      # optimiser BandSpec, when band-optimised
    disc: Optional[str] = None         # microstrip discontinuities: None/"model"/"compensate"
    comp: Optional[dict] = None        # ESR compensation result (see parts.compensate_esr)

    def sim_elements(self) -> List[Element]:
        """Elements used for simulation (discontinuity models inserted)."""
        if self.disc in ("model", "compensate") and any(e.sub is not None for e in self.elements):
            return expand(self.elements, self.f0, self.disc)
        return self.elements

    def node_q(self) -> float:
        """Largest |X/R| over the internal nodes (a loaded-Q estimate)."""
        mid = self.intermediate_impedances()[1:-1]
        return max((abs(z.imag / z.real) for z in mid if z.real), default=0.0)

    @property
    def elements_source_to_load(self) -> List[Element]:
        return list(reversed(self.elements))

    @property
    def is_realised(self) -> bool:
        return any(e.part_value is not None or e.qu or e.sub is not None for e in self.elements)

    @property
    def response_type(self) -> str:
        """Low-pass / high-pass / mixed classification of the network."""
        if any(e.is_special for e in self.elements):
            return "Custom"
        if any(e.is_distributed for e in self.elements):
            return "Distributed" if all(e.is_distributed for e in self.elements) else "Hybrid"
        series = [e for e in self.elements if e.kind == SERIES]
        shunt = [e for e in self.elements if e.kind == SHUNT]
        if all(e.is_inductor for e in series) and all(not e.is_inductor for e in shunt):
            return "Low-pass"
        if all(not e.is_inductor for e in series) and all(e.is_inductor for e in shunt):
            return "High-pass"
        return "Band-pass"

    def zl_at(self, f=None):
        """Load impedance at f (uses the load model when one is attached)."""
        if f is None:
            return complex(self.zl)
        if self.load is not None:
            return np.asarray(self.load(f), dtype=complex)
        return np.broadcast_to(np.asarray(self.zl, dtype=complex), np.shape(f)).astype(complex)

    def zs_at(self, f=None):
        """Source impedance at f (uses the source model when one is attached).
        Designs match ZS*(f0); the response and band metrics use ZS(f)."""
        if f is None:
            return complex(self.zs)
        if self.source is not None:
            return np.asarray(self.source(f), dtype=complex)
        return np.broadcast_to(np.asarray(self.zs, dtype=complex), np.shape(f)).astype(complex)

    def zin(self, f=None):
        """Input impedance (seen by the source) at f0 or at frequency/ies f."""
        z = np.asarray(self.zl_at(f), dtype=complex)
        for e in self.sim_elements():
            z = e.apply(z, f, self.f0)
        return z.item() if np.ndim(z) == 0 else z

    def gamma(self, f=None):
        """Power-wave reflection coefficient at the source port."""
        return power_wave_gamma(self.zin(f), self.zs_at(f))

    def transducer_gain(self, f=None):
        """P_load / P_available from the source (≤ 1).  Includes both mismatch
        and dissipation in lossy components."""
        ff = self.f0 if f is None else f
        zl = self.zl_at(f)
        a = b = c = d = None
        for e in reversed(self.sim_elements()):
            ea, eb, ec, ed = e.abcd(ff, self.f0)
            if a is None:
                a, b, c, d = ea, eb, ec, ed
            else:
                a, b, c, d = a * ea + b * ec, a * eb + b * ed, c * ea + d * ec, c * eb + d * ed
        if a is None:
            a, b, c, d = 1.0, 0.0, 0.0, 1.0
        zs = self.zs_at(f)
        den = a * zl + b + zs * (c * zl + d)
        gt = 4 * np.real(zs) * np.real(zl) / np.abs(den) ** 2
        return gt.item() if np.ndim(gt) == 0 else gt

    def losses_db(self, f=None) -> Dict[str, object]:
        """Mismatch, dissipative and total (transducer) loss in dB."""
        g2 = np.abs(self.gamma(f)) ** 2
        gt = self.transducer_gain(f)
        with np.errstate(divide="ignore", invalid="ignore"):
            total = -10 * np.log10(gt)
            mismatch = -10 * np.log10(np.maximum(1 - g2, 1e-15))
        # clamp floating-point noise: all three are physically ≥ 0
        total = np.maximum(total, 0.0)
        mismatch = np.maximum(mismatch, 0.0)
        return {"total": total, "mismatch": mismatch,
                "dissipative": np.maximum(total - mismatch, 0.0)}

    def path(self, n: int = 80) -> List[np.ndarray]:
        """Impedance trajectory for each element, for plotting on the chart.

        Returns one complex array per element, growing that element from
        'absent' to its final value (including any loss), starting at the
        impedance it is connected to."""
        out = []
        z = complex(self.zl)
        t = np.linspace(0.0, 1.0, n)
        for e in self.elements:
            pts = e.apply(np.full(n, z, dtype=complex), None, self.f0, scale=t)
            out.append(pts)
            z = complex(pts[-1])
        return out

    def intermediate_impedances(self) -> List[complex]:
        """Impedance at each node, starting with ZL and ending with Zin."""
        zs = [complex(self.zl)]
        for e in self.elements:
            zs.append(complex(e.apply(zs[-1], None, self.f0)))
        return zs

    def display_items(self):
        """Elements source → load, with consecutive grouped elements (e.g. a
        tapered line's segments) collapsed into one (label, [elements]) item."""
        items = []
        for e in self.elements_source_to_load:
            if e.group and items and items[-1][0] == e.group:
                items[-1][1].append(e)
            else:
                items.append((e.group, [e]))
        return items

    def summary(self) -> str:
        parts = []
        for group, els in self.display_items():
            if group:
                zs = [e.zc for e in els]
                th = math.degrees(sum(e.theta for e in els))
                parts.append(f"{group} {zs[0]:.4g}→{zs[-1]:.4g} Ω {th:.4g}° ({len(els)} seg)")
            else:
                e = els[0]
                parts.append(f"{e.position} {e.component_type if e.is_lc else ''} "
                             f"{e.component_str(self.f0)}".replace("  ", " "))
        return "  →  ".join(parts) if parts else "(direct connection)"

    def bandwidth(self, rl_db: float = 10.0, span: float = 4.0, n: int = 4001
                  ) -> Optional[Tuple[float, float]]:
        """Frequency band (f_lo, f_hi) around f0 where return loss ≥ rl_db."""
        f = np.geomspace(self.f0 / span, self.f0 * span, n)
        g = np.abs(self.gamma(f))
        ok = g <= 10 ** (-rl_db / 20)
        i0 = int(np.argmin(np.abs(f - self.f0)))
        if not ok[i0]:
            return None
        lo = i0
        while lo > 0 and ok[lo - 1]:
            lo -= 1
        hi = i0
        while hi < n - 1 and ok[hi + 1]:
            hi += 1
        return float(f[lo]), float(f[hi])

# ---------------------------------------------------------------------------
# Building blocks: two-element L sections between an arbitrary load and target
# ---------------------------------------------------------------------------
def _l_shunt_then_series(zl: complex, zt: complex) -> List[List[Element]]:
    """Shunt element across the load, then series element: Zin = zt.

    Feasible when Re(1/zl) <= 1/Re(zt), i.e. the parallel-equivalent
    resistance of the load is at least Re(zt)."""
    yl = 1 / zl
    g, bl = yl.real, yl.imag
    rt, xt = zt.real, zt.imag
    d = g / rt - g * g
    if d < -1e-12 * max(1.0, g / rt):
        return []
    root = math.sqrt(max(d, 0.0))
    sols = []
    for b_tot in sorted({root, -root}, reverse=True):
        b = b_tot - bl
        z1 = 1 / complex(g, b_tot)
        x = xt - z1.imag
        sols.append([Element(SHUNT, b), Element(SERIES, x)])
    return sols


def _l_series_then_shunt(zl: complex, zt: complex) -> List[List[Element]]:
    """Series element at the load, then shunt element: Zin = zt.

    Feasible when Re(zl) <= parallel-equivalent resistance of zt."""
    yt = 1 / zt
    gt, bt = yt.real, yt.imag
    rl, xl = zl.real, zl.imag
    d = rl / gt - rl * rl
    if d < -1e-12 * max(1.0, rl / gt):
        return []
    root = math.sqrt(max(d, 0.0))
    sols = []
    for x_tot in sorted({root, -root}, reverse=True):
        x = x_tot - xl
        y1 = 1 / complex(rl, x_tot)
        b = bt - y1.imag
        sols.append([Element(SERIES, x), Element(SHUNT, b)])
    return sols


def _clean(elements: List[Element], ref_z: float) -> List[Element]:
    """Drop negligible elements and merge adjacent elements of the same kind."""
    out: List[Element] = []
    for e in elements:
        if e.is_distributed:
            # zero-length line or stub adds nothing (a short stub of zero length
            # would be a short circuit and is never generated)
            nothing = ((e.kind == LINE) or (e.kind == SHUNT and e.stub == OPEN)
                       or (e.kind == SERIES and e.stub == SHORT))
            if abs(math.sin(e.theta)) < 1e-9 and nothing:
                if e.kind == LINE and abs(math.cos(e.theta) - 1) > 1e-9:
                    out.append(e)   # half-wave line: keep (it is not "nothing" over frequency)
                continue
            out.append(e)
            continue
        tiny = abs(e.value) < 1e-9 * ref_z if e.kind == SERIES else abs(e.value) < 1e-9 / ref_z
        if tiny:
            continue
        if out and out[-1].kind == e.kind and not out[-1].is_distributed:
            out[-1] = Element(e.kind, out[-1].value + e.value)
            last = out[-1]
            if (abs(last.value) < 1e-9 * ref_z) if last.kind == SERIES else (abs(last.value) < 1e-9 / ref_z):
                out.pop()
        else:
            out.append(e)
    return out


def stub_length_for(v: float, zc: float, termination: str, kind: str) -> float:
    """Electrical length θ ∈ (0, π) of a lossless stub giving susceptance
    ``v`` (shunt) or reactance ``v`` (series) at f0."""
    if kind == SHUNT:
        if termination == OPEN:                    # Y = j·tanθ / Zc
            return math.atan(v * zc) % math.pi
        if abs(v) < 1e-15:                         # Y = −j·cotθ / Zc
            return math.pi / 2
        return math.atan(-1.0 / (v * zc)) % math.pi
    if termination == SHORT:                       # Z = j·Zc·tanθ
        return math.atan(v / zc) % math.pi
    if abs(v) < 1e-15:                             # Z = −j·Zc·cotθ
        return math.pi / 2
    return math.atan(-zc / v) % math.pi


def attach_substrate(net: "MatchNetwork", sub) -> "MatchNetwork":
    """Copy of ``net`` whose lines and stubs are realised on substrate ``sub``
    (None returns ideal TEM lines)."""
    els = [replace(e, sub=sub) if e.is_distributed else e for e in net.elements]
    return replace(net, elements=els)


def _parallel_r(z: complex) -> float:
    """Parallel-equivalent resistance 1/Re(1/z)."""
    return 1.0 / (1 / z).real


def _validate(zs: complex, zl: complex, f0: float) -> None:
    if f0 <= 0:
        raise MatchingError("Frequency must be positive.")
    if zs.real <= 0:
        raise MatchingError("Source resistance must be > 0.")
    if zl.real <= 0:
        raise MatchingError("Load resistance must be > 0 (a lossless load cannot be matched).")


def _dedupe(nets: List[MatchNetwork]) -> List[MatchNetwork]:
    seen, out = set(), []
    for n in nets:
        key = tuple((e.kind, round(e.value, 9)) for e in n.elements)
        if key not in seen:
            seen.add(key)
            out.append(n)
    return out


def _finish_lumped(nets: List[MatchNetwork]) -> List[MatchNetwork]:
    nets = _dedupe(nets)
    for i, n in enumerate(nets, 1):
        n.label = f"{n.topology} #{i}"
    return nets


# ---------------------------------------------------------------------------
# Public design functions
# ---------------------------------------------------------------------------
def min_q(zs: complex, zl: complex, topology: str) -> float:
    """Minimum loaded Q achievable with Pi or T for these terminations."""
    if topology == "Pi":
        a, b = _parallel_r(zs), _parallel_r(zl)
    else:
        a, b = zs.real, zl.real
    hi, lo = max(a, b), min(a, b)
    return math.sqrt(max(hi / lo - 1.0, 0.0))


def design_l(zs: complex, zl: complex, f0: float) -> List[MatchNetwork]:
    """All (up to four) two-element L-network solutions."""
    zs, zl = complex(zs), complex(zl)
    _validate(zs, zl, f0)
    zt = zs.conjugate()
    ref = abs(zs.real)
    nets = []
    for els in _l_shunt_then_series(zl, zt) + _l_series_then_shunt(zl, zt):
        els = _clean(els, ref)
        n = MatchNetwork("L", els, f0, zs, zl)
        # node Q of an L section: |X/R| at the intermediate node
        mid = n.intermediate_impedances()
        n.q = max(abs(z.imag / z.real) for z in mid[1:-1]) if len(mid) > 2 else 0.0
        nets.append(n)
    if not nets:
        raise MatchingError("No L-network solution found.")
    return _finish_lumped(nets)


def design_pi(zs: complex, zl: complex, f0: float, q: float) -> List[MatchNetwork]:
    """Pi network (shunt – series – shunt) with loaded Q = q.

    The network is two back-to-back L sections through a virtual resistance
    Rv = max(Rp_s, Rp_l) / (1 + Q²), which must lie below both terminations'
    parallel-equivalent resistances."""
    zs, zl = complex(zs), complex(zl)
    _validate(zs, zl, f0)
    qmin = min_q(zs, zl, "Pi")
    if q < qmin - 1e-9:
        raise MatchingError(f"Q must be ≥ {qmin:.3f} for a Pi network with these impedances.")
    rmax = max(_parallel_r(zs), _parallel_r(zl))
    rv = rmax / (1 + q * q)
    nets = []
    for load_side in _l_shunt_then_series(zl, complex(rv, 0)):
        for src_side in _l_series_then_shunt(complex(rv, 0), zs.conjugate()):
            b3, xa = load_side
            xb, b1 = src_side
            els = [b3, Element(SERIES, xa.value + xb.value), b1]
            n = MatchNetwork("Pi", _clean(els, zs.real), f0, zs, zl, q=q, r_virtual=rv)
            nets.append(n)
    if not nets:
        raise MatchingError("No Pi-network solution found.")
    return _finish_lumped(nets)


def design_t(zs: complex, zl: complex, f0: float, q: float) -> List[MatchNetwork]:
    """T network (series – shunt – series) with loaded Q = q.

    Uses a virtual resistance Rv = min(Rs, Rl) * (1 + Q²), which must lie
    above both terminations' series resistances."""
    zs, zl = complex(zs), complex(zl)
    _validate(zs, zl, f0)
    qmin = min_q(zs, zl, "T")
    if q < qmin - 1e-9:
        raise MatchingError(f"Q must be ≥ {qmin:.3f} for a T network with these impedances.")
    rv = min(zs.real, zl.real) * (1 + q * q)
    nets = []
    for load_side in _l_series_then_shunt(zl, complex(rv, 0)):
        for src_side in _l_shunt_then_series(complex(rv, 0), zs.conjugate()):
            x3, ba = load_side
            bb, x1 = src_side
            els = [x3, Element(SHUNT, ba.value + bb.value), x1]
            n = MatchNetwork("T", _clean(els, zs.real), f0, zs, zl, q=q, r_virtual=rv)
            nets.append(n)
    if not nets:
        raise MatchingError("No T-network solution found.")
    return _finish_lumped(nets)


def design(topology: str, zs: complex, zl: complex, f0: float,
           q: Optional[float] = None, **opts) -> List[MatchNetwork]:
    """Dispatch to the requested topology.

    * L: q ignored.  Pi / T: q defaults to 1.5 × the minimum Q.
    * Multi-L: opts n_sections, orientation ('Low-pass' | 'High-pass' | 'both').
    * Stub: opts zc_line, zc_stub, stub_type ('open' | 'short' | 'both').
    * QWT: opts n_sections, taper ('Binomial' | 'Chebyshev'), frac_bw, zc_line.
    Unknown option keys are ignored, so callers can pass one options dict."""
    if topology == "L":
        return design_l(zs, zl, f0)
    if topology in ("Multi-L", "Stub", "QWT", "Series stub", "Double stub", "Taper"):
        if topology == "Multi-L":
            return design_multi_l(zs, zl, f0, opts.get("n_sections", 2),
                                     opts.get("orientation", "both"))
        if topology == "Stub":
            return design_stub(zs, zl, f0, opts.get("zc_line", 50.0), opts.get("zc_stub"),
                                  opts.get("stub_type", "both"))
        if topology == "QWT":
            return design_qwt(zs, zl, f0, opts.get("n_sections", 1), opts.get("taper", "Binomial"),
                                 opts.get("frac_bw", 0.5), opts.get("zc_line", 50.0))
        if topology == "Series stub":
            return design_series_stub(zs, zl, f0, opts.get("zc_line", 50.0), opts.get("zc_stub"),
                                         opts.get("stub_type", "both"))
        if topology == "Double stub":
            return design_double_stub(zs, zl, f0, opts.get("zc_line", 50.0), opts.get("zc_stub"),
                                         opts.get("stub_type", "both"),
                                         opts.get("spacing", math.pi / 4), opts.get("d0", 0.0))
        return design_taper(zs, zl, f0, opts.get("n_seg", 24), opts.get("taper_rl", 25.0),
                               opts.get("f_low_ratio", 0.6), opts.get("zc_line", 50.0))
    if topology not in ("Pi", "T"):
        raise MatchingError(f"Unknown topology {topology!r}")
    if q is None:
        q = max(1.5 * min_q(complex(zs), complex(zl), topology), 1.0)
    fn = design_pi if topology == "Pi" else design_t
    return fn(zs, zl, f0, q)


# ============================================================================
# microstrip.py
# ============================================================================
# Microstrip line model: analysis, dispersion, loss and synthesis.
#
# References
# ----------
# * E. Hammerstad, Ø. Jensen, "Accurate models for microstrip computer-aided
#   design", IEEE MTT-S 1980: static Zc and εeff, with thickness correction.
# * M. Kirschning, R. H. Jansen, "Accurate model for effective dielectric
#   constant of microstrip with validity up to millimetre-wave frequencies",
#   Electronics Letters 1982: dispersion of εeff(f).
# * Zc(f) from the power–current definition, as used by Bianco et al.:
#   Zc(f) = Zc0 · sqrt(εeff0/εeff(f)) · (εeff(f) − 1)/(εeff0 − 1).
# * Conductor loss: Rs/(Zc·w), times the Hammerstad roughness factor.  This is
#   the wide-strip approximation, so it underestimates loss for very narrow
#   strips.
# * Dielectric loss: k0·εr(εeff − 1)·tanδ / (2·sqrt(εeff)·(εr − 1)).
# * Open-end extension: Hammerstad's Δl formula.
#
# All lengths are in metres, frequencies in Hz.  The functions accept arrays
# for f.

@dataclass(frozen=True)
class Substrate(LineModel):
    """Microstrip on a dielectric substrate (name kept for compatibility)."""
    er: float = 4.4            # relative permittivity
    h: float = 1.6e-3          # dielectric height, m
    t: float = 35e-6           # conductor thickness, m (0 = infinitely thin)
    tand: float = 0.02         # loss tangent
    sigma: float = 5.8e7       # conductor conductivity, S/m (copper)
    rough: float = 0.0         # RMS surface roughness, m
    name: str = "FR-4 1.6 mm"

    kind = "microstrip"
    label = "Microstrip"
    dim_name = "w"
    planar = True
    series_stub_ok = False

    def _w_bounds(self):
        return self.h * 1e-3, self.h * 60

    def describe(self):
        return f"Microstrip εr {self.er:g}, h {self.h * 1e3:g} mm, t {self.t * 1e6:g} µm"

    # ------------------------------------------------------------- statics
    def _z01(self, u):
        fu = 6 + (2 * math.pi - 6) * np.exp(-(30.666 / u) ** 0.7528)
        return ETA0 / (2 * math.pi) * np.log(fu / u + np.sqrt(1 + (2 / u) ** 2))

    def _eeff_thin(self, u):
        er = self.er
        a = (1 + np.log((u ** 4 + (u / 52) ** 2) / (u ** 4 + 0.432)) / 49
             + np.log(1 + (u / 18.1) ** 3) / 18.7)
        b = 0.564 * ((er - 0.9) / (er + 3)) ** 0.053
        return (er + 1) / 2 + (er - 1) / 2 * (1 + 10 / u) ** (-a * b)

    def static(self, w) -> Tuple[np.ndarray, np.ndarray]:
        """Quasi-static (Zc0, εeff0) including the strip-thickness correction."""
        u = np.asarray(w, dtype=float) / self.h
        if self.t > 0:
            th = self.t / self.h
            du1 = th / math.pi * np.log(1 + 4 * math.e / (th / np.tanh(np.sqrt(6.517 * u)) ** 2))
            dur = 0.5 * (1 + 1 / math.cosh(math.sqrt(max(self.er - 1, 0)))) * du1
            u1, ur = u + du1, u + dur
            eeff = self._eeff_thin(ur) * (self._z01(u1) / self._z01(ur)) ** 2
            z0 = self._z01(ur) / np.sqrt(self._eeff_thin(ur))
        else:
            eeff = self._eeff_thin(u)
            z0 = self._z01(u) / np.sqrt(eeff)
        return z0, eeff

    # ------------------------------------------------------------- dispersion
    def eeff(self, w, f):
        """Frequency-dependent effective permittivity (Kirschning–Jansen)."""
        _, e0 = self.static(w)
        u = float(w) / self.h
        fn = np.asarray(f, dtype=float) * 1e-9 * self.h * 1e3          # GHz·mm
        er = self.er
        p1 = (0.27488 + (0.6315 + 0.525 / (1 + 0.0157 * fn) ** 20) * u
              - 0.065683 * math.exp(-8.7513 * u))
        p2 = 0.33622 * (1 - math.exp(-0.03442 * er))
        p3 = 0.0363 * math.exp(-4.6 * u) * (1 - np.exp(-(fn / 38.7) ** 4.97))
        p4 = 1 + 2.751 * (1 - math.exp(-(er / 15.916) ** 8))
        p = p1 * p2 * ((0.1844 + p3 * p4) * fn) ** 1.5763
        return er - (er - e0) / (1 + p)

    def zc(self, w, f):
        z0, e0 = self.static(w)
        ef = self.eeff(w, f)
        if abs(e0 - 1) < 1e-12:
            return z0 * np.ones_like(ef)
        return z0 * np.sqrt(e0 / ef) * (ef - 1) / (e0 - 1)

    # ------------------------------------------------------------- loss
    def alpha(self, w, f) -> Tuple[np.ndarray, np.ndarray]:
        """(conductor, dielectric) attenuation in Np/m."""
        f = np.asarray(f, dtype=float)
        ef = self.eeff(w, f)
        zc = self.zc(w, f)
        rs = np.sqrt(math.pi * f * MU0 / self.sigma) if self.sigma else 0 * f
        if self.rough > 0 and self.sigma:
            delta = 1 / np.sqrt(math.pi * f * MU0 * self.sigma)
            rs = rs * (1 + 2 / math.pi * np.arctan(1.4 * (self.rough / delta) ** 2))
        ac = rs / (zc * float(w))
        k0 = 2 * math.pi * f / C0
        if self.er > 1:
            ad = k0 * self.er * (ef - 1) * self.tand / (2 * np.sqrt(ef) * (self.er - 1))
        else:
            ad = 0 * f
        return ac, ad

    def open_end_dl(self, w: float, f0: float) -> float:
        """Open-end length extension Δl (Hammerstad)."""
        u = w / self.h
        ef = float(self.eeff(w, f0))
        return 0.412 * self.h * (ef + 0.3) * (u + 0.264) / ((ef - 0.258) * (u + 0.8))


MICROSTRIP_PRESETS = {
    "FR-4 1.6 mm": Substrate(),
    "FR-4 0.8 mm": Substrate(h=0.8e-3, name="FR-4 0.8 mm"),
    "Rogers RO4003C 0.508 mm": Substrate(er=3.55, h=0.508e-3, t=35e-6, tand=0.0027,
                                         name="Rogers RO4003C 0.508 mm"),
    "Rogers RO4350B 0.762 mm": Substrate(er=3.66, h=0.762e-3, t=35e-6, tand=0.0037,
                                         name="Rogers RO4350B 0.762 mm"),
    "Alumina 0.635 mm": Substrate(er=9.8, h=0.635e-3, t=5e-6, tand=0.0001,
                                  name="Alumina 0.635 mm"),
}


# ============================================================================
# lines.py
# ============================================================================
# Stripline, coplanar-waveguide and coaxial line models, plus presets.
#
# Stripline (symmetric, strip centred between ground planes spaced b)
#     Zc: H. A. Wheeler, "Transmission-line properties of a strip line between
#     parallel planes", IEEE T-MTT 1978 (finite strip thickness, about 0.5 %).
#     Conductor loss: Pozar's approximate formulas, from Wheeler's
#     incremental-inductance rule.  Pure TEM: εeff = εr, no dispersion.
#     Open end: Δl = b·ln2/π (Altschuler and Oliner).
#
# CPW (coplanar waveguide on a substrate of finite height h, no backing
# conductor, fixed slot width s; the free dimension is the centre width w)
#     Zc and εeff by conformal mapping (Simons, Ghione):
#         k0 = w/(w+2s),  k1 = sinh(πw/4h)/sinh(π(w+2s)/4h),
#         εeff0 = 1 + (εr−1)/2 · [K(k1)/K(k1′)]/[K(k0)/K(k0′)],
#         Zc = 30π/√εeff · K(k0′)/K(k0).
#     Dispersion: Frankel et al. (1991).
#     Conductor loss: Gupta, Garg and Bahl (Owyang–Wu) formula.
#     Open end: Δl ≈ (w + 2s)/4 (rule of thumb).
#     Series stubs ARE realisable in CPW.
#
# Coax (inner diameter d, fixed outer diameter D)
#     Zc = η0/(2π√εr)·ln(D/d).  αc = Rs(1/d + 1/D)/(2π·Zc)·2 (both conductors).
#     Closed-form synthesis.  Series stubs are realisable (as a coaxial tee).

def _k_ratio(k):
    """K(k)/K(k′) for modulus k (scipy's ellipk takes m = k²)."""
    k = np.asarray(k, dtype=float)
    return ellipk(k ** 2) / ellipk(1 - k ** 2)


# ---------------------------------------------------------------- stripline
@dataclass(frozen=True)
class Stripline(LineModel):
    er: float = 4.4
    b: float = 1.6e-3           # ground-plane spacing, m
    t: float = 17.5e-6          # strip thickness, m
    tand: float = 0.02
    sigma: float = 5.8e7
    name: str = "FR-4 stripline, b = 1.6 mm"

    kind = "stripline"
    label = "Stripline"
    dim_name = "w"
    planar = True
    series_stub_ok = False

    def _w_bounds(self):
        return self.b * 1e-3, self.b * 40

    def _z_static(self, w):
        w = np.asarray(w, dtype=float)
        b, t = self.b, min(self.t, 0.9 * self.b)
        x = t / b
        if x > 0:
            m = 2 / (1 + 2 * x / (3 * (1 - x)))
            dw = (x / (math.pi * (1 - x))) * (
                1 - 0.5 * np.log((x / (2 - x)) ** 2 + (0.0796 * x / (w / b + 1.1 * x)) ** m))
        else:
            dw = 0.0
        wp = w / (b - t) + dw                         # W'/(b − t)
        a = 8 / (math.pi * wp)
        return 30 / math.sqrt(self.er) * np.log(1 + 4 / (math.pi * wp) * (a + np.sqrt(a ** 2 + 6.27)))

    def static(self, w):
        return self._z_static(w), self.er + 0 * np.asarray(w, dtype=float)

    def eeff(self, w, f):
        return self.er + 0 * np.asarray(f, dtype=float)

    def zc(self, w, f):
        return self._z_static(w) + 0 * np.asarray(f, dtype=float)

    def alpha(self, w, f):
        f = np.asarray(f, dtype=float)
        w = float(w)
        b = self.b
        t = max(self.t, 1e-3 * b)
        z0 = float(self._z_static(w))
        rs = surface_resistance(f, self.sigma)
        if math.sqrt(self.er) * z0 < 120:
            a_ = 1 + 2 * w / (b - t) + (1 / math.pi) * (b + t) / (b - t) * math.log((2 * b - t) / t)
            ac = 2.7e-3 * rs * self.er * z0 * a_ / (30 * math.pi * (b - t))
        else:
            b_ = 1 + b / (0.5 * w + 0.7 * t) * (0.5 + 0.414 * t / w + math.log(4 * math.pi * w / t) / (2 * math.pi))
            ac = 0.16 * rs * b_ / (z0 * b)
        ad = math.pi * f * math.sqrt(self.er) * self.tand / C0
        return ac, ad

    def open_end_dl(self, w, f0):
        return self.b * math.log(2) / math.pi

    def describe(self):
        return f"Stripline εr {self.er:g}, b {self.b * 1e3:g} mm, t {self.t * 1e6:g} µm"


# ---------------------------------------------------------------- CPW
@dataclass(frozen=True)
class CPW(LineModel):
    er: float = 3.55
    h: float = 0.508e-3         # substrate height, m
    s: float = 0.2e-3           # slot (gap) width, m
    t: float = 35e-6
    tand: float = 0.0027
    sigma: float = 5.8e7
    name: str = "RO4003C 0.508 mm CPW, s = 0.2 mm"

    kind = "cpw"
    label = "Coplanar waveguide"
    dim_name = "w"
    planar = True
    series_stub_ok = True

    def _w_bounds(self):
        return max(self.s * 1e-2, 1e-6), max(self.h * 20, self.s * 200)

    def _k(self, w):
        w = np.asarray(w, dtype=float)
        k0 = w / (w + 2 * self.s)
        k1 = np.sinh(math.pi * w / (4 * self.h)) / np.sinh(math.pi * (w + 2 * self.s) / (4 * self.h))
        return k0, k1

    def static(self, w):
        k0, k1 = self._k(w)
        e0 = 1 + (self.er - 1) / 2 * _k_ratio(k1) / _k_ratio(k0)
        z0 = 30 * math.pi / np.sqrt(e0) / _k_ratio(k0)
        return z0, e0

    def eeff(self, w, f):
        _, e0 = self.static(w)
        e0 = float(e0)
        f = np.asarray(f, dtype=float)
        if self.er <= 1:
            return e0 + 0 * f
        q = math.log(float(w) / self.h)
        u = 0.54 - 0.64 * q + 0.015 * q * q
        v = 0.43 - 0.86 * q + 0.54 * q * q
        a = math.exp(u * math.log(float(w) / self.s) + v)
        fte = C0 / (4 * self.h * math.sqrt(self.er - 1))
        with np.errstate(divide="ignore"):
            sq = math.sqrt(e0) + (math.sqrt(self.er) - math.sqrt(e0)) / (1 + a * (np.maximum(f, 1.0) / fte) ** -1.8)
        return sq ** 2

    def zc(self, w, f):
        z0, e0 = self.static(w)
        return z0 * np.sqrt(float(e0) / self.eeff(w, f))

    def alpha(self, w, f):
        f = np.asarray(f, dtype=float)
        w = float(w)
        a, b = w / 2, w / 2 + self.s
        k = a / b
        t = max(self.t, 1e-7)
        ef = self.eeff(w, f)
        rs = surface_resistance(f, self.sigma)
        kk = float(ellipk(k * k) * ellipk(1 - k * k))
        bracket = ((math.pi + math.log(4 * math.pi * a * (1 - k) / (t * (1 + k)))) / a
                   + (math.pi + math.log(4 * math.pi * b * (1 - k) / (t * (1 + k)))) / b)
        ac = rs * np.sqrt(ef) / (480 * math.pi * kk * (1 - k * k)) * bracket
        k0 = 2 * math.pi * f / C0
        ad = k0 * self.er * (ef - 1) * self.tand / (2 * np.sqrt(ef) * (self.er - 1)) if self.er > 1 else 0 * f
        return ac, ad

    def open_end_dl(self, w, f0):
        return (w + 2 * self.s) / 4

    def describe(self):
        return f"CPW εr {self.er:g}, h {self.h * 1e3:g} mm, slot {self.s * 1e3:g} mm"


# ---------------------------------------------------------------- coax
@dataclass(frozen=True)
class Coax(LineModel):
    er: float = 2.1
    D: float = 3.5e-3           # outer-conductor inner diameter, m
    tand: float = 0.0002
    sigma: float = 5.8e7
    name: str = "PTFE coax, D = 3.5 mm"

    kind = "coax"
    label = "Coax"
    dim_name = "d"
    planar = False
    series_stub_ok = True

    def _w_bounds(self):
        return self.D * 1e-4, self.D * (1 - 1e-6)

    def static(self, w):
        w = np.asarray(w, dtype=float)
        return ETA0 / (2 * math.pi * math.sqrt(self.er)) * np.log(self.D / w), self.er + 0 * w

    def eeff(self, w, f):
        return self.er + 0 * np.asarray(f, dtype=float)

    def zc(self, w, f):
        return self.static(w)[0] + 0 * np.asarray(f, dtype=float)

    def width_for_zc(self, zc, f0):                      # closed form
        d = self.D * math.exp(-2 * math.pi * math.sqrt(self.er) * zc / ETA0)
        lo, hi = self._w_bounds()
        return min(max(d, lo), hi)

    def alpha(self, w, f):
        f = np.asarray(f, dtype=float)
        rs = surface_resistance(f, self.sigma)
        z0 = float(self.static(w)[0])
        r_per_m = rs / math.pi * (1 / float(w) + 1 / self.D)
        ac = r_per_m / (2 * z0)
        ad = math.pi * f * math.sqrt(self.er) * self.tand / C0
        return ac, ad

    def describe(self):
        return f"Coax εr {self.er:g}, D {self.D * 1e3:g} mm"


# ---------------------------------------------------------------- presets
LINE_PRESETS: Dict[str, Dict[str, LineModel]] = {
    "microstrip": MICROSTRIP_PRESETS,
    "stripline": {
        "FR-4 stripline, b = 1.6 mm": Stripline(),
        "RO4350B stripline, b = 1.524 mm": Stripline(er=3.66, b=1.524e-3, t=35e-6, tand=0.0037,
                                                     name="RO4350B stripline, b = 1.524 mm"),
        "PTFE εr 2.2 stripline, b = 3.16 mm": Stripline(er=2.2, b=3.16e-3, t=0, tand=0.001,
                                                       name="PTFE εr 2.2 stripline, b = 3.16 mm"),
    },
    "cpw": {
        "RO4003C 0.508 mm CPW, s = 0.2 mm": CPW(),
        "Alumina 0.635 mm CPW, s = 0.1 mm": CPW(er=9.8, h=0.635e-3, s=0.1e-3, t=5e-6, tand=0.0001,
                                                name="Alumina 0.635 mm CPW, s = 0.1 mm"),
        "FR-4 1.6 mm CPW, s = 0.25 mm": CPW(er=4.4, h=1.6e-3, s=0.25e-3, t=35e-6, tand=0.02,
                                            name="FR-4 1.6 mm CPW, s = 0.25 mm"),
    },
    "coax": {
        "PTFE coax, D = 3.5 mm": Coax(),
        "Air coax, D = 7 mm": Coax(er=1.0006, D=7e-3, tand=0.0, name="Air coax, D = 7 mm"),
        "PE coax, D = 2.95 mm": Coax(er=2.25, D=2.95e-3, tand=0.0004, name="PE coax, D = 2.95 mm"),
    },
}

MODEL_LABELS: Dict[str, str] = {
    "ideal": "Ideal (lossless TEM)",
    "microstrip": "Microstrip (lossy, dispersive)",
    "stripline": "Stripline",
    "cpw": "Coplanar waveguide (CPW)",
    "coax": "Coax",
}


def model_dims(model: LineModel, zc: float, f0: float) -> Tuple[float, ...]:
    """Convenience: (w,) — or (d, D) for coax — for impedance zc at f0."""
    w = model.width_for_zc(zc, f0)
    return (w, model.D) if isinstance(model, Coax) else (w,)


# ============================================================================
# parts.py
# ============================================================================
# Standard (E-series) component values and network realisation.
#
# ``realise()`` turns an ideal design into one built from purchasable parts with
# finite Q.  With ``optimise=True`` it tries the standard value just below and
# just above every ideal value and keeps the combination that delivers the
# most power to the load at f0 (max transducer gain), which accounts for both
# residual mismatch and component loss.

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


# ============================================================================
# touchstone.py
# ============================================================================
# Minimal Touchstone readers: one-port (.s1p) loads and two-port (.s2p) blocks.
#
# Supports Touchstone v1 and the basic v2 keyword layout, S / Z / Y data in
# MA, DB or RI format, any frequency unit.  (v1 Z / Y data are normalised to
# the reference resistance; v2 data are not.)

_UNITS = {"HZ": 1.0, "KHZ": 1e3, "MHZ": 1e6, "GHZ": 1e9}


class TouchstoneError(ValueError):
    pass


@dataclass
class LoadModel:
    """Impedance vs frequency, interpolated in the reflection-coefficient
    domain (smoother than interpolating R and X directly).  Frequencies
    outside the data range return NaN."""
    freqs: np.ndarray     # Hz, ascending
    z: np.ndarray         # complex impedance, Ω
    z_ref: float = 50.0
    name: str = ""

    def __post_init__(self):
        order = np.argsort(self.freqs)
        self.freqs = np.asarray(self.freqs, dtype=float)[order]
        self.z = np.asarray(self.z, dtype=complex)[order]
        self._g = (self.z - self.z_ref) / (self.z + self.z_ref)

    @property
    def f_min(self) -> float:
        return float(self.freqs[0])

    @property
    def f_max(self) -> float:
        return float(self.freqs[-1])

    def in_range(self, f: float) -> bool:
        return self.f_min * (1 - 1e-12) <= f <= self.f_max * (1 + 1e-12)

    def __call__(self, f):
        f = np.asarray(f, dtype=float)
        g = (np.interp(f, self.freqs, self._g.real, left=np.nan, right=np.nan)
             + 1j * np.interp(f, self.freqs, self._g.imag, left=np.nan, right=np.nan))
        with np.errstate(invalid="ignore", divide="ignore"):
            z = self.z_ref * (1 + g) / (1 - g)
        return z.item() if z.ndim == 0 else z


def _pair_to_complex(a: float, b: float, fmt: str) -> complex:
    if fmt == "RI":
        return complex(a, b)
    mag = 10 ** (a / 20) if fmt == "DB" else a
    ang = math.radians(b)
    return complex(mag * math.cos(ang), mag * math.sin(ang))


def parse_s1p(text: str, name: str = "") -> LoadModel:
    unit, param, fmt, r_ref = "GHZ", "S", "MA", 50.0
    version2 = False
    seen_option = False
    nums = []
    for raw in text.splitlines():
        line = raw.split("!", 1)[0].strip()
        if not line:
            continue
        if line.startswith("["):
            key = line.upper()
            if key.startswith("[VERSION]") and line.split()[-1].startswith("2"):
                version2 = True
            elif key.startswith("[NUMBER OF PORTS]") and int(line.split()[-1]) != 1:
                raise TouchstoneError("Only one-port (.s1p) files are supported.")
            elif key.startswith("[END]"):
                break
            continue
        if line.startswith("#"):
            if seen_option:
                continue
            seen_option = True
            toks = line[1:].upper().split()
            i = 0
            while i < len(toks):
                t = toks[i]
                if t in _UNITS:
                    unit = t
                elif t in ("S", "Z", "Y"):
                    param = t
                elif t in ("MA", "DB", "RI"):
                    fmt = t
                elif t == "R" and i + 1 < len(toks):
                    r_ref = float(toks[i + 1])
                    i += 1
                elif t in ("G", "H"):
                    raise TouchstoneError(f"{t}-parameters are not supported for a one-port load.")
                i += 1
            continue
        try:
            nums.extend(float(t) for t in line.split())
        except ValueError as exc:
            raise TouchstoneError(f"Cannot parse data line: {raw!r}") from exc

    if len(nums) < 3 or len(nums) % 3:
        raise TouchstoneError("Expected rows of 'frequency  value1  value2' for a one-port file.")
    data = np.array(nums).reshape(-1, 3)
    freqs = data[:, 0] * _UNITS[unit]
    vals = np.array([_pair_to_complex(a, b, fmt) for a, b in data[:, 1:]])

    if param == "S":
        with np.errstate(divide="ignore", invalid="ignore"):
            z = r_ref * (1 + vals) / (1 - vals)
    elif param == "Z":
        z = vals if version2 else vals * r_ref
    else:  # Y
        y = vals if version2 else vals / r_ref
        with np.errstate(divide="ignore"):
            z = 1 / y
    if not np.all(np.isfinite(z)):
        raise TouchstoneError("File contains open/short points that cannot be used as a load.")
    if len(np.unique(freqs)) != len(freqs):
        raise TouchstoneError("Duplicate frequency points in file.")
    return LoadModel(freqs, z, r_ref, name)


def read_s1p(path: str) -> LoadModel:
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        return parse_s1p(fh.read(), name=os.path.basename(path))


def write_s1p(path: str, freqs, z, z_ref: float = 50.0, comment: str = "") -> None:
    """Write a one-port file in Hz / S / RI format."""
    z = np.asarray(z, dtype=complex)
    s = (z - z_ref) / (z + z_ref)
    with open(path, "w", encoding="utf-8") as fh:
        for c in comment.splitlines():
            fh.write(f"! {c}\n")
        fh.write(f"# HZ S RI R {z_ref:g}\n")
        for f, g in zip(freqs, s):
            fh.write(f"{f:.6e} {g.real: .9f} {g.imag: .9f}\n")


# ---------------------------------------------------------------- two-port (.s2p)
@dataclass
class TwoPort:
    """Two-port S-parameters vs frequency (Manual-mode S-parameter block).

    ``s`` has shape (n, 2, 2): s[:, 0, 0] = S11 and so on, with port 1 taken
    as the side toward the source and port 2 toward the load (``flip``
    swaps them).  S-parameters are interpolated linearly in real and
    imaginary parts; frequencies outside the data range give NaN."""
    freqs: np.ndarray     # Hz, ascending
    s: np.ndarray         # complex, (n, 2, 2)
    z_ref: float = 50.0
    name: str = ""
    path: str = ""

    def __post_init__(self):
        order = np.argsort(self.freqs)
        self.freqs = np.asarray(self.freqs, dtype=float)[order]
        self.s = np.asarray(self.s, dtype=complex)[order]

    @property
    def f_min(self) -> float:
        return float(self.freqs[0])

    @property
    def f_max(self) -> float:
        return float(self.freqs[-1])

    def in_range(self, f: float) -> bool:
        return self.f_min * (1 - 1e-12) <= f <= self.f_max * (1 + 1e-12)

    def s_at(self, f, flip: bool = False):
        """(S11, S12, S21, S22) at f (arrays), ports swapped when ``flip``."""
        f = np.asarray(f, dtype=float)

        def ip(k):
            v = self.s[:, k // 2, k % 2]
            return (np.interp(f, self.freqs, v.real, left=np.nan, right=np.nan)
                    + 1j * np.interp(f, self.freqs, v.imag, left=np.nan, right=np.nan))
        s11, s12, s21, s22 = ip(0), ip(1), ip(2), ip(3)
        if flip:
            s11, s12, s21, s22 = s22, s21, s12, s11
        return s11, s12, s21, s22

    def abcd(self, f, flip: bool = False):
        """ABCD (A, B, C, D) at f, port 1 at the input (source side)."""
        s11, s12, s21, s22 = self.s_at(f, flip)
        z0 = self.z_ref
        with np.errstate(divide="ignore", invalid="ignore"):
            d2 = 2 * s21
            a = ((1 + s11) * (1 - s22) + s12 * s21) / d2
            b = z0 * ((1 + s11) * (1 + s22) - s12 * s21) / d2
            c = ((1 - s11) * (1 - s22) - s12 * s21) / (z0 * d2)
            d = ((1 - s11) * (1 + s22) + s12 * s21) / d2
        return a, b, c, d


def parse_s2p(text: str, name: str = "", path: str = "") -> TwoPort:
    """Touchstone v1 / basic v2 two-port file: S-parameters (Z and Y data are
    converted), MA, DB or RI, any frequency unit.  v1 data order is
    S11 S21 S12 S22; a v2 [Two-Port Data Order] 12_21 is honoured."""
    unit, param, fmt, r_ref = "GHZ", "S", "MA", 50.0
    version2, order_12_21, seen_option = False, False, False
    nums = []
    for raw in text.splitlines():
        line = raw.split("!", 1)[0].strip()
        if not line:
            continue
        if line.startswith("["):
            key = line.upper()
            if key.startswith("[VERSION]") and line.split()[-1].startswith("2"):
                version2 = True
            elif key.startswith("[NUMBER OF PORTS]") and int(line.split()[-1]) != 2:
                raise TouchstoneError("An S-parameter block needs a two-port (.s2p) file.")
            elif key.startswith("[TWO-PORT DATA ORDER]"):
                order_12_21 = line.split()[-1].strip() == "12_21"
            elif key.startswith("[NOISE DATA]") or key.startswith("[END]"):
                break
            continue
        if line.startswith("#"):
            if seen_option:
                continue
            seen_option = True
            toks = line[1:].upper().split()
            i = 0
            while i < len(toks):
                t = toks[i]
                if t in _UNITS:
                    unit = t
                elif t in ("S", "Z", "Y"):
                    param = t
                elif t in ("MA", "DB", "RI"):
                    fmt = t
                elif t == "R" and i + 1 < len(toks):
                    r_ref = float(toks[i + 1])
                    i += 1
                elif t in ("G", "H"):
                    raise TouchstoneError(f"{t}-parameters are not supported; use S, Z or Y.")
                i += 1
            continue
        try:
            nums.extend(float(t) for t in line.split())
        except ValueError as exc:
            raise TouchstoneError(f"Cannot parse data line: {raw!r}") from exc

    rows, i = [], 0
    while i + 9 <= len(nums):
        if rows and nums[i] <= rows[-1][0]:   # frequency restarts: v1 noise data follow
            break
        rows.append(nums[i:i + 9])
        i += 9
    else:
        if i != len(nums):
            rows = []
    if not rows:
        raise TouchstoneError("Expected rows of 'frequency' plus four value pairs "
                              "for a two-port file (is this a .s1p file?).")
    data = np.array(rows)
    freqs = data[:, 0] * _UNITS[unit]
    p = np.array([[_pair_to_complex(r[1 + 2 * k], r[2 + 2 * k], fmt) for k in range(4)]
                  for r in data])
    if order_12_21 and version2:
        m11, m12, m21, m22 = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
    else:                                   # v1 order: 11, 21, 12, 22
        m11, m21, m12, m22 = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
    m = np.empty((len(freqs), 2, 2), dtype=complex)
    m[:, 0, 0], m[:, 0, 1], m[:, 1, 0], m[:, 1, 1] = m11, m12, m21, m22
    if param != "S":
        if not version2:                    # v1 Z / Y are normalised
            m = m * r_ref if param == "Z" else m / r_ref
        eye = np.eye(2)
        zmat = m if param == "Z" else np.linalg.inv(m)
        # S = (Z + R)⁻¹(Z − R): with R·I both factors commute, so either order
        m = np.linalg.solve(zmat + r_ref * eye, zmat - r_ref * eye)
    return TwoPort(freqs, m, r_ref, name, path)


def read_s2p(path: str) -> TwoPort:
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        return parse_s2p(fh.read(), name=os.path.basename(path), path=os.path.abspath(path))


def write_s2p(path: str, freqs, s, z_ref: float = 50.0, comment: str = "") -> None:
    """Write a two-port file in Hz / S / RI format (v1 order S11 S21 S12 S22)."""
    s = np.asarray(s, dtype=complex)
    with open(path, "w", encoding="utf-8") as fh:
        for c in comment.splitlines():
            fh.write(f"! {c}\n")
        fh.write(f"# HZ S RI R {z_ref:g}\n")
        for f, m in zip(freqs, s):
            vals = (m[0, 0], m[1, 0], m[0, 1], m[1, 1])
            fh.write(f"{f:.6e} " + " ".join(f"{v.real: .9f} {v.imag: .9f}" for v in vals) + "\n")


# ============================================================================
# wideband.py
# ============================================================================
# Transmission-line and multi-section matching.
#
# All designs give an exact conjugate match (Zin = ZS*) at f0, for complex
# ZS and ZL.  Use the band optimiser (``optimizer.optimise_band``) to trade
# the exact match at f0 for performance across a band.
#
# Single stub      (topology "Stub")
#     load ── line(Zc, d) ── shunt stub(Zc_stub, ℓ, open|short) ── source.
#     The line length d is found numerically, so that Re{Y} equals Re{1/ZS*}.
#     The stub then cancels the remaining susceptance.  This gives up to 2
#     solutions per stub termination.
#
# Quarter-wave transformer  (topology "QWT", N sections)
#     load ── phasing line ── N × λ/4 sections ── phasing line ── source.
#     * The load-side phasing line rotates ZL to a real impedance R1 (Rmax or
#       Rmin on its VSWR circle).
#     * The source-side phasing line does the same for ZS*, giving R2.  It is
#       dropped when ZS is real and equal to the line Zc.
#     * The section impedances follow a binomial (maximally flat) or a
#       Chebyshev (equal-ripple, given fractional bandwidth) taper.  They
#       come from small-reflection theory in the log domain and are scaled
#       so the match at f0 is exact.  (A symmetric taper of λ/4 sections
#       always gives exactly R1 → R2.)
#
# Multi-section L  (topology "Multi-L", N sections)
#     N cascaded lumped L sections stepping through resistances in a
#     geometric progression between Re(ZL) and Re(ZS).  Each step has a
#     lower Q than a single L, so the match is wider band.  Choose low-pass
#     or high-pass element orientation.

TAPERS = ("Binomial", "Chebyshev")


# ---------------------------------------------------------------- helpers
def line_transform(z: complex, zc: float, theta: float) -> complex:
    """Impedance looking into a lossless line of length theta terminated in z."""
    c, s = math.cos(theta), math.sin(theta)
    return (c * z + 1j * zc * s) / (1j * s * z / zc + c)


def line_to_real(z: complex, zc: float) -> List[Tuple[float, float]]:
    """Line lengths θ ∈ [0, π) that turn z into a real impedance R
    (the Rmax and the Rmin point of its VSWR circle).  Returns (θ, R) pairs."""
    g = (z - zc) / (z + zc)
    rho, phi = abs(g), cmath.phase(g)
    if rho < 1e-12:
        return [(0.0, zc)]
    rho = min(rho, 1 - 1e-12)
    return [((phi - 0.0) / 2 % math.pi, zc * (1 + rho) / (1 - rho)),
            ((phi - math.pi) / 2 % math.pi, zc * (1 - rho) / (1 + rho))]


def real_to_target(zt: complex, zc: float) -> List[Tuple[float, float]]:
    """(θ, R) pairs such that a line of length θ terminated in the real
    impedance R presents zt.  Used on the source side to land on ZS*."""
    g = (zt - zc) / (zt + zc)
    rho, phi = abs(g), cmath.phase(g)
    if rho < 1e-12:
        return [(0.0, zc)]
    rho = min(rho, 1 - 1e-12)
    return [((0.0 - phi) / 2 % math.pi, zc * (1 + rho) / (1 - rho)),
            ((math.pi - phi) / 2 % math.pi, zc * (1 - rho) / (1 + rho))]


def qw_impedances(r1: float, r2: float, n: int, taper: str = "Binomial",
                  frac_bw: float = 0.5) -> List[float]:
    """Characteristic impedances of an N-section quarter-wave transformer
    from r1 (first section) to r2.  ``frac_bw`` = Δf/f0 for Chebyshev."""
    if n < 1:
        raise MatchingError("Need at least one section.")
    L = math.log(r2 / r1)
    if abs(L) < 1e-12:
        return [r1] * n
    if taper == "Binomial" or n == 1:
        steps = np.array([comb(n, k) for k in range(n + 1)], dtype=float) / 2 ** n * L
    else:
        bw = min(max(frac_bw, 0.01), 1.9)
        theta_m = math.pi / 2 * (1 - bw / 2)
        x0 = 1 / math.cos(theta_m)
        coef = [0] * n + [1]
        A = 0.5 * L / npcheb.chebval(x0, coef)
        m = 4096
        th = (np.arange(m) + 0.5) * math.pi / m
        gam_th = A * np.exp(-1j * n * th) * npcheb.chebval(x0 * np.cos(th), coef)
        gam = np.array([np.real(np.mean(gam_th * np.exp(2j * k * th))) for k in range(n + 1)])
        steps = 2 * gam
        steps *= L / steps.sum()            # exact end-to-end ratio
    ln_z = math.log(r1) + np.cumsum(steps)[:-1]
    return [float(v) for v in np.exp(ln_z)]


def _stub_length(b_needed: float, zc_stub: float, termination: str) -> float:
    """Shunt-stub length (rad, in (0, π)) giving susceptance b_needed at f0."""
    return stub_length_for(b_needed, zc_stub, termination, SHUNT)


def _finish_wideband(nets: List[MatchNetwork], topology: str) -> List[MatchNetwork]:
    seen, out = set(), []
    for n in nets:
        key = tuple((e.kind, e.stub, round(e.zc or 0, 6), round(e.theta or 0, 7), round(e.value, 9))
                    for e in n.elements)
        if key in seen:
            continue
        seen.add(key)
        out.append(n)
    for i, n in enumerate(out, 1):
        n.label = f"{topology} #{i}"
        n.q = n.node_q()
    return out


# ---------------------------------------------------------------- designs
def design_stub(zs: complex, zl: complex, f0: float, zc_line: float = 50.0,
                zc_stub: Optional[float] = None, termination: str = "both"
                ) -> List[MatchNetwork]:
    zs, zl = complex(zs), complex(zl)
    _validate(zs, zl, f0)
    zc_stub = zc_stub or zc_line
    if abs(zl - zs.conjugate()) < 1e-9 * abs(zs):          # already matched
        return _finish_wideband([MatchNetwork("Stub", [], f0, zs, zl)], "Stub")
    yt = 1 / zs.conjugate()
    gt, bt = yt.real, yt.imag

    def g_err(d):
        return (1 / line_transform(zl, zc_line, d)).real - gt

    grid = np.linspace(0, math.pi, 1441)
    vals = np.array([g_err(d) for d in grid])
    roots = []
    for i in range(len(grid) - 1):
        a, b = vals[i], vals[i + 1]
        if a == 0:
            roots.append(grid[i])
        elif a * b < 0:
            roots.append(brentq(g_err, grid[i], grid[i + 1], xtol=1e-14))
    roots = sorted({round(r % math.pi, 12) for r in roots})
    if not roots:
        raise MatchingError("A single stub cannot reach this match with the chosen line Zc "
                            "(target conductance lies outside the load's VSWR circle). "
                            "Try a different line impedance.")
    terms = [OPEN, SHORT] if termination == "both" else [termination]
    nets = []
    for d in roots:
        y1 = 1 / line_transform(zl, zc_line, d)
        b_need = bt - y1.imag
        for t in terms:
            th = _stub_length(b_need, zc_stub, t)
            els = _clean([Element.line(zc_line, d), Element.shunt_stub(zc_stub, th, t)], zs.real)
            n = MatchNetwork("Stub", els, f0, zs, zl)
            n.notes = [f"line Zc {zc_line:g} Ω, stub Zc {zc_stub:g} Ω ({t})"]
            nets.append(n)
    return _finish_wideband(nets, "Stub")


def design_qwt(zs: complex, zl: complex, f0: float, n_sections: int = 1,
               taper: str = "Binomial", frac_bw: float = 0.5, zc_line: float = 50.0
               ) -> List[MatchNetwork]:
    zs, zl = complex(zs), complex(zl)
    _validate(zs, zl, f0)
    nets = []
    for th1, r1 in line_to_real(zl, zc_line):
        for th2, r2 in real_to_target(zs.conjugate(), zc_line):
            zks = ([] if abs(math.log(r2 / r1)) < 1e-9
                   else qw_impedances(r1, r2, n_sections, taper, frac_bw))
            els = ([Element.line(zc_line, th1)]
                   + [Element.line(zk, math.pi / 2) for zk in zks]
                   + [Element.line(zc_line, th2)])
            n = MatchNetwork("QWT", _clean(els, zs.real), f0, zs, zl)
            n._phasing = th1 + th2
            n.notes = [f"{n_sections}-section {taper.lower()} λ/4 transformer, "
                       f"{r1:.4g} Ω → {r2:.4g} Ω"
                       + (f", design bandwidth {frac_bw * 100:.0f} %" if taper == "Chebyshev" and n_sections > 1 else "")]
            nets.append(n)
    # prefer solutions with the shortest total phasing-line length
    nets.sort(key=lambda m: m._phasing)
    return _finish_wideband(nets, "QWT")


def _orientation_score(els: List[Element], orientation: str) -> int:
    lp = sum((e.kind == "series" and e.is_inductor) or (e.kind == "shunt" and not e.is_inductor)
             for e in els)
    return lp if orientation == "Low-pass" else len(els) - lp


def design_multi_l(zs: complex, zl: complex, f0: float, n_sections: int = 2,
                   orientation: str = "both") -> List[MatchNetwork]:
    zs, zl = complex(zs), complex(zl)
    _validate(zs, zl, f0)
    n = max(1, int(n_sections))
    ra, rb = zl.real, zs.real
    targets = [complex(ra ** (1 - k / n) * rb ** (k / n), 0) for k in range(1, n)] + [zs.conjugate()]
    orients = ["Low-pass", "High-pass"] if orientation == "both" else [orientation]
    nets = []
    for orient in orients:
        z, els = zl, []
        for t in targets:
            if abs(z - t) < 1e-12 * abs(t):        # nothing to do for this step
                z = t
                continue
            cands = [_clean(c, zs.real) for c in
                     _l_shunt_then_series(z, t) + _l_series_then_shunt(z, t)]
            cands = [c for c in cands if c]
            if not cands:                          # step needs no element at all
                z = t
                continue
            # best orientation match, then lowest node Q
            def key(c, z=z):
                zm = complex(c[0].apply(z, None, f0))
                return (-_orientation_score(c, orient), abs(complex(zm).imag / complex(zm).real))
            els.extend(min(cands, key=key))
            z = t
        net = MatchNetwork("Multi-L", _clean(els, zs.real), f0, zs, zl)
        net.notes = [f"{n}-section L, {orient.lower()} orientation, geometric resistance steps"]
        nets.append(net)
    return _finish_wideband(nets, "Multi-L")


# ---------------------------------------------------------------- series stub
def _roots(fn, lo: float, hi: float, n: int = 1441) -> List[float]:
    grid = np.linspace(lo, hi, n)
    vals = np.array([fn(x) for x in grid])
    out = []
    for i in range(n - 1):
        a, b = vals[i], vals[i + 1]
        if not (np.isfinite(a) and np.isfinite(b)):
            continue
        if a == 0:
            out.append(grid[i])
        elif a * b < 0:
            out.append(brentq(fn, grid[i], grid[i + 1], xtol=1e-14))
    return out


def design_series_stub(zs: complex, zl: complex, f0: float, zc_line: float = 50.0,
                       zc_stub: Optional[float] = None, termination: str = "both"
                       ) -> List[MatchNetwork]:
    """load ── line(d) ── series stub ── source.  The line brings Re{Z} to
    Re{ZS*}, then the series stub cancels the reactance.  (Series stubs need a
    balanced, coaxial or CPW realisation: they are not practical in microstrip.)"""
    zs, zl = complex(zs), complex(zl)
    _validate(zs, zl, f0)
    zc_stub = zc_stub or zc_line
    if abs(zl - zs.conjugate()) < 1e-9 * abs(zs):
        return _finish_wideband([MatchNetwork("Series stub", [], f0, zs, zl)], "Series stub")
    zt = zs.conjugate()
    roots = sorted({round(r % math.pi, 12) for r in
                    _roots(lambda d: line_transform(zl, zc_line, d).real - zt.real, 0, math.pi)})
    if not roots:
        raise MatchingError("A series stub cannot reach this match with the chosen line Zc "
                            "(target resistance lies outside the load's VSWR circle).")
    terms = [OPEN, SHORT] if termination == "both" else [termination]
    nets = []
    for d in roots:
        x_need = zt.imag - line_transform(zl, zc_line, d).imag
        for t in terms:
            th = stub_length_for(x_need, zc_stub, t, SERIES)
            els = _clean([Element.line(zc_line, d), Element.series_stub(zc_stub, th, t)], zs.real)
            n = MatchNetwork("Series stub", els, f0, zs, zl)
            n.notes = [f"line Zc {zc_line:g} Ω, series {t} stub Zc {zc_stub:g} Ω"]
            nets.append(n)
    return _finish_wideband(nets, "Series stub")


# ---------------------------------------------------------------- double stub
def design_double_stub(zs: complex, zl: complex, f0: float, zc_line: float = 50.0,
                       zc_stub: Optional[float] = None, termination: str = "both",
                       spacing: float = math.pi / 4, d0: float = 0.0) -> List[MatchNetwork]:
    """load ── line(d0) ── stub 1 ── line(spacing) ── stub 2 ── source.

    Stub 1's susceptance is solved so that, after the spacing line, the
    conductance equals Re{1/ZS*}.  Stub 2 then cancels the remaining
    susceptance.  Some loads fall in the 'forbidden region' for a given
    spacing; change d0 (the load-side line) or the spacing."""
    zs, zl = complex(zs), complex(zl)
    _validate(zs, zl, f0)
    zc_stub = zc_stub or zc_line
    if abs(zl - zs.conjugate()) < 1e-9 * abs(zs):
        return _finish_wideband([MatchNetwork("Double stub", [], f0, zs, zl)], "Double stub")
    yt = 1 / zs.conjugate()
    y1 = 1 / line_transform(zl, zc_line, d0) if d0 else 1 / zl

    def b1_of(u):
        return math.tan(u) / zc_stub

    def g_err(u):
        z = 1 / (y1 + 1j * b1_of(u))
        return (1 / line_transform(z, zc_line, spacing)).real - yt.real

    eps = 1e-6
    us = sorted({round(u, 12) for u in _roots(g_err, -math.pi / 2 + eps, math.pi / 2 - eps, 2001)})
    if not us:
        raise MatchingError("Double stub: the load lies in the forbidden region for this stub "
                            "spacing. Add a load-side line (d0) or change the spacing.")
    terms = [OPEN, SHORT] if termination == "both" else [termination]
    nets = []
    for u in us:
        b1 = b1_of(u)
        z2 = line_transform(1 / (y1 + 1j * b1), zc_line, spacing)
        b2 = yt.imag - (1 / z2).imag
        for t in terms:
            els = []
            if d0:
                els.append(Element.line(zc_line, d0))
            els += [Element.shunt_stub(zc_stub, stub_length_for(b1, zc_stub, t, SHUNT), t),
                    Element.line(zc_line, spacing),
                    Element.shunt_stub(zc_stub, stub_length_for(b2, zc_stub, t, SHUNT), t)]
            n = MatchNetwork("Double stub", _clean(els, zs.real), f0, zs, zl)
            n.notes = [f"{t} stubs, spacing {math.degrees(spacing):.4g}°"
                       + (f", load-side line {math.degrees(d0):.4g}°" if d0 else "")]
            nets.append(n)
    return _finish_wideband(nets, "Double stub")


# ---------------------------------------------------------------- Klopfenstein
def _klop_phi(x: np.ndarray, a: float) -> np.ndarray:
    """φ(x, A) = ∫₀ˣ I₁(A√(1−y²)) / (A√(1−y²)) dy, odd in x."""
    from scipy.special import i1
    y = np.linspace(0, 1, 4001)
    s = a * np.sqrt(np.maximum(1 - y ** 2, 0))
    with np.errstate(invalid="ignore", divide="ignore"):
        integrand = np.where(s > 1e-8, i1(s) / np.where(s > 1e-8, s, 1), 0.5)
    cum = np.concatenate([[0], np.cumsum((integrand[1:] + integrand[:-1]) / 2 * np.diff(y))])
    return np.sign(x) * np.interp(np.abs(x), y, cum)


def klopfenstein_impedances(r1: float, r2: float, n_seg: int = 24, rl_db: float = 25.0):
    """Segment impedances (from r1 end) and the taper constant A.

    ln Z(x) = ½ln(r1·r2) + Γ0/cosh(A) · A² · φ(x, A),  x ∈ [−1, 1],
    with Γ0 = ½ ln(r2/r1) and A = acosh(Γ0/Γm).  The passband (|Γ| ≤ Γm)
    starts where the total electrical length reaches A radians.  If
    |Γ0| ≤ Γm, A = 0 and an exponential taper is used."""
    g0 = 0.5 * math.log(r2 / r1)
    gm = 10 ** (-rl_db / 20)
    x = -1 + (2 * np.arange(n_seg) + 1) / n_seg
    mid = 0.5 * math.log(r1 * r2)
    if abs(g0) <= gm:
        return [float(v) for v in np.exp(mid + g0 * x)], 0.0
    a = math.acosh(abs(g0) / gm)
    ln_z = mid + g0 / math.cosh(a) * a ** 2 * _klop_phi(x, a)
    return [float(v) for v in np.exp(ln_z)], a


def design_taper(zs: complex, zl: complex, f0: float, n_seg: int = 24, rl_db: float = 25.0,
                 f_low_ratio: float = 0.6, zc_line: float = 50.0) -> List[MatchNetwork]:
    """Klopfenstein taper (equal ripple Γm above f_low), approximated by
    ``n_seg`` uniform line segments, with phasing lines for complex ZL / ZS.

    Unlike the other topologies, it is not exact at f0: the reflection
    ripples at about Γm across the whole passband."""
    zs, zl = complex(zs), complex(zl)
    _validate(zs, zl, f0)
    nets = []
    for th1, r1 in line_to_real(zl, zc_line):
        for th2, r2 in real_to_target(zs.conjugate(), zc_line):
            zks, a = klopfenstein_impedances(r1, r2, n_seg, rl_db)
            total = (a if a > 0 else math.pi) / max(f_low_ratio, 0.05)
            segs = [replace(Element.line(z, total / n_seg), fixed=True, group="taper") for z in zks]
            els = [Element.line(zc_line, th1)] + segs + [Element.line(zc_line, th2)]
            n = MatchNetwork("Taper", _clean(els, zs.real), f0, zs, zl)
            n.notes = [f"Klopfenstein taper {r1:.4g} → {r2:.4g} Ω, ripple RL ≥ {rl_db:g} dB "
                       f"above {f_low_ratio:g}·f0, length {math.degrees(total):.4g}° "
                       f"({total / (2 * math.pi):.3f} λ) in {n_seg} segments"]
            nets.append(n)
    nets.sort(key=lambda m: sum(e.theta for e in m.elements if not e.fixed))
    return _finish_wideband(nets, "Taper")


# ============================================================================
# optimizer.py
# ============================================================================
# Broadband optimisation of matching-network component values.
#
# The closed-form designs in ``networks`` are exact at a single frequency f0.
# ``optimise_band`` instead tunes the actual component values (L in H, C in F)
# so the network performs best over a band [f_lo, f_hi].  The evaluation
# uses the same model as the rest of the app, so component Q (ESR), the
# measured load ZL(f) when a Touchstone file is attached, and power-wave
# mismatch at the source are all included.
#
# Goals
# -----
# * ``worst_loss``: minimise the worst-case total (transducer) loss in the band,
#   i.e. maximise the minimum efficiency.  Usually the best choice.
# * ``avg_loss``: maximise the band-average efficiency (average power delivered).
# * ``worst_rl``: maximise the worst-case return loss (minimise max |Γ|),
#   ignoring dissipation.
#
# Method
# ------
# 1. Continuous search: Nelder–Mead on log(component values), starting from
#    the closed-form solutions.  For Pi and T it also starts from several loaded
#    Q values, because a lower Q usually gives a wider band.
# 2. Results are grouped by their component-type pattern (which positions are
#    L and which are C).  Only the best result for each pattern is kept.
# 3. Optionally, a discrete search over standard E-series values: the two
#    standard values either side of each continuous optimum (4ⁿ combinations).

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


# ============================================================================
# manual.py
# ============================================================================
# Manual (user-built) networks.
#
# The user assembles a ladder from parts, listed from the source to the load:
#
# * lumped series / shunt inductors and capacitors (value in H or F)
# * series transmission lines (Zc, electrical length θ at f0)
# * shunt and series stubs, open or shorted (Zc, θ at f0)
# * an ideal transformer, turns ratio n = N_source : N_load (v0.10.7)
# * an S-parameter block: a two-port from a Touchstone .s2p file, port 1 toward
#   the source unless flipped (v0.10.7)
#
# ``build_manual`` turns the parts list into a ``MatchNetwork`` (topology
# "Manual"), so the Smith chart, frequency response, schematic, tuning sliders,
# node dragging, layout and band optimiser all work on it unchanged.

# key: (label, element kind, stub termination or None, lumped type or None)
PART_TYPES = {
    "series_l": ("Series L", SERIES, None, "L"),
    "series_c": ("Series C", SERIES, None, "C"),
    "shunt_l": ("Shunt L", SHUNT, None, "L"),
    "shunt_c": ("Shunt C", SHUNT, None, "C"),
    "line": ("Line (TL)", LINE, None, None),
    "shunt_open": ("Shunt open stub", SHUNT, OPEN, None),
    "shunt_short": ("Shunt short stub", SHUNT, SHORT, None),
    "series_open": ("Series open stub", SERIES, OPEN, None),
    "series_short": ("Series short stub", SERIES, SHORT, None),
    "transformer": ("Ideal transformer", TRANSFORMER, None, None),
    "sparam": ("S-parameter block (.s2p)", SPARAM, None, None),
}
SPECIAL_KEYS = ("transformer", "sparam")
MANUAL = "Manual"
FILE_TAG = "matchnet_manual"


class ManualError(ValueError):
    pass


@dataclass
class Part:
    """One manual part.  ``value`` is L (H) or C (F) for lumped parts;
    lines and stubs use ``zc`` (Ω) and ``theta_deg`` (electrical length at f0).
    ``vary`` = False holds the part constant during band optimisation.
    A transformer keeps its turns ratio n (N_source : N_load) in ``value``; an
    S-parameter block names its .s2p file in ``path`` (``flip``: port 2 faces
    the source)."""
    key: str
    value: float = 0.0
    zc: float = 50.0
    theta_deg: float = 45.0
    vary: bool = True
    path: str = ""
    flip: bool = False

    @property
    def label(self) -> str:
        return PART_TYPES[self.key][0]

    @property
    def is_lumped(self) -> bool:
        return PART_TYPES[self.key][3] is not None

    @property
    def is_inductor(self) -> bool:
        return PART_TYPES[self.key][3] == "L"

    @property
    def is_transformer(self) -> bool:
        return self.key == "transformer"

    @property
    def is_sparam(self) -> bool:
        return self.key == "sparam"

    @property
    def is_line(self) -> bool:
        """A line or stub (Zc and θ)."""
        return not self.is_lumped and self.key not in SPECIAL_KEYS


_S2P_CACHE: dict = {}


def load_block(path: str):
    """The two-port in ``path`` (cached until the file changes)."""
    if not path:
        raise ManualError("S-parameter block: choose a .s2p file.")
    try:
        mt = os.path.getmtime(path)
    except OSError:
        raise ManualError(f"S-parameter block: file not found: {path}") from None
    hit = _S2P_CACHE.get(path)
    if hit and hit[0] == mt:
        return hit[1]
    try:
        blk = read_s2p(path)
    except (OSError, TouchstoneError) as exc:
        raise ManualError(f"S-parameter block {os.path.basename(path)}: {exc}") from None
    _S2P_CACHE[path] = (mt, blk)
    return blk


def default_part(key: str, f0: float, z0: float = 50.0) -> Part:
    """A new part with a sensible starting value: |X| = Z0 at f0 for lumped
    parts, Zc = Z0 and θ = 45° for lines and stubs."""
    if key not in PART_TYPES:
        raise ManualError(f"Unknown part type {key!r}")
    w = 2 * math.pi * f0
    p = Part(key, zc=float(z0), theta_deg=45.0)
    if p.is_transformer:
        p.value = 1.0
    if p.is_lumped:
        p.value = z0 / w if p.is_inductor else 1.0 / (w * z0)
    return p


def convert_part(p: Part, key: str, f0: float, z0: float = 50.0) -> Part:
    """Change a part's type, keeping what carries over: |X| at f0 between
    lumped types, Zc and θ between distributed types."""
    new = default_part(key, f0, z0)
    new.vary = p.vary
    w = 2 * math.pi * f0
    if p.is_lumped and new.is_lumped and p.value > 0:
        x = w * p.value if p.is_inductor else 1.0 / (w * p.value)
        new.value = x / w if new.is_inductor else 1.0 / (w * x)
    elif p.is_line and new.is_line:
        new.zc, new.theta_deg = p.zc, p.theta_deg
    return new


def part_to_element(p: Part, f0: float) -> Element:
    _, kind, stub, lumped = PART_TYPES[p.key]
    if p.is_transformer:
        if not (p.value > 0 and math.isfinite(p.value)):
            raise ManualError(f"{p.label}: the turns ratio must be positive.")
        e = Element.transformer(p.value)
        e.lock = not p.vary
        return e
    if p.is_sparam:
        return Element.sparam_block(load_block(p.path), p.flip)   # fixed: never tuned
    if lumped is None:
        if not (p.zc > 0 and p.theta_deg > 0):
            raise ManualError(f"{p.label}: Zc and θ must be positive.")
        th = math.radians(p.theta_deg)
        if kind == LINE:
            e = Element.line(p.zc, th)
        elif kind == SHUNT:
            e = Element.shunt_stub(p.zc, th, stub)
        else:
            e = Element.series_stub(p.zc, th, stub)
    else:
        if not (p.value > 0 and math.isfinite(p.value)):
            raise ManualError(f"{p.label}: value must be positive.")
        w = 2 * math.pi * f0
        if kind == SERIES:
            x = w * p.value if lumped == "L" else -1.0 / (w * p.value)
        else:
            x = -1.0 / (w * p.value) if lumped == "L" else w * p.value
        e = Element(kind, x)
    e.lock = not p.vary
    return e


def element_to_part(e: Element, f0: float) -> Part:
    if e.kind == TRANSFORMER:
        return Part("transformer", value=float(e.value), vary=not e.lock)
    if e.kind == SPARAM:
        return Part("sparam", path=getattr(e.sblock, "path", ""), flip=e.flip, vary=False)
    if e.kind == LINE:
        key = "line"
    elif e.stub:
        key = f"{'shunt' if e.kind == SHUNT else 'series'}_{e.stub}"
    else:
        key = f"{e.kind}_{'l' if e.is_inductor else 'c'}"
    if key not in PART_TYPES:
        raise ManualError(f"Cannot represent a {e.kind} element as a manual part.")
    if e.is_distributed:
        return Part(key, zc=float(e.zc), theta_deg=math.degrees(e.theta), vary=not e.lock)
    return Part(key, value=float(e.component_value(f0)), vary=not e.lock)


def parts_from_network(net: MatchNetwork) -> List[Part]:
    """Parts (source → load) reproducing ``net`` as built (standard values,
    tuned values).  A tapered line becomes its individual segments."""
    return [element_to_part(e, net.f0) for e in net.elements_source_to_load]


def build_manual(parts: List[Part], zs: complex, zl: complex, f0: float,
                 load=None, label: str = MANUAL, source=None) -> MatchNetwork:
    """MatchNetwork for ``parts`` listed source → load (an empty list is a
    direct connection)."""
    if f0 <= 0:
        raise ManualError("Frequency must be positive.")
    els = [part_to_element(p, f0) for p in reversed(parts)]
    for e in els:
        if e.kind == SPARAM and not e.sblock.in_range(f0):
            b = e.sblock
            raise ManualError(f"S-parameter block {b.name}: f0 = {eng(f0, 'Hz')} is outside its "
                              f"data ({eng(b.f_min, 'Hz')} – {eng(b.f_max, 'Hz')}).")
    net = MatchNetwork(MANUAL, els, f0, complex(zs), complex(zl), label=label, load=load,
                       source=source)
    net.q = net.node_q()
    return net


def describe(p: Part) -> str:
    if p.is_transformer:
        return f"{p.label} {p.value:.4g} : 1"
    if p.is_sparam:
        return f"{p.label} {os.path.basename(p.path) or '(no file)'}" + (" flipped" if p.flip else "")
    if p.is_lumped:
        return f"{p.label} {eng(p.value, 'H' if p.is_inductor else 'F')}"
    return f"{p.label} {p.zc:.4g} Ω {p.theta_deg:.4g}°"


# ---------------------------------------------------------------- files
def parts_to_json(parts: List[Part], f0: Optional[float] = None) -> str:
    doc = {FILE_TAG: 1, "order": "source to load", "parts": [asdict(p) for p in parts]}
    if f0:
        doc["f0_hz"] = f0
    return json.dumps(doc, indent=2, ensure_ascii=False)


def parts_from_json(text: str, base_dir: str = "") -> List[Part]:
    """Parts from a manual-network file.  An S-parameter block's file is looked
    for at its saved path, then (by name) beside the network file (``base_dir``)."""
    try:
        doc = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ManualError(f"Not a valid JSON file ({exc.msg}).") from None
    if not isinstance(doc, dict) or FILE_TAG not in doc or not isinstance(doc.get("parts"), list):
        raise ManualError("Not a Matchnet manual-network file.")
    out = []
    for i, d in enumerate(doc["parts"], 1):
        try:
            p = Part(str(d["key"]), float(d.get("value", 0.0)), float(d.get("zc", 50.0)),
                     float(d.get("theta_deg", 45.0)), bool(d.get("vary", True)),
                     str(d.get("path", "")), bool(d.get("flip", False)))
        except (KeyError, TypeError, ValueError):
            raise ManualError(f"Part {i} is malformed.") from None
        if p.key not in PART_TYPES:
            raise ManualError(f"Part {i}: unknown type {p.key!r}.")
        if p.is_sparam and p.path and not os.path.exists(p.path) and base_dir:
            beside = os.path.join(base_dir, os.path.basename(p.path))
            if os.path.exists(beside):
                p.path = beside
        part_to_element(p, 1.0)          # validates values
        out.append(p)
    return out


# ============================================================================
# markers.py
# ============================================================================
# Plot markers for the frequency-response plots (adapted from RF Filter Designer).
#
# Up to six markers M1…M6.  Each is set by
# * a frequency: "145" (in the plot's unit), "145M", "2.4 GHz", "900k"; or
# * a level on a trace: "RL=10" puts the marker where the return loss crosses
#   10 dB, "IL=0.5:2" picks the second crossing of 0.5 dB total loss (counting up
#   in frequency).  '@' may replace '=', a trailing "dB" is allowed.
#
# Traces (all in dB):
#     RL   return loss, −20·log|Γ|          (top plot)
#     IL   total (transducer) loss, −10·log GT (bottom plot)
#     ML   mismatch loss, −10·log(1 − |Γ|²)  (bottom plot)
#     S11  20·log|Γ| = −RL                   (as in RF Filter Designer)
#     S21  10·log GT = −IL  (S12 is the same)
#
# Readings are computed exactly at the marker frequency; level crossings are found
# on the sweep grid and refined by bisection.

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


# ============================================================================
# montecarlo.py
# ============================================================================
# Monte Carlo tolerance analysis, statistics and component sensitivity.
#
# Adapted from RF Filter Designer rev50 (FilterMonteCarloRun, mc_sensitivity, …)
# for matching networks.
#
# Every part gets its own random multiplier (1 + δ) per trial, with δ uniform in
# [−tol, +tol] or Gaussian with σ = tol/3, clipped at ±tol.  The nominal network
# is the selected one as built (standard values, Q, tuning, ESR compensation,
# line model).  Lumped parts vary their L or C.  A line or stub varies its
# electrical length θ and its impedance Zc separately ("TL3 θ", "TL3 Zc"); a
# tapered line is one item.
#
# Results per trial:
#   f_match   frequency of the best match (min |Γ|) — shows detuning
#   edge_lo / edge_hi   where the return loss crosses the RL level around f_match
#   bw        edge_hi − edge_lo
#   rl_f0, loss_f0      return loss and total (transducer) loss at f0
#   worst_rl, worst_loss   over the band, when one is set
#   markers   RL and loss at the response-tab markers (nominal frequencies)
# plus the complex Γ at f0 (or over the band), used for the reflection
# sensitivity, and Zin at f0 (and the band edges) for the Smith-chart cloud.
#
# Board parameters (v0.10.1).  On a network with physical lines (microstrip,
# stripline, CPW, coax) the properties of the board can vary too: εr, the
# dielectric height h (stripline: ground spacing b), the CPW slot s, the
# conductor thickness t and tan δ.  These are global: one draw per trial,
# shared by every line on that board.  The board is etched to the nominal
# artwork, so a trial keeps each line's drawn width and length (after its own
# θ / Zc variation, which stands for length and width tolerance) and evaluates
# them on the perturbed board — re-synthesising the width for Zc would hide the
# variation.  Board parameters are off (0 %) unless set.

MC_MAX_ITERATIONS = 5000
MC_MAX_DRAWN = 1000              # trial curves drawn in 'All curves' mode (extremes use every trial)
MC_DISTRIBUTIONS = (("uniform", "Uniform (±tol)"), ("gaussian", "Gaussian (tol = 3σ)"))
MC_SENS_MIN_EXTRA = 10           # trials needed beyond the number of parts
MC_TRACE_COLORS = {"RL": "#c0392b", "LOSS": "#1f4fbf"}
MC_NOM_COLOR = "#109010"         # nominal response (green, as in RF Filter Designer)
MC_SENS_VIEWS = (("freq", "Frequencies + Γ"), ("loss", "Loss + Γ"), ("all", "All results"))
MC_SENS_VALUES = (("effect", "Effect (1σ)"), ("share", "Share of variance"),
                  ("slope", "Slope per 1 %"))


@dataclass
class MCPart:
    ref: str                  # "L1", "C2", "TL3 θ", "TL3 Zc"
    kind: str                 # "L", "C", "theta" or "zc"
    desc: str                 # "series L", "open stub", …
    value: float              # nominal: H, F, total θ in rad, Ω, or the board value (SI)
    idx: tuple                # indices into net.elements
    field: str = ""           # board parameters: the line-model field ("er", "h", …)


# Board (line-model) parameters that can vary, per model kind: (field, short name)
BOARD_FIELDS = {
    "microstrip": (("er", "εr"), ("h", "h"), ("t", "t"), ("tand", "tanδ")),
    "stripline": (("er", "εr"), ("b", "b"), ("t", "t"), ("tand", "tanδ")),
    "cpw": (("er", "εr"), ("h", "h"), ("s", "s"), ("t", "t"), ("tand", "tanδ")),
    "coax": (("er", "εr"), ("tand", "tanδ")),
}
BOARD_DESC = {"microstrip": "MS board", "stripline": "SL board", "cpw": "CPW board",
              "coax": "coax diel."}
BOARD_LONG = {"er": "relative permittivity εr", "h": "dielectric height h",
              "b": "ground-plane spacing b", "s": "CPW slot width s",
              "t": "conductor thickness t", "tand": "loss tangent tan δ"}
# Typical laminate / fabrication tolerances, ± % (the "Typical board" button)
BOARD_TYPICAL = {"er": 2.0, "h": 10.0, "b": 10.0, "s": 10.0, "t": 20.0, "tand": 15.0}


def mc_parts(net) -> List[MCPart]:
    """The varied parts of a network, source → load, named like the schematic."""
    index = {id(e): i for i, e in enumerate(net.elements)}
    out = []
    for i, (grp, els) in enumerate(net.display_items(), 1):
        e = els[0]
        idx = tuple(index[id(x)] for x in els)
        if e.is_distributed:
            desc = "taper" if grp else e.position
            out.append(MCPart(f"TL{i} θ", "theta", desc, float(sum(x.theta for x in els)), idx))
            out.append(MCPart(f"TL{i} Zc", "zc", desc, float(e.zc), idx))
        elif e.is_lc:          # transformers (exact ratio) and S-blocks (measured) do not vary
            t = e.component_type
            out.append(MCPart(f"{t}{i}", t, f"{e.kind} {t}", float(e.component_value(net.f0)), idx))
    return out


def _boards(net):
    """[(line model, element indices)] for the distributed elements, one entry
    per distinct board."""
    groups: Dict = {}
    for i, e in enumerate(net.elements):
        if e.is_distributed and e.sub is not None:
            groups.setdefault(e.sub, []).append(i)
    return list(groups.items())


def mc_board_params(net) -> List[MCPart]:
    """The board parameters of a network's line models (empty for ideal lines
    and lumped networks).  Fields that are zero (t = 0, tan δ = 0) are left out.
    Refs are "εr", "h", …; with more than one board "B1 εr", "B2 εr", …"""
    boards = _boards(net)
    out = []
    for b, (sub, idx) in enumerate(boards, 1):
        fields = BOARD_FIELDS.get(getattr(sub, "kind", ""), ())
        pre = f"B{b} " if len(boards) > 1 else ""
        for fname, short in fields:
            v = float(getattr(sub, fname, 0.0) or 0.0)
            if v > 0:
                out.append(MCPart(pre + short, "board", BOARD_DESC.get(sub.kind, "board"),
                                  v, tuple(idx), fname))
    return out


def mc_draw_factors(tol_frac, dist, rng) -> np.ndarray:
    """Random multipliers (1 + δ) for one trial (tol as fractions, 0.05 = 5 %)."""
    tol = np.asarray(tol_frac, dtype=float)
    if dist == "gaussian":
        d = np.clip(rng.normal(0.0, 1.0, tol.size) * tol / 3.0, -tol, tol)
    else:
        d = rng.uniform(-1.0, 1.0, tol.size) * tol
    return 1.0 + d


def apply_factors(net, parts: Sequence[MCPart], factors):
    """Copy of ``net`` with every part scaled by its factor.  Board parameters
    perturb the line model of their lines, with the drawn geometry held."""
    els = list(net.elements)
    board: Dict[tuple, dict] = {}
    for p, fac in zip(parts, factors):
        if fac == 1.0:
            continue
        if p.kind == "board":
            board.setdefault(p.idx, {})[p.field] = p.value * fac
            continue
        for i in p.idx:
            e = els[i]
            if p.kind == "theta":
                els[i] = replace(e, theta=e.theta * fac)
            elif p.kind == "zc":
                els[i] = replace(e, zc=e.zc * fac)
            else:
                els[i] = e.with_tune(e.component_value(net.f0) * fac)
    for idx, changes in board.items():
        sub = els[idx[0]].sub
        new = replace(sub, **changes)
        for i in idx:
            e = els[i]
            if e.phys is None:       # the artwork: drawn on the nominal board (with θ, Zc varied)
                w, length = sub.geometry(e.zc, e.theta, net.f0)
                e = replace(e, phys=(w, length))
            els[i] = replace(e, sub=new)
    return replace(net, elements=els)


def _db_rl(g):
    return -20 * np.log10(np.maximum(np.abs(g), 1e-15))


def _db_loss(gt):
    return -10 * np.log10(np.maximum(np.asarray(gt, dtype=float), 1e-30))


class MonteCarloRun:
    """One Monte Carlo run: the nominal analysis plus trials added in batches
    (so the GUI can draw while it runs).  Traces are stored as RL and total
    loss in dB (float32)."""

    def __init__(self, net, freqs, tolerances_pct, dist: str = "uniform",
                 seed: Optional[int] = None, rl_level: float = 10.0, band=None,
                 marker_freqs=(), marker_labels=(), unit_scale: float = 1e6, unit: str = "MHz",
                 title: str = "", board_tol: Optional[Dict[str, float]] = None):
        self.net = net
        self.parts = mc_parts(net)
        tol = np.asarray(tolerances_pct, dtype=float)
        if tol.size != len(self.parts):
            raise ValueError("one tolerance per part is needed")
        self.n_parts = len(self.parts)
        bt = board_tol or {}
        board = [p for p in mc_board_params(net) if bt.get(p.ref, 0.0) > 0]
        self.parts = self.parts + board
        tol = np.concatenate([tol, [float(bt[p.ref]) for p in board]])
        if np.any(tol < 0) or np.any(tol >= 100):
            raise ValueError("tolerances must be from 0 to 99 %")
        if not self.parts:
            raise ValueError("the network has no parts to vary")
        self.tol = tol / 100.0
        self.dist, self.seed = dist, seed
        self.rng = np.random.default_rng(seed)
        self.f = np.asarray(freqs, dtype=float)
        self.f0 = float(net.f0)
        self.rl_level = float(rl_level)
        self.band = None if band is None else (float(band[0]), float(band[1]))
        self.marker_freqs = np.asarray(list(marker_freqs), dtype=float)
        self.marker_labels = list(marker_labels)
        self.unit_scale, self.unit = unit_scale, unit
        self.title = title or net.label
        if self.band is not None:
            lo, hi = self.band
            inner = self.f[(self.f > lo) & (self.f < hi)]
            self.band_f = np.concatenate([[lo], inner, [hi]])
        else:
            self.band_f = np.zeros(0)
        # extra exact points: f0, the markers, the band grid
        self._pts = np.concatenate([[self.f0], self.marker_freqs, self.band_f])
        self.nominal, nrl, nloss, self.nominal_zin = self._evaluate(net)
        self.nominal_traces = {"RL": nrl, "LOSS": nloss}
        self.runs = {"RL": [], "LOSS": []}
        self.summaries: List[dict] = []
        self.factors: List[np.ndarray] = []
        self.gammas: List[np.ndarray] = []
        self.zins: List[np.ndarray] = []

    # ---- one circuit
    def _evaluate(self, net):
        f = self.f
        g = np.asarray(net.gamma(f), dtype=complex)
        rl = _db_rl(g)
        loss = _db_loss(net.transducer_gain(f))
        gp = np.asarray(net.gamma(self._pts), dtype=complex)
        lp = _db_loss(net.transducer_gain(self._pts))
        n_m = self.marker_freqs.size
        out = {"rl_f0": float(_db_rl(gp[0])), "loss_f0": float(lp[0])}
        out["markers"] = (np.stack([_db_rl(gp[1:1 + n_m]), lp[1:1 + n_m]], axis=1)
                          if n_m else np.zeros((0, 2)))
        if self.band_f.size:
            gb, lb = gp[1 + n_m:], lp[1 + n_m:]
            out["worst_rl"] = float(np.min(_db_rl(gb)))
            out["worst_loss"] = float(np.max(lb))
            gam = gb
        else:
            out["worst_rl"] = out["worst_loss"] = None
            gam = gp[:1]
        # best match and the RL-level edges around it.  Refinement re-evaluates the
        # bracketing sweep interval on a fine grid (vectorised, as RF Filter Designer
        # does), so results do not depend on the sweep spacing.
        absg = np.abs(g)
        k = int(np.nanargmin(absg)) if np.isfinite(absg).any() else 0
        fm = None
        if 0 < k < f.size - 1:
            ff = np.linspace(f[k - 1], f[k + 1], 41)
            a2 = np.abs(np.asarray(net.gamma(ff))) ** 2
            j = int(np.argmin(a2))
            if 0 < j < ff.size - 1:          # |Γ|² is quadratic in f near the match
                y0, y1, y2 = a2[j - 1], a2[j], a2[j + 1]
                den = y0 - 2 * y1 + y2
                t = 0.5 * (y0 - y2) / den if den > 0 else 0.0
                fm = float(ff[j] + max(-1.0, min(1.0, t)) * (ff[1] - ff[0]))
            else:
                fm = float(ff[j])
        out["f_match"] = fm

        def crossing(a, b):
            ff = np.linspace(a, b, 33)
            yy = _db_rl(np.asarray(net.gamma(ff))) - self.rl_level
            idx = np.nonzero((yy[1:] >= 0) != (yy[:-1] >= 0))[0]
            if not idx.size:
                return 0.5 * (a + b)
            i = idx[0]
            t = yy[i] / (yy[i] - yy[i + 1]) if yy[i] != yy[i + 1] else 0.0
            return float(ff[i] + t * (ff[i + 1] - ff[i]))

        lo_e = hi_e = None
        if rl[k] >= self.rl_level:
            j = k
            while j > 0 and rl[j - 1] >= self.rl_level:
                j -= 1
            if j > 0:
                lo_e = crossing(f[j - 1], f[j])
            j = k
            while j < f.size - 1 and rl[j + 1] >= self.rl_level:
                j += 1
            if j < f.size - 1:
                hi_e = crossing(f[j], f[j + 1])
        out["edge_lo"], out["edge_hi"] = lo_e, hi_e
        out["bw"] = (hi_e - lo_e) if (lo_e is not None and hi_e is not None) else None
        zpts = [self.f0] + ([self.band[0], self.band[1]] if self.band else [])
        zin = np.asarray(net.zin(np.array(zpts)), dtype=complex)
        out["_gamma"] = gam
        return out, rl.astype(np.float32), loss.astype(np.float32), zin

    @property
    def n(self) -> int:
        return len(self.summaries)

    def run(self, count: int, keep_traces: bool = True) -> None:
        """Run ``count`` more trials."""
        for _ in range(count):
            fac = mc_draw_factors(self.tol, self.dist, self.rng)
            s, rl, loss, zin = self._evaluate(apply_factors(self.net, self.parts, fac))
            self.gammas.append(s.pop("_gamma").astype(np.complex64))
            self.summaries.append(s)
            self.factors.append(fac)
            self.zins.append(zin)
            if keep_traces:
                self.runs["RL"].append(rl)
                self.runs["LOSS"].append(loss)

    # ---- results
    def passes(self, rl_spec: Optional[float] = None, loss_spec: Optional[float] = None):
        """Boolean array: trials meeting the specs (RL ≥ rl_spec, loss ≤ loss_spec),
        over the band when one is set, else at f0.  None when no spec is given."""
        if rl_spec is None and loss_spec is None:
            return None
        ok = np.ones(self.n, dtype=bool)
        for i, t in enumerate(self.summaries):
            rl = t["worst_rl"] if self.band else t["rl_f0"]
            lo = t["worst_loss"] if self.band else t["loss_f0"]
            if rl_spec is not None and not rl >= rl_spec:
                ok[i] = False
            if loss_spec is not None and not lo <= loss_spec:
                ok[i] = False
        return ok

    def _where(self) -> str:
        if self.band:
            s = self.unit_scale
            return f"over {self.band[0] / s:.6g} – {self.band[1] / s:.6g} {self.unit}"
        return "at f₀"

    def statistics(self, rl_spec: Optional[float] = None, loss_spec: Optional[float] = None) -> str:
        """Text table of the spread of the key results over all trials."""
        if not self.summaries:
            return ""
        nom = self.nominal
        u, sc = self.unit, self.unit_scale
        dist = dict(MC_DISTRIBUTIONS)[self.dist]
        pt = self.tol[:self.n_parts]
        if pt.size == 0:
            tol_txt = "no parts varied"
        else:
            tol_txt = (f"±{100 * pt[0]:g} % on every part" if np.all(pt == pt[0])
                       else f"±{100 * pt.min():g} to ±{100 * pt.max():g} % per part")
        bp = self.parts[self.n_parts:]
        if bp:
            tol_txt += "; board " + ", ".join(
                f"{p.ref} ±{100 * t:g} %" for p, t in zip(bp, self.tol[self.n_parts:]))
        lines = [f"{self.title}: {self.n} trials, {dist}, {tol_txt}"
                 + (f", seed {self.seed}" if self.seed is not None else ""), "",
                 f"{'':28}{'nominal':>10}{'mean':>10}{'σ':>9}{'min':>10}{'max':>10}"]

        def row(name, key, freq=False, idx=None):
            if idx is None:
                vals = np.array([t[key] for t in self.summaries if t[key] is not None], dtype=float)
                n0 = nom[key]
            else:
                vals = np.array([t["markers"][idx] for t in self.summaries], dtype=float)
                n0 = nom["markers"][idx]
            if freq:
                vals = vals / sc
                n0 = None if n0 is None else n0 / sc
            missing = self.n - vals.size
            if vals.size == 0 or n0 is None:
                lines.append(f"{name:28}{'not found in the sweep':>49}")
                return
            fmt = (lambda v: f"{v:10.5g}") if freq else (
                lambda v: f"{'> 99':>10}" if v > 99 else f"{v:10.3f}")
            sd = vals.std(ddof=1) if vals.size > 1 else 0.0
            txt = f"{name:28}{fmt(n0)}{fmt(vals.mean())}{sd:9.4g}{fmt(vals.min())}{fmt(vals.max())}"
            if freq and n0:
                txt += f"  ({(vals.min() / n0 - 1) * 100:+.2f} / {(vals.max() / n0 - 1) * 100:+.2f} %)"
            lines.append(txt)
            if missing:
                lines.append(f"{'':28}({missing} trial{'s' if missing != 1 else ''} without it, excluded)")

        row(f"Best-match frequency ({u})", "f_match", freq=True)
        lvl = f"{self.rl_level:g}"
        row(f"Lower RL={lvl} dB edge ({u})", "edge_lo", freq=True)
        row(f"Upper RL={lvl} dB edge ({u})", "edge_hi", freq=True)
        row(f"RL≥{lvl} dB bandwidth ({u})", "bw", freq=True)
        row("Return loss at f₀ (dB)", "rl_f0")
        row("Total loss at f₀ (dB)", "loss_f0")
        if self.band:
            row("Worst RL in band (dB)", "worst_rl")
            row("Worst loss in band (dB)", "worst_loss")
            lines.append(f"{'':28}(band: {self._where()[5:]})")
        if self.marker_labels:
            lines += ["", "At the markers (nominal frequencies):"]
            for mm, label in enumerate(self.marker_labels):
                head = f"{label} {self.marker_freqs[mm] / sc:.5g} {u} "
                row(f"{head}RL (dB)", None, idx=(mm, 0))
                row(f"{' ' * len(head)}loss (dB)", None, idx=(mm, 1))
        ok = self.passes(rl_spec, loss_spec)
        if ok is not None:
            spec = " and ".join(([f"RL ≥ {rl_spec:g} dB"] if rl_spec is not None else [])
                                + ([f"loss ≤ {loss_spec:g} dB"] if loss_spec is not None else []))
            nom_rl = nom["worst_rl"] if self.band else nom["rl_f0"]
            nom_lo = nom["worst_loss"] if self.band else nom["loss_f0"]
            nom_ok = ((rl_spec is None or nom_rl >= rl_spec)
                      and (loss_spec is None or nom_lo <= loss_spec))
            n_ok = int(ok.sum())
            lines += ["", f"Yield: {100 * n_ok / self.n:.1f} % of trials ({n_ok} of {self.n}) have "
                          f"{spec} {self._where()} (nominal {'meets' if nom_ok else 'fails'} it)"]
        return "\n".join(lines)


# ---------------------------------------------------------------- sensitivity
def _lsq_metric(X, y, keep):
    """Least-squares fit of y to the part deviations X (rows kept): slope b, variance
    terms, share, R² and the σ of y (as in RF Filter Designer)."""
    Xk, yk = X[keep], y[keep]
    Xc = Xk - Xk.mean(axis=0)
    yc = yk - yk.mean()
    b, *_ = np.linalg.lstsq(Xc, yc, rcond=None)
    var_y = float(yc @ yc) / (yk.size - 1)
    var_x = (Xc * Xc).sum(axis=0) / (yk.size - 1)
    res = yc - Xc @ b
    r2 = 1.0 - float(res @ res) / float(yc @ yc) if var_y > 0 else 0.0
    terms = b * b * var_x
    total = terms.sum() + float(res @ res) / (yk.size - 1)
    share = terms / total if total > 0 else np.zeros_like(b)
    return b, var_x, share, r2, math.sqrt(var_y), int(yk.size)


FREQ_METRICS = (("f_match", "Best-match freq"), ("edge_lo", "Lower RL edge"),
                ("edge_hi", "Upper RL edge"), ("bw", "RL bandwidth"))
LOSS_METRICS = (("loss_f0", "Loss at f₀"), ("worst_loss", "Worst loss in band"))


def mc_sensitivity(run: MonteCarloRun) -> Optional[dict]:
    """Component sensitivities from the trials of a run.

    Each result y is fitted by least squares to all part deviations at once,
    y ≈ y0 + Σ b_i δ_i (δ_i = x_i/x_i,nom − 1); a part's share of the spread
    is b_i² var(δ_i) / (Σ_j b_j² var(δ_j) + residual variance).  Frequencies
    get a normalised slope (∂f/f)/(∂x/x) in %/%; levels are in dB per +1 %.

    The reflection is fitted as the complex Γ (at f0, or at every band
    frequency), not as a return loss: near a match |Γ| is V-shaped in every
    part value, which no linear fit can follow.  Its "slope" is the rms |∂Γ|
    for +1 % on the part, in dB.  Returns None if there are too few trials."""
    if run is None or run.n < len(run.parts) + MC_SENS_MIN_EXTRA:
        return None
    X = np.array(run.factors, dtype=float) - 1.0
    out = {"parts": [(p.ref, p.kind, p.desc) for p in run.parts], "n": run.n, "metrics": {}}
    nom = run.nominal
    need = len(run.parts) + MC_SENS_MIN_EXTRA
    sc, u = run.unit_scale, run.unit
    for key, label in FREQ_METRICS:
        raw = [t[key] for t in run.summaries]
        keep = np.array([v is not None for v in raw])
        y0 = nom[key]
        if y0 is None or keep.sum() < need:
            continue
        y = np.array([v if v is not None else np.nan for v in raw], dtype=float)
        b, var_x, share, r2, sig, n = _lsq_metric(X, y, keep)
        slope = b / y0
        lc = np.array([k in ("L", "C", "theta") for _, k, _ in out["parts"]])
        out["metrics"][key] = dict(effect=np.abs(b) * np.sqrt(var_x) / sc, effect_unit=u,
                                   label=label, unit="%/%", slope=slope, share=share, r2=r2,
                                   sigma=sig / sc, n=n, sum_slope=float(slope[lc].sum()),
                                   trace="RL", kind="freq")
    for key, label in LOSS_METRICS:
        raw = [t[key] for t in run.summaries]
        if nom[key] is None:
            continue
        y = np.array([v if v is not None else np.nan for v in raw], dtype=float)
        keep = np.isfinite(y)
        if keep.sum() < need:
            continue
        b, var_x, share, r2, sig, n = _lsq_metric(X, y, keep)
        out["metrics"][key] = dict(effect=np.abs(b) * np.sqrt(var_x), effect_unit="dB",
                                   label=label, unit="dB/%", slope=b * 0.01, share=share, r2=r2,
                                   sigma=sig, n=n, sum_slope=None, trace="LOSS", kind="loss")
    if len(run.gammas) == run.n:
        Y = np.array(run.gammas, dtype=complex)
        Xc = X - X.mean(axis=0)
        Yc = Y - Y.mean(axis=0)
        G, *_ = np.linalg.lstsq(Xc, Yc, rcond=None)
        var_x = (Xc * Xc).sum(axis=0) / (run.n - 1)
        tot = float(np.sum(np.abs(Yc) ** 2)) / (run.n - 1)
        res = Yc - Xc @ G
        contrib = (np.abs(G) ** 2).sum(axis=1) * var_x
        g_rms = np.sqrt((np.abs(G) ** 2).mean(axis=1))
        eff_lin = np.sqrt(contrib / Y.shape[1])
        label = "Γ in band" if run.band else "Γ at f₀"
        out["metrics"]["gamma"] = dict(
            effect=20 * np.log10(np.maximum(eff_lin, 1e-12)), effect_unit="dB rms",
            label=label, unit="dB",
            share=(contrib / (contrib.sum() + float(np.sum(np.abs(res) ** 2)) / (run.n - 1))
                   if tot > 0 else 0 * contrib),
            slope=20 * np.log10(np.maximum(g_rms * 0.01, 1e-12)),
            r2=(1.0 - float(np.sum(np.abs(res) ** 2)) / float(np.sum(np.abs(Yc) ** 2))
                if tot > 0 else 0.0),
            sigma=20 * math.log10(max(math.sqrt(tot / Y.shape[1]), 1e-12)), n=run.n,
            sum_slope=None, trace="RL", kind="gamma")
    return out


def mc_sens_keys(sens, view: str) -> List[str]:
    if not sens:
        return []
    m = sens["metrics"]
    freq = [k for k, _ in FREQ_METRICS if k in m and k != "bw"]
    loss = [k for k, _ in LOSS_METRICS if k in m]
    keys = {"freq": freq + ["gamma"], "loss": loss + ["gamma"],
            "all": freq + (["bw"] if "bw" in m else []) + loss + ["gamma"]}[view]
    return [k for k in keys if k in m]


def mc_sensitivity_text(sens) -> str:
    """Text table of mc_sensitivity() results."""
    if not sens or not sens["metrics"]:
        return ""
    m = sens["metrics"]
    keys = mc_sens_keys(sens, "all")
    w = 21
    lines = [f"Component sensitivity, {sens['n']} trials: each result fitted to all part "
             "deviations at once.",
             "slope: %/% for a frequency, dB per +1 % for a loss; for Γ, the rms reflection "
             "that +1 % adds.",
             "share: the part's fraction of the result's variance (for Γ, of the mean square "
             "change in Γ).", "",
             f"{'':18}" + "".join(f"{m[k]['label']:>{w}}" for k in keys),
             f"{'Part':18}" + "".join(f"{'slope':>14}{'share':>7}" for k in keys)]
    for p, (ref, kind, desc) in enumerate(sens["parts"]):
        row = f"{ref:7}{desc[:11]:11}"
        for k in keys:
            big = m[k]["share"][p] == np.max(m[k]["share"])
            sl = (f"{m[k]['slope'][p]:14.1f}" if k == "gamma" else f"{m[k]['slope'][p]:+14.4f}")
            row += f"{sl}{100 * m[k]['share'][p]:6.1f}{'*' if big else ' '}"
        lines.append(row)
    lines.append(f"{'σ of result':18}" + "".join(
        f"{m[k]['sigma']:>14.4g}{m[k]['effect_unit'] if k != 'gamma' else 'dB':>7}" for k in keys))
    lines.append(f"{'Fit R²':18}" + "".join(f"{m[k]['r2']:>14.3f}{'':7}" for k in keys))
    sums = [m[k]["sum_slope"] for k in keys]
    if any(v is not None for v in sums):
        lines.append(f"{'Σ slope (L,C,θ)':18}" + "".join(
            (f"{v:+14.3f}" if v is not None else f"{'':14}") + f"{'':7}" for v in sums))
    lines += ["", "* = largest contributor. The shares of a result add up to about its R².",
              "Σ slope of a frequency over the L, C and θ parts should be close to −1: all of them "
              "1 % high", "move every frequency 1 % down (with a frequency-independent load and "
              "source)."]
    if "gamma" in m:
        lines.append("σ of Γ is the rms change in Γ (over the band, or at f₀), in dB.")
    low = [m[k]["label"] for k in keys if m[k]["r2"] < 0.9]
    if low:
        lines.append(f"R² < 0.9 for {', '.join(low)}: at these tolerances the result is clearly")
        lines.append("non-linear in the part values, so the shares are approximate.")
    top = []
    for k in keys:
        order = np.argsort(m[k]["share"])[::-1][:3]
        top.append(f"{m[k]['label']}: " + ", ".join(
            f"{sens['parts'][i][0]} {100 * m[k]['share'][i]:.0f} %" for i in order))
    lines += ["", "Largest contributors —"] + [f"  {t}" for t in top]
    return "\n".join(lines)


def _sens_value_text(m, k, value, v):
    if value == "share":
        return f"{100 * v:.1f} %"
    if value == "slope":
        return f"{v:.0f} dB" if k == "gamma" else f"{v:+.3f} {m['unit']}"
    if k == "gamma":
        return f"{v:.0f} dB"
    return f"{v:.3g} {m['effect_unit']}"


def mc_draw_sensitivity(fig, sens, title: Optional[str] = None, view: str = "freq",
                        value: str = "effect") -> None:
    """Bar charts of the sensitivities, one panel per result (rounded bars on a light
    track, scaled to the largest part, with the value at the right)."""
    fig.clear()
    if not sens or not sens["metrics"]:
        ax = fig.add_subplot(111)
        ax.axis("off")
        ax.text(0.5, 0.5, "Run more trials to see the sensitivities\n"
                          f"(at least the number of parts + {MC_SENS_MIN_EXTRA}).",
                ha="center", va="center", fontsize=11, color="#555")
        return
    keys = mc_sens_keys(sens, view)
    if not keys:
        ax = fig.add_subplot(111)
        ax.axis("off")
        ax.text(0.5, 0.5, "Nothing to show for this view (set a band for the band results).",
                ha="center", va="center", fontsize=11, color="#555")
        return
    axes = fig.subplots(1, len(keys), sharey=True, squeeze=False)[0]
    refs = [p[0] for p in sens["parts"]]
    n = len(refs)
    y = np.arange(n)
    fig_h = fig.get_size_inches()[1] * fig.dpi
    lw = float(np.clip(0.45 * fig_h / (n + 3), 3.0, 11.0))
    for ax, k in zip(axes, keys):
        m = sens["metrics"][k]
        color = MC_TRACE_COLORS[m["trace"]]
        raw = np.asarray(m[value], dtype=float)
        mag = 10 ** (raw / 20) if (k == "gamma" and value in ("slope", "effect")) else np.abs(raw)
        top = float(mag.max()) or 1.0
        frac = mag / top
        big = int(np.argmax(mag))
        for yi in y:
            ax.plot([0, 1], [yi, yi], color="#e6eaf0", lw=lw, solid_capstyle="round", zorder=1)
            if frac[yi] > 0:
                ax.plot([0, max(frac[yi], 1e-3)], [yi, yi], color=color, lw=lw,
                        solid_capstyle="round", zorder=2, alpha=1.0 if yi == big else 0.8)
            ax.annotate(_sens_value_text(m, k, value, raw[yi]), (1.0, yi),
                        xytext=(lw / 2 + 4, 0), textcoords="offset points", va="center",
                        ha="left", fontsize=7.5, color="#333",
                        fontweight="bold" if yi == big else "normal")
        ax_px = ax.get_position().width * fig.get_size_inches()[0] * fig.dpi
        text_px = 82 + lw
        ax.set_xlim(-lw / max(ax_px - text_px, 40), 1 + text_px / max(ax_px - text_px, 40))
        ax.set_ylim(n - 0.4, -0.6)
        for side in ("top", "right", "bottom", "left"):
            ax.spines[side].set_visible(False)
        ax.set_xticks([])
        ax.tick_params(axis="y", length=0, labelsize=8.5)
        if value == "effect":
            sig = (f"total σ {m['sigma']:.3g} {m['effect_unit']}" if k != "gamma"
                   else f"total rms ΔΓ {m['sigma']:.1f} dB")
        else:
            sig = f"R² = {m['r2']:.2f}"
        ax.set_title(f"{m['label']}\n{sig}", fontsize=8.5 if len(keys) > 3 else 9, color=color,
                     loc="left")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(refs)
    for lab in axes[0].get_yticklabels():
        lab.set_color("#1f4e9c")
        lab.set_fontweight("bold")
    fig.suptitle((f"{title} — component sensitivity" if title else "Component sensitivity")
                 + f", {sens['n']} trials", fontsize=10)
    notes = {"effect": "Effect: the 1σ change each part causes on its own (Γ: the rms change).",
             "share": "Share: each part's fraction of the variance of the result.",
             "slope": "Slope: change for +1 % on the part (Γ: the reflection a 1 % error adds)."}
    fig.text(0.5, 0.005, notes[value] + "  Bars: relative to the largest part.",
             ha="center", va="bottom", fontsize=7.5, color="#555")


# ---------------------------------------------------------------- plots
def mc_add_collection(ax, x, ys, color) -> None:
    """Add trial curves (already in plot units) to an axes as one LineCollection."""
    from matplotlib.collections import LineCollection
    if len(ys) == 0:
        return
    arr = np.asarray(ys, dtype=float)
    segs = np.stack([np.broadcast_to(x, arr.shape), arr], axis=-1)
    ax.add_collection(LineCollection(segs, colors=color, linewidths=0.6, alpha=0.35, zorder=3),
                      autolim=False)


def mc_draw_curves(fig, run: MonteCarloRun, panels=("RL", "LOSS"), extremes: bool = False,
                   log_x: bool = False, rl_spec=None, loss_spec=None, running: bool = False) -> dict:
    """Trial curves (or their min/max envelope) with the nominal on top.
    Returns {panel key: axes} so trials can be added while running."""
    fig.clear()
    sc = run.unit_scale
    x = run.f / sc
    axes = fig.subplots(len(panels), 1, sharex=True, squeeze=False)[:, 0]
    out = dict(zip(panels, axes))
    n = run.n
    show_ext = extremes and n > 0 and not running
    from matplotlib.lines import Line2D
    for i, (key, ax) in enumerate(out.items()):
        ax.grid(True, which="both", alpha=0.3)
        if log_x:
            ax.set_xscale("log")
        ax.set_xlim(x[0], x[-1])
        color = MC_TRACE_COLORS[key]
        runs = run.runs[key]
        nom = run.nominal_traces[key].astype(float)
        if key == "RL":
            ax.set_ylabel("Return loss (dB)")
            ax.set_ylim(40, 0)
            ax.axhline(run.rl_level, color="#7b8794", lw=0.8, ls=":")
            if rl_spec is not None:
                ax.axhline(rl_spec, color="#b91c1c", lw=1.0, ls="--")
        else:
            ax.set_ylabel("Total loss (dB)")
            pool = [nom]
            if runs:
                with np.errstate(all="ignore"):
                    pool.append(np.nanmax(np.array(runs, dtype=float), axis=0))
            top = float(np.nanmax(np.concatenate(pool))) if pool else 1.0
            ax.set_ylim(min(max(top * 1.05, 0.5), 40.0), 0)      # 0 dB at the top
            if loss_spec is not None:
                ax.axhline(loss_spec, color="#b91c1c", lw=1.0, ls="--")
        if run.band:
            ax.axvspan(run.band[0] / sc, run.band[1] / sc, color="#16a34a", alpha=0.08, lw=0)
        ax.axvline(run.f0 / sc, color="#7b8794", lw=0.8, ls="--")
        if runs:
            ys = np.array(runs, dtype=float)
            if show_ext:
                with np.errstate(all="ignore"):
                    lo, hi = np.nanmin(ys, axis=0), np.nanmax(ys, axis=0)
                ax.fill_between(x, lo, hi, color=color, alpha=0.12, linewidth=0)
                ax.plot(x, lo, color=color, lw=1.1)
                ax.plot(x, hi, color=color, lw=1.1)
            else:
                mc_add_collection(ax, x, ys[:MC_MAX_DRAWN], color)
        ax.plot(x, nom, color=MC_NOM_COLOR, lw=1.7, zorder=5)
        if i == 0:
            handles = [Line2D([], [], color=MC_NOM_COLOR, lw=1.7, label="nominal")]
            if n or running:
                handles.append(Line2D([], [], color=color, lw=1.1,
                                      label="min / max" if show_ext else "Monte Carlo trials"))
            ax.legend(handles=handles, loc="lower right", fontsize=8)
            title = run.title
            if n:
                title += f" — {n} trial{'s' if n != 1 else ''}"
                if show_ext:
                    title += " (extremes)"
                elif n > MC_MAX_DRAWN:
                    title += f" (first {MC_MAX_DRAWN} drawn)"
            ax.set_title(title, fontsize=11, fontweight="bold")
            ok = run.passes(rl_spec, loss_spec)
            if ok is not None and n:
                y_all = 100 * float(ok.mean())
                col = "#008a00" if y_all >= 99.95 else ("#d00000" if y_all < 90 else "#b06000")
                t = ax.text(1.0, 1.012, f"Yield {y_all:.1f} %", transform=ax.transAxes,
                            ha="right", va="bottom", fontsize=9, fontweight="bold", color=col,
                            zorder=8, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=col, lw=1.0))
                t.set_in_layout(False)
    axes[-1].set_xlabel(f"Frequency ({run.unit})")
    return out


def mc_add_curves(axes: dict, run: MonteCarloRun, first: int, last: int) -> None:
    """Add trials first..last−1 to the curve axes while running."""
    last = min(last, MC_MAX_DRAWN)
    if last <= first:
        return
    x = run.f / run.unit_scale
    for key, ax in axes.items():
        runs = run.runs[key][first:last]
        if runs:
            mc_add_collection(ax, x, np.array(runs, dtype=float), MC_TRACE_COLORS[key])


def mc_draw_zin_cloud(fig, run: MonteCarloRun, z0: float = 50.0, rl_spec=None) -> None:
    """Smith chart with every trial's Zin at f0 (and at the band edges), the nominal
    Zin and the match target ZS*, plus the RL-spec circle about ZS*."""
    fig.clear()
    ax = fig.add_subplot(111)
    sc = SmithChart(ax, z0)
    sc.draw_grid()
    zs = complex(run.net.zs)
    if rl_spec is not None and rl_spec > 0:
        rho = 10 ** (-rl_spec / 20)
        try:
            g = vswr_circle((1 + rho) / (1 - rho), z0, zs)
            ax.plot(g.real, g.imag, color="#b91c1c", lw=1.2, ls="--", zorder=3,
                    label=f"RL = {rl_spec:g} dB")
        except ValueError:
            pass
    labels = ["f₀"] + ([f"band start {run.band[0] / run.unit_scale:.5g} {run.unit}",
                         f"band stop {run.band[1] / run.unit_scale:.5g} {run.unit}"]
                        if run.band else [])
    colors = ["#c0392b", "#7c3aed", "#0f766e"]
    if run.zins:
        Z = np.array(run.zins)
        for j, lab in enumerate(labels):
            g = gamma_from_z(Z[:, j], z0)
            ax.plot(g.real, g.imag, ".", ms=3, color=colors[j], alpha=0.35, zorder=4,
                    label=f"Zin at {lab}")
    for j, lab in enumerate(labels):
        g = gamma_from_z(run.nominal_zin[j], z0)
        ax.plot(g.real, g.imag, "o", ms=7, mfc="white", mec=MC_NOM_COLOR, mew=2, zorder=6)
    gt = gamma_from_z(np.conj(zs), z0)
    ax.plot(gt.real, gt.imag, "*", ms=12, color="#16a34a", zorder=7, label="target ZS*")
    ax.legend(loc="lower left", fontsize=8, framealpha=0.9)
    ax.set_title(f"{run.title} — Zin of {run.n} trials" if run.n else f"{run.title} — nominal Zin",
                 fontsize=11, fontweight="bold")


# ============================================================================
# discontinuities.py
# ============================================================================
# Microstrip discontinuity models and network expansion.
#
# Width step (Gupta, Garg & Bahl; as in the Qucs technical documentation)
#     Equivalent circuit: series L1, shunt Cs, series L2, with
#         Cs [pF] = √(W1·W2[m²]) · ((10.1·log εr + 2.33)·W1/W2 − 12.6·log εr − 3.17)
#         Ls/h [nH/m] = 40.5·(W1/W2 − 1) − 75·log(W1/W2) + 0.2·(W1/W2 − 1)²
#         L1,2 = Ls · Lw1,2/(Lw1 + Lw2),  Lw = Zc·√εeff / c0  (per-unit-length L)
#     with W1 > W2.  Stated validity: Cs for εr ≤ 10 and 1.5 ≤ W1/W2 ≤ 3.5;
#     Ls for W1/W2 ≤ 5.  Outside these ranges the values are clamped to ≥ 0
#     and used as estimates.
#
# T-junction (Hammerstad, 1975), for a shunt stub (arm 2) on main arms a, b
#     D = η0·h/(Zc·√εeff)        equivalent parallel-plate width
#     fp = 0.4·Zc/(μ0·h)         first higher-order-mode frequency
#     d_x = 0.055·D2·(Zx/Z2)·(1 − 2·(Zx/Z2)·(f/fp_x)²)   main-arm plane shift
#     d_2 = √(Da·Db)·(0.5 − R·(0.05 + 0.7·e^(−1.6R) + 0.25·R·Q − 0.17·ln R)),
#           R = √(Za·Zb)/Z2,  Q = f²/(fp_a·fp_b)          stub-arm plane shift
#     T_x² = 1 − π·(f/fp_x)²·((Zx/Z2)²/12 + (0.5 − d_2/D_x)²)   arm transformers
#     The junction shunt susceptance B_T is NOT included: its published
#     expression could not be verified, and it is small when D ≪ λ.
#
# How these enter the simulation
#     Design convention: main-line lengths run centre-to-centre between
#     junctions, and stub lengths are measured from the main-line centreline
#     (the ideal junction point).  With discontinuities on:
#     * "model": the drawn lengths are the design lengths.  The junction
#       effectively shortens the main arms by d_x and the stub by d_2, adds
#       the arm transformers, and every width step adds its L–C–L.  This
#       shows what an uncompensated layout does.
#     * "compensate": the drawn lengths are lengthened by d_x / d_2, so only
#       the transformers and the step L–C–L remain.  The same lengths are
#       used by the layout export.

MODES = ("off", "model", "compensate")


# ---------------------------------------------------------------- step
def step_model(sub, w1: float, w2: float, f0: float) -> Tuple[float, float, float]:
    """(L_side1, Cs, L_side2) in H, F, H for a step from width w1 to w2."""
    wide, narrow = (w1, w2) if w1 >= w2 else (w2, w1)
    r = wide / narrow
    if r < 1 + 1e-6:
        return 0.0, 0.0, 0.0
    le = math.log10(sub.er)
    cs = math.sqrt(wide * narrow) * ((10.1 * le + 2.33) * r - 12.6 * le - 3.17) * 1e-12
    ls = sub.h * (40.5 * (r - 1) - 75 * math.log10(r) + 0.2 * (r - 1) ** 2) * 1e-9
    cs, ls = max(cs, 0.0), max(ls, 0.0)

    def lw(w):
        return float(sub.zc(w, f0)) * math.sqrt(float(sub.eeff(w, f0))) / C0

    l1w, l2w = lw(w1), lw(w2)
    return ls * l1w / (l1w + l2w), cs, ls * l2w / (l1w + l2w)


# ---------------------------------------------------------------- tee
def _d_fp(sub, w, f0):
    zc = float(sub.zc(w, f0))
    ef = float(sub.eeff(w, f0))
    return ETA0 * sub.h / (zc * math.sqrt(ef)), 0.4 * zc / (MU0 * sub.h), zc


def tee_model(sub, wa: float, wb: float, w2: float, f0: float):
    """Hammerstad T-junction parameters at f0:
    (d_a, d_b, d_2, coeff_a, coeff_b) where T_x²(f) = 1 − coeff_x·f²."""
    da_, fpa, za = _d_fp(sub, wa, f0)
    db_, fpb, zb = _d_fp(sub, wb, f0)
    d2_, _, z2 = _d_fp(sub, w2, f0)
    f = f0
    shift_a = 0.055 * d2_ * (za / z2) * (1 - 2 * (za / z2) * (f / fpa) ** 2)
    shift_b = 0.055 * d2_ * (zb / z2) * (1 - 2 * (zb / z2) * (f / fpb) ** 2)
    r = math.sqrt(za * zb) / z2
    q = f * f / (fpa * fpb)
    shift_2 = math.sqrt(da_ * db_) * (0.5 - r * (0.05 + 0.7 * math.exp(-1.6 * r) + 0.25 * r * q
                                                  - 0.17 * math.log(r)))
    coeff_a = math.pi / fpa ** 2 * ((za / z2) ** 2 / 12 + (0.5 - shift_2 / da_) ** 2)
    coeff_b = math.pi / fpb ** 2 * ((zb / z2) ** 2 / 12 + (0.5 - shift_2 / db_) ** 2)
    return shift_a, shift_b, shift_2, coeff_a, coeff_b


# ---------------------------------------------------------------- expansion
def _is_ms_line(e) -> bool:
    return e is not None and e.kind == "line" and e.sub is not None and getattr(e.sub, "kind", "") == "microstrip"


def _is_ms_shunt_stub(e) -> bool:
    return (e is not None and e.kind == "shunt" and e.stub is not None and e.sub is not None
            and getattr(e.sub, "kind", "") == "microstrip")


def junction_info(elements, f0: float):
    """For each microstrip shunt stub (by index): (index_load_side_line,
    index_source_side_line, d_load, d_source, d_stub, coeff_load, coeff_source).
    Missing neighbour lines use the stub's own width for the main arm."""
    out = {}
    for i, e in enumerate(elements):
        if not _is_ms_shunt_stub(e):
            continue
        sub = e.sub
        w2 = e.geometry(f0)[0]
        il = i - 1 if i - 1 >= 0 and _is_ms_line(elements[i - 1]) else None
        is_ = i + 1 if i + 1 < len(elements) and _is_ms_line(elements[i + 1]) else None
        wl = elements[il].geometry(f0)[0] if il is not None else (
            elements[is_].geometry(f0)[0] if is_ is not None else w2)
        ws = elements[is_].geometry(f0)[0] if is_ is not None else wl
        da, db, d2, ca, cb = tee_model(sub, wl, ws, w2, f0)
        out[i] = (il, is_, da, db, d2, ca, cb)
    return out


def expand(elements, f0: float, mode: Optional[str]) -> List:
    """Simulation element list with discontinuities inserted (see module doc)."""
    if mode not in ("model", "compensate"):
        return list(elements)

    els = list(elements)
    jinfo = junction_info(els, f0)
    # plane shifts → physical length changes (only in "model" mode)
    dl = [0.0] * len(els)
    if mode == "model":
        for i, (il, is_, da, db, d2, _, _) in jinfo.items():
            dl[i] -= d2
            if il is not None:
                dl[il] -= da
            if is_ is not None:
                dl[is_] -= db
    els = [replace(e, dlen=(e.dlen or 0.0) + d) if d else e for e, d in zip(els, dl)]

    out: List = []
    for i, e in enumerate(els):
        if i in jinfo:
            il, is_, *_rest, ca, cb = jinfo[i]
            out.append(Element(XFMR, 0.0, xfmr=(ca, False)))  # load-side arm: z → n_a²·z
            out.append(e)
            out.append(Element(XFMR, 0.0, xfmr=(cb, True)))   # source-side arm: z → z/n_b²
        else:
            out.append(e)
        # width step to the next element (towards the source)
        nxt = els[i + 1] if i + 1 < len(els) else None
        if _is_ms_line(e) and _is_ms_line(nxt) and not (e.group and e.group == nxt.group):
            w1, w2 = e.geometry(f0)[0], nxt.geometry(f0)[0]
            if abs(w1 / w2 - 1) > 1e-3:
                l1, cs, l2 = step_model(e.sub, w1, w2, f0)
                w = 2 * math.pi * f0
                if l1 > 0:
                    out.append(Element(SERIES, w * l1, part_value=l1))
                if cs > 0:
                    out.append(Element(SHUNT, w * cs, part_value=cs))
                if l2 > 0:
                    out.append(Element(SERIES, w * l2, part_value=l2))
    return out


def layout_extensions(elements, f0: float, mode: Optional[str]):
    """Physical length additions (m) per element index that the layout should
    draw: in 'compensate' mode the plane shifts are added back."""
    ext = [0.0] * len(elements)
    if mode != "compensate":
        return ext
    for i, (il, is_, da, db, d2, _, _) in junction_info(elements, f0).items():
        ext[i] += d2
        if il is not None:
            ext[il] += da
        if is_ is not None:
            ext[is_] += db
    return ext


# ============================================================================
# layout.py
# ============================================================================
# Physical layout of planar (microstrip / stripline) matching networks and
# export to DXF (R12), Gerber RS-274X and Excellon drill files.
#
# Geometry conventions (consistent with the simulation)
# * The signal path runs along +x from the source port (P1, x < 0) to the load
#   port (P2).  Coordinates are in metres internally and millimetres in files.
# * Series line sections are rectangles, w × ℓ, laid end to end.  A main-line
#   length is measured centre-to-centre between junctions.
# * A shunt stub is a rectangle perpendicular to the main line, centred on the
#   junction.  Its electrical length is counted from the main-line centreline,
#   so the conductor drawn beyond the main-line edge is
#       ℓ_draw = ℓ (+ T-junction plane shift in 'compensate' mode) − w_main/2 (− Δl for an open stub).
#   A short-circuited stub ends in a via to the ground plane.
# * A tapered line is drawn as one stepped polygon, exactly as simulated.
# * Lumped parts get 0603-style pads (0.9 × 0.95 mm, 0.6 mm gap).  Shunt
#   parts go from the line to a grounded pad with a via.
# * 50 Ω (chart-Z0) feed lines of length ``feed_len`` are added at both
#   ports, and the board outline is the bounding box plus a margin.
# * Not laid out: series stubs on microstrip/stripline (not realisable),
#   and CPW or coax (not supported).

class LayoutError(ValueError):
    pass


@dataclass
class Shape:
    kind: str                       # "poly", "via", "text"
    layer: str = "COPPER"
    points: List[Tuple[float, float]] = field(default_factory=list)
    center: Tuple[float, float] = (0.0, 0.0)
    pad_d: float = 0.0              # via copper pad diameter
    drill_d: float = 0.0            # via drill diameter
    text: str = ""
    height: float = 0.5e-3


@dataclass
class Layout:
    shapes: List[Shape]
    outline: Tuple[float, float, float, float]       # xmin, ymin, xmax, ymax (m)
    warnings: List[str]
    description: str = ""

    @property
    def size_mm(self) -> Tuple[float, float]:
        x0, y0, x1, y1 = self.outline
        return (x1 - x0) * 1e3, (y1 - y0) * 1e3


def _rect(x0, y0, x1, y1, layer="COPPER") -> Shape:
    return Shape("poly", layer, [(x0, y0), (x1, y0), (x1, y1), (x0, y1)])


PAD_L, PAD_W, PAD_GAP = 0.9e-3, 0.95e-3, 0.6e-3
VIA_DRILL, VIA_PAD = 0.4e-3, 0.8e-3


def build_layout(net: MatchNetwork, z_feed: float = 50.0, feed_len: float = 3e-3,
                 margin: float = 2e-3, disc_mode: Optional[str] = None, sub=None) -> Layout:
    """``sub`` supplies the line model for networks without lines (lumped
    parts on a microstrip board); otherwise the lines' own model is used."""
    els_ls = net.elements                         # load → source
    if any(e.is_special for e in els_ls):
        raise LayoutError("Transformers and S-parameter blocks have no footprint: "
                          "layout export covers lines, stubs and 0603 L/C parts only.")
    subs = {type(e.sub) for e in els_ls if e.sub is not None}
    sub = next((e.sub for e in els_ls if e.sub is not None), sub)
    if sub is None:
        raise LayoutError("Layout needs physical lines: choose a microstrip or stripline line model.")
    if not getattr(sub, "planar", False) or getattr(sub, "kind", "") == "cpw":
        raise LayoutError(f"Layout export supports microstrip and stripline only (not {sub.label}).")
    if len(subs) > 1:
        raise LayoutError("All lines must use the same line model.")
    f0 = net.f0
    warnings: List[str] = []
    ext_ls = layout_extensions(els_ls, f0, disc_mode)
    n = len(els_ls)
    order = list(range(n))[::-1]                  # indices in source → load order
    shapes: List[Shape] = []
    w_feed = sub.width_for_zc(z_feed, f0)

    def width(e):
        return e.geometry(f0)[0] if e.is_distributed else None

    def main_width_near(k):
        """Width of the main conductor around source→load position k."""
        cands = []
        for j in (k - 1, k + 1):
            if 0 <= j < n:
                e = els_ls[order[j]]
                if e.kind == LINE:
                    cands.append(width(e))
        return max(cands) if cands else w_feed

    # source feed
    x = 0.0
    shapes.append(_rect(-feed_len, -w_feed / 2, 0.0, w_feed / 2))
    shapes.append(Shape("text", "LABELS", center=(-feed_len, w_feed / 2 + 0.4e-3), text="P1 (source)"))
    side = 1
    last_stub_x = None
    prev_kind = None
    w_prev = w_feed
    for k, i in enumerate(order):
        e = els_ls[i]
        if prev_kind == SHUNT and e.kind == SHUNT:     # keep adjacent shunt parts apart
            gap = 1.5 * PAD_W
            shapes.append(_rect(x, -w_prev / 2, x + gap, w_prev / 2))
            x += gap
        if e.kind == LINE:
            w, length = e.geometry(f0)
            length += ext_ls[i]
            shapes.append(_rect(x, -w / 2, x + length, w / 2))
            if not e.group or (k + 1 < n and els_ls[order[k + 1]].group != e.group):
                lbl = (f"TL {e.zc:.3g}Ω {math.degrees(e.theta):.1f}°" if not e.group else "taper")
                shapes.append(Shape("text", "LABELS", center=(x + length / 2, -w / 2 - 0.8e-3), text=lbl))
            x += length
            w_prev = w
        elif e.kind == SHUNT and e.is_distributed:
            ws, lc = e.geometry(f0)
            lc += ext_ls[i]
            wm = main_width_near(k)
            dl = sub.open_end_dl(ws, f0) if e.stub == OPEN else 0.0
            ld = lc - wm / 2 - dl
            if ld <= 0:
                warnings.append(f"Stub {k + 1}: electrical length is shorter than the junction "
                                f"(drawn length {ld * 1e3:.2f} mm) — not drawable; increase its length.")
                ld = 0.05e-3
            if last_stub_x is not None and abs(x - last_stub_x) < ws * 1.2:
                side = -side
            y0, y1 = 0.0, side * (wm / 2 + ld)
            shapes.append(_rect(x - ws / 2, min(y0, y1), x + ws / 2, max(y0, y1)))
            if e.stub == SHORT:
                yv = y1 - side * VIA_PAD / 2
                shapes.append(Shape("via", "VIAS", center=(x, yv), pad_d=max(VIA_PAD, ws), drill_d=VIA_DRILL))
            shapes.append(Shape("text", "LABELS", center=(x + ws / 2 + 0.3e-3, y1),
                                text=f"{e.stub} stub {e.zc:.3g}Ω ℓ={ld * 1e3:.2f}mm"))
            last_stub_x = x
        elif e.kind == SERIES and e.is_distributed:
            raise LayoutError(f"Series stubs cannot be laid out on {sub.label}.")
        elif e.kind == SERIES:                     # lumped series part: two pads
            shapes.append(_rect(x, -PAD_W / 2, x + PAD_L, PAD_W / 2))
            shapes.append(_rect(x + PAD_L + PAD_GAP, -PAD_W / 2, x + 2 * PAD_L + PAD_GAP, PAD_W / 2))
            shapes.append(Shape("text", "LABELS", center=(x, PAD_W / 2 + 0.3e-3),
                                text=f"{e.component_type} {e.component_str(f0)}"))
            x += 2 * PAD_L + PAD_GAP
            w_prev = PAD_W
        else:                                       # lumped shunt part to a grounded pad
            wm = main_width_near(k)
            y0 = side * wm / 2
            ya = y0 + side * PAD_L
            yb = ya + side * PAD_GAP
            yc = yb + side * PAD_L
            shapes.append(_rect(x - PAD_W / 2, min(0, ya), x + PAD_W / 2, max(0, ya)))
            shapes.append(_rect(x - PAD_W / 2, min(yb, yc), x + PAD_W / 2, max(yb, yc)))
            shapes.append(Shape("via", "VIAS", center=(x, (yb + yc) / 2), pad_d=VIA_PAD, drill_d=VIA_DRILL))
            shapes.append(Shape("text", "LABELS", center=(x + PAD_W, yc),
                                text=f"{e.component_type} {e.component_str(f0)}"))
        prev_kind = e.kind
    # load feed
    shapes.append(_rect(x, -w_feed / 2, x + feed_len, w_feed / 2))
    shapes.append(Shape("text", "LABELS", center=(x, w_feed / 2 + 0.4e-3), text="P2 (load)"))

    xs, ys = [], []
    for s_ in shapes:
        if s_.kind == "poly":
            xs += [p[0] for p in s_.points]
            ys += [p[1] for p in s_.points]
        elif s_.kind == "via":
            xs += [s_.center[0] - s_.pad_d / 2, s_.center[0] + s_.pad_d / 2]
            ys += [s_.center[1] - s_.pad_d / 2, s_.center[1] + s_.pad_d / 2]
    outline = (min(xs) - margin, min(ys) - margin, max(xs) + margin, max(ys) + margin)
    desc = (f"{net.label} on {sub.describe() if hasattr(sub, 'describe') else sub.label}; "
            f"f0 {f0 / 1e6:.6g} MHz; discontinuity mode {disc_mode or 'off'}")
    if getattr(sub, "kind", "") == "stripline":
        warnings.append("Stripline: the pattern is the inner signal layer; vias connect both ground planes.")
    return Layout(shapes, outline, warnings, desc)


# ---------------------------------------------------------------- DXF (R12)
def _dxf_pair(code, value) -> str:
    return f"{code}\n{value}\n"


def to_dxf(layout: Layout) -> str:
    """ASCII DXF R12, millimetres.  Layers: COPPER (closed polylines), VIAS
    (pad and drill circles), LABELS (text), OUTLINE (board edge)."""
    mm = 1e3
    layers = {"COPPER": 1, "VIAS": 3, "LABELS": 7, "OUTLINE": 5}
    out = [_dxf_pair(0, "SECTION"), _dxf_pair(2, "HEADER"),
           _dxf_pair(9, "$ACADVER"), _dxf_pair(1, "AC1009"),
           _dxf_pair(9, "$INSUNITS"), _dxf_pair(70, 4), _dxf_pair(0, "ENDSEC"),
           _dxf_pair(0, "SECTION"), _dxf_pair(2, "TABLES"),
           _dxf_pair(0, "TABLE"), _dxf_pair(2, "LAYER"), _dxf_pair(70, len(layers))]
    for name, color in layers.items():
        out += [_dxf_pair(0, "LAYER"), _dxf_pair(2, name), _dxf_pair(70, 0),
                _dxf_pair(62, color), _dxf_pair(6, "CONTINUOUS")]
    out += [_dxf_pair(0, "ENDTAB"), _dxf_pair(0, "ENDSEC"),
            _dxf_pair(0, "SECTION"), _dxf_pair(2, "ENTITIES")]

    def poly(points, layer):
        r = [_dxf_pair(0, "POLYLINE"), _dxf_pair(8, layer), _dxf_pair(66, 1), _dxf_pair(70, 1),
             _dxf_pair(10, 0.0), _dxf_pair(20, 0.0), _dxf_pair(30, 0.0)]
        for px, py in points:
            r += [_dxf_pair(0, "VERTEX"), _dxf_pair(8, layer),
                  _dxf_pair(10, f"{px * mm:.6f}"), _dxf_pair(20, f"{py * mm:.6f}"), _dxf_pair(30, 0.0)]
        r += [_dxf_pair(0, "SEQEND"), _dxf_pair(8, layer)]
        return r

    for s in layout.shapes:
        if s.kind == "poly":
            out += poly(s.points, s.layer)
        elif s.kind == "via":
            for d in (s.pad_d, s.drill_d):
                out += [_dxf_pair(0, "CIRCLE"), _dxf_pair(8, "VIAS"),
                        _dxf_pair(10, f"{s.center[0] * mm:.6f}"), _dxf_pair(20, f"{s.center[1] * mm:.6f}"),
                        _dxf_pair(30, 0.0), _dxf_pair(40, f"{d / 2 * mm:.6f}")]
        elif s.kind == "text":
            out += [_dxf_pair(0, "TEXT"), _dxf_pair(8, "LABELS"),
                    _dxf_pair(10, f"{s.center[0] * mm:.6f}"), _dxf_pair(20, f"{s.center[1] * mm:.6f}"),
                    _dxf_pair(30, 0.0), _dxf_pair(40, f"{s.height * mm:.4f}"),
                    _dxf_pair(1, s.text.encode("ascii", "replace").decode())]
    x0, y0, x1, y1 = layout.outline
    out += poly([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], "OUTLINE")
    out += [_dxf_pair(0, "ENDSEC"), _dxf_pair(0, "EOF")]
    return "".join(out)


# ---------------------------------------------------------------- Gerber / Excellon
def _g(v: float) -> str:
    return str(int(round(v * 1e9)))       # metres → mm with 6 decimals (format 4.6)


def _gerber_header(comment: str) -> List[str]:
    return [f"G04 {comment}*", "%FSLAX46Y46*%", "%MOMM*%", "%LPD*%", "G01*"]


def to_gerber_copper(layout: Layout) -> str:
    lines = _gerber_header("matchnet copper (signal layer)")
    pads = sorted({round(s.pad_d, 9) for s in layout.shapes if s.kind == "via"})
    for k, d in enumerate(pads, 10):
        lines.append(f"%ADD{k}C,{d * 1e3:.4f}*%")
    for s in layout.shapes:
        if s.kind != "poly":
            continue
        lines.append("G36*")
        (fx, fy), rest = s.points[0], s.points[1:]
        lines.append(f"X{_g(fx)}Y{_g(fy)}D02*")
        for px, py in rest + [s.points[0]]:
            lines.append(f"X{_g(px)}Y{_g(py)}D01*")
        lines.append("G37*")
    for k, d in enumerate(pads, 10):
        lines.append(f"D{k}*")
        for s in layout.shapes:
            if s.kind == "via" and round(s.pad_d, 9) == d:
                lines.append(f"X{_g(s.center[0])}Y{_g(s.center[1])}D03*")
    lines.append("M02*")
    return "\n".join(lines) + "\n"


def to_gerber_ground(layout: Layout) -> str:
    """Solid ground plane covering the board."""
    x0, y0, x1, y1 = layout.outline
    lines = _gerber_header("matchnet ground plane")
    lines += ["G36*", f"X{_g(x0)}Y{_g(y0)}D02*", f"X{_g(x1)}Y{_g(y0)}D01*", f"X{_g(x1)}Y{_g(y1)}D01*",
              f"X{_g(x0)}Y{_g(y1)}D01*", f"X{_g(x0)}Y{_g(y0)}D01*", "G37*", "M02*"]
    return "\n".join(lines) + "\n"


def to_gerber_outline(layout: Layout) -> str:
    x0, y0, x1, y1 = layout.outline
    lines = _gerber_header("matchnet board outline")
    lines += ["%ADD10C,0.1000*%", "D10*", f"X{_g(x0)}Y{_g(y0)}D02*", f"X{_g(x1)}Y{_g(y0)}D01*",
              f"X{_g(x1)}Y{_g(y1)}D01*", f"X{_g(x0)}Y{_g(y1)}D01*", f"X{_g(x0)}Y{_g(y0)}D01*", "M02*"]
    return "\n".join(lines) + "\n"


def to_excellon(layout: Layout) -> str:
    drills = sorted({round(s.drill_d, 9) for s in layout.shapes if s.kind == "via"})
    lines = ["M48", "METRIC,TZ"]
    for k, d in enumerate(drills, 1):
        lines.append(f"T{k}C{d * 1e3:.3f}")
    lines += ["%"]
    for k, d in enumerate(drills, 1):
        lines.append(f"T{k}")
        for s in layout.shapes:
            if s.kind == "via" and round(s.drill_d, 9) == d:
                lines.append(f"X{s.center[0] * 1e3:.4f}Y{s.center[1] * 1e3:.4f}")
    lines.append("M30")
    return "\n".join(lines) + "\n"


def export_gerber_set(layout: Layout, base_path: str) -> List[str]:
    """Write <base>.gtl (signal copper), .gbl (ground), .gko (outline),
    .drl (vias).  Returns the written paths."""
    import os
    base, _ = os.path.splitext(base_path)
    files = {base + ".gtl": to_gerber_copper(layout), base + ".gbl": to_gerber_ground(layout),
             base + ".gko": to_gerber_outline(layout)}
    if any(s.kind == "via" for s in layout.shapes):
        files[base + ".drl"] = to_excellon(layout)
    for p, txt in files.items():
        with open(p, "w", encoding="ascii") as fh:
            fh.write(txt)
    return list(files)


# ---------------------------------------------------------------- preview
def draw_layout(ax, layout: Optional[Layout], message: str = "") -> None:
    """Matplotlib preview in millimetres."""
    from matplotlib.patches import Circle, Polygon, Rectangle
    ax.clear()
    if layout is None:
        ax.axis("off")
        ax.text(0.5, 0.5, message or "No layout", ha="center", va="center", transform=ax.transAxes,
                color="#7b8794", wrap=True)
        return
    mm = 1e3
    x0, y0, x1, y1 = layout.outline
    ax.add_patch(Rectangle((x0 * mm, y0 * mm), (x1 - x0) * mm, (y1 - y0) * mm, fc="#2f4f3a",
                           ec="#1f2933", lw=1.0, zorder=0))
    for s in layout.shapes:
        if s.kind == "poly":
            ax.add_patch(Polygon([(px * mm, py * mm) for px, py in s.points], closed=True,
                                 fc="#d4a017", ec="#8a6a0a", lw=0.6, zorder=2))
    for s in layout.shapes:
        if s.kind == "via":
            ax.add_patch(Circle((s.center[0] * mm, s.center[1] * mm), s.pad_d / 2 * mm, fc="#d4a017",
                                ec="#8a6a0a", lw=0.6, zorder=3))
            ax.add_patch(Circle((s.center[0] * mm, s.center[1] * mm), s.drill_d / 2 * mm, fc="#111827",
                                zorder=4))
        elif s.kind == "text":
            ax.text(s.center[0] * mm, s.center[1] * mm, s.text, fontsize=7, color="white", zorder=5,
                    va="bottom")
    ax.set_xlim(x0 * mm, x1 * mm)
    ax.set_ylim(y0 * mm, y1 * mm)
    ax.set_aspect("equal")
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    ax.set_title(layout.description + f"   —   board {layout.size_mm[0]:.1f} × {layout.size_mm[1]:.1f} mm",
                 fontsize=8.5, color="#323f4b")


# ============================================================================
# smith.py
# ============================================================================
# Smith chart drawing on a Matplotlib Axes.

R_VALUES = [0.0, 0.2, 0.5, 1.0, 2.0, 5.0]
X_VALUES = [0.2, 0.5, 1.0, 2.0, 5.0]
R_MINOR = [0.1, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9, 1.5, 3.0, 4.0, 10.0]
X_MINOR = [0.1, 0.3, 0.4, 0.7, 1.5, 3.0, 10.0]

IMP_COLOR = "#9aa5b1"
ADM_COLOR = "#e0a3a3"
Q_COLOR = "#9a3412"


def q_arc(q: float, upper: bool = True, n: int = 200) -> np.ndarray:
    """Γ points of the constant-Q contour |X|/R = q (q > 0) inside the chart.

    Every impedance R(1 ± jq) lies on a circle through Γ = ±1 with centre
    (0, ∓1/q) and radius √(1 + 1/q²); the part with |Γ| ≤ 1 is an arc.
    Independent of the reference impedance, since Q is scale-invariant."""
    if not (q > 0 and np.isfinite(q)):
        raise ValueError("Q must be positive.")
    cy = -1.0 / q
    rad = np.hypot(1.0, 1.0 / q)
    a0 = np.arctan2(-cy, 1.0)            # angle of Γ = +1 seen from the centre
    a1 = np.pi - a0                       # angle of Γ = −1
    t = np.linspace(a0, a1, n)
    g = rad * np.cos(t) + 1j * (cy + rad * np.sin(t))
    return g if upper else np.conj(g)


VSWR_COLOR = "#1e3a8a"


def vswr_circle(vswr: float, z0: float = 50.0, zs: Optional[complex] = None,
                n: int = 361) -> np.ndarray:
    """Γ points (reference z0) of the constant-VSWR contour.

    zs None: |Γ| = ρ about the chart centre, ρ = (S − 1)/(S + 1).
    zs given: the power-wave mismatch circle |(Z − ZS*)/(Z + ZS)| = ρ about the
    conjugate match, the definition of VSWR / return loss used by the plots.
    Z = (ZS* + Γp·ZS)/(1 − Γp) for Γp = ρ·e^{jt}; a bilinear map, so still a circle."""
    if not (vswr > 1 and np.isfinite(vswr)):
        raise ValueError("VSWR must be greater than 1.")
    rho = (vswr - 1) / (vswr + 1)
    gp = rho * np.exp(1j * np.linspace(0, 2 * np.pi, n))
    if zs is None:
        return gp
    zs = complex(zs)
    if not zs.real > 0:
        raise ValueError("ZS needs a positive real part.")
    z = (np.conj(zs) + gp * zs) / (1 - gp)
    return (z - z0) / (z + z0)


def parse_vswr_list(text: str, max_n: int = 8):
    """'1.5, 2 3' → [1.5, 2.0, 3.0]; None unless every entry is a number > 1."""
    vals = parse_q_list(text, max_n)
    if vals is None or any(v <= 1 for v in vals):
        return None
    return vals


def parse_q_list(text: str, max_n: int = 8):
    """'2, 5 10' → [2.0, 5.0, 10.0]; None if any entry is not a positive number."""
    out = []
    for tok in text.replace(";", ",").replace(",", " ").split():
        try:
            v = float(tok)
        except ValueError:
            return None
        if not (v > 0 and np.isfinite(v)):
            return None
        out.append(v)
    return out[:max_n]


def _r_circle(r: float, n: int = 400) -> np.ndarray:
    t = np.linspace(-np.pi / 2 + 1e-4, np.pi / 2 - 1e-4, n)
    return gamma_from_z(r + 1j * np.tan(t) * 1.0, 1.0)


def _x_arc(x: float, n: int = 400) -> np.ndarray:
    t = np.linspace(0, np.pi / 2 - 1e-4, n)
    return gamma_from_z(np.tan(t) + 1j * x, 1.0)


class SmithChart:
    """Draws a normalised Smith chart and plots impedances referenced to z0."""

    def __init__(self, ax: Axes, z0: float = 50.0):
        self.ax = ax
        self.z0 = z0
        self.show_admittance = False
        self._grid_key = None
        self._grid_artists: set = set()

    # -- grid ----------------------------------------------------------------
    def _artists(self):
        ax = self.ax
        return list(ax.lines) + list(ax.texts) + list(ax.patches) + list(ax.collections)

    def clear_data(self) -> None:
        """Remove everything except the cached grid."""
        for a in self._artists():
            if a not in self._grid_artists:
                a.remove()

    def draw_grid(self) -> None:
        """Prepare the chart for new data.  The grid is only rebuilt when its
        appearance changes; otherwise previous data artists are removed, which
        is much faster (important for live dragging and tuning)."""
        key = (self.show_admittance,)
        if key == self._grid_key:
            self.clear_data()
            return
        self._grid_key = key
        self._draw_full_grid()
        self._grid_artists = set(self._artists())

    def _draw_full_grid(self) -> None:
        ax = self.ax
        ax.clear()
        ax.set_aspect("equal")
        ax.set_xlim(-1.12, 1.12)
        ax.set_ylim(-1.12, 1.12)
        ax.axis("off")

        def grid(sign: float, color: str, labels: bool, alpha: float):
            for r in R_MINOR:
                g = sign * _r_circle(r)
                ax.plot(g.real, g.imag, color=color, lw=0.35, alpha=alpha * 0.6)
            for x in X_MINOR:
                for s in (1, -1):
                    g = sign * _x_arc(s * x)
                    ax.plot(g.real, g.imag, color=color, lw=0.35, alpha=alpha * 0.6)
            for r in R_VALUES:
                g = sign * _r_circle(r)
                ax.plot(g.real, g.imag, color=color, lw=0.8 if r else 1.4, alpha=alpha)
                if labels and r > 0:
                    gx = sign * (r - 1) / (r + 1)
                    ax.text(gx + 0.01 * sign, 0.012, f"{r:g}", fontsize=7, color="#52606d",
                            ha="left" if sign > 0 else "right", va="bottom")
            for x in X_VALUES:
                for s in (1, -1):
                    g = sign * _x_arc(s * x)
                    ax.plot(g.real, g.imag, color=color, lw=0.8, alpha=alpha)
                    if labels:
                        e = gamma_from_z(1j * s * x, 1.0) * sign
                        ax.text(e.real * 1.06, e.imag * 1.06, f"{'+' if s > 0 else '−'}j{x:g}",
                                fontsize=7, color="#52606d", ha="center", va="center")
            ax.plot([-1, 1], [0, 0], color=color, lw=0.8, alpha=alpha)

        if self.show_admittance:
            grid(-1.0, ADM_COLOR, labels=False, alpha=0.8)
        grid(1.0, IMP_COLOR, labels=True, alpha=1.0)
        ax.plot([1], [0], marker="o", ms=3, color="#52606d")
        ax.plot([0], [0], marker="+", ms=8, color="#52606d")

    # -- data ----------------------------------------------------------------
    def gamma(self, z):
        return gamma_from_z(z, self.z0)

    def plot_point(self, z: complex, label: str, color: str, marker: str = "o",
                   size: float = 9, offset=(8, 6)) -> None:
        g = self.gamma(z)
        self.ax.plot(g.real, g.imag, marker=marker, ms=size, color=color,
                     mec="white", mew=1.2, zorder=6, ls="none")
        self.ax.annotate(label, (g.real, g.imag), xytext=offset, textcoords="offset points",
                         fontsize=9, color=color, fontweight="bold", zorder=7)

    def plot_path(self, z_points, color: str, lw: float = 2.2, arrow: bool = True,
                  label=None) -> None:
        g = self.gamma(np.asarray(z_points))
        self.ax.plot(g.real, g.imag, color=color, lw=lw, zorder=5, solid_capstyle="round",
                     label=label)
        if arrow and len(g) > 4:
            i = int(len(g) * 0.55)
            self.ax.annotate("", xy=(g[i + 1].real, g[i + 1].imag), xytext=(g[i - 1].real, g[i - 1].imag),
                             arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, mutation_scale=14),
                             zorder=6)

    def plot_locus(self, z_points, color: str, label=None) -> None:
        g = self.gamma(np.asarray(z_points))
        self.ax.plot(g.real, g.imag, color=color, lw=1.2, ls="--", zorder=4, label=label)

    def plot_q_arcs(self, qs, color: str = Q_COLOR) -> None:
        """Constant-Q arcs (upper: inductive, lower: capacitive), labelled at
        their apex.  Inside the lens between an arc pair the Q is lower."""
        for q in qs:
            for upper in (True, False):
                g = q_arc(q, upper)
                self.ax.plot(g.real, g.imag, color=color, lw=1.0, ls=(0, (5, 3)), alpha=0.85,
                             zorder=3)
                apex = g[len(g) // 2]
                self.ax.annotate(f"Q={q:g}", (apex.real, apex.imag),
                                 xytext=(3, 3 if upper else -3), textcoords="offset points",
                                 ha="left", va="bottom" if upper else "top", fontsize=7.5,
                                 color=color, zorder=3,
                                 bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.7))

    def plot_vswr_circle(self, vswr: float, color: str = "#3e7cb1") -> None:
        rho = (vswr - 1) / (vswr + 1)
        t = np.linspace(0, 2 * np.pi, 200)
        self.ax.plot(rho * np.cos(t), rho * np.sin(t), color=color, lw=0.9, ls=":", zorder=3)

    def plot_vswr_circles(self, values, zs: Optional[complex] = None,
                          color: str = VSWR_COLOR) -> None:
        """Constant-VSWR circles, labelled at their top.  With ``zs`` they are
        mismatch circles about the conjugate match ZS* (as the plots report VSWR);
        without, the usual circles about the chart centre (Z0)."""
        for s in values:
            g = vswr_circle(s, self.z0, zs)
            self.ax.plot(g.real, g.imag, color=color, lw=1.1, ls="-.", alpha=0.9, zorder=3)
            top = g[np.argmax(g.imag)]
            self.ax.annotate(f"VSWR {s:g}", (top.real, top.imag), xytext=(0, 2),
                             textcoords="offset points", ha="center", va="bottom", fontsize=7.5,
                             color=color, zorder=3,
                             bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.7))


# ============================================================================
# schematic.py
# ============================================================================
# Schematic drawing of a matching network (v0.8).
#
# The drawing style is adapted from the schematic routines of RF Filter
# Designer (RF_filter_LC_designer_GUI rev50):
# * The drawing uses grid units with a 1:1 aspect, so symbols are never
#   stretched.
# * Lines and symbols are thin and black: an inductor is a 4-loop coil and a
#   capacitor is two plates.
# * It is a single-line ladder: the signal line runs left to right, and every
#   shunt arm drops to its own ground symbol.  All grounds are drawn at the
#   same level.
# * Each part has reference designators and values, with label space reserved
#   beside it, and the font size is chosen to fit the space on screen.  When
#   labels would be too crowded, only designators are shown (the values are
#   in the Info tab).
#
# Additions specific to Matchnet:
# * Transmission-line symbols: a line section is a box, and a shunt stub is a
#   vertical box, open (open terminal) or shorted (to ground).
# * The textbook series stub is a two-conductor U hanging from a break in the
#   line.
# * A Klopfenstein taper is drawn as one tapered outline.
# * Source (generator + ZS) and load (impedance box ZL) terminations go to
#   ground.
#
# Designators follow the Info tab numbering (source → load):
# L1, C2, TL3 …  A tapered line counts as one item.

# ---------------------------------------------------------------- style
SCH_LW = 1.2              # wire / symbol line width (points)
SCH_COLOR = "black"
LBL_COLOR = "black"
FS_MAX = 8.5              # largest label font size
FS_MIN = 5.5              # smallest legible label font; below it, designators only
FS_COMFORT = 6.5          # preferred minimum: a fuller label form must reach this

# ---------------------------------------------------------------- grid (units)
LEAF_LEN = 1.8            # horizontal L / C symbol incl. leads
LEAF_LEN_V = 1.3          # vertical L / C symbol incl. leads
SYM_HALF = 0.3            # half-width of a symbol across its axis
TL_LEN = 2.2              # series line box incl. leads
TL_HALF = 0.16            # half-height of a line box
STUB_LEN_V = 1.5          # vertical stub incl. leads
TAPER_LEN = 2.8           # tapered line incl. leads
SSTUB_GAP = 0.34          # spacing of the two conductors of a series stub
SSTUB_DEPTH = 1.15        # depth of a series stub
LBL_LINE = 0.40           # label room per text line (series parts, above)
LBL_V = 1.9               # label room beside a vertical part
ARM_PAD = 0.25            # wire added each side of an element on the signal line
W_PORT = 0.6              # lead from a termination to the first / last element
SHUNT_DROP = 0.4          # wire from signal line down to a shunt part
TERM_DROP = 1.05          # minimum depth of the source / load symbols
SIDE_LBL = 2.4            # room beside source / load for their labels
NODE_COLOR = "#52606d"    # node markers, as on the Smith chart
ZIN_COLOR = "#111827"
NODE_ROOM = 0.5           # free wire width at an item boundary (2 × ARM_PAD)
XF_LEN = 1.5              # ideal transformer symbol width (between its arm pads)
XF_COIL = 1.1             # transformer coil height (down from the signal line)
XF_GAP = 0.95             # primary-to-secondary coil spacing
SP_LEN = 1.7              # S-parameter block width (between its arm pads)
SP_HALF = 0.36            # half-height of the S-parameter box


def _wire(ax, xs, ys):
    ax.plot(xs, ys, color=SCH_COLOR, linewidth=SCH_LW, solid_capstyle="round")


def _dot(ax, x, y):
    ax.plot([x], [y], "o", color=SCH_COLOR, markersize=3.5)


def sym_ground(ax, x, y):
    """Ground symbol whose connection point is (x, y)."""
    _wire(ax, [x, x], [y, y - 0.15])
    for i, half in enumerate((0.35, 0.22, 0.09)):
        yy = y - 0.15 - i * 0.12
        _wire(ax, [x - half, x + half], [yy, yy])


def _open_end(ax, x, y):
    ax.add_patch(Circle((x, y), 0.08, facecolor="white", edgecolor=SCH_COLOR,
                        linewidth=SCH_LW, zorder=3))


# ---------------------------------------------------------------- symbols
def _inductor(ax, a0, a1, c, vertical=False):
    """4-loop coil between a0 and a1 along x (or y if vertical), on line c.
    The coil body is centred, with straight leads to both ends that stop
    exactly at the coil."""
    lo, hi = min(a0, a1), max(a0, a1)
    length = hi - lo
    body = min(1.0, length - 0.4)
    c0, c1 = lo + (length - body) / 2, lo + (length + body) / 2   # coil span
    seg = body / 4
    if vertical:
        _wire(ax, [c, c], [hi, c1])          # top lead down to the coil
        _wire(ax, [c, c], [c0, lo])          # bottom lead from the coil
        for i in range(4):
            ax.add_patch(Arc((c, c0 + seg * (i + 0.5)), 0.55, seg, theta1=-90, theta2=90,
                             color=SCH_COLOR, linewidth=SCH_LW))
    else:
        _wire(ax, [lo, c0], [c, c])
        _wire(ax, [c1, hi], [c, c])
        for i in range(4):
            ax.add_patch(Arc((c0 + seg * (i + 0.5), c), seg, 0.55, theta1=0, theta2=180,
                             color=SCH_COLOR, linewidth=SCH_LW))


def _capacitor(ax, a0, a1, c, vertical=False):
    """Two plates centred between a0 and a1; each lead stops at its own plate."""
    gap = 0.18
    lo, hi = min(a0, a1), max(a0, a1)
    am = (lo + hi) / 2
    p_lo, p_hi = am - gap / 2, am + gap / 2
    if vertical:
        _wire(ax, [c, c], [hi, p_hi])        # top lead to the upper plate
        _wire(ax, [c, c], [p_lo, lo])        # lower plate to the bottom lead
        for p in (p_lo, p_hi):
            _wire(ax, [c - SYM_HALF, c + SYM_HALF], [p, p])
    else:
        _wire(ax, [lo, p_lo], [c, c])
        _wire(ax, [p_hi, hi], [c, c])
        for p in (p_lo, p_hi):
            _wire(ax, [p, p], [c - SYM_HALF, c + SYM_HALF])


def _coil_v(ax, x, top, bot, right=True):
    """Vertical 4-loop coil from top to bot whose loops bulge right (or left)."""
    seg = (top - bot) / 4
    t1, t2 = (-90, 90) if right else (90, 270)
    for i in range(4):
        ax.add_patch(Arc((x, bot + seg * (i + 0.5)), 0.5, seg, theta1=t1, theta2=t2,
                         color=SCH_COLOR, linewidth=SCH_LW))


def _transformer(ax, a0, a1, y_gnd):
    """Ideal transformer between a0 and a1 on the signal line: primary and
    secondary coils hanging from the line to ground, iron core between them,
    dots marking like ends."""
    xm = (a0 + a1) / 2
    x1, x2 = xm - XF_GAP / 2, xm + XF_GAP / 2
    top, bot = -0.12, -0.12 - XF_COIL
    _wire(ax, [a0, x1], [0, 0])
    _wire(ax, [x1, x1], [0, top])
    _wire(ax, [x2, a1], [0, 0])
    _wire(ax, [x2, x2], [0, top])
    _coil_v(ax, x1, top, bot, right=True)
    _coil_v(ax, x2, top, bot, right=False)
    for x in (x1, x2):
        _wire(ax, [x, x], [bot, y_gnd])
        sym_ground(ax, x, y_gnd)
    for dx in (-0.06, 0.06):                     # core
        _wire(ax, [xm + dx, xm + dx], [top - 0.05, bot + 0.05])
    for x in (x1 + 0.34, x2 - 0.34):             # phasing dots
        ax.plot([x], [top + 0.02], "o", color=SCH_COLOR, markersize=2.6)


def _sparam_box(ax, a0, a1, y_gnd, flip):
    """Two-port S-parameter block: a box with its port numbers and a common
    ground pin."""
    b0, b1 = a0 + 0.12, a1 - 0.12
    _wire(ax, [a0, b0], [0, 0])
    _wire(ax, [b1, a1], [0, 0])
    ax.add_patch(Rectangle((b0, -SP_HALF), b1 - b0, 2 * SP_HALF, facecolor="#f5f3ff",
                           edgecolor=SCH_COLOR, linewidth=SCH_LW, zorder=2))
    xm = (b0 + b1) / 2
    ax.text(xm, 0.0, "S", ha="center", va="center", fontsize=11, fontweight="bold",
            fontstyle="italic", color=SCH_COLOR, zorder=3)
    p_in, p_out = ("2", "1") if flip else ("1", "2")
    ax.text(b0 + 0.08, -0.02, p_in, ha="left", va="center", fontsize=6.5, color="#52606d", zorder=3)
    ax.text(b1 - 0.08, -0.02, p_out, ha="right", va="center", fontsize=6.5, color="#52606d",
            zorder=3)
    _wire(ax, [xm, xm], [-SP_HALF, y_gnd])
    sym_ground(ax, xm, y_gnd)


def _line_box(ax, a0, a1, c, vertical=False, lead=0.15):
    """Transmission-line box with short leads."""
    b0, b1 = a0 + lead * (1 if a1 > a0 else -1), a1 - lead * (1 if a1 > a0 else -1)
    if vertical:
        _wire(ax, [c, c], [a0, b0])
        _wire(ax, [c, c], [b1, a1])
        lo, hi = min(b0, b1), max(b0, b1)
        ax.add_patch(Rectangle((c - TL_HALF, lo), 2 * TL_HALF, hi - lo, facecolor="white",
                               edgecolor=SCH_COLOR, linewidth=SCH_LW, zorder=2))
    else:
        _wire(ax, [a0, b0], [c, c])
        _wire(ax, [b1, a1], [c, c])
        ax.add_patch(Rectangle((b0, c - TL_HALF), b1 - b0, 2 * TL_HALF, facecolor="white",
                               edgecolor=SCH_COLOR, linewidth=SCH_LW, zorder=2))


def _taper(ax, a0, a1, zcs):
    lead = 0.15
    b0, b1 = a0 + lead, a1 - lead
    _wire(ax, [a0, b0], [0, 0])
    _wire(ax, [b1, a1], [0, 0])
    zs = np.asarray(zcs, dtype=float)
    wv = 1 / np.sqrt(zs)                                   # low Z = wide strip
    half = 0.07 + 0.22 * (wv - wv.min()) / max(wv.max() - wv.min(), 1e-12)
    xs = np.linspace(b0, b1, len(zs))
    pts = list(zip(xs, half)) + list(zip(xs[::-1], -half[::-1]))
    ax.add_patch(Polygon(pts, closed=True, facecolor="white", edgecolor=SCH_COLOR,
                         linewidth=SCH_LW, zorder=2))


def _series_stub(ax, x0, x1, stub):
    """Textbook series stub: the line breaks and a two-conductor stub hangs
    from the break; open ends get open terminals, a short gets a bar."""
    xc = (x0 + x1) / 2
    a, b = xc - SSTUB_GAP / 2, xc + SSTUB_GAP / 2
    yb = -SSTUB_DEPTH
    _wire(ax, [x0, a], [0, 0])
    _wire(ax, [b, x1], [0, 0])
    ax.add_patch(Rectangle((a, yb), SSTUB_GAP, -yb, facecolor="#f2f2f2", edgecolor="none", zorder=1))
    for xx in (a, b):
        _wire(ax, [xx, xx], [0, yb])
        _dot(ax, xx, 0)
    if stub == OPEN:
        for xx in (a, b):
            _open_end(ax, xx, yb)
    else:
        ax.plot([a, b], [yb, yb], color=SCH_COLOR, linewidth=SCH_LW * 2.2, solid_capstyle="butt")
    ax.annotate("", xy=(a - 0.12, yb), xytext=(a - 0.12, -0.05),
                arrowprops=dict(arrowstyle="<->", color="#666666", lw=0.8, shrinkA=0, shrinkB=0))
    ax.text(a - 0.16, yb / 2, "ℓ", ha="right", va="center", fontsize=7, color="#666666", style="italic")


def _generator(ax, x, y_top, y_bot):
    yc = (y_top + y_bot) / 2
    r = 0.3
    _wire(ax, [x, x], [y_top, yc + r])
    _wire(ax, [x, x], [yc - r, y_bot])
    ax.add_patch(Circle((x, yc), r, facecolor="white", edgecolor=SCH_COLOR, linewidth=SCH_LW, zorder=3))
    t = np.linspace(-1, 1, 40)
    ax.plot(x + 0.18 * t, yc + 0.09 * np.sin(np.pi * t), color=SCH_COLOR, linewidth=SCH_LW, zorder=4)
    return yc


def _impedance_box(ax, x, y_top, y_bot):
    yc = (y_top + y_bot) / 2
    h, w = 0.7, 0.32
    _wire(ax, [x, x], [y_top, yc + h / 2])
    _wire(ax, [x, x], [yc - h / 2, y_bot])
    ax.add_patch(Rectangle((x - w / 2, yc - h / 2), w, h, facecolor="white", edgecolor=SCH_COLOR,
                           linewidth=SCH_LW, zorder=3))
    return yc


# ---------------------------------------------------------------- items
def _mm(v: float) -> str:
    """Millimetres with 3 significant figures, keeping trailing zeros (1.10, 24.3)."""
    v *= 1e3
    return f"{v:.2f}" if v < 10 else (f"{v:.1f}" if v < 100 else f"{v:.0f}")


def _phys(e, f0) -> List[str]:
    """['w 1.10 mm', 'ℓ 9.42 mm'] for a line on a physical substrate."""
    if e.sub is None or not e.is_distributed:
        return []
    w, length = e.geometry(f0)
    if e.stub == OPEN:
        length -= e.sub.open_end_dl(w, f0)
    return [f"{e.sub.dim_name} {_mm(w)} mm", f"ℓ {_mm(length)} mm"]


def _items(net: MatchNetwork) -> List[dict]:
    """One drawable item per display item (source → load), with label lines."""
    out = []
    f0 = net.f0
    for i, (grp, els) in enumerate(net.display_items(), 1):
        e = els[0]
        if grp:
            th = math.degrees(sum(x.theta for x in els))
            lines = [f"TL{i}", "Klopfenstein taper" if grp == "taper" else grp,
                     f"{els[0].zc:.3g}→{els[-1].zc:.3g} Ω, {th:.0f}°"]
            phys = [x.geometry(f0) for x in els] if e.sub is not None else None
            if phys:
                lines.append(f"ℓ {_mm(sum(p[1] for p in phys))} mm")
            out.append(dict(kind="taper", els=els, name=f"TL{i}", lines=lines, full=list(lines),
                            value=lines[2]))
            continue
        if e.kind == "transformer":
            name = f"T{i}"
            val = f"{e.value:.4g} : 1"
            lines = [name, val, f"Z × {e.value ** 2:.4g}"]
            out.append(dict(kind="xfmr", e=e, name=name, lines=lines, full=list(lines), value=val))
            continue
        if e.kind == "sparam":
            name = f"SP{i}"
            nm = getattr(e.sblock, "name", "") or "S-parameters"
            val = nm if len(nm) <= 22 else nm[:20] + "…"
            lines = [name, val] + (["(flipped)"] if e.flip else [])
            out.append(dict(kind="sblock", e=e, name=name, lines=lines, full=list(lines), value=val))
            continue
        if e.is_distributed:
            name = f"TL{i}"
            val = f"{e.zc:.4g} Ω, {math.degrees(e.theta):.4g}°"
            if e.kind == LINE:
                kind, lines = "line", [name, val]
            elif e.kind == SERIES:
                kind, lines = "sstub", [name, f"series {e.stub} stub", val]
            else:
                kind, lines = "pstub", [name, f"{e.stub} stub", val]
        else:
            name = f"{e.component_type}{i}"
            kind = ("s" if e.kind == SERIES else "p") + e.component_type
            lines = [name, e.component_str(f0)]
            if e.qu:
                lines.append(f"Q {e.qu:g}")
        lines += _phys(e, f0)
        value = val if e.is_distributed else e.component_str(f0)
        out.append(dict(kind=kind, e=e, name=name, lines=lines, full=list(lines), value=value))
    return out


def _plan(items):
    """x position, width and vertical needs of every item."""
    x = W_PORT
    max_drop = TERM_DROP
    top = 0.6
    bottom = 0.0
    for it in items:
        n = len(it["lines"])
        k = it["kind"]
        lbl_h = LBL_LINE * n + 0.1
        if k in ("sL", "sC"):
            it["w"] = max(it.get("w_min", 0.0), LEAF_LEN + 2 * ARM_PAD)
            top = max(top, SYM_HALF + lbl_h)
        elif k == "line":
            it["w"] = max(it.get("w_min", 0.0), TL_LEN + 2 * ARM_PAD)
            top = max(top, TL_HALF + lbl_h)
        elif k == "taper":
            it["w"] = max(it.get("w_min", 0.0), TAPER_LEN + 2 * ARM_PAD)
            top = max(top, 0.3 + lbl_h)
        elif k == "xfmr":
            it["w"] = max(it.get("w_min", 0.0), XF_LEN + 2 * ARM_PAD)
            top = max(top, 0.1 + lbl_h)
            max_drop = max(max_drop, XF_COIL + 0.12 + 0.15 - SHUNT_DROP)
        elif k == "sblock":
            it["w"] = max(it.get("w_min", 0.0), SP_LEN + 2 * ARM_PAD)
            top = max(top, SP_HALF + lbl_h)
            max_drop = max(max_drop, SP_HALF + 0.3 - SHUNT_DROP)
        elif k == "sstub":
            it["w"] = max(it.get("w_min", 0.0), 2.2 + 2 * ARM_PAD)
            top = max(top, 0.1 + lbl_h)
            bottom = min(bottom, -SSTUB_DEPTH - 0.2)
        else:                                            # shunt part or stub
            it["w"] = max(it.get("w_min", 0.0), 2 * ARM_PAD + 2 * SYM_HALF + LBL_V)
            drop = LEAF_LEN_V if k in ("pL", "pC") else STUB_LEN_V
            drop = max(drop, LBL_LINE * n - 0.3)          # room for the label beside it
            it["drop"] = drop
            max_drop = max(max_drop, drop)
        it["lbl_h"] = lbl_h
        it["x0"] = x
        x += it["w"]
    return x + W_PORT, max_drop, top, bottom


_SHUNT_KINDS = ("pL", "pC", "pstub")


def _label_room(it) -> float:
    """Horizontal label room of an item in grid units."""
    if it["kind"] in _SHUNT_KINDS:
        return it["w"] - 2 * ARM_PAD - 2 * SYM_HALF
    return it["w"]


def _widest_pts(lines, size=10.0) -> float:
    from matplotlib.textpath import TextPath
    return max(TextPath((0, 0), t, size=size).get_extents().width for t in lines if t) if lines else 0.0


def _fit_font(ax, items, x_span, y_span, side_labels):
    """Largest font (≤ FS_MAX) at which every label fits its reserved room."""
    from matplotlib.textpath import TextPath

    def width_pts(s, size=10.0):
        return TextPath((0, 0), s, size=size).get_extents().width if s else 0.0

    fig = ax.figure
    pos = ax.get_position()
    ax_w = pos.width * fig.get_figwidth() * 72
    ax_h = pos.height * fig.get_figheight() * 72
    ppu = min(ax_w / x_span, ax_h / y_span)               # points per grid unit
    fs = FS_MAX
    for it in items:
        room = 0.92 * _label_room(it) * ppu
        widest = max(width_pts(t) for t in it["lines"])
        fs = min(fs, 10 * room / max(widest, 1e-9))
        vroom = it["lbl_h"] if "drop" not in it else it["drop"] + 0.3
        fs = min(fs, 0.9 * vroom * ppu / (1.25 * len(it["lines"])))
    for t in side_labels:          # (kept for callers that still pass them; normally empty)
        fs = min(fs, 10 * 0.95 * SIDE_LBL * ppu / max(width_pts(t), 1e-9))
    return fs, ppu


# Label forms tried in order until the labels fit at ≥ FS_MIN.  Values are
# dropped only at the last level, and the source / load labels never take
# part in the decision (they are fitted on their own, see _side_label).
LABEL_LEVELS = ("full", "compact", "oneline", "names")


def _label_lines(it: dict, level: str) -> List[str]:
    if level == "full":
        return list(it["full"])
    if level == "compact":                 # designator + value (no Q, size, stub type)
        return [it["name"], it["value"]]
    if level == "oneline":
        return [f"{it['name']}  {it['value']}"]
    return [it["name"]]


def _side_label(ax, name: str, prefix: str, z: complex, ppu: float):
    """Source / load label and its font: tries 'ZS = …' on one line, then the
    impedance on its own line, whichever allows the larger font (≤ FS_MAX)."""
    from matplotlib.textpath import TextPath

    def width_pts(s):
        return TextPath((0, 0), s, size=10).get_extents().width

    room = 0.95 * SIDE_LBL * ppu
    best = None
    for lines in ([name, f"{prefix} = {fmt_z(z)}"], [name, f"{prefix} =", fmt_z(z)]):
        fs = min(FS_MAX + 0.5, 10 * room / max(max(width_pts(t) for t in lines), 1e-9))
        if best is None or fs > best[1] + 0.25:
            best = (lines, fs)
    lines, fs = best
    return "\n".join(lines), max(fs, 4.5)


# ---------------------------------------------------------------- main entry
def node_positions(net: MatchNetwork, items: List[dict]) -> List[tuple]:
    """(x, label) of the Smith-chart nodes on the drawing.

    Node k is the impedance after element k (counted from the load), i.e.
    looking toward the load at the source-side edge of that element's item.
    The last one is Zin.  A shunt part therefore has a node on each side of its
    tap: on the load side without the part, on the source side with it.
    Internal nodes of a tapered line are skipped, as on the Smith chart."""
    n = len(net.elements)
    index = {id(e): i for i, e in enumerate(net.elements)}
    out = []
    for (grp, els), it in zip(net.display_items(), items):
        k = index[id(els[0])] + 1           # els[0] is the item's source-most element
        out.append((it["x0"], "Zin" if k == n else f"N{k}"))
    return out


def draw_schematic(ax: Axes, net: Optional[MatchNetwork], show_nodes: bool = True) -> None:
    ax.clear()
    ax.axis("off")
    ax.node_labels = []
    if net is None:
        ax.text(0.5, 0.5, "No network selected", ha="center", va="center",
                transform=ax.transAxes, color="#7b8794")
        return

    items = _items(net)

    def attempt(level):
        """Lay the drawing out with one label form; returns (fs, ppu, geometry)."""
        for it in items:
            it["lines"] = _label_lines(it, level)
            it.pop("w_min", None)
        for _ in range(4):
            x_end, max_drop, top, bottom = _plan(items)   # label room depends on the form
            y_gnd = -(SHUNT_DROP + max_drop + 0.3)
            y_min = min(bottom, y_gnd - 0.55) - 0.15
            y_max = top + 0.55                            # title room
            x_min, x_max = -SIDE_LBL - 0.2, x_end + SIDE_LBL + 0.2
            fs, ppu = _fit_font(ax, items, x_max - x_min, y_max - y_min, [])
            if fs >= FS_MAX - 1e-6:
                break
            # A short pane leaves spare width: let parts whose labels are too
            # wide take more of it, then re-fit (ppu may shrink a little).
            grown = False
            for it in items:
                need = _widest_pts(it["lines"], FS_MAX) / (0.92 * ppu)
                if need > _label_room(it) + 1e-6:
                    extra = 2 * ARM_PAD + 2 * SYM_HALF if it["kind"] in _SHUNT_KINDS else 0.0
                    it["w_min"] = need + extra
                    grown = True
            if not grown:
                break
        return fs, ppu, (x_end, y_gnd, y_min, y_max, x_min, x_max)

    # Choose the fullest label form that is comfortably readable; failing that,
    # the fullest that is still legible; designators only as the last resort.
    results = {}
    level = None
    for lv in LABEL_LEVELS:
        results[lv] = attempt(lv)[0]
        if results[lv] >= FS_COMFORT or not items:
            level = lv
            break
    if level is None:
        level = next((lv for lv in LABEL_LEVELS if results[lv] >= FS_MIN), LABEL_LEVELS[-1])
    fs, ppu, (x_end, y_gnd, y_min, y_max, x_min, x_max) = attempt(level)
    show_values = level != "names"
    if not show_values:
        fs = max(5.0, fs)
    fs = min(fs, FS_MAX)
    grounded = [it for it in items if it["kind"] in ("pL", "pC") or
                (it["kind"] == "pstub" and it["e"].stub != OPEN)]
    # measured terminations show their value at f0
    src_txt, src_fs = _side_label(ax, "Source (meas.)" if net.source is not None else "Source",
                                  "ZS", net.zs, ppu)
    load_txt, load_fs = _side_label(ax, "Load (meas.)" if net.load is not None else "Load",
                                    "ZL", net.zl, ppu)
    # one size for both terminations, never much larger than the part labels
    src_fs = load_fs = min(src_fs, load_fs, fs + 0.5)
    ax.label_level = level                                # for tests / diagnostics

    # --- source ----------------------------------------------------------------
    yc = _generator(ax, 0.0, 0.0, y_gnd)
    sym_ground(ax, 0.0, y_gnd)
    _dot(ax, 0.0, 0.0)
    ax.text(-0.45, yc, src_txt, ha="right", va="center", fontsize=src_fs,
            color=LBL_COLOR, linespacing=1.15)
    _wire(ax, [0.0, W_PORT], [0, 0])

    # --- elements ----------------------------------------------------------------
    for it in items:
        x0, w, k = it["x0"], it["w"], it["kind"]
        txt = "\n".join(it["lines"])
        if k in ("xfmr", "sblock"):
            a0, a1 = x0 + ARM_PAD, x0 + w - ARM_PAD
            _wire(ax, [x0, a0], [0, 0])
            _wire(ax, [a1, x0 + w], [0, 0])
            if k == "xfmr":
                _transformer(ax, a0, a1, y_gnd)
                ty = 0.12
            else:
                _sparam_box(ax, a0, a1, y_gnd, it["e"].flip)
                ty = SP_HALF + 0.1
            ax.text((x0 + x0 + w) / 2, ty, txt, ha="center", va="bottom", fontsize=fs,
                    color=LBL_COLOR, linespacing=1.1)
        elif k in ("sL", "sC", "line", "taper", "sstub"):
            a0, a1 = x0 + ARM_PAD, x0 + w - ARM_PAD
            _wire(ax, [x0, a0], [0, 0])
            _wire(ax, [a1, x0 + w], [0, 0])
            if k == "sL":
                _inductor(ax, a0, a1, 0.0)
                ty = SYM_HALF + 0.12
            elif k == "sC":
                _capacitor(ax, a0, a1, 0.0)
                ty = SYM_HALF + 0.12
            elif k == "line":
                _line_box(ax, a0, a1, 0.0)
                ty = TL_HALF + 0.12
            elif k == "taper":
                _taper(ax, a0, a1, [g.zc for g in it["els"]])
                ty = 0.3 + 0.12
            else:
                _series_stub(ax, a0, a1, it["e"].stub)
                ty = 0.14
            ax.text((x0 + x0 + w) / 2, ty, txt, ha="center", va="bottom", fontsize=fs,
                    color=LBL_COLOR, linespacing=1.1)
        else:                                            # shunt part / stub
            xn = x0 + ARM_PAD + SYM_HALF
            _wire(ax, [x0, x0 + w], [0, 0])
            _dot(ax, xn, 0)
            _wire(ax, [xn, xn], [0, -SHUNT_DROP])
            a0, a1 = -SHUNT_DROP, -SHUNT_DROP - it["drop"]
            if k == "pL":
                _inductor(ax, a0, a1, xn, vertical=True)
            elif k == "pC":
                _capacitor(ax, a0, a1, xn, vertical=True)
            else:
                _line_box(ax, a0, a1, xn, vertical=True)
            if it in grounded:
                _wire(ax, [xn, xn], [a1, y_gnd])
                sym_ground(ax, xn, y_gnd)
            else:                                        # open stub
                _open_end(ax, xn, a1 - 0.08)
            ax.text(xn + SYM_HALF + 0.12, (a0 + a1) / 2, txt, ha="left", va="center", fontsize=fs,
                    color=LBL_COLOR, linespacing=1.1)

    # --- nodes (as on the Smith chart) -------------------------------------------
    if show_nodes and items:
        # fit the widest tag into the free wire at an item boundary, below the line
        widest = max(_widest_pts([lbl], 10.0) for _, lbl in node_positions(net, items))
        nfs = min(7.0, fs, 10 * 0.9 * NODE_ROOM * ppu / max(widest, 1e-9))
        ax.node_labels = []
        for x, lbl in node_positions(net, items):
            col = ZIN_COLOR if lbl == "Zin" else NODE_COLOR
            ax.plot([x], [0.0], "o", ms=3.6, mfc="white", mec=col, mew=1.1, zorder=4)
            if nfs >= 4.0:
                ax.text(x, -0.07, lbl, ha="center", va="top", fontsize=nfs, color=col,
                        fontweight="bold", zorder=4, gid="node")
                ax.node_labels.append(lbl)

    # --- load --------------------------------------------------------------------
    _wire(ax, [x_end - W_PORT, x_end], [0, 0])
    _dot(ax, x_end, 0.0)
    yc = _impedance_box(ax, x_end, 0.0, y_gnd)
    sym_ground(ax, x_end, y_gnd)
    ax.text(x_end + 0.45, yc, load_txt, ha="left", va="center", fontsize=load_fs,
            color=LBL_COLOR, linespacing=1.15)
    if not items:
        ax.text(x_end / 2, 0.15, "direct connection", ha="center", va="bottom", fontsize=fs,
                color="#666666", style="italic")

    # --- framing: register the extent, keep 1:1 scaling ---------------------------
    ax.update_datalim([(x_min, y_min), (x_max, y_max)])
    ax.sch_extent = (x_min, x_max, y_min, y_max)          # used by export_schematic
    ax.margins(0)
    ax.set_aspect("equal", adjustable="datalim")
    ax.autoscale_view()
    title = f"{net.label} · {net.response_type}"
    if not show_values:
        title += "  (values in the Info tab)"
    ax.set_title(title, fontsize=9.5, fontweight="bold", color="#323f4b", pad=4)


IMAGE_FORMATS = (("PNG image", "png"), ("SVG vector", "svg"), ("PDF document", "pdf"),
                 ("Encapsulated PostScript", "eps"), ("JPEG image", "jpg"), ("TIFF image", "tif"))


def image_filter() -> str:
    """QFileDialog filter string for IMAGE_FORMATS."""
    return ";;".join(f"{name} (*.{ext})" for name, ext in IMAGE_FORMATS)


def export_schematic(net: MatchNetwork, path: str, show_nodes: bool = True, dpi: int = 300,
                     in_per_unit: float = 0.42):
    """Save the schematic of ``net`` to ``path`` (format from the extension).

    The drawing is redrawn on its own figure, sized to the schematic's extent
    (so independent of the on-screen pane), and enlarged until the full labels
    fit.  Returns the Figure (label level in ``fig.axes[0].label_level``)."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    fig = Figure(figsize=(12, 3.5))
    FigureCanvasAgg(fig)
    ax = fig.add_axes([0.0, 0.0, 1.0, 0.88])
    draw_schematic(ax, net, show_nodes)
    scale = in_per_unit
    for _ in range(5):
        x0, x1, y0, y1 = getattr(ax, "sch_extent", (0.0, 8.0, -2.0, 1.0))
        title_in = 0.35
        w, h = max((x1 - x0) * scale, 3.0), (y1 - y0) * scale + title_in
        fig.set_size_inches(w, h)
        ax.set_position([0.0, 0.0, 1.0, (h - title_in) / h])
        draw_schematic(ax, net, show_nodes)
        if net is None or getattr(ax, "label_level", "full") == "full":
            break
        scale *= 1.25
    ext = os.path.splitext(path)[1].lower().lstrip(".")
    kw = {"dpi": dpi} if ext in ("png", "jpg", "jpeg", "tif", "tiff") else {}
    fig.savefig(path, bbox_inches="tight", pad_inches=0.08, facecolor="white", **kw)
    return fig


def schematic_text_sizes(ax: Axes) -> List[float]:
    """Font sizes of the part labels drawn on ``ax`` (used by tests; node tags excluded)."""
    return [t.get_fontsize() for t in ax.texts if t.get_gid() != "node"]


__all__ = ["draw_schematic", "sym_ground", "eng"]


# ============================================================================
# tuning.py
# ============================================================================
# Tuning panel: one slider per element of the selected network.
#
# Each slider steps through a list of candidate values around the element's
# starting value:
# * the standard E-series values in range, when a series is selected for
#   that component type
# * otherwise 401 log-spaced values
#
# The span is chosen in the panel header (±10 %, ±25 %, ×/÷2, ×/÷5).
#
# The panel emits ``valuesChanged(list)`` with component values (H / F) in
# the network's internal element order (load → source), and
# ``resetRequested()`` when the user wants the starting values back.

SPANS = {"±10 %": 1.1, "±25 %": 1.25, "×/÷ 2": 2.0, "×/÷ 5": 5.0}


def candidate_values(v0: float, span: float, series: Optional[str]) -> np.ndarray:
    """Sorted candidate component values between v0/span and v0*span."""
    lo, hi = v0 / span, v0 * span
    if series and series in E_SERIES:
        mant = E_SERIES[series]
        d0, d1 = math.floor(math.log10(lo)) - 1, math.floor(math.log10(hi)) + 1
        vals = sorted({round(m * 10 ** d, 15) for d in range(d0, d1 + 1) for m in mant})
        vals = [v for v in vals if lo * (1 - 1e-9) <= v <= hi * (1 + 1e-9)]
        if vals:
            return np.array(vals)
        return np.array([v0])
    return np.geomspace(lo, hi, 401)


class TunePanel(QWidget):
    valuesChanged = Signal(list)
    resetRequested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._net: Optional[MatchNetwork] = None
        self._base: List[float] = []
        self._cands: List[np.ndarray] = []
        self._series: List[Optional[str]] = []
        self._sliders: List[QSlider] = []
        self._value_labels: List[QLabel] = []
        self._delta_labels: List[QLabel] = []

        outer = QVBoxLayout(self)
        outer.setContentsMargins(6, 4, 6, 4)
        head = QHBoxLayout()
        self.title = QLabel("<b>Tune</b>  (select a solution)")
        head.addWidget(self.title)
        head.addStretch(1)
        head.addWidget(QLabel("Range"))
        self.span = QComboBox()
        self.span.addItems(SPANS.keys())
        self.span.setCurrentText("±25 %")
        self.span.currentIndexChanged.connect(self._rebuild_ranges)
        head.addWidget(self.span)
        self.reset_btn = QPushButton("Reset")
        self.reset_btn.setToolTip("Restore the values this network had before tuning")
        self.reset_btn.clicked.connect(self.resetRequested.emit)
        head.addWidget(self.reset_btn)
        outer.addLayout(head)
        self.grid = QGridLayout()
        self.grid.setColumnStretch(1, 1)
        outer.addLayout(self.grid)
        outer.addStretch(1)

    # ------------------------------------------------------------ public
    def set_network(self, net: Optional[MatchNetwork], base: Optional[MatchNetwork],
                    l_series: Optional[str], c_series: Optional[str]) -> None:
        """Show sliders for ``net``.  ``base`` supplies the reference (untuned)
        values the slider range is centred on (defaults to ``net``)."""
        self._clear()
        self._net = net
        if net is None or not net.elements:
            self.title.setText("<b>Tune</b>  (no elements to tune)" if net else
                               "<b>Tune</b>  (select a solution)")
            self.reset_btn.setEnabled(False)
            return
        base = base or net
        self.title.setText(f"<b>Tune {base.label}</b>")
        self.reset_btn.setEnabled(True)
        norm = lambda s: None if s in (None, "", "Exact") else s  # noqa: E731
        self._base = [e.tune_value(net.f0) for e in base.elements]
        current = [e.tune_value(net.f0) for e in net.elements]
        self._series = [None if not e.is_lc else (norm(l_series) if e.is_inductor else norm(c_series))
                        for e in net.elements]

        self._all_current = list(current)
        # display source → load; fixed elements (taper segments) get no slider
        order = [i for i in range(len(net.elements))[::-1] if not net.elements[i].fixed]
        if not order:
            self.title.setText(f"<b>Tune {base.label}</b>  (no tunable elements)")
            self.reset_btn.setEnabled(True)
        for row, i in enumerate(order):
            e = net.elements[i]
            name = QLabel(f"{row + 1}. {e.position} {e.component_type}")
            col = ("#0f766e" if e.is_distributed else "#7c3aed" if e.is_special
                   else ("#c2410c" if e.is_inductor else "#1d4ed8"))
            name.setStyleSheet(f"color: {col}; font-weight: bold;")
            s = QSlider(Qt.Horizontal)
            s.setMinimumWidth(160)
            val = QLabel()
            val.setMinimumWidth(80)
            val.setStyleSheet("font-weight: bold;")
            delta = QLabel()
            delta.setMinimumWidth(64)
            delta.setStyleSheet("color: #52606d;")
            self.grid.addWidget(name, row, 0)
            self.grid.addWidget(s, row, 1)
            self.grid.addWidget(val, row, 2)
            self.grid.addWidget(delta, row, 3)
            self._sliders.append(s)
            self._value_labels.append(val)
            self._delta_labels.append(delta)
        # sliders/labels are stored in display order; map back with self._order
        self._order = order
        self._cands = [np.array([])] * len(net.elements)
        self._rebuild_ranges(current=current)
        for s in self._sliders:
            s.valueChanged.connect(self._on_slider)

    def values(self) -> List[float]:
        """Current slider values in element order (load → source)."""
        out = list(getattr(self, "_all_current", []))
        for k, i in enumerate(self._order):
            out[i] = float(self._cands[i][self._sliders[k].value()])
        return out

    def show_values(self, net: MatchNetwork) -> None:
        """Move the sliders to ``net``'s values without emitting (used when the
        values were changed elsewhere, e.g. by dragging a node).  Labels show
        the exact values even if they fall between slider steps."""
        if self._net is None or not self._sliders:
            return
        vals = [e.tune_value(net.f0) for e in net.elements]
        self._all_current = list(vals)
        for k, i in enumerate(self._order):
            s = self._sliders[k]
            c = self._cands[i]
            s.blockSignals(True)
            s.setValue(int(np.argmin(np.abs(np.log(c / vals[i])))))
            s.blockSignals(False)
            e = self._net.elements[i]
            self._value_labels[k].setText(e.tune_str(vals[i]))
            d = (vals[i] / self._base[i] - 1) * 100
            self._delta_labels[k].setText("0.0 %" if abs(d) < 0.05 else f"{d:+.1f} %")

    def slider(self, display_index: int) -> QSlider:
        return self._sliders[display_index]

    # ------------------------------------------------------------ internals
    def _clear(self) -> None:
        while self.grid.count():
            w = self.grid.takeAt(0).widget()
            if w is not None:
                w.hide()               # deleteLater alone leaves it painted until the
                w.setParent(None)      # event loop runs, overlapping the new rows
                w.deleteLater()
        self._sliders, self._value_labels, self._delta_labels = [], [], []
        self._order = []

    def _rebuild_ranges(self, *_, current: Optional[List[float]] = None) -> None:
        if self._net is None or not self._sliders:
            return
        if current is None:
            current = self.values()
        span = SPANS[self.span.currentText()]
        for k, i in enumerate(self._order):
            c = candidate_values(self._base[i], span, self._series[i])
            if self._net.elements[i].is_distributed:      # keep θ inside (0, π)
                c = c[(c > 1e-3) & (c < math.pi - 1e-3)] if np.any((c > 1e-3) & (c < math.pi - 1e-3)) else c
            self._cands[i] = c
            s = self._sliders[k]
            s.blockSignals(True)
            s.setRange(0, len(c) - 1)
            s.setPageStep(max(1, len(c) // 10))
            s.setValue(int(np.argmin(np.abs(np.log(c / current[i])))))
            s.blockSignals(False)
        self._refresh_labels()
        # values may have been clamped by a narrower range
        if any(not math.isclose(a, b, rel_tol=1e-9) for a, b in zip(self.values(), current)):
            self.valuesChanged.emit(self.values())

    def _refresh_labels(self) -> None:
        vals = self.values()
        for k, i in enumerate(self._order):
            e = self._net.elements[i]
            self._value_labels[k].setText(e.tune_str(vals[i]))
            d = (vals[i] / self._base[i] - 1) * 100
            self._delta_labels[k].setText("0.0 %" if abs(d) < 0.05 else f"{d:+.1f} %")

    def _on_slider(self, *_):
        self._refresh_labels()
        self.valuesChanged.emit(self.values())


# ============================================================================
# manual_panel.py
# ============================================================================
# Parts editor for manual networks (Qt).
#
# A table of parts listed source (top) → load (bottom).  Each row has a type
# selector, the value (L / C with engineering prefixes, θ in degrees, a
# transformer's turns ratio, or an S-parameter block's .s2p file), Zc for
# lines and stubs (the impedance ratio of a transformer, the "flip" box of an
# S-parameter block), and an "Opt" check box (vary during band optimisation).  Buttons add, move, remove, clear, open and save parts.
#
# Signals
#     partsChanged()   the parts list changed (structure or a value)

_SI = {"f": 1e-15, "p": 1e-12, "n": 1e-9, "u": 1e-6, "µ": 1e-6, "m": 1e-3, "": 1.0,
       "k": 1e3, "M": 1e6, "G": 1e9}
_ENG_RX = re.compile(r"^\s*(\d*\.?\d*(?:[eE][+-]?\d+)?)\s*([fpnuµmkMG]?)\s*([A-Za-zΩ°]*)\s*$")


def parse_eng(text: str) -> Optional[float]:
    """'4.7n', '4.7 nH', '33p', '1e-9' → value in SI units (None if invalid)."""
    m = _ENG_RX.match(text.replace(",", "."))
    if not m or not m.group(1) or m.group(1) in (".", "e", "E"):
        return None
    try:
        return float(m.group(1)) * _SI[m.group(2)]
    except ValueError:
        return None


class EngSpin(QDoubleSpinBox):
    """Spin box for an SI value shown with an engineering prefix (e.g.
    '33.2 pF').  Typing accepts '33p', '4.7 n', '1e-9'.  Arrows step ±1 %
    (Page Up/Down ±10 %).  Ignores the mouse wheel unless it has focus, so
    scrolling the table does not change values."""

    def __init__(self, unit: str, lo: float = 1e-18, hi: float = 1e3, parent=None):
        super().__init__(parent)
        self._unit = unit
        self.setDecimals(30)
        self.setRange(lo, hi)
        self.setKeyboardTracking(False)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMinimumWidth(96)

    def textFromValue(self, v: float) -> str:
        return eng(v, self._unit, 4)

    def valueFromText(self, text: str) -> float:
        v = parse_eng(text)
        return self.value() if v is None else v

    def validate(self, text: str, pos: int):
        if parse_eng(text) is not None:
            return QValidator.Acceptable, text, pos
        if _ENG_RX.match(text.replace(",", ".")) or not text.strip():
            return QValidator.Intermediate, text, pos
        return QValidator.Invalid, text, pos

    def stepBy(self, steps: int) -> None:
        self.setValue(self.value() * 1.01 ** steps)
        self.selectAll()

    def wheelEvent(self, event):
        if self.hasFocus():
            super().wheelEvent(event)
        else:
            event.ignore()


_RATIO_RX = re.compile(r"^\s*(\d*\.?\d+(?:[eE][+-]?\d+)?)\s*(?::\s*(\d*\.?\d+(?:[eE][+-]?\d+)?))?\s*$")


def parse_ratio(text: str) -> Optional[float]:
    """'2', '2 : 1', '1:4', '0.5' → n = N_source / N_load (None if invalid)."""
    m = _RATIO_RX.match(text.replace(",", "."))
    if not m:
        return None
    a = float(m.group(1))
    b = float(m.group(2)) if m.group(2) else 1.0
    return a / b if a > 0 and b > 0 else None


class RatioSpin(QDoubleSpinBox):
    """Turns ratio n shown as 'n : 1'.  Typing accepts '2', '2:1' or '1:4'
    (= 0.25 : 1).  Arrows step ±1 %."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setDecimals(30)
        self.setRange(1e-3, 1e3)
        self.setKeyboardTracking(False)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMinimumWidth(96)
        self.setToolTip("Turns ratio N_source : N_load. Type 2, 2:1 or 1:4. "
                        "Seen from the source an impedance becomes n²·Z.")

    def textFromValue(self, v: float) -> str:
        return f"{v:.4g} : 1"

    def valueFromText(self, text: str) -> float:
        v = parse_ratio(text)
        return self.value() if v is None else v

    def validate(self, text: str, pos: int):
        if parse_ratio(text) is not None:
            return QValidator.Acceptable, text, pos
        if re.match(r"^[\d.,:\seE+-]*$", text):
            return QValidator.Intermediate, text, pos
        return QValidator.Invalid, text, pos

    def stepBy(self, steps: int) -> None:
        self.setValue(self.value() * 1.01 ** steps)
        self.selectAll()

    def wheelEvent(self, event):
        if self.hasFocus():
            super().wheelEvent(event)
        else:
            event.ignore()


class _FocusRow(QObject):
    """Selects a widget's table row when the widget gets focus."""

    def __init__(self, table: QTableWidget):
        super().__init__(table)
        self._table = table

    def eventFilter(self, obj, ev):
        if ev.type() == QEvent.FocusIn:
            row = obj.property("row")
            if row is not None and self._table.currentRow() != row:
                self._table.selectRow(int(row))
        elif ev.type() == QEvent.Wheel and not obj.hasFocus():
            QApplication.sendEvent(self._table.verticalScrollBar(), ev)   # scroll the table instead
            return True
        return False


def _no_wheel_spin(lo: float, hi: float, decimals: int, suffix: str, step: float) -> QDoubleSpinBox:
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(decimals)
    s.setSuffix(suffix)
    s.setSingleStep(step)
    s.setKeyboardTracking(False)
    s.setFocusPolicy(Qt.StrongFocus)
    return s


class ManualPanel(QWidget):
    partsChanged = Signal()

    COLS = ("Part", "Value", "Zc", "Opt")

    def __init__(self, parent=None):
        super().__init__(parent)
        self._parts: List[Part] = []
        self._f0 = 100e6
        self._z0 = 50.0
        self._value_w: list = []
        self._zc_w: list = []
        self._vary_w: list = []

        v = QVBoxLayout(self)
        v.setContentsMargins(4, 4, 4, 4)
        v.setSpacing(4)
        add_row = QHBoxLayout()
        self.add_type = QComboBox()
        for key, (label, *_rest) in PART_TYPES.items():
            self.add_type.addItem(label, key)
        self.add_btn = QPushButton("Add")
        self.add_btn.setToolTip("Insert the part below the selected row (or at the load end)")
        self.add_btn.clicked.connect(lambda: self.add_part(self.add_type.currentData()))
        add_row.addWidget(self.add_type, 1)
        add_row.addWidget(self.add_btn)
        v.addLayout(add_row)

        self.table = QTableWidget(0, len(self.COLS))
        self.table.setHorizontalHeaderLabels(self.COLS)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.verticalHeader().setDefaultSectionSize(28)
        self.table.verticalHeader().setToolTip("Matches the schematic designators")
        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.Stretch)
        for c in (1, 2):
            hdr.setSectionResizeMode(c, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeToContents)
        self.table.horizontalHeaderItem(3).setToolTip("Let the band optimiser vary this part")
        self.table.itemSelectionChanged.connect(self._update_buttons)
        self._focus = _FocusRow(self.table)
        v.addWidget(self.table, 1)

        self.hint = QLabel("Row 1 is at the source. Type values like 4.7n or 33p (arrows step 1 %), "
                           "a turns ratio like 2:1 or 1:4.")
        self.hint.setWordWrap(True)
        self.hint.setStyleSheet("color: #7b8794;")
        v.addWidget(self.hint)

        btns = QHBoxLayout()
        self.up_btn = QPushButton("▲")
        self.down_btn = QPushButton("▼")
        self.up_btn.setToolTip("Move toward the source")
        self.down_btn.setToolTip("Move toward the load")
        self.del_btn = QPushButton("Remove")
        self.clear_btn = QPushButton("Clear")
        self.open_btn = QPushButton("Open…")
        self.save_btn = QPushButton("Save…")
        for b in (self.up_btn, self.down_btn):
            b.setFixedWidth(34)
        self.up_btn.clicked.connect(lambda: self.move_selected(-1))
        self.down_btn.clicked.connect(lambda: self.move_selected(+1))
        self.del_btn.clicked.connect(self.remove_selected)
        self.clear_btn.clicked.connect(self.clear)
        self.open_btn.clicked.connect(self.open_file)
        self.save_btn.clicked.connect(self.save_file)
        for b in (self.up_btn, self.down_btn, self.del_btn, self.clear_btn):
            btns.addWidget(b)
        btns.addStretch(1)
        btns.addWidget(self.open_btn)
        btns.addWidget(self.save_btn)
        v.addLayout(btns)
        self._rebuild()

    # ------------------------------------------------------------ public
    def set_context(self, f0: float, z0: float) -> None:
        """Frequency and reference impedance used for new parts' defaults."""
        self._f0, self._z0 = float(f0), float(z0)

    def parts(self) -> List[Part]:
        return copy.deepcopy(self._parts)

    def set_parts(self, parts: List[Part], emit: bool = True) -> None:
        self._parts = copy.deepcopy(list(parts))
        self._rebuild()
        if emit:
            self.partsChanged.emit()

    def show_values(self, parts: List[Part]) -> None:
        """Update the values shown (same structure) without emitting, e.g.
        after a slider move or node drag changed them."""
        if len(parts) != len(self._parts) or any(a.key != b.key for a, b in zip(parts, self._parts)):
            self.set_parts(parts, emit=False)
            return
        self._parts = copy.deepcopy(list(parts))
        for i, p in enumerate(self._parts):
            self._fill_row_values(i, p)

    def selected_row(self) -> int:
        rows = self.table.selectionModel().selectedRows()
        return rows[0].row() if rows else -1

    def add_part(self, key: str, path: Optional[str] = None) -> None:
        """Insert a part below the selected row.  An S-parameter block needs its
        .s2p file: ``path``, or one chosen in a file dialog (cancel adds nothing)."""
        row = self.selected_row()
        at = row + 1 if row >= 0 else len(self._parts)
        p = default_part(key, self._f0, self._z0)
        if p.is_sparam:
            p.path = path or self._ask_s2p()
            if not p.path or not self._check_block(p.path):
                return
        self._parts.insert(at, p)
        self._rebuild(select=at)
        self.partsChanged.emit()

    def set_block_file(self, i: int, path: Optional[str] = None) -> bool:
        """Point S-parameter block ``i`` at a .s2p file (dialog when no path)."""
        if not (0 <= i < len(self._parts)) or not self._parts[i].is_sparam:
            return False
        path = path or self._ask_s2p(self._parts[i].path)
        if not path or not self._check_block(path):
            return False
        self._parts[i].path = path
        self._rebuild(select=i)
        self.partsChanged.emit()
        return True

    def _ask_s2p(self, start: str = "") -> str:
        path, _ = QFileDialog.getOpenFileName(
            self, "S-parameter block: open a two-port Touchstone file",
            os.path.dirname(start) if start else "",
            "Touchstone two-port (*.s2p *.S2P);;All files (*)")
        return path

    def _check_block(self, path: str) -> bool:
        try:
            load_block(path)
        except ManualError as exc:
            QMessageBox.critical(self, "S-parameter block", str(exc))
            return False
        return True

    def remove_selected(self) -> None:
        row = self.selected_row()
        if row < 0:
            return
        del self._parts[row]
        self._rebuild(select=min(row, len(self._parts) - 1))
        self.partsChanged.emit()

    def move_selected(self, step: int) -> None:
        row = self.selected_row()
        to = row + step
        if row < 0 or not (0 <= to < len(self._parts)):
            return
        self._parts[row], self._parts[to] = self._parts[to], self._parts[row]
        self._rebuild(select=to)
        self.partsChanged.emit()

    def clear(self) -> None:
        if self._parts:
            self._parts = []
            self._rebuild()
            self.partsChanged.emit()

    def open_file(self, path: Optional[str] = None) -> bool:
        if not path:
            path, _ = QFileDialog.getOpenFileName(self, "Open manual network", "",
                                                  "Matchnet manual network (*.json);;All files (*)")
        if not path:
            return False
        try:
            with open(path, encoding="utf-8") as fh:
                parts = parts_from_json(fh.read(), os.path.dirname(os.path.abspath(path)))
        except (OSError, ManualError) as exc:
            QMessageBox.critical(self, "Manual network", f"Could not open the file:\n{exc}")
            return False
        self.set_parts(parts)
        return True

    def save_file(self, path: Optional[str] = None) -> bool:
        if not path:
            path, _ = QFileDialog.getSaveFileName(self, "Save manual network", "manual_network.json",
                                                  "Matchnet manual network (*.json)")
        if not path:
            return False
        try:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(parts_to_json(self._parts, self._f0))
        except OSError as exc:
            QMessageBox.critical(self, "Manual network", f"Could not save the file:\n{exc}")
            return False
        return True

    # ------------------------------------------------------------ internals
    def _rebuild(self, select: Optional[int] = None) -> None:
        t = self.table
        t.blockSignals(True)
        t.setRowCount(0)
        self._value_w, self._zc_w, self._vary_w = [], [], []
        t.setRowCount(len(self._parts))
        for i, p in enumerate(self._parts):
            kind = QComboBox()
            for key, (label, *_rest) in PART_TYPES.items():
                kind.addItem(label, key)
            kind.setCurrentIndex(list(PART_TYPES).index(p.key))
            # deferred: the rebuild deletes this combo box, so not from inside its own signal
            kind.currentIndexChanged.connect(
                lambda _ix, i=i, w=kind: QTimer.singleShot(0, lambda: self._type_changed(i, w.currentData())))
            if p.is_lumped:
                val = EngSpin("H" if p.is_inductor else "F")
                val.valueChanged.connect(lambda x, i=i: self._set(i, "value", x))
                zc = QLabel("—")
                zc.setAlignment(Qt.AlignCenter)
                zc.setStyleSheet("color: #9aa5b1;")
            elif p.is_transformer:
                val = RatioSpin()
                val.valueChanged.connect(lambda x, i=i: self._set(i, "value", x))
                zc = QLabel()
                zc.setAlignment(Qt.AlignCenter)
                zc.setStyleSheet("color: #52606d;")
                zc.setToolTip("Impedance ratio n²: seen from the source, Z becomes n²·Z")
            elif p.is_sparam:
                val = QPushButton()
                val.setToolTip("Two-port Touchstone file; click to choose another")
                val.clicked.connect(lambda _c=False, i=i: self.set_block_file(i))
                zc = QCheckBox("flip")
                zc.setToolTip("Turn the block round: port 2 toward the source")
                zc.toggled.connect(lambda on, i=i: self._set(i, "flip", bool(on)))
            else:
                val = _no_wheel_spin(0.1, 720.0, 2, " °", 1.0)
                val.setToolTip("Electrical length at f₀")
                val.valueChanged.connect(lambda x, i=i: self._set(i, "theta_deg", x))
                zc = _no_wheel_spin(1.0, 1000.0, 2, " Ω", 1.0)
                zc.setToolTip("Characteristic impedance")
                zc.valueChanged.connect(lambda x, i=i: self._set(i, "zc", x))
            vary = QCheckBox()
            vary.setToolTip("Let the band optimiser vary this part")
            vary.toggled.connect(lambda on, i=i: self._set(i, "vary", bool(on)))
            if p.is_sparam:                       # measured data: never varied
                vary.setEnabled(False)
                vary.setToolTip("An S-parameter block is used as measured; it is never varied")
            box = QWidget()
            hb = QHBoxLayout(box)
            hb.setContentsMargins(6, 0, 0, 0)
            hb.addWidget(vary)
            for w in (kind, val, zc, vary):
                w.setProperty("row", i)
                w.installEventFilter(self._focus)
            col = ("#7c3aed" if (p.is_transformer or p.is_sparam) else "#0f766e" if not p.is_lumped
                   else ("#c2410c" if p.is_inductor else "#1d4ed8"))
            kind.setStyleSheet(f"QComboBox {{ color: {col}; font-weight: bold; }}")
            t.setCellWidget(i, 0, kind)
            t.setCellWidget(i, 1, val)
            t.setCellWidget(i, 2, zc)
            t.setCellWidget(i, 3, box)
            self._value_w.append(val)
            self._zc_w.append(zc)
            self._vary_w.append(vary)
            self._fill_row_values(i, p)
        t.blockSignals(False)
        if select is not None and 0 <= select < len(self._parts):
            t.selectRow(select)
        self.hint.setVisible(True)
        self._update_buttons()

    def _fill_row_values(self, i: int, p: Part) -> None:
        val, zc, vary = self._value_w[i], self._zc_w[i], self._vary_w[i]
        for w in (val, zc, vary):
            w.blockSignals(True)
        if p.is_lumped:
            val.setValue(p.value)
        elif p.is_transformer:
            val.setValue(p.value)
            zc.setText(f"Z×{p.value ** 2:.3g}")
        elif p.is_sparam:
            name = os.path.basename(p.path) if p.path else "Choose .s2p…"
            val.setText(name if len(name) <= 18 else name[:16] + "…")
            val.setToolTip(p.path or "Choose a two-port Touchstone file")
            zc.setChecked(p.flip)
        else:
            val.setValue(p.theta_deg)
            zc.setValue(p.zc)
        vary.setChecked(p.vary and not p.is_sparam)
        for w in (val, zc, vary):
            w.blockSignals(False)

    def _set(self, i: int, attr: str, value) -> None:
        if i < len(self._parts):
            if isinstance(value, float) and not math.isfinite(value):
                return
            setattr(self._parts[i], attr, value)
            if self._parts[i].is_transformer and attr == "value" and i < len(self._zc_w):
                self._zc_w[i].setText(f"Z×{value ** 2:.3g}")
            self.partsChanged.emit()

    def _type_changed(self, i: int, key: str, path: Optional[str] = None) -> None:
        if i < len(self._parts) and key != self._parts[i].key:
            new = convert_part(self._parts[i], key, self._f0, self._z0)
            if new.is_sparam:                     # needs its file; cancel keeps the old part
                new.path = path or self._ask_s2p()
                if not new.path or not self._check_block(new.path):
                    self._rebuild(select=i)
                    return
            self._parts[i] = new
            self._rebuild(select=i)
            self.partsChanged.emit()

    def _update_buttons(self) -> None:
        row = self.selected_row()
        n = len(self._parts)
        self.up_btn.setEnabled(row > 0)
        self.down_btn.setEnabled(0 <= row < n - 1)
        self.del_btn.setEnabled(row >= 0)
        self.clear_btn.setEnabled(n > 0)
        self.save_btn.setEnabled(n > 0)


# ============================================================================
# mc_panel.py
# ============================================================================
# Monte Carlo tab (Qt): part tolerances, run settings, the plot, statistics and
# component sensitivity.  Adapted from RF Filter Designer's Monte Carlo window.
#
# The main window supplies a context callback returning the selected network and
# the sweep (see ``MonteCarloPanel.__init__``); the panel does the rest.

MC_HINT = "Set the tolerances, then click Run."
DISPLAYS = (("all", "All curves"), ("extremes", "Extremes"), ("cloud", "Zin cloud (Smith)"),
            ("sens", "Sensitivity"))


def _mono() -> QFont:
    f = QFontDatabase.systemFont(QFontDatabase.FixedFont)
    f.setPointSize(9)
    return f


def _value_text(p) -> str:
    if p.kind == "board":
        if p.field in ("er", "tand"):
            return f"{p.value:.4g}"
        return f"{p.value * 1e6:.4g} µm" if p.value < 1e-3 else f"{p.value * 1e3:.4g} mm"
    if p.kind == "theta":
        return f"{np.degrees(p.value):.4g}°"
    if p.kind == "zc":
        return f"{p.value:.4g} Ω"
    return eng(p.value, "H" if p.kind == "L" else "F")


class MonteCarloPanel(QWidget):
    """``context()`` must return None (no network) or a dict with keys
    net, freqs (Hz), unit_scale, unit, log_x, band ((lo, hi) Hz or None),
    markers ([(label, f Hz)]), z0."""

    def __init__(self, context: Callable[[], Optional[dict]], parent=None):
        super().__init__(parent)
        self.context = context
        self.tol: Dict[str, float] = {}      # part ref -> individual tolerance (%)
        self.default_tol = 5.0
        self.board_tol: Dict[str, float] = {}  # board parameter ref -> tolerance (%); 0 = fixed
        self.data: Optional[MonteCarloRun] = None
        self.sens = None
        self.running = False
        self.stopped = False
        self.target = 0
        self.budget = 0.08
        self.curve_axes: dict = {}
        self._sig = None
        self._ctx = None
        self._timer = QTimer(self, singleShot=True)
        self._timer.timeout.connect(self._step)
        self._build()

    # ---------------------------------------------------------------- UI
    def _build(self) -> None:
        outer = QHBoxLayout(self)
        outer.setContentsMargins(4, 4, 4, 4)
        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)

        tf = QGroupBox("Part and board tolerances")
        tg = QVBoxLayout(tf)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Part", "Type", "Value", "± %"])
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setMinimumHeight(150)
        self.table.cellDoubleClicked.connect(self._row_double)
        tg.addWidget(self.table, 1)
        er = QHBoxLayout()
        er.addWidget(QLabel("Tolerance ± %:"))
        self.tol_spin = QDoubleSpinBox()
        self.tol_spin.setRange(0.0, 99.0)
        self.tol_spin.setDecimals(2)
        self.tol_spin.setSingleStep(0.5)
        self.tol_spin.setValue(self.default_tol)
        er.addWidget(self.tol_spin)
        er.addStretch(1)
        tg.addLayout(er)
        bg = QGridLayout()
        self.apply_btns = {}
        for i, (txt, which) in enumerate((("Apply to selected", "selected"), ("Apply to all", "all"),
                                          ("All L", "L"), ("All C", "C"),
                                          ("All lines θ", "theta"), ("All lines Zc", "zc"),
                                          ("All board", "board"), ("Typical board", "typical"))):
            b = QPushButton(txt)
            b.clicked.connect(lambda _c=False, w=which: self.set_tol(w))
            bg.addWidget(b, i // 2, i % 2)
            self.apply_btns[which] = b
        tg.addLayout(bg)
        hint = QLabel("Double-click a part to load its tolerance; Ctrl/Shift-click selects "
                      "several. Blue = individual setting. Lines vary θ (length) and Zc "
                      "separately. Board rows (shaded; physical line models only) are one "
                      "draw per trial shared by every line, with the drawn artwork held; "
                      "they are off (0 %) until set.")
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #7b8794;")
        tg.addWidget(hint)
        lv.addWidget(tf, 1)

        rf = QGroupBox("Run")
        g = QGridLayout(rf)
        r = 0
        g.addWidget(QLabel("Iterations:"), r, 0)
        self.iters = QSpinBox()
        self.iters.setRange(1, MC_MAX_ITERATIONS)
        self.iters.setValue(500)
        g.addWidget(self.iters, r, 1)
        g.addWidget(QLabel("Seed:"), r, 2)
        self.seed = QLineEdit()
        self.seed.setPlaceholderText("random")
        self.seed.setFixedWidth(80)
        g.addWidget(self.seed, r, 3)
        r += 1
        g.addWidget(QLabel("Distribution:"), r, 0)
        self.dist = QComboBox()
        for key, txt in MC_DISTRIBUTIONS:
            self.dist.addItem(txt, key)
        g.addWidget(self.dist, r, 1, 1, 3)
        r += 1
        g.addWidget(QLabel("Display:"), r, 0)
        self.display = QComboBox()
        for key, txt in DISPLAYS:
            self.display.addItem(txt, key)
        self.display.currentIndexChanged.connect(lambda *_: self.redraw())
        g.addWidget(self.display, r, 1, 1, 3)
        r += 1
        g.addWidget(QLabel("Show:"), r, 0)
        sh = QHBoxLayout()
        self.show_rl = QCheckBox("Return loss")
        self.show_loss = QCheckBox("Total loss")
        self.show_rl.setChecked(True)
        self.show_loss.setChecked(True)
        for cb in (self.show_rl, self.show_loss):
            cb.toggled.connect(lambda *_: self.redraw())
            sh.addWidget(cb)
        sh.addStretch(1)
        g.addLayout(sh, r, 1, 1, 3)
        r += 1
        g.addWidget(QLabel("RL edges at:"), r, 0)
        self.rl_level = QDoubleSpinBox()
        self.rl_level.setRange(1.0, 60.0)
        self.rl_level.setValue(10.0)
        self.rl_level.setSuffix(" dB")
        self.rl_level.setToolTip("Return-loss level for the band-edge and bandwidth results")
        self.rl_level.valueChanged.connect(lambda *_: self._settings_changed())
        g.addWidget(self.rl_level, r, 1)
        r += 1
        g.addWidget(QLabel("Yield spec:"), r, 0)
        ys = QHBoxLayout()
        ys.addWidget(QLabel("RL ≥"))
        self.rl_spec = QLineEdit()
        self.rl_spec.setFixedWidth(52)
        ys.addWidget(self.rl_spec)
        ys.addWidget(QLabel("dB, loss ≤"))
        self.loss_spec = QLineEdit()
        self.loss_spec.setFixedWidth(52)
        ys.addWidget(self.loss_spec)
        ys.addWidget(QLabel("dB"))
        ys.addStretch(1)
        for w in (self.rl_spec, self.loss_spec):
            w.setPlaceholderText("off")
            w.editingFinished.connect(self.show_stats)
        g.addLayout(ys, r, 1, 1, 3)
        r += 1
        g.addWidget(QLabel("Band:"), r, 0)
        bd = QHBoxLayout()
        self.band_lo = QLineEdit()
        self.band_hi = QLineEdit()
        for w in (self.band_lo, self.band_hi):
            w.setFixedWidth(70)
            w.setPlaceholderText("auto")
            w.setToolTip("Band for the worst-case results and the yield. Blank = the band "
                         "optimisation band when it is on, else f₀ only. Bare numbers are in "
                         "the plot unit; 145M, 2.4G work too.")
            w.editingFinished.connect(self._settings_changed)
        bd.addWidget(self.band_lo)
        bd.addWidget(QLabel("to"))
        bd.addWidget(self.band_hi)
        self.band_unit = QLabel("MHz")
        bd.addWidget(self.band_unit)
        bd.addStretch(1)
        g.addLayout(bd, r, 1, 1, 3)
        r += 1
        g.addWidget(QLabel("Sensitivity:"), r, 0)
        se = QHBoxLayout()
        self.sens_view = QComboBox()
        for key, txt in MC_SENS_VIEWS:
            self.sens_view.addItem(txt, key)
        self.sens_value = QComboBox()
        for key, txt in MC_SENS_VALUES:
            self.sens_value.addItem(txt, key)
        for cb in (self.sens_view, self.sens_value):
            cb.activated.connect(lambda *_: self._show_sensitivity_plot())
            se.addWidget(cb)
        g.addLayout(se, r, 1, 1, 3)
        r += 1
        br = QHBoxLayout()
        self.run_btn = QPushButton("Run")
        self.run_btn.setDefault(True)
        self.run_btn.clicked.connect(self.run)
        self.stop_btn = QPushButton("Stop")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(lambda: self.stop(finish=True))
        self.clear_btn = QPushButton("Clear")
        self.clear_btn.clicked.connect(self.clear)
        for b in (self.run_btn, self.stop_btn, self.clear_btn):
            br.addWidget(b)
        br.addStretch(1)
        g.addLayout(br, r, 0, 1, 4)
        lv.addWidget(rf)
        self.status = QLabel(MC_HINT)
        self.status.setWordWrap(True)
        self.status.setStyleSheet("color: #1040a0;")
        lv.addWidget(self.status)

        scroll = QScrollArea()
        scroll.setWidget(left)
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(400)
        outer.addWidget(scroll)

        right = QSplitter(Qt.Vertical)
        top = QWidget()
        tv = QVBoxLayout(top)
        tv.setContentsMargins(0, 0, 0, 0)
        self.fig = Figure(figsize=(8, 5), dpi=100)
        self.canvas = FigureCanvas(self.fig)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        tv.addWidget(self.toolbar)
        tv.addWidget(self.canvas, 1)
        right.addWidget(top)
        bottom = QWidget()
        bv = QVBoxLayout(bottom)
        bv.setContentsMargins(0, 0, 0, 0)
        self.text_tabs = QTabWidget()
        self.stats_box = QPlainTextEdit()
        self.sens_box = QPlainTextEdit()
        for box, title in ((self.stats_box, "Statistics"), (self.sens_box, "Component sensitivity")):
            box.setReadOnly(True)
            box.setLineWrapMode(QPlainTextEdit.NoWrap)
            box.setFont(_mono())
            self.text_tabs.addTab(box, title)
        bv.addWidget(self.text_tabs, 1)
        cr = QHBoxLayout()
        copy = QPushButton("Copy table")
        copy.clicked.connect(self.copy_table)
        cr.addWidget(copy)
        cr.addStretch(1)
        bv.addLayout(cr)
        right.addWidget(bottom)
        right.setSizes([520, 260])
        outer.addWidget(right, 1)
        self.canvas.mpl_connect("resize_event", lambda _e: self._layout())

    # ---------------------------------------------------------------- tolerances
    def tol_of(self, ref: str) -> float:
        return self.tol.get(ref, self.default_tol)

    def board_tol_of(self, ref: str) -> float:
        return self.board_tol.get(ref, 0.0)

    def _rows(self):
        """(parts, board parameters) of the current network."""
        if not self._ctx:
            return [], []
        net = self._ctx["net"]
        return mc_parts(net), mc_board_params(net)

    def refresh_parts(self) -> None:
        keep = {self.table.item(i.row(), 0).text() for i in self.table.selectionModel().selectedRows()}
        parts, board = self._rows()
        self.table.setRowCount(len(parts) + len(board))
        for r, p in enumerate(parts + board):
            is_b = p.kind == "board"
            tol = self.board_tol_of(p.ref) if is_b else self.tol_of(p.ref)
            vals = (p.ref, p.desc, _value_text(p), f"{tol:g}")
            for c, v in enumerate(vals):
                it = QTableWidgetItem(v)
                it.setTextAlignment(Qt.AlignCenter)
                if is_b:
                    it.setBackground(QColor("#eef2e6"))
                    it.setToolTip(f"{BOARD_LONG.get(p.field, p.field)}: shared by every line "
                                  "on the board, drawn geometry held")
                    if tol > 0:
                        it.setForeground(QColor("#1040a0"))
                elif p.ref in self.tol:
                    it.setForeground(QColor("#1040a0"))
                self.table.setItem(r, c, it)
            if p.ref in keep:
                self.table.selectRow(r)
        kinds = {p.kind for p in parts}
        self.apply_btns["L"].setEnabled("L" in kinds)
        self.apply_btns["C"].setEnabled("C" in kinds)
        self.apply_btns["theta"].setEnabled("theta" in kinds)
        self.apply_btns["zc"].setEnabled("zc" in kinds)
        self.apply_btns["board"].setEnabled(bool(board))
        self.apply_btns["typical"].setEnabled(bool(board))

    def _row_double(self, row: int, _col: int) -> None:
        self.table.selectRow(row)
        self.tol_spin.setValue(float(self.table.item(row, 3).text()))
        self.tol_spin.setFocus()
        self.tol_spin.selectAll()

    def set_tol(self, which: str) -> None:
        tol = float(self.tol_spin.value())
        parts, board = self._rows()
        board_refs = {p.ref for p in board}
        if which == "all":
            self.tol.clear()
            self.default_tol = tol
        elif which == "board":
            for p in board:
                self.board_tol[p.ref] = tol
        elif which == "typical":
            for p in board:
                self.board_tol[p.ref] = BOARD_TYPICAL.get(p.field, 0.0)
        elif which == "selected":
            refs = [self.table.item(i.row(), 0).text() for i in self.table.selectionModel().selectedRows()]
            if not refs:
                self.status.setText("Select one or more parts first.")
                return
            for ref in refs:
                if ref in board_refs:
                    self.board_tol[ref] = tol
                else:
                    self.tol[ref] = tol
        else:
            for p in parts:
                if p.kind == which:
                    self.tol[p.ref] = tol
        self.tol = {k: v for k, v in self.tol.items() if v != self.default_tol}
        self.board_tol = {k: v for k, v in self.board_tol.items() if v > 0}
        self.refresh_parts()
        self._new_nominal("Tolerances changed. " + MC_HINT)

    # ---------------------------------------------------------------- run setup
    def _band(self, ctx):
        lo_t, hi_t = self.band_lo.text().strip(), self.band_hi.text().strip()
        if not (lo_t or hi_t):
            return ctx["band"]
        f = ctx["freqs"]
        try:
            lo = parse_marker_spec(lo_t, ctx["unit_scale"])["f"] if lo_t else float(f[0])
            hi = parse_marker_spec(hi_t, ctx["unit_scale"])["f"] if hi_t else float(f[-1])
        except (MarkerError, KeyError):
            raise ValueError("The band must be two frequencies (or blank).")
        if hi <= lo:
            raise ValueError("The band needs its upper frequency above the lower one.")
        return lo, hi

    def _signature(self, ctx):
        if ctx is None:
            return None
        net = ctx["net"]
        vals = tuple(round(float(e.component_value(net.f0)), 15) for e in net.elements)
        zcs = tuple(e.zc for e in net.elements if e.is_distributed)
        f = ctx["freqs"]
        return (net.label, net.summary(), vals, zcs, tuple(e.qu for e in net.elements), net.zs,
                net.zl, net.f0, id(net.load), id(net.source), net.disc,
                repr(next((e.sub for e in net.elements if e.sub is not None), None)),
                float(f[0]), float(f[-1]), f.size, bool(ctx["log_x"]), ctx["band"],
                tuple(ctx["markers"]), ctx["unit"])

    def _make_run(self, seed=None) -> MonteCarloRun:
        ctx = self._ctx
        net = ctx["net"]
        parts = mc_parts(net)
        return MonteCarloRun(net, ctx["freqs"], [self.tol_of(p.ref) for p in parts],
                             self.dist.currentData(), seed, self.rl_level.value(), self._band(ctx),
                             [f for _, f in ctx["markers"]], [l for l, _ in ctx["markers"]],
                             ctx["unit_scale"], ctx["unit"], net.label,
                             board_tol=dict(self.board_tol))

    def design_changed(self, force: bool = False) -> None:
        """Called by the main window when the Monte Carlo tab is visible: a new design (or
        sweep, band, markers) gives a new nominal and drops the old trials."""
        ctx = self.context()
        sig = self._signature(ctx)
        if sig == self._sig and not force:
            return
        self.stop(finish=False)
        self._sig, self._ctx = sig, ctx
        if ctx is None:
            self.data = None
            self.table.setRowCount(0)
            self.status.setText("Select a solution to analyse.")
            self._set_stats("")
            self.fig.clear()
            self.canvas.draw_idle()
            return
        self.band_unit.setText(ctx["unit"])
        self.refresh_parts()
        self._new_nominal(f"Nominal: {ctx['net'].label} as built. {MC_HINT}")

    def _settings_changed(self) -> None:
        if self._ctx is not None and not self.running:
            self._new_nominal("Settings changed. " + MC_HINT)

    def _new_nominal(self, msg: str) -> None:
        if self._ctx is None:
            return
        self.stop(finish=False)
        try:
            self.data = self._make_run()
        except ValueError as exc:
            self.data = None
            self.status.setText(str(exc))
            self._set_stats("")
            return
        self.stopped = False
        self.status.setText(msg)
        self._set_stats("")
        self.redraw()

    def clear(self) -> None:
        self._new_nominal("Cleared. " + MC_HINT)

    def stop(self, finish: bool = True) -> None:
        self._timer.stop()
        was = self.running
        self.running = False
        self.run_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        if finish and was and self.data is not None:
            self.stopped = True
            self._finish()

    def run(self) -> None:
        if self.running:
            return
        if self._ctx is None:
            self.design_changed(force=True)
            if self._ctx is None:
                return
        txt = self.seed.text().strip()
        try:
            seed = int(txt) if txt else None
        except ValueError:
            self.status.setText("Seed must be a whole number (or blank).")
            return
        try:
            self.data = self._make_run(seed)
        except ValueError as exc:
            self.status.setText(str(exc))
            return
        self.target = int(self.iters.value())
        self.stopped = False
        self.running = True
        self.budget = 0.08
        self.run_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self._set_stats("")
        if self.display.currentData() in ("sens", "cloud"):
            self.display.blockSignals(True)
            self.display.setCurrentIndex(0)            # watch the trials come in
            self.display.blockSignals(False)
        self.redraw()
        self._timer.start(1)

    def run_blocking(self, n: Optional[int] = None) -> None:
        """Run to completion without the event loop (tests, scripts)."""
        if n is not None:
            self.iters.setValue(n)
        self.run()
        while self.running:
            self._step()

    def _step(self) -> None:
        d = self.data
        if not self.running or d is None:
            return
        t_end = time.perf_counter() + self.budget
        first = d.n
        while d.n < self.target and time.perf_counter() < t_end:
            d.run(1)
        t_draw = time.perf_counter()
        if self.curve_axes:
            mc_add_curves(self.curve_axes, d, first, d.n)
            self.canvas.draw()
        self.budget = min(1.0, max(0.08, 2.0 * (time.perf_counter() - t_draw)))
        self.status.setText(f"Running: {d.n} / {self.target}")
        if d.n >= self.target:
            self.running = False
            self.run_btn.setEnabled(True)
            self.stop_btn.setEnabled(False)
            self._finish()
        else:
            self._timer.start(5)

    def _finish(self) -> None:
        d = self.data
        dist = dict(MC_DISTRIBUTIONS)[d.dist]
        self.status.setText((f"Stopped after {d.n} of {self.target} iterations" if self.stopped
                             else f"Finished: {d.n} iterations") + f", {dist}.")
        self.show_stats()
        self.redraw()

    # ---------------------------------------------------------------- results
    def specs(self):
        out = []
        for w in (self.rl_spec, self.loss_spec):
            t = w.text().strip().replace(",", ".")
            if not t:
                out.append(None)
                w.setStyleSheet("")
                continue
            try:
                out.append(float(t))
                w.setStyleSheet("")
            except ValueError:
                out.append(None)
                w.setStyleSheet("QLineEdit { border: 1px solid #b91c1c; }")
        return tuple(out)

    def show_stats(self) -> None:
        d = self.data
        if d is None or not d.n:
            return
        rl_s, loss_s = self.specs()
        self.sens = mc_sensitivity(d)
        sens_text = (mc_sensitivity_text(self.sens) if self.sens else
                     f"Sensitivities need at least {len(d.parts) + MC_SENS_MIN_EXTRA} trials "
                     f"(the number of parts + {MC_SENS_MIN_EXTRA}); this run has {d.n}.")
        self._set_stats(d.statistics(rl_s, loss_s), sens_text)
        if not self.running:
            self.redraw()

    def _set_stats(self, text: str, sens_text: Optional[str] = None) -> None:
        if not text:
            self.sens = None
        self.stats_box.setPlainText(text)
        self.sens_box.setPlainText(sens_text or "")

    def copy_table(self) -> None:
        box = self.sens_box if self.text_tabs.currentIndex() == 1 else self.stats_box
        t = box.toPlainText().strip()
        if t:
            QApplication.clipboard().setText(t)
            self.status.setText(("Sensitivity table" if box is self.sens_box else "Statistics")
                                + " copied to the clipboard.")

    def _show_sensitivity_plot(self) -> None:
        self.display.setCurrentIndex([k for k, _ in DISPLAYS].index("sens"))
        self.redraw()

    def redraw(self) -> None:
        d = self.data
        self.curve_axes = {}
        if d is None:
            self.fig.clear()
            self.canvas.draw_idle()
            return
        mode = self.display.currentData()
        rl_s, loss_s = self.specs()
        if mode == "sens" and not self.running:
            mc_draw_sensitivity(self.fig, self.sens, d.title, self.sens_view.currentData(),
                                self.sens_value.currentData())
            if self.sens:
                self.text_tabs.setCurrentIndex(1)
        elif mode == "cloud" and not self.running:
            mc_draw_zin_cloud(self.fig, d, self._ctx["z0"], rl_s)
        else:
            panels = [k for k, cb in (("RL", self.show_rl), ("LOSS", self.show_loss))
                      if cb.isChecked()] or ["RL"]
            self.curve_axes = mc_draw_curves(self.fig, d, panels, mode == "extremes",
                                             self._ctx["log_x"], rl_s, loss_s, self.running)
        self._layout()

    def _layout(self) -> None:
        try:
            self.fig.tight_layout(rect=(0, 0.03, 1, 1) if self.display.currentData() == "sens"
                                  else None)
        except Exception:
            pass
        self.canvas.draw_idle()


# ============================================================================
# calculator.py
# ============================================================================
# Microstrip calculator dialog: Zc ↔ width, εeff, loss and physical length.

def _calc_spin(v, lo, hi, dec, suffix="", step=1.0):
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(dec)
    s.setValue(v)
    s.setSingleStep(step)
    s.setKeyboardTracking(False)
    if suffix:
        s.setSuffix(suffix)
    return s


class MicrostripCalculator(QDialog):
    def __init__(self, sub: LineModel, f0: float, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"{sub.label} calculator")
        self.sub = sub
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel(f"<b>{sub.describe()}</b>, tan δ {sub.tand:g}, σ {sub.sigma / 1e6:g} MS/m"))
        form = QFormLayout()
        self.freq = _calc_spin(f0 / 1e6, 1e-3, 1e6, 3, " MHz", 10)
        form.addRow("Frequency", self.freq)
        lay.addLayout(form)

        dn = sub.dim_name
        dim_label = "Inner diameter d" if dn == "d" else "Strip width w"
        syn = QGroupBox(f"Synthesis: Zc → {dn}")
        sf = QFormLayout(syn)
        self.zc_in = _calc_spin(50.0, 1.0, 500.0, 2, " Ω")
        self.deg_in = _calc_spin(90.0, 0.0, 3600.0, 2, " °", 5)
        self.syn_out = QLabel()
        sf.addRow("Characteristic impedance", self.zc_in)
        sf.addRow("Electrical length", self.deg_in)
        sf.addRow(self.syn_out)
        lay.addWidget(syn)

        ana = QGroupBox(f"Analysis: {dn} → Zc")
        af = QFormLayout(ana)
        self.w_in = _calc_spin(3.0, 0.001, 1000.0, 4, " mm", 0.1)
        self.ana_out = QLabel()
        af.addRow(dim_label, self.w_in)
        self._dn = dn
        af.addRow(self.ana_out)
        lay.addWidget(ana)

        for w in (self.freq, self.zc_in, self.deg_in, self.w_in):
            w.valueChanged.connect(self.recalc)
        self.recalc()
        self.resize(460, 380)

    def _describe(self, w: float, f: float) -> str:
        zc = float(self.sub.zc(w, f))
        z0, e0 = self.sub.static(w)
        ef = float(self.sub.eeff(w, f))
        ac, ad = self.sub.alpha(w, f)
        lam = C0 / (f * math.sqrt(ef))
        return (f"Zc(f) = {zc:.3f} Ω   (static {float(z0):.3f} Ω)<br>"
                f"εeff(f) = {ef:.4f}   (static {float(e0):.4f})<br>"
                f"λ_guide = {eng(lam, 'm')}<br>"
                f"Loss: conductor {float(ac) * 8.686 / 100:.4f} dB/cm, "
                f"dielectric {float(ad) * 8.686 / 100:.4f} dB/cm<br>"
                f"Open-end extension Δl = {eng(self.sub.open_end_dl(w, f), 'm')}")

    def recalc(self, *_):
        f = self.freq.value() * 1e6
        w = self.sub.width_for_zc(self.zc_in.value(), f)
        length = self.sub.length_for_theta(w, math.radians(self.deg_in.value()), f)
        warn = ""
        if abs(float(self.sub.zc(w, f)) - self.zc_in.value()) > 0.01 * self.zc_in.value():
            warn = "<br><span style='color:#b91c1c'>Outside the realisable range on this substrate.</span>"
        elif w < 0.1e-3:
            warn = "<br><span style='color:#b45309'>Below 0.1 mm — hard to manufacture.</span>"
        self.syn_out.setText(f"<b>{self._dn} = {w * 1e3:.4f} mm</b>, length = {length * 1e3:.3f} mm<br>"
                             + self._describe(w, f) + warn)
        self.ana_out.setText(self._describe(self.w_in.value() * 1e-3, f))


# ============================================================================
# gui.py
# ============================================================================
# PySide6 main window for the matching-network designer.

SRC_COLOR = "#d64545"
LOAD_COLOR = "#2563eb"
TARGET_COLOR = "#16a34a"
PATH_COLORS = ["#f59e0b", "#8b5cf6", "#0d9488", "#db2777"]

FREQ_UNITS = {"Hz": 1.0, "kHz": 1e3, "MHz": 1e6, "GHz": 1e9}
DIST_TOPOS = ("Stub", "QWT", "Series stub", "Double stub", "Taper")


def _spin(value: float, lo: float, hi: float, decimals: int = 3, suffix: str = "",
          step: float = 1.0, width: int = 100) -> QDoubleSpinBox:
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(decimals)
    s.setSingleStep(step)
    s.setValue(value)
    s.setKeyboardTracking(False)
    if suffix:
        s.setSuffix(suffix)
    s.setMinimumWidth(width)
    return s


def _q_spin(value: float) -> QDoubleSpinBox:
    s = _spin(value, 0, 1e5, decimals=0, step=10, width=80)
    s.setSpecialValueText("∞ (lossless)")
    return s


# Standard tolerance of each E series, shown in the Components combos (v0.10.5)
SERIES_TOL = {"E6": "20%", "E12": "10%", "E24": "5%", "E48": "2%", "E96": "1%",
              "E192": "0.5%"}


def series_label(name: str) -> str:
    """Combo text for a series: "E24 (5%)"; "Exact" is unchanged."""
    return f"{name} ({SERIES_TOL[name]})" if name in SERIES_TOL else name


class SeriesCombo(QComboBox):
    """E-series chooser.  The items read "E24 (5%)" but currentText() and
    setCurrentText() use the bare series name ("E24"), which is what the
    realisation code, the optimiser and saved settings expect."""

    def __init__(self, default: str = "Exact", parent=None):
        super().__init__(parent)
        for name in SERIES_NAMES:
            self.addItem(series_label(name), name)
        self.setCurrentText(default)

    def currentText(self) -> str:  # noqa: N802 (Qt name)
        name = self.currentData()
        return name if name is not None else super().currentText()

    def setCurrentText(self, text: str) -> None:  # noqa: N802 (Qt name)
        i = self.findData(text)
        if i < 0:
            i = self.findText(text)          # also accepts the displayed "E24 (5%)"
        if i >= 0:
            self.setCurrentIndex(i)


def _series_combo(default: str) -> QComboBox:
    return SeriesCombo(default)


def _rl_text(g: float) -> str:
    """Return loss for display; a perfect match reads '> 99 dB', not 240 dB."""
    rl = float(return_loss_db(g))
    return "> 99 dB" if rl > 99 else f"{rl:.1f} dB"


def _q_txt(n: MatchNetwork) -> str:
    """Q column text; meaningless for all-line networks."""
    if n.q is None or n.response_type == "Distributed":
        return "—"
    return f"{n.q:.3g}"


def _rx_row(r: QDoubleSpinBox, x: QDoubleSpinBox) -> QWidget:
    w = QWidget()
    h = QHBoxLayout(w)
    h.setContentsMargins(0, 0, 0, 0)
    h.addWidget(QLabel("R"))
    h.addWidget(r, 1)
    h.addWidget(QLabel("  jX"))
    h.addWidget(x, 1)
    return w


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"Matching Network Designer {__version__}")
        self.resize(1400, 900)
        self.solutions: List[MatchNetwork] = []
        self.load_model: Optional[LoadModel] = None
        self.source_model: Optional[LoadModel] = None
        self.optimised = False
        self._untuned: dict = {}          # row -> network before tuning
        self._manual_undo = None          # manual parts before the last optimisation
        self._drag: Optional[str] = None  # 'ZS', 'ZS*' or 'ZL' while dragging
        self._redraw_timer = QTimer(self, singleShot=True, interval=60)
        self._redraw_timer.timeout.connect(self.recompute)

        self._build_controls()
        self._build_plots()
        self._build_menu()

        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(self.controls)
        self.tune = TunePanel()
        self.tune.valuesChanged.connect(self._on_tune)
        self.tune.resetRequested.connect(self._on_tune_reset)
        tune_box = QGroupBox("Tuning")
        QVBoxLayout(tune_box).addWidget(self.tune)
        tune_box.layout().setContentsMargins(2, 2, 2, 2)
        right = QSplitter(Qt.Vertical)
        right.addWidget(self.plot_tabs)
        right.addWidget(tune_box)
        right.setStretchFactor(0, 1)
        right.setSizes([760, 150])
        self._tune_timer = QTimer(self, singleShot=True, interval=25)
        self._tune_timer.timeout.connect(self.update_plots)
        splitter.addWidget(right)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([470, 930])
        self.setCentralWidget(splitter)
        self.statusBar().showMessage("Hover over the Smith chart to read impedances.")
        self.recompute()

    # ------------------------------------------------------------------ UI
    def _build_controls(self) -> None:
        inputs = QWidget()
        lay = QVBoxLayout(inputs)
        lay.setContentsMargins(4, 4, 4, 4)

        ref = QGroupBox("Reference && frequency")
        f = QFormLayout(ref)
        self.z0 = _spin(50.0, 0.001, 1e6, suffix=" Ω")
        freq_row = QHBoxLayout()
        self.freq = _spin(100.0, 1e-6, 1e9, decimals=4)
        self.freq_unit = QComboBox()
        self.freq_unit.addItems(FREQ_UNITS.keys())
        self.freq_unit.setCurrentText("MHz")
        freq_row.addWidget(self.freq, 1)
        freq_row.addWidget(self.freq_unit)
        f.addRow("Z₀ (chart reference)", self.z0)
        f.addRow("Design frequency f₀", freq_row)
        lay.addWidget(ref)

        src = QGroupBox("Source impedance ZS")
        sf = QVBoxLayout(src)
        self.source_mode = QComboBox()
        self.source_mode.addItem("Fixed impedance", "fixed")
        self.source_mode.addItem("Measured (Touchstone .s1p)", "s1p")
        sf.addWidget(self.source_mode)
        self.rs = _spin(50.0, 0.001, 1e7, suffix=" Ω")
        self.xs = _spin(0.0, -1e7, 1e7, suffix=" Ω")
        sf.addWidget(_rx_row(self.rs, self.xs))
        src_file_row = QHBoxLayout()
        self.src_open_btn = QPushButton("Open .s1p…")
        self.src_open_btn.setToolTip("Measured source impedance, e.g. a PA output or an antenna")
        self.src_open_btn.clicked.connect(self.open_source_s1p)
        self.src_file_label = QLabel("No file loaded")
        self.src_file_label.setStyleSheet("color: #52606d;")
        self.src_file_label.setWordWrap(True)
        src_file_row.addWidget(self.src_open_btn)
        src_file_row.addWidget(self.src_file_label, 1)
        sf.addLayout(src_file_row)
        lay.addWidget(src)

        load = QGroupBox("Load impedance ZL")
        lf = QVBoxLayout(load)
        self.load_mode = QComboBox()
        self.load_mode.addItem("Fixed impedance", "fixed")
        self.load_mode.addItem("Measured (Touchstone .s1p)", "s1p")
        lf.addWidget(self.load_mode)
        self.rl = _spin(10.0, 0.001, 1e7, suffix=" Ω")
        self.xl = _spin(-15.0, -1e7, 1e7, suffix=" Ω")
        lf.addWidget(_rx_row(self.rl, self.xl))
        file_row = QHBoxLayout()
        self.open_btn = QPushButton("Open .s1p…")
        self.open_btn.clicked.connect(self.open_s1p)
        self.file_label = QLabel("No file loaded")
        self.file_label.setStyleSheet("color: #52606d;")
        self.file_label.setWordWrap(True)
        file_row.addWidget(self.open_btn)
        file_row.addWidget(self.file_label, 1)
        lf.addLayout(file_row)
        lay.addWidget(load)

        net = QGroupBox("Matching network")
        nf = QFormLayout(net)
        self.topology = QComboBox()
        self.topology.addItem("L  (2 elements)", "L")
        self.topology.addItem("Pi  (shunt – series – shunt)", "Pi")
        self.topology.addItem("T  (series – shunt – series)", "T")
        self.topology.addItem("Multi-section L  (wideband lumped)", "Multi-L")
        self.topology.addItem("Single stub  (line + shunt stub)", "Stub")
        self.topology.addItem("Quarter-wave transformer  (N × λ/4)", "QWT")
        self.topology.addItem("Series stub  (line + series stub)", "Series stub")
        self.topology.addItem("Double stub  (stub – line – stub)", "Double stub")
        self.topology.addItem("Klopfenstein taper", "Taper")
        self.topology.addItem("Manual  (build your own)", MANUAL)
        q_row = QHBoxLayout()
        self.q = _spin(3.0, 0.0, 1000.0, decimals=3, step=0.25)
        self.auto_q = QCheckBox("Use minimum")
        q_row.addWidget(self.q, 1)
        q_row.addWidget(self.auto_q)
        self.qmin_label = QLabel("")
        self.qmin_label.setStyleSheet("color: #52606d;")
        nf.addRow("Topology", self.topology)
        nf.addRow("Loaded Q", q_row)
        nf.addRow("", self.qmin_label)

        # options for the wideband / distributed topologies
        self.n_sections = QSpinBox()
        self.n_sections.setRange(1, 6)
        self.n_sections.setValue(2)
        self.orientation = QComboBox()
        self.orientation.addItem("Both", "both")
        self.orientation.addItem("Low-pass", "Low-pass")
        self.orientation.addItem("High-pass", "High-pass")
        self.taper = QComboBox()
        self.taper.addItems(["Binomial", "Chebyshev"])
        self.cheb_bw = _spin(50.0, 1.0, 190.0, decimals=0, suffix=" %", step=5, width=80)
        self.zc_line = _spin(50.0, 1.0, 1000.0, decimals=1, suffix=" Ω", width=80)
        self.stub_type = QComboBox()
        self.stub_type.addItem("Open and short", "both")
        self.stub_type.addItem("Open", "open")
        self.stub_type.addItem("Short", "short")
        self.zc_stub = _spin(50.0, 1.0, 1000.0, decimals=1, suffix=" Ω", width=80)
        self.vf = _spin(1.0, 0.05, 1.0, decimals=3, step=0.01, width=80)
        self.vf.setToolTip("Velocity factor, used only to show physical line lengths")
        self.spacing = _spin(45.0, 1.0, 179.0, decimals=1, suffix=" °", step=5, width=80)
        self.d0 = _spin(0.0, 0.0, 179.0, decimals=1, suffix=" °", step=5, width=80)
        self.d0.setToolTip("Line between the load and the first stub (moves the load out of a forbidden region)")
        self.n_seg = QSpinBox()
        self.n_seg.setRange(4, 200)
        self.n_seg.setValue(24)
        self.taper_rl = _spin(25.0, 3.0, 60.0, decimals=1, suffix=" dB", width=80)
        self.f_low_ratio = _spin(0.6, 0.05, 1.0, decimals=2, step=0.05, width=80)
        self.f_low_ratio.setPrefix("× f₀  ")
        stubs = ("Stub", "Series stub", "Double stub")
        self._opt_rows = {
            "n_sections": ("Sections", self.n_sections, ("Multi-L", "QWT")),
            "orientation": ("Orientation", self.orientation, ("Multi-L",)),
            "taper": ("Taper", self.taper, ("QWT",)),
            "cheb_bw": ("Chebyshev bandwidth", self.cheb_bw, ("QWT",)),
            "zc_line": ("Line Zc", self.zc_line, DIST_TOPOS),
            "stub_type": ("Stub termination", self.stub_type, stubs),
            "zc_stub": ("Stub Zc", self.zc_stub, stubs),
            "spacing": ("Stub spacing", self.spacing, ("Double stub",)),
            "d0": ("Load-side line", self.d0, ("Double stub",)),
            "n_seg": ("Taper segments", self.n_seg, ("Taper",)),
            "taper_rl": ("Passband ripple RL", self.taper_rl, ("Taper",)),
            "f_low": ("Passband starts at", self.f_low_ratio, ("Taper",)),
            "vf": ("Velocity factor", self.vf, DIST_TOPOS + (MANUAL,)),
        }
        for label, w, _ in self._opt_rows.values():
            nf.addRow(label, w)
        self._net_form = nf
        self._q_row_widget = q_row
        lay.addWidget(net)

        tl = QGroupBox("Transmission lines")
        tf = QFormLayout(tl)
        self.line_model = QComboBox()
        for key, label in MODEL_LABELS.items():
            self.line_model.addItem(label, key)
        self.sub_preset = QComboBox()
        d = LINE_PRESETS["microstrip"]["FR-4 1.6 mm"]
        self.sub_er = _spin(d.er, 1.0, 100.0, decimals=3, step=0.1, width=80)
        self.sub_h = _spin(d.h * 1e3, 0.01, 50.0, decimals=3, suffix=" mm", step=0.1, width=80)
        self.sub_D = _spin(3.5, 0.1, 100.0, decimals=3, suffix=" mm", step=0.1, width=80)
        self.sub_s = _spin(0.2, 0.005, 20.0, decimals=3, suffix=" mm", step=0.05, width=80)
        self.sub_t = _spin(d.t * 1e6, 0.0, 500.0, decimals=1, suffix=" µm", step=5, width=80)
        self.sub_tand = _spin(d.tand, 0.0, 1.0, decimals=5, step=0.001, width=80)
        self.sub_sigma = _spin(d.sigma / 1e6, 0.0, 100.0, decimals=2, suffix=" MS/m", width=80)
        self.sub_rough = _spin(0.0, 0.0, 50.0, decimals=2, suffix=" µm", step=0.5, width=80)
        self.disc_mode = QComboBox()
        self.disc_mode.addItem("Off", "off")
        self.disc_mode.addItem("Model (uncompensated layout)", "model")
        self.disc_mode.addItem("Model + compensate lengths", "compensate")
        self.disc_mode.setToolTip("Microstrip T-junctions (Hammerstad) and width steps (Gupta)")
        tf.addRow("Line model", self.line_model)
        # (label, widget, models where shown)
        self._sub_rows = [("Preset", self.sub_preset, ("microstrip", "stripline", "cpw", "coax")),
                          ("εr", self.sub_er, ("microstrip", "stripline", "cpw", "coax")),
                          ("Height h", self.sub_h, ("microstrip", "stripline", "cpw")),
                          ("Outer diameter D", self.sub_D, ("coax",)),
                          ("Slot width s", self.sub_s, ("cpw",)),
                          ("Conductor t", self.sub_t, ("microstrip", "stripline", "cpw")),
                          ("tan δ", self.sub_tand, ("microstrip", "stripline", "cpw", "coax")),
                          ("Conductivity", self.sub_sigma, ("microstrip", "stripline", "cpw", "coax")),
                          ("Roughness (RMS)", self.sub_rough, ("microstrip",)),
                          ("Discontinuities", self.disc_mode, ("microstrip",))]
        for label, w, _ in self._sub_rows:
            tf.addRow(label, w)
        self._fill_presets()
        calc = QPushButton("Line calculator…")
        calc.clicked.connect(self.open_calculator)
        tf.addRow("", calc)
        self._calc_btn = calc
        self._tl_form = tf
        self.tl_box = tl
        lay.addWidget(tl)

        comp = QGroupBox("Components (realisation)")
        g = QGridLayout(comp)
        g.addWidget(QLabel("Values"), 0, 1)
        g.addWidget(QLabel("Unloaded Q"), 0, 2)
        self.l_series = _series_combo("Exact")
        self.c_series = _series_combo("Exact")
        self.q_l = _q_spin(0)
        self.q_c = _q_spin(0)
        g.addWidget(QLabel("Inductors"), 1, 0)
        g.addWidget(self.l_series, 1, 1)
        g.addWidget(self.q_l, 1, 2)
        g.addWidget(QLabel("Capacitors"), 2, 0)
        g.addWidget(self.c_series, 2, 1)
        g.addWidget(self.q_c, 2, 2)
        self.optimise = QCheckBox("Optimise standard values (try neighbours, max power to load)")
        self.optimise.setChecked(True)
        g.addWidget(self.optimise, 3, 0, 1, 3)
        self.compensate = QCheckBox("Compensate values for ESR (exact match at f₀)")
        self.compensate.setToolTip(
            "Re-solve the L and C values with the parts' ESR (from Unloaded Q) so that Zin = ZS* "
            "again at f₀.\nUses the smallest change from the ideal values, so the loaded Q is kept. "
            "Restores return loss; total loss changes little\n(it can rise slightly: with lossy "
            "parts a perfect input match is not quite maximum power to the load).")
        self.compensate.toggled.connect(self.schedule)
        g.addWidget(self.compensate, 4, 0, 1, 3)
        lay.addWidget(comp)

        band = QGroupBox("Band optimisation")
        band.setCheckable(True)
        band.setChecked(False)
        self.band_box = band
        bl = QGridLayout(band)
        self.f_lo = _spin(90.0, 1e-6, 1e9, decimals=4, width=80)
        self.f_hi = _spin(110.0, 1e-6, 1e9, decimals=4, width=80)
        self.band_unit = QLabel("MHz")
        bl.addWidget(QLabel("Band"), 0, 0)
        bl.addWidget(self.f_lo, 0, 1)
        bl.addWidget(QLabel("–"), 0, 2)
        bl.addWidget(self.f_hi, 0, 3)
        bl.addWidget(self.band_unit, 0, 4)
        self.goal = QComboBox()
        for k, v in GOALS.items():
            self.goal.addItem(v, k)
        bl.addWidget(QLabel("Goal"), 1, 0)
        bl.addWidget(self.goal, 1, 1, 1, 4)
        self.zc_min = _spin(10.0, 1.0, 1000.0, decimals=1, width=70)
        self.zc_max = _spin(150.0, 1.0, 1000.0, decimals=1, width=70)
        self.zc_min.setToolTip("Realisable characteristic-impedance range for lines and stubs")
        self.zc_max.setToolTip(self.zc_min.toolTip())
        bl.addWidget(QLabel("Line Zc"), 4, 0)
        bl.addWidget(self.zc_min, 4, 1)
        bl.addWidget(QLabel("–"), 4, 2)
        bl.addWidget(self.zc_max, 4, 3)
        bl.addWidget(QLabel("Ω"), 4, 4)
        self.opt_btn = QPushButton("Run optimiser")
        self.opt_btn.clicked.connect(self.run_optimiser)
        self.reset_btn = QPushButton("Back to f₀ designs")
        self.reset_btn.clicked.connect(self._reset_clicked)
        bl.addWidget(self.opt_btn, 2, 0, 1, 3)
        bl.addWidget(self.reset_btn, 2, 3, 1, 2)
        self.opt_status = QLabel("Tunes all part values for the best performance across the band, "
                                 "including component Q, standard values and a measured load.")
        self.opt_status.setWordWrap(True)
        self.opt_status.setStyleSheet("color: #52606d;")
        bl.addWidget(self.opt_status, 3, 0, 1, 5)
        lay.addWidget(band)
        lay.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidget(inputs)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        self.solution_table = QTableWidget(0, 5)
        self.solution_table.setHorizontalHeaderLabels(
            ["Solution", "Type", "Components (source → load)", "Q", "Loss @f₀"])
        self.solution_table.verticalHeader().setVisible(False)
        self.solution_table.setWordWrap(False)
        self.solution_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.solution_table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.solution_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        hdr = self.solution_table.horizontalHeader()
        for col in (0, 1, 3, 4):
            hdr.setSectionResizeMode(col, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.Stretch)
        self.solution_table.itemSelectionChanged.connect(self._on_selection)
        sol_box = QGroupBox("Solutions")
        sv = QVBoxLayout(sol_box)
        sv.addWidget(self.solution_table)
        self.to_manual_btn = QPushButton("Edit in Manual mode ▸")
        self.to_manual_btn.setToolTip("Copy the selected solution (as built) into the manual "
                                      "parts editor to experiment with it")
        self.to_manual_btn.clicked.connect(self.copy_to_manual)
        mrow = QHBoxLayout()
        mrow.addStretch(1)
        mrow.addWidget(self.to_manual_btn)
        sv.addLayout(mrow)

        # Manual mode: the parts editor replaces the solutions list
        self.manual = ManualPanel()
        self.manual.partsChanged.connect(self.schedule)
        man_box = QGroupBox("Manual network  (source ↑ … load ↓)")
        QVBoxLayout(man_box).addWidget(self.manual)
        man_box.layout().setContentsMargins(2, 2, 2, 2)
        self.bottom_stack = QStackedWidget()
        self.bottom_stack.addWidget(sol_box)
        self.bottom_stack.addWidget(man_box)

        # details of the selected network: shown in the "Info" tab (see _build_plots)
        self.details = QTextEdit(readOnly=True)

        left = QSplitter(Qt.Vertical)
        left.addWidget(scroll)
        left.addWidget(self.bottom_stack)
        left.setStretchFactor(0, 3)
        left.setStretchFactor(1, 1)
        left.setSizes([710, 185])
        self.controls = left
        self._left_split = left

        for w in (self.z0, self.freq, self.rs, self.xs, self.rl, self.xl, self.q,
                  self.q_l, self.q_c):
            w.valueChanged.connect(self.schedule)
        for c in (self.freq_unit, self.topology, self.load_mode, self.source_mode, self.l_series,
                  self.c_series):
            c.currentIndexChanged.connect(self.schedule)
        self.auto_q.toggled.connect(self.schedule)
        self.optimise.toggled.connect(self.schedule)
        self.n_sections.valueChanged.connect(self.schedule)
        for w in (self.cheb_bw, self.zc_line, self.zc_stub):
            w.valueChanged.connect(self.schedule)
        for c in (self.orientation, self.taper, self.stub_type):
            c.currentIndexChanged.connect(self.schedule)
        self.vf.valueChanged.connect(lambda *_: self.update_plots())
        for w in (self.spacing, self.d0, self.taper_rl, self.f_low_ratio):
            w.valueChanged.connect(self.schedule)
        self.n_seg.valueChanged.connect(self.schedule)
        self.line_model.currentIndexChanged.connect(self._model_changed)
        self.sub_preset.currentIndexChanged.connect(self._apply_preset)
        for w in (self.sub_er, self.sub_h, self.sub_D, self.sub_s, self.sub_t, self.sub_tand,
                  self.sub_sigma, self.sub_rough):
            w.valueChanged.connect(self._sub_edited)
        self.disc_mode.currentIndexChanged.connect(self.schedule)
        for w in (self.f_lo, self.f_hi):
            w.valueChanged.connect(self._band_changed)
        self.goal.currentIndexChanged.connect(self._band_changed)
        self.band_box.toggled.connect(self._band_changed)
        self.band_box.toggled.connect(self._show_band_controls)
        self._show_band_controls(self.band_box.isChecked())
        self.freq_unit.currentIndexChanged.connect(self._sync_band_unit)

    def _build_plots(self) -> None:
        self.plot_tabs = QTabWidget()

        # Smith chart + schematic
        smith_page = QWidget()
        sl = QVBoxLayout(smith_page)
        opts = QHBoxLayout()
        self.show_adm = QCheckBox("Admittance grid")
        self.show_all = QCheckBox("Show all solutions")
        self.show_sweep = QCheckBox("Zin sweep")
        self.show_sweep.setChecked(True)
        self.sweep_range = QComboBox()
        for txt, data in (("±10 %", 0.1), ("±20 %", 0.2), ("±50 %", 0.5), ("response sweep", "resp")):
            self.sweep_range.addItem(txt, data)
        self.sweep_range.setCurrentIndex(1)
        self.sweep_range.setToolTip("Frequency range of the Zin curve; 'response sweep' uses the "
                                    "Frequency response tab's start and stop")
        self.sweep_range.currentIndexChanged.connect(self._replot)
        self.show_sweep.toggled.connect(self.sweep_range.setEnabled)
        self.show_ideal = QCheckBox("Ideal path")
        self.show_ideal.setChecked(True)
        for cb in (self.show_adm, self.show_all, self.show_sweep, self.show_ideal):
            cb.toggled.connect(self._replot)
            opts.addWidget(cb)
            if cb is self.show_sweep:
                opts.addWidget(self.sweep_range)
        self.show_nodes = QCheckBox("Nodes")
        self.show_nodes.setChecked(True)
        self.show_nodes.setToolTip("Mark the Smith-chart nodes (N1…, Zin) on the schematic: each is "
                                   "the impedance looking toward the load at that point")
        self.show_nodes.toggled.connect(self._redraw_schematic)
        opts.addWidget(self.show_nodes)
        opts.addStretch(1)
        self.save_sch_btn = QPushButton("Save schematic…")
        self.save_sch_btn.setToolTip("Save the schematic as PNG, SVG, PDF, EPS, JPEG or TIFF "
                                     "(also: right-click the schematic, or File menu)")
        self.save_sch_btn.clicked.connect(self.save_schematic)
        opts.addWidget(self.save_sch_btn)
        sl.addLayout(opts)
        # second row: chart overlays
        opts = QHBoxLayout()
        opts.addWidget(QLabel("Overlays:"))
        self.show_q = QCheckBox("Constant-Q arcs")
        self.show_q.setToolTip("Contours of |X|/R = Q. Nodes inside the lens between an arc "
                               "pair have a lower Q (wider bandwidth).")
        self.q_arcs = QLineEdit("2")
        self.q_arcs.setFixedWidth(90)
        self.q_arcs.setPlaceholderText("e.g. 1, 3, 10")
        self.q_arcs.setToolTip("One or more Q values, separated by commas or spaces")
        self.q_arcs.setEnabled(False)
        self.show_q.toggled.connect(self.q_arcs.setEnabled)
        self.show_q.toggled.connect(self._replot)
        self.q_arcs.textChanged.connect(self._q_arcs_changed)
        opts.addWidget(self.show_q)
        opts.addWidget(QLabel("Q ="))
        opts.addWidget(self.q_arcs)
        opts.addSpacing(18)
        self.show_vswr = QCheckBox("VSWR circles")
        self.show_vswr.setToolTip("Contours of constant VSWR. Inside a circle the VSWR is lower.")
        self.vswr_circles = QLineEdit("2")
        self.vswr_circles.setFixedWidth(90)
        self.vswr_circles.setPlaceholderText("e.g. 1.5, 2")
        self.vswr_circles.setToolTip("One or more VSWR values (> 1), separated by commas or spaces")
        self.vswr_ref = QComboBox()
        self.vswr_ref.addItem("about ZS* (match)", "zs")
        self.vswr_ref.addItem("about Z₀ (centre)", "z0")
        self.vswr_ref.setToolTip(
            "About ZS*: mismatch circles for the power-wave Γ = (Zin − ZS*)/(Zin + ZS), the VSWR "
            "the response plots and markers report.\nAbout Z₀: the usual circles about the chart "
            "centre. The two are the same when ZS = Z₀.")
        for w in (self.vswr_circles, self.vswr_ref):
            w.setEnabled(False)
            self.show_vswr.toggled.connect(w.setEnabled)
        self.show_vswr.toggled.connect(self._replot)
        self.vswr_circles.textChanged.connect(self._vswr_circles_changed)
        self.vswr_ref.currentIndexChanged.connect(lambda _i: self._vswr_circles_changed(
            self.vswr_circles.text()))
        opts.addWidget(self.show_vswr)
        opts.addWidget(QLabel("VSWR ="))
        opts.addWidget(self.vswr_circles)
        opts.addWidget(self.vswr_ref)
        opts.addStretch(1)
        sl.addLayout(opts)

        vsplit = QSplitter(Qt.Vertical)
        self.smith_fig = Figure(figsize=(6, 6), tight_layout=True)
        self.smith_canvas = FigureCanvas(self.smith_fig)
        self.smith_ax = self.smith_fig.add_subplot(111)
        self.smith = SmithChart(self.smith_ax)
        self.smith_canvas.mpl_connect("motion_notify_event", self._on_hover)
        self.smith_canvas.mpl_connect("button_press_event", self._on_press)
        self.smith_canvas.mpl_connect("button_release_event", self._on_release)
        chart_box = QWidget()
        cl = QVBoxLayout(chart_box)
        cl.setContentsMargins(0, 0, 0, 0)
        self.smith_toolbar = NavigationToolbar2QT(self.smith_canvas, self)
        cl.addWidget(self.smith_toolbar)
        hint = QLabel("Drag ZS, ZS* or ZL to move them, or drag a node (N1…, Zin) to change the "
                      "element feeding it (hold Shift to prefer nodes). Sliders below tune parts.")
        hint.setStyleSheet("color: #7b8794;")
        cl.addWidget(hint)
        cl.addWidget(self.smith_canvas, 1)
        vsplit.addWidget(chart_box)

        self.sch_fig = Figure(figsize=(6, 1.9), tight_layout=True)
        self.sch_canvas = FigureCanvas(self.sch_fig)
        self.sch_ax = self.sch_fig.add_subplot(111)
        # Labels are fitted to the pane size, so redraw when the pane is resized
        # (window maximised, splitter dragged, Tuning panel growing / shrinking).
        self._sch_resize_timer = QTimer(self, singleShot=True, interval=80)
        self._sch_resize_timer.timeout.connect(self._redraw_schematic)
        self.sch_canvas.mpl_connect("resize_event", lambda _e: self._sch_resize_timer.start())
        self.sch_canvas.setContextMenuPolicy(Qt.CustomContextMenu)
        self.sch_canvas.customContextMenuRequested.connect(self._schematic_menu)
        vsplit.addWidget(self.sch_canvas)
        vsplit.setSizes([540, 290])
        sl.addWidget(vsplit, 1)
        self.plot_tabs.addTab(smith_page, "Smith chart")

        # Frequency response
        resp_page = QWidget()
        rl = QVBoxLayout(resp_page)
        ropts = QHBoxLayout()
        ropts.addWidget(QLabel("Sweep:"))
        self.sweep_mode = QComboBox()
        self.sweep_mode.addItem("Span × f₀", "span")
        self.sweep_mode.addItem("Start / stop", "range")
        self.sweep_mode.setToolTip("Span: f₀/span … f₀·span.  Start / stop: your own frequencies.")
        self.sweep_mode.currentIndexChanged.connect(self._sweep_mode_changed)
        ropts.addWidget(self.sweep_mode)
        self.span = QComboBox()
        self.span.addItems(["1.1", "1.25", "1.5", "2", "3", "5", "10", "20", "50", "100"])
        self.span.setCurrentText("2")
        self.span.setToolTip("Sweep from f₀/span to f₀·span")
        self.span.currentIndexChanged.connect(self._replot)
        ropts.addWidget(self.span)
        self.f_start = QLineEdit()
        self.f_stop = QLineEdit()
        for w, tip in ((self.f_start, "Start frequency"), (self.f_stop, "Stop frequency")):
            w.setFixedWidth(90)
            w.setToolTip(f"{tip}: a bare number is in the plot unit; or e.g. 900k, 145M, 2.4G")
            w.editingFinished.connect(self._sweep_range_edited)
        self.f_start_lbl = QLabel("from")
        self.f_stop_lbl = QLabel("to")
        self.f_unit_lbl = QLabel("MHz")
        self.fit_s1p_btn = QPushButton("All .s1p frequencies")
        self.fit_s1p_btn.setToolTip("Sweep from the lowest to the highest frequency in the "
                                    "measured file(s): the union of the ZS and ZL ranges. The "
                                    "response needs both, so it is blank (shaded) where one "
                                    "file has no data")
        self.fit_s1p_btn.clicked.connect(lambda: self.fit_sweep_to_s1p("union"))
        self.fit_overlap_btn = QPushButton(".s1p frequency overlap")
        self.fit_overlap_btn.setToolTip("Sweep only where the ZS and ZL files both have data "
                                        "(the intersection), so the response is complete "
                                        "across the plot. Needs a measured source and load")
        self.fit_overlap_btn.clicked.connect(lambda: self.fit_sweep_to_s1p("overlap"))
        for w in (self.f_start_lbl, self.f_start, self.f_stop_lbl, self.f_stop, self.f_unit_lbl,
                  self.fit_s1p_btn, self.fit_overlap_btn):
            ropts.addWidget(w)
        self._sweep_rng = None          # (start, stop) in Hz for Start / stop mode
        ropts.addSpacing(12)
        self.log_f = QCheckBox("Log frequency axis")
        self.log_f.toggled.connect(self._replot)
        ropts.addWidget(self.log_f)
        self.sweep_msg = QLabel()
        self.sweep_msg.setStyleSheet("color: #b00020;")
        ropts.addWidget(self.sweep_msg)
        ropts.addStretch(1)
        rl.addLayout(ropts)
        self._sweep_widgets_visible()
        self.resp_fig = Figure(figsize=(6, 5), tight_layout=True)
        self.resp_canvas = FigureCanvas(self.resp_fig)
        self.rl_ax = self.resp_fig.add_subplot(211)
        self.ml_ax = self.resp_fig.add_subplot(212, sharex=self.rl_ax)
        self._resp_traces = []
        self._resp_net = None
        self.resp_canvas.mpl_connect("motion_notify_event", self._on_resp_hover)
        self.resp_canvas.mpl_connect("axes_leave_event",
                                     lambda _e: self.statusBar().clearMessage())
        rl.addWidget(NavigationToolbar2QT(self.resp_canvas, self))
        self._build_marker_rows(rl)
        rl.addWidget(self.resp_canvas, 1)
        self._build_marker_table(rl)
        self.plot_tabs.addTab(resp_page, "Frequency response")

        lay_page = QWidget()
        ll = QVBoxLayout(lay_page)
        lopts = QHBoxLayout()
        lopts.addWidget(QLabel("Feed lines:"))
        self.feed_len = _spin(3.0, 0.0, 100.0, decimals=2, suffix=" mm", step=0.5, width=80)
        lopts.addWidget(self.feed_len)
        lopts.addWidget(QLabel("at Z₀ (chart reference)"))
        b1 = QPushButton("Export DXF…")
        b1.clicked.connect(self.export_dxf)
        b2 = QPushButton("Export Gerber + drill…")
        b2.clicked.connect(self.export_gerber)
        lopts.addStretch(1)
        lopts.addWidget(b1)
        lopts.addWidget(b2)
        ll.addLayout(lopts)
        self.layout_fig = Figure(figsize=(6, 5), tight_layout=True)
        self.layout_canvas = FigureCanvas(self.layout_fig)
        self.layout_ax = self.layout_fig.add_subplot(111)
        ll.addWidget(NavigationToolbar2QT(self.layout_canvas, self))
        ll.addWidget(self.layout_canvas, 1)
        self.layout_msg = QLabel("")
        self.layout_msg.setWordWrap(True)
        self.layout_msg.setStyleSheet("color: #b45309;")
        ll.addWidget(self.layout_msg)
        self.plot_tabs.addTab(lay_page, "Layout")

        info_page = QWidget()
        il = QVBoxLayout(info_page)
        il.setContentsMargins(6, 6, 6, 6)
        self.details.setStyleSheet("QTextEdit { font-size: 10.5pt; }")
        il.addWidget(self.details)
        self.plot_tabs.addTab(info_page, "Info")
        self.mc_panel = MonteCarloPanel(self._mc_context)
        self.plot_tabs.addTab(self.mc_panel, "Monte Carlo")
        self.feed_len.valueChanged.connect(lambda *_: self.update_plots())
        self._smith_dirty = self._resp_dirty = self._layout_dirty = True
        self.plot_tabs.currentChanged.connect(self._on_tab)

    def q_arc_values(self) -> list:
        """Q values for the constant-Q arcs ([] when off or the entry is invalid)."""
        if not self.show_q.isChecked():
            return []
        return parse_q_list(self.q_arcs.text()) or []

    def _q_arcs_changed(self, text: str) -> None:
        ok = parse_q_list(text) is not None
        self.q_arcs.setStyleSheet("" if ok else "QLineEdit { border: 1px solid #b91c1c; }")
        if ok and self.show_q.isChecked():
            if self.plot_tabs.currentIndex() == 0:
                self._draw_smith(self.selected())
            else:
                self._smith_dirty = True

    def vswr_circle_values(self) -> list:
        """VSWR values for the circles ([] when off or the entry is invalid)."""
        if not self.show_vswr.isChecked():
            return []
        return parse_vswr_list(self.vswr_circles.text()) or []

    def _vswr_circles_changed(self, text: str) -> None:
        ok = parse_vswr_list(text) is not None
        self.vswr_circles.setStyleSheet("" if ok else "QLineEdit { border: 1px solid #b91c1c; }")
        if ok and self.show_vswr.isChecked():
            if self.plot_tabs.currentIndex() == 0:
                self._draw_smith(self.selected())
            else:
                self._smith_dirty = True

    def _vswr_vs_zs(self, z: complex) -> str:
        """Hover addition: VSWR against the match ZS* when ZS differs from Z0."""
        zs = complex(self.zs)
        if abs(zs - self.z0.value()) < 1e-9 or not zs.real > 0:
            return ""
        gp = abs((z - zs.conjugate()) / (z + zs))
        return f"   VSWR vs ZS* = {'∞' if gp >= 1 else f'{(1 + gp) / (1 - gp):.3f}'}"

    def _redraw_schematic(self) -> None:
        if self.plot_tabs.currentIndex() == 0:
            draw_schematic(self.sch_ax, self.selected(), self.show_nodes.isChecked())
            self.sch_canvas.draw_idle()

    def _on_tab(self, index: int) -> None:
        if ((index == 1 and self._resp_dirty) or (index == 0 and self._smith_dirty)
                or (index == 2 and self._layout_dirty)):
            self.update_plots()
        elif index == 4:
            self.mc_panel.design_changed()

    def _mc_context(self) -> Optional[dict]:
        """What the Monte Carlo tab analyses: the selected network as built, on the
        response sweep (401 points), with the band-optimisation band and the markers."""
        net = self.selected()
        if net is None:
            return None
        fs, unit = self._freq_scale(self.f0)
        lo, hi = self.sweep_limits()
        log = self.log_f.isChecked()
        freqs = np.geomspace(lo, hi, 401) if log else np.linspace(lo, hi, 401)
        spec = self.band_spec()
        try:
            items = self._resolve_markers(net, self._sweep_freqs(), fs)
        except (MarkerError, ValueError):
            items = []
        markers = [(it["label"], float(it["f"])) for it in items if it.get("f")]
        return dict(net=net, freqs=freqs, unit_scale=fs, unit=unit, log_x=log,
                    band=(spec.f_lo, spec.f_hi) if spec else None, markers=markers,
                    z0=self.z0.value())

    def _build_menu(self) -> None:
        m = self.menuBar().addMenu("&File")

        def act(text, slot, shortcut=None):
            a = QAction(text, self)
            if shortcut:
                a.setShortcut(QKeySequence(shortcut))
            a.triggered.connect(slot)
            m.addAction(a)

        act("Open load Touchstone (.s1p)…", self.open_s1p, "Ctrl+O")
        act("Open source Touchstone (.s1p)…", self.open_source_s1p, "Ctrl+Shift+O")
        m.addSeparator()
        act("Export design report…", self.export_report, "Ctrl+E")
        act("Export network input impedance (.s1p)…", self.export_zin)
        act("Save Smith chart image…", lambda: self._save_fig(self.smith_fig, "smith_chart.png"),
            "Ctrl+S")
        act("Save frequency response image…", lambda: self._save_fig(self.resp_fig, "response.png"))
        act("Save schematic image…", self.save_schematic, "Ctrl+Shift+S")
        m.addSeparator()
        act("Export layout as DXF…", self.export_dxf)
        act("Export layout as Gerber + drill…", self.export_gerber)
        m.addSeparator()
        act("Quit", self.close, QKeySequence.Quit)
        h = self.menuBar().addMenu("&Help")
        a = QAction("About", self)
        a.triggered.connect(self._about)
        h.addAction(a)

    # ------------------------------------------------------------ values
    @property
    def zs(self) -> complex:
        return complex(self.rs.value(), self.xs.value())

    @property
    def zl(self) -> complex:
        return complex(self.rl.value(), self.xl.value())

    @property
    def f0(self) -> float:
        return self.freq.value() * FREQ_UNITS[self.freq_unit.currentText()]

    @property
    def topo(self) -> str:
        return self.topology.currentData()

    @property
    def using_s1p(self) -> bool:
        return self.load_mode.currentData() == "s1p"

    @property
    def using_source_s1p(self) -> bool:
        return self.source_mode.currentData() == "s1p"

    @property
    def source_fn(self):
        """ZS(f) model for the networks, or None for a constant source."""
        return self.source_model if self.using_source_s1p and self.source_model is not None else None

    @property
    def band_active(self) -> bool:
        return self.band_box.isChecked()

    def band_spec(self) -> Optional[BandSpec]:
        if not self.band_active:
            return None
        k = FREQ_UNITS[self.freq_unit.currentText()]
        try:
            return BandSpec(self.f_lo.value() * k, self.f_hi.value() * k,
                            goal=self.goal.currentData())
        except MatchingError:
            return None

    def _show_band_controls(self, on: bool) -> None:
        """Collapse the Band optimisation panel to its checkbox when it is off,
        so the input column fits without scrolling."""
        for w in self.band_box.findChildren(QWidget, options=Qt.FindDirectChildrenOnly):
            w.setVisible(on)
        self.band_box.setFlat(not on)          # no empty frame while collapsed
        self.band_box.setMaximumHeight(16777215 if on else self.band_box.fontMetrics().height() + 10)

    def _sync_band_unit(self, *_):
        self.band_unit.setText(self.freq_unit.currentText())

    def _band_changed(self, *_):
        if self.optimised:
            self.opt_status.setText("Band settings changed — run the optimiser again to update.")
        self._fill_table()
        self.update_plots()

    # -- substrate -------------------------------------------------------
    @property
    def model_key(self) -> str:
        return self.line_model.currentData()

    def substrate(self):
        """The physical line model in use, or None for ideal TEM lines."""
        k = self.model_key
        er, tand, sig = self.sub_er.value(), self.sub_tand.value(), self.sub_sigma.value() * 1e6
        name = self.sub_preset.currentText()
        if k == "microstrip":
            return Substrate(er=er, h=self.sub_h.value() * 1e-3, t=self.sub_t.value() * 1e-6, tand=tand,
                             sigma=sig, rough=self.sub_rough.value() * 1e-6, name=name)
        if k == "stripline":
            return Stripline(er=er, b=self.sub_h.value() * 1e-3, t=self.sub_t.value() * 1e-6, tand=tand,
                             sigma=sig, name=name)
        if k == "cpw":
            return CPW(er=er, h=self.sub_h.value() * 1e-3, s=self.sub_s.value() * 1e-3,
                       t=self.sub_t.value() * 1e-6, tand=tand, sigma=sig, name=name)
        if k == "coax":
            return Coax(er=er, D=self.sub_D.value() * 1e-3, tand=tand, sigma=sig, name=name)
        return None

    @property
    def disc(self) -> Optional[str]:
        m = self.disc_mode.currentData()
        return m if (self.model_key == "microstrip" and m != "off") else None

    def _fill_presets(self) -> None:
        self.sub_preset.blockSignals(True)
        self.sub_preset.clear()
        presets = LINE_PRESETS.get(self.model_key, {})
        self.sub_preset.addItems(list(presets) + ["Custom"])
        self.sub_preset.blockSignals(False)
        if presets:
            self._apply_preset(schedule=False)

    def _model_changed(self, *_):
        self._fill_presets()
        label = {"stripline": "Ground spacing b"}.get(self.model_key, "Height h")
        lbl = self._tl_form.labelForField(self.sub_h)
        if lbl is not None:
            lbl.setText(label)
        self.schedule()

    def _apply_preset(self, *_, schedule: bool = True):
        p = LINE_PRESETS.get(self.model_key, {}).get(self.sub_preset.currentText())
        if p is None:
            return
        vals = [(self.sub_er, p.er), (self.sub_tand, p.tand), (self.sub_sigma, p.sigma / 1e6)]
        if hasattr(p, "h"):
            vals.append((self.sub_h, p.h * 1e3))
        if hasattr(p, "b"):
            vals.append((self.sub_h, p.b * 1e3))
        if hasattr(p, "t"):
            vals.append((self.sub_t, p.t * 1e6))
        if hasattr(p, "rough"):
            vals.append((self.sub_rough, p.rough * 1e6))
        if hasattr(p, "s"):
            vals.append((self.sub_s, p.s * 1e3))
        if hasattr(p, "D"):
            vals.append((self.sub_D, p.D * 1e3))
        for w, v in vals:
            w.blockSignals(True)
            w.setValue(v)
            w.blockSignals(False)
        if schedule:
            self.schedule()

    def _sub_edited(self, *_):
        self.sub_preset.blockSignals(True)
        self.sub_preset.setCurrentText("Custom")
        self.sub_preset.blockSignals(False)
        self.schedule()

    def open_calculator(self) -> None:
        sub = self.substrate() or LINE_PRESETS["microstrip"]["FR-4 1.6 mm"]
        dlg = MicrostripCalculator(sub, self.f0, self)
        dlg.show()
        self._calc_dialog = dlg

    def design_opts(self) -> dict:
        return {"n_sections": self.n_sections.value(),
                "spacing": math.radians(self.spacing.value()),
                "d0": math.radians(self.d0.value()),
                "n_seg": self.n_seg.value(),
                "taper_rl": self.taper_rl.value(),
                "f_low_ratio": self.f_low_ratio.value(),
                "orientation": self.orientation.currentData(),
                "taper": self.taper.currentText(),
                "frac_bw": self.cheb_bw.value() / 100.0,
                "zc_line": self.zc_line.value(),
                "zc_stub": self.zc_stub.value(),
                "stub_type": self.stub_type.currentData()}

    def _update_option_rows(self) -> None:
        topo = self.topo
        f = self._net_form
        f.setRowVisible(self._q_row_widget, topo in ("Pi", "T"))
        f.setRowVisible(self.qmin_label, topo in ("L", "Pi", "T"))
        for key, (_, w, topos) in self._opt_rows.items():
            show = topo in topos
            if key == "cheb_bw":
                show = show and self.taper.currentText() == "Chebyshev" and self.n_sections.value() > 1
            if key == "vf":
                show = show and self.substrate() is None
                if topo == MANUAL:
                    show = show and any(not p.is_lumped for p in self.manual.parts())
            f.setRowVisible(w, show)
        manual = topo == MANUAL
        if manual != (self.bottom_stack.currentIndex() == 1):
            self.bottom_stack.setCurrentIndex(1 if manual else 0)
            total = sum(self._left_split.sizes())
            if total > 0:          # give the parts editor room; the solutions list needs less
                bottom = min(320, total - 200) if manual else 185
                self._left_split.setSizes([total - bottom, bottom])
        self.reset_btn.setText("Undo optimisation" if manual else "Back to f₀ designs")
        self.reset_btn.setEnabled(not manual or self._manual_undo is not None)
        self.opt_btn.setText("Optimise part values" if manual else "Run optimiser")
        k = self.model_key
        for _, w, models in self._sub_rows:
            self._tl_form.setRowVisible(w, k in models)
        self._tl_form.setRowVisible(self._calc_btn, k != "ideal")

    def selected(self) -> Optional[MatchNetwork]:
        rows = self.solution_table.selectionModel().selectedRows()
        if rows and rows[0].row() < len(self.solutions):
            return self.solutions[rows[0].row()]
        return None

    # ------------------------------------------------------------ logic
    def schedule(self, *_):
        self._redraw_timer.start()

    def open_s1p(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Open one-port Touchstone file", "",
                                              "Touchstone one-port (*.s1p);;All files (*)")
        if path:
            self.load_s1p(path)

    def load_s1p(self, path: str) -> None:
        try:
            model = read_s1p(path)
        except (OSError, TouchstoneError, ValueError) as exc:
            QMessageBox.critical(self, "Touchstone", f"Could not read {os.path.basename(path)}:\n{exc}")
            return
        self.load_model = model
        self.file_label.setText(f"{model.name}: {len(model.freqs)} pts, "
                                f"{eng(model.f_min, 'Hz')} – {eng(model.f_max, 'Hz')}")
        self.file_label.setToolTip(path)
        if not model.in_range(self.f0):
            # move f0 into the measured band so the user sees something useful
            mid = np.sqrt(model.f_min * model.f_max)
            scale, unit = self._freq_scale(mid)
            self.freq_unit.blockSignals(True)
            self.freq.blockSignals(True)
            self.freq_unit.setCurrentText(unit)
            self.freq.setValue(mid / scale)
            self.freq_unit.blockSignals(False)
            self.freq.blockSignals(False)
        self.load_mode.blockSignals(True)
        self.load_mode.setCurrentIndex(1)
        self.load_mode.blockSignals(False)
        self.recompute()

    def open_source_s1p(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Open source one-port Touchstone file", "",
                                              "Touchstone one-port (*.s1p);;All files (*)")
        if path:
            self.load_source_s1p(path)

    def load_source_s1p(self, path: str) -> None:
        """Measured source impedance ZS(f), read like the load (S11 → Z)."""
        try:
            model = read_s1p(path)
        except (OSError, TouchstoneError, ValueError) as exc:
            QMessageBox.critical(self, "Touchstone", f"Could not read {os.path.basename(path)}:\n{exc}")
            return
        self.source_model = model
        self.src_file_label.setText(f"{model.name}: {len(model.freqs)} pts, "
                                    f"{eng(model.f_min, 'Hz')} – {eng(model.f_max, 'Hz')}")
        self.src_file_label.setToolTip(path)
        lo, hi = model.f_min, model.f_max
        if self.using_s1p and self.load_model is not None:      # f0 must suit both files
            lo, hi = max(lo, self.load_model.f_min), min(hi, self.load_model.f_max)
        if not (lo <= self.f0 <= hi) and lo < hi:
            mid = np.sqrt(lo * hi)
            scale, unit = self._freq_scale(mid)
            self.freq_unit.blockSignals(True)
            self.freq.blockSignals(True)
            self.freq_unit.setCurrentText(unit)
            self.freq.setValue(mid / scale)
            self.freq_unit.blockSignals(False)
            self.freq.blockSignals(False)
        self.source_mode.blockSignals(True)
        self.source_mode.setCurrentIndex(1)
        self.source_mode.blockSignals(False)
        self.recompute()

    def recompute(self, fast: bool = False) -> None:
        topo = self.topo
        has_q = topo in ("Pi", "T")
        self._update_option_rows()
        s1p = self.using_s1p and self.load_model is not None
        self.q.setEnabled(has_q and not self.auto_q.isChecked())
        self.auto_q.setEnabled(has_q)
        self.rl.setEnabled(not self.using_s1p)
        self.xl.setEnabled(not self.using_s1p)
        self.rs.setEnabled(not self.using_source_s1p)
        self.xs.setEnabled(not self.using_source_s1p)
        self._update_fit_button()
        if self._sweep_rng is not None and not self.sweep_msg.text():
            self._set_sweep_range(*self._sweep_rng)     # unit may follow a new f0
        self.open_btn.setEnabled(True)

        prev = self.solution_table.currentRow()
        error = None
        if self.optimised:
            self.opt_status.setText("Inputs changed — showing f₀ designs. Run the optimiser again.")
        self.optimised = False
        self._untuned = {}
        self.solutions = []
        try:
            if self.using_source_s1p:
                m = self.source_model
                if m is None:
                    raise MatchingError("Open a .s1p file to use a measured source.")
                if not m.in_range(self.f0):
                    raise MatchingError(
                        f"f₀ = {eng(self.f0, 'Hz')} is outside the source file's range "
                        f"({eng(m.f_min, 'Hz')} – {eng(m.f_max, 'Hz')}).")
                z = complex(m(self.f0))
                if not z.real > 0:
                    raise MatchingError(f"The measured source has Re(ZS) ≤ 0 at f₀ ({fmt_z(z)}).")
                for w, v in ((self.rs, z.real), (self.xs, z.imag)):
                    w.blockSignals(True)
                    w.setValue(v)
                    w.blockSignals(False)
            if self.using_s1p:
                if self.load_model is None:
                    raise MatchingError("Open a .s1p file to use a measured load.")
                if not self.load_model.in_range(self.f0):
                    raise MatchingError(
                        f"f₀ = {eng(self.f0, 'Hz')} is outside the file's range "
                        f"({eng(self.load_model.f_min, 'Hz')} – {eng(self.load_model.f_max, 'Hz')}).")
                z = complex(self.load_model(self.f0))
                for w, v in ((self.rl, z.real), (self.xl, z.imag)):
                    w.blockSignals(True)
                    w.setValue(v)
                    w.blockSignals(False)
                zl = z
            else:
                zl = self.zl
            q = None
            if has_q:
                qmin = min_q(self.zs, zl, topo)
                self.qmin_label.setText(f"Minimum Q for {topo}: {qmin:.3f}")
                if self.auto_q.isChecked():
                    q = qmin
                    self.q.blockSignals(True)
                    self.q.setValue(qmin)
                    self.q.blockSignals(False)
                else:
                    q = self.q.value()
            elif topo == "L":
                self.qmin_label.setText("Q is fixed by ZS and ZL for an L network.")
            if topo == MANUAL:
                # the user's values are used as entered (no E-series snapping); Q still applies
                self.manual.set_context(self.f0, self.z0.value())
                ideal = [build_manual(self.manual.parts(), self.zs, zl, self.f0)]
                l_ser = c_ser = "Exact"
            else:
                ideal = design(topo, self.zs, zl, self.f0, q, **self.design_opts())
                l_ser, c_ser = self.l_series.currentText(), self.c_series.currentText()
            for n in ideal:
                n.load = self.load_model if s1p else None
                n.source = self.source_fn
            sub = self.substrate()
            comp = self.compensate.isChecked() and topo != MANUAL      # manual: values as entered
            self.solutions = [realise(n, l_ser, c_ser, self.q_l.value(), self.q_c.value(),
                                      self.optimise.isChecked(), compensate=comp)
                              for n in ideal]
            if sub is not None:
                self.solutions = [replace(attach_substrate(n, sub), disc=self.disc) for n in self.solutions]
        except (MatchingError, ManualError) as exc:
            error = str(exc)

        self._fill_table(prev)
        if error:
            self.details.setHtml(f"<p style='color:#b91c1c'><b>Cannot design:</b> {error}</p>")
            self.statusBar().showMessage(f"Cannot design: {error}")
        self._refresh_tune_panel()
        self.update_plots(fast=fast)

    def _fill_table(self, prev: Optional[int] = None) -> None:
        t = self.solution_table
        if prev is None:
            prev = t.currentRow()
        spec = self.band_spec()
        t.setHorizontalHeaderItem(4, QTableWidgetItem("Worst loss (band)" if spec else "Loss @f₀"))
        t.blockSignals(True)
        t.setRowCount(len(self.solutions))
        for i, n in enumerate(self.solutions):
            if spec:
                m = band_metrics(n, spec)
                loss_txt = f"{m['worst_loss_db']:.3f} dB" if m["valid"] else "out of data"
            else:
                loss_txt = f"{float(n.losses_db()['total']):.3f} dB"
            items = [n.label, n.response_type, n.summary(),
                     _q_txt(n), loss_txt]
            for j, txt in enumerate(items):
                it = QTableWidgetItem(txt)
                it.setToolTip(txt)
                t.setItem(i, j, it)
        t.blockSignals(False)
        if self.solutions:
            t.selectRow(min(max(prev, 0), len(self.solutions) - 1))

    def run_optimiser(self) -> None:
        spec = self.band_spec()
        if spec is None:
            QMessageBox.warning(self, "Band optimisation", "Enter a valid band (f_lo < f_hi).")
            return
        s1p = self.using_s1p and self.load_model is not None
        if (self.using_s1p and not s1p) or (self.using_source_s1p and self.source_fn is None):
            QMessageBox.warning(self, "Band optimisation", "Open a .s1p file first.")
            return
        zl0 = complex(self.rl.value(), self.xl.value())
        manual = self.topo == MANUAL
        start = None
        if manual:
            try:
                start = build_manual(self.manual.parts(), self.zs, zl0, self.f0,
                                     load=self.load_model if s1p else None, source=self.source_fn)
            except ManualError as exc:
                self.opt_status.setText(f"<span style='color:#b91c1c'>{exc}</span>")
                return
            if not any(e.lock is False for e in start.elements):
                self.opt_status.setText("<span style='color:#b91c1c'>Tick “Opt” for at least one "
                                        "part to let the optimiser change it.</span>")
                return
        QApplication.setOverrideCursor(QCursor(Qt.WaitCursor))
        self.opt_status.setText("Optimising…")
        QApplication.processEvents()
        try:
            q = self.q.value() if self.topo in ("Pi", "T") else None
            zc_rng = (min(self.zc_min.value(), self.zc_max.value()),
                      max(self.zc_min.value(), self.zc_max.value()))
            res = optimise_band(self.topo, self.zs, zl0, self.f0, spec, q=q,
                                opts=self.design_opts(), zc_range=zc_rng,
                                substrate=self.substrate(), disc=self.disc,
                                load=self.load_model if s1p else None, source=self.source_fn,
                                l_series=self.l_series.currentText(),
                                c_series=self.c_series.currentText(),
                                q_l=self.q_l.value(), q_c=self.q_c.value(), start=start)
        except MatchingError as exc:
            QApplication.restoreOverrideCursor()
            self.opt_status.setText(f"<span style='color:#b91c1c'>{exc}</span>")
            return
        QApplication.restoreOverrideCursor()
        # compare with the best closed-form design (as built) over the same band
        base = [m for m in (band_metrics(n, spec) for n in self.solutions) if m["valid"]]
        best = band_metrics(res[0], spec)
        key, unit, better = {
            "worst_loss": ("min_eff", "worst-case efficiency", True),
            "avg_loss": ("avg_eff", "average efficiency", True),
            "worst_rl": ("worst_rl_db", "worst-case RL", True),
        }[spec.goal]

        def fmt(m):
            return f"{m[key]:.1f} dB" if key == "worst_rl_db" else f"{m[key] * 100:.1f} %"

        if manual:
            self._apply_manual_result(start, res[0], fmt(best),
                                      fmt(base[0]) if base else None)
            return
        msg = f"Done: {len(res)} solution(s). Best {unit}: {fmt(best)}"
        if base:
            b0 = max(base, key=lambda m: m[key])
            msg += f" (f₀ designs: {fmt(b0)})"
        self.opt_status.setText(msg)
        self.solutions = res
        self.optimised = True
        self._untuned = {}
        self._fill_table(0)
        self._refresh_tune_panel()
        self.update_plots()

    # ------------------------------------------------------------ plot markers
    MARKER_LEVEL_DEFAULTS = {"RL": "10", "IL": "1", "ML": "1", "S11": "-10", "S21": "-1"}

    def _build_marker_rows(self, layout) -> None:
        """Two rows above the response plots: M1…M6 entries, and the level-marker helper
        (as in RF Filter Designer)."""
        row = QHBoxLayout()
        row.addWidget(QLabel("Markers:"))
        self.marker_edits: List[QLineEdit] = []
        for k in range(MAX_MARKERS):
            lab = QLabel(f"M{k + 1}")
            lab.setStyleSheet(f"color: {MARKER_COLORS[k]}; font-weight: bold;")
            e = QLineEdit()
            e.setFixedWidth(86)
            e.setToolTip("A frequency (bare number = plot unit, or 145M, 2.4G) or a level: "
                         "RL=10, IL=1, S11=-20:2 (2nd crossing)")
            e.editingFinished.connect(self._markers_changed)
            self.marker_edits.append(e)
            row.addSpacing(4)
            row.addWidget(lab)
            row.addWidget(e)
        row.addStretch(1)
        layout.addLayout(row)

        lvl = QHBoxLayout()
        lvl.addWidget(QLabel("Level markers:"))
        self.level_trace = QComboBox()
        self.level_trace.addItems(LEVEL_TRACES)
        self.level_trace.setToolTip("RL = return loss, IL = total loss, ML = mismatch loss; "
                                    "S11 = −RL, S21 = −IL (dB)")
        self.level_db = QLineEdit(self.MARKER_LEVEL_DEFAULTS["RL"])
        self.level_db.setFixedWidth(60)
        self.level_db.returnPressed.connect(self.add_level_markers)
        self.level_trace.currentTextChanged.connect(
            lambda t: self.level_db.setText(self.MARKER_LEVEL_DEFAULTS.get(t, self.level_db.text())))
        add = QPushButton("Add")
        add.setToolTip("Put a marker on every crossing of this level, in the free slots")
        add.clicked.connect(self.add_level_markers)
        at_f0 = QPushButton("M1 = f₀")
        at_f0.clicked.connect(self.marker_at_f0)
        clear = QPushButton("Clear")
        clear.clicked.connect(self.clear_markers)
        self.marker_msg = QLabel()
        self.marker_msg.setWordWrap(False)
        for w in (self.level_trace, QLabel("at"), self.level_db, QLabel("dB"), add, at_f0, clear):
            lvl.addWidget(w)
        lvl.addSpacing(8)
        lvl.addWidget(self.marker_msg, 1)
        layout.addLayout(lvl)
        self._marker_spec_text = None
        self._marker_items: list = []
        self._marker_error = False
        self.marker_message()

    def _build_marker_table(self, layout) -> None:
        t = QTableWidget(0, 9)
        t.verticalHeader().setVisible(False)
        t.setEditTriggers(QAbstractItemView.NoEditTriggers)
        t.setSelectionMode(QAbstractItemView.NoSelection)
        t.setFocusPolicy(Qt.NoFocus)
        t.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        t.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        t.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        t.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        t.hide()
        layout.addWidget(t)
        self.marker_table = t

    def marker_message(self, text: Optional[str] = None, error: bool = False) -> None:
        if not text:
            _, unit = self._freq_scale(self.f0) if hasattr(self, "freq") else (1e6, "MHz")
            text = f"Boxes take a frequency ({unit}) or a level: RL=10, IL=1:2, S21=-3"
        self._marker_error = error
        self.marker_msg.setText(text)
        self.marker_msg.setStyleSheet(f"color: {'#b00020' if error else ('#1a7f37' if text and not text.startswith('Boxes') else '#7b8794')};")

    def marker_texts(self) -> List[str]:
        return [e.text() for e in self.marker_edits]

    def _markers_changed(self) -> None:
        specs = tuple(t.strip() for t in self.marker_texts())
        if specs == self._marker_spec_text:
            return
        self._marker_spec_text = specs
        self.update_plots()

    def clear_markers(self) -> None:
        for e in self.marker_edits:
            e.clear()
        self.marker_message()
        self._markers_changed()

    def marker_at_f0(self) -> None:
        fs, _ = self._freq_scale(self.f0)
        self.marker_edits[0].setText(freq_text(self.f0, fs))
        self._markers_changed()

    def add_level_markers(self) -> None:
        """Put a marker on every crossing of the chosen level, in the free slots."""
        net = self.selected()
        if net is None:
            self.marker_message("Select a network first.", error=True)
            return
        key = self.level_trace.currentText()
        try:
            level = float(self.level_db.text().replace(",", "."))
        except ValueError:
            self.marker_message("The level must be a number in dB.", error=True)
            return
        hits = level_crossings(net, key, level, self._sweep_freqs())
        if not hits:
            self.marker_message(f"{key} does not cross {level:g} dB within the sweep.", error=True)
            return
        free = free_slots(self.marker_texts())
        if not free:
            self.marker_message("All six markers are in use; clear one first.", error=True)
            return
        added = []
        for n, k in enumerate(free[:len(hits)], 1):
            self.marker_edits[k].setText(f"{key}={level:g}" + (f":{n}" if len(hits) > 1 else ""))
            added.append(f"M{k + 1}")
        times = {1: "once", 2: "twice"}.get(len(hits), f"{len(hits)} times")
        msg = f"Added {', '.join(added)}: {key} crosses {level:g} dB {times}"
        if len(hits) > len(added):
            msg += f"; no free slot for the other {len(hits) - len(added)}"
        self._markers_changed()
        self.marker_message(msg + ".")

    def _resolve_markers(self, net: Optional[MatchNetwork], f: np.ndarray, fs: float) -> list:
        texts = self.marker_texts()
        if net is None or not any(t.strip() for t in texts):
            return []
        _, unit = self._freq_scale(self.f0)
        return [it for it in resolve_markers(texts, net, f, fs, unit) if it is not None]

    def _draw_markers(self, net: Optional[MatchNetwork], f: np.ndarray, fs: float, unit: str) -> None:
        """Marker lines, labels, dots on the curves, level lines and the readout table.
        Called by _draw_response after the curves are drawn."""
        self._marker_spec_text = tuple(t.strip() for t in self.marker_texts())
        self._marker_items = []
        t = self.marker_table
        try:
            items = self._resolve_markers(net, f, fs)
        except MarkerError as exc:
            self.marker_message(str(exc), error=True)
            t.hide()
            return
        if self._marker_error:
            self.marker_message()
        elif self.marker_msg.text().startswith("Boxes"):
            self.marker_message()                      # refresh the unit in the hint
        if not items:
            t.hide()
            return
        self._marker_items = items
        show_diss = net.is_realised and any(e.qu for e in net.elements)
        panels = {"rl": self.rl_ax, "loss": self.ml_ax}
        rows, placed = [], []
        for it in items:
            col, label, fm, spec = it["colour"], it["label"], it["f"], it["spec"]
            if spec["kind"] == "level":
                y = spec["level"] if spec["key"] in ("RL", "IL", "ML") else -spec["level"]
                panels[TRACE_PANEL[spec["key"]]].axhline(y, color=col, ls=":", lw=1.0, zorder=1)
            if fm is None:
                rows.append((it, [label, it["desc"], it["note"]] + [""] * 6))
                continue
            r = readout(net, fm)
            inside = f[0] * (1 - 1e-9) <= fm <= f[-1] * (1 + 1e-9)
            xm = fm / fs
            if inside:
                for ax in (self.rl_ax, self.ml_ax):
                    ax.axvline(xm, color=col, ls=":", lw=1.2, zorder=1)
                ys = {self.rl_ax: [r["rl"]], self.ml_ax: [r["total"], r["mismatch"]]
                      + ([r["dissipative"]] if show_diss else [])}
                for ax, vals in ys.items():
                    for y in vals:
                        if math.isfinite(y):
                            ax.plot(xm, y, "o", ms=6, mfc="white", mec=col, mew=1.6, zorder=8)
                ax0 = self.rl_ax
                xf = ax0.transAxes.inverted().transform(ax0.transData.transform((xm, 0)))[0]
                level_row = 0
                while any(rr == level_row and abs(xf - x0) < 0.045 for x0, rr in placed):
                    level_row += 1
                placed.append((xf, level_row))
                ax0.annotate(label, (xm, 1.0), xycoords=("data", "axes fraction"),
                             xytext=(0, 2 + 14 * level_row), textcoords="offset points",
                             ha="center", va="bottom", annotation_clip=False, fontsize=8,
                             fontweight="bold", color=col, zorder=7,
                             bbox=dict(boxstyle="round,pad=0.15", fc="white", ec=col, lw=0.8))
            rl_txt = f"{r['rl']:.2f}" if r["rl"] < 100 else "> 100"
            vswr_txt = ("∞" if not math.isfinite(r["vswr"]) else
                        f"{r['vswr']:.3f}" if r["vswr"] < 1e4 else f"{r['vswr']:.4g}")
            rows.append((it, [label, it["desc"], freq_text(fm, fs) + ("" if inside else " *"),
                              rl_txt, vswr_txt, f"{r['total']:.3f}", f"{r['mismatch']:.3f}",
                              f"{r['dissipative']:.3f}", fmt_z(r["zin"])]))
        if placed:                                  # room for the label rows under the title
            self.rl_ax.set_title(self.rl_ax.get_title(), fontsize=9, color="#52606d",
                                 pad=6 + 14 * (1 + max(rr for _, rr in placed)))
        t.setHorizontalHeaderLabels(["Marker", "Set by", f"Freq ({unit})", "RL (dB)", "VSWR",
                                     "Loss (dB)", "Mismatch (dB)", "Dissipated (dB)", "Zin (Ω)"])
        t.setRowCount(len(rows))
        for i, (it, vals) in enumerate(rows):
            for j, v in enumerate(vals):
                cell = QTableWidgetItem(v)
                cell.setTextAlignment(Qt.AlignCenter)
                if j == 0:
                    cell.setForeground(QColor(it["colour"]))
                    fnt = cell.font()
                    fnt.setBold(True)
                    cell.setFont(fnt)
                t.setItem(i, j, cell)
        t.resizeRowsToContents()
        h = t.horizontalHeader().height() + sum(t.rowHeight(i) for i in range(len(rows))) + 4
        t.setFixedHeight(h)
        t.show()

    def _smith_markers(self, net: MatchNetwork) -> None:
        """Marker points (Zin at the marker frequency) on the Smith chart."""
        try:
            fs, _ = self._freq_scale(self.f0)
            items = self._resolve_markers(net, self._sweep_freqs(), fs)
        except (MarkerError, ValueError):
            return
        for it in items:
            if it["f"] is None:
                continue
            z = complex(np.asarray(net.zin(np.array([it["f"]])))[0])
            if not np.isfinite(z):
                continue
            g = gamma_from_z(z, self.smith.z0)
            self._add_smith_trace(f"{it['label']} Zin", [it["f"]], [z])
            self.smith_ax.plot(g.real, g.imag, "o", ms=7, mfc="white", mec=it["colour"], mew=1.8,
                               zorder=8)
            self.smith_ax.annotate(it["label"], (g.real, g.imag), xytext=(5, 4),
                                   textcoords="offset points", fontsize=8, fontweight="bold",
                                   color=it["colour"], zorder=9)

    # ------------------------------------------------------------ manual mode
    def copy_to_manual(self) -> None:
        """Load the selected solution (as built) into the manual parts editor."""
        net = self.selected()
        if net is None or self.topo == MANUAL:
            return
        self.manual.set_parts(parts_from_network(net), emit=False)
        self._manual_undo = None
        self.topology.setCurrentIndex(self.topology.findData(MANUAL))
        self._redraw_timer.stop()
        self.recompute()
        self.statusBar().showMessage(f"{net.label} copied to Manual mode.")

    def _apply_manual_result(self, start: MatchNetwork, best: MatchNetwork, best_txt: str,
                             start_txt: Optional[str]) -> None:
        """Write an optimised manual network back into the parts editor."""
        self._manual_undo = self.manual.parts()
        new = parts_from_network(best)
        n = len(best.elements)
        idle = sorted(str(n - i) for i in negligible_elements(best, self.band_spec())
                      if not best.elements[i].lock)          # row numbers, source = 1
        self.manual.set_parts(new, emit=False)
        self.optimised = False
        self._redraw_timer.stop()
        self.recompute()
        msg = f"Optimised: {best_txt}" + (f" (start: {start_txt})" if start_txt else "") + "."
        if idle:
            msg += (f" Part{'s' if len(idle) > 1 else ''} {', '.join(idle)} "
                    f"{'have' if len(idle) > 1 else 'has'} almost no effect (< 0.05 dB) and "
                    f"{'are' if len(idle) > 1 else 'is'} probably not needed.")
        self.opt_status.setText(msg + " Undo restores the previous values.")

    def _reset_clicked(self) -> None:
        if self.topo == MANUAL:
            if self._manual_undo is not None:
                parts, self._manual_undo = self._manual_undo, None
                self.manual.set_parts(parts, emit=False)
                self._redraw_timer.stop()
                self.recompute()
                self.opt_status.setText("Previous part values restored.")
            return
        self.recompute()

    def _sync_manual(self, row: int) -> None:
        """Show tuned / dragged values in the parts editor."""
        if self.topo == MANUAL and 0 <= row < len(self.solutions):
            self.manual.show_values(parts_from_network(self.solutions[row]))

    # ------------------------------------------------------------ tuning
    def _on_selection(self) -> None:
        self._refresh_tune_panel()
        self.update_plots()

    def _refresh_tune_panel(self) -> None:
        row = self.solution_table.currentRow()
        net = self.selected()
        self.tune.set_network(net, self._untuned.get(row), self.l_series.currentText(),
                              self.c_series.currentText())

    def _on_tune(self, values: list) -> None:
        row = self.solution_table.currentRow()
        if self.selected() is None:
            return
        self._apply_tune(row, values)
        self._tune_timer.start()

    def _apply_tune(self, row: int, values: list) -> None:
        """Replace the row's network by a tuned copy with the given tune values."""
        net = self.solutions[row]
        orig = self._untuned.setdefault(row, net)
        changed = any(abs(v / e.component_value(net.f0) - 1) > 1e-9
                      for v, e in zip(values, orig.elements))
        if changed:
            els = [e.with_tune(v) for e, v in zip(orig.elements, values)]
            tuned = replace(orig, elements=els, label=f"{orig.label} (tuned)")
            tuned.band, tuned.notes = orig.band, list(orig.notes)
            self.solutions[row] = tuned
        else:
            self.solutions[row] = orig
            self._untuned.pop(row, None)
        self._update_row(row)
        self._sync_manual(row)

    def _on_tune_reset(self) -> None:
        row = self.solution_table.currentRow()
        if row in self._untuned:
            self.solutions[row] = self._untuned.pop(row)
            self._update_row(row)
            self._sync_manual(row)
            self._refresh_tune_panel()
            self.update_plots()

    def _update_row(self, row: int) -> None:
        n = self.solutions[row]
        spec = self.band_spec()
        if spec:
            m = band_metrics(n, spec)
            loss_txt = f"{m['worst_loss_db']:.3f} dB" if m["valid"] else "out of data"
        else:
            loss_txt = f"{float(n.losses_db()['total']):.3f} dB"
        for j, txt in enumerate([n.label, n.response_type, n.summary(),
                                 _q_txt(n), loss_txt]):
            it = self.solution_table.item(row, j)
            if it is not None:
                it.setText(txt)
                it.setToolTip(txt)

    # ------------------------------------------------------------ drawing
    def _replot(self, *_args) -> None:
        """Slot for option widgets. Qt passes the new state (a bool or an index),
        which must not reach update_plots' ``fast`` flag: True there skips the
        response plot, so Log frequency axis and Sweep span seemed to do nothing."""
        self.update_plots()

    def update_plots(self, fast: bool = False) -> None:
        """Redraw everything; ``fast`` skips the frequency-response plot
        (used while dragging, redrawn on release)."""
        net = self.selected()
        tab = self.plot_tabs.currentIndex()
        if tab == 0:
            self._draw_smith(net)
            draw_schematic(self.sch_ax, net, self.show_nodes.isChecked())
            self.sch_canvas.draw_idle()
            self._smith_dirty = False
        else:
            self._smith_dirty = True
        if tab == 1 and not fast:
            self._draw_response(net)
            self._resp_dirty = False
        else:
            self._resp_dirty = True       # drawn when its tab is shown
        if tab == 2 and not fast:
            self._draw_layout(net)
            self._layout_dirty = False
        else:
            self._layout_dirty = True
        if net is not None:
            self.details.setHtml(self._details_html(net))
        if tab == 4 and not fast:
            self.mc_panel.design_changed()

    # -- layout --------------------------------------------------------------
    def current_layout(self, net: Optional[MatchNetwork] = None):
        """(Layout or None, message)."""
        net = net or self.selected()
        if net is None:
            return None, "Select a solution."
        sub = self.substrate()
        if sub is None:
            return None, ("Choose a physical line model (microstrip or stripline) in the "
                          "Transmission lines panel to generate a layout.")
        try:
            lay = build_layout(net, z_feed=self.z0.value(), feed_len=self.feed_len.value() * 1e-3,
                               disc_mode=self.disc, sub=sub)
        except LayoutError as exc:
            return None, str(exc)
        return lay, "\n".join(lay.warnings)

    def _draw_layout(self, net: Optional[MatchNetwork]) -> None:
        lay, msg = self.current_layout(net)
        draw_layout(self.layout_ax, lay, msg)
        self.layout_msg.setText(msg if lay is not None else "")
        self.layout_canvas.draw_idle()

    def export_dxf(self) -> None:
        lay, msg = self.current_layout()
        if lay is None:
            QMessageBox.warning(self, "Layout export", msg)
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export DXF", "matching_network.dxf", "DXF (*.dxf)")
        if path:
            with open(path, "w", encoding="ascii", errors="replace") as fh:
                fh.write(to_dxf(lay))
            self.statusBar().showMessage(f"Wrote {path}")

    def export_gerber(self) -> None:
        lay, msg = self.current_layout()
        if lay is None:
            QMessageBox.warning(self, "Layout export", msg)
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export Gerber (base name)", "matching_network.gtl",
                                              "Gerber (*.gtl)")
        if path:
            files = export_gerber_set(lay, path)
            self.statusBar().showMessage("Wrote " + ", ".join(os.path.basename(f) for f in files))

    def _draw_smith(self, net: Optional[MatchNetwork]) -> None:
        sc = self.smith
        sc.z0 = self.z0.value()
        sc.show_admittance = self.show_adm.isChecked()
        sc.draw_grid()
        self._smith_traces = []         # (label, freqs Hz, Γ): frequency readout on hover

        qs = self.q_arc_values()
        if qs:
            sc.plot_q_arcs(qs)
        vs = self.vswr_circle_values()
        if vs:
            about_zs = self.vswr_ref.currentData() == "zs"
            try:
                sc.plot_vswr_circles(vs, self.zs if about_zs else None)
            except ValueError:
                pass

        if self.using_s1p and self.load_model is not None:
            sc.plot_locus(self.load_model.z, color=LOAD_COLOR)
            m = self.load_model
            self._add_smith_trace("ZL", m.freqs, m.z)
            for fe, txt in ((m.f_min, "start"), (m.f_max, "stop")):
                g = gamma_from_z(complex(m(fe)), sc.z0)
                self.smith_ax.annotate(eng(fe, "Hz"), (g.real, g.imag), xytext=(4, 4),
                                       textcoords="offset points", fontsize=7, color=LOAD_COLOR)

        if self.source_fn is not None:
            # the target: ZS*(f), which Zin should follow across the band
            m = self.source_model
            sc.plot_locus(np.conj(m.z), color=TARGET_COLOR)
            self._add_smith_trace("ZS*", m.freqs, np.conj(m.z))
            for fe in (m.f_min, m.f_max):
                g = gamma_from_z(complex(np.conj(m(fe))), sc.z0)
                self.smith_ax.annotate(eng(fe, "Hz"), (g.real, g.imag), xytext=(4, -10),
                                       textcoords="offset points", fontsize=7, color=TARGET_COLOR)

        if self.show_all.isChecked():
            for other in self.solutions:
                if other is net:
                    continue
                for seg in other.path():
                    sc.plot_path(seg, color="#cbd2d9", lw=1.2, arrow=False)

        if net is not None:
            if self.show_ideal.isChecked() and net.ideal is not None and net.is_realised:
                for seg in net.ideal.path():
                    sc.plot_path(seg, color="#9aa5b1", lw=1.0, arrow=False)
            if self.show_sweep.isChecked():
                fz = self._smith_sweep_freqs(net)
                zz = net.zin(fz)
                sc.plot_locus(zz, color="#7b8794")
                self._add_smith_trace("Zin", fz, zz)
            spec = self.band_spec()
            if spec is not None:
                fb = np.geomspace(spec.f_lo, spec.f_hi, 101)
                zb = net.zin(fb)
                self._add_smith_trace("Zin", fb, zb)
                gb = gamma_from_z(zb, sc.z0)
                self.smith_ax.plot(gb.real, gb.imag, color="#16a34a", lw=6, alpha=0.3,
                                   solid_capstyle="round", zorder=4)
            for k, seg in enumerate(net.path()):
                sc.plot_path(seg, color=PATH_COLORS[k % len(PATH_COLORS)])
            nodes = net.intermediate_impedances()
            n_el = len(net.elements)
            for k, i in self._labelled_nodes(net):
                movable = not net.elements[i].fixed
                if k < n_el:
                    sc.plot_point(nodes[k], f"N{k}", "#52606d" if movable else "#9aa5b1",
                                  size=6 if movable else 4, offset=(6, -10))
            if n_el:
                sc.plot_point(complex(net.zin()), "Zin", "#111827", marker="x", size=7, offset=(-26, -16))
                self._add_smith_trace("Zin", [self.f0], [complex(net.zin())])
            self._smith_markers(net)

        zl0 = complex(self.rl.value(), self.xl.value())
        sc.plot_point(zl0, "ZL", LOAD_COLOR)
        if abs(self.zs.imag) < 1e-9 * abs(self.zs):
            sc.plot_point(self.zs, "ZS = ZS*", TARGET_COLOR, marker="*", size=13)
        else:
            sc.plot_point(self.zs, "ZS", SRC_COLOR)
            sc.plot_point(self.zs.conjugate(), "ZS*", TARGET_COLOR, marker="*", size=13,
                          offset=(8, -12))
        self.smith_ax.set_title(f"Smith chart  (Z₀ = {sc.z0:g} Ω,  f₀ = {eng(self.f0, 'Hz')})",
                                fontsize=10, color="#323f4b")
        self.smith_canvas.draw_idle()

    def sweep_limits(self) -> tuple:
        """(start, stop) in Hz of the response sweep."""
        if self.sweep_mode.currentData() == "range" and self._sweep_rng is not None:
            return self._sweep_rng
        span = float(self.span.currentText())
        return self.f0 / span, self.f0 * span

    def _sweep_freqs(self) -> np.ndarray:
        """Frequencies of the response plot (also used by level markers, the Smith
        'response sweep' Zin curve and Export Zin).  Wide sweeps get more points."""
        lo, hi = self.sweep_limits()
        n = 801 if hi / lo <= 10 else 1601
        if self.log_f.isChecked():
            return np.geomspace(lo, hi, n)
        return np.linspace(lo, hi, n)

    def _smith_sweep_freqs(self, net: MatchNetwork) -> np.ndarray:
        r = self.sweep_range.currentData()
        if r == "resp":
            return self._sweep_freqs()
        return np.linspace((1 - r) * net.f0, (1 + r) * net.f0, 161)

    def _sweep_widgets_visible(self) -> None:
        rng = self.sweep_mode.currentData() == "range"
        self.span.setVisible(not rng)
        for w in (self.f_start_lbl, self.f_start, self.f_stop_lbl, self.f_stop, self.f_unit_lbl):
            w.setVisible(rng)
        self._update_fit_button()

    def _sweep_mode_changed(self, *_args) -> None:
        if self.sweep_mode.currentData() == "range" and self._sweep_rng is None:
            span = float(self.span.currentText())      # start from the current span
            self._set_sweep_range(self.f0 / span, self.f0 * span)
        self._sweep_widgets_visible()
        self.sweep_msg.clear()
        self.update_plots()

    def _update_fit_button(self) -> None:
        load = self.using_s1p and self.load_model is not None
        src = self.source_fn is not None
        show = self.sweep_mode.currentData() == "range" and (load or src)
        self.fit_s1p_btn.setVisible(show)
        self.fit_overlap_btn.setVisible(show)
        self.fit_overlap_btn.setEnabled(load and src)   # one file: both buttons are the same

    def _set_sweep_range(self, lo: float, hi: float) -> None:
        self._sweep_rng = (float(lo), float(hi))
        fs, unit = self._freq_scale(self.f0)
        self.f_start.setText(freq_text(lo, fs))
        self.f_stop.setText(freq_text(hi, fs))
        self.f_unit_lbl.setText(unit)
        for w in (self.f_start, self.f_stop):
            w.setStyleSheet("")

    def _sweep_range_edited(self) -> None:
        fs, _ = self._freq_scale(self.f0)
        vals = []
        for w in (self.f_start, self.f_stop):
            try:
                spec = parse_marker_spec(w.text(), fs)
                vals.append(spec["f"] if spec["kind"] == "freq" else None)
            except MarkerError:
                vals.append(None)
        bad = [w for w, v in zip((self.f_start, self.f_stop), vals) if v is None]
        msg = ""
        if not bad:
            lo, hi = vals
            if hi <= lo:
                bad, msg = [self.f_stop], "Stop must be above start."
            elif hi / lo > 1e4:
                bad, msg = [self.f_stop], "At most a 10 000 : 1 range."
        else:
            msg = "Enter a frequency, e.g. 50 or 2.4G."
        for w in (self.f_start, self.f_stop):
            w.setStyleSheet("QLineEdit { border: 1px solid #b91c1c; }" if w in bad else "")
        self.sweep_msg.setText(msg)
        if bad:
            return
        if self._sweep_rng != (vals[0], vals[1]):
            self._set_sweep_range(*vals)
            self.update_plots()

    def fit_sweep_to_s1p(self, mode: str = "union") -> None:
        """Sweep exactly over the measured data range.  With source and load both
        measured, ``mode`` chooses "union" (All .s1p frequencies: lowest to highest
        frequency in either file) or "overlap" (.s1p frequency overlap: where both
        files have data).  v0.10.4; v0.10.3 had union only, earlier versions overlap."""
        ranges = []
        if self.using_s1p and self.load_model is not None:
            ranges.append((self.load_model.f_min, self.load_model.f_max))
        if self.source_fn is not None:
            ranges.append((self.source_model.f_min, self.source_model.f_max))
        if not ranges:
            return
        if mode == "overlap":
            lo, hi = max(r[0] for r in ranges), min(r[1] for r in ranges)
            if hi <= lo:
                self.sweep_msg.setText("The ZS and ZL files do not overlap in frequency; "
                                       "sweep range unchanged")
                return
        else:
            lo, hi = min(r[0] for r in ranges), max(r[1] for r in ranges)
        if hi > lo:
            self._set_sweep_range(lo, hi)
            self.sweep_msg.clear()
            self.update_plots()

    def _missing_data_spans(self, f):
        """[(lo, hi, text)] in Hz: parts of the sweep outside a measured file's data,
        where ZS(f) or ZL(f) is undefined and the response is blank."""
        files = []
        if self.using_s1p and self.load_model is not None:
            files.append(("ZL", self.load_model))
        if self.source_fn is not None and self.source_model is not None:
            files.append(("ZS", self.source_model))
        net = getattr(self, "_resp_net", None)          # S-parameter blocks (Manual mode)
        if net is not None:
            for k, (_g, els) in enumerate(net.display_items(), 1):
                if els[0].kind == "sparam":
                    files.append((f"SP{k}", els[0].sblock))
        f_lo, f_hi = float(f[0]), float(f[-1])
        edges = sorted({f_lo, f_hi} | {x for _, m in files for x in (m.f_min, m.f_max)
                                        if f_lo < x < f_hi})
        spans = []
        for a, b in zip(edges[:-1], edges[1:]):
            mid = 0.5 * (a + b)
            missing = [k for k, m in files if not (m.f_min <= mid <= m.f_max)]
            if missing:
                txt = "no " + " or ".join(missing) + " data"
                if spans and spans[-1][2] == txt and spans[-1][1] == a:
                    spans[-1] = (spans[-1][0], b, txt)
                else:
                    spans.append((a, b, txt))
        return spans

    def _shade_missing_data(self, f, fs) -> None:
        for a, b, txt in self._missing_data_spans(f):
            for ax in (self.rl_ax, self.ml_ax):
                ax.axvspan(a / fs, b / fs, color="#9aa5b1", alpha=0.18, lw=0, zorder=0)
            self.rl_ax.text(0.5 * (a + b) / fs, 0.5, txt, transform=self.rl_ax.get_xaxis_transform(),
                            ha="center", va="center", fontsize=8, color="#52606d",
                            clip_on=True)

    def _draw_response(self, net: Optional[MatchNetwork]) -> None:
        self.rl_ax.clear()
        self.ml_ax.clear()
        self._resp_net = net
        f0 = self.f0
        f = self._sweep_freqs()
        fs, unit = self._freq_scale(f0)
        x = f / fs

        if self.show_all.isChecked():
            for n in self.solutions:
                if n is not net:
                    self.rl_ax.plot(x, return_loss_db(np.abs(n.gamma(f))), lw=1.0, alpha=0.5,
                                    label=n.label, gid=f"{n.label} RL")
                    self.ml_ax.plot(x, n.losses_db(f)["total"], lw=1.0, alpha=0.5,
                                    gid=f"{n.label} loss")
        if net is not None:
            self.rl_ax.plot(x, return_loss_db(np.abs(net.gamma(f))), lw=2.2, color="#2563eb",
                            label=f"{net.label} (as built)" if net.is_realised else net.label,
                            gid="RL")
            if net.is_realised and net.ideal is not None:
                self.rl_ax.plot(x, return_loss_db(np.abs(net.ideal.gamma(f))), lw=1.2,
                                color="#2563eb", ls="--", alpha=0.7, label=f"{net.label} (ideal)",
                                gid="RL ideal")
            unc = net.comp["uncompensated"] if net.comp and net.comp["ok"] else None
            if unc is not None:                     # ESR compensation: show the "before"
                self.rl_ax.plot(x, return_loss_db(np.abs(unc.gamma(f))), lw=1.2, color="#7b8794",
                                ls=":", label="before ESR compensation", gid="RL before comp.")
                self.ml_ax.plot(x, unc.losses_db(f)["total"], lw=1.2, color="#7b8794", ls=":",
                                label="Total loss before compensation", gid="Loss before comp.")
            lo = net.losses_db(f)
            self.ml_ax.plot(x, lo["total"], lw=2.2, color="#2563eb", label="Total (transducer) loss",
                            gid="Total loss")
            self.ml_ax.plot(x, lo["mismatch"], lw=1.2, color="#d97706", label="Mismatch loss",
                            gid="Mismatch")
            if net.is_realised and any(e.qu for e in net.elements):
                self.ml_ax.plot(x, lo["dissipative"], lw=1.2, color="#b91c1c", ls="--",
                                label="Dissipated in components", gid="Dissipated")
            self.ml_ax.legend(fontsize=8, loc="upper right")

        spec = self.band_spec()
        for ax in (self.rl_ax, self.ml_ax):
            if spec is not None:
                ax.axvspan(spec.f_lo / fs, spec.f_hi / fs, color="#16a34a", alpha=0.08, lw=0)
            ax.axvline(f0 / fs, color="#7b8794", lw=0.8, ls="--")
            ax.grid(True, alpha=0.3)
            if self.log_f.isChecked():
                ax.set_xscale("log")
                # plain 1-2-5 frequency labels (10, 20, 50 …) instead of 10¹, 10²
                ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
                ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}"))
                ax.xaxis.set_minor_formatter(NullFormatter())
        self.ml_ax.set_xlim(f[0] / fs, f[-1] / fs)        # no margin: never below 0 Hz
        self.rl_ax.axhline(10, color=SRC_COLOR, lw=0.8, ls=":")
        self.rl_ax.set_ylim(0, 40)
        self.rl_ax.invert_yaxis()
        self.rl_ax.set_ylabel("Return loss (dB)")
        self.ml_ax.set_ylabel("Loss (dB)")
        # cap the loss axis: a transmission zero (e.g. a stub becoming a short) would
        # otherwise stretch it to hundreds of dB and flatten everything else
        ys = [ln.get_ydata() for ln in self.ml_ax.get_lines()]
        ys = np.concatenate([np.asarray(y, dtype=float) for y in ys]) if ys else np.array([1.0])
        ys = ys[np.isfinite(ys)]
        top = float(ys.max()) if ys.size else 1.0
        # 0 dB at the top, loss increasing downward (as an S21 plot is read)
        self.ml_ax.set_ylim(min(max(top * 1.05, 0.5), 40.0), 0)
        self.ml_ax.set_xlabel(f"Frequency ({unit})")
        self._shade_missing_data(f, fs)
        self._resp_traces = [(ax, ln.get_gid(), np.asarray(ln.get_xdata(), float),
                              np.asarray(ln.get_ydata(), float), ln.get_color())
                             for ax in (self.rl_ax, self.ml_ax) for ln in ax.get_lines()
                             if ln.get_gid() and len(ln.get_xdata()) > 2]
        self._resp_unit = (fs, unit)
        load_txt = (f"measured load ({self.load_model.name})"
                    if self.using_s1p and self.load_model else "ZL constant over frequency")
        src_txt = (f"measured source ({self.source_model.name})" if self.source_fn is not None
                   else "ZS constant")
        self.rl_ax.set_title(f"{src_txt}; {load_txt}", fontsize=9, color="#52606d")
        if net is not None:
            self.rl_ax.legend(fontsize=8, loc="lower right")
        try:
            self._draw_markers(net, f, fs, unit)
        except Exception as exc:            # markers must never stop the plot
            self.marker_message(f"Marker error: {exc}", error=True)
        self.resp_canvas.draw_idle()

    @staticmethod
    def _freq_scale(f0: float):
        for unit in ("GHz", "MHz", "kHz"):
            if f0 >= FREQ_UNITS[unit]:
                return FREQ_UNITS[unit], unit
        return 1.0, "Hz"

    def _details_html(self, net: MatchNetwork) -> str:
        ideal = net.ideal or net
        rows, lengths, warns = [], [], []
        lam = 299_792_458.0 * self.vf.value() / net.f0
        f0 = net.f0
        for i, ((grp, els), (_, iels)) in enumerate(zip(net.display_items(), ideal.display_items()), 1):
            e, ei = els[0], iels[0]
            if grp:                                    # collapsed tapered line
                th, thi = sum(x.theta for x in els), sum(x.theta for x in iels)
                err = (th / thi - 1) * 100
                rows.append(f"<tr><td>{i}</td><td>{grp} ({len(els)} seg)</td>"
                            f"<td style='color:#0f766e'><b>{els[0].zc:.4g}→{els[-1].zc:.4g} Ω "
                            f"{math.degrees(th):.4g}°</b></td><td>{math.degrees(thi):.4g}°</td>"
                            f"<td>{'0.0' if abs(err) < 0.05 else f'{err:+.1f}'} %</td><td>—</td></tr>")
            else:
                color = ("#0f766e" if e.is_distributed else "#7c3aed" if e.is_special
                         else ("#c2410c" if e.is_inductor else "#1d4ed8"))
                iv = ei.ideal_value(f0)
                err = (e.component_value(f0) / iv - 1) * 100 if iv else 0.0
                part = (f"{e.component_type} {e.component_str(f0)}" if not e.is_lc
                        else f"{e.component_type} = {e.component_str(f0)}")
                qu = "—" if not e.is_lc else ("%g" % e.qu if e.qu else "∞")
                rows.append(f"<tr><td>{i}</td><td>{e.position}</td>"
                            f"<td style='color:{color}'><b>{part}</b></td>"
                            f"<td>{ei.ideal_str(f0)}</td><td>{'0.0' if abs(err) < 0.05 else f'{err:+.1f}'} %</td>"
                            f"<td>{qu}</td></tr>")
            if not e.is_distributed:
                continue
            if e.sub is not None:                      # microstrip geometry
                geo = [x.geometry(f0) for x in els]
                ws = [g_[0] for g_ in geo]
                length = sum(g_[1] for g_ in geo)
                if e.stub == "open":
                    length -= e.sub.open_end_dl(ws[0], f0)
                loss = sum(float(e.sub.loss_db_per_m(g_[0], f0)) * g_[1] for g_ in geo)
                dn = e.sub.dim_name
                wtxt = (f"{dn} {ws[0] * 1e3:.3f} mm" if len(ws) == 1
                        else f"{dn} {min(ws) * 1e3:.3f}–{max(ws) * 1e3:.3f} mm")
                lengths.append(f"#{i}: {wtxt}, ℓ {length * 1e3:.2f} mm"
                               + (" (open-end corrected)" if e.stub == "open" else "")
                               + f", {loss:.3f} dB")
                for x, g_ in zip(els, geo):
                    if abs(float(x.sub.zc(g_[0], f0)) - x.zc) > 0.01 * x.zc:
                        warns.append(f"#{i}: {x.zc:.4g} Ω is not realisable on this substrate")
                        break
                    if g_[0] < 0.1e-3:
                        warns.append(f"#{i}: {x.sub.dim_name} = {g_[0] * 1e6:.0f} µm (< 0.1 mm)")
                        break
                if e.stub and e.kind == "series" and not e.sub.series_stub_ok:
                    warns.append(f"#{i}: series stubs are not realisable in {e.sub.label.lower()} "
                                 "(use CPW, coax or a balanced line)")
            else:
                frac = sum(x.theta for x in els) / (2 * math.pi)
                lengths.append(f"#{i}: {frac:.4f} λ = {eng(frac * lam, 'm')}")
        if lengths:
            sub_ = next((x.sub for x in net.elements if x.sub is not None), None)
            title = (sub_.label + (f", discontinuities: {net.disc}" if net.disc else "")
                     if sub_ is not None else f"Physical lengths (VF {self.vf.value():g})")
            rows.append(f"<tr><td colspan='6' style='color:#52606d'>{title}: "
                        + "; ".join(lengths) + "</td></tr>")
        if warns:
            rows.append("<tr><td colspan='6' style='color:#b91c1c'>⚠ " + "<br>⚠ ".join(warns) + "</td></tr>")
        zin = net.zin()
        g = abs(net.gamma())
        lo = net.losses_db()
        gt = net.transducer_gain()
        bw = net.bandwidth(10)
        bw_txt = (f"{eng(bw[0], 'Hz')} – {eng(bw[1], 'Hz')}  (≈ {eng(bw[1] - bw[0], 'Hz')})"
                  if bw else "—")
        nodes = net.intermediate_impedances()
        node_txt = "<br>".join(f"N{k}: {fmt_z(nodes[k])}" for k, _ in self._labelled_nodes(net)
                               if k < len(nodes) - 1)
        extra = f"<br>Virtual resistance R<sub>v</sub> = {net.r_virtual:.4g} Ω" if net.r_virtual else ""
        band_html = ""
        comp_html = ""
        c = net.comp
        if c is not None:
            if c["ok"] and c["uncompensated"] is not None:
                u = c["uncompensated"]
                lu = float(u.losses_db()["total"])
                gu = c["gamma_before"]
                comp_html = (
                    "<p><b>ESR compensation:</b> values re-solved for the parts' loss.<br>"
                    f"Before: |Γ| = {gu:.3f} (RL {_rl_text(gu)}), total loss "
                    f"{lu:.3f} dB.  After: RL {_rl_text(g)}, total loss "
                    f"{float(lo['total']):.3f} dB ({float(lo['total']) - lu:+.3f} dB).<br>"
                    "<span style='color:#52606d'>Δ in the table is the change from the ideal "
                    "value. With lossy parts an exact input match is not quite maximum power "
                    "to the load, so the loss can rise slightly.</span>"
                    + (f"<br><span style='color:#b45309'>{c['message']}</span>" if c["message"] else "")
                    + "</p>")
            elif not c["ok"] and c["message"]:
                comp_html = f"<p style='color:#b91c1c'><b>ESR compensation:</b> {c['message']}</p>"
        spec = self.band_spec()
        if spec is not None:
            m = band_metrics(net, spec)
            if m["valid"]:
                band_html = (f"<p><b>Over the band {eng(spec.f_lo, 'Hz')} – {eng(spec.f_hi, 'Hz')}:</b><br>"
                             f"Worst-case loss = {m['worst_loss_db']:.3f} dB "
                             f"(min efficiency {m['min_eff'] * 100:.1f} %)<br>"
                             f"Average efficiency = {m['avg_eff'] * 100:.1f} %<br>"
                             f"Worst-case return loss = {m['worst_rl_db']:.1f} dB</p>")
            else:
                band_html = "<p style='color:#b91c1c'>Band extends outside the measured load or source data.</p>"
        if net.band is not None:
            extra += f"<br><i>Band-optimised ({GOALS[net.band.goal]}); Δ is vs. the f₀ closed-form start.</i>"
        return (f"<b>{net.label}</b> — {net.response_type}, {'node' if (net.band or net.topology not in ('L', 'Pi', 'T')) else 'design'} Q = {_q_txt(net)}{extra}"
                "<table cellpadding='3' style='margin-top:6px'>"
                "<tr><th>#</th><th>Position</th><th>Part</th><th>Ideal</th><th>Δ</th><th>Qu</th></tr>"
                + "".join(rows) + "</table>"
                f"<p><b>At f₀ (as built):</b><br>"
                f"Z<sub>in</sub> = {fmt_z(zin)}   (target ZS* = {fmt_z(net.zs.conjugate())})<br>"
                f"|Γ| = {g:.2e},  return loss = {_rl_text(g)},  VSWR = {float(vswr(g)):.3f}<br>"
                f"Mismatch loss = {float(lo['mismatch']):.3f} dB<br>"
                f"Component dissipation = {float(lo['dissipative']):.3f} dB<br>"
                f"<b>Total loss = {float(lo['total']):.3f} dB  (efficiency {gt * 100:.1f} %)</b><br>"
                f"10 dB return-loss band: {bw_txt}</p>"
                + comp_html
                + band_html
                + (f"<p style='color:#52606d'>Node impedances (load → source):<br>{node_txt}</p>"
                   if node_txt else ""))

    # ------------------------------------------------------------ events
    # -- dragging -------------------------------------------------------
    @staticmethod
    def _labelled_nodes(net: MatchNetwork):
        """(k, i) pairs: node k (after element i = k−1) worth showing / dragging.
        Internal nodes of a grouped (tapered) line are skipped."""
        els, out = net.elements, []
        for k in range(1, len(els) + 1):
            e = els[k - 1]
            if e.group and k < len(els) and els[k].group == e.group:
                continue
            out.append((k, k - 1))
        return out

    def _drag_targets(self) -> dict:
        """Draggable points and their current impedances.  Markers: 'ZS',
        'ZS*', 'ZL'.  Network nodes: 'node:k' (k = 1 … n, n is Zin)."""
        t = {} if self.using_source_s1p else {"ZS": self.zs, "ZS*": self.zs.conjugate()}
        if not self.using_s1p:
            t["ZL"] = self.zl
        net = self.selected()
        if net is not None and net.elements:
            nodes = net.intermediate_impedances()
            for k, i in self._labelled_nodes(net):
                if not net.elements[i].fixed:
                    t[f"node:{k}"] = nodes[k]
        return t

    def _hit(self, event, tol_px: float = 10.0) -> Optional[str]:
        """Nearest draggable point.  Markers win ties with network nodes
        unless Shift is held (useful when Zin sits on top of ZS*)."""
        if event.inaxes is not self.smith_ax or event.x is None:
            return None
        best = {"marker": (None, tol_px), "node": (None, tol_px)}
        for name, z in self._drag_targets().items():
            g = gamma_from_z(z, self.z0.value())
            px, py = self.smith_ax.transData.transform((g.real, g.imag))
            d = float(np.hypot(px - event.x, py - event.y))
            cls = "node" if name.startswith("node:") else "marker"
            if d < best[cls][1]:
                best[cls] = (name, d)
        shift = "shift" in (getattr(event, "key", None) or "")
        order = ("node", "marker") if shift else ("marker", "node")
        for cls in order:
            if best[cls][0]:
                return best[cls][0]
        return None

    def _on_press(self, event) -> None:
        if event.button != 1 or self.smith_toolbar.mode:
            return
        self._drag = self._hit(event)
        if self._drag:
            self.smith_canvas.setCursor(Qt.ClosedHandCursor)

    def _on_release(self, event) -> None:
        if self._drag:
            self._drag = None
            self.smith_canvas.setCursor(Qt.OpenHandCursor)
            self.update_plots()          # full redraw incl. response

    def _drag_node(self, k: int, z_target: complex) -> None:
        """Edit the element feeding node k so the node follows the mouse."""
        net = self.selected()
        row = self.solution_table.currentRow()
        if net is None or not (1 <= k <= len(net.elements)):
            return
        i = k - 1
        e = net.elements[i]
        nodes = net.intermediate_impedances()
        v = e.value_for_node(nodes[i], z_target, net.f0)
        if v is None or not math.isfinite(v) or v <= 0:
            return
        values = [x.tune_value(net.f0) for x in net.elements]
        values[i] = v
        self._apply_tune(row, values)
        self.tune.show_values(self.solutions[row])
        self.update_plots(fast=True)
        self.statusBar().showMessage(
            f"N{k}: {e.position} {e.component_type} → {e.tune_str(v)}    node = {fmt_z(z_target)}")

    def _drag_to(self, event) -> None:
        if event.xdata is None:
            return
        g = complex(event.xdata, event.ydata)
        if abs(g) > 0.995:                       # keep R > 0
            g *= 0.995 / abs(g)
        z = complex(z_from_gamma(g, self.z0.value()))
        if self._drag.startswith("node:"):
            self._drag_node(int(self._drag.split(":")[1]), z)
            return
        # snap to the real axis when within a few pixels of it
        _, py0 = self.smith_ax.transData.transform((0.0, 0.0))
        if abs(event.y - py0) < 5:
            g = complex(g.real, 0.0)
            z = complex(z_from_gamma(g, self.z0.value()).real, 0.0)
        r = max(z.real, 0.001)
        x = z.imag
        if self._drag == "ZS*":
            x = -x
        rw, xw = (self.rs, self.xs) if self._drag.startswith("ZS") else (self.rl, self.xl)
        for w, v in ((rw, r), (xw, x)):
            w.blockSignals(True)
            w.setValue(v)
            w.blockSignals(False)
        self.recompute(fast=True)
        self.statusBar().showMessage(f"{self._drag} → {fmt_z(complex(rw.value(), xw.value()))}")

    def _on_hover(self, event) -> None:
        if self._drag:
            self._drag_to(event)
            return
        if event.inaxes is not self.smith_ax or event.xdata is None:
            return
        if not self.smith_toolbar.mode:
            self.smith_canvas.setCursor(Qt.OpenHandCursor if self._hit(event) else Qt.ArrowCursor)
        self.statusBar().showMessage(self._smith_readout(event.xdata, event.ydata))

    def _on_resp_hover(self, event) -> None:
        if event.inaxes not in (self.rl_ax, self.ml_ax) or event.xdata is None:
            return
        self.statusBar().showMessage(self.response_readout(event.inaxes, event.xdata,
                                                           event.ydata))

    def response_readout(self, ax, x: float, y: float) -> str:
        """Live readout for the frequency-response plot (after the Touchstone viewer):
        the cursor position, then every curve's value at its sweep point nearest the
        cursor, then Zin and VSWR of the selected network at that frequency."""
        fs, unit = getattr(self, "_resp_unit", (1.0, "Hz"))
        head = f"Cursor: {x:.6g} {unit}, {y:.4g} dB"
        traces = getattr(self, "_resp_traces", [])
        if not traces:
            return head
        cx = ax.transData.transform((x, y))[0]
        parts, shown = [], None
        for t_ax, name, xs, ys, _c in traces:
            px = t_ax.transData.transform(np.column_stack([xs, np.zeros_like(xs)]))[:, 0]
            i = int(np.argmin(np.abs(px - cx)))
            if shown is None:
                shown = xs[i]
            at = "" if np.isclose(xs[i], shown) else f" @ {xs[i]:.6g}"
            v = ys[i]
            if not np.isfinite(v):
                val = "—"
            elif name.startswith("RL") or name.endswith(" RL"):
                val = "> 99 dB" if v > 99 else f"{v:.3f} dB"
            else:
                val = f"{v:.3f} dB"
            parts.append(f"{name}{at} = {val}")
        tail = ""
        net = getattr(self, "_resp_net", None)
        if net is not None and shown is not None:
            fz = np.array([shown * fs])
            z = complex(np.asarray(net.zin(fz))[0])
            g = abs(complex(np.asarray(net.gamma(fz))[0]))
            if np.isfinite(z) and np.isfinite(g):
                tail = f"    Zin = {fmt_z(z)}    VSWR = {float(vswr(g)):.3f}"
        return f"{head}     |     {shown:.6g} {unit}:   " + "    ".join(parts) + tail

    def _add_smith_trace(self, label: str, freqs, z) -> None:
        """Record a plotted curve or point with its frequencies, for the hover readout."""
        f = np.atleast_1d(np.asarray(freqs, dtype=float))
        g = gamma_from_z(np.atleast_1d(np.asarray(z, dtype=complex)), self.smith.z0)
        ok = np.isfinite(g)
        if ok.any():
            self._smith_traces.append((label, f[ok], g[ok]))

    def nearest_smith_point(self, x: float, y: float, max_px: float = 12.0):
        """(label, f, Γ) of the plotted frequency point nearest the cursor, within
        max_px pixels, or None (as in the Touchstone viewer)."""
        traces = getattr(self, "_smith_traces", None)
        if not traces:
            return None
        tr = self.smith_ax.transData
        cx, cy = tr.transform((x, y))
        best = None
        for label, f, g in traces:
            pts = tr.transform(np.column_stack([g.real, g.imag]))
            d = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)
            i = int(np.argmin(d))
            if d[i] <= max_px and (best is None or d[i] < best[0]):
                best = (d[i], label, float(f[i]), complex(g[i]))
        return None if best is None else best[1:]

    def _smith_readout(self, x: float, y: float) -> str:
        """Status-bar text for the cursor at Γ = x + jy.  Near a plotted Zin, ZL or
        ZS* point it reads that point and its frequency; elsewhere it reads the
        cursor, with the L/C equivalent at f₀."""
        g = complex(x, y)
        snap = self.nearest_smith_point(x, y)
        if snap is not None:
            label, f, g = snap
            head = f"{label} @ {eng(f, 'Hz')}:   "
        elif abs(g) > 1:
            return ""
        else:
            f, head = self.f0, ""
        z0 = self.z0.value()
        z = z_from_gamma(g, z0)
        yy = 1 / z if z != 0 else complex("inf")
        x_ = z.imag
        w = 2 * np.pi * f
        comp = ((f"≡ {eng(x_ / w, 'H')}" if x_ > 0 else f"≡ {eng(-1 / (w * x_), 'F')}")
                if abs(x_) > 1e-9 else "")
        if comp and snap is None:
            comp += f" at f₀ {eng(self.f0, 'Hz')}"
        q_txt = f"Q = {abs(z.imag) / z.real:.3g}" if z.real > 1e-12 else "Q = ∞"
        return (f"{head}Z = {fmt_z(z)} {comp}    Y = {yy.real * 1e3:.4g} "
                f"{'+' if yy.imag >= 0 else '−'} j{abs(yy.imag) * 1e3:.4g} mS    {q_txt}    "
                f"|Γ| = {abs(g):.3f} ∠ {np.degrees(np.angle(g)):.1f}°    "
                f"VSWR = {float(vswr(abs(g))):.3f}{self._vswr_vs_zs(z)}")

    def save_schematic(self, path: Optional[str] = None) -> bool:
        """Save the selected network's schematic, redrawn at a size where the full
        labels fit (independent of the on-screen pane)."""
        net = self.selected()
        if net is None:
            QMessageBox.warning(self, "Save schematic", "Select a solution first.")
            return False
        if not path:
            default = f"{net.label.replace(' #', '_').replace(' ', '_')}_schematic.png"
            path, flt = QFileDialog.getSaveFileName(self, "Save schematic", default, image_filter())
            if not path:
                return False
            if not os.path.splitext(path)[1]:              # no extension typed: use the filter's
                path += "." + flt.rsplit("*.", 1)[-1].rstrip(")")
        try:
            export_schematic(net, path, self.show_nodes.isChecked())
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Save schematic", f"Could not save the schematic:\n{exc}")
            return False
        self.statusBar().showMessage(f"Schematic saved to {path}")
        return True

    def copy_schematic(self) -> None:
        """Put the schematic on the clipboard as an image (for documents and e-mail)."""
        net = self.selected()
        if net is None:
            return
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "schematic.png")
            export_schematic(net, p, self.show_nodes.isChecked(), dpi=200)
            img = QImage(p)
        QApplication.clipboard().setImage(img)
        self.statusBar().showMessage("Schematic copied to the clipboard.")

    def _schematic_menu(self, pos) -> None:
        menu = QMenu(self)
        menu.addAction("Save schematic…", self.save_schematic)
        menu.addAction("Copy schematic image", self.copy_schematic)
        enabled = self.selected() is not None
        for a in menu.actions():
            a.setEnabled(enabled)
        menu.exec(self.sch_canvas.mapToGlobal(pos))

    def _save_fig(self, fig: Figure, default: str) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Save image", default, image_filter())
        if path:
            net = self.selected()
            if fig is self.resp_fig and self._resp_dirty:
                self._draw_response(net)
            elif fig is self.smith_fig and self._smith_dirty:
                self._draw_smith(net)
            fig.savefig(path, dpi=200, facecolor="white")

    def export_report(self) -> None:
        if not self.solutions:
            QMessageBox.warning(self, "Export", "No solutions to export.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export report", "matching_report.txt",
                                              "Text (*.txt)")
        if not path:
            return
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(build_report(self.solutions, self.zs, complex(self.rl.value(), self.xl.value()),
                                  self.f0, self.z0.value(), self.load_model if self.using_s1p else None,
                                  self.source_fn))

    def export_zin(self) -> None:
        net = self.selected()
        if net is None:
            QMessageBox.warning(self, "Export", "Select a solution first.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export Zin", f"{net.label.replace(' #', '_')}_zin.s1p",
                                              "Touchstone (*.s1p)")
        if not path:
            return
        f = self._sweep_freqs()
        z = net.zin(f)
        ok = np.isfinite(z)
        write_s1p(path, f[ok], z[ok], self.z0.value(),
                  comment=f"Input impedance of {net.label}: {net.summary()}")

    def _about(self) -> None:
        QMessageBox.about(self, "About",
                          f"<b>Matching Network Designer</b> {__version__}<br>"
                          "Lumped L, Pi and T conjugate-matching networks with Smith chart display, "
                          "standard-value realisation, component losses and Touchstone loads.")


def build_report(solutions: List[MatchNetwork], zs: complex, zl: complex, f0: float, z0: float,
                 load: Optional[LoadModel] = None, source: Optional[LoadModel] = None) -> str:
    gl = gamma_from_z(zl, z0)
    lines = ["Matching network design report", "=" * 32,
             f"Design frequency : {eng(f0, 'Hz')}",
             f"Source ZS at f0  : {fmt_z(zs)}" + (f"   (from {source.name})" if source else ""),
             f"Load ZL at f0    : {fmt_z(zl)}" + (f"   (from {load.name})" if load else ""),
             f"Chart Z0         : {z0:g} Ω",
             f"Γ_L (ref Z0)     : {abs(gl):.4f} ∠ {np.degrees(np.angle(gl)):.2f}°",
             ""]
    for n in solutions:
        lo = n.losses_db()
        lines.append(f"{n.label}  [{n.response_type}]  Q = {_q_txt(n)}"
                     + (f"  Rv = {n.r_virtual:.4g} Ω" if n.r_virtual else ""))
        ideal = n.ideal or n
        for i, (e, ei) in enumerate(zip(n.elements_source_to_load, ideal.elements_source_to_load), 1):
            q_txt = f"Qu={e.qu:g}" if e.qu else ("lossless" if e.kind != "sparam" else "measured")
            lines.append(f"   {i}. {e.kind:<6} {e.component_type} = {e.component_str(f0):<11}"
                         f" (ideal {ei.ideal_str(f0)}, {ei.reactance_str()}, {q_txt})")
        bw = n.bandwidth(10)
        lines.append(f"   Zin = {fmt_z(n.zin())}   RL = {float(return_loss_db(abs(n.gamma()))):.1f} dB   "
                     f"loss: mismatch {float(lo['mismatch']):.3f} dB + dissipation "
                     f"{float(lo['dissipative']):.3f} dB = {float(lo['total']):.3f} dB")
        lines.append("   10 dB RL band: " + (f"{eng(bw[0], 'Hz')} – {eng(bw[1], 'Hz')}" if bw else "—"))
        for note in n.notes:
            lines.append(f"   {note}")
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName("Matching Network Designer")
    w = MainWindow()
    if len(sys.argv) > 1 and sys.argv[1].lower().endswith(".s1p"):
        w.load_s1p(sys.argv[1])
    w.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
