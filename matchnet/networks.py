"""Lumped-element matching network synthesis (L, Pi and T topologies).

Conventions
-----------
* The network sits between a source (impedance ZS) and a load (impedance ZL).
* "Matched" means a conjugate match: looking from the source into the
  network (terminated by ZL) one sees ZS*.  Maximum power is then delivered.
* ``MatchNetwork.elements`` is ordered **from the load toward the source**
  (index 0 touches the load).  ``elements_source_to_load`` gives the reverse
  order, which is how schematics are usually drawn.
* A series element is stored by its reactance X (Ω) at f0; a shunt element by
  its susceptance B (S) at f0.  Positive X / B means inductor / capacitor
  respectively; the sign convention is the usual jX and jB.
"""
from __future__ import annotations

import cmath
import math
from dataclasses import dataclass, field, replace
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from .rf import eng, power_wave_gamma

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
            from .discontinuities import expand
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


def _finish(nets: List[MatchNetwork]) -> List[MatchNetwork]:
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
    return _finish(nets)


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
    return _finish(nets)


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
    return _finish(nets)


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
        from . import wideband as wb
        if topology == "Multi-L":
            return wb.design_multi_l(zs, zl, f0, opts.get("n_sections", 2),
                                     opts.get("orientation", "both"))
        if topology == "Stub":
            return wb.design_stub(zs, zl, f0, opts.get("zc_line", 50.0), opts.get("zc_stub"),
                                  opts.get("stub_type", "both"))
        if topology == "QWT":
            return wb.design_qwt(zs, zl, f0, opts.get("n_sections", 1), opts.get("taper", "Binomial"),
                                 opts.get("frac_bw", 0.5), opts.get("zc_line", 50.0))
        if topology == "Series stub":
            return wb.design_series_stub(zs, zl, f0, opts.get("zc_line", 50.0), opts.get("zc_stub"),
                                         opts.get("stub_type", "both"))
        if topology == "Double stub":
            return wb.design_double_stub(zs, zl, f0, opts.get("zc_line", 50.0), opts.get("zc_stub"),
                                         opts.get("stub_type", "both"),
                                         opts.get("spacing", math.pi / 4), opts.get("d0", 0.0))
        return wb.design_taper(zs, zl, f0, opts.get("n_seg", 24), opts.get("taper_rl", 25.0),
                               opts.get("f_low_ratio", 0.6), opts.get("zc_line", 50.0))
    if topology not in ("Pi", "T"):
        raise MatchingError(f"Unknown topology {topology!r}")
    if q is None:
        q = max(1.5 * min_q(complex(zs), complex(zl), topology), 1.0)
    fn = design_pi if topology == "Pi" else design_t
    return fn(zs, zl, f0, q)
