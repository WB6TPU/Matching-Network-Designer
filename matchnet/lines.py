"""Stripline, coplanar-waveguide and coaxial line models, plus presets.

Stripline (symmetric, strip centred between ground planes spaced b)
    Zc: H. A. Wheeler, "Transmission-line properties of a strip line between
    parallel planes", IEEE T-MTT 1978 (finite strip thickness, about 0.5 %).
    Conductor loss: Pozar's approximate formulas, from Wheeler's
    incremental-inductance rule.  Pure TEM: εeff = εr, no dispersion.
    Open end: Δl = b·ln2/π (Altschuler and Oliner).

CPW (coplanar waveguide on a substrate of finite height h, no backing
conductor, fixed slot width s; the free dimension is the centre width w)
    Zc and εeff by conformal mapping (Simons, Ghione):
        k0 = w/(w+2s),  k1 = sinh(πw/4h)/sinh(π(w+2s)/4h),
        εeff0 = 1 + (εr−1)/2 · [K(k1)/K(k1′)]/[K(k0)/K(k0′)],
        Zc = 30π/√εeff · K(k0′)/K(k0).
    Dispersion: Frankel et al. (1991).
    Conductor loss: Gupta, Garg and Bahl (Owyang–Wu) formula.
    Open end: Δl ≈ (w + 2s)/4 (rule of thumb).
    Series stubs ARE realisable in CPW.

Coax (inner diameter d, fixed outer diameter D)
    Zc = η0/(2π√εr)·ln(D/d).  αc = Rs(1/d + 1/D)/(2π·Zc)·2 (both conductors).
    Closed-form synthesis.  Series stubs are realisable (as a coaxial tee).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
from scipy.special import ellipk

from .linebase import C0, ETA0, LineModel, surface_resistance
from .microstrip import PRESETS as MICROSTRIP_PRESETS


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
PRESETS: Dict[str, Dict[str, LineModel]] = {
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
