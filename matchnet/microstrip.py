"""Microstrip line model: analysis, dispersion, loss and synthesis.

References
----------
* E. Hammerstad, Ø. Jensen, "Accurate models for microstrip computer-aided
  design", IEEE MTT-S 1980: static Zc and εeff, with thickness correction.
* M. Kirschning, R. H. Jansen, "Accurate model for effective dielectric
  constant of microstrip with validity up to millimetre-wave frequencies",
  Electronics Letters 1982: dispersion of εeff(f).
* Zc(f) from the power–current definition, as used by Bianco et al.:
  Zc(f) = Zc0 · sqrt(εeff0/εeff(f)) · (εeff(f) − 1)/(εeff0 − 1).
* Conductor loss: Rs/(Zc·w), times the Hammerstad roughness factor.  This is
  the wide-strip approximation, so it underestimates loss for very narrow
  strips.
* Dielectric loss: k0·εr(εeff − 1)·tanδ / (2·sqrt(εeff)·(εr − 1)).
* Open-end extension: Hammerstad's Δl formula.

All lengths are in metres, frequencies in Hz.  The functions accept arrays
for f.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

import numpy as np

from .linebase import C0, ETA0, MU0, LineModel  # noqa: F401  (C0 re-exported)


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


PRESETS = {
    "FR-4 1.6 mm": Substrate(),
    "FR-4 0.8 mm": Substrate(h=0.8e-3, name="FR-4 0.8 mm"),
    "Rogers RO4003C 0.508 mm": Substrate(er=3.55, h=0.508e-3, t=35e-6, tand=0.0027,
                                         name="Rogers RO4003C 0.508 mm"),
    "Rogers RO4350B 0.762 mm": Substrate(er=3.66, h=0.762e-3, t=35e-6, tand=0.0037,
                                         name="Rogers RO4350B 0.762 mm"),
    "Alumina 0.635 mm": Substrate(er=9.8, h=0.635e-3, t=5e-6, tand=0.0001,
                                  name="Alumina 0.635 mm"),
}
