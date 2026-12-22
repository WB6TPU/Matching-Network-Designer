"""Basic RF helper functions: reflection coefficients, VSWR, unit formatting."""
from __future__ import annotations

import cmath
import math

import numpy as np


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
