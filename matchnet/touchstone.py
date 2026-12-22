"""Minimal Touchstone readers: one-port (.s1p) loads and two-port (.s2p) blocks.

Supports Touchstone v1 and the basic v2 keyword layout, S / Z / Y data in
MA, DB or RI format, any frequency unit.  (v1 Z / Y data are normalised to
the reference resistance; v2 data are not.)
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass

import numpy as np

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
