"""Transmission-line and multi-section matching.

All designs give an exact conjugate match (Zin = ZS*) at f0, for complex
ZS and ZL.  Use the band optimiser (``optimizer.optimise_band``) to trade
the exact match at f0 for performance across a band.

Single stub      (topology "Stub")
    load ── line(Zc, d) ── shunt stub(Zc_stub, ℓ, open|short) ── source.
    The line length d is found numerically, so that Re{Y} equals Re{1/ZS*}.
    The stub then cancels the remaining susceptance.  This gives up to 2
    solutions per stub termination.

Quarter-wave transformer  (topology "QWT", N sections)
    load ── phasing line ── N × λ/4 sections ── phasing line ── source.
    * The load-side phasing line rotates ZL to a real impedance R1 (Rmax or
      Rmin on its VSWR circle).
    * The source-side phasing line does the same for ZS*, giving R2.  It is
      dropped when ZS is real and equal to the line Zc.
    * The section impedances follow a binomial (maximally flat) or a
      Chebyshev (equal-ripple, given fractional bandwidth) taper.  They
      come from small-reflection theory in the log domain and are scaled
      so the match at f0 is exact.  (A symmetric taper of λ/4 sections
      always gives exactly R1 → R2.)

Multi-section L  (topology "Multi-L", N sections)
    N cascaded lumped L sections stepping through resistances in a
    geometric progression between Re(ZL) and Re(ZS).  Each step has a
    lower Q than a single L, so the match is wider band.  Choose low-pass
    or high-pass element orientation.
"""
from __future__ import annotations

import cmath
import math
from dataclasses import replace
from math import comb
from typing import List, Optional, Tuple

import numpy as np
from numpy.polynomial import chebyshev as npcheb
from scipy.optimize import brentq

from .networks import (OPEN, SERIES, SHORT, SHUNT, Element, MatchingError, MatchNetwork,
                       _clean, _l_series_then_shunt, _l_shunt_then_series, _validate,
                       stub_length_for)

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


def _finish(nets: List[MatchNetwork], topology: str) -> List[MatchNetwork]:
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
        return _finish([MatchNetwork("Stub", [], f0, zs, zl)], "Stub")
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
    return _finish(nets, "Stub")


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
    return _finish(nets, "QWT")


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
    return _finish(nets, "Multi-L")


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
        return _finish([MatchNetwork("Series stub", [], f0, zs, zl)], "Series stub")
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
    return _finish(nets, "Series stub")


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
        return _finish([MatchNetwork("Double stub", [], f0, zs, zl)], "Double stub")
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
    return _finish(nets, "Double stub")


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
    return _finish(nets, "Taper")
