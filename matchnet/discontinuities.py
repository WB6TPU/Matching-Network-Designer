"""Microstrip discontinuity models and network expansion.

Width step (Gupta, Garg & Bahl; as in the Qucs technical documentation)
    Equivalent circuit: series L1, shunt Cs, series L2, with
        Cs [pF] = √(W1·W2[m²]) · ((10.1·log εr + 2.33)·W1/W2 − 12.6·log εr − 3.17)
        Ls/h [nH/m] = 40.5·(W1/W2 − 1) − 75·log(W1/W2) + 0.2·(W1/W2 − 1)²
        L1,2 = Ls · Lw1,2/(Lw1 + Lw2),  Lw = Zc·√εeff / c0  (per-unit-length L)
    with W1 > W2.  Stated validity: Cs for εr ≤ 10 and 1.5 ≤ W1/W2 ≤ 3.5;
    Ls for W1/W2 ≤ 5.  Outside these ranges the values are clamped to ≥ 0
    and used as estimates.

T-junction (Hammerstad, 1975), for a shunt stub (arm 2) on main arms a, b
    D = η0·h/(Zc·√εeff)        equivalent parallel-plate width
    fp = 0.4·Zc/(μ0·h)         first higher-order-mode frequency
    d_x = 0.055·D2·(Zx/Z2)·(1 − 2·(Zx/Z2)·(f/fp_x)²)   main-arm plane shift
    d_2 = √(Da·Db)·(0.5 − R·(0.05 + 0.7·e^(−1.6R) + 0.25·R·Q − 0.17·ln R)),
          R = √(Za·Zb)/Z2,  Q = f²/(fp_a·fp_b)          stub-arm plane shift
    T_x² = 1 − π·(f/fp_x)²·((Zx/Z2)²/12 + (0.5 − d_2/D_x)²)   arm transformers
    The junction shunt susceptance B_T is NOT included: its published
    expression could not be verified, and it is small when D ≪ λ.

How these enter the simulation
    Design convention: main-line lengths run centre-to-centre between
    junctions, and stub lengths are measured from the main-line centreline
    (the ideal junction point).  With discontinuities on:
    * "model": the drawn lengths are the design lengths.  The junction
      effectively shortens the main arms by d_x and the stub by d_2, adds
      the arm transformers, and every width step adds its L–C–L.  This
      shows what an uncompensated layout does.
    * "compensate": the drawn lengths are lengthened by d_x / d_2, so only
      the transformers and the step L–C–L remain.  The same lengths are
      used by the layout export.
"""
from __future__ import annotations

import math
from dataclasses import replace
from typing import List, Optional, Tuple

from .linebase import C0, ETA0, MU0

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
    from .networks import SERIES, SHUNT, XFMR, Element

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
