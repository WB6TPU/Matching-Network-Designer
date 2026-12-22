"""Manual (user-built) networks.

The user assembles a ladder from parts, listed from the source to the load:

* lumped series / shunt inductors and capacitors (value in H or F)
* series transmission lines (Zc, electrical length θ at f0)
* shunt and series stubs, open or shorted (Zc, θ at f0)
* an ideal transformer, turns ratio n = N_source : N_load (v0.10.7)
* an S-parameter block: a two-port from a Touchstone .s2p file, port 1 toward
  the source unless flipped (v0.10.7)

``build_manual`` turns the parts list into a ``MatchNetwork`` (topology
"Manual"), so the Smith chart, frequency response, schematic, tuning sliders,
node dragging, layout and band optimiser all work on it unchanged.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass
from typing import List, Optional

from .networks import (LINE, OPEN, SERIES, SHORT, SHUNT, SPARAM, TRANSFORMER, Element,
                       MatchNetwork)
from .rf import eng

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
    from .touchstone import TouchstoneError, read_s2p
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
