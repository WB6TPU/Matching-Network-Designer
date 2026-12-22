"""Physical layout of planar (microstrip / stripline) matching networks and
export to DXF (R12), Gerber RS-274X and Excellon drill files.

Geometry conventions (consistent with the simulation)
* The signal path runs along +x from the source port (P1, x < 0) to the load
  port (P2).  Coordinates are in metres internally and millimetres in files.
* Series line sections are rectangles, w × ℓ, laid end to end.  A main-line
  length is measured centre-to-centre between junctions.
* A shunt stub is a rectangle perpendicular to the main line, centred on the
  junction.  Its electrical length is counted from the main-line centreline,
  so the conductor drawn beyond the main-line edge is
      ℓ_draw = ℓ (+ T-junction plane shift in 'compensate' mode) − w_main/2 (− Δl for an open stub).
  A short-circuited stub ends in a via to the ground plane.
* A tapered line is drawn as one stepped polygon, exactly as simulated.
* Lumped parts get 0603-style pads (0.9 × 0.95 mm, 0.6 mm gap).  Shunt
  parts go from the line to a grounded pad with a via.
* 50 Ω (chart-Z0) feed lines of length ``feed_len`` are added at both
  ports, and the board outline is the bounding box plus a margin.
* Not laid out: series stubs on microstrip/stripline (not realisable),
  and CPW or coax (not supported).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from .discontinuities import layout_extensions
from .networks import LINE, OPEN, SERIES, SHORT, SHUNT, MatchNetwork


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
