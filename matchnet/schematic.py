"""Schematic drawing of a matching network (v0.8).

The drawing style is adapted from the schematic routines of RF Filter
Designer (RF_filter_LC_designer_GUI rev50):
* The drawing uses grid units with a 1:1 aspect, so symbols are never
  stretched.
* Lines and symbols are thin and black: an inductor is a 4-loop coil and a
  capacitor is two plates.
* It is a single-line ladder: the signal line runs left to right, and every
  shunt arm drops to its own ground symbol.  All grounds are drawn at the
  same level.
* Each part has reference designators and values, with label space reserved
  beside it, and the font size is chosen to fit the space on screen.  When
  labels would be too crowded, only designators are shown (the values are
  in the Info tab).

Additions specific to Matchnet:
* Transmission-line symbols: a line section is a box, and a shunt stub is a
  vertical box, open (open terminal) or shorted (to ground).
* The textbook series stub is a two-conductor U hanging from a break in the
  line.
* A Klopfenstein taper is drawn as one tapered outline.
* Source (generator + ZS) and load (impedance box ZL) terminations go to
  ground.

Designators follow the Info tab numbering (source → load):
L1, C2, TL3 …  A tapered line counts as one item.
"""
from __future__ import annotations

import math
import os
from typing import List, Optional

import numpy as np
from matplotlib.axes import Axes
from matplotlib.patches import Arc, Circle, Polygon, Rectangle

from .networks import LINE, OPEN, SERIES, MatchNetwork
from .rf import eng, fmt_z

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
