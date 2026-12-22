import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pytest  # noqa: E402

from matchnet.microstrip import PRESETS  # noqa: E402
from matchnet.networks import attach_substrate, design  # noqa: E402
from matchnet.parts import realise  # noqa: E402
from matchnet.schematic import FS_MAX, draw_schematic  # noqa: E402

ZS, ZL = 50 + 2j, 10 - 15j
CASES = [("L", {}), ("Pi", {}), ("T", {}), ("Multi-L", {"n_sections": 3}), ("Stub", {}),
         ("Series stub", {}), ("Double stub", {}), ("QWT", {"n_sections": 3}), ("Taper", {"n_seg": 12})]


def _texts(ax):
    return [t.get_text() for t in ax.texts]


@pytest.mark.parametrize("topo,opts", CASES)
def test_every_topology_draws_with_equal_aspect(topo, opts):
    fig, ax = plt.subplots(figsize=(9, 2.6))
    for net in design(topo, ZS, ZL, 100e6, 3.0, **opts):
        draw_schematic(ax, net)
        assert ax.get_aspect() == 1.0                         # symbols never stretched
        txt = "\n".join(_texts(ax))
        assert "Source" in txt and "Load" in txt
        # designators follow the details-pane numbering (source → load)
        for i, (grp, els) in enumerate(net.display_items(), 1):
            e = els[0]
            prefix = "TL" if e.is_distributed else e.component_type
            assert f"{prefix}{i}" in txt
    plt.close(fig)


def test_values_and_q_shown_when_room():
    net = realise(design("T", ZS, ZL, 100e6, 3.0)[0], "E12", "E24", 40, 300)
    fig, ax = plt.subplots(figsize=(10, 3))
    draw_schematic(ax, net)
    txt = "\n".join(_texts(ax))
    assert "68 nH" in txt and "Q 40" in txt and "Q 300" in txt
    assert max(t.get_fontsize() for t in ax.texts) <= FS_MAX + 0.5
    plt.close(fig)


def test_designators_only_when_crowded():
    net = design("Multi-L", ZS, ZL, 100e6, n_sections=6)[0]
    fig, ax = plt.subplots(figsize=(2.5, 0.9))
    draw_schematic(ax, net)
    assert "values in the Info tab" in ax.get_title()
    assert not any("nH" in t for t in _texts(ax))
    plt.close(fig)


def test_microstrip_dimensions_in_labels():
    net = attach_substrate(design("Double stub", ZS, ZL, 2.4e9, stub_type="short")[0],
                           PRESETS["Rogers RO4003C 0.508 mm"])
    fig, ax = plt.subplots(figsize=(10, 3))
    draw_schematic(ax, net)
    txt = "\n".join(_texts(ax))
    assert "w 1.10 mm" in txt and "short stub" in txt and "ℓ " in txt
    plt.close(fig)


def test_direct_connection_and_none():
    fig, ax = plt.subplots(figsize=(8, 2))
    draw_schematic(ax, design("Stub", 50, 50, 100e6)[0])
    assert "direct connection" in _texts(ax)
    draw_schematic(ax, None)
    assert "No network selected" in _texts(ax)
    plt.close(fig)


# ---------------------------------------------------------------- symbol geometry
from matchnet.schematic import _capacitor, _inductor  # noqa: E402


def _segments_along(ax, c, vertical):
    """(lo, hi) spans of straight wires lying on the symbol axis x = c (or y = c)."""
    out = []
    for ln in ax.lines:
        xs, ys = ln.get_xdata(), ln.get_ydata()
        if len(xs) != 2:
            continue
        a, b = (xs, ys) if not vertical else (ys, xs)       # a = along-axis, b = across
        if abs(b[0] - c) < 1e-9 and abs(b[1] - c) < 1e-9 and abs(a[0] - a[1]) > 1e-9:
            out.append((min(a), max(a)))
    return out


@pytest.mark.parametrize("vertical", [True, False])
def test_capacitor_leads_stop_at_plates(vertical):
    fig, ax = plt.subplots()
    a0, a1 = (-0.4, -1.7) if vertical else (0.0, 1.8)      # shunt parts are drawn downward
    _capacitor(ax, a0, a1, 0.0, vertical)
    mid, gap = (a0 + a1) / 2, 0.18
    leads = _segments_along(ax, 0.0, vertical)
    assert len(leads) == 2
    for lo, hi in leads:                                    # no wire inside the plate gap
        assert hi <= mid - gap / 2 + 1e-9 or lo >= mid + gap / 2 - 1e-9
    assert min(l[0] for l in leads) == pytest.approx(min(a0, a1))   # leads reach both ends
    assert max(l[1] for l in leads) == pytest.approx(max(a0, a1))
    plt.close(fig)


@pytest.mark.parametrize("vertical", [True, False])
def test_inductor_leads_do_not_enter_coil(vertical):
    fig, ax = plt.subplots()
    a0, a1 = (-0.4, -1.7) if vertical else (0.0, 1.8)
    _inductor(ax, a0, a1, 0.0, vertical)
    arcs = ax.patches
    assert len(arcs) == 4
    centres = [(p.center[1] if vertical else p.center[0]) for p in arcs]
    half = [(p.height if vertical else p.width) / 2 for p in arcs]
    coil_lo = min(c - h for c, h in zip(centres, half))
    coil_hi = max(c + h for c, h in zip(centres, half))
    assert coil_hi - coil_lo == pytest.approx(min(1.0, abs(a1 - a0) - 0.4))
    leads = _segments_along(ax, 0.0, vertical)
    assert len(leads) == 2
    for lo, hi in leads:                                    # leads end exactly at the coil
        assert hi <= coil_lo + 1e-9 or lo >= coil_hi - 1e-9
    assert min(l[0] for l in leads) == pytest.approx(min(a0, a1))
    assert max(l[1] for l in leads) == pytest.approx(max(a0, a1))
    plt.close(fig)


# ---------------------------------------------------------------- v0.8.3 label rules
from matchnet.schematic import FS_COMFORT, FS_MIN  # noqa: E402


def _draw_in_pane(net, h_px, w_px=1430):
    fig, ax = plt.subplots(figsize=(w_px / 100, h_px / 100))
    fig.set_tight_layout(True)
    draw_schematic(ax, net)
    fig.canvas.draw()
    draw_schematic(ax, net)                  # second pass uses the settled axes box
    return fig, ax


def _part_fonts(ax):
    return [t.get_fontsize() for t in ax.texts
            if t.get_text() and not t.get_text().startswith(("Source", "Load"))]


def test_long_load_impedance_does_not_hide_values():
    # regression: 'ZL = 12.12 − j13.83 Ω' used to set the font for every part
    net = design("Pi", 50, 12.118 - 13.831j, 100e6, 3.0)[1]
    for h in (290, 220, 180):
        fig, ax = _draw_in_pane(net, h)
        assert ax.label_level != "names", h
        assert any("nH" in t or "pF" in t for t in _texts(ax))
        plt.close(fig)


def test_labels_shorten_before_values_disappear():
    net = realise(design("T", ZS, ZL, 100e6, 3.0)[0], "E12", "E24", 40, 300)
    seen = []
    for h in (290, 180, 150, 110):
        fig, ax = _draw_in_pane(net, h)
        seen.append(ax.label_level)
        if ax.label_level != "names":
            assert min(_part_fonts(ax)) >= FS_MIN - 1e-6
        plt.close(fig)
    order = ["full", "compact", "oneline", "names"]
    assert [order.index(x) for x in seen] == sorted(order.index(x) for x in seen)   # monotone
    assert seen[0] == "full" and seen[-1] == "names" and len(set(seen)) >= 3


def test_prefers_readable_font_over_full_label():
    net = realise(design("T", ZS, ZL, 100e6, 3.0)[0], "E12", "E24", 40, 300)
    fig, ax = _draw_in_pane(net, 180)
    assert min(_part_fonts(ax)) >= FS_COMFORT - 1e-6 or ax.label_level == "oneline"
    plt.close(fig)


# ------------------------------------------------------------------ nodes (v0.9.3)
def _node_draw(net, w_px=1430, h_px=290):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    fig = Figure(figsize=(w_px / 100, h_px / 100), dpi=100)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    draw_schematic(ax, net)
    return ax


def _smith_node_names(net):
    """Labels the Smith chart uses: N1 … N(n-1) at the labelled nodes, Zin last."""
    from matchnet.gui import MainWindow
    n = len(net.elements)
    return ["Zin" if k == n else f"N{k}" for k, _ in MainWindow._labelled_nodes(net)]


@pytest.mark.parametrize("topo", ["L", "Pi", "T", "Multi-L", "Stub", "Double stub", "Series stub",
                                  "QWT", "Taper"])
def test_nodes_match_smith_chart(topo):
    from matchnet.networks import design
    net = design(topo, 50, 10 - 15j, 100e6, 3.0 if topo in ("Pi", "T") else None)[0]
    ax = _node_draw(net)
    assert sorted(ax.node_labels) == sorted(_smith_node_names(net))
    assert ax.node_labels[0] == "Zin"                     # drawn source → load


def test_node_positions_t_network():
    """T: Zin before L1, N2 between L1 and C2's tap, N1 between the tap and L3."""
    from matchnet.networks import design
    from matchnet.schematic import _items, _plan, node_positions
    net = design("T", 50, 10 - 15j, 100e6, 3.0)[0]
    items = _items(net)
    _plan(items)
    pos = dict((lbl, x) for x, lbl in node_positions(net, items))
    l1, c2, l3 = items
    tap = c2["x0"] + 0.25 + 0.3
    assert pos["Zin"] == l1["x0"]
    assert l1["x0"] < pos["N2"] < tap < pos["N1"] == l3["x0"]


def test_nodes_can_be_hidden_and_none_for_direct():
    from matchnet.networks import design
    net = design("L", 50, 10 - 15j, 100e6)[0]
    from matplotlib.figure import Figure
    ax = Figure(figsize=(14, 3)).add_subplot(111)
    draw_schematic(ax, net, show_nodes=False)
    assert ax.node_labels == [] and not any(t.get_gid() == "node" for t in ax.texts)
    from matchnet.manual import build_manual
    assert _node_draw(build_manual([], 50, 10 - 15j, 100e6)).node_labels == []


def test_node_tags_fit_their_gap():
    """Tags must fit the free wire at a boundary (2 × ARM_PAD) without touching parts."""
    from matchnet.networks import design
    net = design("Multi-L", 50, 10 - 15j, 100e6, n_sections=4)[0]
    ax = _node_draw(net, w_px=1100, h_px=230)
    fig = ax.figure
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    inv = ax.transData.inverted()
    for t in ax.texts:
        if t.get_gid() == "node":
            bb = t.get_window_extent(r)
            (x0, _), (x1, _) = inv.transform([(bb.x0, bb.y0), (bb.x1, bb.y1)])
            assert x1 - x0 <= 0.5 + 1e-6
