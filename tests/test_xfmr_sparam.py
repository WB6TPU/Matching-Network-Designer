"""Manual mode: ideal transformer and S-parameter block parts (v0.10.7)."""
import json
import math
import os

import numpy as np
import pytest

from matchnet.layout import LayoutError, build_layout
from matchnet.manual import (ManualError, Part, build_manual, convert_part, default_part, describe,
                             element_to_part, part_to_element, parts_from_json, parts_from_network,
                             parts_to_json)
from matchnet.microstrip import Substrate
from matchnet.montecarlo import mc_parts
from matchnet.networks import SERIES, SHUNT, SPARAM, TRANSFORMER, Element, MatchNetwork
from matchnet.optimizer import BandSpec, band_metrics, optimise_band
from matchnet.parts import compensate_esr, realise
from matchnet.touchstone import TouchstoneError, parse_s2p, read_s2p, write_s2p

ZS, ZL, F0 = 50.0, 10 - 15j, 100e6
F = np.linspace(50e6, 200e6, 301)
EXAMPLE = os.path.join(os.path.dirname(__file__), "..", "examples", "lpf_150mhz.s2p")


def _s_of(els, f, z0=50.0):
    """S-matrix of elements listed source (port 1) → load (port 2)."""
    a = b = c = d = None
    for e in els:
        ea, eb, ec, ed = e.abcd(f, F0)
        if a is None:
            a, b, c, d = ea, eb, ec, ed
        else:
            a, b, c, d = a * ea + b * ec, a * eb + b * ed, c * ea + d * ec, c * eb + d * ed
    den = a + b / z0 + c * z0 + d
    s = np.empty((len(f), 2, 2), complex)
    s[:, 0, 0] = (a + b / z0 - c * z0 - d) / den
    s[:, 0, 1] = 2 * (a * d - b * c) / den
    s[:, 1, 0] = 2 / den
    s[:, 1, 1] = (-a + b / z0 - c * z0 + d) / den
    return s


def _ref_els():
    """A non-symmetric, lossy two-port: series 80 nH (Q 40) then a 35 Ω line."""
    return [Element(SERIES, 2 * math.pi * F0 * 80e-9).with_part(80e-9, 40.0),
            Element.line(35.0, 0.6)]


@pytest.fixture
def blk_path(tmp_path):
    p = str(tmp_path / "blk.s2p")
    write_s2p(p, F, _s_of(_ref_els(), F), comment="test block")
    return p


# ------------------------------------------------------------------ Touchstone
def test_s2p_roundtrip_and_formats(blk_path):
    b = read_s2p(blk_path)
    assert b.name == "blk.s2p" and b.path == os.path.abspath(blk_path)
    assert (b.f_min, b.f_max, b.z_ref) == (50e6, 200e6, 50.0)
    s = _s_of(_ref_els(), F)
    assert np.allclose(b.s, s, atol=2e-9)
    # the same data as MA in MHz and as DB in GHz
    for unit, scale, fmt in (("MHZ", 1e6, "MA"), ("GHZ", 1e9, "DB")):
        rows = []
        for f, m in zip(F, s):
            vals = []
            for v in (m[0, 0], m[1, 0], m[0, 1], m[1, 1]):
                mag = abs(v) if fmt == "MA" else 20 * math.log10(abs(v))
                vals += [mag, math.degrees(np.angle(v))]
            rows.append(f"{f / scale:.9g} " + " ".join(f"{x:.12g}" for x in vals))
        b2 = parse_s2p(f"# {unit} S {fmt} R 50\n" + "\n".join(rows))
        assert np.allclose(b2.freqs, F) and np.allclose(b2.s, s, atol=1e-9)


def test_s2p_v2_order_noise_and_errors():
    v1 = "# MHZ S RI R 50\n100 0.1 0 0.9 0 0.8 0 0.2 0\n200 0.1 0 0.9 0 0.8 0 0.2 0\n"
    b = parse_s2p(v1 + "! noise data\n50 1.5 0.3 20 0.2\n100 1.6 0.3 25 0.2\n")
    assert len(b.freqs) == 2                                   # stops at the noise block
    assert b.s[0, 1, 0] == pytest.approx(0.9) and b.s[0, 0, 1] == pytest.approx(0.8)   # 11 21 12 22
    v2 = ("[Version] 2.0\n# MHZ S RI R 50\n[Number of Ports] 2\n[Two-Port Data Order] 12_21\n"
          "[Number of Frequencies] 1\n[Network Data]\n100 0.1 0 0.8 0 0.9 0 0.2 0\n[End]\n")
    b2 = parse_s2p(v2)
    assert b2.s[0, 1, 0] == pytest.approx(0.9) and b2.s[0, 0, 1] == pytest.approx(0.8)
    with pytest.raises(TouchstoneError, match="two-port"):
        parse_s2p("# MHZ S RI R 50\n100 0.1 0\n200 0.2 0\n")             # a one-port file
    with pytest.raises(TouchstoneError, match="two-port"):
        parse_s2p("[Version] 2.0\n[Number of Ports] 1\n")


def test_s2p_z_parameters_converted():
    """A series 10 Ω resistor: Z = [[10+R, R],[R, 10+R]] is singular, so use a
    T of 10 Ω series arms and a 100 Ω shunt arm, whose S we know by ABCD."""
    za, zb, zm = 10.0, 10.0, 100.0
    z = np.array([[za + zm, zm], [zm, zb + zm]])
    txt = (f"# HZ Z RI R 50\n1e8 {z[0,0]/50} 0 {z[1,0]/50} 0 {z[0,1]/50} 0 {z[1,1]/50} 0\n"
           f"2e8 {z[0,0]/50} 0 {z[1,0]/50} 0 {z[0,1]/50} 0 {z[1,1]/50} 0\n")      # v1: normalised
    b = parse_s2p(txt)
    tee = [Element(SERIES, za), Element(SHUNT, 0.0), Element(SERIES, zb)]
    a_, b_, c_, d_ = b.abcd(np.array([1e8]))
    # ABCD of the tee: A = 1 + za/zm, B = za + zb + za·zb/zm, C = 1/zm, D = 1 + zb/zm
    assert a_[0] == pytest.approx(1 + za / zm) and b_[0] == pytest.approx(za + zb + za * zb / zm)
    assert c_[0] == pytest.approx(1 / zm) and d_[0] == pytest.approx(1 + zb / zm)
    del tee


# ------------------------------------------------------------------ S-parameter block physics
def test_block_reproduces_the_network_it_was_made_from(blk_path):
    blk = read_s2p(blk_path)
    shunt = Element(SHUNT, -1 / (2 * math.pi * F0 * 30e-9))
    a = MatchNetwork("Manual", list(reversed(_ref_els() + [shunt])), F0, ZS, ZL)
    b = MatchNetwork("Manual", [shunt, Element.sparam_block(blk)], F0, ZS, ZL)
    assert np.allclose(a.zin(F), b.zin(F), rtol=1e-6)
    assert np.allclose(a.transducer_gain(F), b.transducer_gain(F), atol=1e-8)
    # lossy block: GT below the mismatch limit
    assert np.all(b.transducer_gain(F) < 1 - np.abs(b.gamma(F)) ** 2)


def test_flipped_block_is_the_reversed_network(blk_path):
    blk = read_s2p(blk_path)
    flipped = MatchNetwork("Manual", [Element.sparam_block(blk, flip=True)], F0, ZS, ZL)
    reversed_net = MatchNetwork("Manual", _ref_els(), F0, ZS, ZL)      # load → source order
    assert np.allclose(flipped.zin(F), reversed_net.zin(F), rtol=1e-6)


def test_block_outside_its_data_is_nan(blk_path):
    net = MatchNetwork("Manual", [Element.sparam_block(read_s2p(blk_path))], F0, ZS, ZL)
    assert np.all(np.isnan(net.zin(np.array([40e6, 250e6]))))
    assert np.isfinite(net.zin(np.array([150e6]))).all()


def test_block_path_is_a_step_to_the_right_end(blk_path):
    net = MatchNetwork("Manual", [Element.sparam_block(read_s2p(blk_path))], F0, ZS, ZL)
    seg = net.path()[0]
    assert seg[0] == pytest.approx(ZL) and seg[-1] == pytest.approx(complex(net.zin()))


def test_example_filter_file():
    b = read_s2p(EXAMPLE)
    s11, s12, s21, s22 = b.s_at(np.array([100e6, 150e6, 300e6]))
    db = 20 * np.log10(np.abs(s21))
    assert db[0] > -0.6 and db[1] == pytest.approx(-3.5, abs=0.3) and db[2] < -29
    assert np.allclose(s12, s21) and np.allclose(s11, s22)      # reciprocal, symmetric


# ------------------------------------------------------------------ transformer physics
@pytest.mark.parametrize("n", [0.5, 1.0, 2.0, math.sqrt(5)])
def test_transformer_scales_impedance(n):
    net = MatchNetwork("Manual", [Element.transformer(n)], F0, ZS, ZL)
    assert net.zin(F) == pytest.approx(n * n * ZL)
    g = abs(complex(net.gamma()))
    assert net.transducer_gain() == pytest.approx(1 - g * g)          # lossless
    a, b, c, d = Element.transformer(n).abcd(F, F0)
    assert np.allclose(a * d - b * c, 1)                              # reciprocal
    seg = net.path()[0]
    assert seg[0] == pytest.approx(ZL) and seg[-1] == pytest.approx(n * n * ZL)


def test_transformer_match_and_node_drag():
    """√5 : 1 plus a series 23.87 nH matches 10 − j15 Ω to 50 Ω exactly."""
    parts = [Part("transformer", math.sqrt(5)), Part("series_l", 15 / (2 * math.pi * F0))]
    net = build_manual(parts, ZS, ZL, F0)
    assert abs(complex(net.gamma())) < 1e-9
    e = Element.transformer(1.0)
    assert e.value_for_node(10 + 0j, 40 + 0j, F0) == pytest.approx(2.0)
    assert e.value_for_node(10 + 5j, 22.5 + 11.25j, F0) == pytest.approx(1.5)
    assert e.with_tune(3.0).value == 3.0 and e.tune_str(2.5) == "2.5 : 1"


# ------------------------------------------------------------------ manual parts
def test_parts_build_describe_and_convert(blk_path):
    t = default_part("transformer", F0)
    assert t.value == 1.0 and t.is_transformer and not t.is_line and describe(t).endswith("1 : 1")
    assert convert_part(Part("line", zc=70, theta_deg=30), "transformer", F0).value == 1.0
    assert convert_part(t, "line", F0).zc == 50.0                     # line defaults
    sp = Part("sparam", path=blk_path, flip=True)
    assert describe(sp) == "S-parameter block (.s2p) blk.s2p flipped"
    e = part_to_element(sp, F0)
    assert e.kind == SPARAM and e.flip and e.fixed
    with pytest.raises(ManualError, match="choose a .s2p"):
        part_to_element(Part("sparam"), F0)
    with pytest.raises(ManualError, match="not found"):
        part_to_element(Part("sparam", path="/nope/x.s2p"), F0)
    with pytest.raises(ManualError, match="turns ratio"):
        part_to_element(Part("transformer", 0.0), F0)
    with pytest.raises(ManualError, match="outside its data"):
        build_manual([sp], ZS, ZL, 20e6)


def test_parts_roundtrip_and_json(blk_path, tmp_path):
    parts = [Part("sparam", path=blk_path, flip=True), Part("transformer", 2.0, vary=False),
             Part("series_l", 20e-9)]
    net = build_manual(parts, ZS, ZL, F0)
    back = parts_from_network(net)
    assert [(p.key, p.value, p.path, p.flip, p.vary) for p in back[:2]] == \
        [("sparam", 0.0, os.path.abspath(blk_path), True, False), ("transformer", 2.0, "", False, False)]
    assert element_to_part(net.elements[-1], F0).key == "sparam"
    text = parts_to_json(parts, F0)
    again = parts_from_json(text)
    assert [(p.key, p.path, p.flip) for p in again] == [(p.key, p.path, p.flip) for p in parts]
    # file moved next to the network file: found by name
    doc = json.loads(text)
    doc["parts"][0]["path"] = "/old/place/blk.s2p"
    moved = parts_from_json(json.dumps(doc), base_dir=os.path.dirname(blk_path))
    assert moved[0].path == os.path.join(os.path.dirname(blk_path), "blk.s2p")
    with pytest.raises(ManualError, match="not found"):
        parts_from_json(json.dumps(doc))


def test_special_parts_left_alone_by_realise_esr_mc_and_layout(blk_path):
    parts = [Part("sparam", path=blk_path), Part("transformer", 2.0),
             Part("series_l", 20e-9), Part("shunt_c", 30e-12)]
    net = build_manual(parts, ZS, ZL, F0)
    r = realise(net, "E24", "E24", 50.0, 200.0)
    kinds = {e.kind: e for e in r.elements}
    assert kinds[TRANSFORMER].value == 2.0 and kinds[TRANSFORMER].part_value is None
    assert kinds[SPARAM].sblock is net.elements[-1].sblock and kinds[SPARAM].qu is None
    lc = [e for e in r.elements if e.is_lc]
    assert all(e.part_value is not None and e.qu for e in lc)
    matched = build_manual([Part("transformer", math.sqrt(5)),
                            Part("series_l", 15 / (2 * math.pi * F0))], ZS, ZL, F0)
    comp = compensate_esr(matched, 50.0, 200.0)
    xi = [i for i, e in enumerate(matched.elements) if e.kind == TRANSFORMER][0]
    assert comp["values"][xi] is None                                  # the ratio is not a part value
    assert comp["uncompensated"].elements[xi].value == pytest.approx(math.sqrt(5))
    assert [p.ref for p in mc_parts(net)] == ["L3", "C4"]
    assert net.response_type == "Custom"
    with pytest.raises(LayoutError, match="no footprint"):
        build_layout(net, sub=Substrate())


def test_optimiser_varies_the_transformer_not_the_block():
    parts = [Part("sparam", path=EXAMPLE), Part("transformer", 1.8),
             Part("series_l", 12e-9)]
    start = build_manual(parts, ZS, ZL, F0)
    spec = BandSpec(95e6, 105e6)
    best = optimise_band("Manual", ZS, ZL, F0, spec, start=start)[0]
    assert band_metrics(best, spec)["worst_loss_db"] < 0.5 * band_metrics(start, spec)["worst_loss_db"]
    xf = next(e for e in best.elements if e.kind == TRANSFORMER)
    assert xf.value != 1.8
    blk = next(e for e in best.elements if e.kind == SPARAM)
    assert blk.sblock is start.elements[-1].sblock and blk.fixed
    locked = build_manual([parts[0], Part("transformer", 1.8, vary=False), parts[2]], ZS, ZL, F0)
    best2 = optimise_band("Manual", ZS, ZL, F0, spec, start=locked)[0]
    assert next(e for e in best2.elements if e.kind == TRANSFORMER).value == 1.8


def test_schematic_symbols(blk_path):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matchnet.schematic import _items, draw_schematic
    parts = [Part("shunt_c", 20e-12), Part("transformer", 2.0), Part("sparam", path=blk_path, flip=True),
             Part("series_l", 40e-9)]
    net = build_manual(parts, ZS, ZL, F0)
    items = _items(net)
    assert [(it["kind"], it["name"]) for it in items] == \
        [("pC", "C1"), ("xfmr", "T2"), ("sblock", "SP3"), ("sL", "L4")]
    assert items[1]["full"] == ["T2", "2 : 1", "Z × 4"]
    assert items[2]["full"] == ["SP3", "blk.s2p", "(flipped)"]
    fig = Figure(figsize=(11, 2.9), dpi=100)
    FigureCanvasAgg(fig)
    ax = fig.add_axes([0, 0, 1, 0.88])
    draw_schematic(ax, net)
    assert ax.label_level == "full" and ax.node_labels == ["Zin", "N3", "N2", "N1"]
    texts = [t.get_text() for t in ax.texts]
    assert "S" in texts and {"1", "2"} <= set(texts)


# ------------------------------------------------------------------ GUI
@pytest.fixture
def win():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    from matchnet.gui import MainWindow
    app = QApplication.instance() or QApplication([])
    w = MainWindow()
    w.resize(1400, 900)
    w.show()
    for _ in range(3):
        app.processEvents()
    w._app = app
    yield w
    w.close()


def _manual(w, parts=None):
    if parts is not None:
        w.manual.set_parts(parts, emit=False)
    w.topology.setCurrentIndex(w.topology.findData("Manual"))
    w._redraw_timer.stop()
    w.recompute()


def test_gui_part_list_and_transformer_entry(win):
    from matchnet.manual_panel import parse_ratio
    labels = [win.manual.add_type.itemText(i) for i in range(win.manual.add_type.count())]
    assert labels[-2:] == ["Ideal transformer", "S-parameter block (.s2p)"]
    assert parse_ratio("2") == 2.0 and parse_ratio("2:1") == 2.0 and parse_ratio("1 : 4") == 0.25
    assert parse_ratio("0:1") is None and parse_ratio("a") is None
    _manual(win)
    win.manual.add_part("transformer")
    win.manual.add_part("series_l")
    win._redraw_timer.stop()
    win.recompute()
    spin = win.manual._value_w[0]
    spin.lineEdit().setText("1:4")
    spin.interpretText()
    assert win.manual.parts()[0].value == pytest.approx(0.25)
    assert win.manual._zc_w[0].text() == "Z×0.0625"
    win._redraw_timer.stop()
    win.recompute()
    net = win.selected()
    assert net.elements[-1].kind == TRANSFORMER and net.elements[-1].value == pytest.approx(0.25)
    names = [lbl.text() for lbl in win.tune.findChildren(type(win.manual.hint))
             if "transformer" in lbl.text()]
    assert names                                                       # it has a slider


def test_gui_sparam_block(win, blk_path, monkeypatch):
    from PySide6.QtWidgets import QMessageBox
    errors = []
    monkeypatch.setattr(QMessageBox, "critical", lambda *a, **k: errors.append(a[2]))
    _manual(win, [Part("series_l", 20e-9)])
    win.manual.table.clearSelection()
    win.manual.add_part("sparam", path=blk_path)
    win._redraw_timer.stop()
    win.recompute()
    net = win.selected()
    assert net.elements[0].kind == SPARAM and net.summary().endswith("2-port blk.s2p")
    assert win.manual._value_w[1].text() == "blk.s2p"
    assert not win.manual._vary_w[1].isEnabled()
    z_before = complex(net.zin())
    win.manual._zc_w[1].setChecked(True)                              # flip
    win._redraw_timer.stop()
    win.recompute()
    assert win.manual.parts()[1].flip
    assert complex(win.selected().zin()) != pytest.approx(z_before)
    # no slider for the block
    assert not any("2-port" in lbl.text() for lbl in win.tune.findChildren(type(win.manual.hint)))
    # a one-port file is refused and nothing is added
    bad = os.path.join(os.path.dirname(blk_path), "one.s2p")
    with open(bad, "w") as fh:
        fh.write("# MHZ S RI R 50\n100 0.1 0\n")
    win.manual.add_part("sparam", path=bad)
    assert len(win.manual.parts()) == 2 and errors and "two-port" in errors[-1]
    # changing a row's type to a block takes the file
    win.manual._type_changed(0, "sparam", path=blk_path)
    assert [p.key for p in win.manual.parts()] == ["sparam", "sparam"]
    # every tab draws; shading names the block outside its data
    win.sweep_mode.setCurrentIndex(1)
    win._set_sweep_range(30e6, 300e6)
    for tab in range(5):
        win.plot_tabs.setCurrentIndex(tab)
        win._app.processEvents()
        win.update_plots()
    win.plot_tabs.setCurrentIndex(1)
    win.update_plots()
    texts = [t.get_text() for t in win.rl_ax.texts]
    assert "no SP1 or SP2 data" in texts


def test_gui_save_open_with_block(win, blk_path, tmp_path):
    _manual(win, [Part("sparam", path=blk_path), Part("transformer", 1.5)])
    out = str(tmp_path / "net.json")
    assert win.manual.save_file(out)
    win.manual.clear()
    assert win.manual.open_file(out)
    assert [(p.key, p.flip) for p in win.manual.parts()] == [("sparam", False), ("transformer", False)]
    assert win.manual.parts()[1].value == 1.5


def test_gui_node_drag_and_monte_carlo():
    """Drag the node after the transformer: its ratio follows; the block's node
    does not move it.  Monte Carlo varies only the L/C parts."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    from matchnet.gui import MainWindow
    app = QApplication.instance() or QApplication([])
    w = MainWindow()
    w.resize(1400, 900)
    w.show()
    try:
        _manual(w, [Part("sparam", path=os.path.abspath(EXAMPLE)), Part("transformer", math.sqrt(5)),
                    Part("series_l", 15 / (2 * math.pi * F0))])
        w._drag_node(2, 40 + 0j)                    # node after the transformer: 10 Ω · n²
        assert w.manual.parts()[1].value == pytest.approx(2.0, rel=1e-6)
        assert "transformer T → 2 : 1" in w.statusBar().currentMessage()
        before = [p.value for p in w.manual.parts()]
        w._drag_node(3, 30 + 0j)                    # the block's node: nothing to change
        assert [p.value for p in w.manual.parts()] == before
        w.plot_tabs.setCurrentIndex(4)
        app.processEvents()
        w.update_plots()
        mc = w.mc_panel
        assert [mc.table.item(r, 0).text() for r in range(mc.table.rowCount())] == ["L3"]
        mc.seed.setText("1")
        mc.run_blocking(60)
        assert mc.data.n == 60
    finally:
        w.close()
