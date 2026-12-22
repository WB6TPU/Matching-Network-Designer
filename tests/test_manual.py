"""Manual (user-built) networks: model, optimiser hooks and the GUI editor."""
import math
import os

import numpy as np
import pytest

from matchnet.manual import (PART_TYPES, ManualError, Part, build_manual, convert_part,
                             default_part, parts_from_json, parts_from_network, parts_to_json)
from matchnet.networks import design
from matchnet.optimizer import BandSpec, band_metrics, negligible_elements, optimise_band

F0, ZS, ZL = 100e6, 50.0, 10 - 15j
W = 2 * math.pi * F0


# ------------------------------------------------------------------ model
@pytest.mark.parametrize("key", list(PART_TYPES))
def test_every_part_type_builds_and_simulates(key):
    p = default_part(key, F0)
    if p.is_sparam:                     # needs its .s2p file: the bundled example
        import os
        p.path = os.path.join(os.path.dirname(__file__), "..", "examples", "lpf_150mhz.s2p")
    net = build_manual([p], ZS, ZL, F0)
    assert len(net.elements) == 1
    z = net.zin(np.linspace(50e6, 150e6, 11))
    assert np.all(np.isfinite(z[:5]))
    assert net.topology == "Manual"


def test_default_lumped_values_are_one_z0_of_reactance():
    assert default_part("series_l", F0).value == pytest.approx(50 / W)
    assert default_part("shunt_c", F0).value == pytest.approx(1 / (W * 50))
    p = default_part("line", F0, z0=75)
    assert (p.zc, p.theta_deg) == (75, 45)


def test_lumped_parts_have_the_right_reactance():
    zl = 30 + 0j
    for key, expect in (("series_l", zl + 1j * W * 40e-9),
                        ("series_c", zl - 1j / (W * 20e-12)),
                        ("shunt_l", 1 / (1 / zl + 1 / (1j * W * 40e-9))),
                        ("shunt_c", 1 / (1 / zl + 1j * W * 20e-12))):
        v = 40e-9 if key.endswith("_l") else 20e-12
        assert build_manual([Part(key, v)], ZS, zl, F0).zin() == pytest.approx(expect)


def test_order_is_source_to_load():
    """Row 1 sits at the source: the load sees the last part first."""
    parts = [Part("series_l", 50e-9), Part("shunt_c", 30e-12)]
    net = build_manual(parts, ZS, ZL, F0)
    z = 1 / (1 / ZL + 1j * W * 30e-12) + 1j * W * 50e-9
    assert net.zin() == pytest.approx(z)
    assert net.summary().startswith("series L")


def test_empty_is_direct_connection():
    net = build_manual([], ZS, ZL, F0)
    assert net.zin() == pytest.approx(ZL)
    assert net.summary() == "(direct connection)"


@pytest.mark.parametrize("topo", ["Pi", "T", "Double stub", "Series stub", "QWT", "Taper"])
def test_round_trip_of_designed_networks(topo):
    d = design(topo, ZS, ZL, F0, 3.0 if topo in ("Pi", "T") else None)[0]
    m = build_manual(parts_from_network(d), ZS, ZL, F0)
    f = np.linspace(80e6, 120e6, 9)
    assert m.zin(f) == pytest.approx(d.zin(f), rel=1e-9)


def test_convert_part_keeps_reactance_or_line_data():
    c = Part("series_c", 1 / (W * 80))
    l_ = convert_part(c, "shunt_l", F0)
    assert W * l_.value == pytest.approx(80)
    s = convert_part(Part("line", zc=35, theta_deg=70), "shunt_short", F0)
    assert (s.zc, s.theta_deg) == (35, 70)


def test_invalid_values_rejected():
    with pytest.raises(ManualError):
        build_manual([Part("series_l", 0.0)], ZS, ZL, F0)
    with pytest.raises(ManualError):
        build_manual([Part("line", zc=-5)], ZS, ZL, F0)


def test_json_round_trip_and_errors():
    parts = [Part("shunt_c", 33e-12), Part("series_open", zc=70, theta_deg=20, vary=False)]
    assert parts_from_json(parts_to_json(parts, F0)) == parts
    with pytest.raises(ManualError):
        parts_from_json("{}")
    with pytest.raises(ManualError):
        parts_from_json('{"matchnet_manual": 1, "parts": [{"key": "resistor"}]}')
    with pytest.raises(ManualError):
        parts_from_json("not json")


def test_optimiser_improves_manual_network_and_respects_locks():
    parts = [Part("shunt_c", 30e-12), Part("series_l", 30e-9), default_part("shunt_open", F0),
             Part("line", zc=50, theta_deg=40, vary=False)]
    start = build_manual(parts, ZS, ZL, F0)
    spec = BandSpec(90e6, 110e6, goal="worst_loss")
    best = optimise_band("Manual", ZS, ZL, F0, spec, start=start)[0]
    assert band_metrics(best, spec)["worst_loss_db"] < 0.5 * band_metrics(start, spec)["worst_loss_db"]
    line = best.elements[0]
    assert (line.zc, line.theta) == (50, pytest.approx(math.radians(40)))
    assert best.label == "Manual opt #1"
    # values come back as manual parts with the lock kept
    back = parts_from_network(best)
    assert [p.key for p in back] == [p.key for p in parts] and back[-1].vary is False


def test_negligible_elements_found():
    good = design("L", ZS, ZL, F0)[0]
    parts = parts_from_network(good) + [Part("series_l", 1e-12)]     # 0.6 mΩ: does nothing
    net = build_manual(parts, ZS, ZL, F0)
    assert negligible_elements(net, BandSpec(95e6, 105e6)) == [0]     # load end = index 0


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


def test_gui_manual_mode_swaps_in_the_editor(win):
    _manual(win)
    assert win.bottom_stack.currentIndex() == 1
    assert win.selected().summary() == "(direct connection)"
    assert win.opt_btn.text() == "Optimise part values"
    win.topology.setCurrentIndex(0)
    win._redraw_timer.stop()
    win.recompute()
    assert win.bottom_stack.currentIndex() == 0


def test_gui_add_move_remove_parts(win):
    _manual(win)
    m = win.manual
    m.add_part("series_l")
    m.add_part("shunt_c")             # inserted below the selected (new) row
    m.table.selectRow(0)
    m.add_part("line")                # between the two
    assert [p.key for p in m.parts()] == ["series_l", "line", "shunt_c"]
    m.table.selectRow(2)
    m.move_selected(-1)
    assert [p.key for p in m.parts()] == ["series_l", "shunt_c", "line"]
    m.remove_selected()               # the moved part stays selected
    win._redraw_timer.stop()
    win.recompute()
    net = win.selected()
    assert [e.component_type for e in net.elements_source_to_load] == ["L", "TL"]
    assert win.tune.slider(1) is not None


def test_gui_value_edit_updates_network(win):
    _manual(win, [Part("series_l", 40e-9)])
    spin = win.manual._value_w[0]
    spin.lineEdit().setText("80n")
    spin.interpretText()
    win._redraw_timer.stop()
    win.recompute()
    assert win.selected().elements[0].component_value(win.f0) == pytest.approx(80e-9)


def test_gui_type_change(win):
    _manual(win, [Part("series_c", 30e-12)])
    combo = win.manual.table.cellWidget(0, 0)
    combo.setCurrentIndex(list(PART_TYPES).index("shunt_l"))
    for _ in range(3):
        win._app.processEvents()
    assert win.manual.parts()[0].key == "shunt_l"


def test_gui_copy_design_to_manual(win):
    win.solution_table.selectRow(0)
    ref = win.selected()
    win.copy_to_manual()
    assert win.topo == "Manual"
    assert win.selected().zin() == pytest.approx(ref.zin())


def test_gui_tuning_and_drag_show_in_editor(win):
    _manual(win, [Part("shunt_c", 60e-12), Part("series_l", 50e-9)])
    s = win.tune.slider(0)
    s.setValue(s.value() + 30)
    assert win.manual.parts()[0].value == pytest.approx(
        win.selected().elements_source_to_load[0].component_value(win.f0))
    assert win.manual.parts()[0].value > 60e-12


def test_gui_optimise_writes_back_and_undo(win):
    parts = [Part("shunt_c", 30e-12), Part("series_l", 30e-9)]
    _manual(win, parts)
    win.band_box.setChecked(True)
    win.run_optimiser()
    new = win.manual.parts()
    assert new != parts
    assert "Optimised" in win.opt_status.text()
    assert win.reset_btn.isEnabled()
    win._reset_clicked()
    assert win.manual.parts() == parts


def test_gui_optimise_needs_a_free_part(win):
    _manual(win, [Part("series_l", 30e-9, vary=False)])
    win.band_box.setChecked(True)
    win.run_optimiser()
    assert "Opt" in win.opt_status.text()


def test_gui_save_and_open(win, tmp_path):
    parts = [Part("shunt_short", zc=60, theta_deg=33), Part("series_c", 12e-12)]
    _manual(win, parts)
    path = str(tmp_path / "net.json")
    assert win.manual.save_file(path)
    win.manual.clear()
    assert win.manual.open_file(path)
    assert win.manual.parts() == parts


def test_eng_parser():
    from matchnet.manual_panel import parse_eng
    assert parse_eng("4.7n") == pytest.approx(4.7e-9)
    assert parse_eng("33 pF") == pytest.approx(33e-12)
    assert parse_eng("1e-9") == pytest.approx(1e-9)
    assert parse_eng("2,2µH") == pytest.approx(2.2e-6)
    assert parse_eng("abc") is None
