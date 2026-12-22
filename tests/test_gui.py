"""Offscreen GUI tests: dragging Smith chart markers and tuning sliders."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402

pytest.importorskip("PySide6")

from matplotlib.backend_bases import MouseEvent  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from matchnet.gui import MainWindow  # noqa: E402
from matchnet.rf import gamma_from_z  # noqa: E402

app = QApplication.instance() or QApplication([])


@pytest.fixture
def win():
    w = MainWindow()
    w.resize(1400, 900)
    w.show()
    for _ in range(3):
        app.processEvents()
    w.smith_canvas.draw()
    yield w
    w.close()


def _px(w, z):
    g = gamma_from_z(z, w.z0.value())
    return w.smith_ax.transData.transform((g.real, g.imag))


def _mouse(w, name, x, y):
    ev = MouseEvent(name, w.smith_canvas, x, y, button=1)
    w.smith_canvas.callbacks.process(name, ev)


def _drag(w, z_from, z_to, steps=4):
    x0, y0 = _px(w, z_from)
    x1, y1 = _px(w, z_to)
    _mouse(w, "button_press_event", x0, y0)
    for k in range(1, steps + 1):
        t = k / steps
        _mouse(w, "motion_notify_event", x0 + t * (x1 - x0), y0 + t * (y1 - y0))
    _mouse(w, "button_release_event", x1, y1)


def test_drag_load(win):
    target = 30 + 40j
    _drag(win, win.zl, target)
    assert win.zl.real == pytest.approx(target.real, rel=0.02)
    assert win.zl.imag == pytest.approx(target.imag, rel=0.02)
    assert win.solutions
    for n in win.solutions:                 # designs follow the new load
        assert abs(n.zin() - win.zs.conjugate()) < 1e-6


def test_drag_source_conjugate_and_snap(win):
    win.xs.setValue(20.0)
    win.recompute()
    win.smith_canvas.draw()
    _drag(win, win.zs.conjugate(), 25 - 10j)       # dragging ZS* sets ZS = conj
    assert win.zs.real == pytest.approx(25, rel=0.02)
    assert win.zs.imag == pytest.approx(10, rel=0.03)
    _drag(win, win.zs, 80 + 0.3j)                  # near real axis → snaps
    assert win.zs.imag == 0.0
    assert win.zs.real == pytest.approx(80, rel=0.02)


def test_miss_does_not_drag(win):
    before = win.zl
    _drag(win, 1000 + 1000j, 5 + 5j)               # press far from any marker
    assert win.zl == before


def test_tuning_slider_and_reset(win):
    net = win.selected()
    v0 = net.elements[-1].component_value(net.f0)  # element nearest the source
    s = win.tune.slider(0)                          # display order: source first
    s.setValue(s.maximum())
    tuned = win.selected()
    assert "(tuned)" in tuned.label
    v1 = tuned.elements[-1].component_value(net.f0)
    assert v1 == pytest.approx(v0 * 1.25, rel=1e-3)
    assert abs(tuned.gamma()) > 1e-3                # detuned → no longer perfect
    win.tune.resetRequested.emit()
    assert win.selected().elements[-1].component_value(net.f0) == pytest.approx(v0)
    assert "(tuned)" not in win.selected().label


def test_tuning_steps_through_standard_values(win):
    win.l_series.setCurrentText("E12")
    win.c_series.setCurrentText("E12")
    win.recompute()
    s = win.tune.slider(0)
    from matchnet.parts import E_SERIES
    for pos in range(s.minimum(), s.maximum() + 1):
        s.setValue(pos)
        e = win.selected().elements[-1]
        v = e.component_value(win.f0)
        mant = v / 10 ** int(f"{v:e}".split("e")[1])
        assert min(abs(mant - m) for m in E_SERIES["E12"]) < 1e-9


def test_input_change_clears_tuning(win):
    win.tune.slider(0).setValue(win.tune.slider(0).maximum())
    assert "(tuned)" in win.selected().label
    win.rl.setValue(20.0)
    win.recompute()
    assert "(tuned)" not in win.selected().label


def _set_topo(w, key):
    w.topology.setCurrentIndex(w.topology.findData(key))
    w.recompute()


def test_wideband_topologies_in_gui(win):
    for key in ("Multi-L", "Stub", "QWT"):
        _set_topo(win, key)
        assert win.solutions, key
        assert all(abs(n.gamma()) < 1e-6 for n in win.solutions)
    # option rows follow the topology
    assert not win.n_sections.isHidden() and not win.taper.isHidden()
    assert win.stub_type.isHidden() and win.q.isHidden()
    win.n_sections.setValue(3)
    win.recompute()
    qw = [e for e in win.selected().elements if abs(e.theta - 1.5707963) < 1e-6]
    assert len(qw) == 3


def test_tuning_a_line_length(win):
    _set_topo(win, "Stub")
    net = win.selected()
    s = win.tune.slider(0)
    s.setValue(s.maximum())
    tuned = win.selected()
    e0, e1 = net.elements_source_to_load[0], tuned.elements_source_to_load[0]
    assert e1.theta == pytest.approx(min(e0.theta * 1.25, 3.14159), rel=0.02)
    assert abs(tuned.gamma()) > 1e-3


def test_band_optimise_qwt_in_gui(win):
    _set_topo(win, "QWT")
    win.n_sections.setValue(2)
    win.recompute()
    win.band_box.setChecked(True)
    win.f_lo.setValue(80)
    win.f_hi.setValue(120)
    win.run_optimiser()
    assert win.optimised and win.solutions[0].label.startswith("QWT opt")
    for e in win.solutions[0].elements:
        assert 10 - 1e-6 <= e.zc <= 150 + 1e-6


# ---------------------------------------------------------------- v0.6
def _drag_shift(w, z_from, z_to, steps=4, key=None):
    x0, y0 = _px(w, z_from)
    x1, y1 = _px(w, z_to)
    for name, x, y in [("button_press_event", x0, y0)] + [
            ("motion_notify_event", x0 + t / steps * (x1 - x0), y0 + t / steps * (y1 - y0))
            for t in range(1, steps + 1)] + [("button_release_event", x1, y1)]:
        ev = MouseEvent(name, w.smith_canvas, x, y, button=1, key=key)
        w.smith_canvas.callbacks.process(name, ev)


def test_drag_internal_node_edits_element(win):
    _set_topo(win, "L")
    net = win.selected()
    n1 = net.intermediate_impedances()[1]
    e0 = net.elements[0]
    target = n1 + (8j if e0.kind == "series" else 0) if e0.kind == "series" else 1 / (1 / n1 + 0.004j)
    _drag_shift(win, n1, target, key="shift")
    tuned = win.selected()
    assert "(tuned)" in tuned.label
    assert tuned.intermediate_impedances()[1] == pytest.approx(target, rel=0.03, abs=0.5)
    assert tuned.elements[0].component_type == e0.component_type        # L stays L


def test_drag_zin_with_shift_edits_last_element(win):
    _set_topo(win, "Stub")
    net = win.selected()
    zin = net.zin()
    _drag_shift(win, zin, zin * 0 + 40 + 15j, key="shift")
    tuned = win.selected()
    assert "(tuned)" in tuned.label
    assert tuned.elements[-1].stub == net.elements[-1].stub
    assert abs(tuned.zin() - (40 + 15j)) < abs(net.zin() - (40 + 15j))
    assert win.zs == 50                                  # ZS was not dragged


def test_new_topologies_and_microstrip_in_gui(win):
    for key in ("Series stub", "Double stub", "Taper"):
        _set_topo(win, key)
        assert win.solutions, key
    assert not win.n_seg.isHidden()
    win.line_model.setCurrentIndex(win.line_model.findData("microstrip"))
    win.sub_preset.setCurrentText("Rogers RO4003C 0.508 mm")
    _set_topo(win, "QWT")
    net = win.selected()
    assert all(e.sub is not None and e.sub.er == pytest.approx(3.55) for e in net.elements)
    html = win._details_html(net)
    assert "mm" in html and "Microstrip" in html
    assert win.vf.isHidden()                            # VF only for ideal lines


def test_taper_has_no_segment_sliders(win):
    _set_topo(win, "Taper")
    net = win.selected()
    n_free = sum(not e.fixed for e in net.elements)
    assert len(win.tune._sliders) == n_free < len(net.elements)


def test_calculator_dialog(win):
    win.open_calculator()
    d = win._calc_dialog
    d.zc_in.setValue(50)
    assert "w = " in d.syn_out.text() and "mm" in d.syn_out.text()
    d.close()


# ---------------------------------------------------------------- v0.7
def _model(w, key):
    w.line_model.setCurrentIndex(w.line_model.findData(key))
    w.recompute()


def test_switch_line_models(win):
    _set_topo(win, "QWT")
    for key, label in (("stripline", "Stripline"), ("cpw", "Coplanar"), ("coax", "Coax")):
        _model(win, key)
        net = win.selected()
        assert all(e.sub is not None and e.sub.kind == key for e in net.elements)
        assert label in win._details_html(net)
    assert not win.sub_D.isHidden() and win.sub_h.isHidden()          # coax fields
    _model(win, "cpw")
    assert not win.sub_s.isHidden() and win.disc_mode.isHidden()


def test_layout_tab_and_exports(win, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog
    win.freq_unit.setCurrentText("GHz")
    win.freq.setValue(2.4)
    _model(win, "microstrip")
    win.disc_mode.setCurrentIndex(win.disc_mode.findData("compensate"))
    win.stub_type.setCurrentIndex(win.stub_type.findData("short"))
    _set_topo(win, "Double stub")
    assert win.selected().disc == "compensate"
    win.plot_tabs.setCurrentIndex(2)
    app.processEvents()
    lay, msg = win.current_layout()
    assert lay is not None and sum(s.kind == "via" for s in lay.shapes) == 2
    monkeypatch.setattr(QFileDialog, "getSaveFileName",
                        staticmethod(lambda *a, **k: (str(tmp_path / "x.dxf"), "")))
    win.export_dxf()
    assert (tmp_path / "x.dxf").read_text().rstrip().endswith("EOF")
    monkeypatch.setattr(QFileDialog, "getSaveFileName",
                        staticmethod(lambda *a, **k: (str(tmp_path / "x.gtl"), "")))
    win.export_gerber()
    assert {p.suffix for p in tmp_path.iterdir()} >= {".gtl", ".gbl", ".gko", ".drl"}


def test_layout_message_for_ideal_lines(win):
    _model(win, "ideal")
    lay, msg = win.current_layout()
    assert lay is None and "line model" in msg


# ---------------------------------------------------------------- v0.8.2
def test_info_tab_holds_network_details(win):
    tabs = [win.plot_tabs.tabText(i) for i in range(win.plot_tabs.count())]
    assert tabs == ["Smith chart", "Frequency response", "Layout", "Info", "Monte Carlo"]
    assert win.details.parent() is win.plot_tabs.widget(3)          # not in the left column
    win.solution_table.selectRow(1)
    app.processEvents()
    assert win.selected().label in win.details.toPlainText()
    win.plot_tabs.setCurrentIndex(3)
    app.processEvents()
    assert win.details.isVisible()


def test_design_error_reaches_status_bar(win):
    _set_topo(win, "Stub")
    win.rs.setValue(12.5)
    win.xs.setValue(5.0)
    win.rl.setValue(75.0)
    win.xl.setValue(-30.0)
    win.recompute()
    assert "Cannot design" in win.statusBar().currentMessage()


def test_band_panel_collapses_when_off(win):
    win.band_box.setChecked(False)
    assert win.f_lo.isHidden() and win.opt_btn.isHidden()
    win.band_box.setChecked(True)
    assert not win.f_lo.isHidden() and not win.opt_btn.isHidden()


def test_schematic_refits_when_pane_resized(win):
    _set_topo(win, "Pi")
    win.plot_tabs.setCurrentIndex(0)
    vs = win.sch_canvas.parentWidget()                     # the chart / schematic splitter
    vs.setSizes([800, 60])                                 # squash the schematic pane
    for _ in range(3):
        app.processEvents()
    win.update_plots(); win.sch_canvas.draw()
    assert win.sch_ax.label_level == "names"
    vs.setSizes([500, 320])                                # give it room again
    import time
    for _ in range(10):
        app.processEvents(); time.sleep(0.03)
    win.sch_canvas.draw()
    assert win.sch_ax.label_level != "names"               # values restored by the resize redraw


def test_schematic_nodes_checkbox(win):
    assert win.show_nodes.isChecked()
    assert "Zin" in win.sch_ax.node_labels
    win.show_nodes.setChecked(False)
    assert win.sch_ax.node_labels == []
    win.show_nodes.setChecked(True)
    assert win.sch_ax.node_labels[0] == "Zin"


def test_response_options_redraw_immediately(win):
    """Log frequency axis and Sweep span must redraw the response at once (v0.9.6 fix:
    Qt passed the new state into update_plots' ``fast`` flag, which skipped the plot)."""
    win.plot_tabs.setCurrentIndex(1)
    win.update_plots()
    assert win.rl_ax.get_xscale() == "linear"
    win.log_f.setChecked(True)
    assert win.rl_ax.get_xscale() == "log" and win.ml_ax.get_xscale() == "log"
    win.log_f.setChecked(False)
    assert win.ml_ax.get_xscale() == "linear"
    win.span.setCurrentText("10")
    lo, hi = win.ml_ax.get_xlim()
    assert lo == pytest.approx(win.f0 / 10 / 1e6) and hi == pytest.approx(win.f0 * 10 / 1e6)
    win.span.setCurrentText("1.25")
    assert win.ml_ax.get_xlim()[1] == pytest.approx(win.f0 * 1.25 / 1e6)


def test_smith_options_redraw_with_state_argument(win):
    """The same slot fix for the Smith-chart check boxes."""
    n0 = len(win.smith_ax.lines)
    win.show_adm.setChecked(True)
    assert len(win.smith_ax.lines) != n0


def test_series_combo_shows_tolerance(win):
    """v0.10.5: the E-series items show the standard tolerance; the code still
    sees the bare series name."""
    texts = [win.l_series.itemText(i) for i in range(win.l_series.count())]
    assert texts == ["Exact", "E6 (20%)", "E12 (10%)", "E24 (5%)", "E48 (2%)",
                     "E96 (1%)", "E192 (0.5%)"]
    win.c_series.setCurrentText("E48")
    assert win.c_series.currentText() == "E48"
    assert win.c_series.itemText(win.c_series.currentIndex()) == "E48 (2%)"
    win.l_series.setCurrentText("E96 (1%)")
    assert win.l_series.currentText() == "E96"
    win._redraw_timer.stop()
    win.recompute()
    assert win.solutions


# ---------------------------------------------------------------- v0.10.6 readouts
def _settle(win, tab):
    from PySide6.QtWidgets import QApplication
    win.topology.setCurrentIndex(win.topology.findData("Pi"))
    win._redraw_timer.stop()
    win.recompute()
    win.plot_tabs.setCurrentIndex(tab)
    QApplication.processEvents()
    win.update_plots()
    (win.smith_canvas if tab == 0 else win.resp_canvas).draw()


def test_smith_readout_frequency(win):
    """Near the Zin sweep the Smith readout names the trace and its frequency, with
    the L/C equivalent at that frequency; elsewhere it says the equivalent is at f₀."""
    import numpy as np
    from matchnet.rf import eng, gamma_from_z
    _settle(win, 0)
    net = win.selected()
    f = win._smith_sweep_freqs(net)[30]
    g = gamma_from_z(complex(net.zin(np.array([f]))[0]), win.z0.value())
    text = win._smith_readout(g.real + 0.003, g.imag)
    assert text.startswith(f"Zin @ {eng(f, 'Hz')}:") and "at f₀" not in text
    assert win.nearest_smith_point(g.real, g.imag)[1] == pytest.approx(f)
    off = win._smith_readout(0.3, 0.3)
    assert off.startswith("Z = ") and "at f₀" in off
    assert win._smith_readout(0.95, 0.9) == ""                # outside the chart
    g0 = gamma_from_z(complex(net.zin()), win.z0.value())     # the Zin point at f0
    win.show_sweep.setChecked(False)
    win.update_plots()
    win.smith_canvas.draw()
    assert win._smith_readout(g0.real, g0.imag).startswith(f"Zin @ {eng(win.f0, 'Hz')}:")


def test_response_readout(win):
    import numpy as np
    from matchnet.rf import return_loss_db
    _settle(win, 1)
    net = win.selected()
    fs, unit = win._resp_unit
    text = win.response_readout(win.rl_ax, 1.05 * win.f0 / fs, 20.0)
    head, rest = text.split("     |     ")
    assert head == f"Cursor: {1.05 * win.f0 / fs:.6g} {unit}, 20 dB"
    shown = float(rest.split()[0])
    sweep = win._sweep_freqs()
    fx = sweep[np.argmin(np.abs(sweep - shown * fs))]          # the exact sweep point
    rl = float(return_loss_db(abs(complex(net.gamma(np.array([fx]))[0]))))
    assert f"RL = {rl:.3f} dB" in rest
    assert "Total loss = " in rest and "Mismatch = " in rest and "Zin = " in rest
    assert abs(shown - 1.05 * win.f0 / fs) < 0.01 * win.f0 / fs   # nearest sweep point

    class E:                                                  # a motion event
        inaxes, xdata, ydata = win.ml_ax, 0.9 * win.f0 / fs, 1.0
    win._on_resp_hover(E)
    assert win.statusBar().currentMessage().startswith("Cursor: ")


def test_response_readout_missing_data(win, tmp_path):
    """Outside a measured file's range the curves are NaN: the readout says '—'."""
    import numpy as np
    from matchnet.touchstone import write_s1p
    f = np.linspace(80e6, 120e6, 41)
    path = str(tmp_path / "zl.s1p")
    write_s1p(path, f, np.full(f.size, 20.0 - 10j))
    win.load_s1p(path)
    win.sweep_mode.setCurrentIndex(1)
    win._set_sweep_range(50e6, 150e6)
    _settle(win, 1)
    fs, _ = win._resp_unit
    assert "RL = —" in win.response_readout(win.rl_ax, 60e6 / fs, 10.0)
    assert "RL = —" not in win.response_readout(win.rl_ax, 100e6 / fs, 10.0)
