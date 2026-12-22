"""Response sweep: span or user start/stop; Smith Zin sweep range (v0.9.7)."""
import os

import numpy as np
import pytest


@pytest.fixture
def win():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    from matchnet.gui import MainWindow
    app = QApplication.instance() or QApplication([])
    w = MainWindow()
    w.resize(1600, 900)
    w.show()
    w.plot_tabs.setCurrentIndex(1)
    for _ in range(3):
        app.processEvents()
    yield w
    w.close()


def _range(w, a, b):
    w.f_start.setText(a)
    w.f_stop.setText(b)
    w._sweep_range_edited()


def test_span_mode_default_and_wider_spans(win):
    assert win.sweep_limits() == pytest.approx((50e6, 200e6))
    win.span.setCurrentText("100")
    assert win.sweep_limits() == pytest.approx((1e6, 10e9))
    assert len(win._sweep_freqs()) == 1601                 # wide sweeps get more points
    assert win.ml_ax.get_xlim() == pytest.approx((1, 10000))


def test_start_stop_prefilled_and_custom(win):
    win.sweep_mode.setCurrentIndex(1)
    assert (win.f_start.text(), win.f_stop.text()) == ("50", "200")
    assert win.f_start.isVisible() and not win.span.isVisible()
    _range(win, "10", "1G")                                # bare number = plot unit, or a prefix
    assert win.sweep_limits() == pytest.approx((10e6, 1e9))
    assert win.ml_ax.get_xlim() == pytest.approx((10, 1000))
    f = win._sweep_freqs()
    assert f[0] == pytest.approx(10e6) and f[-1] == pytest.approx(1e9)


@pytest.mark.parametrize("a, b, msg", [("200", "100", "above start"), ("abc", "100", "Enter"),
                                       ("1k", "100G", "10 000")])
def test_bad_ranges_keep_previous(win, a, b, msg):
    win.sweep_mode.setCurrentIndex(1)
    before = win.sweep_limits()
    _range(win, a, b)
    assert msg in win.sweep_msg.text()
    assert win.sweep_limits() == before
    _range(win, "60", "150")
    assert win.sweep_msg.text() == "" and win.sweep_limits() == pytest.approx((60e6, 150e6))


def test_markers_and_export_follow_sweep(win, tmp_path, monkeypatch):
    win.sweep_mode.setCurrentIndex(1)
    _range(win, "95", "300")                             # excludes the lower RL = 10 dB edge
    win.marker_edits[0].setText("RL=10:2")
    win._markers_changed()
    assert win._marker_items[0]["f"] is None                # only one crossing in this sweep
    assert win._marker_items[0]["note"] == "only 1 crossing"
    win.marker_edits[0].setText("RL=10")
    win._markers_changed()
    assert win._marker_items[0]["f"] > 100e6
    from PySide6.QtWidgets import QFileDialog
    from matchnet.touchstone import read_s1p
    path = str(tmp_path / "zin.s1p")
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (path, ""))
    win.export_zin()
    m = read_s1p(path)
    assert (m.f_min, m.f_max) == pytest.approx((95e6, 300e6))


def test_fit_s1p_range(win):
    here = os.path.dirname(os.path.abspath(__file__))
    win.sweep_mode.setCurrentIndex(1)
    assert not win.fit_s1p_btn.isVisible()
    win.load_s1p(os.path.join(here, "..", "examples", "short_monopole.s1p"))
    assert win.fit_s1p_btn.isVisible()
    win.fit_sweep_to_s1p()
    assert win.sweep_limits() == pytest.approx((win.load_model.f_min, win.load_model.f_max))
    win.load_source_s1p(os.path.join(here, "..", "examples", "pa_output_zs.s1p"))
    win.fit_sweep_to_s1p()                                 # union of both files (v0.10.2)
    lo = min(win.load_model.f_min, win.source_model.f_min)
    hi = max(win.load_model.f_max, win.source_model.f_max)
    assert win.sweep_limits() == pytest.approx((lo, hi))


def _s1p(tmp_path, f_lo, f_hi, name):
    import numpy as np
    from matchnet.touchstone import write_s1p
    f = np.linspace(f_lo, f_hi, 41)
    path = str(tmp_path / f"{name}.s1p")
    write_s1p(path, f, np.full(f.size, 30.0 - 10j))
    return path


def test_fit_s1p_union_and_missing_data_shading(win, tmp_path):
    """ZS 100–500 MHz and ZL 200–800 MHz: the sweep becomes 100–800 MHz, with
    shaded 'no ZL data' below 200 MHz and 'no ZS data' above 500 MHz."""
    import numpy as np
    win.sweep_mode.setCurrentIndex(1)
    win.load_source_s1p(_s1p(tmp_path, 100e6, 500e6, "zs"))
    win.load_s1p(_s1p(tmp_path, 200e6, 800e6, "zl"))
    assert win.fit_s1p_btn.isVisible() and win.fit_overlap_btn.isEnabled()
    win.fit_overlap_btn.click()                              # intersection
    assert win.sweep_limits() == pytest.approx((200e6, 500e6))
    assert win._missing_data_spans(np.linspace(200e6, 500e6, 801)) == []
    win.fit_s1p_btn.click()                                  # union
    assert win.sweep_limits() == pytest.approx((100e6, 800e6))
    spans = win._missing_data_spans(np.linspace(100e6, 800e6, 801))
    assert spans == [(pytest.approx(100e6), pytest.approx(200e6), "no ZL data"),
                     (pytest.approx(500e6), pytest.approx(800e6), "no ZS data")]
    win.update_plots()
    texts = [t.get_text() for t in win.rl_ax.texts]
    assert "no ZL data" in texts and "no ZS data" in texts
    assert np.isfinite(win.ml_ax.get_ylim()).all()
    assert win._missing_data_spans(np.linspace(250e6, 450e6, 11)) == []   # inside both


def test_log_axis_plain_labels(win):
    win.sweep_mode.setCurrentIndex(1)
    _range(win, "10", "1000")
    win.log_f.setChecked(True)
    win.resp_canvas.draw()
    labels = [t.get_text() for t in win.ml_ax.get_xticklabels() if t.get_text()]
    assert "100" in labels and "20" in labels and not any("10^" in t or "$" in t for t in labels)


def test_smith_zin_sweep_range(win):
    win.plot_tabs.setCurrentIndex(0)
    net = win.selected()
    for i, (lo, hi) in enumerate(((0.9, 1.1), (0.8, 1.2), (0.5, 1.5))):
        win.sweep_range.setCurrentIndex(i)
        f = win._smith_sweep_freqs(net)
        assert (f[0], f[-1]) == pytest.approx((lo * net.f0, hi * net.f0))
    win.sweep_range.setCurrentIndex(3)                     # follows the response sweep
    win.sweep_mode.setCurrentIndex(1)
    _range(win, "70", "400")
    f = win._smith_sweep_freqs(net)
    assert (f[0], f[-1]) == pytest.approx((70e6, 400e6))
    win.show_sweep.setChecked(False)
    assert not win.sweep_range.isEnabled()


def test_loss_axis_zero_at_top():
    """v0.10.2: the loss (S21) panel reads 0 dB at the top, loss increasing downward,
    in the response tab and in the Monte Carlo curves."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.figure import Figure
    import numpy as np
    from matchnet.montecarlo import MonteCarloRun, mc_draw_curves, mc_parts
    from matchnet.networks import design
    net = design("Pi", 50.0, 10 - 15j, 100e6, 3.0)[0]
    r = MonteCarloRun(net, np.linspace(50e6, 200e6, 201), [5.0] * len(mc_parts(net)), seed=1)
    r.run(5)
    fig = Figure()
    axes = mc_draw_curves(fig, r)
    lo, hi = axes["LOSS"].get_ylim()
    assert hi == 0 and lo > 0


def test_gui_loss_axis_zero_at_top(win):
    win.update_plots()
    lo, hi = win.ml_ax.get_ylim()
    assert hi == 0 and lo > 0 and win.ml_ax.yaxis_inverted()
    assert win.rl_ax.yaxis_inverted()


def test_fit_s1p_overlap_modes(win, tmp_path):
    """One file: overlap disabled (both would be the same). Disjoint files: overlap
    leaves the range alone and says why; union still spans both."""
    win.sweep_mode.setCurrentIndex(1)
    assert not win.fit_overlap_btn.isVisible()
    win.load_s1p(_s1p(tmp_path, 200e6, 800e6, "zl"))
    assert win.fit_overlap_btn.isVisible() and not win.fit_overlap_btn.isEnabled()
    win.fit_s1p_btn.click()
    assert win.sweep_limits() == pytest.approx((200e6, 800e6))
    win.load_source_s1p(_s1p(tmp_path, 900e6, 1000e6, "zs"))
    before = win.sweep_limits()
    win.fit_sweep_to_s1p("overlap")
    assert win.sweep_limits() == pytest.approx(before)
    assert "do not overlap" in win.sweep_msg.text()
    win.fit_sweep_to_s1p("union")
    assert win.sweep_limits() == pytest.approx((200e6, 1000e6))
    assert win.sweep_msg.text() == ""
