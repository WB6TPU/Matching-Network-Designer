"""Measured source impedance ZS(f) from a Touchstone .s1p file."""
import os
from dataclasses import replace

import numpy as np
import pytest

from matchnet.networks import design
from matchnet.optimizer import BandSpec, band_metrics, optimise_band
from matchnet.touchstone import read_s1p

HERE = os.path.dirname(os.path.abspath(__file__))
SRC_FILE = os.path.join(HERE, "..", "examples", "pa_output_zs.s1p")
LOAD_FILE = os.path.join(HERE, "..", "examples", "short_monopole.s1p")
F0 = 100e6
ZL = 10 - 15j


@pytest.fixture(scope="module")
def src():
    return read_s1p(SRC_FILE)


def _net(src, topo="Pi"):
    zs0 = complex(src(F0))
    n = design(topo, zs0, ZL, F0, 3.0 if topo in ("Pi", "T") else None)[0]
    return n, replace(n, source=src)


def test_zs_at(src):
    n, nm = _net(src)
    f = np.array([70e6, 120e6])
    assert nm.zs_at() == pytest.approx(complex(src(F0)))
    assert nm.zs_at(f) == pytest.approx(src(f))
    assert np.all(n.zs_at(f) == n.zs)                       # constant source unchanged


def test_matched_at_f0_and_source_matters_off_f0(src):
    n, nm = _net(src)
    assert abs(nm.gamma(np.array([F0]))[0]) < 1e-9
    f = np.linspace(70e6, 130e6, 13)
    assert np.max(np.abs(nm.gamma(f) - n.gamma(f))) > 0.05


@pytest.mark.parametrize("topo", ["L", "Pi", "T", "Stub"])
def test_lossless_gain_is_one_minus_gamma_squared(src, topo):
    """Power-wave Γ and GT stay consistent with a frequency-dependent complex ZS."""
    _, nm = _net(src, topo)
    f = np.linspace(65e6, 135e6, 29)
    assert nm.transducer_gain(f) == pytest.approx(1 - np.abs(nm.gamma(f)) ** 2, abs=1e-12)


def test_conjugate_source_gives_zero_loss(src):
    """If Zin(f) = ZS*(f) at every f, there is no loss anywhere: check with a
    'network' whose load is the conjugate source itself (no elements)."""
    from matchnet.networks import MatchNetwork
    n = MatchNetwork("Manual", [], F0, complex(src(F0)), np.conj(complex(src(F0))),
                     load=lambda f: np.conj(src(f)), source=src)
    f = np.linspace(65e6, 135e6, 11)
    assert np.max(np.abs(n.gamma(f))) < 1e-12
    assert n.losses_db(f)["total"] == pytest.approx(np.zeros(11), abs=1e-9)


def test_optimiser_uses_measured_source(src):
    _, nm = _net(src)
    spec = BandSpec(85e6, 115e6, goal="worst_loss")
    best = optimise_band("Pi", complex(src(F0)), ZL, F0, spec, q=3.0, source=src)[0]
    assert best.source is src
    assert band_metrics(best, spec)["worst_loss_db"] < band_metrics(nm, spec)["worst_loss_db"]


def test_optimiser_band_outside_source_data(src):
    from matchnet.networks import MatchingError
    with pytest.raises(MatchingError, match="source"):
        optimise_band("Pi", complex(src(F0)), ZL, F0, BandSpec(40e6, 115e6), q=3.0, source=src)


def test_manual_build_with_source(src):
    from matchnet.manual import Part, build_manual
    net = build_manual([Part("series_l", 30e-9)], complex(src(F0)), ZL, F0, source=src)
    assert net.source is src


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
    yield w
    w.close()


def test_gui_load_source_file(win, src):
    win.load_source_s1p(SRC_FILE)
    assert win.using_source_s1p and not win.rs.isEnabled() and not win.xs.isEnabled()
    assert win.zs == pytest.approx(complex(src(win.f0)), abs=1e-3)
    assert "pa_output_zs.s1p" in win.src_file_label.text()
    assert all(n.source is win.source_model for n in win.solutions)
    assert "ZS" not in win._drag_targets() and "ZS*" not in win._drag_targets()
    win.plot_tabs.setCurrentIndex(1)
    win.update_plots()
    assert win.rl_ax.get_title().startswith("measured source (pa_output_zs.s1p)")
    win.plot_tabs.setCurrentIndex(0)
    win.update_plots()
    assert any("Source (meas.)" in t.get_text() for t in win.sch_ax.texts)


def test_gui_source_out_of_range_and_back_to_fixed(win):
    win.load_source_s1p(SRC_FILE)
    win.freq.setValue(300)
    win._redraw_timer.stop()
    win.recompute()
    assert not win.solutions
    assert "source file's range" in win.statusBar().currentMessage()
    win.source_mode.setCurrentIndex(0)
    win.freq.setValue(100)
    win._redraw_timer.stop()
    win.recompute()
    assert win.rs.isEnabled() and win.solutions and win.selected().source is None


def test_gui_optimise_with_source_and_report(win):
    from matchnet.gui import build_report
    win.load_source_s1p(SRC_FILE)
    win.topology.setCurrentIndex(win.topology.findData("Pi"))
    win._redraw_timer.stop()
    win.recompute()
    win.band_box.setChecked(True)
    win.f_lo.setValue(85)
    win.f_hi.setValue(115)
    win.run_optimiser()
    assert win.optimised and win.selected().source is win.source_model
    rep = build_report(win.solutions[:1], win.zs, win.zl, win.f0, 50.0, None, win.source_fn)
    assert "(from pa_output_zs.s1p)" in rep


def test_gui_source_and_load_both_measured(win):
    win.load_s1p(LOAD_FILE)
    lo, hi = win.load_model.f_min, win.load_model.f_max
    win.load_source_s1p(SRC_FILE)
    m = win.source_model
    if max(lo, m.f_min) < min(hi, m.f_max):                 # overlapping data: f0 moved into both
        assert m.in_range(win.f0) and win.load_model.in_range(win.f0)
        assert win.selected().load is win.load_model and win.selected().source is m
