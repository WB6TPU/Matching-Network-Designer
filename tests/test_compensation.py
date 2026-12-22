"""Loss-aware redesign: compensating lumped values for component ESR (v0.9.9)."""
import math
import os

import numpy as np
import pytest

from matchnet.manual import Part, build_manual
from matchnet.networks import design
from matchnet.parts import compensate_esr, realise

ZS, ZL, F0 = 50.0, 10 - 15j, 100e6


def _net(topo, q=None):
    return design(topo, ZS, ZL, F0, q)[0]


@pytest.mark.parametrize("topo, q", [("L", None), ("Pi", 3), ("Pi", 8), ("T", 3), ("Multi-L", None)])
@pytest.mark.parametrize("qu", [100, 30, 10])
def test_match_restored_exactly(topo, q, qu):
    n = _net(topo, q)
    before = realise(n, "Exact", "Exact", qu, qu, False, compensate=False)
    after = realise(n, "Exact", "Exact", qu, qu, False, compensate=True)
    assert abs(complex(before.gamma())) > 0.01
    assert abs(complex(after.gamma())) < 1e-8
    assert after.comp["ok"] and after.comp["gamma_after"] < 1e-8
    assert all(e.qu == qu for e in after.elements)              # still lossy parts


def test_l_network_values_and_change_scale():
    """Corrections are of order 1/Qu: small for good parts, larger for poor ones."""
    n = _net("L")
    small = max(abs(c) for c in compensate_esr(n, 100, 100)["changes"])
    big = max(abs(c) for c in compensate_esr(n, 10, 10)["changes"])
    assert 0.005 < small < 0.05 and 0.1 < big < 0.4


def test_minimum_change_keeps_loaded_q():
    """With a spare degree of freedom the smallest change is taken, so a Pi
    network keeps (close to) its design Q instead of collapsing to an L."""
    n = _net("Pi", 3)
    c = compensate_esr(n, 100, 100)
    assert max(abs(x) for x in c["changes"]) < 0.05
    comp = realise(n, "Exact", "Exact", 100, 100, False, compensate=True)
    assert comp.ideal.node_q() == pytest.approx(3.0, rel=1e-6)
    assert all(e.component_value(F0) > 0.5 * e.ideal_value(F0) for e in comp.elements)


def test_total_loss_cost_is_small_at_practical_q():
    """The match costs little extra loss at Qu = 30 (loss is set by loaded Q / Qu)."""
    for topo, q in (("L", None), ("Pi", 3), ("T", 3)):
        n = _net(topo, q)
        lb = float(realise(n, "Exact", "Exact", 30, 30, False).losses_db()["total"])
        la = float(realise(n, "Exact", "Exact", 30, 30, False, compensate=True).losses_db()["total"])
        assert 0 <= la - lb < 0.05


def test_low_q_warns():
    c = compensate_esr(_net("Pi", 8), 10, 10)
    assert c["ok"] and "Large corrections" in c["message"]


def test_not_restorable_falls_back():
    n = build_manual([Part("series_l", 60e-9), Part("line", zc=50, theta_deg=40)], ZS, ZL, F0)
    c = compensate_esr(n, 30, 30)
    assert not c["ok"] and "Could not restore" in c["message"]
    r = realise(n, "Exact", "Exact", 30, 30, False, compensate=True)
    assert r.elements_source_to_load[0].part_value is None      # ideal value kept


def test_noop_cases():
    assert realise(_net("L"), "Exact", "Exact", 30, 30, False).comp is None   # off
    assert realise(_net("L"), "Exact", "Exact", 0, 0, False, compensate=True).comp is None
    c = compensate_esr(_net("Stub"), 30, 30)                    # no lumped parts
    assert not c["ok"] and "No lumped" in c["message"]


def test_lines_untouched():
    n = _net("Multi-L")
    lumped_and_lines = build_manual([Part("shunt_c", 60e-12), Part("line", zc=35, theta_deg=30),
                                     Part("series_l", 30e-9), Part("shunt_c", 40e-12)],
                                    ZS, ZL, F0)
    r = realise(lumped_and_lines, "Exact", "Exact", 30, 30, False, compensate=True)
    line = [e for e in r.elements if e.is_distributed][0]
    assert line.theta == pytest.approx(math.radians(30)) and line.zc == 35
    assert n is not None


def test_standard_values_chosen_for_match_when_compensating():
    n = _net("Pi", 3)
    plain = realise(n, "E24", "E24", 30, 30, True, compensate=False)
    comp = realise(n, "E24", "E24", 30, 30, True, compensate=True)
    assert abs(complex(comp.gamma())) < 0.6 * abs(complex(plain.gamma()))


def test_frequency_response_consistent():
    """The compensated network is an ordinary realised network across frequency."""
    r = realise(_net("T", 3), "Exact", "Exact", 30, 30, False, compensate=True)
    f = np.linspace(80e6, 120e6, 9)
    lo = r.losses_db(f)
    assert np.allclose(lo["total"], lo["mismatch"] + lo["dissipative"], atol=1e-9)
    assert np.argmin(np.abs(r.gamma(f))) == 4                  # best match at f0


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


def _recompute(w):
    w._redraw_timer.stop()
    w.recompute()


def test_gui_checkbox_compensates_and_reports(win):
    win.topology.setCurrentIndex(win.topology.findData("Pi"))
    win.q_l.setValue(30)
    win.q_c.setValue(30)
    _recompute(win)
    assert abs(complex(win.selected().gamma())) > 0.05
    win.compensate.setChecked(True)
    _recompute(win)
    assert abs(complex(win.selected().gamma())) < 1e-8
    html = win.details.toHtml()
    assert "ESR compensation" in html and "&gt; 99 dB" in html
    win.plot_tabs.setCurrentIndex(1)
    win.update_plots()
    assert "before ESR compensation" in [l.get_label() for l in win.rl_ax.get_lines()]


def test_gui_manual_mode_not_compensated(win):
    win.compensate.setChecked(True)
    win.q_l.setValue(30)
    win.manual.set_parts([Part("shunt_c", 60e-12), Part("series_l", 50e-9)], emit=False)
    win.topology.setCurrentIndex(win.topology.findData("Manual"))
    _recompute(win)
    net = win.selected()
    assert net.comp is None
    assert net.elements_source_to_load[1].component_value(win.f0) == pytest.approx(50e-9)
