"""Board (line-model) parameters as Monte Carlo variables (v0.10.1)."""
import os

import numpy as np
import pytest

from matchnet.lines import CPW, Coax, Stripline
from matchnet.microstrip import Substrate
from matchnet.montecarlo import (BOARD_TYPICAL, MonteCarloRun, apply_factors, mc_board_params,
                                 mc_parts, mc_sensitivity, mc_sensitivity_text)
from matchnet.networks import attach_substrate, design

ZS, ZL, F0 = 50.0, 10 - 15j, 1e9
F = np.linspace(0.6e9, 1.4e9, 401)


def _stub(sub=None, topo="Stub"):
    return attach_substrate(design(topo, ZS, ZL, F0, 3.0)[0], sub or Substrate())


def _fmatch(net):
    return F[np.argmin(np.abs(net.gamma(F)))]


def test_board_params_per_model():
    refs = lambda s: [p.ref for p in mc_board_params(_stub(s))]
    assert refs(Substrate()) == ["εr", "h", "t", "tanδ"]
    assert refs(Stripline()) == ["εr", "b", "t", "tanδ"]
    assert refs(CPW()) == ["εr", "h", "s", "t", "tanδ"]
    assert refs(Coax()) == ["εr", "tanδ"]
    assert refs(Substrate(t=0, tand=0)) == ["εr", "h"]          # zero fields left out


def test_no_board_params_for_ideal_or_lumped():
    assert mc_board_params(attach_substrate(design("Stub", ZS, ZL, F0, 3)[0], None)) == []
    assert mc_board_params(design("Pi", ZS, ZL, F0, 3)[0]) == []


def test_board_shared_by_all_lines():
    net = _stub(topo="Double stub")
    bp = mc_board_params(net)
    lines = [i for i, e in enumerate(net.elements) if e.is_distributed]
    assert all(set(p.idx) == set(lines) for p in bp)
    parts = mc_parts(net) + bp
    fac = np.ones(len(parts))
    fac[len(mc_parts(net))] = 1.1                              # εr +10 %
    n2 = apply_factors(net, parts, fac)
    assert all(n2.elements[i].sub.er == pytest.approx(4.84) for i in lines)
    for i in lines:                                            # artwork: nominal drawing
        assert np.allclose(n2.elements[i].phys, net.elements[i].sub.geometry(
            net.elements[i].zc, net.elements[i].theta, F0))


def test_unit_factors_reproduce_nominal_and_artwork_held():
    net = _stub()
    parts = mc_parts(net) + mc_board_params(net)
    n1 = apply_factors(net, parts, np.ones(len(parts)))
    assert np.allclose(n1.gamma(F), net.gamma(F))
    fac = np.ones(len(parts))
    fac[-1] = 1.0 + 1e-12                                      # touch the board only
    n2 = apply_factors(net, parts, fac)
    for e0, e2 in zip(net.elements, n2.elements):
        if e0.is_distributed:
            assert np.allclose(e2.geometry(F0), e0.geometry(F0))   # drawn as nominal
    assert np.allclose(n2.gamma(F), net.gamma(F), atol=1e-9)


@pytest.mark.parametrize("sub", [Substrate(), Stripline(), CPW()])
def test_higher_er_tunes_down(sub):
    net = _stub(sub)
    parts = mc_parts(net) + mc_board_params(net)
    fac = np.ones(len(parts))
    fac[len(mc_parts(net))] = 1.05
    assert _fmatch(apply_factors(net, parts, fac)) < _fmatch(net) - 5e6


def test_zc_variation_still_acts_with_board():
    """Zc stands for the etched width: with the board varied, the drawn width
    is the one synthesised for the varied Zc on the nominal board."""
    net = _stub()
    parts = mc_parts(net) + mc_board_params(net)
    fac = np.ones(len(parts))
    zi = [k for k, p in enumerate(parts) if p.kind == "zc"][0]
    fac[zi] = 1.1
    a = apply_factors(net, parts, fac)
    fac[-1] = 1.0 + 1e-12
    b = apply_factors(net, parts, fac)
    assert np.allclose(a.gamma(F), b.gamma(F), atol=1e-9)
    assert not np.allclose(a.gamma(F), net.gamma(F))


def test_run_and_sensitivity_with_board():
    net = _stub()
    bp = mc_board_params(net)
    n_p = len(mc_parts(net))
    r = MonteCarloRun(net, F, [0.0] * n_p, "uniform", 3, board_tol={"εr": 4.0, "h": 8.0})
    assert [p.ref for p in r.parts[n_p:]] == ["εr", "h"]       # only boards with a tolerance
    r.run(200)
    fac = np.array(r.factors)
    assert np.all(np.abs(fac[:, n_p] - 1) <= 0.04 + 1e-12)
    assert np.all(fac[:, :n_p] == 1.0)
    s = mc_sensitivity(r)
    m = s["metrics"]["f_match"]
    refs = [p[0] for p in s["parts"]]
    assert m["slope"][refs.index("εr")] < -0.2                  # εr up → lower frequency
    assert m["share"][refs.index("εr")] > 0.5
    assert m["r2"] > 0.95
    text = mc_sensitivity_text(s)
    assert "εr" in text and "MS board" in text
    assert "board εr ±4 %, h ±8 %" in r.statistics()


def test_board_zero_tolerance_is_old_behaviour():
    net = _stub()
    n_p = len(mc_parts(net))
    a = MonteCarloRun(net, F, [5.0] * n_p, "uniform", 7)
    b = MonteCarloRun(net, F, [5.0] * n_p, "uniform", 7, board_tol={"εr": 0.0})
    a.run(20)
    b.run(20)
    assert len(b.parts) == n_p
    assert [t["f_match"] for t in a.summaries] == [t["f_match"] for t in b.summaries]


def test_board_sigma_matches_er_spread():
    """Frequency spread from εr alone ≈ |slope| · σ(δεr)."""
    net = _stub(Stripline())
    n_p = len(mc_parts(net))
    r = MonteCarloRun(net, F, [0.0] * n_p, "gaussian", 11, board_tol={"εr": 6.0})
    r.run(300)
    fm = np.array([t["f_match"] for t in r.summaries])
    d = np.array(r.factors)[:, -1] - 1
    slope = np.polyfit(d, fm / r.nominal["f_match"] - 1, 1)[0]
    assert -0.6 < slope < -0.3
    assert fm.std() / r.nominal["f_match"] == pytest.approx(abs(slope) * d.std(), rel=0.1)


def test_typical_table_covers_all_fields():
    from matchnet.montecarlo import BOARD_FIELDS
    assert {f for fs in BOARD_FIELDS.values() for f, _ in fs} <= set(BOARD_TYPICAL)


# ------------------------------------------------------------------ GUI
@pytest.fixture
def win():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    from matchnet.gui import MainWindow
    app = QApplication.instance() or QApplication([])
    w = MainWindow()
    w.resize(1600, 950)
    w.show()
    w.topology.setCurrentIndex(w.topology.findData("Stub"))
    w.line_model.setCurrentIndex(w.line_model.findData("cpw"))
    w._redraw_timer.stop()
    w.recompute()
    w.plot_tabs.setCurrentIndex(4)
    for _ in range(3):
        app.processEvents()
    w.update_plots()
    yield w
    w.close()


def test_gui_board_rows_and_run(win):
    mc = win.mc_panel
    refs = [mc.table.item(r, 0).text() for r in range(mc.table.rowCount())]
    assert refs[-5:] == ["εr", "h", "s", "t", "tanδ"]
    assert all(mc.table.item(r, 3).text() == "0" for r in range(len(refs) - 5, len(refs)))
    assert mc.apply_btns["board"].isEnabled()
    mc.set_tol("typical")
    assert mc.board_tol == {"εr": 2.0, "h": 10.0, "s": 10.0, "t": 20.0, "tanδ": 15.0}
    mc.tol_spin.setValue(0.0)
    mc.set_tol("all")                                     # parts only: board untouched
    assert mc.board_tol["εr"] == 2.0
    mc.table.clearSelection()
    mc.table.selectRow(refs.index("h"))
    mc.tol_spin.setValue(5.0)
    mc.set_tol("selected")
    assert mc.board_tol["h"] == 5.0 and "h" not in mc.tol
    mc.seed.setText("4")
    mc.run_blocking(80)
    assert mc.data.n == 80 and [p.ref for p in mc.data.parts][-5:] == refs[-5:]
    assert "board εr ±2 %, h ±5 %" in mc.stats_box.toPlainText()
    assert "εr" in mc.sens_box.toPlainText()


def test_gui_lumped_has_no_board_rows(win):
    win.topology.setCurrentIndex(win.topology.findData("Pi"))
    win._redraw_timer.stop()
    win.recompute()
    win.update_plots()
    mc = win.mc_panel
    assert mc.table.rowCount() == 3 and not mc.apply_btns["typical"].isEnabled()
