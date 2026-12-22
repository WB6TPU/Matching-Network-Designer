"""Monte Carlo tolerance analysis, statistics and sensitivity (v0.10.0)."""
import os

import numpy as np
import pytest

from matchnet.montecarlo import (MC_SENS_MIN_EXTRA, MonteCarloRun, apply_factors, mc_draw_curves,
                                 mc_draw_factors, mc_draw_sensitivity, mc_draw_zin_cloud, mc_parts,
                                 mc_sensitivity, mc_sensitivity_text)
from matchnet.networks import design
from matchnet.parts import realise

ZS, ZL, F0 = 50.0, 10 - 15j, 100e6
F = np.linspace(50e6, 200e6, 401)


def _pi():
    return realise(design("Pi", ZS, ZL, F0, 3.0)[0], "Exact", "Exact", 50, 50, False)


def _run(net=None, tol=5.0, n=300, **kw):
    net = net or _pi()
    r = MonteCarloRun(net, F, [tol] * len(mc_parts(net)), kw.pop("dist", "uniform"),
                      kw.pop("seed", 1), **kw)
    r.run(n)
    return r


def test_parts_named_like_schematic():
    assert [p.ref for p in mc_parts(_pi())] == ["C1", "L2", "C3"]
    ds = mc_parts(design("Double stub", ZS, ZL, F0)[0])
    assert [p.ref for p in ds] == ["TL1 θ", "TL1 Zc", "TL2 θ", "TL2 Zc", "TL3 θ", "TL3 Zc"]
    tp = mc_parts(design("Taper", ZS, ZL, F0)[0])
    assert tp[0].desc == "taper" and len(tp[0].idx) > 5          # one item, all segments


@pytest.mark.parametrize("dist", ["uniform", "gaussian"])
def test_draws_within_tolerance(dist):
    rng = np.random.default_rng(0)
    tol = np.array([0.05, 0.01, 0.2])
    d = np.array([mc_draw_factors(tol, dist, rng) for _ in range(4000)]) - 1
    assert np.all(np.abs(d) <= tol + 1e-12)
    sd = d.std(axis=0) / tol
    assert sd == pytest.approx([1 / np.sqrt(3)] * 3 if dist == "uniform" else [1 / 3] * 3, rel=0.08)


def test_apply_factors_scales_parts():
    net = design("Double stub", ZS, ZL, F0)[0]
    parts = mc_parts(net)
    fac = np.linspace(0.9, 1.1, len(parts))
    out = apply_factors(net, parts, fac)
    for p, k in zip(parts, fac):
        e0, e1 = net.elements[p.idx[0]], out.elements[p.idx[0]]
        if p.kind == "theta":
            assert e1.theta == pytest.approx(e0.theta * k)
        else:
            assert e1.zc == pytest.approx(e0.zc * k)
    lp = _pi()
    o = apply_factors(lp, mc_parts(lp), [1.02, 1.0, 1.0])
    e0 = lp.elements_source_to_load[0]
    e1 = o.elements_source_to_load[0]
    assert e1.component_value(F0) == pytest.approx(1.02 * e0.component_value(F0))
    assert e1.qu == e0.qu


def test_zero_tolerance_reproduces_nominal():
    r = _run(tol=0.0, n=20)
    assert all(t["f_match"] == pytest.approx(r.nominal["f_match"]) for t in r.summaries)
    assert np.allclose(np.array(r.runs["RL"]), r.nominal_traces["RL"])


def test_seed_reproducible():
    a, b = _run(seed=42, n=50), _run(seed=42, n=50)
    assert [t["f_match"] for t in a.summaries] == [t["f_match"] for t in b.summaries]
    c = _run(seed=43, n=50)
    assert [t["f_match"] for t in a.summaries] != [t["f_match"] for t in c.summaries]


def test_nominal_edges_match_marker_search():
    from matchnet.markers import level_crossings
    r = _run(n=0)
    exact = level_crossings(_pi(), "RL", 10, np.linspace(50e6, 200e6, 1601))
    assert r.nominal["edge_lo"] == pytest.approx(exact[0], rel=1e-7)
    assert r.nominal["edge_hi"] == pytest.approx(exact[1], rel=1e-7)
    assert r.nominal["bw"] == pytest.approx(exact[1] - exact[0], rel=1e-6)
    assert r.nominal["f_match"] == pytest.approx(F0, rel=0.01)


def test_edges_none_when_level_not_reached():
    r = _run(n=5, rl_level=59.0)
    assert r.nominal["edge_lo"] is None or r.nominal["rl_f0"] >= 59


@pytest.mark.parametrize("topo", ["Pi", "T", "Double stub", "QWT", "Taper"])
def test_frequency_slopes_sum_to_minus_one(topo):
    """All L, C and θ 1 % high move every frequency 1 % down (frequency-independent
    load): the fitted slopes must add up to −1."""
    net = design(topo, ZS, ZL, F0, 3.0 if topo in ("Pi", "T") else None)[0]
    r = _run(net, tol=2.0, n=200, seed=5)
    s = mc_sensitivity(r)
    assert s["metrics"]["f_match"]["sum_slope"] == pytest.approx(-1.0, abs=0.02)


def test_single_varying_part_takes_all_share():
    net = _pi()
    r = MonteCarloRun(net, F, [0.0, 5.0, 0.0], seed=2)
    r.run(100)
    s = mc_sensitivity(r)
    for k in ("f_match", "gamma"):
        sh = s["metrics"][k]["share"]
        assert sh[1] == pytest.approx(1.0, abs=0.02) and sh[0] < 1e-6 and sh[2] < 1e-6


def test_shares_add_up_to_about_r2():
    s = mc_sensitivity(_run(n=400))
    for m in s["metrics"].values():
        assert float(np.sum(m["share"])) == pytest.approx(m["r2"], abs=0.05)


def test_sensitivity_needs_enough_trials():
    net = _pi()
    assert mc_sensitivity(_run(n=len(mc_parts(net)) + MC_SENS_MIN_EXTRA - 1)) is None
    assert mc_sensitivity(_run(n=len(mc_parts(net)) + MC_SENS_MIN_EXTRA)) is not None


def test_band_results_and_yield():
    r = _run(n=200, band=(92e6, 108e6))
    for t in r.summaries:
        assert t["worst_rl"] <= t["rl_f0"] + 1e-9 and t["worst_loss"] >= t["loss_f0"] - 1e-9
    assert r.passes(rl_spec=0.0).all()
    assert not r.passes(rl_spec=80.0).any()
    ok = r.passes(rl_spec=9.0, loss_spec=1.5)
    expect = [(t["worst_rl"] >= 9 and t["worst_loss"] <= 1.5) for t in r.summaries]
    assert list(ok) == expect
    txt = r.statistics(9.0, 1.5)
    assert f"Yield: {100 * np.mean(expect):.1f} %" in txt and "Worst RL in band" in txt
    assert "Γ in band" in mc_sensitivity(r)["metrics"]["gamma"]["label"]


def test_markers_in_statistics():
    r = _run(n=30, marker_freqs=[95e6], marker_labels=["M1"])
    assert r.nominal["markers"].shape == (1, 2)
    assert "M1 95 MHz RL (dB)" in r.statistics()


def test_statistics_and_sensitivity_text():
    r = _run(n=200)
    st = r.statistics()
    for row in ("Best-match frequency (MHz)", "Lower RL=10 dB edge", "Return loss at f₀",
                "Total loss at f₀"):
        assert row in st
    txt = mc_sensitivity_text(mc_sensitivity(r))
    assert "Σ slope (L,C,θ)" in txt and "Largest contributors" in txt and "L2" in txt


def test_drawing_functions():
    from matplotlib.figure import Figure
    r = _run(n=60, band=(92e6, 108e6))
    fig = Figure(figsize=(8, 5))
    axes = mc_draw_curves(fig, r, ("RL", "LOSS"), rl_spec=10, loss_spec=1.5)
    assert set(axes) == {"RL", "LOSS"}
    assert any(t.get_text().startswith("Yield") for t in axes["RL"].texts)
    mc_draw_curves(fig, r, ("RL",), extremes=True)
    mc_draw_zin_cloud(fig, r, 50.0, rl_spec=12)
    assert len(fig.axes) == 1
    mc_draw_sensitivity(fig, mc_sensitivity(r), "Pi", "all", "share")
    assert len(fig.axes) >= 4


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
    w.topology.setCurrentIndex(w.topology.findData("Pi"))
    w._redraw_timer.stop()
    w.recompute()
    w.plot_tabs.setCurrentIndex(4)
    for _ in range(3):
        app.processEvents()
    w._app = app
    yield w
    w.close()


def test_gui_tab_and_parts(win):
    mc = win.mc_panel
    assert win.plot_tabs.tabText(4) == "Monte Carlo"
    assert [mc.table.item(r, 0).text() for r in range(mc.table.rowCount())] == ["C1", "L2", "C3"]
    assert not mc.apply_btns["theta"].isEnabled()


def test_gui_run_stats_and_sensitivity(win):
    mc = win.mc_panel
    mc.seed.setText("3")
    mc.run_blocking(150)
    assert mc.data.n == 150 and "Finished: 150" in mc.status.text()
    assert "Best-match frequency" in mc.stats_box.toPlainText()
    assert "Component sensitivity, 150 trials" in mc.sens_box.toPlainText()
    for i in range(mc.display.count()):
        mc.display.setCurrentIndex(i)                       # every display draws
    mc.copy_table()
    from PySide6.QtWidgets import QApplication
    assert QApplication.clipboard().text().startswith(("Pi #1", "Component"))


def test_gui_tolerances(win):
    mc = win.mc_panel
    mc.tol_spin.setValue(2.0)
    mc.table.selectRow(1)
    mc.set_tol("selected")
    assert mc.tol == {"L2": 2.0} and mc.table.item(1, 3).text() == "2"
    mc.tol_spin.setValue(10.0)
    mc.set_tol("C")
    assert mc.tol == {"L2": 2.0, "C1": 10.0, "C3": 10.0}
    mc.tol_spin.setValue(1.0)
    mc.set_tol("all")
    assert mc.tol == {} and mc.default_tol == 1.0
    mc.run_blocking(20)
    assert np.allclose(mc.data.tol, 0.01)


def test_gui_yield_spec_and_band(win):
    mc = win.mc_panel
    mc.band_lo.setText("95")
    mc.band_hi.setText("105")
    mc._settings_changed()
    mc.rl_spec.setText("10")
    mc.run_blocking(60)
    assert mc.data.band == pytest.approx((95e6, 105e6))
    assert "Yield:" in mc.stats_box.toPlainText()
    mc.band_hi.setText("90")
    mc._settings_changed()
    assert "upper frequency above" in mc.status.text()


def test_gui_design_change_resets(win):
    mc = win.mc_panel
    mc.run_blocking(40)
    assert mc.data.n == 40
    mc.design_changed()                                     # nothing changed: trials kept
    assert mc.data.n == 40
    win.q_l.setValue(30)
    win._redraw_timer.stop()
    win.recompute()
    win.update_plots()
    assert mc.data.n == 0 and "Nominal" in mc.status.text()


def test_gui_stop_and_bad_seed(win):
    mc = win.mc_panel
    mc.seed.setText("x")
    mc.run()
    assert "Seed must be" in mc.status.text() and not mc.running
    mc.seed.setText("")
    mc.iters.setValue(5000)
    mc.run()
    mc._step()
    mc.stop()
    assert not mc.running and "Stopped after" in mc.status.text()
    assert 0 < mc.data.n < 5000


def test_gui_lines_get_theta_and_zc(win):
    win.topology.setCurrentIndex(win.topology.findData("Double stub"))
    win._redraw_timer.stop()
    win.recompute()
    win.update_plots()
    mc = win.mc_panel
    assert mc.table.rowCount() == 6 and mc.apply_btns["theta"].isEnabled()
    mc.tol_spin.setValue(1.0)
    mc.set_tol("zc")
    assert all(mc.tol[f"TL{i} Zc"] == 1.0 for i in (1, 2, 3))
