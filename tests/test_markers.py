"""Frequency-response plot markers (adapted from RF Filter Designer)."""
import os

import numpy as np
import pytest

from matchnet.markers import (MarkerError, free_slots, level_crossings, parse_marker_spec, readout,
                              resolve_markers, trace_db)
from matchnet.networks import design

F0 = 100e6
NET = design("L", 50, 10 - 15j, F0)[0]
SWEEP = np.linspace(50e6, 200e6, 801)


@pytest.mark.parametrize("text, f", [("145", 145e6), ("145M", 145e6), ("2.4 GHz", 2.4e9),
                                     ("900k", 900e3), ("1e2", 100e6), ("  80 MHz ", 80e6)])
def test_frequency_specs(text, f):
    assert parse_marker_spec(text, 1e6) == {"kind": "freq", "f": pytest.approx(f)}


def test_bare_number_uses_plot_unit():
    assert parse_marker_spec("2.4", 1e9)["f"] == pytest.approx(2.4e9)


@pytest.mark.parametrize("text, key, level, n", [("RL=10", "RL", 10, None), ("rl @ 15 dB", "RL", 15, None),
                                                 ("S21=-0.5:2", "S21", -0.5, 2), ("S12=-1", "S21", -1, None),
                                                 ("S11=-20#1", "S11", -20, 1), ("IL=1", "IL", 1, None),
                                                 ("ML=0.2", "ML", 0.2, None)])
def test_level_specs(text, key, level, n):
    s = parse_marker_spec(text)
    assert (s["kind"], s["key"], s["level"], s["n"]) == ("level", key, level, n)


@pytest.mark.parametrize("bad", ["abc", "RL=x", "-5", "RL=10:0", "S22=-3", "0"])
def test_bad_specs(bad):
    with pytest.raises(MarkerError):
        parse_marker_spec(bad)


def test_trace_relations():
    f = np.array([80e6, 120e6])
    assert trace_db(NET, "S11", f) == pytest.approx(-trace_db(NET, "RL", f))
    assert trace_db(NET, "S21", f) == pytest.approx(-trace_db(NET, "IL", f))
    # lossless network: total loss = mismatch loss
    assert trace_db(NET, "IL", f) == pytest.approx(trace_db(NET, "ML", f))


def test_level_crossings_are_exact():
    hits = level_crossings(NET, "RL", 10, SWEEP)
    assert len(hits) == 2 and hits[0] < F0 < hits[1]
    assert trace_db(NET, "RL", np.array(hits)) == pytest.approx([10, 10], abs=1e-6)
    assert level_crossings(NET, "S11", -10, SWEEP) == hits
    assert level_crossings(NET, "RL", 400, SWEEP) == []


def test_resolve_markers():
    items = resolve_markers(["100", "RL=10", "RL=10:2", "RL=10:3", "", "IL=99"], NET, SWEEP, 1e6, "MHz")
    assert items[0]["f"] == pytest.approx(100e6) and items[0]["desc"] == "100 MHz"
    assert items[1]["desc"] == "RL = 10 dB #1" and items[1]["f"] < items[2]["f"]
    assert items[3]["f"] is None and items[3]["note"] == "only 2 crossings"
    assert items[4] is None
    assert items[5]["f"] is None and items[5]["note"] == "not reached in sweep"
    with pytest.raises(MarkerError, match="M2"):
        resolve_markers(["100", "bogus"], NET, SWEEP)


def test_readout_at_match_and_edge():
    r = readout(NET, F0)
    assert r["vswr"] == pytest.approx(1) and r["zin"] == pytest.approx(50)
    edge = level_crossings(NET, "RL", 10, SWEEP)[0]
    r = readout(NET, edge)
    assert r["rl"] == pytest.approx(10, abs=1e-6)
    assert r["vswr"] == pytest.approx((1 + 10 ** -0.5) / (1 - 10 ** -0.5))


def test_free_slots():
    assert free_slots(["1", "", " ", "RL=3", "", ""]) == [1, 2, 4, 5]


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
    w.plot_tabs.setCurrentIndex(1)
    for _ in range(3):
        app.processEvents()
    yield w
    w.close()


def _labels(ax):
    return sorted(t.get_text() for t in ax.texts if t.get_text().startswith("M"))


def test_gui_frequency_marker_and_table(win):
    win.marker_at_f0()
    assert win.marker_edits[0].text() == "100"
    assert _labels(win.rl_ax) == ["M1"]
    t = win.marker_table
    assert t.isVisibleTo(win) and t.rowCount() == 1
    assert t.item(0, 4).text() == "1.000"                  # VSWR at the match


def test_gui_level_markers_fill_free_slots(win):
    win.marker_edits[0].setText("150")
    win._markers_changed()
    win.level_trace.setCurrentText("RL")
    assert win.level_db.text() == "10"
    win.add_level_markers()
    assert [e.text() for e in win.marker_edits[:3]] == ["150", "RL=10:1", "RL=10:2"]
    assert "twice" in win.marker_msg.text()
    assert _labels(win.rl_ax) == ["M1", "M2", "M3"]
    assert win.marker_table.item(1, 3).text() == "10.00"
    # level line on the return-loss panel
    assert any(len(ln.get_ydata()) == 2 and ln.get_ydata()[0] == 10 for ln in win.rl_ax.lines)


def test_gui_level_not_crossed_and_full(win):
    win.level_trace.setCurrentText("IL")
    win.level_db.setText("90")
    win.add_level_markers()
    assert "does not cross" in win.marker_msg.text()
    for e in win.marker_edits:
        e.setText("120")
    win.level_db.setText("1")
    win.add_level_markers()
    assert "All six markers" in win.marker_msg.text()


def test_gui_bad_marker_reports_and_clear(win):
    win.marker_edits[2].setText("nonsense")
    win._markers_changed()
    assert "M3" in win.marker_msg.text()
    assert not win.marker_table.isVisibleTo(win)
    win.clear_markers()
    assert all(not e.text() for e in win.marker_edits)
    assert win.marker_msg.text().startswith("Boxes take a frequency (MHz)")


def test_gui_markers_on_smith_and_follow_network(win):
    win.marker_edits[0].setText("RL=10")
    win._markers_changed()
    win.plot_tabs.setCurrentIndex(0)
    win.update_plots()
    assert "M1" in [t.get_text() for t in win.smith_ax.texts]
    # the marker follows a different network (Pi) to its own crossing
    win.plot_tabs.setCurrentIndex(1)
    f_l = win.marker_table.item(0, 2).text()
    win.topology.setCurrentIndex(win.topology.findData("Pi"))
    win._redraw_timer.stop()
    win.recompute()
    assert win.marker_table.item(0, 2).text() != f_l
