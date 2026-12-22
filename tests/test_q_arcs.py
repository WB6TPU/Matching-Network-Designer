"""Constant-Q arcs on the Smith chart."""
import os

import numpy as np
import pytest

from matchnet.rf import z_from_gamma
from matchnet.smith import Q_COLOR, parse_q_list, q_arc


@pytest.mark.parametrize("q", [0.2, 1.0, 3.0, 25.0])
@pytest.mark.parametrize("upper", [True, False])
def test_arc_is_constant_q(q, upper):
    g = q_arc(q, upper)
    assert g[0] == pytest.approx(1) and g[-1] == pytest.approx(-1)
    assert np.all(np.abs(g) <= 1 + 1e-12)
    for z0 in (50.0, 75.0):                        # independent of the reference
        z = z_from_gamma(g[1:-1], z0)
        assert np.allclose(np.abs(z.imag) / z.real, q)
        assert np.all(np.sign(z.imag) == (1 if upper else -1))


def test_bad_q_rejected():
    with pytest.raises(ValueError):
        q_arc(0.0)


def test_parse_q_list():
    assert parse_q_list("1, 3 10") == [1, 3, 10]
    assert parse_q_list("0.5;2") == [0.5, 2]
    assert parse_q_list("") == []
    assert parse_q_list("2, x") is None
    assert parse_q_list("-1") is None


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


def _q_lines(w):
    return [ln for ln in w.smith_ax.lines if ln.get_color() == Q_COLOR]


def test_gui_q_arcs_toggle_and_values(win):
    assert not _q_lines(win) and not win.q_arcs.isEnabled()
    win.show_q.setChecked(True)
    assert win.q_arcs.isEnabled()
    assert len(_q_lines(win)) == 2                      # default Q = 2: upper + lower
    win.q_arcs.setText("1, 5, 10")
    assert len(_q_lines(win)) == 6
    labels = {t.get_text() for t in win.smith_ax.texts}
    assert {"Q=1", "Q=5", "Q=10"} <= labels
    win.q_arcs.setText("1, oops")                       # invalid: keep last arcs, flag entry
    assert "b91c1c" in win.q_arcs.styleSheet()
    assert len(_q_lines(win)) == 6
    win.show_q.setChecked(False)
    assert not _q_lines(win)


def test_gui_q_arcs_survive_redraws_and_manual_mode(win):
    from matchnet.manual import Part
    win.show_q.setChecked(True)
    win.manual.set_parts([Part("shunt_c", 60e-12), Part("series_l", 50e-9)], emit=False)
    win.topology.setCurrentIndex(win.topology.findData("Manual"))
    win._redraw_timer.stop()
    win.recompute()
    s = win.tune.slider(0)
    s.setValue(s.value() + 10)
    win.update_plots()
    assert len(_q_lines(win)) == 2


def test_hover_reports_q(win):
    from matplotlib.backend_bases import MouseEvent
    from matchnet.rf import gamma_from_z
    win.smith_canvas.draw()
    g = gamma_from_z(25 + 50j, win.z0.value())          # Q = 2
    x, y = win.smith_ax.transData.transform((g.real, g.imag))
    ev = MouseEvent("motion_notify_event", win.smith_canvas, x, y)
    win.smith_canvas.callbacks.process("motion_notify_event", ev)
    assert "Q = 2" in win.statusBar().currentMessage()
