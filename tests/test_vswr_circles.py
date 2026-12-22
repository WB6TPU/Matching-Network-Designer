"""User-defined VSWR circles on the Smith chart."""
import os

import numpy as np
import pytest

from matchnet.rf import z_from_gamma
from matchnet.smith import VSWR_COLOR, parse_vswr_list, vswr_circle


@pytest.mark.parametrize("zs", [None, 50, 25 + 10j, 75 - 30j, 5 + 0j])
@pytest.mark.parametrize("s", [1.2, 2.0, 5.0])
def test_circle_has_constant_vswr(zs, s):
    g = vswr_circle(s, 50.0, zs)
    assert np.all(np.abs(g) < 1)
    z = z_from_gamma(g, 50.0)
    ref = 50.0 if zs is None else complex(zs)
    gp = np.abs((z - np.conj(ref)) / (z + ref))
    assert np.allclose(gp, (s - 1) / (s + 1))


def test_zs_equal_z0_is_centred():
    assert np.allclose(vswr_circle(2, 50, 50), vswr_circle(2, 50, None))
    assert np.allclose(np.abs(vswr_circle(3, 50, None)), 0.5)


def test_bad_values():
    with pytest.raises(ValueError):
        vswr_circle(1.0)
    with pytest.raises(ValueError):
        vswr_circle(2, 50, -5 + 1j)
    assert parse_vswr_list("1.5, 2 3") == [1.5, 2, 3]
    assert parse_vswr_list("") == []
    assert parse_vswr_list("1") is None and parse_vswr_list("0.5") is None
    assert parse_vswr_list("2, x") is None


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


def _circles(w):
    return [ln for ln in w.smith_ax.lines if ln.get_color() == VSWR_COLOR]


def test_gui_circles_toggle_values_and_reference(win):
    assert not _circles(win) and not win.vswr_circles.isEnabled()
    win.show_vswr.setChecked(True)
    assert win.vswr_circles.isEnabled() and win.vswr_ref.isEnabled()
    assert len(_circles(win)) == 1
    win.vswr_circles.setText("1.5, 3")
    assert len(_circles(win)) == 2
    assert {"VSWR 1.5", "VSWR 3"} <= {t.get_text() for t in win.smith_ax.texts}
    win.vswr_circles.setText("0.9")                     # invalid: flagged, circles kept
    assert "b91c1c" in win.vswr_circles.styleSheet() and len(_circles(win)) == 2
    win.vswr_circles.setText("2")
    # complex ZS: the ZS* circle is off-centre, the Z0 circle centred
    win.rs.setValue(25)
    win.xs.setValue(10)
    win._redraw_timer.stop()
    win.recompute()
    win.update_plots()
    c = _circles(win)[0]
    centre = np.mean(c.get_xdata()) + 1j * np.mean(c.get_ydata())
    assert abs(centre) > 0.05
    win.vswr_ref.setCurrentIndex(1)
    c = _circles(win)[0]
    assert abs(np.mean(c.get_xdata()) + 1j * np.mean(c.get_ydata())) < 1e-3
    win.show_vswr.setChecked(False)
    assert not _circles(win)


def test_marker_vswr_lies_on_matching_circle(win):
    """A marker at RL = 9.54 dB (VSWR 2) sits on the VSWR-2 circle about ZS*."""
    from matchnet.markers import readout
    win.rs.setValue(30)
    win.xs.setValue(-12)
    win._redraw_timer.stop()
    win.recompute()
    net = win.selected()
    from matchnet.markers import level_crossings
    rl2 = -20 * np.log10(1 / 3)
    f = level_crossings(net, "RL", rl2, win._sweep_freqs())[0]
    assert readout(net, f)["vswr"] == pytest.approx(2, abs=1e-6)
    from matchnet.rf import gamma_from_z
    g = gamma_from_z(complex(net.zin(np.array([f]))[0]), win.z0.value())
    circle = vswr_circle(2, win.z0.value(), win.zs)
    assert np.min(np.abs(circle - g)) < 0.02


def test_hover_shows_vswr_vs_zs_when_different(win):
    assert win._vswr_vs_zs(50 + 0j) == ""                 # ZS = Z0 by default
    win.rs.setValue(25)
    win._redraw_timer.stop()
    win.recompute()
    assert win._vswr_vs_zs(25 + 0j).endswith("1.000")
