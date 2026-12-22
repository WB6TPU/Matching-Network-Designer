"""Render the main window off-screen to PNGs (used for visual checks)."""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)

from PySide6.QtWidgets import QApplication  # noqa: E402

from matchnet.gui import MainWindow  # noqa: E402

out = sys.argv[1] if len(sys.argv) > 1 else "."
app = QApplication(sys.argv)
w = MainWindow()
w.resize(1400, 920)
w.show()


def shot(name):
    w.recompute()
    for _ in range(5):
        app.processEvents()
    for c in (w.smith_canvas, w.sch_canvas, w.resp_canvas):
        c.draw()
    app.processEvents()
    w.grab().save(os.path.join(out, name))


shot("01_L_ideal.png")

# simulate dragging ZL with the mouse, then detune one element with its slider
from matplotlib.backend_bases import MouseEvent  # noqa: E402
from matchnet.rf import gamma_from_z  # noqa: E402
w.smith_canvas.draw()


def px(z):
    g = gamma_from_z(z, 50)
    return w.smith_ax.transData.transform((g.real, g.imag))


(x0, y0), (x1, y1) = px(w.zl), px(20 - 35j)
for name, x, y in (("button_press_event", x0, y0), ("motion_notify_event", x1, y1),
                   ("button_release_event", x1, y1)):
    w.smith_canvas.callbacks.process(name, MouseEvent(name, w.smith_canvas, x, y, button=1))
w.tune.slider(1).setValue(int(w.tune.slider(1).maximum() * 0.8))
for _ in range(3):
    app.processEvents()
for c in (w.smith_canvas, w.sch_canvas):
    c.draw()
w.grab().save(os.path.join(out, "09_drag_tune.png"))
w.rl.setValue(10.0)
w.xl.setValue(-15.0)

# realistic parts: E12 inductors Q=40, E24 capacitors Q=300
w.l_series.setCurrentText("E12")
w.c_series.setCurrentText("E24")
w.q_l.setValue(40)
w.q_c.setValue(300)
w.topology.setCurrentIndex(1)
shot("02_Pi_realised.png")
w.plot_tabs.setCurrentIndex(1)
shot("03_Pi_response.png")

# band optimisation of the same Pi network, 80-120 MHz
w.band_box.setChecked(True)
w.f_lo.setValue(80)
w.f_hi.setValue(120)
w.run_optimiser()
w.plot_tabs.setCurrentIndex(0)
shot2 = lambda n: (app.processEvents(), [c.draw() for c in (w.smith_canvas, w.sch_canvas, w.resp_canvas)],
                   app.processEvents(), w.grab().save(os.path.join(out, n)))
shot2("06_opt_smith.png")
w.plot_tabs.setCurrentIndex(1)
shot2("07_opt_response.png")
w.band_box.setChecked(False)

# measured antenna load
w.plot_tabs.setCurrentIndex(0)
w.topology.setCurrentIndex(0)
w.load_s1p(os.path.join(ROOT, "examples", "short_monopole.s1p"))
w.freq.setValue(100)
shot("04_s1p_smith.png")
w.plot_tabs.setCurrentIndex(1)
shot("05_s1p_response.png")
w.band_box.setChecked(True)
w.f_lo.setValue(95)
w.f_hi.setValue(105)
w.goal.setCurrentIndex(2)
w.topology.setCurrentIndex(1)
w.recompute()
w.run_optimiser()
shot2("08_s1p_opt_response.png")
print("ok")
