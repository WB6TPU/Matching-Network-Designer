"""Screenshots of the Monte Carlo tab (v0.10.0): Pi network, E24 parts, Qu 50, ±5 %."""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from PySide6.QtWidgets import QApplication  # noqa: E402

from matchnet.gui import MainWindow  # noqa: E402

app = QApplication([])
w = MainWindow()
w.resize(1920, 1010)
w.show()
app.processEvents()
w.topology.setCurrentIndex(w.topology.findData("Pi"))
w.q_l.setValue(50)
w.q_c.setValue(50)
w.l_series.setCurrentText("E24")
w.c_series.setCurrentText("E24")
w._redraw_timer.stop()
w.recompute()
w.band_box.setChecked(True)
w.f_lo.setValue(95)
w.f_hi.setValue(105)
w.plot_tabs.setCurrentIndex(4)
app.processEvents()
mc = w.mc_panel
mc.seed.setText("7")
mc.rl_spec.setText("12")
mc.run_blocking(1000)
out = sys.argv[1] if len(sys.argv) > 1 else "screenshot_montecarlo.png"
for idx, suffix in ((0, ""), (2, "_cloud"), (3, "_sensitivity")):
    mc.display.setCurrentIndex(idx)
    mc.text_tabs.setCurrentIndex(1 if idx == 3 else 0)
    for _ in range(5):
        app.processEvents()
    w.grab().save(out.replace(".png", f"{suffix}.png"))
print(mc.stats_box.toPlainText().splitlines()[-1])
