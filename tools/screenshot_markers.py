"""Screenshots of plot markers (v0.9.2) on a band-optimised manual network."""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from PySide6.QtWidgets import QApplication  # noqa: E402

from matchnet.gui import MainWindow  # noqa: E402
from matchnet.manual import Part  # noqa: E402

app = QApplication([])
w = MainWindow()
w.resize(1920, 1010)
w.show()
app.processEvents()
w.manual.set_parts([Part("shunt_c", 60e-12), Part("series_l", 40e-9),
                    Part("line", zc=35, theta_deg=30), Part("shunt_short", zc=50, theta_deg=60)],
                   emit=False)
w.topology.setCurrentIndex(w.topology.findData("Manual"))
w._redraw_timer.stop()
w.recompute()
w.band_box.setChecked(True)
w.f_lo.setValue(85)
w.f_hi.setValue(115)
w.run_optimiser()
w.show_q.setChecked(True)
w.q_arcs.setText("1")
w.plot_tabs.setCurrentIndex(1)
w.marker_at_f0()
w.level_trace.setCurrentText("RL")
w.level_db.setText("20")
w.add_level_markers()
w.marker_edits[4].setText("150")
w._markers_changed()
for _ in range(5):
    app.processEvents()
out = sys.argv[1] if len(sys.argv) > 1 else "screenshot_markers.png"
w.grab().save(out)
w.plot_tabs.setCurrentIndex(0)
for _ in range(5):
    app.processEvents()
w.grab().save(out.replace(".png", "_smith.png"))
print(w.marker_msg.text(), [e.text() for e in w.marker_edits])
