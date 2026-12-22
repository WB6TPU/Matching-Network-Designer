"""Screenshot of the start/stop response sweep (v0.9.7): 10 MHz – 1 GHz, log axis."""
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
w._redraw_timer.stop()
w.recompute()
w.plot_tabs.setCurrentIndex(1)
w.sweep_mode.setCurrentIndex(1)
w.f_start.setText("10")
w.f_stop.setText("1G")
w._sweep_range_edited()
w.log_f.setChecked(True)
w.marker_at_f0()
w.add_level_markers()
for _ in range(5):
    app.processEvents()
out = sys.argv[1] if len(sys.argv) > 1 else "screenshot_sweep.png"
w.plot_tabs.widget(1).grab().save(out)
