"""Screenshot of VSWR circles (v0.9.4): complex ZS, circles about ZS*, markers at VSWR 2."""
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
w.rs.setValue(100)
w.xs.setValue(40)
w._redraw_timer.stop()
w.recompute()
w.plot_tabs.setCurrentIndex(1)
w.level_trace.setCurrentText("RL")
w.level_db.setText("9.542")              # VSWR 2
w.add_level_markers()
w.plot_tabs.setCurrentIndex(0)
w.show_vswr.setChecked(True)
w.vswr_circles.setText("1.5, 2, 3")
for _ in range(5):
    app.processEvents()
out = sys.argv[1] if len(sys.argv) > 1 else "screenshot_vswr.png"
w.plot_tabs.widget(0).grab().save(out)
