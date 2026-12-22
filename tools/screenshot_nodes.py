"""Screenshot of node labels on the schematic (v0.9.3), T network as in the user's example."""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from PySide6.QtWidgets import QApplication  # noqa: E402

from matchnet.gui import MainWindow  # noqa: E402

app = QApplication([])
w = MainWindow()
w.resize(1300, 1000)
w.show()
app.processEvents()
w.topology.setCurrentIndex(w.topology.findData("T"))
w._redraw_timer.stop()
w.recompute()
for _ in range(5):
    app.processEvents()
out = sys.argv[1] if len(sys.argv) > 1 else "screenshot_nodes.png"
w.plot_tabs.widget(0).grab().save(out)
