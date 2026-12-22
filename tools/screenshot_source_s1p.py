"""Screenshot of a measured source (v0.9.5): ZS(f) from examples/pa_output_zs.s1p."""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

from PySide6.QtWidgets import QApplication  # noqa: E402

from matchnet.gui import MainWindow  # noqa: E402

app = QApplication([])
w = MainWindow()
w.resize(1920, 1010)
w.show()
app.processEvents()
w.z0.setValue(20)
w.load_source_s1p(os.path.join(HERE, "..", "examples", "pa_output_zs.s1p"))
w.topology.setCurrentIndex(w.topology.findData("Pi"))
w._redraw_timer.stop()
w.recompute()
w.band_box.setChecked(True)
w.f_lo.setValue(85)
w.f_hi.setValue(115)
w.run_optimiser()
for _ in range(5):
    app.processEvents()
out = sys.argv[1] if len(sys.argv) > 1 else "screenshot_source_s1p.png"
w.grab().save(out)
w.plot_tabs.setCurrentIndex(1)
for _ in range(5):
    app.processEvents()
w.plot_tabs.widget(1).grab().save(out.replace(".png", "_response.png"))
print(w.opt_status.text())
