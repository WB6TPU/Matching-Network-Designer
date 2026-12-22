"""Screenshots of the wideband / transmission-line topologies."""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from PySide6.QtWidgets import QApplication  # noqa: E402

from matchnet.gui import MainWindow  # noqa: E402

out = sys.argv[1] if len(sys.argv) > 1 else "."
app = QApplication(sys.argv)
w = MainWindow()
w.resize(1400, 980)
w.show()


def topo(key):
    w.topology.setCurrentIndex(w.topology.findData(key))


def shot(name, tab=0):
    w.plot_tabs.setCurrentIndex(tab)
    for _ in range(4):
        app.processEvents()
    w.update_plots()
    for c in (w.smith_canvas, w.sch_canvas, w.resp_canvas):
        c.draw()
    app.processEvents()
    w.grab().save(os.path.join(out, name))


topo("Stub")
w.recompute()
shot("w1_stub.png")
topo("QWT")
w.n_sections.setValue(3)
w.taper.setCurrentText("Chebyshev")
w.cheb_bw.setValue(80)
w.recompute()
shot("w2_qwt3.png")
w.band_box.setChecked(True)
w.f_lo.setValue(70)
w.f_hi.setValue(130)
w.goal.setCurrentIndex(w.goal.findData("worst_rl"))
w.run_optimiser()
shot("w3_qwt3_opt_resp.png", 1)
shot("w4_qwt3_opt_smith.png", 0)
topo("Multi-L")
w.n_sections.setValue(3)
w.recompute()
w.run_optimiser()
shot("w5_multiL_opt_resp.png", 1)
print("ok")
