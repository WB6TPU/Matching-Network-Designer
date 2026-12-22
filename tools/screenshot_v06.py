"""Screenshots: microstrip lines, double stub, Klopfenstein taper, node drag."""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from matplotlib.backend_bases import MouseEvent  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from matchnet.gui import MainWindow  # noqa: E402
from matchnet.rf import gamma_from_z  # noqa: E402

out = sys.argv[1] if len(sys.argv) > 1 else "."
app = QApplication(sys.argv)
w = MainWindow()
w.resize(1400, 1000)
w.show()


def topo(key):
    w.topology.setCurrentIndex(w.topology.findData(key))
    w.recompute()


def shot(name, tab=0):
    w.plot_tabs.setCurrentIndex(tab)
    for _ in range(4):
        app.processEvents()
    w.update_plots()
    for c in (w.smith_canvas, w.sch_canvas, w.resp_canvas):
        c.draw()
    app.processEvents()
    w.grab().save(os.path.join(out, name))


# 2.4 GHz double stub on RO4003C microstrip
w.freq.setValue(2.4)
w.freq_unit.setCurrentText("GHz")
w.line_model.setCurrentIndex(w.line_model.findData("microstrip"))
w.sub_preset.setCurrentText("Rogers RO4003C 0.508 mm")
w.stub_type.setCurrentIndex(w.stub_type.findData("open"))
topo("Double stub")
w.details.verticalScrollBar().setValue(0)
shot("v1_double_stub_microstrip.png")

# Klopfenstein taper, real 10 Ω load, FR-4, response
w.xl.setValue(0.0)
w.sub_preset.setCurrentText("FR-4 1.6 mm")
topo("Taper")
w.span.setCurrentText("3")
shot("v2_taper_response.png", 1)
shot("v3_taper_smith.png", 0)

# node drag on a Pi network: shift-drag node N2
w.line_model.setCurrentIndex(0)
w.freq_unit.setCurrentText("MHz")
w.freq.setValue(100)
w.xl.setValue(-15.0)
topo("Pi")
import time  # noqa: E402
time.sleep(0.15)               # let the debounced recompute from the inputs above fire first
for _ in range(5):
    app.processEvents()
w.smith_canvas.draw()
net = w.selected()
n2 = net.intermediate_impedances()[2]


def px(z):
    g = gamma_from_z(z, 50)
    return w.smith_ax.transData.transform((g.real, g.imag))


(x0, y0), (x1, y1) = px(n2), px(n2 + 25j)
for name, x, y in (("button_press_event", x0, y0), ("motion_notify_event", (x0 + x1) / 2, (y0 + y1) / 2),
                   ("motion_notify_event", x1, y1), ("button_release_event", x1, y1)):
    w.smith_canvas.callbacks.process(name, MouseEvent(name, w.smith_canvas, x, y, button=1, key="shift"))
shot("v4_node_drag.png")
print("ok")
