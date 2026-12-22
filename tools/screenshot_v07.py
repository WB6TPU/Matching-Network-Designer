"""Screenshots: line models, discontinuities, layout tab."""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from PySide6.QtWidgets import QApplication  # noqa: E402

from matchnet.gui import MainWindow  # noqa: E402

out = sys.argv[1] if len(sys.argv) > 1 else "."
app = QApplication(sys.argv)
w = MainWindow()
w.resize(1400, 1000)
w.show()


def settle():
    import time
    time.sleep(0.12)
    for _ in range(5):
        app.processEvents()


def shot(name, tab=0):
    w.plot_tabs.setCurrentIndex(tab)
    settle()
    w.update_plots()
    for c in (w.smith_canvas, w.sch_canvas, w.resp_canvas, w.layout_canvas):
        c.draw()
    app.processEvents()
    w.grab().save(os.path.join(out, name))


w.freq_unit.setCurrentText("GHz")
w.freq.setValue(2.4)
w.line_model.setCurrentIndex(w.line_model.findData("microstrip"))
settle()
w.sub_preset.setCurrentText("Rogers RO4003C 0.508 mm")
w.stub_type.setCurrentIndex(w.stub_type.findData("short"))
w.topology.setCurrentIndex(w.topology.findData("Double stub"))
w.disc_mode.setCurrentIndex(w.disc_mode.findData("compensate"))
w.recompute()
shot("x1_layout_double_stub.png", 2)
# discontinuity effect on the response: model vs compensate
w.disc_mode.setCurrentIndex(w.disc_mode.findData("model"))
w.recompute()
w.span.setCurrentText("1.5")
shot("x2_disc_model_response.png", 1)
# taper layout
w.disc_mode.setCurrentIndex(w.disc_mode.findData("compensate"))
w.xl.setValue(0.0)
w.topology.setCurrentIndex(w.topology.findData("Taper"))
w.recompute()
shot("x3_layout_taper.png", 2)
# coax QWT details
w.xl.setValue(-15.0)
w.line_model.setCurrentIndex(w.line_model.findData("coax"))
w.topology.setCurrentIndex(w.topology.findData("QWT"))
w.recompute()
shot("x4_coax_qwt.png", 0)
print("ok")
