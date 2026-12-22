"""Render Manual mode with an S-parameter block and an ideal transformer
(README screenshot):  python tools/screenshot_xfmr_sparam.py [out.png]"""
import math
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)

from PySide6.QtWidgets import QApplication  # noqa: E402

from matchnet.gui import MainWindow  # noqa: E402
from matchnet.manual import Part  # noqa: E402


def main(out):
    app = QApplication.instance() or QApplication([])
    w = MainWindow()
    w.resize(1600, 950)
    w.show()
    for _ in range(3):
        app.processEvents()
    ex = os.path.join(ROOT, "examples", "lpf_150mhz.s2p")
    w.manual.set_parts([Part("sparam", path=ex), Part("transformer", math.sqrt(5)),
                        Part("series_l", 15 / (2 * math.pi * 100e6))], emit=False)
    w.topology.setCurrentIndex(w.topology.findData("Manual"))
    w._redraw_timer.stop()
    w.recompute()
    w.plot_tabs.setCurrentIndex(0)
    w.update_plots()
    for _ in range(3):
        app.processEvents()
    w.grab().save(out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "screenshot_xfmr_sparam.png"))
