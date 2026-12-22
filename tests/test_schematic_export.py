"""Saving the schematic as an image (v0.9.8)."""
import os

import pytest

from matchnet.networks import design
from matchnet.schematic import IMAGE_FORMATS, export_schematic, image_filter

NET = design("Pi", 50, 10 - 15j, 100e6, 3.0)[0]
MAGIC = {"png": b"\x89PNG", "svg": b"<?xml", "pdf": b"%PDF", "eps": b"%!PS",
         "jpg": b"\xff\xd8", "tif": (b"II*\x00", b"MM\x00*")}


@pytest.mark.parametrize("ext", [e for _, e in IMAGE_FORMATS])
def test_every_format_written(tmp_path, ext):
    p = tmp_path / f"s.{ext}"
    export_schematic(NET, str(p))
    head = p.read_bytes()[:8]
    magic = MAGIC[ext]
    assert any(head.startswith(m) for m in (magic if isinstance(magic, tuple) else (magic,)))


@pytest.mark.parametrize("topo", ["L", "T", "Multi-L", "Double stub", "Series stub", "QWT", "Taper"])
def test_full_labels_and_sensible_size(tmp_path, topo):
    net = design(topo, 50, 10 - 15j, 100e6, 3.0 if topo == "T" else None)[0]
    fig = export_schematic(net, str(tmp_path / "s.svg"))
    assert fig.axes[0].label_level == "full"
    w, h = fig.get_size_inches()
    assert 3 <= w <= 30 and 1.2 <= h <= 6


def test_independent_of_screen_pane(tmp_path):
    """The export is the same whatever the pane size (it never uses designators only)."""
    from matplotlib.figure import Figure
    from matchnet.schematic import draw_schematic
    tiny = Figure(figsize=(5, 1.0)).add_subplot(111)
    draw_schematic(tiny, design("Multi-L", 50, 10 - 15j, 100e6, n_sections=4)[0])
    assert tiny.label_level != "full"
    fig = export_schematic(design("Multi-L", 50, 10 - 15j, 100e6, n_sections=4)[0],
                           str(tmp_path / "s.png"))
    assert fig.axes[0].label_level == "full"


def test_nodes_option(tmp_path):
    with_n = export_schematic(NET, str(tmp_path / "a.svg"), show_nodes=True).axes[0].node_labels
    without = export_schematic(NET, str(tmp_path / "b.svg"), show_nodes=False).axes[0].node_labels
    assert "Zin" in with_n and without == []


def test_png_resolution(tmp_path):
    from PIL import Image
    p = tmp_path / "s.png"
    fig = export_schematic(NET, str(p), dpi=300)
    w_px = Image.open(p).size[0]
    assert w_px > 0.8 * fig.get_size_inches()[0] * 300


def test_image_filter_lists_formats():
    f = image_filter()
    for _, ext in IMAGE_FORMATS:
        assert f"*.{ext}" in f


# ------------------------------------------------------------------ GUI
@pytest.fixture
def win():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    from matchnet.gui import MainWindow
    app = QApplication.instance() or QApplication([])
    w = MainWindow()
    w.resize(1400, 900)
    w.show()
    for _ in range(3):
        app.processEvents()
    yield w
    w.close()


def test_gui_save_button_and_dialog(win, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog
    target = str(tmp_path / "net")                          # no extension: taken from the filter
    monkeypatch.setattr(QFileDialog, "getSaveFileName",
                        lambda *a, **k: (target, "SVG vector (*.svg)"))
    win.save_sch_btn.click()
    assert os.path.exists(target + ".svg")
    assert "Schematic saved" in win.statusBar().currentMessage()


def test_gui_save_with_path_and_menu_action(win, tmp_path):
    p = str(tmp_path / "x.pdf")
    assert win.save_schematic(p) and open(p, "rb").read(4) == b"%PDF"
    names = [a.text() for a in win.menuBar().actions()[0].menu().actions()]
    assert "Save schematic image…" in names


def test_gui_copy_to_clipboard(win):
    from PySide6.QtWidgets import QApplication
    win.copy_schematic()
    img = QApplication.clipboard().image()
    assert not img.isNull() and img.width() > 500


def test_gui_no_selection(win, monkeypatch):
    from PySide6.QtWidgets import QMessageBox
    shown = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: shown.append(a))
    win.solutions = []
    win.solution_table.setRowCount(0)
    assert win.save_schematic("/tmp/never.png") is False and shown
