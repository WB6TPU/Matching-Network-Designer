"""PySide6 main window for the matching-network designer."""
from __future__ import annotations

import math
import os
import sys
from dataclasses import replace
from typing import List, Optional

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QAction, QColor, QImage, QKeySequence, QCursor
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QComboBox, QSpinBox,
                               QMenu,
                               QLineEdit,
                               QDoubleSpinBox, QFileDialog, QFormLayout, QGridLayout,
                               QGroupBox, QHBoxLayout, QHeaderView, QLabel, QMainWindow,
                               QMessageBox, QPushButton, QScrollArea, QSplitter, QStackedWidget,
                               QTableWidget, QTableWidgetItem, QTabWidget, QTextEdit,
                               QVBoxLayout, QWidget)

from . import __version__
from .networks import MatchingError, MatchNetwork, attach_substrate, design, min_q
from .microstrip import Substrate
from .lines import CPW, MODEL_LABELS, PRESETS as LINE_PRESETS, Coax, Stripline
from .manual import MANUAL, ManualError, build_manual, parts_from_network
from .manual_panel import ManualPanel
from .mc_panel import MonteCarloPanel
from .markers import (LEVEL_TRACES, MARKER_COLORS, MAX_MARKERS, TRACE_PANEL, MarkerError,
                      free_slots, freq_text, level_crossings, parse_marker_spec, readout,
                      resolve_markers)
from .layout import LayoutError, build_layout, draw_layout, export_gerber_set, to_dxf
from .optimizer import GOALS, BandSpec, band_metrics, negligible_elements, optimise_band
from .parts import SERIES_NAMES, realise
from .rf import eng, fmt_z, gamma_from_z, return_loss_db, vswr, z_from_gamma
from .schematic import draw_schematic, export_schematic, image_filter
from .smith import SmithChart, parse_q_list, parse_vswr_list
from .touchstone import LoadModel, TouchstoneError, read_s1p, write_s1p
from .tuning import TunePanel

SRC_COLOR = "#d64545"
LOAD_COLOR = "#2563eb"
TARGET_COLOR = "#16a34a"
PATH_COLORS = ["#f59e0b", "#8b5cf6", "#0d9488", "#db2777"]

FREQ_UNITS = {"Hz": 1.0, "kHz": 1e3, "MHz": 1e6, "GHz": 1e9}
DIST_TOPOS = ("Stub", "QWT", "Series stub", "Double stub", "Taper")


def _spin(value: float, lo: float, hi: float, decimals: int = 3, suffix: str = "",
          step: float = 1.0, width: int = 100) -> QDoubleSpinBox:
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(decimals)
    s.setSingleStep(step)
    s.setValue(value)
    s.setKeyboardTracking(False)
    if suffix:
        s.setSuffix(suffix)
    s.setMinimumWidth(width)
    return s


def _q_spin(value: float) -> QDoubleSpinBox:
    s = _spin(value, 0, 1e5, decimals=0, step=10, width=80)
    s.setSpecialValueText("∞ (lossless)")
    return s


# Standard tolerance of each E series, shown in the Components combos (v0.10.5)
SERIES_TOL = {"E6": "20%", "E12": "10%", "E24": "5%", "E48": "2%", "E96": "1%",
              "E192": "0.5%"}


def series_label(name: str) -> str:
    """Combo text for a series: "E24 (5%)"; "Exact" is unchanged."""
    return f"{name} ({SERIES_TOL[name]})" if name in SERIES_TOL else name


class SeriesCombo(QComboBox):
    """E-series chooser.  The items read "E24 (5%)" but currentText() and
    setCurrentText() use the bare series name ("E24"), which is what the
    realisation code, the optimiser and saved settings expect."""

    def __init__(self, default: str = "Exact", parent=None):
        super().__init__(parent)
        for name in SERIES_NAMES:
            self.addItem(series_label(name), name)
        self.setCurrentText(default)

    def currentText(self) -> str:  # noqa: N802 (Qt name)
        name = self.currentData()
        return name if name is not None else super().currentText()

    def setCurrentText(self, text: str) -> None:  # noqa: N802 (Qt name)
        i = self.findData(text)
        if i < 0:
            i = self.findText(text)          # also accepts the displayed "E24 (5%)"
        if i >= 0:
            self.setCurrentIndex(i)


def _series_combo(default: str) -> QComboBox:
    return SeriesCombo(default)


def _rl_text(g: float) -> str:
    """Return loss for display; a perfect match reads '> 99 dB', not 240 dB."""
    rl = float(return_loss_db(g))
    return "> 99 dB" if rl > 99 else f"{rl:.1f} dB"


def _q_txt(n: MatchNetwork) -> str:
    """Q column text; meaningless for all-line networks."""
    if n.q is None or n.response_type == "Distributed":
        return "—"
    return f"{n.q:.3g}"


def _rx_row(r: QDoubleSpinBox, x: QDoubleSpinBox) -> QWidget:
    w = QWidget()
    h = QHBoxLayout(w)
    h.setContentsMargins(0, 0, 0, 0)
    h.addWidget(QLabel("R"))
    h.addWidget(r, 1)
    h.addWidget(QLabel("  jX"))
    h.addWidget(x, 1)
    return w


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"Matching Network Designer {__version__}")
        self.resize(1400, 900)
        self.solutions: List[MatchNetwork] = []
        self.load_model: Optional[LoadModel] = None
        self.source_model: Optional[LoadModel] = None
        self.optimised = False
        self._untuned: dict = {}          # row -> network before tuning
        self._manual_undo = None          # manual parts before the last optimisation
        self._drag: Optional[str] = None  # 'ZS', 'ZS*' or 'ZL' while dragging
        self._redraw_timer = QTimer(self, singleShot=True, interval=60)
        self._redraw_timer.timeout.connect(self.recompute)

        self._build_controls()
        self._build_plots()
        self._build_menu()

        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(self.controls)
        self.tune = TunePanel()
        self.tune.valuesChanged.connect(self._on_tune)
        self.tune.resetRequested.connect(self._on_tune_reset)
        tune_box = QGroupBox("Tuning")
        QVBoxLayout(tune_box).addWidget(self.tune)
        tune_box.layout().setContentsMargins(2, 2, 2, 2)
        right = QSplitter(Qt.Vertical)
        right.addWidget(self.plot_tabs)
        right.addWidget(tune_box)
        right.setStretchFactor(0, 1)
        right.setSizes([760, 150])
        self._tune_timer = QTimer(self, singleShot=True, interval=25)
        self._tune_timer.timeout.connect(self.update_plots)
        splitter.addWidget(right)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([470, 930])
        self.setCentralWidget(splitter)
        self.statusBar().showMessage("Hover over the Smith chart to read impedances.")
        self.recompute()

    # ------------------------------------------------------------------ UI
    def _build_controls(self) -> None:
        inputs = QWidget()
        lay = QVBoxLayout(inputs)
        lay.setContentsMargins(4, 4, 4, 4)

        ref = QGroupBox("Reference && frequency")
        f = QFormLayout(ref)
        self.z0 = _spin(50.0, 0.001, 1e6, suffix=" Ω")
        freq_row = QHBoxLayout()
        self.freq = _spin(100.0, 1e-6, 1e9, decimals=4)
        self.freq_unit = QComboBox()
        self.freq_unit.addItems(FREQ_UNITS.keys())
        self.freq_unit.setCurrentText("MHz")
        freq_row.addWidget(self.freq, 1)
        freq_row.addWidget(self.freq_unit)
        f.addRow("Z₀ (chart reference)", self.z0)
        f.addRow("Design frequency f₀", freq_row)
        lay.addWidget(ref)

        src = QGroupBox("Source impedance ZS")
        sf = QVBoxLayout(src)
        self.source_mode = QComboBox()
        self.source_mode.addItem("Fixed impedance", "fixed")
        self.source_mode.addItem("Measured (Touchstone .s1p)", "s1p")
        sf.addWidget(self.source_mode)
        self.rs = _spin(50.0, 0.001, 1e7, suffix=" Ω")
        self.xs = _spin(0.0, -1e7, 1e7, suffix=" Ω")
        sf.addWidget(_rx_row(self.rs, self.xs))
        src_file_row = QHBoxLayout()
        self.src_open_btn = QPushButton("Open .s1p…")
        self.src_open_btn.setToolTip("Measured source impedance, e.g. a PA output or an antenna")
        self.src_open_btn.clicked.connect(self.open_source_s1p)
        self.src_file_label = QLabel("No file loaded")
        self.src_file_label.setStyleSheet("color: #52606d;")
        self.src_file_label.setWordWrap(True)
        src_file_row.addWidget(self.src_open_btn)
        src_file_row.addWidget(self.src_file_label, 1)
        sf.addLayout(src_file_row)
        lay.addWidget(src)

        load = QGroupBox("Load impedance ZL")
        lf = QVBoxLayout(load)
        self.load_mode = QComboBox()
        self.load_mode.addItem("Fixed impedance", "fixed")
        self.load_mode.addItem("Measured (Touchstone .s1p)", "s1p")
        lf.addWidget(self.load_mode)
        self.rl = _spin(10.0, 0.001, 1e7, suffix=" Ω")
        self.xl = _spin(-15.0, -1e7, 1e7, suffix=" Ω")
        lf.addWidget(_rx_row(self.rl, self.xl))
        file_row = QHBoxLayout()
        self.open_btn = QPushButton("Open .s1p…")
        self.open_btn.clicked.connect(self.open_s1p)
        self.file_label = QLabel("No file loaded")
        self.file_label.setStyleSheet("color: #52606d;")
        self.file_label.setWordWrap(True)
        file_row.addWidget(self.open_btn)
        file_row.addWidget(self.file_label, 1)
        lf.addLayout(file_row)
        lay.addWidget(load)

        net = QGroupBox("Matching network")
        nf = QFormLayout(net)
        self.topology = QComboBox()
        self.topology.addItem("L  (2 elements)", "L")
        self.topology.addItem("Pi  (shunt – series – shunt)", "Pi")
        self.topology.addItem("T  (series – shunt – series)", "T")
        self.topology.addItem("Multi-section L  (wideband lumped)", "Multi-L")
        self.topology.addItem("Single stub  (line + shunt stub)", "Stub")
        self.topology.addItem("Quarter-wave transformer  (N × λ/4)", "QWT")
        self.topology.addItem("Series stub  (line + series stub)", "Series stub")
        self.topology.addItem("Double stub  (stub – line – stub)", "Double stub")
        self.topology.addItem("Klopfenstein taper", "Taper")
        self.topology.addItem("Manual  (build your own)", MANUAL)
        q_row = QHBoxLayout()
        self.q = _spin(3.0, 0.0, 1000.0, decimals=3, step=0.25)
        self.auto_q = QCheckBox("Use minimum")
        q_row.addWidget(self.q, 1)
        q_row.addWidget(self.auto_q)
        self.qmin_label = QLabel("")
        self.qmin_label.setStyleSheet("color: #52606d;")
        nf.addRow("Topology", self.topology)
        nf.addRow("Loaded Q", q_row)
        nf.addRow("", self.qmin_label)

        # options for the wideband / distributed topologies
        self.n_sections = QSpinBox()
        self.n_sections.setRange(1, 6)
        self.n_sections.setValue(2)
        self.orientation = QComboBox()
        self.orientation.addItem("Both", "both")
        self.orientation.addItem("Low-pass", "Low-pass")
        self.orientation.addItem("High-pass", "High-pass")
        self.taper = QComboBox()
        self.taper.addItems(["Binomial", "Chebyshev"])
        self.cheb_bw = _spin(50.0, 1.0, 190.0, decimals=0, suffix=" %", step=5, width=80)
        self.zc_line = _spin(50.0, 1.0, 1000.0, decimals=1, suffix=" Ω", width=80)
        self.stub_type = QComboBox()
        self.stub_type.addItem("Open and short", "both")
        self.stub_type.addItem("Open", "open")
        self.stub_type.addItem("Short", "short")
        self.zc_stub = _spin(50.0, 1.0, 1000.0, decimals=1, suffix=" Ω", width=80)
        self.vf = _spin(1.0, 0.05, 1.0, decimals=3, step=0.01, width=80)
        self.vf.setToolTip("Velocity factor, used only to show physical line lengths")
        self.spacing = _spin(45.0, 1.0, 179.0, decimals=1, suffix=" °", step=5, width=80)
        self.d0 = _spin(0.0, 0.0, 179.0, decimals=1, suffix=" °", step=5, width=80)
        self.d0.setToolTip("Line between the load and the first stub (moves the load out of a forbidden region)")
        self.n_seg = QSpinBox()
        self.n_seg.setRange(4, 200)
        self.n_seg.setValue(24)
        self.taper_rl = _spin(25.0, 3.0, 60.0, decimals=1, suffix=" dB", width=80)
        self.f_low_ratio = _spin(0.6, 0.05, 1.0, decimals=2, step=0.05, width=80)
        self.f_low_ratio.setPrefix("× f₀  ")
        stubs = ("Stub", "Series stub", "Double stub")
        self._opt_rows = {
            "n_sections": ("Sections", self.n_sections, ("Multi-L", "QWT")),
            "orientation": ("Orientation", self.orientation, ("Multi-L",)),
            "taper": ("Taper", self.taper, ("QWT",)),
            "cheb_bw": ("Chebyshev bandwidth", self.cheb_bw, ("QWT",)),
            "zc_line": ("Line Zc", self.zc_line, DIST_TOPOS),
            "stub_type": ("Stub termination", self.stub_type, stubs),
            "zc_stub": ("Stub Zc", self.zc_stub, stubs),
            "spacing": ("Stub spacing", self.spacing, ("Double stub",)),
            "d0": ("Load-side line", self.d0, ("Double stub",)),
            "n_seg": ("Taper segments", self.n_seg, ("Taper",)),
            "taper_rl": ("Passband ripple RL", self.taper_rl, ("Taper",)),
            "f_low": ("Passband starts at", self.f_low_ratio, ("Taper",)),
            "vf": ("Velocity factor", self.vf, DIST_TOPOS + (MANUAL,)),
        }
        for label, w, _ in self._opt_rows.values():
            nf.addRow(label, w)
        self._net_form = nf
        self._q_row_widget = q_row
        lay.addWidget(net)

        tl = QGroupBox("Transmission lines")
        tf = QFormLayout(tl)
        self.line_model = QComboBox()
        for key, label in MODEL_LABELS.items():
            self.line_model.addItem(label, key)
        self.sub_preset = QComboBox()
        d = LINE_PRESETS["microstrip"]["FR-4 1.6 mm"]
        self.sub_er = _spin(d.er, 1.0, 100.0, decimals=3, step=0.1, width=80)
        self.sub_h = _spin(d.h * 1e3, 0.01, 50.0, decimals=3, suffix=" mm", step=0.1, width=80)
        self.sub_D = _spin(3.5, 0.1, 100.0, decimals=3, suffix=" mm", step=0.1, width=80)
        self.sub_s = _spin(0.2, 0.005, 20.0, decimals=3, suffix=" mm", step=0.05, width=80)
        self.sub_t = _spin(d.t * 1e6, 0.0, 500.0, decimals=1, suffix=" µm", step=5, width=80)
        self.sub_tand = _spin(d.tand, 0.0, 1.0, decimals=5, step=0.001, width=80)
        self.sub_sigma = _spin(d.sigma / 1e6, 0.0, 100.0, decimals=2, suffix=" MS/m", width=80)
        self.sub_rough = _spin(0.0, 0.0, 50.0, decimals=2, suffix=" µm", step=0.5, width=80)
        self.disc_mode = QComboBox()
        self.disc_mode.addItem("Off", "off")
        self.disc_mode.addItem("Model (uncompensated layout)", "model")
        self.disc_mode.addItem("Model + compensate lengths", "compensate")
        self.disc_mode.setToolTip("Microstrip T-junctions (Hammerstad) and width steps (Gupta)")
        tf.addRow("Line model", self.line_model)
        # (label, widget, models where shown)
        self._sub_rows = [("Preset", self.sub_preset, ("microstrip", "stripline", "cpw", "coax")),
                          ("εr", self.sub_er, ("microstrip", "stripline", "cpw", "coax")),
                          ("Height h", self.sub_h, ("microstrip", "stripline", "cpw")),
                          ("Outer diameter D", self.sub_D, ("coax",)),
                          ("Slot width s", self.sub_s, ("cpw",)),
                          ("Conductor t", self.sub_t, ("microstrip", "stripline", "cpw")),
                          ("tan δ", self.sub_tand, ("microstrip", "stripline", "cpw", "coax")),
                          ("Conductivity", self.sub_sigma, ("microstrip", "stripline", "cpw", "coax")),
                          ("Roughness (RMS)", self.sub_rough, ("microstrip",)),
                          ("Discontinuities", self.disc_mode, ("microstrip",))]
        for label, w, _ in self._sub_rows:
            tf.addRow(label, w)
        self._fill_presets()
        calc = QPushButton("Line calculator…")
        calc.clicked.connect(self.open_calculator)
        tf.addRow("", calc)
        self._calc_btn = calc
        self._tl_form = tf
        self.tl_box = tl
        lay.addWidget(tl)

        comp = QGroupBox("Components (realisation)")
        g = QGridLayout(comp)
        g.addWidget(QLabel("Values"), 0, 1)
        g.addWidget(QLabel("Unloaded Q"), 0, 2)
        self.l_series = _series_combo("Exact")
        self.c_series = _series_combo("Exact")
        self.q_l = _q_spin(0)
        self.q_c = _q_spin(0)
        g.addWidget(QLabel("Inductors"), 1, 0)
        g.addWidget(self.l_series, 1, 1)
        g.addWidget(self.q_l, 1, 2)
        g.addWidget(QLabel("Capacitors"), 2, 0)
        g.addWidget(self.c_series, 2, 1)
        g.addWidget(self.q_c, 2, 2)
        self.optimise = QCheckBox("Optimise standard values (try neighbours, max power to load)")
        self.optimise.setChecked(True)
        g.addWidget(self.optimise, 3, 0, 1, 3)
        self.compensate = QCheckBox("Compensate values for ESR (exact match at f₀)")
        self.compensate.setToolTip(
            "Re-solve the L and C values with the parts' ESR (from Unloaded Q) so that Zin = ZS* "
            "again at f₀.\nUses the smallest change from the ideal values, so the loaded Q is kept. "
            "Restores return loss; total loss changes little\n(it can rise slightly: with lossy "
            "parts a perfect input match is not quite maximum power to the load).")
        self.compensate.toggled.connect(self.schedule)
        g.addWidget(self.compensate, 4, 0, 1, 3)
        lay.addWidget(comp)

        band = QGroupBox("Band optimisation")
        band.setCheckable(True)
        band.setChecked(False)
        self.band_box = band
        bl = QGridLayout(band)
        self.f_lo = _spin(90.0, 1e-6, 1e9, decimals=4, width=80)
        self.f_hi = _spin(110.0, 1e-6, 1e9, decimals=4, width=80)
        self.band_unit = QLabel("MHz")
        bl.addWidget(QLabel("Band"), 0, 0)
        bl.addWidget(self.f_lo, 0, 1)
        bl.addWidget(QLabel("–"), 0, 2)
        bl.addWidget(self.f_hi, 0, 3)
        bl.addWidget(self.band_unit, 0, 4)
        self.goal = QComboBox()
        for k, v in GOALS.items():
            self.goal.addItem(v, k)
        bl.addWidget(QLabel("Goal"), 1, 0)
        bl.addWidget(self.goal, 1, 1, 1, 4)
        self.zc_min = _spin(10.0, 1.0, 1000.0, decimals=1, width=70)
        self.zc_max = _spin(150.0, 1.0, 1000.0, decimals=1, width=70)
        self.zc_min.setToolTip("Realisable characteristic-impedance range for lines and stubs")
        self.zc_max.setToolTip(self.zc_min.toolTip())
        bl.addWidget(QLabel("Line Zc"), 4, 0)
        bl.addWidget(self.zc_min, 4, 1)
        bl.addWidget(QLabel("–"), 4, 2)
        bl.addWidget(self.zc_max, 4, 3)
        bl.addWidget(QLabel("Ω"), 4, 4)
        self.opt_btn = QPushButton("Run optimiser")
        self.opt_btn.clicked.connect(self.run_optimiser)
        self.reset_btn = QPushButton("Back to f₀ designs")
        self.reset_btn.clicked.connect(self._reset_clicked)
        bl.addWidget(self.opt_btn, 2, 0, 1, 3)
        bl.addWidget(self.reset_btn, 2, 3, 1, 2)
        self.opt_status = QLabel("Tunes all part values for the best performance across the band, "
                                 "including component Q, standard values and a measured load.")
        self.opt_status.setWordWrap(True)
        self.opt_status.setStyleSheet("color: #52606d;")
        bl.addWidget(self.opt_status, 3, 0, 1, 5)
        lay.addWidget(band)
        lay.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidget(inputs)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        self.solution_table = QTableWidget(0, 5)
        self.solution_table.setHorizontalHeaderLabels(
            ["Solution", "Type", "Components (source → load)", "Q", "Loss @f₀"])
        self.solution_table.verticalHeader().setVisible(False)
        self.solution_table.setWordWrap(False)
        self.solution_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.solution_table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.solution_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        hdr = self.solution_table.horizontalHeader()
        for col in (0, 1, 3, 4):
            hdr.setSectionResizeMode(col, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.Stretch)
        self.solution_table.itemSelectionChanged.connect(self._on_selection)
        sol_box = QGroupBox("Solutions")
        sv = QVBoxLayout(sol_box)
        sv.addWidget(self.solution_table)
        self.to_manual_btn = QPushButton("Edit in Manual mode ▸")
        self.to_manual_btn.setToolTip("Copy the selected solution (as built) into the manual "
                                      "parts editor to experiment with it")
        self.to_manual_btn.clicked.connect(self.copy_to_manual)
        mrow = QHBoxLayout()
        mrow.addStretch(1)
        mrow.addWidget(self.to_manual_btn)
        sv.addLayout(mrow)

        # Manual mode: the parts editor replaces the solutions list
        self.manual = ManualPanel()
        self.manual.partsChanged.connect(self.schedule)
        man_box = QGroupBox("Manual network  (source ↑ … load ↓)")
        QVBoxLayout(man_box).addWidget(self.manual)
        man_box.layout().setContentsMargins(2, 2, 2, 2)
        self.bottom_stack = QStackedWidget()
        self.bottom_stack.addWidget(sol_box)
        self.bottom_stack.addWidget(man_box)

        # details of the selected network: shown in the "Info" tab (see _build_plots)
        self.details = QTextEdit(readOnly=True)

        left = QSplitter(Qt.Vertical)
        left.addWidget(scroll)
        left.addWidget(self.bottom_stack)
        left.setStretchFactor(0, 3)
        left.setStretchFactor(1, 1)
        left.setSizes([710, 185])
        self.controls = left
        self._left_split = left

        for w in (self.z0, self.freq, self.rs, self.xs, self.rl, self.xl, self.q,
                  self.q_l, self.q_c):
            w.valueChanged.connect(self.schedule)
        for c in (self.freq_unit, self.topology, self.load_mode, self.source_mode, self.l_series,
                  self.c_series):
            c.currentIndexChanged.connect(self.schedule)
        self.auto_q.toggled.connect(self.schedule)
        self.optimise.toggled.connect(self.schedule)
        self.n_sections.valueChanged.connect(self.schedule)
        for w in (self.cheb_bw, self.zc_line, self.zc_stub):
            w.valueChanged.connect(self.schedule)
        for c in (self.orientation, self.taper, self.stub_type):
            c.currentIndexChanged.connect(self.schedule)
        self.vf.valueChanged.connect(lambda *_: self.update_plots())
        for w in (self.spacing, self.d0, self.taper_rl, self.f_low_ratio):
            w.valueChanged.connect(self.schedule)
        self.n_seg.valueChanged.connect(self.schedule)
        self.line_model.currentIndexChanged.connect(self._model_changed)
        self.sub_preset.currentIndexChanged.connect(self._apply_preset)
        for w in (self.sub_er, self.sub_h, self.sub_D, self.sub_s, self.sub_t, self.sub_tand,
                  self.sub_sigma, self.sub_rough):
            w.valueChanged.connect(self._sub_edited)
        self.disc_mode.currentIndexChanged.connect(self.schedule)
        for w in (self.f_lo, self.f_hi):
            w.valueChanged.connect(self._band_changed)
        self.goal.currentIndexChanged.connect(self._band_changed)
        self.band_box.toggled.connect(self._band_changed)
        self.band_box.toggled.connect(self._show_band_controls)
        self._show_band_controls(self.band_box.isChecked())
        self.freq_unit.currentIndexChanged.connect(self._sync_band_unit)

    def _build_plots(self) -> None:
        self.plot_tabs = QTabWidget()

        # Smith chart + schematic
        smith_page = QWidget()
        sl = QVBoxLayout(smith_page)
        opts = QHBoxLayout()
        self.show_adm = QCheckBox("Admittance grid")
        self.show_all = QCheckBox("Show all solutions")
        self.show_sweep = QCheckBox("Zin sweep")
        self.show_sweep.setChecked(True)
        self.sweep_range = QComboBox()
        for txt, data in (("±10 %", 0.1), ("±20 %", 0.2), ("±50 %", 0.5), ("response sweep", "resp")):
            self.sweep_range.addItem(txt, data)
        self.sweep_range.setCurrentIndex(1)
        self.sweep_range.setToolTip("Frequency range of the Zin curve; 'response sweep' uses the "
                                    "Frequency response tab's start and stop")
        self.sweep_range.currentIndexChanged.connect(self._replot)
        self.show_sweep.toggled.connect(self.sweep_range.setEnabled)
        self.show_ideal = QCheckBox("Ideal path")
        self.show_ideal.setChecked(True)
        for cb in (self.show_adm, self.show_all, self.show_sweep, self.show_ideal):
            cb.toggled.connect(self._replot)
            opts.addWidget(cb)
            if cb is self.show_sweep:
                opts.addWidget(self.sweep_range)
        self.show_nodes = QCheckBox("Nodes")
        self.show_nodes.setChecked(True)
        self.show_nodes.setToolTip("Mark the Smith-chart nodes (N1…, Zin) on the schematic: each is "
                                   "the impedance looking toward the load at that point")
        self.show_nodes.toggled.connect(self._redraw_schematic)
        opts.addWidget(self.show_nodes)
        opts.addStretch(1)
        self.save_sch_btn = QPushButton("Save schematic…")
        self.save_sch_btn.setToolTip("Save the schematic as PNG, SVG, PDF, EPS, JPEG or TIFF "
                                     "(also: right-click the schematic, or File menu)")
        self.save_sch_btn.clicked.connect(self.save_schematic)
        opts.addWidget(self.save_sch_btn)
        sl.addLayout(opts)
        # second row: chart overlays
        opts = QHBoxLayout()
        opts.addWidget(QLabel("Overlays:"))
        self.show_q = QCheckBox("Constant-Q arcs")
        self.show_q.setToolTip("Contours of |X|/R = Q. Nodes inside the lens between an arc "
                               "pair have a lower Q (wider bandwidth).")
        self.q_arcs = QLineEdit("2")
        self.q_arcs.setFixedWidth(90)
        self.q_arcs.setPlaceholderText("e.g. 1, 3, 10")
        self.q_arcs.setToolTip("One or more Q values, separated by commas or spaces")
        self.q_arcs.setEnabled(False)
        self.show_q.toggled.connect(self.q_arcs.setEnabled)
        self.show_q.toggled.connect(self._replot)
        self.q_arcs.textChanged.connect(self._q_arcs_changed)
        opts.addWidget(self.show_q)
        opts.addWidget(QLabel("Q ="))
        opts.addWidget(self.q_arcs)
        opts.addSpacing(18)
        self.show_vswr = QCheckBox("VSWR circles")
        self.show_vswr.setToolTip("Contours of constant VSWR. Inside a circle the VSWR is lower.")
        self.vswr_circles = QLineEdit("2")
        self.vswr_circles.setFixedWidth(90)
        self.vswr_circles.setPlaceholderText("e.g. 1.5, 2")
        self.vswr_circles.setToolTip("One or more VSWR values (> 1), separated by commas or spaces")
        self.vswr_ref = QComboBox()
        self.vswr_ref.addItem("about ZS* (match)", "zs")
        self.vswr_ref.addItem("about Z₀ (centre)", "z0")
        self.vswr_ref.setToolTip(
            "About ZS*: mismatch circles for the power-wave Γ = (Zin − ZS*)/(Zin + ZS), the VSWR "
            "the response plots and markers report.\nAbout Z₀: the usual circles about the chart "
            "centre. The two are the same when ZS = Z₀.")
        for w in (self.vswr_circles, self.vswr_ref):
            w.setEnabled(False)
            self.show_vswr.toggled.connect(w.setEnabled)
        self.show_vswr.toggled.connect(self._replot)
        self.vswr_circles.textChanged.connect(self._vswr_circles_changed)
        self.vswr_ref.currentIndexChanged.connect(lambda _i: self._vswr_circles_changed(
            self.vswr_circles.text()))
        opts.addWidget(self.show_vswr)
        opts.addWidget(QLabel("VSWR ="))
        opts.addWidget(self.vswr_circles)
        opts.addWidget(self.vswr_ref)
        opts.addStretch(1)
        sl.addLayout(opts)

        vsplit = QSplitter(Qt.Vertical)
        self.smith_fig = Figure(figsize=(6, 6), tight_layout=True)
        self.smith_canvas = FigureCanvas(self.smith_fig)
        self.smith_ax = self.smith_fig.add_subplot(111)
        self.smith = SmithChart(self.smith_ax)
        self.smith_canvas.mpl_connect("motion_notify_event", self._on_hover)
        self.smith_canvas.mpl_connect("button_press_event", self._on_press)
        self.smith_canvas.mpl_connect("button_release_event", self._on_release)
        chart_box = QWidget()
        cl = QVBoxLayout(chart_box)
        cl.setContentsMargins(0, 0, 0, 0)
        self.smith_toolbar = NavigationToolbar2QT(self.smith_canvas, self)
        cl.addWidget(self.smith_toolbar)
        hint = QLabel("Drag ZS, ZS* or ZL to move them, or drag a node (N1…, Zin) to change the "
                      "element feeding it (hold Shift to prefer nodes). Sliders below tune parts.")
        hint.setStyleSheet("color: #7b8794;")
        cl.addWidget(hint)
        cl.addWidget(self.smith_canvas, 1)
        vsplit.addWidget(chart_box)

        self.sch_fig = Figure(figsize=(6, 1.9), tight_layout=True)
        self.sch_canvas = FigureCanvas(self.sch_fig)
        self.sch_ax = self.sch_fig.add_subplot(111)
        # Labels are fitted to the pane size, so redraw when the pane is resized
        # (window maximised, splitter dragged, Tuning panel growing / shrinking).
        self._sch_resize_timer = QTimer(self, singleShot=True, interval=80)
        self._sch_resize_timer.timeout.connect(self._redraw_schematic)
        self.sch_canvas.mpl_connect("resize_event", lambda _e: self._sch_resize_timer.start())
        self.sch_canvas.setContextMenuPolicy(Qt.CustomContextMenu)
        self.sch_canvas.customContextMenuRequested.connect(self._schematic_menu)
        vsplit.addWidget(self.sch_canvas)
        vsplit.setSizes([540, 290])
        sl.addWidget(vsplit, 1)
        self.plot_tabs.addTab(smith_page, "Smith chart")

        # Frequency response
        resp_page = QWidget()
        rl = QVBoxLayout(resp_page)
        ropts = QHBoxLayout()
        ropts.addWidget(QLabel("Sweep:"))
        self.sweep_mode = QComboBox()
        self.sweep_mode.addItem("Span × f₀", "span")
        self.sweep_mode.addItem("Start / stop", "range")
        self.sweep_mode.setToolTip("Span: f₀/span … f₀·span.  Start / stop: your own frequencies.")
        self.sweep_mode.currentIndexChanged.connect(self._sweep_mode_changed)
        ropts.addWidget(self.sweep_mode)
        self.span = QComboBox()
        self.span.addItems(["1.1", "1.25", "1.5", "2", "3", "5", "10", "20", "50", "100"])
        self.span.setCurrentText("2")
        self.span.setToolTip("Sweep from f₀/span to f₀·span")
        self.span.currentIndexChanged.connect(self._replot)
        ropts.addWidget(self.span)
        self.f_start = QLineEdit()
        self.f_stop = QLineEdit()
        for w, tip in ((self.f_start, "Start frequency"), (self.f_stop, "Stop frequency")):
            w.setFixedWidth(90)
            w.setToolTip(f"{tip}: a bare number is in the plot unit; or e.g. 900k, 145M, 2.4G")
            w.editingFinished.connect(self._sweep_range_edited)
        self.f_start_lbl = QLabel("from")
        self.f_stop_lbl = QLabel("to")
        self.f_unit_lbl = QLabel("MHz")
        self.fit_s1p_btn = QPushButton("All .s1p frequencies")
        self.fit_s1p_btn.setToolTip("Sweep from the lowest to the highest frequency in the "
                                    "measured file(s): the union of the ZS and ZL ranges. The "
                                    "response needs both, so it is blank (shaded) where one "
                                    "file has no data")
        self.fit_s1p_btn.clicked.connect(lambda: self.fit_sweep_to_s1p("union"))
        self.fit_overlap_btn = QPushButton(".s1p frequency overlap")
        self.fit_overlap_btn.setToolTip("Sweep only where the ZS and ZL files both have data "
                                        "(the intersection), so the response is complete "
                                        "across the plot. Needs a measured source and load")
        self.fit_overlap_btn.clicked.connect(lambda: self.fit_sweep_to_s1p("overlap"))
        for w in (self.f_start_lbl, self.f_start, self.f_stop_lbl, self.f_stop, self.f_unit_lbl,
                  self.fit_s1p_btn, self.fit_overlap_btn):
            ropts.addWidget(w)
        self._sweep_rng = None          # (start, stop) in Hz for Start / stop mode
        ropts.addSpacing(12)
        self.log_f = QCheckBox("Log frequency axis")
        self.log_f.toggled.connect(self._replot)
        ropts.addWidget(self.log_f)
        self.sweep_msg = QLabel()
        self.sweep_msg.setStyleSheet("color: #b00020;")
        ropts.addWidget(self.sweep_msg)
        ropts.addStretch(1)
        rl.addLayout(ropts)
        self._sweep_widgets_visible()
        self.resp_fig = Figure(figsize=(6, 5), tight_layout=True)
        self.resp_canvas = FigureCanvas(self.resp_fig)
        self.rl_ax = self.resp_fig.add_subplot(211)
        self.ml_ax = self.resp_fig.add_subplot(212, sharex=self.rl_ax)
        self._resp_traces = []
        self._resp_net = None
        self.resp_canvas.mpl_connect("motion_notify_event", self._on_resp_hover)
        self.resp_canvas.mpl_connect("axes_leave_event",
                                     lambda _e: self.statusBar().clearMessage())
        rl.addWidget(NavigationToolbar2QT(self.resp_canvas, self))
        self._build_marker_rows(rl)
        rl.addWidget(self.resp_canvas, 1)
        self._build_marker_table(rl)
        self.plot_tabs.addTab(resp_page, "Frequency response")

        lay_page = QWidget()
        ll = QVBoxLayout(lay_page)
        lopts = QHBoxLayout()
        lopts.addWidget(QLabel("Feed lines:"))
        self.feed_len = _spin(3.0, 0.0, 100.0, decimals=2, suffix=" mm", step=0.5, width=80)
        lopts.addWidget(self.feed_len)
        lopts.addWidget(QLabel("at Z₀ (chart reference)"))
        b1 = QPushButton("Export DXF…")
        b1.clicked.connect(self.export_dxf)
        b2 = QPushButton("Export Gerber + drill…")
        b2.clicked.connect(self.export_gerber)
        lopts.addStretch(1)
        lopts.addWidget(b1)
        lopts.addWidget(b2)
        ll.addLayout(lopts)
        self.layout_fig = Figure(figsize=(6, 5), tight_layout=True)
        self.layout_canvas = FigureCanvas(self.layout_fig)
        self.layout_ax = self.layout_fig.add_subplot(111)
        ll.addWidget(NavigationToolbar2QT(self.layout_canvas, self))
        ll.addWidget(self.layout_canvas, 1)
        self.layout_msg = QLabel("")
        self.layout_msg.setWordWrap(True)
        self.layout_msg.setStyleSheet("color: #b45309;")
        ll.addWidget(self.layout_msg)
        self.plot_tabs.addTab(lay_page, "Layout")

        info_page = QWidget()
        il = QVBoxLayout(info_page)
        il.setContentsMargins(6, 6, 6, 6)
        self.details.setStyleSheet("QTextEdit { font-size: 10.5pt; }")
        il.addWidget(self.details)
        self.plot_tabs.addTab(info_page, "Info")
        self.mc_panel = MonteCarloPanel(self._mc_context)
        self.plot_tabs.addTab(self.mc_panel, "Monte Carlo")
        self.feed_len.valueChanged.connect(lambda *_: self.update_plots())
        self._smith_dirty = self._resp_dirty = self._layout_dirty = True
        self.plot_tabs.currentChanged.connect(self._on_tab)

    def q_arc_values(self) -> list:
        """Q values for the constant-Q arcs ([] when off or the entry is invalid)."""
        if not self.show_q.isChecked():
            return []
        return parse_q_list(self.q_arcs.text()) or []

    def _q_arcs_changed(self, text: str) -> None:
        ok = parse_q_list(text) is not None
        self.q_arcs.setStyleSheet("" if ok else "QLineEdit { border: 1px solid #b91c1c; }")
        if ok and self.show_q.isChecked():
            if self.plot_tabs.currentIndex() == 0:
                self._draw_smith(self.selected())
            else:
                self._smith_dirty = True

    def vswr_circle_values(self) -> list:
        """VSWR values for the circles ([] when off or the entry is invalid)."""
        if not self.show_vswr.isChecked():
            return []
        return parse_vswr_list(self.vswr_circles.text()) or []

    def _vswr_circles_changed(self, text: str) -> None:
        ok = parse_vswr_list(text) is not None
        self.vswr_circles.setStyleSheet("" if ok else "QLineEdit { border: 1px solid #b91c1c; }")
        if ok and self.show_vswr.isChecked():
            if self.plot_tabs.currentIndex() == 0:
                self._draw_smith(self.selected())
            else:
                self._smith_dirty = True

    def _vswr_vs_zs(self, z: complex) -> str:
        """Hover addition: VSWR against the match ZS* when ZS differs from Z0."""
        zs = complex(self.zs)
        if abs(zs - self.z0.value()) < 1e-9 or not zs.real > 0:
            return ""
        gp = abs((z - zs.conjugate()) / (z + zs))
        return f"   VSWR vs ZS* = {'∞' if gp >= 1 else f'{(1 + gp) / (1 - gp):.3f}'}"

    def _redraw_schematic(self) -> None:
        if self.plot_tabs.currentIndex() == 0:
            draw_schematic(self.sch_ax, self.selected(), self.show_nodes.isChecked())
            self.sch_canvas.draw_idle()

    def _on_tab(self, index: int) -> None:
        if ((index == 1 and self._resp_dirty) or (index == 0 and self._smith_dirty)
                or (index == 2 and self._layout_dirty)):
            self.update_plots()
        elif index == 4:
            self.mc_panel.design_changed()

    def _mc_context(self) -> Optional[dict]:
        """What the Monte Carlo tab analyses: the selected network as built, on the
        response sweep (401 points), with the band-optimisation band and the markers."""
        net = self.selected()
        if net is None:
            return None
        fs, unit = self._freq_scale(self.f0)
        lo, hi = self.sweep_limits()
        log = self.log_f.isChecked()
        freqs = np.geomspace(lo, hi, 401) if log else np.linspace(lo, hi, 401)
        spec = self.band_spec()
        try:
            items = self._resolve_markers(net, self._sweep_freqs(), fs)
        except (MarkerError, ValueError):
            items = []
        markers = [(it["label"], float(it["f"])) for it in items if it.get("f")]
        return dict(net=net, freqs=freqs, unit_scale=fs, unit=unit, log_x=log,
                    band=(spec.f_lo, spec.f_hi) if spec else None, markers=markers,
                    z0=self.z0.value())

    def _build_menu(self) -> None:
        m = self.menuBar().addMenu("&File")

        def act(text, slot, shortcut=None):
            a = QAction(text, self)
            if shortcut:
                a.setShortcut(QKeySequence(shortcut))
            a.triggered.connect(slot)
            m.addAction(a)

        act("Open load Touchstone (.s1p)…", self.open_s1p, "Ctrl+O")
        act("Open source Touchstone (.s1p)…", self.open_source_s1p, "Ctrl+Shift+O")
        m.addSeparator()
        act("Export design report…", self.export_report, "Ctrl+E")
        act("Export network input impedance (.s1p)…", self.export_zin)
        act("Save Smith chart image…", lambda: self._save_fig(self.smith_fig, "smith_chart.png"),
            "Ctrl+S")
        act("Save frequency response image…", lambda: self._save_fig(self.resp_fig, "response.png"))
        act("Save schematic image…", self.save_schematic, "Ctrl+Shift+S")
        m.addSeparator()
        act("Export layout as DXF…", self.export_dxf)
        act("Export layout as Gerber + drill…", self.export_gerber)
        m.addSeparator()
        act("Quit", self.close, QKeySequence.Quit)
        h = self.menuBar().addMenu("&Help")
        a = QAction("About", self)
        a.triggered.connect(self._about)
        h.addAction(a)

    # ------------------------------------------------------------ values
    @property
    def zs(self) -> complex:
        return complex(self.rs.value(), self.xs.value())

    @property
    def zl(self) -> complex:
        return complex(self.rl.value(), self.xl.value())

    @property
    def f0(self) -> float:
        return self.freq.value() * FREQ_UNITS[self.freq_unit.currentText()]

    @property
    def topo(self) -> str:
        return self.topology.currentData()

    @property
    def using_s1p(self) -> bool:
        return self.load_mode.currentData() == "s1p"

    @property
    def using_source_s1p(self) -> bool:
        return self.source_mode.currentData() == "s1p"

    @property
    def source_fn(self):
        """ZS(f) model for the networks, or None for a constant source."""
        return self.source_model if self.using_source_s1p and self.source_model is not None else None

    @property
    def band_active(self) -> bool:
        return self.band_box.isChecked()

    def band_spec(self) -> Optional[BandSpec]:
        if not self.band_active:
            return None
        k = FREQ_UNITS[self.freq_unit.currentText()]
        try:
            return BandSpec(self.f_lo.value() * k, self.f_hi.value() * k,
                            goal=self.goal.currentData())
        except MatchingError:
            return None

    def _show_band_controls(self, on: bool) -> None:
        """Collapse the Band optimisation panel to its checkbox when it is off,
        so the input column fits without scrolling."""
        for w in self.band_box.findChildren(QWidget, options=Qt.FindDirectChildrenOnly):
            w.setVisible(on)
        self.band_box.setFlat(not on)          # no empty frame while collapsed
        self.band_box.setMaximumHeight(16777215 if on else self.band_box.fontMetrics().height() + 10)

    def _sync_band_unit(self, *_):
        self.band_unit.setText(self.freq_unit.currentText())

    def _band_changed(self, *_):
        if self.optimised:
            self.opt_status.setText("Band settings changed — run the optimiser again to update.")
        self._fill_table()
        self.update_plots()

    # -- substrate -------------------------------------------------------
    @property
    def model_key(self) -> str:
        return self.line_model.currentData()

    def substrate(self):
        """The physical line model in use, or None for ideal TEM lines."""
        k = self.model_key
        er, tand, sig = self.sub_er.value(), self.sub_tand.value(), self.sub_sigma.value() * 1e6
        name = self.sub_preset.currentText()
        if k == "microstrip":
            return Substrate(er=er, h=self.sub_h.value() * 1e-3, t=self.sub_t.value() * 1e-6, tand=tand,
                             sigma=sig, rough=self.sub_rough.value() * 1e-6, name=name)
        if k == "stripline":
            return Stripline(er=er, b=self.sub_h.value() * 1e-3, t=self.sub_t.value() * 1e-6, tand=tand,
                             sigma=sig, name=name)
        if k == "cpw":
            return CPW(er=er, h=self.sub_h.value() * 1e-3, s=self.sub_s.value() * 1e-3,
                       t=self.sub_t.value() * 1e-6, tand=tand, sigma=sig, name=name)
        if k == "coax":
            return Coax(er=er, D=self.sub_D.value() * 1e-3, tand=tand, sigma=sig, name=name)
        return None

    @property
    def disc(self) -> Optional[str]:
        m = self.disc_mode.currentData()
        return m if (self.model_key == "microstrip" and m != "off") else None

    def _fill_presets(self) -> None:
        self.sub_preset.blockSignals(True)
        self.sub_preset.clear()
        presets = LINE_PRESETS.get(self.model_key, {})
        self.sub_preset.addItems(list(presets) + ["Custom"])
        self.sub_preset.blockSignals(False)
        if presets:
            self._apply_preset(schedule=False)

    def _model_changed(self, *_):
        self._fill_presets()
        label = {"stripline": "Ground spacing b"}.get(self.model_key, "Height h")
        lbl = self._tl_form.labelForField(self.sub_h)
        if lbl is not None:
            lbl.setText(label)
        self.schedule()

    def _apply_preset(self, *_, schedule: bool = True):
        p = LINE_PRESETS.get(self.model_key, {}).get(self.sub_preset.currentText())
        if p is None:
            return
        vals = [(self.sub_er, p.er), (self.sub_tand, p.tand), (self.sub_sigma, p.sigma / 1e6)]
        if hasattr(p, "h"):
            vals.append((self.sub_h, p.h * 1e3))
        if hasattr(p, "b"):
            vals.append((self.sub_h, p.b * 1e3))
        if hasattr(p, "t"):
            vals.append((self.sub_t, p.t * 1e6))
        if hasattr(p, "rough"):
            vals.append((self.sub_rough, p.rough * 1e6))
        if hasattr(p, "s"):
            vals.append((self.sub_s, p.s * 1e3))
        if hasattr(p, "D"):
            vals.append((self.sub_D, p.D * 1e3))
        for w, v in vals:
            w.blockSignals(True)
            w.setValue(v)
            w.blockSignals(False)
        if schedule:
            self.schedule()

    def _sub_edited(self, *_):
        self.sub_preset.blockSignals(True)
        self.sub_preset.setCurrentText("Custom")
        self.sub_preset.blockSignals(False)
        self.schedule()

    def open_calculator(self) -> None:
        from .calculator import MicrostripCalculator
        sub = self.substrate() or LINE_PRESETS["microstrip"]["FR-4 1.6 mm"]
        dlg = MicrostripCalculator(sub, self.f0, self)
        dlg.show()
        self._calc_dialog = dlg

    def design_opts(self) -> dict:
        return {"n_sections": self.n_sections.value(),
                "spacing": math.radians(self.spacing.value()),
                "d0": math.radians(self.d0.value()),
                "n_seg": self.n_seg.value(),
                "taper_rl": self.taper_rl.value(),
                "f_low_ratio": self.f_low_ratio.value(),
                "orientation": self.orientation.currentData(),
                "taper": self.taper.currentText(),
                "frac_bw": self.cheb_bw.value() / 100.0,
                "zc_line": self.zc_line.value(),
                "zc_stub": self.zc_stub.value(),
                "stub_type": self.stub_type.currentData()}

    def _update_option_rows(self) -> None:
        topo = self.topo
        f = self._net_form
        f.setRowVisible(self._q_row_widget, topo in ("Pi", "T"))
        f.setRowVisible(self.qmin_label, topo in ("L", "Pi", "T"))
        for key, (_, w, topos) in self._opt_rows.items():
            show = topo in topos
            if key == "cheb_bw":
                show = show and self.taper.currentText() == "Chebyshev" and self.n_sections.value() > 1
            if key == "vf":
                show = show and self.substrate() is None
                if topo == MANUAL:
                    show = show and any(not p.is_lumped for p in self.manual.parts())
            f.setRowVisible(w, show)
        manual = topo == MANUAL
        if manual != (self.bottom_stack.currentIndex() == 1):
            self.bottom_stack.setCurrentIndex(1 if manual else 0)
            total = sum(self._left_split.sizes())
            if total > 0:          # give the parts editor room; the solutions list needs less
                bottom = min(320, total - 200) if manual else 185
                self._left_split.setSizes([total - bottom, bottom])
        self.reset_btn.setText("Undo optimisation" if manual else "Back to f₀ designs")
        self.reset_btn.setEnabled(not manual or self._manual_undo is not None)
        self.opt_btn.setText("Optimise part values" if manual else "Run optimiser")
        k = self.model_key
        for _, w, models in self._sub_rows:
            self._tl_form.setRowVisible(w, k in models)
        self._tl_form.setRowVisible(self._calc_btn, k != "ideal")

    def selected(self) -> Optional[MatchNetwork]:
        rows = self.solution_table.selectionModel().selectedRows()
        if rows and rows[0].row() < len(self.solutions):
            return self.solutions[rows[0].row()]
        return None

    # ------------------------------------------------------------ logic
    def schedule(self, *_):
        self._redraw_timer.start()

    def open_s1p(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Open one-port Touchstone file", "",
                                              "Touchstone one-port (*.s1p);;All files (*)")
        if path:
            self.load_s1p(path)

    def load_s1p(self, path: str) -> None:
        try:
            model = read_s1p(path)
        except (OSError, TouchstoneError, ValueError) as exc:
            QMessageBox.critical(self, "Touchstone", f"Could not read {os.path.basename(path)}:\n{exc}")
            return
        self.load_model = model
        self.file_label.setText(f"{model.name}: {len(model.freqs)} pts, "
                                f"{eng(model.f_min, 'Hz')} – {eng(model.f_max, 'Hz')}")
        self.file_label.setToolTip(path)
        if not model.in_range(self.f0):
            # move f0 into the measured band so the user sees something useful
            mid = np.sqrt(model.f_min * model.f_max)
            scale, unit = self._freq_scale(mid)
            self.freq_unit.blockSignals(True)
            self.freq.blockSignals(True)
            self.freq_unit.setCurrentText(unit)
            self.freq.setValue(mid / scale)
            self.freq_unit.blockSignals(False)
            self.freq.blockSignals(False)
        self.load_mode.blockSignals(True)
        self.load_mode.setCurrentIndex(1)
        self.load_mode.blockSignals(False)
        self.recompute()

    def open_source_s1p(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Open source one-port Touchstone file", "",
                                              "Touchstone one-port (*.s1p);;All files (*)")
        if path:
            self.load_source_s1p(path)

    def load_source_s1p(self, path: str) -> None:
        """Measured source impedance ZS(f), read like the load (S11 → Z)."""
        try:
            model = read_s1p(path)
        except (OSError, TouchstoneError, ValueError) as exc:
            QMessageBox.critical(self, "Touchstone", f"Could not read {os.path.basename(path)}:\n{exc}")
            return
        self.source_model = model
        self.src_file_label.setText(f"{model.name}: {len(model.freqs)} pts, "
                                    f"{eng(model.f_min, 'Hz')} – {eng(model.f_max, 'Hz')}")
        self.src_file_label.setToolTip(path)
        lo, hi = model.f_min, model.f_max
        if self.using_s1p and self.load_model is not None:      # f0 must suit both files
            lo, hi = max(lo, self.load_model.f_min), min(hi, self.load_model.f_max)
        if not (lo <= self.f0 <= hi) and lo < hi:
            mid = np.sqrt(lo * hi)
            scale, unit = self._freq_scale(mid)
            self.freq_unit.blockSignals(True)
            self.freq.blockSignals(True)
            self.freq_unit.setCurrentText(unit)
            self.freq.setValue(mid / scale)
            self.freq_unit.blockSignals(False)
            self.freq.blockSignals(False)
        self.source_mode.blockSignals(True)
        self.source_mode.setCurrentIndex(1)
        self.source_mode.blockSignals(False)
        self.recompute()

    def recompute(self, fast: bool = False) -> None:
        topo = self.topo
        has_q = topo in ("Pi", "T")
        self._update_option_rows()
        s1p = self.using_s1p and self.load_model is not None
        self.q.setEnabled(has_q and not self.auto_q.isChecked())
        self.auto_q.setEnabled(has_q)
        self.rl.setEnabled(not self.using_s1p)
        self.xl.setEnabled(not self.using_s1p)
        self.rs.setEnabled(not self.using_source_s1p)
        self.xs.setEnabled(not self.using_source_s1p)
        self._update_fit_button()
        if self._sweep_rng is not None and not self.sweep_msg.text():
            self._set_sweep_range(*self._sweep_rng)     # unit may follow a new f0
        self.open_btn.setEnabled(True)

        prev = self.solution_table.currentRow()
        error = None
        if self.optimised:
            self.opt_status.setText("Inputs changed — showing f₀ designs. Run the optimiser again.")
        self.optimised = False
        self._untuned = {}
        self.solutions = []
        try:
            if self.using_source_s1p:
                m = self.source_model
                if m is None:
                    raise MatchingError("Open a .s1p file to use a measured source.")
                if not m.in_range(self.f0):
                    raise MatchingError(
                        f"f₀ = {eng(self.f0, 'Hz')} is outside the source file's range "
                        f"({eng(m.f_min, 'Hz')} – {eng(m.f_max, 'Hz')}).")
                z = complex(m(self.f0))
                if not z.real > 0:
                    raise MatchingError(f"The measured source has Re(ZS) ≤ 0 at f₀ ({fmt_z(z)}).")
                for w, v in ((self.rs, z.real), (self.xs, z.imag)):
                    w.blockSignals(True)
                    w.setValue(v)
                    w.blockSignals(False)
            if self.using_s1p:
                if self.load_model is None:
                    raise MatchingError("Open a .s1p file to use a measured load.")
                if not self.load_model.in_range(self.f0):
                    raise MatchingError(
                        f"f₀ = {eng(self.f0, 'Hz')} is outside the file's range "
                        f"({eng(self.load_model.f_min, 'Hz')} – {eng(self.load_model.f_max, 'Hz')}).")
                z = complex(self.load_model(self.f0))
                for w, v in ((self.rl, z.real), (self.xl, z.imag)):
                    w.blockSignals(True)
                    w.setValue(v)
                    w.blockSignals(False)
                zl = z
            else:
                zl = self.zl
            q = None
            if has_q:
                qmin = min_q(self.zs, zl, topo)
                self.qmin_label.setText(f"Minimum Q for {topo}: {qmin:.3f}")
                if self.auto_q.isChecked():
                    q = qmin
                    self.q.blockSignals(True)
                    self.q.setValue(qmin)
                    self.q.blockSignals(False)
                else:
                    q = self.q.value()
            elif topo == "L":
                self.qmin_label.setText("Q is fixed by ZS and ZL for an L network.")
            if topo == MANUAL:
                # the user's values are used as entered (no E-series snapping); Q still applies
                self.manual.set_context(self.f0, self.z0.value())
                ideal = [build_manual(self.manual.parts(), self.zs, zl, self.f0)]
                l_ser = c_ser = "Exact"
            else:
                ideal = design(topo, self.zs, zl, self.f0, q, **self.design_opts())
                l_ser, c_ser = self.l_series.currentText(), self.c_series.currentText()
            for n in ideal:
                n.load = self.load_model if s1p else None
                n.source = self.source_fn
            sub = self.substrate()
            comp = self.compensate.isChecked() and topo != MANUAL      # manual: values as entered
            self.solutions = [realise(n, l_ser, c_ser, self.q_l.value(), self.q_c.value(),
                                      self.optimise.isChecked(), compensate=comp)
                              for n in ideal]
            if sub is not None:
                self.solutions = [replace(attach_substrate(n, sub), disc=self.disc) for n in self.solutions]
        except (MatchingError, ManualError) as exc:
            error = str(exc)

        self._fill_table(prev)
        if error:
            self.details.setHtml(f"<p style='color:#b91c1c'><b>Cannot design:</b> {error}</p>")
            self.statusBar().showMessage(f"Cannot design: {error}")
        self._refresh_tune_panel()
        self.update_plots(fast=fast)

    def _fill_table(self, prev: Optional[int] = None) -> None:
        t = self.solution_table
        if prev is None:
            prev = t.currentRow()
        spec = self.band_spec()
        t.setHorizontalHeaderItem(4, QTableWidgetItem("Worst loss (band)" if spec else "Loss @f₀"))
        t.blockSignals(True)
        t.setRowCount(len(self.solutions))
        for i, n in enumerate(self.solutions):
            if spec:
                m = band_metrics(n, spec)
                loss_txt = f"{m['worst_loss_db']:.3f} dB" if m["valid"] else "out of data"
            else:
                loss_txt = f"{float(n.losses_db()['total']):.3f} dB"
            items = [n.label, n.response_type, n.summary(),
                     _q_txt(n), loss_txt]
            for j, txt in enumerate(items):
                it = QTableWidgetItem(txt)
                it.setToolTip(txt)
                t.setItem(i, j, it)
        t.blockSignals(False)
        if self.solutions:
            t.selectRow(min(max(prev, 0), len(self.solutions) - 1))

    def run_optimiser(self) -> None:
        spec = self.band_spec()
        if spec is None:
            QMessageBox.warning(self, "Band optimisation", "Enter a valid band (f_lo < f_hi).")
            return
        s1p = self.using_s1p and self.load_model is not None
        if (self.using_s1p and not s1p) or (self.using_source_s1p and self.source_fn is None):
            QMessageBox.warning(self, "Band optimisation", "Open a .s1p file first.")
            return
        zl0 = complex(self.rl.value(), self.xl.value())
        manual = self.topo == MANUAL
        start = None
        if manual:
            try:
                start = build_manual(self.manual.parts(), self.zs, zl0, self.f0,
                                     load=self.load_model if s1p else None, source=self.source_fn)
            except ManualError as exc:
                self.opt_status.setText(f"<span style='color:#b91c1c'>{exc}</span>")
                return
            if not any(e.lock is False for e in start.elements):
                self.opt_status.setText("<span style='color:#b91c1c'>Tick “Opt” for at least one "
                                        "part to let the optimiser change it.</span>")
                return
        QApplication.setOverrideCursor(QCursor(Qt.WaitCursor))
        self.opt_status.setText("Optimising…")
        QApplication.processEvents()
        try:
            q = self.q.value() if self.topo in ("Pi", "T") else None
            zc_rng = (min(self.zc_min.value(), self.zc_max.value()),
                      max(self.zc_min.value(), self.zc_max.value()))
            res = optimise_band(self.topo, self.zs, zl0, self.f0, spec, q=q,
                                opts=self.design_opts(), zc_range=zc_rng,
                                substrate=self.substrate(), disc=self.disc,
                                load=self.load_model if s1p else None, source=self.source_fn,
                                l_series=self.l_series.currentText(),
                                c_series=self.c_series.currentText(),
                                q_l=self.q_l.value(), q_c=self.q_c.value(), start=start)
        except MatchingError as exc:
            QApplication.restoreOverrideCursor()
            self.opt_status.setText(f"<span style='color:#b91c1c'>{exc}</span>")
            return
        QApplication.restoreOverrideCursor()
        # compare with the best closed-form design (as built) over the same band
        base = [m for m in (band_metrics(n, spec) for n in self.solutions) if m["valid"]]
        best = band_metrics(res[0], spec)
        key, unit, better = {
            "worst_loss": ("min_eff", "worst-case efficiency", True),
            "avg_loss": ("avg_eff", "average efficiency", True),
            "worst_rl": ("worst_rl_db", "worst-case RL", True),
        }[spec.goal]

        def fmt(m):
            return f"{m[key]:.1f} dB" if key == "worst_rl_db" else f"{m[key] * 100:.1f} %"

        if manual:
            self._apply_manual_result(start, res[0], fmt(best),
                                      fmt(base[0]) if base else None)
            return
        msg = f"Done: {len(res)} solution(s). Best {unit}: {fmt(best)}"
        if base:
            b0 = max(base, key=lambda m: m[key])
            msg += f" (f₀ designs: {fmt(b0)})"
        self.opt_status.setText(msg)
        self.solutions = res
        self.optimised = True
        self._untuned = {}
        self._fill_table(0)
        self._refresh_tune_panel()
        self.update_plots()

    # ------------------------------------------------------------ plot markers
    MARKER_LEVEL_DEFAULTS = {"RL": "10", "IL": "1", "ML": "1", "S11": "-10", "S21": "-1"}

    def _build_marker_rows(self, layout) -> None:
        """Two rows above the response plots: M1…M6 entries, and the level-marker helper
        (as in RF Filter Designer)."""
        row = QHBoxLayout()
        row.addWidget(QLabel("Markers:"))
        self.marker_edits: List[QLineEdit] = []
        for k in range(MAX_MARKERS):
            lab = QLabel(f"M{k + 1}")
            lab.setStyleSheet(f"color: {MARKER_COLORS[k]}; font-weight: bold;")
            e = QLineEdit()
            e.setFixedWidth(86)
            e.setToolTip("A frequency (bare number = plot unit, or 145M, 2.4G) or a level: "
                         "RL=10, IL=1, S11=-20:2 (2nd crossing)")
            e.editingFinished.connect(self._markers_changed)
            self.marker_edits.append(e)
            row.addSpacing(4)
            row.addWidget(lab)
            row.addWidget(e)
        row.addStretch(1)
        layout.addLayout(row)

        lvl = QHBoxLayout()
        lvl.addWidget(QLabel("Level markers:"))
        self.level_trace = QComboBox()
        self.level_trace.addItems(LEVEL_TRACES)
        self.level_trace.setToolTip("RL = return loss, IL = total loss, ML = mismatch loss; "
                                    "S11 = −RL, S21 = −IL (dB)")
        self.level_db = QLineEdit(self.MARKER_LEVEL_DEFAULTS["RL"])
        self.level_db.setFixedWidth(60)
        self.level_db.returnPressed.connect(self.add_level_markers)
        self.level_trace.currentTextChanged.connect(
            lambda t: self.level_db.setText(self.MARKER_LEVEL_DEFAULTS.get(t, self.level_db.text())))
        add = QPushButton("Add")
        add.setToolTip("Put a marker on every crossing of this level, in the free slots")
        add.clicked.connect(self.add_level_markers)
        at_f0 = QPushButton("M1 = f₀")
        at_f0.clicked.connect(self.marker_at_f0)
        clear = QPushButton("Clear")
        clear.clicked.connect(self.clear_markers)
        self.marker_msg = QLabel()
        self.marker_msg.setWordWrap(False)
        for w in (self.level_trace, QLabel("at"), self.level_db, QLabel("dB"), add, at_f0, clear):
            lvl.addWidget(w)
        lvl.addSpacing(8)
        lvl.addWidget(self.marker_msg, 1)
        layout.addLayout(lvl)
        self._marker_spec_text = None
        self._marker_items: list = []
        self._marker_error = False
        self.marker_message()

    def _build_marker_table(self, layout) -> None:
        t = QTableWidget(0, 9)
        t.verticalHeader().setVisible(False)
        t.setEditTriggers(QAbstractItemView.NoEditTriggers)
        t.setSelectionMode(QAbstractItemView.NoSelection)
        t.setFocusPolicy(Qt.NoFocus)
        t.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        t.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        t.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        t.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        t.hide()
        layout.addWidget(t)
        self.marker_table = t

    def marker_message(self, text: Optional[str] = None, error: bool = False) -> None:
        if not text:
            _, unit = self._freq_scale(self.f0) if hasattr(self, "freq") else (1e6, "MHz")
            text = f"Boxes take a frequency ({unit}) or a level: RL=10, IL=1:2, S21=-3"
        self._marker_error = error
        self.marker_msg.setText(text)
        self.marker_msg.setStyleSheet(f"color: {'#b00020' if error else ('#1a7f37' if text and not text.startswith('Boxes') else '#7b8794')};")

    def marker_texts(self) -> List[str]:
        return [e.text() for e in self.marker_edits]

    def _markers_changed(self) -> None:
        specs = tuple(t.strip() for t in self.marker_texts())
        if specs == self._marker_spec_text:
            return
        self._marker_spec_text = specs
        self.update_plots()

    def clear_markers(self) -> None:
        for e in self.marker_edits:
            e.clear()
        self.marker_message()
        self._markers_changed()

    def marker_at_f0(self) -> None:
        fs, _ = self._freq_scale(self.f0)
        self.marker_edits[0].setText(freq_text(self.f0, fs))
        self._markers_changed()

    def add_level_markers(self) -> None:
        """Put a marker on every crossing of the chosen level, in the free slots."""
        net = self.selected()
        if net is None:
            self.marker_message("Select a network first.", error=True)
            return
        key = self.level_trace.currentText()
        try:
            level = float(self.level_db.text().replace(",", "."))
        except ValueError:
            self.marker_message("The level must be a number in dB.", error=True)
            return
        hits = level_crossings(net, key, level, self._sweep_freqs())
        if not hits:
            self.marker_message(f"{key} does not cross {level:g} dB within the sweep.", error=True)
            return
        free = free_slots(self.marker_texts())
        if not free:
            self.marker_message("All six markers are in use; clear one first.", error=True)
            return
        added = []
        for n, k in enumerate(free[:len(hits)], 1):
            self.marker_edits[k].setText(f"{key}={level:g}" + (f":{n}" if len(hits) > 1 else ""))
            added.append(f"M{k + 1}")
        times = {1: "once", 2: "twice"}.get(len(hits), f"{len(hits)} times")
        msg = f"Added {', '.join(added)}: {key} crosses {level:g} dB {times}"
        if len(hits) > len(added):
            msg += f"; no free slot for the other {len(hits) - len(added)}"
        self._markers_changed()
        self.marker_message(msg + ".")

    def _resolve_markers(self, net: Optional[MatchNetwork], f: np.ndarray, fs: float) -> list:
        texts = self.marker_texts()
        if net is None or not any(t.strip() for t in texts):
            return []
        _, unit = self._freq_scale(self.f0)
        return [it for it in resolve_markers(texts, net, f, fs, unit) if it is not None]

    def _draw_markers(self, net: Optional[MatchNetwork], f: np.ndarray, fs: float, unit: str) -> None:
        """Marker lines, labels, dots on the curves, level lines and the readout table.
        Called by _draw_response after the curves are drawn."""
        self._marker_spec_text = tuple(t.strip() for t in self.marker_texts())
        self._marker_items = []
        t = self.marker_table
        try:
            items = self._resolve_markers(net, f, fs)
        except MarkerError as exc:
            self.marker_message(str(exc), error=True)
            t.hide()
            return
        if self._marker_error:
            self.marker_message()
        elif self.marker_msg.text().startswith("Boxes"):
            self.marker_message()                      # refresh the unit in the hint
        if not items:
            t.hide()
            return
        self._marker_items = items
        show_diss = net.is_realised and any(e.qu for e in net.elements)
        panels = {"rl": self.rl_ax, "loss": self.ml_ax}
        rows, placed = [], []
        for it in items:
            col, label, fm, spec = it["colour"], it["label"], it["f"], it["spec"]
            if spec["kind"] == "level":
                y = spec["level"] if spec["key"] in ("RL", "IL", "ML") else -spec["level"]
                panels[TRACE_PANEL[spec["key"]]].axhline(y, color=col, ls=":", lw=1.0, zorder=1)
            if fm is None:
                rows.append((it, [label, it["desc"], it["note"]] + [""] * 6))
                continue
            r = readout(net, fm)
            inside = f[0] * (1 - 1e-9) <= fm <= f[-1] * (1 + 1e-9)
            xm = fm / fs
            if inside:
                for ax in (self.rl_ax, self.ml_ax):
                    ax.axvline(xm, color=col, ls=":", lw=1.2, zorder=1)
                ys = {self.rl_ax: [r["rl"]], self.ml_ax: [r["total"], r["mismatch"]]
                      + ([r["dissipative"]] if show_diss else [])}
                for ax, vals in ys.items():
                    for y in vals:
                        if math.isfinite(y):
                            ax.plot(xm, y, "o", ms=6, mfc="white", mec=col, mew=1.6, zorder=8)
                ax0 = self.rl_ax
                xf = ax0.transAxes.inverted().transform(ax0.transData.transform((xm, 0)))[0]
                level_row = 0
                while any(rr == level_row and abs(xf - x0) < 0.045 for x0, rr in placed):
                    level_row += 1
                placed.append((xf, level_row))
                ax0.annotate(label, (xm, 1.0), xycoords=("data", "axes fraction"),
                             xytext=(0, 2 + 14 * level_row), textcoords="offset points",
                             ha="center", va="bottom", annotation_clip=False, fontsize=8,
                             fontweight="bold", color=col, zorder=7,
                             bbox=dict(boxstyle="round,pad=0.15", fc="white", ec=col, lw=0.8))
            rl_txt = f"{r['rl']:.2f}" if r["rl"] < 100 else "> 100"
            vswr_txt = ("∞" if not math.isfinite(r["vswr"]) else
                        f"{r['vswr']:.3f}" if r["vswr"] < 1e4 else f"{r['vswr']:.4g}")
            rows.append((it, [label, it["desc"], freq_text(fm, fs) + ("" if inside else " *"),
                              rl_txt, vswr_txt, f"{r['total']:.3f}", f"{r['mismatch']:.3f}",
                              f"{r['dissipative']:.3f}", fmt_z(r["zin"])]))
        if placed:                                  # room for the label rows under the title
            self.rl_ax.set_title(self.rl_ax.get_title(), fontsize=9, color="#52606d",
                                 pad=6 + 14 * (1 + max(rr for _, rr in placed)))
        t.setHorizontalHeaderLabels(["Marker", "Set by", f"Freq ({unit})", "RL (dB)", "VSWR",
                                     "Loss (dB)", "Mismatch (dB)", "Dissipated (dB)", "Zin (Ω)"])
        t.setRowCount(len(rows))
        for i, (it, vals) in enumerate(rows):
            for j, v in enumerate(vals):
                cell = QTableWidgetItem(v)
                cell.setTextAlignment(Qt.AlignCenter)
                if j == 0:
                    cell.setForeground(QColor(it["colour"]))
                    fnt = cell.font()
                    fnt.setBold(True)
                    cell.setFont(fnt)
                t.setItem(i, j, cell)
        t.resizeRowsToContents()
        h = t.horizontalHeader().height() + sum(t.rowHeight(i) for i in range(len(rows))) + 4
        t.setFixedHeight(h)
        t.show()

    def _smith_markers(self, net: MatchNetwork) -> None:
        """Marker points (Zin at the marker frequency) on the Smith chart."""
        try:
            fs, _ = self._freq_scale(self.f0)
            items = self._resolve_markers(net, self._sweep_freqs(), fs)
        except (MarkerError, ValueError):
            return
        for it in items:
            if it["f"] is None:
                continue
            z = complex(np.asarray(net.zin(np.array([it["f"]])))[0])
            if not np.isfinite(z):
                continue
            g = gamma_from_z(z, self.smith.z0)
            self._add_smith_trace(f"{it['label']} Zin", [it["f"]], [z])
            self.smith_ax.plot(g.real, g.imag, "o", ms=7, mfc="white", mec=it["colour"], mew=1.8,
                               zorder=8)
            self.smith_ax.annotate(it["label"], (g.real, g.imag), xytext=(5, 4),
                                   textcoords="offset points", fontsize=8, fontweight="bold",
                                   color=it["colour"], zorder=9)

    # ------------------------------------------------------------ manual mode
    def copy_to_manual(self) -> None:
        """Load the selected solution (as built) into the manual parts editor."""
        net = self.selected()
        if net is None or self.topo == MANUAL:
            return
        self.manual.set_parts(parts_from_network(net), emit=False)
        self._manual_undo = None
        self.topology.setCurrentIndex(self.topology.findData(MANUAL))
        self._redraw_timer.stop()
        self.recompute()
        self.statusBar().showMessage(f"{net.label} copied to Manual mode.")

    def _apply_manual_result(self, start: MatchNetwork, best: MatchNetwork, best_txt: str,
                             start_txt: Optional[str]) -> None:
        """Write an optimised manual network back into the parts editor."""
        self._manual_undo = self.manual.parts()
        new = parts_from_network(best)
        n = len(best.elements)
        idle = sorted(str(n - i) for i in negligible_elements(best, self.band_spec())
                      if not best.elements[i].lock)          # row numbers, source = 1
        self.manual.set_parts(new, emit=False)
        self.optimised = False
        self._redraw_timer.stop()
        self.recompute()
        msg = f"Optimised: {best_txt}" + (f" (start: {start_txt})" if start_txt else "") + "."
        if idle:
            msg += (f" Part{'s' if len(idle) > 1 else ''} {', '.join(idle)} "
                    f"{'have' if len(idle) > 1 else 'has'} almost no effect (< 0.05 dB) and "
                    f"{'are' if len(idle) > 1 else 'is'} probably not needed.")
        self.opt_status.setText(msg + " Undo restores the previous values.")

    def _reset_clicked(self) -> None:
        if self.topo == MANUAL:
            if self._manual_undo is not None:
                parts, self._manual_undo = self._manual_undo, None
                self.manual.set_parts(parts, emit=False)
                self._redraw_timer.stop()
                self.recompute()
                self.opt_status.setText("Previous part values restored.")
            return
        self.recompute()

    def _sync_manual(self, row: int) -> None:
        """Show tuned / dragged values in the parts editor."""
        if self.topo == MANUAL and 0 <= row < len(self.solutions):
            self.manual.show_values(parts_from_network(self.solutions[row]))

    # ------------------------------------------------------------ tuning
    def _on_selection(self) -> None:
        self._refresh_tune_panel()
        self.update_plots()

    def _refresh_tune_panel(self) -> None:
        row = self.solution_table.currentRow()
        net = self.selected()
        self.tune.set_network(net, self._untuned.get(row), self.l_series.currentText(),
                              self.c_series.currentText())

    def _on_tune(self, values: list) -> None:
        row = self.solution_table.currentRow()
        if self.selected() is None:
            return
        self._apply_tune(row, values)
        self._tune_timer.start()

    def _apply_tune(self, row: int, values: list) -> None:
        """Replace the row's network by a tuned copy with the given tune values."""
        net = self.solutions[row]
        orig = self._untuned.setdefault(row, net)
        changed = any(abs(v / e.component_value(net.f0) - 1) > 1e-9
                      for v, e in zip(values, orig.elements))
        if changed:
            els = [e.with_tune(v) for e, v in zip(orig.elements, values)]
            tuned = replace(orig, elements=els, label=f"{orig.label} (tuned)")
            tuned.band, tuned.notes = orig.band, list(orig.notes)
            self.solutions[row] = tuned
        else:
            self.solutions[row] = orig
            self._untuned.pop(row, None)
        self._update_row(row)
        self._sync_manual(row)

    def _on_tune_reset(self) -> None:
        row = self.solution_table.currentRow()
        if row in self._untuned:
            self.solutions[row] = self._untuned.pop(row)
            self._update_row(row)
            self._sync_manual(row)
            self._refresh_tune_panel()
            self.update_plots()

    def _update_row(self, row: int) -> None:
        n = self.solutions[row]
        spec = self.band_spec()
        if spec:
            m = band_metrics(n, spec)
            loss_txt = f"{m['worst_loss_db']:.3f} dB" if m["valid"] else "out of data"
        else:
            loss_txt = f"{float(n.losses_db()['total']):.3f} dB"
        for j, txt in enumerate([n.label, n.response_type, n.summary(),
                                 _q_txt(n), loss_txt]):
            it = self.solution_table.item(row, j)
            if it is not None:
                it.setText(txt)
                it.setToolTip(txt)

    # ------------------------------------------------------------ drawing
    def _replot(self, *_args) -> None:
        """Slot for option widgets. Qt passes the new state (a bool or an index),
        which must not reach update_plots' ``fast`` flag: True there skips the
        response plot, so Log frequency axis and Sweep span seemed to do nothing."""
        self.update_plots()

    def update_plots(self, fast: bool = False) -> None:
        """Redraw everything; ``fast`` skips the frequency-response plot
        (used while dragging, redrawn on release)."""
        net = self.selected()
        tab = self.plot_tabs.currentIndex()
        if tab == 0:
            self._draw_smith(net)
            draw_schematic(self.sch_ax, net, self.show_nodes.isChecked())
            self.sch_canvas.draw_idle()
            self._smith_dirty = False
        else:
            self._smith_dirty = True
        if tab == 1 and not fast:
            self._draw_response(net)
            self._resp_dirty = False
        else:
            self._resp_dirty = True       # drawn when its tab is shown
        if tab == 2 and not fast:
            self._draw_layout(net)
            self._layout_dirty = False
        else:
            self._layout_dirty = True
        if net is not None:
            self.details.setHtml(self._details_html(net))
        if tab == 4 and not fast:
            self.mc_panel.design_changed()

    # -- layout --------------------------------------------------------------
    def current_layout(self, net: Optional[MatchNetwork] = None):
        """(Layout or None, message)."""
        net = net or self.selected()
        if net is None:
            return None, "Select a solution."
        sub = self.substrate()
        if sub is None:
            return None, ("Choose a physical line model (microstrip or stripline) in the "
                          "Transmission lines panel to generate a layout.")
        try:
            lay = build_layout(net, z_feed=self.z0.value(), feed_len=self.feed_len.value() * 1e-3,
                               disc_mode=self.disc, sub=sub)
        except LayoutError as exc:
            return None, str(exc)
        return lay, "\n".join(lay.warnings)

    def _draw_layout(self, net: Optional[MatchNetwork]) -> None:
        lay, msg = self.current_layout(net)
        draw_layout(self.layout_ax, lay, msg)
        self.layout_msg.setText(msg if lay is not None else "")
        self.layout_canvas.draw_idle()

    def export_dxf(self) -> None:
        lay, msg = self.current_layout()
        if lay is None:
            QMessageBox.warning(self, "Layout export", msg)
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export DXF", "matching_network.dxf", "DXF (*.dxf)")
        if path:
            with open(path, "w", encoding="ascii", errors="replace") as fh:
                fh.write(to_dxf(lay))
            self.statusBar().showMessage(f"Wrote {path}")

    def export_gerber(self) -> None:
        lay, msg = self.current_layout()
        if lay is None:
            QMessageBox.warning(self, "Layout export", msg)
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export Gerber (base name)", "matching_network.gtl",
                                              "Gerber (*.gtl)")
        if path:
            files = export_gerber_set(lay, path)
            self.statusBar().showMessage("Wrote " + ", ".join(os.path.basename(f) for f in files))

    def _draw_smith(self, net: Optional[MatchNetwork]) -> None:
        sc = self.smith
        sc.z0 = self.z0.value()
        sc.show_admittance = self.show_adm.isChecked()
        sc.draw_grid()
        self._smith_traces = []         # (label, freqs Hz, Γ): frequency readout on hover

        qs = self.q_arc_values()
        if qs:
            sc.plot_q_arcs(qs)
        vs = self.vswr_circle_values()
        if vs:
            about_zs = self.vswr_ref.currentData() == "zs"
            try:
                sc.plot_vswr_circles(vs, self.zs if about_zs else None)
            except ValueError:
                pass

        if self.using_s1p and self.load_model is not None:
            sc.plot_locus(self.load_model.z, color=LOAD_COLOR)
            m = self.load_model
            self._add_smith_trace("ZL", m.freqs, m.z)
            for fe, txt in ((m.f_min, "start"), (m.f_max, "stop")):
                g = gamma_from_z(complex(m(fe)), sc.z0)
                self.smith_ax.annotate(eng(fe, "Hz"), (g.real, g.imag), xytext=(4, 4),
                                       textcoords="offset points", fontsize=7, color=LOAD_COLOR)

        if self.source_fn is not None:
            # the target: ZS*(f), which Zin should follow across the band
            m = self.source_model
            sc.plot_locus(np.conj(m.z), color=TARGET_COLOR)
            self._add_smith_trace("ZS*", m.freqs, np.conj(m.z))
            for fe in (m.f_min, m.f_max):
                g = gamma_from_z(complex(np.conj(m(fe))), sc.z0)
                self.smith_ax.annotate(eng(fe, "Hz"), (g.real, g.imag), xytext=(4, -10),
                                       textcoords="offset points", fontsize=7, color=TARGET_COLOR)

        if self.show_all.isChecked():
            for other in self.solutions:
                if other is net:
                    continue
                for seg in other.path():
                    sc.plot_path(seg, color="#cbd2d9", lw=1.2, arrow=False)

        if net is not None:
            if self.show_ideal.isChecked() and net.ideal is not None and net.is_realised:
                for seg in net.ideal.path():
                    sc.plot_path(seg, color="#9aa5b1", lw=1.0, arrow=False)
            if self.show_sweep.isChecked():
                fz = self._smith_sweep_freqs(net)
                zz = net.zin(fz)
                sc.plot_locus(zz, color="#7b8794")
                self._add_smith_trace("Zin", fz, zz)
            spec = self.band_spec()
            if spec is not None:
                fb = np.geomspace(spec.f_lo, spec.f_hi, 101)
                zb = net.zin(fb)
                self._add_smith_trace("Zin", fb, zb)
                gb = gamma_from_z(zb, sc.z0)
                self.smith_ax.plot(gb.real, gb.imag, color="#16a34a", lw=6, alpha=0.3,
                                   solid_capstyle="round", zorder=4)
            for k, seg in enumerate(net.path()):
                sc.plot_path(seg, color=PATH_COLORS[k % len(PATH_COLORS)])
            nodes = net.intermediate_impedances()
            n_el = len(net.elements)
            for k, i in self._labelled_nodes(net):
                movable = not net.elements[i].fixed
                if k < n_el:
                    sc.plot_point(nodes[k], f"N{k}", "#52606d" if movable else "#9aa5b1",
                                  size=6 if movable else 4, offset=(6, -10))
            if n_el:
                sc.plot_point(complex(net.zin()), "Zin", "#111827", marker="x", size=7, offset=(-26, -16))
                self._add_smith_trace("Zin", [self.f0], [complex(net.zin())])
            self._smith_markers(net)

        zl0 = complex(self.rl.value(), self.xl.value())
        sc.plot_point(zl0, "ZL", LOAD_COLOR)
        if abs(self.zs.imag) < 1e-9 * abs(self.zs):
            sc.plot_point(self.zs, "ZS = ZS*", TARGET_COLOR, marker="*", size=13)
        else:
            sc.plot_point(self.zs, "ZS", SRC_COLOR)
            sc.plot_point(self.zs.conjugate(), "ZS*", TARGET_COLOR, marker="*", size=13,
                          offset=(8, -12))
        self.smith_ax.set_title(f"Smith chart  (Z₀ = {sc.z0:g} Ω,  f₀ = {eng(self.f0, 'Hz')})",
                                fontsize=10, color="#323f4b")
        self.smith_canvas.draw_idle()

    def sweep_limits(self) -> tuple:
        """(start, stop) in Hz of the response sweep."""
        if self.sweep_mode.currentData() == "range" and self._sweep_rng is not None:
            return self._sweep_rng
        span = float(self.span.currentText())
        return self.f0 / span, self.f0 * span

    def _sweep_freqs(self) -> np.ndarray:
        """Frequencies of the response plot (also used by level markers, the Smith
        'response sweep' Zin curve and Export Zin).  Wide sweeps get more points."""
        lo, hi = self.sweep_limits()
        n = 801 if hi / lo <= 10 else 1601
        if self.log_f.isChecked():
            return np.geomspace(lo, hi, n)
        return np.linspace(lo, hi, n)

    def _smith_sweep_freqs(self, net: MatchNetwork) -> np.ndarray:
        r = self.sweep_range.currentData()
        if r == "resp":
            return self._sweep_freqs()
        return np.linspace((1 - r) * net.f0, (1 + r) * net.f0, 161)

    def _sweep_widgets_visible(self) -> None:
        rng = self.sweep_mode.currentData() == "range"
        self.span.setVisible(not rng)
        for w in (self.f_start_lbl, self.f_start, self.f_stop_lbl, self.f_stop, self.f_unit_lbl):
            w.setVisible(rng)
        self._update_fit_button()

    def _sweep_mode_changed(self, *_args) -> None:
        if self.sweep_mode.currentData() == "range" and self._sweep_rng is None:
            span = float(self.span.currentText())      # start from the current span
            self._set_sweep_range(self.f0 / span, self.f0 * span)
        self._sweep_widgets_visible()
        self.sweep_msg.clear()
        self.update_plots()

    def _update_fit_button(self) -> None:
        load = self.using_s1p and self.load_model is not None
        src = self.source_fn is not None
        show = self.sweep_mode.currentData() == "range" and (load or src)
        self.fit_s1p_btn.setVisible(show)
        self.fit_overlap_btn.setVisible(show)
        self.fit_overlap_btn.setEnabled(load and src)   # one file: both buttons are the same

    def _set_sweep_range(self, lo: float, hi: float) -> None:
        self._sweep_rng = (float(lo), float(hi))
        fs, unit = self._freq_scale(self.f0)
        self.f_start.setText(freq_text(lo, fs))
        self.f_stop.setText(freq_text(hi, fs))
        self.f_unit_lbl.setText(unit)
        for w in (self.f_start, self.f_stop):
            w.setStyleSheet("")

    def _sweep_range_edited(self) -> None:
        fs, _ = self._freq_scale(self.f0)
        vals = []
        for w in (self.f_start, self.f_stop):
            try:
                spec = parse_marker_spec(w.text(), fs)
                vals.append(spec["f"] if spec["kind"] == "freq" else None)
            except MarkerError:
                vals.append(None)
        bad = [w for w, v in zip((self.f_start, self.f_stop), vals) if v is None]
        msg = ""
        if not bad:
            lo, hi = vals
            if hi <= lo:
                bad, msg = [self.f_stop], "Stop must be above start."
            elif hi / lo > 1e4:
                bad, msg = [self.f_stop], "At most a 10 000 : 1 range."
        else:
            msg = "Enter a frequency, e.g. 50 or 2.4G."
        for w in (self.f_start, self.f_stop):
            w.setStyleSheet("QLineEdit { border: 1px solid #b91c1c; }" if w in bad else "")
        self.sweep_msg.setText(msg)
        if bad:
            return
        if self._sweep_rng != (vals[0], vals[1]):
            self._set_sweep_range(*vals)
            self.update_plots()

    def fit_sweep_to_s1p(self, mode: str = "union") -> None:
        """Sweep exactly over the measured data range.  With source and load both
        measured, ``mode`` chooses "union" (All .s1p frequencies: lowest to highest
        frequency in either file) or "overlap" (.s1p frequency overlap: where both
        files have data).  v0.10.4; v0.10.3 had union only, earlier versions overlap."""
        ranges = []
        if self.using_s1p and self.load_model is not None:
            ranges.append((self.load_model.f_min, self.load_model.f_max))
        if self.source_fn is not None:
            ranges.append((self.source_model.f_min, self.source_model.f_max))
        if not ranges:
            return
        if mode == "overlap":
            lo, hi = max(r[0] for r in ranges), min(r[1] for r in ranges)
            if hi <= lo:
                self.sweep_msg.setText("The ZS and ZL files do not overlap in frequency; "
                                       "sweep range unchanged")
                return
        else:
            lo, hi = min(r[0] for r in ranges), max(r[1] for r in ranges)
        if hi > lo:
            self._set_sweep_range(lo, hi)
            self.sweep_msg.clear()
            self.update_plots()

    def _missing_data_spans(self, f):
        """[(lo, hi, text)] in Hz: parts of the sweep outside a measured file's data,
        where ZS(f) or ZL(f) is undefined and the response is blank."""
        files = []
        if self.using_s1p and self.load_model is not None:
            files.append(("ZL", self.load_model))
        if self.source_fn is not None and self.source_model is not None:
            files.append(("ZS", self.source_model))
        net = getattr(self, "_resp_net", None)          # S-parameter blocks (Manual mode)
        if net is not None:
            for k, (_g, els) in enumerate(net.display_items(), 1):
                if els[0].kind == "sparam":
                    files.append((f"SP{k}", els[0].sblock))
        f_lo, f_hi = float(f[0]), float(f[-1])
        edges = sorted({f_lo, f_hi} | {x for _, m in files for x in (m.f_min, m.f_max)
                                        if f_lo < x < f_hi})
        spans = []
        for a, b in zip(edges[:-1], edges[1:]):
            mid = 0.5 * (a + b)
            missing = [k for k, m in files if not (m.f_min <= mid <= m.f_max)]
            if missing:
                txt = "no " + " or ".join(missing) + " data"
                if spans and spans[-1][2] == txt and spans[-1][1] == a:
                    spans[-1] = (spans[-1][0], b, txt)
                else:
                    spans.append((a, b, txt))
        return spans

    def _shade_missing_data(self, f, fs) -> None:
        for a, b, txt in self._missing_data_spans(f):
            for ax in (self.rl_ax, self.ml_ax):
                ax.axvspan(a / fs, b / fs, color="#9aa5b1", alpha=0.18, lw=0, zorder=0)
            self.rl_ax.text(0.5 * (a + b) / fs, 0.5, txt, transform=self.rl_ax.get_xaxis_transform(),
                            ha="center", va="center", fontsize=8, color="#52606d",
                            clip_on=True)

    def _draw_response(self, net: Optional[MatchNetwork]) -> None:
        self.rl_ax.clear()
        self.ml_ax.clear()
        self._resp_net = net
        f0 = self.f0
        f = self._sweep_freqs()
        fs, unit = self._freq_scale(f0)
        x = f / fs

        if self.show_all.isChecked():
            for n in self.solutions:
                if n is not net:
                    self.rl_ax.plot(x, return_loss_db(np.abs(n.gamma(f))), lw=1.0, alpha=0.5,
                                    label=n.label, gid=f"{n.label} RL")
                    self.ml_ax.plot(x, n.losses_db(f)["total"], lw=1.0, alpha=0.5,
                                    gid=f"{n.label} loss")
        if net is not None:
            self.rl_ax.plot(x, return_loss_db(np.abs(net.gamma(f))), lw=2.2, color="#2563eb",
                            label=f"{net.label} (as built)" if net.is_realised else net.label,
                            gid="RL")
            if net.is_realised and net.ideal is not None:
                self.rl_ax.plot(x, return_loss_db(np.abs(net.ideal.gamma(f))), lw=1.2,
                                color="#2563eb", ls="--", alpha=0.7, label=f"{net.label} (ideal)",
                                gid="RL ideal")
            unc = net.comp["uncompensated"] if net.comp and net.comp["ok"] else None
            if unc is not None:                     # ESR compensation: show the "before"
                self.rl_ax.plot(x, return_loss_db(np.abs(unc.gamma(f))), lw=1.2, color="#7b8794",
                                ls=":", label="before ESR compensation", gid="RL before comp.")
                self.ml_ax.plot(x, unc.losses_db(f)["total"], lw=1.2, color="#7b8794", ls=":",
                                label="Total loss before compensation", gid="Loss before comp.")
            lo = net.losses_db(f)
            self.ml_ax.plot(x, lo["total"], lw=2.2, color="#2563eb", label="Total (transducer) loss",
                            gid="Total loss")
            self.ml_ax.plot(x, lo["mismatch"], lw=1.2, color="#d97706", label="Mismatch loss",
                            gid="Mismatch")
            if net.is_realised and any(e.qu for e in net.elements):
                self.ml_ax.plot(x, lo["dissipative"], lw=1.2, color="#b91c1c", ls="--",
                                label="Dissipated in components", gid="Dissipated")
            self.ml_ax.legend(fontsize=8, loc="upper right")

        spec = self.band_spec()
        for ax in (self.rl_ax, self.ml_ax):
            if spec is not None:
                ax.axvspan(spec.f_lo / fs, spec.f_hi / fs, color="#16a34a", alpha=0.08, lw=0)
            ax.axvline(f0 / fs, color="#7b8794", lw=0.8, ls="--")
            ax.grid(True, alpha=0.3)
            if self.log_f.isChecked():
                ax.set_xscale("log")
                # plain 1-2-5 frequency labels (10, 20, 50 …) instead of 10¹, 10²
                ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
                ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}"))
                ax.xaxis.set_minor_formatter(NullFormatter())
        self.ml_ax.set_xlim(f[0] / fs, f[-1] / fs)        # no margin: never below 0 Hz
        self.rl_ax.axhline(10, color=SRC_COLOR, lw=0.8, ls=":")
        self.rl_ax.set_ylim(0, 40)
        self.rl_ax.invert_yaxis()
        self.rl_ax.set_ylabel("Return loss (dB)")
        self.ml_ax.set_ylabel("Loss (dB)")
        # cap the loss axis: a transmission zero (e.g. a stub becoming a short) would
        # otherwise stretch it to hundreds of dB and flatten everything else
        ys = [ln.get_ydata() for ln in self.ml_ax.get_lines()]
        ys = np.concatenate([np.asarray(y, dtype=float) for y in ys]) if ys else np.array([1.0])
        ys = ys[np.isfinite(ys)]
        top = float(ys.max()) if ys.size else 1.0
        # 0 dB at the top, loss increasing downward (as an S21 plot is read)
        self.ml_ax.set_ylim(min(max(top * 1.05, 0.5), 40.0), 0)
        self.ml_ax.set_xlabel(f"Frequency ({unit})")
        self._shade_missing_data(f, fs)
        self._resp_traces = [(ax, ln.get_gid(), np.asarray(ln.get_xdata(), float),
                              np.asarray(ln.get_ydata(), float), ln.get_color())
                             for ax in (self.rl_ax, self.ml_ax) for ln in ax.get_lines()
                             if ln.get_gid() and len(ln.get_xdata()) > 2]
        self._resp_unit = (fs, unit)
        load_txt = (f"measured load ({self.load_model.name})"
                    if self.using_s1p and self.load_model else "ZL constant over frequency")
        src_txt = (f"measured source ({self.source_model.name})" if self.source_fn is not None
                   else "ZS constant")
        self.rl_ax.set_title(f"{src_txt}; {load_txt}", fontsize=9, color="#52606d")
        if net is not None:
            self.rl_ax.legend(fontsize=8, loc="lower right")
        try:
            self._draw_markers(net, f, fs, unit)
        except Exception as exc:            # markers must never stop the plot
            self.marker_message(f"Marker error: {exc}", error=True)
        self.resp_canvas.draw_idle()

    @staticmethod
    def _freq_scale(f0: float):
        for unit in ("GHz", "MHz", "kHz"):
            if f0 >= FREQ_UNITS[unit]:
                return FREQ_UNITS[unit], unit
        return 1.0, "Hz"

    def _details_html(self, net: MatchNetwork) -> str:
        ideal = net.ideal or net
        rows, lengths, warns = [], [], []
        lam = 299_792_458.0 * self.vf.value() / net.f0
        f0 = net.f0
        for i, ((grp, els), (_, iels)) in enumerate(zip(net.display_items(), ideal.display_items()), 1):
            e, ei = els[0], iels[0]
            if grp:                                    # collapsed tapered line
                th, thi = sum(x.theta for x in els), sum(x.theta for x in iels)
                err = (th / thi - 1) * 100
                rows.append(f"<tr><td>{i}</td><td>{grp} ({len(els)} seg)</td>"
                            f"<td style='color:#0f766e'><b>{els[0].zc:.4g}→{els[-1].zc:.4g} Ω "
                            f"{math.degrees(th):.4g}°</b></td><td>{math.degrees(thi):.4g}°</td>"
                            f"<td>{'0.0' if abs(err) < 0.05 else f'{err:+.1f}'} %</td><td>—</td></tr>")
            else:
                color = ("#0f766e" if e.is_distributed else "#7c3aed" if e.is_special
                         else ("#c2410c" if e.is_inductor else "#1d4ed8"))
                iv = ei.ideal_value(f0)
                err = (e.component_value(f0) / iv - 1) * 100 if iv else 0.0
                part = (f"{e.component_type} {e.component_str(f0)}" if not e.is_lc
                        else f"{e.component_type} = {e.component_str(f0)}")
                qu = "—" if not e.is_lc else ("%g" % e.qu if e.qu else "∞")
                rows.append(f"<tr><td>{i}</td><td>{e.position}</td>"
                            f"<td style='color:{color}'><b>{part}</b></td>"
                            f"<td>{ei.ideal_str(f0)}</td><td>{'0.0' if abs(err) < 0.05 else f'{err:+.1f}'} %</td>"
                            f"<td>{qu}</td></tr>")
            if not e.is_distributed:
                continue
            if e.sub is not None:                      # microstrip geometry
                geo = [x.geometry(f0) for x in els]
                ws = [g_[0] for g_ in geo]
                length = sum(g_[1] for g_ in geo)
                if e.stub == "open":
                    length -= e.sub.open_end_dl(ws[0], f0)
                loss = sum(float(e.sub.loss_db_per_m(g_[0], f0)) * g_[1] for g_ in geo)
                dn = e.sub.dim_name
                wtxt = (f"{dn} {ws[0] * 1e3:.3f} mm" if len(ws) == 1
                        else f"{dn} {min(ws) * 1e3:.3f}–{max(ws) * 1e3:.3f} mm")
                lengths.append(f"#{i}: {wtxt}, ℓ {length * 1e3:.2f} mm"
                               + (" (open-end corrected)" if e.stub == "open" else "")
                               + f", {loss:.3f} dB")
                for x, g_ in zip(els, geo):
                    if abs(float(x.sub.zc(g_[0], f0)) - x.zc) > 0.01 * x.zc:
                        warns.append(f"#{i}: {x.zc:.4g} Ω is not realisable on this substrate")
                        break
                    if g_[0] < 0.1e-3:
                        warns.append(f"#{i}: {x.sub.dim_name} = {g_[0] * 1e6:.0f} µm (< 0.1 mm)")
                        break
                if e.stub and e.kind == "series" and not e.sub.series_stub_ok:
                    warns.append(f"#{i}: series stubs are not realisable in {e.sub.label.lower()} "
                                 "(use CPW, coax or a balanced line)")
            else:
                frac = sum(x.theta for x in els) / (2 * math.pi)
                lengths.append(f"#{i}: {frac:.4f} λ = {eng(frac * lam, 'm')}")
        if lengths:
            sub_ = next((x.sub for x in net.elements if x.sub is not None), None)
            title = (sub_.label + (f", discontinuities: {net.disc}" if net.disc else "")
                     if sub_ is not None else f"Physical lengths (VF {self.vf.value():g})")
            rows.append(f"<tr><td colspan='6' style='color:#52606d'>{title}: "
                        + "; ".join(lengths) + "</td></tr>")
        if warns:
            rows.append("<tr><td colspan='6' style='color:#b91c1c'>⚠ " + "<br>⚠ ".join(warns) + "</td></tr>")
        zin = net.zin()
        g = abs(net.gamma())
        lo = net.losses_db()
        gt = net.transducer_gain()
        bw = net.bandwidth(10)
        bw_txt = (f"{eng(bw[0], 'Hz')} – {eng(bw[1], 'Hz')}  (≈ {eng(bw[1] - bw[0], 'Hz')})"
                  if bw else "—")
        nodes = net.intermediate_impedances()
        node_txt = "<br>".join(f"N{k}: {fmt_z(nodes[k])}" for k, _ in self._labelled_nodes(net)
                               if k < len(nodes) - 1)
        extra = f"<br>Virtual resistance R<sub>v</sub> = {net.r_virtual:.4g} Ω" if net.r_virtual else ""
        band_html = ""
        comp_html = ""
        c = net.comp
        if c is not None:
            if c["ok"] and c["uncompensated"] is not None:
                u = c["uncompensated"]
                lu = float(u.losses_db()["total"])
                gu = c["gamma_before"]
                comp_html = (
                    "<p><b>ESR compensation:</b> values re-solved for the parts' loss.<br>"
                    f"Before: |Γ| = {gu:.3f} (RL {_rl_text(gu)}), total loss "
                    f"{lu:.3f} dB.  After: RL {_rl_text(g)}, total loss "
                    f"{float(lo['total']):.3f} dB ({float(lo['total']) - lu:+.3f} dB).<br>"
                    "<span style='color:#52606d'>Δ in the table is the change from the ideal "
                    "value. With lossy parts an exact input match is not quite maximum power "
                    "to the load, so the loss can rise slightly.</span>"
                    + (f"<br><span style='color:#b45309'>{c['message']}</span>" if c["message"] else "")
                    + "</p>")
            elif not c["ok"] and c["message"]:
                comp_html = f"<p style='color:#b91c1c'><b>ESR compensation:</b> {c['message']}</p>"
        spec = self.band_spec()
        if spec is not None:
            m = band_metrics(net, spec)
            if m["valid"]:
                band_html = (f"<p><b>Over the band {eng(spec.f_lo, 'Hz')} – {eng(spec.f_hi, 'Hz')}:</b><br>"
                             f"Worst-case loss = {m['worst_loss_db']:.3f} dB "
                             f"(min efficiency {m['min_eff'] * 100:.1f} %)<br>"
                             f"Average efficiency = {m['avg_eff'] * 100:.1f} %<br>"
                             f"Worst-case return loss = {m['worst_rl_db']:.1f} dB</p>")
            else:
                band_html = "<p style='color:#b91c1c'>Band extends outside the measured load or source data.</p>"
        if net.band is not None:
            extra += f"<br><i>Band-optimised ({GOALS[net.band.goal]}); Δ is vs. the f₀ closed-form start.</i>"
        return (f"<b>{net.label}</b> — {net.response_type}, {'node' if (net.band or net.topology not in ('L', 'Pi', 'T')) else 'design'} Q = {_q_txt(net)}{extra}"
                "<table cellpadding='3' style='margin-top:6px'>"
                "<tr><th>#</th><th>Position</th><th>Part</th><th>Ideal</th><th>Δ</th><th>Qu</th></tr>"
                + "".join(rows) + "</table>"
                f"<p><b>At f₀ (as built):</b><br>"
                f"Z<sub>in</sub> = {fmt_z(zin)}   (target ZS* = {fmt_z(net.zs.conjugate())})<br>"
                f"|Γ| = {g:.2e},  return loss = {_rl_text(g)},  VSWR = {float(vswr(g)):.3f}<br>"
                f"Mismatch loss = {float(lo['mismatch']):.3f} dB<br>"
                f"Component dissipation = {float(lo['dissipative']):.3f} dB<br>"
                f"<b>Total loss = {float(lo['total']):.3f} dB  (efficiency {gt * 100:.1f} %)</b><br>"
                f"10 dB return-loss band: {bw_txt}</p>"
                + comp_html
                + band_html
                + (f"<p style='color:#52606d'>Node impedances (load → source):<br>{node_txt}</p>"
                   if node_txt else ""))

    # ------------------------------------------------------------ events
    # -- dragging -------------------------------------------------------
    @staticmethod
    def _labelled_nodes(net: MatchNetwork):
        """(k, i) pairs: node k (after element i = k−1) worth showing / dragging.
        Internal nodes of a grouped (tapered) line are skipped."""
        els, out = net.elements, []
        for k in range(1, len(els) + 1):
            e = els[k - 1]
            if e.group and k < len(els) and els[k].group == e.group:
                continue
            out.append((k, k - 1))
        return out

    def _drag_targets(self) -> dict:
        """Draggable points and their current impedances.  Markers: 'ZS',
        'ZS*', 'ZL'.  Network nodes: 'node:k' (k = 1 … n, n is Zin)."""
        t = {} if self.using_source_s1p else {"ZS": self.zs, "ZS*": self.zs.conjugate()}
        if not self.using_s1p:
            t["ZL"] = self.zl
        net = self.selected()
        if net is not None and net.elements:
            nodes = net.intermediate_impedances()
            for k, i in self._labelled_nodes(net):
                if not net.elements[i].fixed:
                    t[f"node:{k}"] = nodes[k]
        return t

    def _hit(self, event, tol_px: float = 10.0) -> Optional[str]:
        """Nearest draggable point.  Markers win ties with network nodes
        unless Shift is held (useful when Zin sits on top of ZS*)."""
        if event.inaxes is not self.smith_ax or event.x is None:
            return None
        best = {"marker": (None, tol_px), "node": (None, tol_px)}
        for name, z in self._drag_targets().items():
            g = gamma_from_z(z, self.z0.value())
            px, py = self.smith_ax.transData.transform((g.real, g.imag))
            d = float(np.hypot(px - event.x, py - event.y))
            cls = "node" if name.startswith("node:") else "marker"
            if d < best[cls][1]:
                best[cls] = (name, d)
        shift = "shift" in (getattr(event, "key", None) or "")
        order = ("node", "marker") if shift else ("marker", "node")
        for cls in order:
            if best[cls][0]:
                return best[cls][0]
        return None

    def _on_press(self, event) -> None:
        if event.button != 1 or self.smith_toolbar.mode:
            return
        self._drag = self._hit(event)
        if self._drag:
            self.smith_canvas.setCursor(Qt.ClosedHandCursor)

    def _on_release(self, event) -> None:
        if self._drag:
            self._drag = None
            self.smith_canvas.setCursor(Qt.OpenHandCursor)
            self.update_plots()          # full redraw incl. response

    def _drag_node(self, k: int, z_target: complex) -> None:
        """Edit the element feeding node k so the node follows the mouse."""
        net = self.selected()
        row = self.solution_table.currentRow()
        if net is None or not (1 <= k <= len(net.elements)):
            return
        i = k - 1
        e = net.elements[i]
        nodes = net.intermediate_impedances()
        v = e.value_for_node(nodes[i], z_target, net.f0)
        if v is None or not math.isfinite(v) or v <= 0:
            return
        values = [x.tune_value(net.f0) for x in net.elements]
        values[i] = v
        self._apply_tune(row, values)
        self.tune.show_values(self.solutions[row])
        self.update_plots(fast=True)
        self.statusBar().showMessage(
            f"N{k}: {e.position} {e.component_type} → {e.tune_str(v)}    node = {fmt_z(z_target)}")

    def _drag_to(self, event) -> None:
        if event.xdata is None:
            return
        g = complex(event.xdata, event.ydata)
        if abs(g) > 0.995:                       # keep R > 0
            g *= 0.995 / abs(g)
        z = complex(z_from_gamma(g, self.z0.value()))
        if self._drag.startswith("node:"):
            self._drag_node(int(self._drag.split(":")[1]), z)
            return
        # snap to the real axis when within a few pixels of it
        _, py0 = self.smith_ax.transData.transform((0.0, 0.0))
        if abs(event.y - py0) < 5:
            g = complex(g.real, 0.0)
            z = complex(z_from_gamma(g, self.z0.value()).real, 0.0)
        r = max(z.real, 0.001)
        x = z.imag
        if self._drag == "ZS*":
            x = -x
        rw, xw = (self.rs, self.xs) if self._drag.startswith("ZS") else (self.rl, self.xl)
        for w, v in ((rw, r), (xw, x)):
            w.blockSignals(True)
            w.setValue(v)
            w.blockSignals(False)
        self.recompute(fast=True)
        self.statusBar().showMessage(f"{self._drag} → {fmt_z(complex(rw.value(), xw.value()))}")

    def _on_hover(self, event) -> None:
        if self._drag:
            self._drag_to(event)
            return
        if event.inaxes is not self.smith_ax or event.xdata is None:
            return
        if not self.smith_toolbar.mode:
            self.smith_canvas.setCursor(Qt.OpenHandCursor if self._hit(event) else Qt.ArrowCursor)
        self.statusBar().showMessage(self._smith_readout(event.xdata, event.ydata))

    def _on_resp_hover(self, event) -> None:
        if event.inaxes not in (self.rl_ax, self.ml_ax) or event.xdata is None:
            return
        self.statusBar().showMessage(self.response_readout(event.inaxes, event.xdata,
                                                           event.ydata))

    def response_readout(self, ax, x: float, y: float) -> str:
        """Live readout for the frequency-response plot (after the Touchstone viewer):
        the cursor position, then every curve's value at its sweep point nearest the
        cursor, then Zin and VSWR of the selected network at that frequency."""
        fs, unit = getattr(self, "_resp_unit", (1.0, "Hz"))
        head = f"Cursor: {x:.6g} {unit}, {y:.4g} dB"
        traces = getattr(self, "_resp_traces", [])
        if not traces:
            return head
        cx = ax.transData.transform((x, y))[0]
        parts, shown = [], None
        for t_ax, name, xs, ys, _c in traces:
            px = t_ax.transData.transform(np.column_stack([xs, np.zeros_like(xs)]))[:, 0]
            i = int(np.argmin(np.abs(px - cx)))
            if shown is None:
                shown = xs[i]
            at = "" if np.isclose(xs[i], shown) else f" @ {xs[i]:.6g}"
            v = ys[i]
            if not np.isfinite(v):
                val = "—"
            elif name.startswith("RL") or name.endswith(" RL"):
                val = "> 99 dB" if v > 99 else f"{v:.3f} dB"
            else:
                val = f"{v:.3f} dB"
            parts.append(f"{name}{at} = {val}")
        tail = ""
        net = getattr(self, "_resp_net", None)
        if net is not None and shown is not None:
            fz = np.array([shown * fs])
            z = complex(np.asarray(net.zin(fz))[0])
            g = abs(complex(np.asarray(net.gamma(fz))[0]))
            if np.isfinite(z) and np.isfinite(g):
                tail = f"    Zin = {fmt_z(z)}    VSWR = {float(vswr(g)):.3f}"
        return f"{head}     |     {shown:.6g} {unit}:   " + "    ".join(parts) + tail

    def _add_smith_trace(self, label: str, freqs, z) -> None:
        """Record a plotted curve or point with its frequencies, for the hover readout."""
        f = np.atleast_1d(np.asarray(freqs, dtype=float))
        g = gamma_from_z(np.atleast_1d(np.asarray(z, dtype=complex)), self.smith.z0)
        ok = np.isfinite(g)
        if ok.any():
            self._smith_traces.append((label, f[ok], g[ok]))

    def nearest_smith_point(self, x: float, y: float, max_px: float = 12.0):
        """(label, f, Γ) of the plotted frequency point nearest the cursor, within
        max_px pixels, or None (as in the Touchstone viewer)."""
        traces = getattr(self, "_smith_traces", None)
        if not traces:
            return None
        tr = self.smith_ax.transData
        cx, cy = tr.transform((x, y))
        best = None
        for label, f, g in traces:
            pts = tr.transform(np.column_stack([g.real, g.imag]))
            d = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)
            i = int(np.argmin(d))
            if d[i] <= max_px and (best is None or d[i] < best[0]):
                best = (d[i], label, float(f[i]), complex(g[i]))
        return None if best is None else best[1:]

    def _smith_readout(self, x: float, y: float) -> str:
        """Status-bar text for the cursor at Γ = x + jy.  Near a plotted Zin, ZL or
        ZS* point it reads that point and its frequency; elsewhere it reads the
        cursor, with the L/C equivalent at f₀."""
        g = complex(x, y)
        snap = self.nearest_smith_point(x, y)
        if snap is not None:
            label, f, g = snap
            head = f"{label} @ {eng(f, 'Hz')}:   "
        elif abs(g) > 1:
            return ""
        else:
            f, head = self.f0, ""
        z0 = self.z0.value()
        z = z_from_gamma(g, z0)
        yy = 1 / z if z != 0 else complex("inf")
        x_ = z.imag
        w = 2 * np.pi * f
        comp = ((f"≡ {eng(x_ / w, 'H')}" if x_ > 0 else f"≡ {eng(-1 / (w * x_), 'F')}")
                if abs(x_) > 1e-9 else "")
        if comp and snap is None:
            comp += f" at f₀ {eng(self.f0, 'Hz')}"
        q_txt = f"Q = {abs(z.imag) / z.real:.3g}" if z.real > 1e-12 else "Q = ∞"
        return (f"{head}Z = {fmt_z(z)} {comp}    Y = {yy.real * 1e3:.4g} "
                f"{'+' if yy.imag >= 0 else '−'} j{abs(yy.imag) * 1e3:.4g} mS    {q_txt}    "
                f"|Γ| = {abs(g):.3f} ∠ {np.degrees(np.angle(g)):.1f}°    "
                f"VSWR = {float(vswr(abs(g))):.3f}{self._vswr_vs_zs(z)}")

    def save_schematic(self, path: Optional[str] = None) -> bool:
        """Save the selected network's schematic, redrawn at a size where the full
        labels fit (independent of the on-screen pane)."""
        net = self.selected()
        if net is None:
            QMessageBox.warning(self, "Save schematic", "Select a solution first.")
            return False
        if not path:
            default = f"{net.label.replace(' #', '_').replace(' ', '_')}_schematic.png"
            path, flt = QFileDialog.getSaveFileName(self, "Save schematic", default, image_filter())
            if not path:
                return False
            if not os.path.splitext(path)[1]:              # no extension typed: use the filter's
                path += "." + flt.rsplit("*.", 1)[-1].rstrip(")")
        try:
            export_schematic(net, path, self.show_nodes.isChecked())
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Save schematic", f"Could not save the schematic:\n{exc}")
            return False
        self.statusBar().showMessage(f"Schematic saved to {path}")
        return True

    def copy_schematic(self) -> None:
        """Put the schematic on the clipboard as an image (for documents and e-mail)."""
        net = self.selected()
        if net is None:
            return
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "schematic.png")
            export_schematic(net, p, self.show_nodes.isChecked(), dpi=200)
            img = QImage(p)
        QApplication.clipboard().setImage(img)
        self.statusBar().showMessage("Schematic copied to the clipboard.")

    def _schematic_menu(self, pos) -> None:
        menu = QMenu(self)
        menu.addAction("Save schematic…", self.save_schematic)
        menu.addAction("Copy schematic image", self.copy_schematic)
        enabled = self.selected() is not None
        for a in menu.actions():
            a.setEnabled(enabled)
        menu.exec(self.sch_canvas.mapToGlobal(pos))

    def _save_fig(self, fig: Figure, default: str) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Save image", default, image_filter())
        if path:
            net = self.selected()
            if fig is self.resp_fig and self._resp_dirty:
                self._draw_response(net)
            elif fig is self.smith_fig and self._smith_dirty:
                self._draw_smith(net)
            fig.savefig(path, dpi=200, facecolor="white")

    def export_report(self) -> None:
        if not self.solutions:
            QMessageBox.warning(self, "Export", "No solutions to export.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export report", "matching_report.txt",
                                              "Text (*.txt)")
        if not path:
            return
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(build_report(self.solutions, self.zs, complex(self.rl.value(), self.xl.value()),
                                  self.f0, self.z0.value(), self.load_model if self.using_s1p else None,
                                  self.source_fn))

    def export_zin(self) -> None:
        net = self.selected()
        if net is None:
            QMessageBox.warning(self, "Export", "Select a solution first.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export Zin", f"{net.label.replace(' #', '_')}_zin.s1p",
                                              "Touchstone (*.s1p)")
        if not path:
            return
        f = self._sweep_freqs()
        z = net.zin(f)
        ok = np.isfinite(z)
        write_s1p(path, f[ok], z[ok], self.z0.value(),
                  comment=f"Input impedance of {net.label}: {net.summary()}")

    def _about(self) -> None:
        QMessageBox.about(self, "About",
                          f"<b>Matching Network Designer</b> {__version__}<br>"
                          "Lumped L, Pi and T conjugate-matching networks with Smith chart display, "
                          "standard-value realisation, component losses and Touchstone loads.")


def build_report(solutions: List[MatchNetwork], zs: complex, zl: complex, f0: float, z0: float,
                 load: Optional[LoadModel] = None, source: Optional[LoadModel] = None) -> str:
    gl = gamma_from_z(zl, z0)
    lines = ["Matching network design report", "=" * 32,
             f"Design frequency : {eng(f0, 'Hz')}",
             f"Source ZS at f0  : {fmt_z(zs)}" + (f"   (from {source.name})" if source else ""),
             f"Load ZL at f0    : {fmt_z(zl)}" + (f"   (from {load.name})" if load else ""),
             f"Chart Z0         : {z0:g} Ω",
             f"Γ_L (ref Z0)     : {abs(gl):.4f} ∠ {np.degrees(np.angle(gl)):.2f}°",
             ""]
    for n in solutions:
        lo = n.losses_db()
        lines.append(f"{n.label}  [{n.response_type}]  Q = {_q_txt(n)}"
                     + (f"  Rv = {n.r_virtual:.4g} Ω" if n.r_virtual else ""))
        ideal = n.ideal or n
        for i, (e, ei) in enumerate(zip(n.elements_source_to_load, ideal.elements_source_to_load), 1):
            q_txt = f"Qu={e.qu:g}" if e.qu else ("lossless" if e.kind != "sparam" else "measured")
            lines.append(f"   {i}. {e.kind:<6} {e.component_type} = {e.component_str(f0):<11}"
                         f" (ideal {ei.ideal_str(f0)}, {ei.reactance_str()}, {q_txt})")
        bw = n.bandwidth(10)
        lines.append(f"   Zin = {fmt_z(n.zin())}   RL = {float(return_loss_db(abs(n.gamma()))):.1f} dB   "
                     f"loss: mismatch {float(lo['mismatch']):.3f} dB + dissipation "
                     f"{float(lo['dissipative']):.3f} dB = {float(lo['total']):.3f} dB")
        lines.append("   10 dB RL band: " + (f"{eng(bw[0], 'Hz')} – {eng(bw[1], 'Hz')}" if bw else "—"))
        for note in n.notes:
            lines.append(f"   {note}")
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName("Matching Network Designer")
    w = MainWindow()
    if len(sys.argv) > 1 and sys.argv[1].lower().endswith(".s1p"):
        w.load_s1p(sys.argv[1])
    w.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
