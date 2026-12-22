"""Monte Carlo tab (Qt): part tolerances, run settings, the plot, statistics and
component sensitivity.  Adapted from RF Filter Designer's Monte Carlo window.

The main window supplies a context callback returning the selected network and
the sweep (see ``MonteCarloPanel.__init__``); the panel does the rest.
"""
from __future__ import annotations

import time
from typing import Callable, Dict, Optional

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT
from matplotlib.figure import Figure
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor, QFont, QFontDatabase
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QComboBox,
                               QDoubleSpinBox, QGridLayout, QGroupBox, QHBoxLayout, QHeaderView,
                               QLabel, QLineEdit, QPlainTextEdit, QPushButton, QScrollArea,
                               QSpinBox, QSplitter, QTableWidget, QTableWidgetItem, QTabWidget,
                               QVBoxLayout, QWidget)

from .markers import MarkerError, parse_marker_spec
from .montecarlo import (BOARD_LONG, BOARD_TYPICAL, MC_DISTRIBUTIONS, MC_MAX_ITERATIONS, MC_SENS_MIN_EXTRA, MC_SENS_VALUES,
                         MC_SENS_VIEWS, MonteCarloRun, mc_add_curves, mc_draw_curves,
                         mc_draw_sensitivity, mc_board_params, mc_draw_zin_cloud, mc_parts, mc_sensitivity,
                         mc_sensitivity_text)
from .rf import eng

MC_HINT = "Set the tolerances, then click Run."
DISPLAYS = (("all", "All curves"), ("extremes", "Extremes"), ("cloud", "Zin cloud (Smith)"),
            ("sens", "Sensitivity"))


def _mono() -> QFont:
    f = QFontDatabase.systemFont(QFontDatabase.FixedFont)
    f.setPointSize(9)
    return f


def _value_text(p) -> str:
    if p.kind == "board":
        if p.field in ("er", "tand"):
            return f"{p.value:.4g}"
        return f"{p.value * 1e6:.4g} µm" if p.value < 1e-3 else f"{p.value * 1e3:.4g} mm"
    if p.kind == "theta":
        return f"{np.degrees(p.value):.4g}°"
    if p.kind == "zc":
        return f"{p.value:.4g} Ω"
    return eng(p.value, "H" if p.kind == "L" else "F")


class MonteCarloPanel(QWidget):
    """``context()`` must return None (no network) or a dict with keys
    net, freqs (Hz), unit_scale, unit, log_x, band ((lo, hi) Hz or None),
    markers ([(label, f Hz)]), z0."""

    def __init__(self, context: Callable[[], Optional[dict]], parent=None):
        super().__init__(parent)
        self.context = context
        self.tol: Dict[str, float] = {}      # part ref -> individual tolerance (%)
        self.default_tol = 5.0
        self.board_tol: Dict[str, float] = {}  # board parameter ref -> tolerance (%); 0 = fixed
        self.data: Optional[MonteCarloRun] = None
        self.sens = None
        self.running = False
        self.stopped = False
        self.target = 0
        self.budget = 0.08
        self.curve_axes: dict = {}
        self._sig = None
        self._ctx = None
        self._timer = QTimer(self, singleShot=True)
        self._timer.timeout.connect(self._step)
        self._build()

    # ---------------------------------------------------------------- UI
    def _build(self) -> None:
        outer = QHBoxLayout(self)
        outer.setContentsMargins(4, 4, 4, 4)
        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)

        tf = QGroupBox("Part and board tolerances")
        tg = QVBoxLayout(tf)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Part", "Type", "Value", "± %"])
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setMinimumHeight(150)
        self.table.cellDoubleClicked.connect(self._row_double)
        tg.addWidget(self.table, 1)
        er = QHBoxLayout()
        er.addWidget(QLabel("Tolerance ± %:"))
        self.tol_spin = QDoubleSpinBox()
        self.tol_spin.setRange(0.0, 99.0)
        self.tol_spin.setDecimals(2)
        self.tol_spin.setSingleStep(0.5)
        self.tol_spin.setValue(self.default_tol)
        er.addWidget(self.tol_spin)
        er.addStretch(1)
        tg.addLayout(er)
        bg = QGridLayout()
        self.apply_btns = {}
        for i, (txt, which) in enumerate((("Apply to selected", "selected"), ("Apply to all", "all"),
                                          ("All L", "L"), ("All C", "C"),
                                          ("All lines θ", "theta"), ("All lines Zc", "zc"),
                                          ("All board", "board"), ("Typical board", "typical"))):
            b = QPushButton(txt)
            b.clicked.connect(lambda _c=False, w=which: self.set_tol(w))
            bg.addWidget(b, i // 2, i % 2)
            self.apply_btns[which] = b
        tg.addLayout(bg)
        hint = QLabel("Double-click a part to load its tolerance; Ctrl/Shift-click selects "
                      "several. Blue = individual setting. Lines vary θ (length) and Zc "
                      "separately. Board rows (shaded; physical line models only) are one "
                      "draw per trial shared by every line, with the drawn artwork held; "
                      "they are off (0 %) until set.")
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #7b8794;")
        tg.addWidget(hint)
        lv.addWidget(tf, 1)

        rf = QGroupBox("Run")
        g = QGridLayout(rf)
        r = 0
        g.addWidget(QLabel("Iterations:"), r, 0)
        self.iters = QSpinBox()
        self.iters.setRange(1, MC_MAX_ITERATIONS)
        self.iters.setValue(500)
        g.addWidget(self.iters, r, 1)
        g.addWidget(QLabel("Seed:"), r, 2)
        self.seed = QLineEdit()
        self.seed.setPlaceholderText("random")
        self.seed.setFixedWidth(80)
        g.addWidget(self.seed, r, 3)
        r += 1
        g.addWidget(QLabel("Distribution:"), r, 0)
        self.dist = QComboBox()
        for key, txt in MC_DISTRIBUTIONS:
            self.dist.addItem(txt, key)
        g.addWidget(self.dist, r, 1, 1, 3)
        r += 1
        g.addWidget(QLabel("Display:"), r, 0)
        self.display = QComboBox()
        for key, txt in DISPLAYS:
            self.display.addItem(txt, key)
        self.display.currentIndexChanged.connect(lambda *_: self.redraw())
        g.addWidget(self.display, r, 1, 1, 3)
        r += 1
        g.addWidget(QLabel("Show:"), r, 0)
        sh = QHBoxLayout()
        self.show_rl = QCheckBox("Return loss")
        self.show_loss = QCheckBox("Total loss")
        self.show_rl.setChecked(True)
        self.show_loss.setChecked(True)
        for cb in (self.show_rl, self.show_loss):
            cb.toggled.connect(lambda *_: self.redraw())
            sh.addWidget(cb)
        sh.addStretch(1)
        g.addLayout(sh, r, 1, 1, 3)
        r += 1
        g.addWidget(QLabel("RL edges at:"), r, 0)
        self.rl_level = QDoubleSpinBox()
        self.rl_level.setRange(1.0, 60.0)
        self.rl_level.setValue(10.0)
        self.rl_level.setSuffix(" dB")
        self.rl_level.setToolTip("Return-loss level for the band-edge and bandwidth results")
        self.rl_level.valueChanged.connect(lambda *_: self._settings_changed())
        g.addWidget(self.rl_level, r, 1)
        r += 1
        g.addWidget(QLabel("Yield spec:"), r, 0)
        ys = QHBoxLayout()
        ys.addWidget(QLabel("RL ≥"))
        self.rl_spec = QLineEdit()
        self.rl_spec.setFixedWidth(52)
        ys.addWidget(self.rl_spec)
        ys.addWidget(QLabel("dB, loss ≤"))
        self.loss_spec = QLineEdit()
        self.loss_spec.setFixedWidth(52)
        ys.addWidget(self.loss_spec)
        ys.addWidget(QLabel("dB"))
        ys.addStretch(1)
        for w in (self.rl_spec, self.loss_spec):
            w.setPlaceholderText("off")
            w.editingFinished.connect(self.show_stats)
        g.addLayout(ys, r, 1, 1, 3)
        r += 1
        g.addWidget(QLabel("Band:"), r, 0)
        bd = QHBoxLayout()
        self.band_lo = QLineEdit()
        self.band_hi = QLineEdit()
        for w in (self.band_lo, self.band_hi):
            w.setFixedWidth(70)
            w.setPlaceholderText("auto")
            w.setToolTip("Band for the worst-case results and the yield. Blank = the band "
                         "optimisation band when it is on, else f₀ only. Bare numbers are in "
                         "the plot unit; 145M, 2.4G work too.")
            w.editingFinished.connect(self._settings_changed)
        bd.addWidget(self.band_lo)
        bd.addWidget(QLabel("to"))
        bd.addWidget(self.band_hi)
        self.band_unit = QLabel("MHz")
        bd.addWidget(self.band_unit)
        bd.addStretch(1)
        g.addLayout(bd, r, 1, 1, 3)
        r += 1
        g.addWidget(QLabel("Sensitivity:"), r, 0)
        se = QHBoxLayout()
        self.sens_view = QComboBox()
        for key, txt in MC_SENS_VIEWS:
            self.sens_view.addItem(txt, key)
        self.sens_value = QComboBox()
        for key, txt in MC_SENS_VALUES:
            self.sens_value.addItem(txt, key)
        for cb in (self.sens_view, self.sens_value):
            cb.activated.connect(lambda *_: self._show_sensitivity_plot())
            se.addWidget(cb)
        g.addLayout(se, r, 1, 1, 3)
        r += 1
        br = QHBoxLayout()
        self.run_btn = QPushButton("Run")
        self.run_btn.setDefault(True)
        self.run_btn.clicked.connect(self.run)
        self.stop_btn = QPushButton("Stop")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(lambda: self.stop(finish=True))
        self.clear_btn = QPushButton("Clear")
        self.clear_btn.clicked.connect(self.clear)
        for b in (self.run_btn, self.stop_btn, self.clear_btn):
            br.addWidget(b)
        br.addStretch(1)
        g.addLayout(br, r, 0, 1, 4)
        lv.addWidget(rf)
        self.status = QLabel(MC_HINT)
        self.status.setWordWrap(True)
        self.status.setStyleSheet("color: #1040a0;")
        lv.addWidget(self.status)

        scroll = QScrollArea()
        scroll.setWidget(left)
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(400)
        outer.addWidget(scroll)

        right = QSplitter(Qt.Vertical)
        top = QWidget()
        tv = QVBoxLayout(top)
        tv.setContentsMargins(0, 0, 0, 0)
        self.fig = Figure(figsize=(8, 5), dpi=100)
        self.canvas = FigureCanvas(self.fig)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        tv.addWidget(self.toolbar)
        tv.addWidget(self.canvas, 1)
        right.addWidget(top)
        bottom = QWidget()
        bv = QVBoxLayout(bottom)
        bv.setContentsMargins(0, 0, 0, 0)
        self.text_tabs = QTabWidget()
        self.stats_box = QPlainTextEdit()
        self.sens_box = QPlainTextEdit()
        for box, title in ((self.stats_box, "Statistics"), (self.sens_box, "Component sensitivity")):
            box.setReadOnly(True)
            box.setLineWrapMode(QPlainTextEdit.NoWrap)
            box.setFont(_mono())
            self.text_tabs.addTab(box, title)
        bv.addWidget(self.text_tabs, 1)
        cr = QHBoxLayout()
        copy = QPushButton("Copy table")
        copy.clicked.connect(self.copy_table)
        cr.addWidget(copy)
        cr.addStretch(1)
        bv.addLayout(cr)
        right.addWidget(bottom)
        right.setSizes([520, 260])
        outer.addWidget(right, 1)
        self.canvas.mpl_connect("resize_event", lambda _e: self._layout())

    # ---------------------------------------------------------------- tolerances
    def tol_of(self, ref: str) -> float:
        return self.tol.get(ref, self.default_tol)

    def board_tol_of(self, ref: str) -> float:
        return self.board_tol.get(ref, 0.0)

    def _rows(self):
        """(parts, board parameters) of the current network."""
        if not self._ctx:
            return [], []
        net = self._ctx["net"]
        return mc_parts(net), mc_board_params(net)

    def refresh_parts(self) -> None:
        keep = {self.table.item(i.row(), 0).text() for i in self.table.selectionModel().selectedRows()}
        parts, board = self._rows()
        self.table.setRowCount(len(parts) + len(board))
        for r, p in enumerate(parts + board):
            is_b = p.kind == "board"
            tol = self.board_tol_of(p.ref) if is_b else self.tol_of(p.ref)
            vals = (p.ref, p.desc, _value_text(p), f"{tol:g}")
            for c, v in enumerate(vals):
                it = QTableWidgetItem(v)
                it.setTextAlignment(Qt.AlignCenter)
                if is_b:
                    it.setBackground(QColor("#eef2e6"))
                    it.setToolTip(f"{BOARD_LONG.get(p.field, p.field)}: shared by every line "
                                  "on the board, drawn geometry held")
                    if tol > 0:
                        it.setForeground(QColor("#1040a0"))
                elif p.ref in self.tol:
                    it.setForeground(QColor("#1040a0"))
                self.table.setItem(r, c, it)
            if p.ref in keep:
                self.table.selectRow(r)
        kinds = {p.kind for p in parts}
        self.apply_btns["L"].setEnabled("L" in kinds)
        self.apply_btns["C"].setEnabled("C" in kinds)
        self.apply_btns["theta"].setEnabled("theta" in kinds)
        self.apply_btns["zc"].setEnabled("zc" in kinds)
        self.apply_btns["board"].setEnabled(bool(board))
        self.apply_btns["typical"].setEnabled(bool(board))

    def _row_double(self, row: int, _col: int) -> None:
        self.table.selectRow(row)
        self.tol_spin.setValue(float(self.table.item(row, 3).text()))
        self.tol_spin.setFocus()
        self.tol_spin.selectAll()

    def set_tol(self, which: str) -> None:
        tol = float(self.tol_spin.value())
        parts, board = self._rows()
        board_refs = {p.ref for p in board}
        if which == "all":
            self.tol.clear()
            self.default_tol = tol
        elif which == "board":
            for p in board:
                self.board_tol[p.ref] = tol
        elif which == "typical":
            for p in board:
                self.board_tol[p.ref] = BOARD_TYPICAL.get(p.field, 0.0)
        elif which == "selected":
            refs = [self.table.item(i.row(), 0).text() for i in self.table.selectionModel().selectedRows()]
            if not refs:
                self.status.setText("Select one or more parts first.")
                return
            for ref in refs:
                if ref in board_refs:
                    self.board_tol[ref] = tol
                else:
                    self.tol[ref] = tol
        else:
            for p in parts:
                if p.kind == which:
                    self.tol[p.ref] = tol
        self.tol = {k: v for k, v in self.tol.items() if v != self.default_tol}
        self.board_tol = {k: v for k, v in self.board_tol.items() if v > 0}
        self.refresh_parts()
        self._new_nominal("Tolerances changed. " + MC_HINT)

    # ---------------------------------------------------------------- run setup
    def _band(self, ctx):
        lo_t, hi_t = self.band_lo.text().strip(), self.band_hi.text().strip()
        if not (lo_t or hi_t):
            return ctx["band"]
        f = ctx["freqs"]
        try:
            lo = parse_marker_spec(lo_t, ctx["unit_scale"])["f"] if lo_t else float(f[0])
            hi = parse_marker_spec(hi_t, ctx["unit_scale"])["f"] if hi_t else float(f[-1])
        except (MarkerError, KeyError):
            raise ValueError("The band must be two frequencies (or blank).")
        if hi <= lo:
            raise ValueError("The band needs its upper frequency above the lower one.")
        return lo, hi

    def _signature(self, ctx):
        if ctx is None:
            return None
        net = ctx["net"]
        vals = tuple(round(float(e.component_value(net.f0)), 15) for e in net.elements)
        zcs = tuple(e.zc for e in net.elements if e.is_distributed)
        f = ctx["freqs"]
        return (net.label, net.summary(), vals, zcs, tuple(e.qu for e in net.elements), net.zs,
                net.zl, net.f0, id(net.load), id(net.source), net.disc,
                repr(next((e.sub for e in net.elements if e.sub is not None), None)),
                float(f[0]), float(f[-1]), f.size, bool(ctx["log_x"]), ctx["band"],
                tuple(ctx["markers"]), ctx["unit"])

    def _make_run(self, seed=None) -> MonteCarloRun:
        ctx = self._ctx
        net = ctx["net"]
        parts = mc_parts(net)
        return MonteCarloRun(net, ctx["freqs"], [self.tol_of(p.ref) for p in parts],
                             self.dist.currentData(), seed, self.rl_level.value(), self._band(ctx),
                             [f for _, f in ctx["markers"]], [l for l, _ in ctx["markers"]],
                             ctx["unit_scale"], ctx["unit"], net.label,
                             board_tol=dict(self.board_tol))

    def design_changed(self, force: bool = False) -> None:
        """Called by the main window when the Monte Carlo tab is visible: a new design (or
        sweep, band, markers) gives a new nominal and drops the old trials."""
        ctx = self.context()
        sig = self._signature(ctx)
        if sig == self._sig and not force:
            return
        self.stop(finish=False)
        self._sig, self._ctx = sig, ctx
        if ctx is None:
            self.data = None
            self.table.setRowCount(0)
            self.status.setText("Select a solution to analyse.")
            self._set_stats("")
            self.fig.clear()
            self.canvas.draw_idle()
            return
        self.band_unit.setText(ctx["unit"])
        self.refresh_parts()
        self._new_nominal(f"Nominal: {ctx['net'].label} as built. {MC_HINT}")

    def _settings_changed(self) -> None:
        if self._ctx is not None and not self.running:
            self._new_nominal("Settings changed. " + MC_HINT)

    def _new_nominal(self, msg: str) -> None:
        if self._ctx is None:
            return
        self.stop(finish=False)
        try:
            self.data = self._make_run()
        except ValueError as exc:
            self.data = None
            self.status.setText(str(exc))
            self._set_stats("")
            return
        self.stopped = False
        self.status.setText(msg)
        self._set_stats("")
        self.redraw()

    def clear(self) -> None:
        self._new_nominal("Cleared. " + MC_HINT)

    def stop(self, finish: bool = True) -> None:
        self._timer.stop()
        was = self.running
        self.running = False
        self.run_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        if finish and was and self.data is not None:
            self.stopped = True
            self._finish()

    def run(self) -> None:
        if self.running:
            return
        if self._ctx is None:
            self.design_changed(force=True)
            if self._ctx is None:
                return
        txt = self.seed.text().strip()
        try:
            seed = int(txt) if txt else None
        except ValueError:
            self.status.setText("Seed must be a whole number (or blank).")
            return
        try:
            self.data = self._make_run(seed)
        except ValueError as exc:
            self.status.setText(str(exc))
            return
        self.target = int(self.iters.value())
        self.stopped = False
        self.running = True
        self.budget = 0.08
        self.run_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self._set_stats("")
        if self.display.currentData() in ("sens", "cloud"):
            self.display.blockSignals(True)
            self.display.setCurrentIndex(0)            # watch the trials come in
            self.display.blockSignals(False)
        self.redraw()
        self._timer.start(1)

    def run_blocking(self, n: Optional[int] = None) -> None:
        """Run to completion without the event loop (tests, scripts)."""
        if n is not None:
            self.iters.setValue(n)
        self.run()
        while self.running:
            self._step()

    def _step(self) -> None:
        d = self.data
        if not self.running or d is None:
            return
        t_end = time.perf_counter() + self.budget
        first = d.n
        while d.n < self.target and time.perf_counter() < t_end:
            d.run(1)
        t_draw = time.perf_counter()
        if self.curve_axes:
            mc_add_curves(self.curve_axes, d, first, d.n)
            self.canvas.draw()
        self.budget = min(1.0, max(0.08, 2.0 * (time.perf_counter() - t_draw)))
        self.status.setText(f"Running: {d.n} / {self.target}")
        if d.n >= self.target:
            self.running = False
            self.run_btn.setEnabled(True)
            self.stop_btn.setEnabled(False)
            self._finish()
        else:
            self._timer.start(5)

    def _finish(self) -> None:
        d = self.data
        dist = dict(MC_DISTRIBUTIONS)[d.dist]
        self.status.setText((f"Stopped after {d.n} of {self.target} iterations" if self.stopped
                             else f"Finished: {d.n} iterations") + f", {dist}.")
        self.show_stats()
        self.redraw()

    # ---------------------------------------------------------------- results
    def specs(self):
        out = []
        for w in (self.rl_spec, self.loss_spec):
            t = w.text().strip().replace(",", ".")
            if not t:
                out.append(None)
                w.setStyleSheet("")
                continue
            try:
                out.append(float(t))
                w.setStyleSheet("")
            except ValueError:
                out.append(None)
                w.setStyleSheet("QLineEdit { border: 1px solid #b91c1c; }")
        return tuple(out)

    def show_stats(self) -> None:
        d = self.data
        if d is None or not d.n:
            return
        rl_s, loss_s = self.specs()
        self.sens = mc_sensitivity(d)
        sens_text = (mc_sensitivity_text(self.sens) if self.sens else
                     f"Sensitivities need at least {len(d.parts) + MC_SENS_MIN_EXTRA} trials "
                     f"(the number of parts + {MC_SENS_MIN_EXTRA}); this run has {d.n}.")
        self._set_stats(d.statistics(rl_s, loss_s), sens_text)
        if not self.running:
            self.redraw()

    def _set_stats(self, text: str, sens_text: Optional[str] = None) -> None:
        if not text:
            self.sens = None
        self.stats_box.setPlainText(text)
        self.sens_box.setPlainText(sens_text or "")

    def copy_table(self) -> None:
        box = self.sens_box if self.text_tabs.currentIndex() == 1 else self.stats_box
        t = box.toPlainText().strip()
        if t:
            QApplication.clipboard().setText(t)
            self.status.setText(("Sensitivity table" if box is self.sens_box else "Statistics")
                                + " copied to the clipboard.")

    def _show_sensitivity_plot(self) -> None:
        self.display.setCurrentIndex([k for k, _ in DISPLAYS].index("sens"))
        self.redraw()

    def redraw(self) -> None:
        d = self.data
        self.curve_axes = {}
        if d is None:
            self.fig.clear()
            self.canvas.draw_idle()
            return
        mode = self.display.currentData()
        rl_s, loss_s = self.specs()
        if mode == "sens" and not self.running:
            mc_draw_sensitivity(self.fig, self.sens, d.title, self.sens_view.currentData(),
                                self.sens_value.currentData())
            if self.sens:
                self.text_tabs.setCurrentIndex(1)
        elif mode == "cloud" and not self.running:
            mc_draw_zin_cloud(self.fig, d, self._ctx["z0"], rl_s)
        else:
            panels = [k for k, cb in (("RL", self.show_rl), ("LOSS", self.show_loss))
                      if cb.isChecked()] or ["RL"]
            self.curve_axes = mc_draw_curves(self.fig, d, panels, mode == "extremes",
                                             self._ctx["log_x"], rl_s, loss_s, self.running)
        self._layout()

    def _layout(self) -> None:
        try:
            self.fig.tight_layout(rect=(0, 0.03, 1, 1) if self.display.currentData() == "sens"
                                  else None)
        except Exception:
            pass
        self.canvas.draw_idle()
