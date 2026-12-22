"""Tuning panel: one slider per element of the selected network.

Each slider steps through a list of candidate values around the element's
starting value:
* the standard E-series values in range, when a series is selected for
  that component type
* otherwise 401 log-spaced values

The span is chosen in the panel header (±10 %, ±25 %, ×/÷2, ×/÷5).

The panel emits ``valuesChanged(list)`` with component values (H / F) in
the network's internal element order (load → source), and
``resetRequested()`` when the user wants the starting values back.
"""
from __future__ import annotations

import math
from typing import List, Optional

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QComboBox, QGridLayout, QHBoxLayout, QLabel, QPushButton,
                               QSlider, QVBoxLayout, QWidget)

from .networks import MatchNetwork
from .parts import E_SERIES

SPANS = {"±10 %": 1.1, "±25 %": 1.25, "×/÷ 2": 2.0, "×/÷ 5": 5.0}


def candidate_values(v0: float, span: float, series: Optional[str]) -> np.ndarray:
    """Sorted candidate component values between v0/span and v0*span."""
    lo, hi = v0 / span, v0 * span
    if series and series in E_SERIES:
        mant = E_SERIES[series]
        d0, d1 = math.floor(math.log10(lo)) - 1, math.floor(math.log10(hi)) + 1
        vals = sorted({round(m * 10 ** d, 15) for d in range(d0, d1 + 1) for m in mant})
        vals = [v for v in vals if lo * (1 - 1e-9) <= v <= hi * (1 + 1e-9)]
        if vals:
            return np.array(vals)
        return np.array([v0])
    return np.geomspace(lo, hi, 401)


class TunePanel(QWidget):
    valuesChanged = Signal(list)
    resetRequested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._net: Optional[MatchNetwork] = None
        self._base: List[float] = []
        self._cands: List[np.ndarray] = []
        self._series: List[Optional[str]] = []
        self._sliders: List[QSlider] = []
        self._value_labels: List[QLabel] = []
        self._delta_labels: List[QLabel] = []

        outer = QVBoxLayout(self)
        outer.setContentsMargins(6, 4, 6, 4)
        head = QHBoxLayout()
        self.title = QLabel("<b>Tune</b>  (select a solution)")
        head.addWidget(self.title)
        head.addStretch(1)
        head.addWidget(QLabel("Range"))
        self.span = QComboBox()
        self.span.addItems(SPANS.keys())
        self.span.setCurrentText("±25 %")
        self.span.currentIndexChanged.connect(self._rebuild_ranges)
        head.addWidget(self.span)
        self.reset_btn = QPushButton("Reset")
        self.reset_btn.setToolTip("Restore the values this network had before tuning")
        self.reset_btn.clicked.connect(self.resetRequested.emit)
        head.addWidget(self.reset_btn)
        outer.addLayout(head)
        self.grid = QGridLayout()
        self.grid.setColumnStretch(1, 1)
        outer.addLayout(self.grid)
        outer.addStretch(1)

    # ------------------------------------------------------------ public
    def set_network(self, net: Optional[MatchNetwork], base: Optional[MatchNetwork],
                    l_series: Optional[str], c_series: Optional[str]) -> None:
        """Show sliders for ``net``.  ``base`` supplies the reference (untuned)
        values the slider range is centred on (defaults to ``net``)."""
        self._clear()
        self._net = net
        if net is None or not net.elements:
            self.title.setText("<b>Tune</b>  (no elements to tune)" if net else
                               "<b>Tune</b>  (select a solution)")
            self.reset_btn.setEnabled(False)
            return
        base = base or net
        self.title.setText(f"<b>Tune {base.label}</b>")
        self.reset_btn.setEnabled(True)
        norm = lambda s: None if s in (None, "", "Exact") else s  # noqa: E731
        self._base = [e.tune_value(net.f0) for e in base.elements]
        current = [e.tune_value(net.f0) for e in net.elements]
        self._series = [None if not e.is_lc else (norm(l_series) if e.is_inductor else norm(c_series))
                        for e in net.elements]

        self._all_current = list(current)
        # display source → load; fixed elements (taper segments) get no slider
        order = [i for i in range(len(net.elements))[::-1] if not net.elements[i].fixed]
        if not order:
            self.title.setText(f"<b>Tune {base.label}</b>  (no tunable elements)")
            self.reset_btn.setEnabled(True)
        for row, i in enumerate(order):
            e = net.elements[i]
            name = QLabel(f"{row + 1}. {e.position} {e.component_type}")
            col = ("#0f766e" if e.is_distributed else "#7c3aed" if e.is_special
                   else ("#c2410c" if e.is_inductor else "#1d4ed8"))
            name.setStyleSheet(f"color: {col}; font-weight: bold;")
            s = QSlider(Qt.Horizontal)
            s.setMinimumWidth(160)
            val = QLabel()
            val.setMinimumWidth(80)
            val.setStyleSheet("font-weight: bold;")
            delta = QLabel()
            delta.setMinimumWidth(64)
            delta.setStyleSheet("color: #52606d;")
            self.grid.addWidget(name, row, 0)
            self.grid.addWidget(s, row, 1)
            self.grid.addWidget(val, row, 2)
            self.grid.addWidget(delta, row, 3)
            self._sliders.append(s)
            self._value_labels.append(val)
            self._delta_labels.append(delta)
        # sliders/labels are stored in display order; map back with self._order
        self._order = order
        self._cands = [np.array([])] * len(net.elements)
        self._rebuild_ranges(current=current)
        for s in self._sliders:
            s.valueChanged.connect(self._on_slider)

    def values(self) -> List[float]:
        """Current slider values in element order (load → source)."""
        out = list(getattr(self, "_all_current", []))
        for k, i in enumerate(self._order):
            out[i] = float(self._cands[i][self._sliders[k].value()])
        return out

    def show_values(self, net: MatchNetwork) -> None:
        """Move the sliders to ``net``'s values without emitting (used when the
        values were changed elsewhere, e.g. by dragging a node).  Labels show
        the exact values even if they fall between slider steps."""
        if self._net is None or not self._sliders:
            return
        vals = [e.tune_value(net.f0) for e in net.elements]
        self._all_current = list(vals)
        for k, i in enumerate(self._order):
            s = self._sliders[k]
            c = self._cands[i]
            s.blockSignals(True)
            s.setValue(int(np.argmin(np.abs(np.log(c / vals[i])))))
            s.blockSignals(False)
            e = self._net.elements[i]
            self._value_labels[k].setText(e.tune_str(vals[i]))
            d = (vals[i] / self._base[i] - 1) * 100
            self._delta_labels[k].setText("0.0 %" if abs(d) < 0.05 else f"{d:+.1f} %")

    def slider(self, display_index: int) -> QSlider:
        return self._sliders[display_index]

    # ------------------------------------------------------------ internals
    def _clear(self) -> None:
        while self.grid.count():
            w = self.grid.takeAt(0).widget()
            if w is not None:
                w.hide()               # deleteLater alone leaves it painted until the
                w.setParent(None)      # event loop runs, overlapping the new rows
                w.deleteLater()
        self._sliders, self._value_labels, self._delta_labels = [], [], []
        self._order = []

    def _rebuild_ranges(self, *_, current: Optional[List[float]] = None) -> None:
        if self._net is None or not self._sliders:
            return
        if current is None:
            current = self.values()
        span = SPANS[self.span.currentText()]
        for k, i in enumerate(self._order):
            c = candidate_values(self._base[i], span, self._series[i])
            if self._net.elements[i].is_distributed:      # keep θ inside (0, π)
                c = c[(c > 1e-3) & (c < math.pi - 1e-3)] if np.any((c > 1e-3) & (c < math.pi - 1e-3)) else c
            self._cands[i] = c
            s = self._sliders[k]
            s.blockSignals(True)
            s.setRange(0, len(c) - 1)
            s.setPageStep(max(1, len(c) // 10))
            s.setValue(int(np.argmin(np.abs(np.log(c / current[i])))))
            s.blockSignals(False)
        self._refresh_labels()
        # values may have been clamped by a narrower range
        if any(not math.isclose(a, b, rel_tol=1e-9) for a, b in zip(self.values(), current)):
            self.valuesChanged.emit(self.values())

    def _refresh_labels(self) -> None:
        vals = self.values()
        for k, i in enumerate(self._order):
            e = self._net.elements[i]
            self._value_labels[k].setText(e.tune_str(vals[i]))
            d = (vals[i] / self._base[i] - 1) * 100
            self._delta_labels[k].setText("0.0 %" if abs(d) < 0.05 else f"{d:+.1f} %")

    def _on_slider(self, *_):
        self._refresh_labels()
        self.valuesChanged.emit(self.values())
