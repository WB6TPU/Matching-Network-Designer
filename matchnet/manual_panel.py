"""Parts editor for manual networks (Qt).

A table of parts listed source (top) → load (bottom).  Each row has a type
selector, the value (L / C with engineering prefixes, θ in degrees, a
transformer's turns ratio, or an S-parameter block's .s2p file), Zc for
lines and stubs (the impedance ratio of a transformer, the "flip" box of an
S-parameter block), and an "Opt" check box (vary during band optimisation).  Buttons add, move, remove, clear, open and save parts.

Signals
    partsChanged()   the parts list changed (structure or a value)
"""
from __future__ import annotations

import copy
import math
import os
import re
from typing import List, Optional

from PySide6.QtCore import QEvent, QObject, Qt, QTimer, Signal
from PySide6.QtGui import QValidator
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QComboBox, QDoubleSpinBox,
                               QFileDialog, QHBoxLayout, QHeaderView, QLabel, QMessageBox,
                               QPushButton, QTableWidget, QVBoxLayout, QWidget)

from .manual import (PART_TYPES, ManualError, Part, convert_part, default_part, load_block,
                     parts_from_json, parts_to_json)
from .rf import eng

_SI = {"f": 1e-15, "p": 1e-12, "n": 1e-9, "u": 1e-6, "µ": 1e-6, "m": 1e-3, "": 1.0,
       "k": 1e3, "M": 1e6, "G": 1e9}
_ENG_RX = re.compile(r"^\s*(\d*\.?\d*(?:[eE][+-]?\d+)?)\s*([fpnuµmkMG]?)\s*([A-Za-zΩ°]*)\s*$")


def parse_eng(text: str) -> Optional[float]:
    """'4.7n', '4.7 nH', '33p', '1e-9' → value in SI units (None if invalid)."""
    m = _ENG_RX.match(text.replace(",", "."))
    if not m or not m.group(1) or m.group(1) in (".", "e", "E"):
        return None
    try:
        return float(m.group(1)) * _SI[m.group(2)]
    except ValueError:
        return None


class EngSpin(QDoubleSpinBox):
    """Spin box for an SI value shown with an engineering prefix (e.g.
    '33.2 pF').  Typing accepts '33p', '4.7 n', '1e-9'.  Arrows step ±1 %
    (Page Up/Down ±10 %).  Ignores the mouse wheel unless it has focus, so
    scrolling the table does not change values."""

    def __init__(self, unit: str, lo: float = 1e-18, hi: float = 1e3, parent=None):
        super().__init__(parent)
        self._unit = unit
        self.setDecimals(30)
        self.setRange(lo, hi)
        self.setKeyboardTracking(False)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMinimumWidth(96)

    def textFromValue(self, v: float) -> str:
        return eng(v, self._unit, 4)

    def valueFromText(self, text: str) -> float:
        v = parse_eng(text)
        return self.value() if v is None else v

    def validate(self, text: str, pos: int):
        if parse_eng(text) is not None:
            return QValidator.Acceptable, text, pos
        if _ENG_RX.match(text.replace(",", ".")) or not text.strip():
            return QValidator.Intermediate, text, pos
        return QValidator.Invalid, text, pos

    def stepBy(self, steps: int) -> None:
        self.setValue(self.value() * 1.01 ** steps)
        self.selectAll()

    def wheelEvent(self, event):
        if self.hasFocus():
            super().wheelEvent(event)
        else:
            event.ignore()


_RATIO_RX = re.compile(r"^\s*(\d*\.?\d+(?:[eE][+-]?\d+)?)\s*(?::\s*(\d*\.?\d+(?:[eE][+-]?\d+)?))?\s*$")


def parse_ratio(text: str) -> Optional[float]:
    """'2', '2 : 1', '1:4', '0.5' → n = N_source / N_load (None if invalid)."""
    m = _RATIO_RX.match(text.replace(",", "."))
    if not m:
        return None
    a = float(m.group(1))
    b = float(m.group(2)) if m.group(2) else 1.0
    return a / b if a > 0 and b > 0 else None


class RatioSpin(QDoubleSpinBox):
    """Turns ratio n shown as 'n : 1'.  Typing accepts '2', '2:1' or '1:4'
    (= 0.25 : 1).  Arrows step ±1 %."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setDecimals(30)
        self.setRange(1e-3, 1e3)
        self.setKeyboardTracking(False)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMinimumWidth(96)
        self.setToolTip("Turns ratio N_source : N_load. Type 2, 2:1 or 1:4. "
                        "Seen from the source an impedance becomes n²·Z.")

    def textFromValue(self, v: float) -> str:
        return f"{v:.4g} : 1"

    def valueFromText(self, text: str) -> float:
        v = parse_ratio(text)
        return self.value() if v is None else v

    def validate(self, text: str, pos: int):
        if parse_ratio(text) is not None:
            return QValidator.Acceptable, text, pos
        if re.match(r"^[\d.,:\seE+-]*$", text):
            return QValidator.Intermediate, text, pos
        return QValidator.Invalid, text, pos

    def stepBy(self, steps: int) -> None:
        self.setValue(self.value() * 1.01 ** steps)
        self.selectAll()

    def wheelEvent(self, event):
        if self.hasFocus():
            super().wheelEvent(event)
        else:
            event.ignore()


class _FocusRow(QObject):
    """Selects a widget's table row when the widget gets focus."""

    def __init__(self, table: QTableWidget):
        super().__init__(table)
        self._table = table

    def eventFilter(self, obj, ev):
        if ev.type() == QEvent.FocusIn:
            row = obj.property("row")
            if row is not None and self._table.currentRow() != row:
                self._table.selectRow(int(row))
        elif ev.type() == QEvent.Wheel and not obj.hasFocus():
            QApplication.sendEvent(self._table.verticalScrollBar(), ev)   # scroll the table instead
            return True
        return False


def _no_wheel_spin(lo: float, hi: float, decimals: int, suffix: str, step: float) -> QDoubleSpinBox:
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(decimals)
    s.setSuffix(suffix)
    s.setSingleStep(step)
    s.setKeyboardTracking(False)
    s.setFocusPolicy(Qt.StrongFocus)
    return s


class ManualPanel(QWidget):
    partsChanged = Signal()

    COLS = ("Part", "Value", "Zc", "Opt")

    def __init__(self, parent=None):
        super().__init__(parent)
        self._parts: List[Part] = []
        self._f0 = 100e6
        self._z0 = 50.0
        self._value_w: list = []
        self._zc_w: list = []
        self._vary_w: list = []

        v = QVBoxLayout(self)
        v.setContentsMargins(4, 4, 4, 4)
        v.setSpacing(4)
        add_row = QHBoxLayout()
        self.add_type = QComboBox()
        for key, (label, *_rest) in PART_TYPES.items():
            self.add_type.addItem(label, key)
        self.add_btn = QPushButton("Add")
        self.add_btn.setToolTip("Insert the part below the selected row (or at the load end)")
        self.add_btn.clicked.connect(lambda: self.add_part(self.add_type.currentData()))
        add_row.addWidget(self.add_type, 1)
        add_row.addWidget(self.add_btn)
        v.addLayout(add_row)

        self.table = QTableWidget(0, len(self.COLS))
        self.table.setHorizontalHeaderLabels(self.COLS)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.verticalHeader().setDefaultSectionSize(28)
        self.table.verticalHeader().setToolTip("Matches the schematic designators")
        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.Stretch)
        for c in (1, 2):
            hdr.setSectionResizeMode(c, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeToContents)
        self.table.horizontalHeaderItem(3).setToolTip("Let the band optimiser vary this part")
        self.table.itemSelectionChanged.connect(self._update_buttons)
        self._focus = _FocusRow(self.table)
        v.addWidget(self.table, 1)

        self.hint = QLabel("Row 1 is at the source. Type values like 4.7n or 33p (arrows step 1 %), "
                           "a turns ratio like 2:1 or 1:4.")
        self.hint.setWordWrap(True)
        self.hint.setStyleSheet("color: #7b8794;")
        v.addWidget(self.hint)

        btns = QHBoxLayout()
        self.up_btn = QPushButton("▲")
        self.down_btn = QPushButton("▼")
        self.up_btn.setToolTip("Move toward the source")
        self.down_btn.setToolTip("Move toward the load")
        self.del_btn = QPushButton("Remove")
        self.clear_btn = QPushButton("Clear")
        self.open_btn = QPushButton("Open…")
        self.save_btn = QPushButton("Save…")
        for b in (self.up_btn, self.down_btn):
            b.setFixedWidth(34)
        self.up_btn.clicked.connect(lambda: self.move_selected(-1))
        self.down_btn.clicked.connect(lambda: self.move_selected(+1))
        self.del_btn.clicked.connect(self.remove_selected)
        self.clear_btn.clicked.connect(self.clear)
        self.open_btn.clicked.connect(self.open_file)
        self.save_btn.clicked.connect(self.save_file)
        for b in (self.up_btn, self.down_btn, self.del_btn, self.clear_btn):
            btns.addWidget(b)
        btns.addStretch(1)
        btns.addWidget(self.open_btn)
        btns.addWidget(self.save_btn)
        v.addLayout(btns)
        self._rebuild()

    # ------------------------------------------------------------ public
    def set_context(self, f0: float, z0: float) -> None:
        """Frequency and reference impedance used for new parts' defaults."""
        self._f0, self._z0 = float(f0), float(z0)

    def parts(self) -> List[Part]:
        return copy.deepcopy(self._parts)

    def set_parts(self, parts: List[Part], emit: bool = True) -> None:
        self._parts = copy.deepcopy(list(parts))
        self._rebuild()
        if emit:
            self.partsChanged.emit()

    def show_values(self, parts: List[Part]) -> None:
        """Update the values shown (same structure) without emitting, e.g.
        after a slider move or node drag changed them."""
        if len(parts) != len(self._parts) or any(a.key != b.key for a, b in zip(parts, self._parts)):
            self.set_parts(parts, emit=False)
            return
        self._parts = copy.deepcopy(list(parts))
        for i, p in enumerate(self._parts):
            self._fill_row_values(i, p)

    def selected_row(self) -> int:
        rows = self.table.selectionModel().selectedRows()
        return rows[0].row() if rows else -1

    def add_part(self, key: str, path: Optional[str] = None) -> None:
        """Insert a part below the selected row.  An S-parameter block needs its
        .s2p file: ``path``, or one chosen in a file dialog (cancel adds nothing)."""
        row = self.selected_row()
        at = row + 1 if row >= 0 else len(self._parts)
        p = default_part(key, self._f0, self._z0)
        if p.is_sparam:
            p.path = path or self._ask_s2p()
            if not p.path or not self._check_block(p.path):
                return
        self._parts.insert(at, p)
        self._rebuild(select=at)
        self.partsChanged.emit()

    def set_block_file(self, i: int, path: Optional[str] = None) -> bool:
        """Point S-parameter block ``i`` at a .s2p file (dialog when no path)."""
        if not (0 <= i < len(self._parts)) or not self._parts[i].is_sparam:
            return False
        path = path or self._ask_s2p(self._parts[i].path)
        if not path or not self._check_block(path):
            return False
        self._parts[i].path = path
        self._rebuild(select=i)
        self.partsChanged.emit()
        return True

    def _ask_s2p(self, start: str = "") -> str:
        path, _ = QFileDialog.getOpenFileName(
            self, "S-parameter block: open a two-port Touchstone file",
            os.path.dirname(start) if start else "",
            "Touchstone two-port (*.s2p *.S2P);;All files (*)")
        return path

    def _check_block(self, path: str) -> bool:
        try:
            load_block(path)
        except ManualError as exc:
            QMessageBox.critical(self, "S-parameter block", str(exc))
            return False
        return True

    def remove_selected(self) -> None:
        row = self.selected_row()
        if row < 0:
            return
        del self._parts[row]
        self._rebuild(select=min(row, len(self._parts) - 1))
        self.partsChanged.emit()

    def move_selected(self, step: int) -> None:
        row = self.selected_row()
        to = row + step
        if row < 0 or not (0 <= to < len(self._parts)):
            return
        self._parts[row], self._parts[to] = self._parts[to], self._parts[row]
        self._rebuild(select=to)
        self.partsChanged.emit()

    def clear(self) -> None:
        if self._parts:
            self._parts = []
            self._rebuild()
            self.partsChanged.emit()

    def open_file(self, path: Optional[str] = None) -> bool:
        if not path:
            path, _ = QFileDialog.getOpenFileName(self, "Open manual network", "",
                                                  "Matchnet manual network (*.json);;All files (*)")
        if not path:
            return False
        try:
            with open(path, encoding="utf-8") as fh:
                parts = parts_from_json(fh.read(), os.path.dirname(os.path.abspath(path)))
        except (OSError, ManualError) as exc:
            QMessageBox.critical(self, "Manual network", f"Could not open the file:\n{exc}")
            return False
        self.set_parts(parts)
        return True

    def save_file(self, path: Optional[str] = None) -> bool:
        if not path:
            path, _ = QFileDialog.getSaveFileName(self, "Save manual network", "manual_network.json",
                                                  "Matchnet manual network (*.json)")
        if not path:
            return False
        try:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(parts_to_json(self._parts, self._f0))
        except OSError as exc:
            QMessageBox.critical(self, "Manual network", f"Could not save the file:\n{exc}")
            return False
        return True

    # ------------------------------------------------------------ internals
    def _rebuild(self, select: Optional[int] = None) -> None:
        t = self.table
        t.blockSignals(True)
        t.setRowCount(0)
        self._value_w, self._zc_w, self._vary_w = [], [], []
        t.setRowCount(len(self._parts))
        for i, p in enumerate(self._parts):
            kind = QComboBox()
            for key, (label, *_rest) in PART_TYPES.items():
                kind.addItem(label, key)
            kind.setCurrentIndex(list(PART_TYPES).index(p.key))
            # deferred: the rebuild deletes this combo box, so not from inside its own signal
            kind.currentIndexChanged.connect(
                lambda _ix, i=i, w=kind: QTimer.singleShot(0, lambda: self._type_changed(i, w.currentData())))
            if p.is_lumped:
                val = EngSpin("H" if p.is_inductor else "F")
                val.valueChanged.connect(lambda x, i=i: self._set(i, "value", x))
                zc = QLabel("—")
                zc.setAlignment(Qt.AlignCenter)
                zc.setStyleSheet("color: #9aa5b1;")
            elif p.is_transformer:
                val = RatioSpin()
                val.valueChanged.connect(lambda x, i=i: self._set(i, "value", x))
                zc = QLabel()
                zc.setAlignment(Qt.AlignCenter)
                zc.setStyleSheet("color: #52606d;")
                zc.setToolTip("Impedance ratio n²: seen from the source, Z becomes n²·Z")
            elif p.is_sparam:
                val = QPushButton()
                val.setToolTip("Two-port Touchstone file; click to choose another")
                val.clicked.connect(lambda _c=False, i=i: self.set_block_file(i))
                zc = QCheckBox("flip")
                zc.setToolTip("Turn the block round: port 2 toward the source")
                zc.toggled.connect(lambda on, i=i: self._set(i, "flip", bool(on)))
            else:
                val = _no_wheel_spin(0.1, 720.0, 2, " °", 1.0)
                val.setToolTip("Electrical length at f₀")
                val.valueChanged.connect(lambda x, i=i: self._set(i, "theta_deg", x))
                zc = _no_wheel_spin(1.0, 1000.0, 2, " Ω", 1.0)
                zc.setToolTip("Characteristic impedance")
                zc.valueChanged.connect(lambda x, i=i: self._set(i, "zc", x))
            vary = QCheckBox()
            vary.setToolTip("Let the band optimiser vary this part")
            vary.toggled.connect(lambda on, i=i: self._set(i, "vary", bool(on)))
            if p.is_sparam:                       # measured data: never varied
                vary.setEnabled(False)
                vary.setToolTip("An S-parameter block is used as measured; it is never varied")
            box = QWidget()
            hb = QHBoxLayout(box)
            hb.setContentsMargins(6, 0, 0, 0)
            hb.addWidget(vary)
            for w in (kind, val, zc, vary):
                w.setProperty("row", i)
                w.installEventFilter(self._focus)
            col = ("#7c3aed" if (p.is_transformer or p.is_sparam) else "#0f766e" if not p.is_lumped
                   else ("#c2410c" if p.is_inductor else "#1d4ed8"))
            kind.setStyleSheet(f"QComboBox {{ color: {col}; font-weight: bold; }}")
            t.setCellWidget(i, 0, kind)
            t.setCellWidget(i, 1, val)
            t.setCellWidget(i, 2, zc)
            t.setCellWidget(i, 3, box)
            self._value_w.append(val)
            self._zc_w.append(zc)
            self._vary_w.append(vary)
            self._fill_row_values(i, p)
        t.blockSignals(False)
        if select is not None and 0 <= select < len(self._parts):
            t.selectRow(select)
        self.hint.setVisible(True)
        self._update_buttons()

    def _fill_row_values(self, i: int, p: Part) -> None:
        val, zc, vary = self._value_w[i], self._zc_w[i], self._vary_w[i]
        for w in (val, zc, vary):
            w.blockSignals(True)
        if p.is_lumped:
            val.setValue(p.value)
        elif p.is_transformer:
            val.setValue(p.value)
            zc.setText(f"Z×{p.value ** 2:.3g}")
        elif p.is_sparam:
            name = os.path.basename(p.path) if p.path else "Choose .s2p…"
            val.setText(name if len(name) <= 18 else name[:16] + "…")
            val.setToolTip(p.path or "Choose a two-port Touchstone file")
            zc.setChecked(p.flip)
        else:
            val.setValue(p.theta_deg)
            zc.setValue(p.zc)
        vary.setChecked(p.vary and not p.is_sparam)
        for w in (val, zc, vary):
            w.blockSignals(False)

    def _set(self, i: int, attr: str, value) -> None:
        if i < len(self._parts):
            if isinstance(value, float) and not math.isfinite(value):
                return
            setattr(self._parts[i], attr, value)
            if self._parts[i].is_transformer and attr == "value" and i < len(self._zc_w):
                self._zc_w[i].setText(f"Z×{value ** 2:.3g}")
            self.partsChanged.emit()

    def _type_changed(self, i: int, key: str, path: Optional[str] = None) -> None:
        if i < len(self._parts) and key != self._parts[i].key:
            new = convert_part(self._parts[i], key, self._f0, self._z0)
            if new.is_sparam:                     # needs its file; cancel keeps the old part
                new.path = path or self._ask_s2p()
                if not new.path or not self._check_block(new.path):
                    self._rebuild(select=i)
                    return
            self._parts[i] = new
            self._rebuild(select=i)
            self.partsChanged.emit()

    def _update_buttons(self) -> None:
        row = self.selected_row()
        n = len(self._parts)
        self.up_btn.setEnabled(row > 0)
        self.down_btn.setEnabled(0 <= row < n - 1)
        self.del_btn.setEnabled(row >= 0)
        self.clear_btn.setEnabled(n > 0)
        self.save_btn.setEnabled(n > 0)
