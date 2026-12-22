"""Microstrip calculator dialog: Zc ↔ width, εeff, loss and physical length."""
from __future__ import annotations

import math

from PySide6.QtWidgets import (QDialog, QDoubleSpinBox, QFormLayout, QGroupBox,
                               QLabel, QVBoxLayout)

from .linebase import C0, LineModel
from .rf import eng


def _spin(v, lo, hi, dec, suffix="", step=1.0):
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(dec)
    s.setValue(v)
    s.setSingleStep(step)
    s.setKeyboardTracking(False)
    if suffix:
        s.setSuffix(suffix)
    return s


class MicrostripCalculator(QDialog):
    def __init__(self, sub: LineModel, f0: float, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"{sub.label} calculator")
        self.sub = sub
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel(f"<b>{sub.describe()}</b>, tan δ {sub.tand:g}, σ {sub.sigma / 1e6:g} MS/m"))
        form = QFormLayout()
        self.freq = _spin(f0 / 1e6, 1e-3, 1e6, 3, " MHz", 10)
        form.addRow("Frequency", self.freq)
        lay.addLayout(form)

        dn = sub.dim_name
        dim_label = "Inner diameter d" if dn == "d" else "Strip width w"
        syn = QGroupBox(f"Synthesis: Zc → {dn}")
        sf = QFormLayout(syn)
        self.zc_in = _spin(50.0, 1.0, 500.0, 2, " Ω")
        self.deg_in = _spin(90.0, 0.0, 3600.0, 2, " °", 5)
        self.syn_out = QLabel()
        sf.addRow("Characteristic impedance", self.zc_in)
        sf.addRow("Electrical length", self.deg_in)
        sf.addRow(self.syn_out)
        lay.addWidget(syn)

        ana = QGroupBox(f"Analysis: {dn} → Zc")
        af = QFormLayout(ana)
        self.w_in = _spin(3.0, 0.001, 1000.0, 4, " mm", 0.1)
        self.ana_out = QLabel()
        af.addRow(dim_label, self.w_in)
        self._dn = dn
        af.addRow(self.ana_out)
        lay.addWidget(ana)

        for w in (self.freq, self.zc_in, self.deg_in, self.w_in):
            w.valueChanged.connect(self.recalc)
        self.recalc()
        self.resize(460, 380)

    def _describe(self, w: float, f: float) -> str:
        zc = float(self.sub.zc(w, f))
        z0, e0 = self.sub.static(w)
        ef = float(self.sub.eeff(w, f))
        ac, ad = self.sub.alpha(w, f)
        lam = C0 / (f * math.sqrt(ef))
        return (f"Zc(f) = {zc:.3f} Ω   (static {float(z0):.3f} Ω)<br>"
                f"εeff(f) = {ef:.4f}   (static {float(e0):.4f})<br>"
                f"λ_guide = {eng(lam, 'm')}<br>"
                f"Loss: conductor {float(ac) * 8.686 / 100:.4f} dB/cm, "
                f"dielectric {float(ad) * 8.686 / 100:.4f} dB/cm<br>"
                f"Open-end extension Δl = {eng(self.sub.open_end_dl(w, f), 'm')}")

    def recalc(self, *_):
        f = self.freq.value() * 1e6
        w = self.sub.width_for_zc(self.zc_in.value(), f)
        length = self.sub.length_for_theta(w, math.radians(self.deg_in.value()), f)
        warn = ""
        if abs(float(self.sub.zc(w, f)) - self.zc_in.value()) > 0.01 * self.zc_in.value():
            warn = "<br><span style='color:#b91c1c'>Outside the realisable range on this substrate.</span>"
        elif w < 0.1e-3:
            warn = "<br><span style='color:#b45309'>Below 0.1 mm — hard to manufacture.</span>"
        self.syn_out.setText(f"<b>{self._dn} = {w * 1e3:.4f} mm</b>, length = {length * 1e3:.3f} mm<br>"
                             + self._describe(w, f) + warn)
        self.ana_out.setText(self._describe(self.w_in.value() * 1e-3, f))
