"""Write examples/lpf_150mhz.s2p: a 5-pole Butterworth low-pass filter
(fc = 150 MHz, 50 Ω, inductor Qu 60, capacitor Qu 200), 10–500 MHz, as an
example two-port for Manual mode's S-parameter block."""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from matchnet.networks import SERIES, SHUNT, Element  # noqa: E402
from matchnet.touchstone import write_s2p  # noqa: E402


def s_of_cascade(els, f, f0, z0=50.0):
    """2-port S of elements listed source (port 1) → load (port 2)."""
    a = b = c = d = None
    for e in els:
        ea, eb, ec, ed = e.abcd(f, f0)
        if a is None:
            a, b, c, d = ea, eb, ec, ed
        else:
            a, b, c, d = a * ea + b * ec, a * eb + b * ed, c * ea + d * ec, c * eb + d * ed
    den = a + b / z0 + c * z0 + d
    s = np.empty((len(f), 2, 2), complex)
    s[:, 0, 0] = (a + b / z0 - c * z0 - d) / den
    s[:, 0, 1] = 2 * (a * d - b * c) / den
    s[:, 1, 0] = 2 / den
    s[:, 1, 1] = (-a + b / z0 - c * z0 + d) / den
    return s


def main(path):
    fc, z0 = 150e6, 50.0
    wc = 2 * math.pi * fc
    g = [2 * math.sin((2 * k - 1) * math.pi / 10) for k in range(1, 6)]   # Butterworth n = 5
    els = []
    for k, gk in enumerate(g):
        if k % 2 == 0:                                  # shunt C, series L, shunt C, …
            e = Element(SHUNT, gk / (z0 * wc) * wc)     # B at fc = ωc·C
            e = e.with_part(gk / (z0 * wc), 200.0)
        else:
            e = Element(SERIES, gk * z0)                # X at fc = ωc·L
            e = e.with_part(gk * z0 / wc, 60.0)
        els.append(e)
    f = np.linspace(10e6, 500e6, 491)
    write_s2p(path, f, s_of_cascade(els, f, fc, z0),
              comment="5-pole Butterworth low-pass, fc 150 MHz, 50 ohm (C-L-C-L-C)\n"
                      "inductor Qu 60, capacitor Qu 200 -- Matchnet example two-port")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else
         os.path.join(os.path.dirname(__file__), "..", "examples", "lpf_150mhz.s2p"))
