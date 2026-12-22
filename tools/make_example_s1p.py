"""Generate examples/short_monopole.s1p: a simple antenna-like load
(series R-L-C with frequency-dependent radiation resistance), written in
MHz / S / MA format.  Usage: python tools/make_example_s1p.py"""
import math
import os

import numpy as np

f = np.linspace(50e6, 200e6, 151)
w = 2 * np.pi * f
f_res = 125e6
r = 2.0 + 25.0 * (f / f_res) ** 2          # loss + radiation resistance
L = 180e-9
C = 1 / ((2 * np.pi * f_res) ** 2 * L)
z = r + 1j * (w * L - 1 / (w * C))
s = (z - 50) / (z + 50)

out = os.path.join(os.path.dirname(__file__), "..", "examples", "short_monopole.s1p")
os.makedirs(os.path.dirname(out), exist_ok=True)
with open(out, "w") as fh:
    fh.write("! Example one-port load for Matching Network Designer\n")
    fh.write("! Synthetic short-monopole-like antenna, series resonance ~125 MHz\n")
    fh.write("# MHz S MA R 50\n")
    for fi, si in zip(f, s):
        fh.write(f"{fi / 1e6:10.4f}  {abs(si):.6f}  {math.degrees(np.angle(si)):10.4f}\n")
print("wrote", os.path.normpath(out))
