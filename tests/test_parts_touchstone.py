import math

import numpy as np
import pytest

from matchnet.networks import design_l, design_pi
from matchnet.parts import E_SERIES, bracket, nearest, realise
from matchnet.touchstone import TouchstoneError, parse_s1p, write_s1p

F0 = 100e6


# ----------------------------------------------------------------- E series
def test_series_sizes():
    for name, n in [("E6", 6), ("E12", 12), ("E24", 24), ("E48", 48), ("E96", 96), ("E192", 192)]:
        assert len(E_SERIES[name]) == n
    assert E_SERIES["E96"][:4] == [1.0, 1.02, 1.05, 1.07]


def test_bracket_and_nearest():
    assert bracket(55.7e-9, "E12") == pytest.approx([47e-9, 56e-9])
    assert nearest(55.7e-9, "E12") == pytest.approx(56e-9)
    assert bracket(4.7e-12, "E12") == pytest.approx([4.7e-12])       # exact hit
    assert bracket(9.5e-12, "E6") == pytest.approx([6.8e-12, 10e-12])  # crosses decade


# ----------------------------------------------------------------- losses
def test_lossless_ideal_has_unity_gain():
    for n in design_pi(50, 10 - 15j, F0, 3):
        assert n.transducer_gain() == pytest.approx(1.0, abs=1e-9)
        lo = n.losses_db()
        assert lo["total"] == pytest.approx(0, abs=1e-8)


def test_component_q_dissipation_matches_theory():
    # 50 -> 200 ohm L match, Q_network = sqrt(3).  With an inductor of
    # unloaded Q = Qu in a low-Q section, dissipation ≈ 10log(1 + Qn/Qu).
    net = [n for n in design_l(50, 200, F0) if n.response_type == "Low-pass"][0]
    real = realise(net, q_l=100)
    lo = real.losses_db()
    assert lo["dissipative"] > 0
    assert lo["dissipative"] == pytest.approx(10 * math.log10(1 + math.sqrt(3) / 100), rel=0.05)
    assert lo["mismatch"] < 0.01


def test_lossy_path_still_starts_at_load():
    net = realise(design_l(50, 10 - 15j, F0)[0], q_l=30, q_c=200)
    p = net.path()
    assert p[0][0] == pytest.approx(net.zl)
    assert p[-1][-1] == pytest.approx(net.zin())


def test_optimised_snapping_beats_nearest():
    worse = 0
    for zl in [10 - 15j, 200 + 75j, 33 + 12j, 7 + 3j]:
        for net in design_pi(50, zl, F0, 4):
            a = realise(net, "E12", "E12", optimise=False).transducer_gain()
            b = realise(net, "E12", "E12", optimise=True).transducer_gain()
            assert b >= a - 1e-12
            worse += b > a + 1e-6
    assert worse > 0   # the optimiser actually helps somewhere


def test_realise_keeps_ideal_reference_and_types():
    net = design_l(50, 10 - 15j, F0)[0]
    real = realise(net, "E24", "E24", q_l=50, q_c=300)
    assert real.ideal is net
    assert [e.component_type for e in real.elements] == [e.component_type for e in net.elements]
    again = realise(real, "Exact", "Exact")       # re-realising starts from the ideal
    assert again.transducer_gain() == pytest.approx(1.0)


# ----------------------------------------------------------------- touchstone
S1P_MA = """! test
# MHz S MA R 50
100 0.5 -90
200 0.2 45
"""


def test_parse_ma():
    m = parse_s1p(S1P_MA)
    g = 0.5 * np.exp(-1j * math.pi / 2)
    assert m.freqs[0] == 100e6
    assert m(100e6) == pytest.approx(50 * (1 + g) / (1 - g))
    assert math.isnan(m(50e6).real)               # out of range -> NaN
    assert m.in_range(150e6) and not m.in_range(250e6)


@pytest.mark.parametrize("hdr,v1,v2,expect", [
    ("# GHz S DB R 50", -6.0206, 0, 50 * (1 + 0.5) / (1 - 0.5)),
    ("# Hz S RI R 75", 0.2, 0.1, 75 * (1 + 0.2 + 0.1j) / (1 - 0.2 - 0.1j)),
    ("# MHz Z RI R 50", 0.5, -0.2, 25 - 10j),                 # v1 normalised Z
    ("# MHz Y RI R 50", 1.0, 0.0, 50),                        # v1 normalised Y
])
def test_formats(hdr, v1, v2, expect):
    m = parse_s1p(f"{hdr}\n1 {v1} {v2}\n2 {v1} {v2}\n")
    assert m.z[0] == pytest.approx(expect, rel=1e-4)


def test_v2_z_not_normalised():
    txt = "[Version] 2.0\n# MHz Z RI R 50\n[Number of Ports] 1\n[Network Data]\n1 25 -10\n2 25 -10\n[End]\n"
    assert parse_s1p(txt).z[0] == pytest.approx(25 - 10j)


def test_roundtrip(tmp_path):
    f = np.linspace(1e6, 2e6, 11)
    z = 20 + 1j * np.linspace(-30, 30, 11)
    p = tmp_path / "x.s1p"
    write_s1p(str(p), f, z)
    m = parse_s1p(p.read_text())
    assert np.allclose(m(f), z)


def test_bad_files():
    with pytest.raises(TouchstoneError):
        parse_s1p("# MHz S MA R 50\n1 0.5\n")
    with pytest.raises(TouchstoneError):
        parse_s1p("[Number of Ports] 2\n")


def test_network_with_measured_load():
    m = parse_s1p("# MHz Z RI R 1\n50 10 -40\n100 20 -10\n150 30 25\n")
    zl0 = m(F0)
    net = design_l(50, zl0, F0)[0]
    net.load = m
    f = np.array([50e6, F0, 150e6, 300e6])
    g = np.abs(net.gamma(f))
    assert g[1] < 1e-8
    assert np.isnan(g[3])
    assert net.zin(F0) == pytest.approx(50)
