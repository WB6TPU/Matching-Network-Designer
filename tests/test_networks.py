import math

import numpy as np
import pytest

from matchnet.networks import (MatchingError, design, design_l, design_pi,
                               design_t, min_q)

F0 = 100e6

CASES = [
    (50, 50 + 0j),
    (50, 10 - 15j),
    (50, 200 + 75j),
    (50, 25 + 40j),
    (12.5 + 5j, 75 - 30j),
    (300 - 100j, 8 + 2j),
    (50, 50 + 50j),
]


def _assert_matched(net):
    zin = net.zin()
    assert abs(zin - net.zs.conjugate()) < 1e-6 * abs(net.zs), (net.label, zin)
    assert abs(net.gamma()) < 1e-8


@pytest.mark.parametrize("zs,zl", CASES)
def test_l_networks_match(zs, zl):
    nets = design_l(zs, zl, F0)
    assert 1 <= len(nets) <= 4
    for n in nets:
        assert len(n.elements) <= 2
        _assert_matched(n)


@pytest.mark.parametrize("zs,zl", CASES)
@pytest.mark.parametrize("topo", ["Pi", "T"])
def test_pi_t_networks_match(zs, zl, topo):
    q = min_q(complex(zs), complex(zl), topo) + 2.0
    nets = design(topo, zs, zl, F0, q)
    assert nets
    for n in nets:
        assert len(n.elements) <= 3
        _assert_matched(n)


def test_q_below_minimum_rejected():
    with pytest.raises(MatchingError):
        design_pi(50, 5, F0, q=1.0)       # needs Q >= 3
    with pytest.raises(MatchingError):
        design_t(50, 5, F0, q=1.0)


def test_real_l_textbook():
    # 50 -> 200 ohm: Q = sqrt(3); series X = Q*Rs, shunt B = Q/Rl
    nets = design_l(50, 200, F0)
    q = math.sqrt(3)
    lowpass = [n for n in nets if n.response_type == "Low-pass"][0]
    series = [e for e in lowpass.elements if e.kind == "series"][0]
    shunt = [e for e in lowpass.elements if e.kind == "shunt"][0]
    assert series.value == pytest.approx(q * 50)
    assert shunt.value == pytest.approx(q / 200)
    assert lowpass.q == pytest.approx(q)


def test_frequency_response_only_matched_at_f0():
    net = design_l(50, 10, F0)[0]
    f = np.array([0.5 * F0, F0, 2 * F0])
    g = np.abs(net.gamma(f))
    assert g[1] < 1e-8 and g[0] > 0.1 and g[2] > 0.1
    lo, hi = net.bandwidth(10)
    assert lo < F0 < hi


def test_component_values():
    net = design_l(50, 200, F0)[0]
    for e in net.elements:
        w = 2 * math.pi * F0
        v = e.component_value(F0)
        if e.kind == "series":
            x = w * v if e.is_inductor else -1 / (w * v)
            assert x == pytest.approx(e.value)
        else:
            b = -1 / (w * v) if e.is_inductor else w * v
            assert b == pytest.approx(e.value)


def test_path_ends_at_zin():
    for n in design_pi(50, 10 - 15j, F0, 3.0):
        p = n.path()
        assert p[0][0] == pytest.approx(n.zl)
        assert p[-1][-1] == pytest.approx(n.zin())


def test_invalid_inputs():
    with pytest.raises(MatchingError):
        design_l(50, -5, F0)
    with pytest.raises(MatchingError):
        design_l(50, 50, 0)
