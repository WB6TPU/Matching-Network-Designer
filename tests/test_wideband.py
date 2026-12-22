import math

import numpy as np
import pytest

from matchnet.networks import OPEN, SHORT, Element, MatchingError, design
from matchnet.optimizer import BandSpec, band_metrics
from matchnet.wideband import (line_to_real, line_transform, qw_impedances, real_to_target)

F0 = 100e6
CASES = [(50, 10 - 15j), (50, 200 + 75j), (50, 25 + 40j), (12.5 + 5j, 75 - 30j), (300 - 100j, 8 + 2j)]


# ---------------------------------------------------------------- elements
def test_quarter_wave_line_inverts():
    e = Element.line(50, math.pi / 2)
    assert e.apply(100 + 0j, None, F0) == pytest.approx(25)
    assert e.apply(100 + 0j, 2 * F0, F0) == pytest.approx(100)        # λ/2 at 2·f0


def test_line_abcd_consistent_with_apply():
    e = Element.line(75, 0.7)
    a, b, c, d = e.abcd(None, F0)
    z = 20 - 35j
    assert (a * z + b) / (c * z + d) == pytest.approx(e.apply(z, None, F0))
    assert a * d - b * c == pytest.approx(1)                          # reciprocal


@pytest.mark.parametrize("term,expect", [(OPEN, lambda t: 1j * math.tan(t) / 60),
                                         (SHORT, lambda t: -1j / (60 * math.tan(t)))])
def test_stub_admittance(term, expect):
    e = Element.shunt_stub(60, 0.6, term)
    y = 1 / e.z_component(None, F0)
    assert y == pytest.approx(expect(0.6))
    assert e.value == pytest.approx(y.imag)


def test_line_helpers():
    for z in [10 - 15j, 200 + 75j, 33 + 80j]:
        for th, r in line_to_real(z, 50):
            assert line_transform(z, 50, th) == pytest.approx(r)
        for th, r in real_to_target(z, 50):
            assert line_transform(r, 50, th) == pytest.approx(z)


# ---------------------------------------------------------------- taper maths
def test_binomial_taper():
    z = qw_impedances(50, 100, 2, "Binomial")
    assert z == pytest.approx([50 * 2 ** 0.25, 50 * 2 ** 0.75])


def test_chebyshev_taper_symmetric_and_monotonic():
    z = qw_impedances(10, 50, 4, "Chebyshev", 1.0)
    assert all(a < b for a, b in zip(z, z[1:]))
    ln = np.log([10] + z + [50])
    steps = np.diff(ln)
    assert steps == pytest.approx(steps[::-1], rel=1e-6)              # symmetric


def test_chebyshev_wider_than_binomial():
    spec = BandSpec(60e6, 140e6)
    b = max(band_metrics(n, spec)["worst_rl_db"] for n in design("QWT", 50, 10, F0, n_sections=3))
    c = max(band_metrics(n, spec)["worst_rl_db"] for n in
            design("QWT", 50, 10, F0, n_sections=3, taper="Chebyshev", frac_bw=0.8))
    assert c > b


# ---------------------------------------------------------------- designs
@pytest.mark.parametrize("zs,zl", CASES)
@pytest.mark.parametrize("n,taper", [(1, "Binomial"), (2, "Binomial"), (3, "Chebyshev"), (5, "Chebyshev")])
def test_qwt_exact_at_f0(zs, zl, n, taper):
    nets = design("QWT", zs, zl, F0, n_sections=n, taper=taper, frac_bw=0.6)
    assert nets
    for net in nets:
        assert abs(net.gamma()) < 1e-9
        qw = [e for e in net.elements if abs(e.theta - math.pi / 2) < 1e-12]
        assert len(qw) in (0, n)


@pytest.mark.parametrize("zs,zl", CASES)
@pytest.mark.parametrize("term", ["open", "short", "both"])
def test_stub_exact_at_f0(zs, zl, term):
    try:
        nets = design("Stub", zs, zl, F0, zc_line=30, stub_type=term)
    except MatchingError:
        pytest.skip("single stub infeasible for this Zc (expected for some loads)")
    for net in nets:
        assert abs(net.gamma()) < 1e-9
        for e in net.elements:
            assert 0 <= e.theta < math.pi
            if e.stub:
                assert term in ("both", e.stub)


def test_stub_infeasible_reported():
    with pytest.raises(MatchingError, match="single stub"):
        design("Stub", 12.5 + 5j, 75 - 30j, F0, zc_line=50)


@pytest.mark.parametrize("zs,zl", CASES)
@pytest.mark.parametrize("n", [1, 2, 3, 5])
def test_multi_l_exact_and_low_q(zs, zl, n):
    nets = design("Multi-L", zs, zl, F0, n_sections=n)
    assert nets
    for net in nets:
        assert abs(net.gamma()) < 1e-9
        assert len(net.elements) <= 2 * n
    single = design("L", zs, zl, F0)
    if n > 1:
        assert min(m.node_q() for m in nets) <= min(m.q for m in single) + 1e-9


def test_multi_l_orientation():
    lp = design("Multi-L", 50, 10, F0, n_sections=3, orientation="Low-pass")[0]
    hp = design("Multi-L", 50, 10, F0, n_sections=3, orientation="High-pass")[0]
    assert lp.response_type == "Low-pass" and hp.response_type == "High-pass"


def test_bandwidth_grows_with_sections():
    spec = BandSpec(70e6, 130e6)
    rl = [max(band_metrics(m, spec)["worst_rl_db"] for m in design("Multi-L", 50, 10, F0, n_sections=k))
          for k in (1, 2, 4)]
    assert rl[0] < rl[1] < rl[2]
    rq = [max(band_metrics(m, spec)["worst_rl_db"] for m in design("QWT", 50, 10, F0, n_sections=k))
          for k in (1, 2, 3)]
    assert rq[0] < rq[1] < rq[2]


def test_already_matched():
    for topo in ("Stub", "QWT", "Multi-L"):
        nets = design(topo, 50, 50, F0)
        assert all(abs(n.gamma()) < 1e-12 for n in nets)


def test_distributed_path_ends_at_zin():
    for net in design("QWT", 50, 10 - 15j, F0, n_sections=2) + design("Stub", 50, 10 - 15j, F0):
        p = net.path()
        assert p[0][0] == pytest.approx(net.zl)
        assert p[-1][-1] == pytest.approx(net.zin())
        assert net.transducer_gain() == pytest.approx(1.0)


# ---------------------------------------------------------------- optimiser
from matchnet.optimizer import optimise_band  # noqa: E402


@pytest.mark.parametrize("topo,opts", [("QWT", {"n_sections": 2}), ("QWT", {"n_sections": 3}),
                                       ("Stub", {}), ("Multi-L", {"n_sections": 2})])
def test_optimiser_improves_distributed_and_multisection(topo, opts):
    spec = BandSpec(70e6, 130e6, goal="worst_rl")
    cf = max(band_metrics(m, spec)["worst_rl_db"] for m in design(topo, 50, 10 - 15j, F0, **opts))
    res = optimise_band(topo, 50, 10 - 15j, F0, spec, opts=opts)
    assert res
    assert band_metrics(res[0], spec)["worst_rl_db"] >= cf - 1e-6
    for n in res:
        for e in n.elements:
            if e.is_distributed:
                assert 10.0 - 1e-6 <= e.zc <= 150.0 + 1e-6
                assert 0 < e.theta < math.pi


def test_qwt3_optimised_wideband():
    spec = BandSpec(70e6, 130e6, goal="worst_rl")
    res = optimise_band("QWT", 50, 10 - 15j, F0, spec, opts={"n_sections": 3})
    assert band_metrics(res[0], spec)["worst_rl_db"] > 18


def test_zc_range_respected_and_fixed_zc():
    spec = BandSpec(90e6, 110e6, goal="worst_rl")
    res = optimise_band("Stub", 50, 10 - 15j, F0, spec, opts={"zc_line": 50}, zc_range=None)
    for n in res:
        assert all(e.zc == 50 for e in n.elements)
    res = optimise_band("QWT", 50, 10, F0, spec, opts={"n_sections": 2}, zc_range=(30, 60))
    for n in res:
        assert all(30 - 1e-9 <= e.zc <= 60 + 1e-9 for e in n.elements)
