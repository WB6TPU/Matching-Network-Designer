import numpy as np
import pytest

from matchnet.networks import MatchingError, design
from matchnet.optimizer import BandSpec, band_metrics, optimise_band
from matchnet.parts import E_SERIES, realise
from matchnet.touchstone import parse_s1p

F0 = 100e6
ZL = 10 - 15j


def _best_baseline(topo, spec, **kw):
    q = None if topo == "L" else 3.0
    nets = [realise(n, **kw) for n in design(topo, 50, ZL, F0, q)]
    return max(band_metrics(n, spec)["min_eff"] for n in nets)


@pytest.mark.parametrize("topo", ["L", "Pi", "T"])
def test_optimiser_beats_closed_form_over_band(topo):
    spec = BandSpec(80e6, 120e6, goal="worst_loss")
    res = optimise_band(topo, 50, ZL, F0, spec, q=3.0, q_l=40, q_c=300)
    assert res
    best = band_metrics(res[0], spec)["min_eff"]
    assert best >= _best_baseline(topo, spec, q_l=40, q_c=300) - 1e-9
    # results sorted best first, labelled, with band info attached
    effs = [band_metrics(n, spec)["min_eff"] for n in res]
    assert effs == sorted(effs, reverse=True)
    assert res[0].label == f"{topo} opt #1" and res[0].band is spec


def test_pi_wideband_big_improvement():
    spec = BandSpec(80e6, 120e6)
    res = optimise_band("Pi", 50, ZL, F0, spec, q=3.0, q_l=40, q_c=300)
    assert band_metrics(res[0], spec)["min_eff"] > 0.90       # closed form ≈ 0.72


def test_narrow_band_reduces_to_f0_match():
    spec = BandSpec(99.9e6, 100.1e6, n=5, goal="worst_rl")
    res = optimise_band("L", 50, ZL, F0, spec)
    assert band_metrics(res[0], spec)["worst_rl_db"] > 40


def test_avg_goal_and_component_types_preserved():
    spec = BandSpec(90e6, 110e6, goal="avg_loss")
    res = optimise_band("T", 50, ZL, F0, spec, q=3.0)
    for n in res:
        assert len(n.elements) == 3
        assert n.ideal is not None
        assert [e.component_type for e in n.elements] == [e.component_type for e in n.ideal.elements]


def test_standard_values_used_when_snapping():
    spec = BandSpec(90e6, 110e6)
    res = optimise_band("Pi", 50, ZL, F0, spec, q=3.0, l_series="E12", c_series="E6")
    for n in res:
        for e in n.elements:
            v = e.component_value(F0)
            mant = v / 10 ** np.floor(np.log10(v) + 1e-12)
            allowed = E_SERIES["E12"] if e.is_inductor else E_SERIES["E6"]
            assert min(abs(mant - a) for a in allowed + [10.0]) < 1e-6


def test_measured_load_and_band_check():
    m = parse_s1p("# MHz Z RI R 1\n50 10 -40\n100 20 -10\n150 30 25\n")
    spec = BandSpec(90e6, 110e6)
    res = optimise_band("L", 50, m(F0), F0, spec, load=m)
    assert res and res[0].load is m
    with pytest.raises(MatchingError):
        optimise_band("L", 50, m(F0), F0, BandSpec(40e6, 110e6), load=m)


def test_bad_band():
    with pytest.raises(MatchingError):
        BandSpec(110e6, 90e6)
