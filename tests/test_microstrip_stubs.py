import math

import numpy as np
import pytest

from matchnet.microstrip import PRESETS, Substrate
from matchnet.networks import (OPEN, SERIES, SHORT, SHUNT, Element, MatchingError,
                               attach_substrate, design, stub_length_for)
from matchnet.optimizer import BandSpec, band_metrics, optimise_band
from matchnet.wideband import klopfenstein_impedances

F0 = 100e6
CASES = [(50, 10 - 15j), (50, 200 + 75j), (50, 25 + 40j), (12.5 + 5j, 75 - 30j)]


# ---------------------------------------------------------------- microstrip
def test_microstrip_published_values():
    # FR-4 (εr 4.4, h 1.6 mm, thin strip): 50 Ω ≈ 3.06 mm, εeff ≈ 3.33
    s = Substrate(t=0)
    w = s.width_for_zc(50, 1e6)
    assert w == pytest.approx(3.06e-3, rel=0.02)
    assert float(s.static(w)[1]) == pytest.approx(3.33, rel=0.02)
    # Alumina εr 9.8, h 0.635 mm: 50 Ω ≈ 0.61 mm
    a = PRESETS["Alumina 0.635 mm"]
    assert a.width_for_zc(50, 1e9) == pytest.approx(0.61e-3, rel=0.04)


def test_zc_monotonic_and_synthesis_roundtrip():
    s = PRESETS["Rogers RO4003C 0.508 mm"]
    widths = np.geomspace(0.1e-3, 5e-3, 20)
    z = [float(s.zc(w, 2e9)) for w in widths]
    assert all(a > b for a, b in zip(z, z[1:]))
    for zc in (20, 50, 75, 110):
        assert float(s.zc(s.width_for_zc(zc, 2e9), 2e9)) == pytest.approx(zc, rel=1e-9)


def test_dispersion_and_loss_increase_with_frequency():
    a = PRESETS["Alumina 0.635 mm"]
    w = a.width_for_zc(50, 1e9)
    e = a.eeff(w, np.array([1e9, 10e9, 40e9]))
    assert e[0] < e[1] < e[2] < a.er
    db = a.loss_db_per_m(w, np.array([1e9, 10e9]))
    assert db[1] > db[0] > 0


def test_physical_line_exact_lossless_at_f0():
    lossless = Substrate(tand=0, sigma=0, name="lossless")
    sub = Substrate()
    e = Element.line(35, math.pi / 2)
    z = 20 + 0j
    ideal = e.apply(z, None, F0)
    assert replace_sub(e, lossless).apply(z, None, F0) == pytest.approx(ideal, rel=1e-6)
    lossy = replace_sub(e, sub).apply(z, None, F0)
    assert abs(lossy - ideal) / abs(ideal) < 0.05 and lossy != pytest.approx(ideal, rel=1e-6)


def replace_sub(e, sub):
    from dataclasses import replace
    return replace(e, sub=sub)


def test_microstrip_network_loss_and_match():
    # the low-impedance route (10 Ω → 50 Ω directly) is realisable on both boards;
    # the 250 Ω route would need ~20 µm strips on thin Rogers (high conductor loss)
    net = min(design("QWT", 50, 10, 2.4e9, n_sections=2), key=lambda m: max(e.zc for e in m.elements))
    real = attach_substrate(net, PRESETS["FR-4 1.6 mm"])
    lo = real.losses_db()
    assert 0.05 < float(lo["dissipative"]) < 2.0       # FR-4 at 2.4 GHz is lossy
    assert float(lo["mismatch"]) < 0.01                # still matched at f0
    good = attach_substrate(net, PRESETS["Rogers RO4003C 0.508 mm"])
    assert float(good.losses_db()["dissipative"]) < float(lo["dissipative"])


def test_open_end_correction_positive():
    s = Substrate()
    w = s.width_for_zc(50, 1e9)
    assert 0.2 * s.h < s.open_end_dl(w, 1e9) < 0.6 * s.h


# ---------------------------------------------------------------- stubs
@pytest.mark.parametrize("kind", [SHUNT, SERIES])
@pytest.mark.parametrize("term", [OPEN, SHORT])
def test_stub_length_inverts(kind, term):
    for v in (-0.05, -0.002, 0.003, 0.04) if kind == SHUNT else (-80, -5, 7, 120):
        th = stub_length_for(v, 50, term, kind)
        e = (Element.shunt_stub if kind == SHUNT else Element.series_stub)(50, th, term)
        z = e.z_component(None, F0)
        got = (1 / z).imag if kind == SHUNT else z.imag
        assert got == pytest.approx(v, rel=1e-9)


@pytest.mark.parametrize("zs,zl", CASES)
@pytest.mark.parametrize("topo,opts", [("Series stub", {}), ("Double stub", {}),
                                       ("Double stub", {"spacing": 3 * math.pi / 8, "d0": 0.4})])
def test_new_stub_topologies_exact(zs, zl, topo, opts):
    try:
        nets = design(topo, zs, zl, F0, **opts)
    except MatchingError:
        pytest.skip("infeasible for this load (forbidden region) — expected sometimes")
    for n in nets:
        assert abs(n.gamma()) < 1e-9
        assert n.path()[-1][-1] == pytest.approx(n.zin())


def test_double_stub_forbidden_region_reported():
    with pytest.raises(MatchingError, match="forbidden"):
        design("Double stub", 50, 10 - 15j, F0, spacing=3 * math.pi / 8, d0=0.3)


# ---------------------------------------------------------------- Klopfenstein
def test_klopfenstein_profile():
    z, a = klopfenstein_impedances(10, 50, 40, 25)
    assert a > 0 and all(p < q for p, q in zip(z, z[1:]))
    assert math.sqrt(z[0] * z[-1]) == pytest.approx(math.sqrt(10 * 50), rel=1e-6)
    zz, a0 = klopfenstein_impedances(45, 50, 10, 20)           # Γ0 < Γm → exponential
    assert a0 == 0 and zz[0] > 45 and zz[-1] < 50


def test_klopfenstein_equal_ripple_above_cutoff():
    n = design("Taper", 50, 10, F0, n_seg=40, taper_rl=25, f_low_ratio=0.6)[0]
    f = np.linspace(90e6, 400e6, 800)
    rl = -20 * np.log10(np.abs(n.gamma(f)))
    assert rl.min() > 24          # equal ripple ≈ 25 dB well inside the passband
    assert all(e.fixed and e.group == "taper" for e in n.elements if e.group)


def test_taper_optimiser_keeps_profile():
    spec = BandSpec(70e6, 130e6, goal="worst_rl")
    start = design("Taper", 50, 10 - 15j, F0, n_seg=16)
    res = optimise_band("Taper", 50, 10 - 15j, F0, spec, opts={"n_seg": 16})
    seg0 = [e for e in start[0].elements if e.fixed]
    seg1 = [e for e in res[0].elements if e.fixed]
    assert [e.zc for e in seg1] == pytest.approx([e.zc for e in seg0])     # profile unchanged
    assert band_metrics(res[0], spec)["worst_rl_db"] >= max(
        band_metrics(m, spec)["worst_rl_db"] for m in start) - 1e-6


def test_optimiser_with_substrate():
    spec = BandSpec(2.2e9, 2.6e9)
    res = optimise_band("Stub", 50, 10 - 15j, 2.4e9, spec, substrate=PRESETS["Rogers RO4003C 0.508 mm"])
    assert res and all(e.sub is not None for e in res[0].elements)


# ---------------------------------------------------------------- node solver
@pytest.mark.parametrize("topo,opts", [("L", {}), ("Pi", {}), ("Stub", {}), ("Series stub", {}),
                                       ("QWT", {"n_sections": 2}), ("Double stub", {})])
def test_value_for_node_recovers_design(topo, opts):
    """Solving each element from its own node position gives back its value."""
    for net in design(topo, 50, 10 - 15j, F0, 3.0, **opts):
        nodes = net.intermediate_impedances()
        for i, e in enumerate(net.elements):
            v = e.value_for_node(nodes[i], nodes[i + 1], F0)
            assert v == pytest.approx(e.tune_value(F0), rel=1e-6, abs=1e-9)
