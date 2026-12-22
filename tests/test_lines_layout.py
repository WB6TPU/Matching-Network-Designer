import math
import os
from dataclasses import replace

import numpy as np
import pytest

from matchnet.discontinuities import expand, layout_extensions, step_model, tee_model
from matchnet.layout import (LayoutError, build_layout, export_gerber_set, to_dxf, to_excellon,
                             to_gerber_copper)
from matchnet.lines import CPW, PRESETS, Coax, Stripline
from matchnet.microstrip import PRESETS as MS
from matchnet.networks import XFMR, attach_substrate, design
from matchnet.optimizer import BandSpec, band_metrics, optimise_band

F0 = 2.4e9


# ---------------------------------------------------------------- line models
def test_stripline_matches_pozar_example():
    # Pozar, Example 3.5: εr 2.2, b 0.32 cm, t → 0, 50 Ω → W ≈ 0.266 cm
    s = Stripline(er=2.2, b=3.2e-3, t=0, tand=0.001)
    assert s.width_for_zc(50, 10e9) == pytest.approx(2.66e-3, rel=0.02)
    _, ad = s.alpha(s.width_for_zc(50, 10e9), 10e9)
    assert ad == pytest.approx(0.155, rel=0.02)            # dielectric loss, Np/m


def test_cpw_air_conformal_mapping_exact():
    # air CPW, k = 0.5: Zc = 30π·K(k′)/K(k) = 120.57 Ω
    c = CPW(er=1.0, h=1.0, s=1e-3, t=0, tand=0)
    assert float(c.static(2e-3)[0]) == pytest.approx(120.57, rel=1e-3)


def test_cpw_eeff_between_bounds_and_dispersive():
    c = PRESETS["cpw"]["Alumina 0.635 mm CPW, s = 0.1 mm"]
    w = c.width_for_zc(50, 1e9)
    e = c.eeff(w, np.array([1e9, 20e9, 60e9]))
    assert 1 < e[0] < (c.er + 1) / 2 + 0.1
    assert e[0] < e[1] < e[2] < c.er


def test_coax_closed_form():
    co = Coax(er=2.1, D=3.5e-3)
    d = co.width_for_zc(50, 1e9)
    assert co.D / d == pytest.approx(math.exp(50 * math.sqrt(2.1) / 60), rel=1e-3)
    assert float(co.zc(d, 1e9)) == pytest.approx(50, rel=1e-6)


@pytest.mark.parametrize("model", [m for d in PRESETS.values() for m in d.values()],
                         ids=lambda m: m.name)
def test_all_presets_synthesise_and_lose(model):
    lo, hi = model.zc_range(F0)
    for zc in (30, 50, 90):
        w = model.width_for_zc(zc, F0)
        if lo * 1.001 < zc < hi * 0.999:
            assert float(model.zc(w, F0)) == pytest.approx(zc, rel=1e-6)
            assert model.realisable(zc, F0)
        else:                                     # e.g. CPW with a fixed slot cannot reach 30 Ω
            assert not model.realisable(zc, F0)
        assert float(model.loss_db_per_m(w, F0)) > 0 or model.tand == 0


@pytest.mark.parametrize("key", ["stripline", "cpw", "coax"])
def test_networks_on_every_line_model(key):
    model = next(iter(PRESETS[key].values()))
    for topo in ("Stub", "QWT", "Double stub"):
        for n in design(topo, 50, 10 - 15j, F0, stub_type="open"):
            if not all(model.realisable(e.zc, F0) for e in n.elements if e.is_distributed):
                continue                                         # flagged in the GUI instead
            m = attach_substrate(n, model)
            lo = m.losses_db()
            assert float(lo["mismatch"]) < 0.1                   # matched apart from loss detuning
            assert 0 <= float(lo["dissipative"]) < 3


# ---------------------------------------------------------------- discontinuities
def test_step_model_values():
    sub = MS["FR-4 1.6 mm"]
    w50, w20 = sub.width_for_zc(50, 1e9), sub.width_for_zc(20, 1e9)
    l1, cs, l2 = step_model(sub, w20, w50, 1e9)
    assert 0.01e-9 < l1 + l2 < 0.5e-9 and 0.01e-12 < cs < 1e-12
    assert step_model(sub, w50, w50, 1e9) == (0.0, 0.0, 0.0)


def test_tee_model_magnitudes():
    sub = MS["FR-4 1.6 mm"]
    w = sub.width_for_zc(50, 1e9)
    da, db, d2, ca, cb = tee_model(sub, w, w, w, 1e9)
    assert 0 < da < w and d2 > w / 2                       # stub plane beyond the strip edge
    assert 0.98 < 1 - ca * 1e18 < 1.0                       # transformer ≈ 1 at low f


def test_discontinuity_modes():
    sub = MS["FR-4 1.6 mm"]
    net = attach_substrate(design("Double stub", 50, 10 - 15j, F0, stub_type="open")[0], sub)
    rl = {m: -20 * np.log10(abs(replace(net, disc=m).gamma())) for m in (None, "model", "compensate")}
    assert rl["model"] < rl[None] - 5            # uncompensated junctions detune
    assert rl["compensate"] > rl["model"] + 5     # compensation recovers most of it
    sim = expand(net.elements, F0, "model")
    assert sum(e.kind == XFMR for e in sim) == 4  # two stubs × two arms
    ext = layout_extensions(net.elements, F0, "compensate")
    assert all(x >= 0 for x in ext) and sum(ext) > 0


def test_steps_inserted_between_different_widths():
    sub = MS["Rogers RO4003C 0.508 mm"]
    net = attach_substrate(design("QWT", 50, 10, F0, n_sections=2)[0], sub)
    sim = expand(net.elements, F0, "model")
    lumped = [e for e in sim if not e.is_distributed and e.kind != XFMR]
    assert len(lumped) >= 3                       # at least one L–C–L step


def test_optimiser_fixes_residual_discontinuities():
    sub = MS["FR-4 1.6 mm"]
    spec = BandSpec(2.3e9, 2.5e9, goal="worst_rl")
    start = replace(attach_substrate(design("Double stub", 50, 10 - 15j, F0, stub_type="open")[0], sub),
                    disc="compensate")
    res = optimise_band("Double stub", 50, 10 - 15j, F0, spec, opts={"stub_type": "open"},
                        substrate=sub, disc="compensate")
    assert res[0].disc == "compensate"
    assert band_metrics(res[0], spec)["worst_rl_db"] >= band_metrics(start, spec)["worst_rl_db"]


# ---------------------------------------------------------------- layout
def _layout(topo="Double stub", **kw):
    sub = MS["Rogers RO4003C 0.508 mm"]
    net = attach_substrate(design(topo, 50, 10 - 15j, F0, 3.0, **kw)[0], sub)
    return build_layout(net, disc_mode="compensate", sub=sub)


def test_layout_shapes_and_outline():
    lay = _layout(stub_type="short")
    polys = [s for s in lay.shapes if s.kind == "poly"]
    vias = [s for s in lay.shapes if s.kind == "via"]
    assert len(polys) >= 5 and len(vias) == 2
    x0, y0, x1, y1 = lay.outline
    for s in polys:
        for px, py in s.points:
            assert x0 < px < x1 and y0 < py < y1


def test_layout_stub_length_accounts_for_junction_and_open_end():
    sub = MS["Rogers RO4003C 0.508 mm"]
    net = attach_substrate(design("Stub", 50, 10 - 15j, F0, stub_type="open")[0], sub)
    lay = build_layout(net, sub=sub)
    stub = [e for e in net.elements if e.stub][0]
    ws, lc = stub.geometry(F0)
    w_main = [e for e in net.elements if e.kind == "line"][0].geometry(F0)[0]
    expected = lc - w_main / 2 - sub.open_end_dl(ws, F0)
    ys = [p[1] for s in lay.shapes if s.kind == "poly" for p in s.points]
    assert max(ys) == pytest.approx(w_main / 2 + expected, rel=1e-6) or \
        -min(ys) == pytest.approx(w_main / 2 + expected, rel=1e-6)


def test_layout_rejects_unsupported():
    with pytest.raises(LayoutError):
        build_layout(design("Stub", 50, 10 - 15j, F0)[0])                    # ideal lines
    cpw = PRESETS["cpw"]["RO4003C 0.508 mm CPW, s = 0.2 mm"]
    with pytest.raises(LayoutError):
        build_layout(attach_substrate(design("Stub", 50, 10 - 15j, F0)[0], cpw))
    with pytest.raises(LayoutError):
        build_layout(attach_substrate(design("Series stub", 50, 10 - 15j, F0)[0], MS["FR-4 1.6 mm"]))


def test_lumped_network_layout_with_explicit_substrate():
    lay = build_layout(design("Pi", 50, 10 - 15j, F0, 3.0)[0], sub=MS["FR-4 1.6 mm"])
    assert sum(s.kind == "via" for s in lay.shapes) == 2   # two grounded shunt capacitors


def test_dxf_and_gerber_parse(tmp_path):
    ezdxf = pytest.importorskip("ezdxf")
    lay = _layout(stub_type="short")
    p = tmp_path / "net.dxf"
    p.write_text(to_dxf(lay))
    doc = ezdxf.readfile(str(p))
    types = [e.dxftype() for e in doc.modelspace()]
    assert types.count("POLYLINE") == sum(s.kind == "poly" for s in lay.shapes) + 1   # + outline
    assert {"COPPER", "VIAS", "LABELS", "OUTLINE"} <= {l.dxf.name for l in doc.layers}
    files = export_gerber_set(lay, str(tmp_path / "net.gtl"))
    assert {os.path.splitext(f)[1] for f in files} == {".gtl", ".gbl", ".gko", ".drl"}
    gerbonara = pytest.importorskip("gerbonara")
    g = gerbonara.GerberFile.open(str(tmp_path / "net.gtl"))
    (gx0, gy0), (gx1, gy1) = g.bounding_box()
    x0, y0, x1, y1 = lay.outline
    assert x0 * 1e3 < gx0 and gx1 < x1 * 1e3 and y0 * 1e3 < gy0 and gy1 < y1 * 1e3
    drills = list(gerbonara.ExcellonFile.open(str(tmp_path / "net.drl")).drills())
    assert len(drills) == 2


def test_gerber_text_is_well_formed():
    lay = _layout()
    g = to_gerber_copper(lay)
    assert g.startswith("G04") and "%FSLAX46Y46*%" in g and "%MOMM*%" in g and g.strip().endswith("M02*")
    assert g.count("G36*") == g.count("G37*") == sum(s.kind == "poly" for s in lay.shapes)
    assert to_excellon(lay).strip().endswith("M30")
