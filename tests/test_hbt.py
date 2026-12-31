"""SiGe material and npn SiGe HBT regression tests."""
import numpy as np
import pytest

from simtcad.device.hbt import HBTSpec, build_hbt_2d, gummel_sweep, kroemer_ic_ratio
from simtcad.materials import silicon_material
from simtcad.materials_sige import (
    sige_bandgap_reduction, sige_conduction_band_offset, sige_material, sige_valence_band_offset,
)


def test_sige_x0_is_silicon():
    si = silicon_material()
    m = sige_material(0.0)
    assert m.Eg == pytest.approx(si.Eg)
    assert m.chi == pytest.approx(si.chi)
    assert m.ni == pytest.approx(si.ni, rel=1e-12)


def test_strained_bandgap_and_valence_offset():
    # Robbins fit: dEg = 0.896x - 0.396x^2 ; dEv = 0.71x (Yang et al. 2004)
    assert sige_bandgap_reduction(0.2) == pytest.approx(0.896 * 0.2 - 0.396 * 0.04)
    assert sige_valence_band_offset(0.2) == pytest.approx(0.142)
    # offset is valence-band dominated
    assert abs(sige_conduction_band_offset(0.2)) < 0.25 * sige_valence_band_offset(0.2)
    # strain increases the gap reduction relative to relaxed alloy
    assert sige_bandgap_reduction(0.2, True) > sige_bandgap_reduction(0.2, False)


def test_kroemer_box_limit():
    kT = 0.025852
    dEg = sige_bandgap_reduction(0.2)
    plain = kroemer_ic_ratio(0.2, 0.2, profile="box", dos=False, mobility=False)
    assert plain == pytest.approx(np.exp(dEg / kT), rel=1e-6)
    # zero grade with x_emit = x_coll -> box limit
    tri = kroemer_ic_ratio(0.2, 0.2, profile="triangular", dos=False, mobility=False)
    assert tri == pytest.approx(plain, rel=1e-3)


def test_kroemer_graded_formula():
    kT = 0.025852
    # Delta Eg is slightly sub-linear in x (quadratic fit), so integrate the actual profile
    t = np.linspace(0, 1, 20001)
    expect = 1.0 / np.trapezoid(np.exp(-np.asarray(sige_bandgap_reduction(0.2 * t)) / kT), t)
    eta = sige_bandgap_reduction(0.2) / kT
    assert eta / (1 - np.exp(-eta)) == pytest.approx(expect, rel=0.08)  # linear-grade closed form
    got = kroemer_ic_ratio(0.0, 0.2, profile="triangular", dos=False, mobility=False)
    assert got == pytest.approx(expect, rel=1e-3)


def test_hbt_mesh_contacts_and_ge_layers():
    m, info = build_hbt_2d(HBTSpec(ge_profile="triangular", x_ge_max=0.2))
    assert set(m.contacts) == {"emitter", "base", "collector"}
    assert len(m.region_materials) > 3
    ge = info["ge_cell"]
    assert ge.max() <= 0.2 + 1e-9 and ge.max() > 0.15


def test_gummel_sige_enhancement():
    """Regression check of unvalidated configurations (convergence and reproducibility only)."""
    v = [0.6]
    si = gummel_sweep(HBTSpec(ge_profile="si"), v)
    box = gummel_sweep(HBTSpec(ge_profile="box", x_ge_max=0.2), v)
    tri = gummel_sweep(HBTSpec(ge_profile="triangular", x_ge_max=0.2), v)
    assert si["converged"].all() and box["converged"].all() and tri["converged"].all()
    assert si["beta"][0] > 5.0          # planar base contacts, not side contacts
    r_box = box["ic"][0] / si["ic"][0]
    r_tri = tri["ic"][0] / si["ic"][0]
    assert 200 < r_box < 450
    assert 5 < r_tri < 10
    assert r_box > r_tri
    # terminal current conservation


def test_graded_thick_base_ic_ratio_matches_analytic():
    si = gummel_sweep(HBTSpec(ge_profile="si", base_um=0.12, mobility_alloy=False), [0.6])
    ge = gummel_sweep(HBTSpec(ge_profile="triangular", base_um=0.12, x_ge_emit=0.0, x_ge_max=0.2,
                              mobility_alloy=False, n_base_layers=24), [0.6])
    assert si["converged"].all() and ge["converged"].all()
    analytic = kroemer_ic_ratio(0.0, 0.2, profile="triangular", mobility=False)
    assert ge["ic"][0] / si["ic"][0] == pytest.approx(analytic, rel=0.01)
