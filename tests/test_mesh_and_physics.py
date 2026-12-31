"""Unit tests for 2D FVM mesh, physical models, and process abstractions."""

import numpy as np
import pytest

from simtcad.constants import MaterialParams
from simtcad.device import (
    auger_recombination,
    bernoulli,
    bernoulli_deriv,
    canali_mobility,
    caughey_thomas_mobility,
    srh_recombination,
)
from simtcad.fab import AnnealStep, DepositStep, EtchStep, ImplantStep, OxidationStep, ProcessRecipe, ProcessState1D
from simtcad.geom import build_mosfet_2d, build_pn_diode_2d


def test_bernoulli_limits_and_identity():
    xs = np.array([-80.0, -10.0, -1e-6, 0.0, 1e-6, 10.0, 80.0])
    # Identity: B(-x) - B(x) == x
    diff = bernoulli(-xs) - bernoulli(xs)
    assert np.allclose(diff, xs, rtol=1e-10, atol=1e-12)
    assert np.isclose(bernoulli(0.0), 1.0)
    assert np.isclose(bernoulli_deriv(0.0), -0.5)


def test_recombination_and_mobility_models():
    mat = MaterialParams()
    # At thermal equilibrium n*p == ni^2 => R == 0
    n_eq = np.array([1e16, 1e10])
    p_eq = (mat.ni ** 2) / n_eq
    r_srh, _, _ = srh_recombination(n_eq, p_eq, mat)
    r_aug, _, _ = auger_recombination(n_eq, p_eq, mat)
    assert np.allclose(r_srh, 0.0, atol=1e-12)
    assert np.allclose(r_aug, 0.0, atol=1e-12)

    mu_n, mu_p = caughey_thomas_mobility(np.array([1e15, 1e19]), mat)
    assert mu_n[0] > mu_n[1] > mat.mu_n_min
    assert mu_p[0] > mu_p[1] > mat.mu_p_min

    mu_n_hi, _ = canali_mobility(mu_n, mu_p, np.array([0.0, 1e5]), mat)
    assert np.isclose(mu_n_hi[0], mu_n[0])
    assert mu_n_hi[1] < mu_n[1]


def test_mesh_control_volumes_and_fab_recipe():
    mesh_d = build_pn_diode_2d(length_um=2.0, height_um=0.5, nx_half=15, ny=5)
    assert np.isclose(np.sum(mesh_d.silicon_control_volume()), 2.0e-4 * 0.5e-4, rtol=1e-12)

    mesh_m = build_mosfet_2d(L_gate_um=1.0, L_sd_um=0.5, H_si_um=0.8, t_ox_nm=15.0)
    assert set(mesh_m.contacts.keys()) == {"source", "drain", "gate", "bulk"}
    assert np.isclose(np.sum(mesh_m.silicon_control_volume()), 2.0e-4 * 0.8e-4, rtol=1e-10)

    z = np.linspace(0.0, 1.0, 201)
    state = ProcessState1D(z_um=z, doping_cm3=np.full_like(z, -1e16))
    recipe = ProcessRecipe([
        OxidationStep(temperature_c=950.0, time_min=20.0, ambient="dry"),
        ImplantStep(species="Phosphorus", dose_cm2=1e14, rp_um=0.05, drp_um=0.02),
        AnnealStep(temperature_c=1000.0, time_s=15.0),
        DepositStep(material="PolySi", thickness_nm=100.0),
        EtchStep(material="SiO2", depth_nm=2.0),
    ])
    out = recipe.execute(state)
    assert out.oxide_thickness_nm > 4.0
    assert np.max(out.doping_cm3) > 1e18
