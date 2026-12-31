"""Tests for Masetti, Philips/Klaassen, Lombardi, BGN and doping-dependent SRH models."""

import numpy as np
import pytest

from simtcad.device.mobility_models import (
    bandgap_narrowing,
    lombardi_surface_mobility,
    masetti_mobility,
    parse_mobility_model,
    philips_mobility,
    srh_lifetime_doping,
)
from simtcad.device.solver2d import DeviceSolver2D, SolverConfig
from simtcad.geom.mesh2d import build_mosfet_2d, build_pn_diode_2d

N = np.array([1e15, 1e16, 1e17, 1e18, 1e19, 1e20])
Z = np.zeros_like(N)


def _masetti_ref_e(Nx, p):
    m1, mx, m2, cr, cs, a, b = p
    return m1 + (mx - m1) / (1 + (Nx / cr) ** a) - m2 / (1 + (cs / Nx) ** b)


def test_masetti_matches_published_equations():
    # Masetti et al., IEEE TED 30 (1983) 764, eqs. (1) and (4), Table I
    as_ = (52.2, 1417.0, 43.4, 9.68e16, 3.43e20, 0.680, 2.00)
    p_ = (68.5, 1414.0, 56.1, 9.20e16, 3.41e20, 0.711, 1.98)
    np.testing.assert_allclose(masetti_mobility(N, Z, "As")[0], _masetti_ref_e(N, as_), rtol=1e-12)
    np.testing.assert_allclose(masetti_mobility(N, Z, "P")[0], _masetti_ref_e(N, p_), rtol=1e-12)
    m1, mx, m2, cr, cs, a, pc, b = 44.9, 470.5, 29.0, 2.23e17, 6.10e20, 0.719, 9.23e16, 2.00
    ref_h = m1 * np.exp(-pc / N) + mx / (1 + (N / cr) ** a) - m2 / (1 + (cs / N) ** b)
    np.testing.assert_allclose(masetti_mobility(Z, N)[1], ref_h, rtol=1e-12)
    # low-doping limits
    assert masetti_mobility(np.array([1e13]), np.array([0.0]))[0][0] == pytest.approx(1417.0, rel=0.01)
    assert masetti_mobility(np.array([0.0]), np.array([1e13]))[1][0] == pytest.approx(470.5, rel=0.01)


def test_philips_majority_close_to_masetti_and_minority_higher():
    maj_n = philips_mobility(N, Z, N, Z)[0]
    mas_n = masetti_mobility(N, Z, "As")[0]
    np.testing.assert_allclose(maj_n, mas_n, rtol=0.01)
    # minority electrons in p-type Si exceed majority electrons at high acceptor doping (Klaassen 1992)
    hi = N >= 1e18
    min_n = philips_mobility(Z, N, Z, N)[0]
    assert np.all(min_n[hi & (N <= 1e19)] > maj_n[hi & (N <= 1e19)])


def test_slotboom_bgn_values():
    # Slotboom & de Graaff, SSE 19 (1976) 857, eq. (18): 9 meV, Nref 1e17
    def ref(Nx):
        x = np.log(Nx / 1e17)
        return 9e-3 * (x + np.sqrt(x * x + 0.5))
    np.testing.assert_allclose(bandgap_narrowing(N, "slotboom"), ref(N), rtol=1e-12)
    assert bandgap_narrowing(np.array([1e18]), "slotboom")[0] == pytest.approx(0.04240, abs=2e-5)


def test_lombardi_decreases_with_normal_field():
    E = np.array([1e3, 1e4, 1e5, 3e5, 1e6])
    mu, _ = lombardi_surface_mobility(np.full_like(E, 760.0), np.full_like(E, 300.0), E, np.full_like(E, 1e17))
    assert np.all(np.diff(mu) < 0)
    assert mu[0] == pytest.approx(760.0, rel=0.05)
    slope = np.polyfit(np.log(np.array([2e6, 4e6])), np.log(
        lombardi_surface_mobility(np.full(2, 1417.0), np.full(2, 470.0), np.array([2e6, 4e6]), np.full(2, 1e17))[0]), 1)[0]
    assert -2.1 < slope < -1.2  # approaches surface-roughness E^-2


def test_srh_lifetime_decreases_with_doping():
    tn, tp = srh_lifetime_doping(np.array([1e14, 1e16, 1e18]))
    assert tn[0] > tn[1] > tn[2]
    assert tp[0] > tp[1] > tp[2]
    assert tn[1] == pytest.approx(0.5e-5, rel=1e-9)


def test_parse_mobility_names():
    s = parse_mobility_model("lombardi_caughey_thomas_canali")
    assert s.surface == "lombardi" and s.high_field
    assert parse_mobility_model("philips").bulk == "philips"
    assert parse_mobility_model("masetti").bulk == "masetti"
    assert parse_mobility_model("gan_2deg").legacy == "gan_2deg"


def _mos():
    return build_mosfet_2d(L_gate_um=1.0, L_sd_um=0.5, H_si_um=0.8, t_ox_nm=15.0, xj_um=0.15,
                           Na_sub=1e17, Nd_sd=1e19, workfunction_shift=-0.56,
                           nx_sd=8, nx_ch=16, ny_si_surf=10, ny_si_bulk=6, ny_ox=3)


def _id(mesh, **cfg):
    s = DeviceSolver2D(mesh, config=SolverConfig(**cfg))
    r = s.sweep_bias("gate", np.linspace(0.0, 2.0, 11), fixed_biases={"drain": 0.05}, reset_equilibrium=True)
    assert all(x.converged for x in r)
    return abs(r[-1].currents["drain"])


def test_solver_models_converge_and_lombardi_reduces_current():
    mesh = _mos()
    base = _id(mesh, mobility_model="caughey_thomas")
    for mm in ("masetti", "philips", "lombardi"):
        assert _id(mesh, mobility_model=mm) > 0
    assert _id(mesh, mobility_model="lombardi") < base


def test_bgn_increases_diode_forward_current():
    mesh = build_pn_diode_2d(length_um=2.0, height_um=0.5, junction_um=1.0, Na=1e18, Nd=1e18, nx_half=25, ny=4)
    cur = {}
    for b in ("none", "slotboom"):
        s = DeviceSolver2D(mesh, config=SolverConfig(mobility_model="constant", bgn_model=b))
        r = s.sweep_bias("anode", [0.4], reset_equilibrium=True)
        assert r[0].converged
        cur[b] = r[0].currents["anode"]
    assert cur["slotboom"] > 2.0 * cur["none"]
