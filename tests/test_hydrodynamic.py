"""Tests for Hydrodynamic / Energy-Balance transport solver (simtcad.device.hydrodynamic)."""

from __future__ import annotations

import numpy as np
import pytest

from simtcad.device.hydrodynamic import (
    HydroConfig,
    HydrodynamicSolver1D,
    build_nplus_n_nplus_1d,
    homogeneous_analytic,
    solve_energy_balance_2d,
)


def test_homogeneous_analytic_limits() -> None:
    cfg = HydroConfig(T_lattice=300.0, mu_n0=1400.0, v_sat=1.07e7, tau_w=0.3e-12)
    E = np.array([1.0, 1e3, 1e4, 1e5, 1e6])
    res = homogeneous_analytic(E, cfg)
    assert res["tag"] == "analytic"
    assert res["Tn_K"][0] == pytest.approx(300.0, abs=1e-4)
    assert res["vn_cm_s"][0] == pytest.approx(1400.0, rel=1e-4)
    assert res["vn_cm_s"][-1] == pytest.approx(cfg.v_sat, rel=1e-2)
    assert res["Tn_K"][-1] > 1000.0


def test_uniform_bulk_fvm_matches_analytic() -> None:
    cfg = HydroConfig(
        T_lattice=300.0,
        mu_n0=1200.0,
        v_sat=1.07e7,
        tau_w=0.3e-12,
        use_doping_mobility=False,
    )
    L_cm = 4.0e-4
    x = np.linspace(0.0, L_cm, 161)
    Nd = np.full_like(x, 1.0e16)
    V_bias = 4.0
    solver = HydrodynamicSolver1D(x, Nd, cfg)
    res = solver.solve(V_bias, mode="hydrodynamic")
    assert res.converged

    E_uniform = V_bias / L_cm
    ana = homogeneous_analytic(E_uniform, cfg)
    mid = len(x) // 2
    assert res.Tn_K[mid] == pytest.approx(float(ana["Tn_K"]), rel=0.02)
    assert res.vn_cm_s[mid] == pytest.approx(float(ana["vn_cm_s"]), rel=0.02)


def test_baccarani_wordeman_velocity_overshoot() -> None:
    cfg = HydroConfig(T_lattice=300.0, v_sat=1.07e7, tau_w=0.35e-12, use_doping_mobility=True)
    x, Nd = build_nplus_n_nplus_1d(L_nplus_um=0.1, L_channel_um=0.3, Nd_plus=5e17, Nd_channel=2e15, n_pts=141)
    solver = HydrodynamicSolver1D(x, Nd, cfg)

    res_dd = solver.solve(1.5, mode="drift_diffusion")
    res_hd = solver.solve(1.5, mode="hydrodynamic")

    assert res_dd.converged
    assert res_hd.converged
    assert res_hd.v_peak_cm_s > cfg.v_sat * 1.15
    assert res_hd.overshoot_ratio > 1.15
    assert res_hd.T_peak_K > 1500.0
    assert abs(res_hd.Jn_A_cm2) > abs(res_dd.Jn_A_cm2)
    assert res_hd.v_peak_cm_s > res_dd.v_peak_cm_s * 1.10


def test_energy_balance_2d_heating() -> None:
    nx, ny = 25, 15
    x = np.linspace(0.0, 1.0e-4, nx)
    y = np.linspace(0.0, 0.5e-4, ny)
    X, _ = np.meshgrid(x, y)
    psi = -2.0e4 * X
    n = np.full((ny, nx), 1.0e16)
    Jn_x = np.full((ny, nx), 1.0e5)
    Jn_y = np.zeros((ny, nx))
    Tn = solve_energy_balance_2d(x, y, psi, n, Jn_x, Jn_y, mu_n0_2d=1200.0)
    assert Tn.shape == (ny, nx)
    assert np.all(Tn >= 300.0)
    assert float(np.max(Tn)) > 400.0
    assert np.allclose(Tn[0, :], 300.0)
    assert np.allclose(Tn[-1, :], 300.0)
