"""Tests for 1D Transient Lattice Thermal FVM Solver and Foster RC Network."""

from __future__ import annotations

import numpy as np
import pytest

from simtcad.device.thermal_transient import (
    FosterThermalNetwork,
    ThermalMaterial,
    TransientThermalSolver1D,
    finite_slab_step_flux_analytic,
    semi_infinite_const_flux_analytic,
)


def test_semi_infinite_const_flux_matches_carslaw_jaeger() -> None:
    """1D FVM matches Carslaw & Jaeger (1959) exact semi-infinite surface & depth T(x, t)."""
    mat = ThermalMaterial(kappa_W_cmK=1.48, rho_cp_J_cm3K=1.63)
    # 500 um thick Si wafer, dx = 1 um; over 50 us thermal diffusion length sqrt(alpha*t) ~ 67 um << 500 um
    x = np.linspace(0.0, 500e-4, 501)
    t = np.linspace(0.0, 50e-6, 201)
    q0 = 1.0e4  # 10 kW/cm^2

    solver = TransientThermalSolver1D(x, mat, T_amb=300.0)
    res = solver.solve(t, q0_W_cm2=q0, method="crank_nicolson")

    dT_surf_ana = semi_infinite_const_flux_analytic(0.0, t, q0, mat)
    dT_surf_sim = res.T_surface_K - 300.0
    # After initial step transient (t >= 10 us, index 40), relative error < 0.3% (0.0013% at 50 us)
    rel_err = np.abs(dT_surf_sim[40:] - dT_surf_ana[40:]) / dT_surf_ana[40:]
    assert float(np.max(rel_err)) < 0.003

    # Depth profile at final time t = 50 us
    dT_prof_ana = semi_infinite_const_flux_analytic(x, t[-1], q0, mat)
    dT_prof_sim = res.T_K[-1] - 300.0
    assert float(np.max(np.abs(dT_prof_sim - dT_prof_ana))) / float(dT_prof_ana[0]) < 0.001


def test_finite_slab_step_and_package_rth() -> None:
    """Finite slab step heating matches exact Fourier series and steady-state R_th + R_th_pkg."""
    mat = ThermalMaterial(kappa_W_cmK=1.48, rho_cp_J_cm3K=1.63)
    L_cm = 100e-4  # 100 um
    x = np.linspace(0.0, L_cm, 81)
    t = np.linspace(0.0, 500e-6, 201)
    q0 = 5.0e3

    solver = TransientThermalSolver1D(x, mat, T_amb=300.0)
    res = solver.solve(t, q0_W_cm2=q0, method="crank_nicolson")
    dT_ana_end = finite_slab_step_flux_analytic(x, t[-1], L_cm, q0, mat)
    dT_sim_end = res.T_K[-1] - 300.0
    assert float(np.max(np.abs(dT_sim_end - dT_ana_end))) / float(dT_ana_end[0]) < 0.005

    # With package R_th_pkg = 0.01 cm^2*K/W, steady-state surface rise = q0 * (L/kappa + R_th_pkg)
    r_pkg = 0.01
    solver_pkg = TransientThermalSolver1D(x, mat, T_amb=300.0, R_th_pkg_cm2K_W=r_pkg)
    res_pkg = solver_pkg.solve(np.linspace(0.0, 5e-3, 150), q0_W_cm2=q0, method="bdf1")
    dT_ss_exact = q0 * (L_cm / mat.kappa_W_cmK + r_pkg)
    assert (res_pkg.T_surface_K[-1] - 300.0) == pytest.approx(dT_ss_exact, rel=0.01)


def test_foster_thermal_network_limits() -> None:
    net = FosterThermalNetwork(R_K_W=(0.5, 1.5, 3.0), tau_s=(1e-4, 1e-2, 1.0))
    assert net.R_th_total == pytest.approx(5.0)
    assert float(net.z_th(0.0)) == pytest.approx(0.0)
    assert float(net.z_th(100.0)) == pytest.approx(5.0, rel=1e-9)
