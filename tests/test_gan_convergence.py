"""Tests for GaN HEMT high-Vd and p-GaN convergence via tiered PTC."""

from __future__ import annotations

import numpy as np
import pytest

from simtcad.device.analytic import extract_hemt_metrics
from simtcad.device.solver2d import DeviceSolver2D, SolverConfig
from simtcad.geom.mesh2d import build_gan_hemt_dmode_2d, build_gan_hemt_pgate_2d


def test_dmode_reference_stack_converges_to_vd_10v() -> None:
    """Reference AlGaN/GaN cap+AlN D-mode HEMT (ns ~1.28e13) must converge to Vd=10 V."""
    m = build_gan_hemt_dmode_2d(
        L_g_um=2.0, L_sg_um=1.0, L_gd_um=6.0,
        al_fraction=0.25, t_bar_nm=20.0, t_aln_nm=1.2, t_cap_nm=1.0,
        H_ch_nm=150.0, H_buf_nm=2000.0, Nd_ch=1.0e15, N_trap_buf=1.0e17,
        gate_workfunction_eV=5.15, mu_2deg=1200.0, bowing_eg=1.0,
        nx_ohmic=4, nx_sg=8, nx_g=14, nx_gd=12, ny_buf=8, ny_ch=24, ny_bar=10,
    )
    cfg = SolverConfig(
        mobility_model="gan_2deg",
        enable_srh=True,
        max_newton_iter=50,
        max_bisect_depth=5,
        ptc_fallback=True,
        record_residual_history=True,
    )
    s = DeviceSolver2D(m, config=cfg)
    r_eq = s.solve_equilibrium()
    assert r_eq.converged
    ns = r_eq.sheet_electron_density()
    assert 1.15e13 < ns < 1.40e13

    vds = [0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 10.0]
    res = s.sweep_bias("drain", vds, fixed_biases={"gate": 0.0})
    assert all(r.converged for r in res), (
        f"Failed at Vds={[v for v, r in zip(vds, res) if not r.converged]}"
    )
    # PTC should have assisted at least one high-Vd step
    assert any(r.ptc_used for r in res)
    # Residual history recorded when enabled
    assert res[-1].residual_history is not None and len(res[-1].residual_history) >= 1

    ids_amm = np.array([r.currents["drain"] * 0.1 for r in res])
    # Monotonically increasing positive drain current up to 10 V
    assert np.all(np.diff(ids_amm) > 0.0)
    assert 0.5 < ids_amm[-1] < 3.0

    # KCL check at Vd = 10 V
    c10 = res[-1].currents
    kcl = abs(c10["drain"] + c10["source"] + c10.get("gate", 0.0) + c10.get("substrate", 0.0))
    assert kcl < 1.0e-4 * abs(c10["drain"])


def test_pgan_hemt_transfer_sweeps_fully_converge() -> None:
    """p-GaN gate HEMT transfer sweeps at Vd=0.1 V and Vd=10 V must achieve all_converged=True."""
    m = build_gan_hemt_pgate_2d(
        al_fraction=0.16, t_bar_nm=14.0, t_pgan_nm=80.0, Na_pgan=1.5e19, E_A_mg=0.17,
        L_g_um=1.2, L_sg_um=1.0, L_gd_um=2.0, gate_kind="ohmic",
    )
    cfg = SolverConfig(
        mobility_model="gan_2deg",
        enable_srh=True,
        max_newton_iter=50,
        max_bisect_depth=4,
        ptc_fallback=True,
    )
    s = DeviceSolver2D(m, config=cfg)
    assert s.solve_equilibrium().converged

    vgs = np.linspace(0.0, 3.0, 19)
    # Linear regime Vd = 0.1 V
    assert s.solve_bias({"drain": 0.1}).converged
    res_lin = s.sweep_bias("gate", vgs, fixed_biases={"drain": 0.1})
    assert all(r.converged for r in res_lin)
    met_lin = extract_hemt_metrics(
        vgs, np.array([r.currents["drain"] for r in res_lin]), Vd=0.1, W_cm=m.width
    )
    assert 0.5 < met_lin.vth_const_curr < 2.0

    # Saturation regime Vd = 10.0 V
    assert s.solve_equilibrium().converged
    res_ramp = s.sweep_bias("drain", [0.1, 0.5, 1.0, 2.0, 4.0, 7.0, 10.0], fixed_biases={"gate": 0.0})
    assert all(r.converged for r in res_ramp)
    res_sat = s.sweep_bias("gate", vgs, fixed_biases={"drain": 10.0})
    assert all(r.converged for r in res_sat)
    met_sat = extract_hemt_metrics(
        vgs, np.array([r.currents["drain"] for r in res_sat]), Vd=10.0, W_cm=m.width
    )
    assert 0.5 < met_sat.vth_const_curr < 2.0
    assert met_sat.id_max_a_mm > 0.3
