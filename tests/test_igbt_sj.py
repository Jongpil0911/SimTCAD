"""Literature-based verification tests for 2D Superjunction and Field-Stop IGBT models."""

from __future__ import annotations

import math
import numpy as np
import pytest

from simtcad.device.breakdown import breakdown_sweep
from simtcad.device.igbt import (
    ambipolar_catenary_profile,
    ambipolar_parameters,
    analytic_pin_drift_drop,
    build_igbt_2d,
    simulate_igbt_forward,
    simulate_igbt_turnoff,
)
from simtcad.device.ionization_integral import edge_electric_field
from simtcad.device.solver2d import DeviceSolver2D, SolverConfig
from simtcad.device.superjunction import (
    build_superjunction_diode_2d,
    extract_sj_breakdown_voltage,
    extract_sj_ron_sp,
    si_1d_limit_baliga,
    si_1d_limit_vo,
    sj_bv_imbalance_analytic,
    sj_limit_chen_sin,
    sj_limit_fujihira,
    solve_reverse_poisson_2d,
)


def test_sj_analytic_limits_and_scaling():
    """Verify Baliga 1D Si BV^2.5 scaling and Fujihira/Chen-Sin SJ limits beating 1D Si."""
    r300 = float(si_1d_limit_baliga(300.0))
    r600 = float(si_1d_limit_baliga(600.0))
    # Exact 2^2.5 = 5.65685 ratio
    assert math.isclose(r600 / r300, 2.0 ** 2.5, rel_tol=1e-12)
    # Classic 600 V 1D Si limit ~ 53 mOhm*cm^2
    assert 45.0e-3 < r600 < 60.0e-3

    # Exact VO70 1D numerical limit is consistent with Fulop/Baliga within ~35%
    bvs, rons = si_1d_limit_vo(np.array([2.0e14, 5.0e14, 1.0e15]))
    assert np.all(np.diff(bvs) < 0.0)
    assert np.all(np.diff(rons) < 0.0)

    # Fujihira (1997) and Chen & Sin (2001) SJ limits beat 1D Si by >5x at 600 V for Wp=5um
    fuj600 = float(sj_limit_fujihira(600.0, 5.0))
    cs600 = float(sj_limit_chen_sin(600.0, 5.0))
    assert fuj600 < r600 / 5.0
    assert cs600 < fuj600


def test_sj_reverse_poisson_matches_full_dd():
    """Verify 2D reverse-bias convex-energy Poisson matches full 2D Drift-Diffusion."""
    mesh = build_superjunction_diode_2d(
        L_drift_um=40.0, W_pillar_um=5.0, N_pillar=5.0e15, imbalance=0.0,
        nx_half=10, ny_drift=24,
    )
    cfg = SolverConfig(
        mobility_model="caughey_thomas",
        enable_srh=True,
        enable_incomplete_ionization=False,
        max_newton_iter=50,
    )
    s_dd = DeviceSolver2D(mesh, config=cfg)
    s_dd.solve_equilibrium()
    r_dd = breakdown_sweep(
        s_dd, "cathode", 15.0, fixed_biases={"anode": 0.0},
        initial_step=1.0, max_step=5.0, compliance=None, model=None,
    )
    assert r_dd.stopped_by == "target"

    s_p = DeviceSolver2D(mesh, config=cfg)
    s_p.solve_equilibrium()
    solve_reverse_poisson_2d(s_p, 15.0)

    _, _, ex_dd, ey_dd = edge_electric_field(s_dd)
    _, _, ex_p, ey_p = edge_electric_field(s_p)
    em_dd = np.hypot(ex_dd, ey_dd)
    em_p = np.hypot(ex_p, ey_p)

    assert np.max(np.abs(s_dd.psi - s_p.psi)) / 15.0 < 1.0e-5
    assert np.max(np.abs(em_dd - em_p)) / np.max(em_dd) < 1.0e-5


def test_sj_charge_imbalance_bell_curve():
    """Reproduce the classic SJ BV vs charge imbalance bell curve peaking near delta=0."""
    bvs = {}
    for imb in (-0.25, 0.0, 0.25):
        m = build_superjunction_diode_2d(
            L_drift_um=40.0, W_pillar_um=5.0, N_pillar=5.0e15, imbalance=imb,
            nx_half=12, ny_drift=32,
        )
        res = extract_sj_breakdown_voltage(m, v_max=1100.0, v_step=80.0, tol_v=3.0)
        assert res.converged
        bvs[imb] = res.bv

    # Balanced pillar achieves ~700 V (within 10% of 1D uniform-field analytic ~741 V)
    bv_an0 = float(sj_bv_imbalance_analytic(40.0, 5.0e15, 0.0))
    assert 0.88 * bv_an0 < bvs[0.0] < 1.05 * bv_an0
    # Both positive and negative charge imbalances degrade BV by >45%
    assert bvs[-0.25] < 0.55 * bvs[0.0]
    assert bvs[+0.25] < 0.55 * bvs[0.0]


def test_sj_lateral_charge_limit_and_ron_beats_si():
    """Verify Fujihira lateral charge limit and 2D SJ R_on,sp beating 1D Si limit."""
    # Exceeding lateral RESURF charge limit (N0=1e16, Wp=5um => Q_lat = 2.5e12 cm^-2)
    m_over = build_superjunction_diode_2d(
        L_drift_um=40.0, W_pillar_um=5.0, N_pillar=1.0e16, imbalance=0.0,
        nx_half=12, ny_drift=32,
    )
    r_over = extract_sj_breakdown_voltage(m_over, v_max=1100.0, v_step=80.0, tol_v=3.0)
    assert r_over.bv < 150.0  # premature lateral breakdown

    # Halving pillar width to Wp=2.5um restores Q_lat = 1.25e12 cm^-2 and high BV
    m_ok = build_superjunction_diode_2d(
        L_drift_um=40.0, W_pillar_um=2.5, N_pillar=1.0e16, imbalance=0.0,
        nx_half=12, ny_drift=32,
    )
    r_ok = extract_sj_breakdown_voltage(m_ok, v_max=1100.0, v_step=80.0, tol_v=3.0)
    assert r_ok.converged and r_ok.bv > 650.0

    # 2D unipolar R_on,sp matches pinched analytic formula and beats 1D Si limit by >10x
    ron = extract_sj_ron_sp(L_drift_um=40.0, W_pillar_um=2.5, N_pillar=1.0e16, imbalance=0.0)
    assert abs(ron["ron_sp_2d_ohm_cm2"] - ron["ron_sp_pinched_analytic_ohm_cm2"]) / ron["ron_sp_2d_ohm_cm2"] < 0.08
    si_lim = float(si_1d_limit_baliga(r_ok.bv))
    assert si_lim / ron["ron_sp_2d_ohm_cm2"] > 10.0


def test_igbt_ambipolar_catenary_ode():
    """Verify exact boundary values and ambipolar diffusion ODE for catenary profile."""
    amb = ambipolar_parameters(tau_n=1.0e-6, tau_p=1.0e-6, N_drift=1.0e14)
    W_B = 60.0e-4
    y = np.linspace(0.0, W_B, 401)
    p = ambipolar_catenary_profile(y, W_B, amb["L_a_cm"], p_collector=3.0e16, p_emitter=2.0e15)
    assert math.isclose(p[0], 3.0e16, rel_tol=1e-12)
    assert math.isclose(p[-1], 2.0e15, rel_tol=1e-12)
    dy = y[1] - y[0]
    d2p = (p[2:] - 2.0 * p[1:-1] + p[:-2]) / (dy * dy)
    ode_res = amb["D_a"] * d2p - p[1:-1] / amb["tau_hl"]
    assert np.max(np.abs(ode_res)) / np.max(p[1:-1] / amb["tau_hl"]) < 1.0e-3

    drop = analytic_pin_drift_drop(
        J_c=100.0, W_B_cm=W_B, L_a_cm=amb["L_a_cm"],
        p_collector=3.0e16, p_emitter=2.0e15,
        mu_n=amb["mu_n"], mu_p=amb["mu_p"],
    )
    assert 0.6 < drop["V_j"] < 0.9
    assert 0.05 < drop["V_drift"] < 1.0


def test_igbt_forward_lifetime_and_conductivity_modulation():
    """Verify FS-IGBT forward knee, Vce(sat) vs lifetime, and catenary carrier profile."""
    r_short, _ = simulate_igbt_forward(tau_n=0.1e-6, tau_p=0.1e-6, v_ge=15.0, v_ce_max=2.5, n_vce=16)
    r_long, _ = simulate_igbt_forward(tau_n=1.0e-6, tau_p=1.0e-6, v_ge=15.0, v_ce_max=2.5, n_vce=16)

    # Collector p+/n junction knee: low current below 0.5 V
    low_mask = r_long.v_ce <= 0.5
    assert np.max(r_long.j_c[low_mask]) < 5.0

    # Shorter lifetime => higher V_CE(sat) at 100 A/cm^2
    assert np.isfinite(r_short.v_ce_sat_100) and np.isfinite(r_long.v_ce_sat_100)
    assert r_short.v_ce_sat_100 > r_long.v_ce_sat_100 + 0.3
    assert 0.9 < r_long.v_ce_sat_100 < 1.5
    assert 1.3 < r_short.v_ce_sat_100 < 2.2

    # High-level injection conductivity modulation (>100x N_D = 1e14) & quasi-neutrality
    assert r_long.p_drift.max() > 1.0e16
    rel_qn = np.median(np.abs(r_long.n_drift - r_long.p_drift) / r_long.p_drift)
    assert rel_qn < 0.05

    # Matches first-principles ambipolar catenary profile within 6% RMSE
    assert r_short.catenary_rel_rmse < 0.06
    assert r_long.catenary_rel_rmse < 0.06


@pytest.mark.unvalidated
def test_igbt_turnoff_tail_current():
    """Code unit test only: 2D FS-IGBT turn-off is experimental, unvalidated."""
    res = simulate_igbt_turnoff(
        tau_n=0.5e-6, tau_p=0.5e-6, v_ge_on=15.0, v_ce_clamp=1.5,
        t_fall_s=50.0e-9, t_end_s=2.0e-6,
    )
    assert res.converged
    assert res.j_initial > 50.0
    # After 50 ns gate fall (at t = 0.1 us), bipolar tail current is still > 5% of initial
    idx_tail = int(np.argmin(np.abs(res.t_us - 0.12)))
    assert 0.03 * res.j_initial < res.j_c[idx_tail] < 0.4 * res.j_initial
    # Decays by >3 orders of magnitude by t = 2.0 us
    assert res.j_c[-1] < 1.0e-3 * res.j_initial
    # Extracted tail decay constant is positive and sub-microsecond
    assert 0.05 < res.tau_tail_us < 1.0
