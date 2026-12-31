"""Tests for non-volatile memory models (floating gate, SONOS, retention, readout)."""
import math

import numpy as np
import pytest

from simtcad.device import memory as mem
from simtcad.device.tunneling import FNParams, fn_constants, fowler_nordheim_current

KOLODNY_FN = (1.88e-6, 2.55e8)


def fig4_cell():
    Ctot, Kw = 1.0e-13, 0.7
    c_tun = 0.1 * Ctot
    return mem.FloatingGateCell(c_pp=Kw * Ctot, c_tun=c_tun, c_gox=Ctot - Kw * Ctot - c_tun,
                                t_tun_cm=120e-8, a_tun_cm2=2e-8, vti=0.0, vt_init=-3.0,
                                fn_coeffs=KOLODNY_FN, direct_tunneling=False)


def test_coupling_ratio_and_charge_relation():
    c = fig4_cell()
    assert c.k_w == pytest.approx(0.7)
    q = c.charge_from_vt(2.0)
    assert q < 0  # programmed cell stores electrons
    assert c.vt_from_charge(q) == pytest.approx(2.0)
    # Kolodny Eq. (7): dVt = -Q_fg / C_pp
    assert 2.0 - c.vti == pytest.approx(-q / c.c_pp)


def test_fn_current_matches_analytic_formula():
    E = np.array([5e6, 7e6, 9e6, 1.1e7])
    A, B = fn_constants(3.15, 0.42)
    assert np.allclose(fowler_nordheim_current(E), mem.fn_current_analytic(E, A, B), rtol=1e-12)


def test_direct_tunneling_exceeds_fn_for_thin_oxide():
    from simtcad.device.tunneling import oxide_tunnel_current
    E = 6e6
    j_dt = float(oxide_tunnel_current(np.array([E]), 3e-7)[0])
    j_fn = float(fowler_nordheim_current(np.array([E]))[0])
    assert j_dt > j_fn
    j_thick = float(oxide_tunnel_current(np.array([E]), 10e-7)[0])
    assert j_thick == pytest.approx(j_fn, rel=1e-9)


def test_write_matches_kolodny_closed_form():
    c = fig4_cell()
    t = np.geomspace(1e-6, 1e6, 60)
    for vg in (15.0, 20.0, 25.0):
        r = c.transient(vg, 1e6, vt0=-3.0, t_eval=np.concatenate([[0.0], t]))
        ana = mem.kolodny_write_analytic(t, vg, c, vt0=-3.0)
        assert np.max(np.abs(r.vt[1:] - ana)) < 1e-5
        assert np.all(np.diff(r.vt) >= -1e-9)


def test_erase_matches_kolodny_closed_form():
    c = fig4_cell()
    t = np.geomspace(1e-6, 1e-1, 40)
    r = c.transient(18.0, 1e-1, mode="erase", vt0=6.0, t_eval=np.concatenate([[0.0], t]))
    ana = mem.kolodny_erase_analytic(t, 18.0, c, 6.0)
    assert np.max(np.abs(r.vt[1:] - ana)) < 1e-5
    assert r.vt[-1] < 6.0


def test_program_curve_is_approximately_logarithmic():
    c = fig4_cell()
    t = np.geomspace(1e-4, 1e2, 80)
    r = c.transient(20.0, 1e2, vt0=-3.0, t_eval=np.concatenate([[0.0], t]))
    lt = np.log10(r.t[1:])
    slope = np.gradient(r.vt[1:], lt)
    assert np.all(slope > 0.3)
    # slope varies by less than a factor ~3 over six decades
    assert slope.max() / slope.min() < 3.0


def test_ispp_step_approaches_increment():
    c = fig4_cell()
    o = c.ispp(12.0, 0.5, 24, 1e-3, vt0=-3.0)
    assert o["delta_vt_per_pulse"][-1] == pytest.approx(0.5, rel=1e-3)


def test_sonos_program_saturates_and_erase_reverses():
    s = mem.SonosCell()
    p = s.transient(10.0, 1e-2)
    assert p.vt_shift[-1] == pytest.approx(s.delta_vt(s.n_trap_max), rel=1e-6)
    e = s.transient(-10.0, 1.0, n0=float(p.n_t[-1]))
    assert e.vt_shift[-1] < 0.0
    assert e.vt_shift[-1] == pytest.approx(-s.delta_vt(s.n_trap_max), rel=1e-3)


def test_retention_arrhenius_fit_recovers_activation_energy():
    m = mem.RetentionModel(ea_eV=1.1, tau0_s=1e-3)
    T = np.array([398.15, 423.15, 448.15, 473.15])
    tau = np.array([m.tau(x) for x in T])
    Ea, tau0 = mem.fit_arrhenius(T, tau)
    assert Ea == pytest.approx(1.1, rel=1e-9)
    assert tau0 == pytest.approx(1e-3, rel=1e-6)
    # 10-year extrapolation
    assert math.exp(-mem.TEN_YEARS_S / m.tau(358.15)) > 0.99


def test_retention_in_transient_matches_exponential():
    c = fig4_cell()
    m = mem.RetentionModel(ea_eV=1.1, tau0_s=1e-3)
    r = c.transient(0.0, 1e8, vt0=3.0, retention=m, T=473.15)
    frac = r.q_fg / r.q_fg[0]
    assert np.max(np.abs(frac - m.remaining(r.t, 473.15))) < 1e-6
    s = mem.SonosCell(emission=mem.RetentionModel(ea_eV=1.0, tau0_s=1e-5))
    rs = s.transient(0.0, 1e8, n0=5e12, T=423.15, thermal_emission=True, tunneling=False)
    assert np.max(np.abs(rs.n_t / 5e12 - s.emission.remaining(rs.t, 423.15))) < 1e-5


def test_mosfet_readout_shift_matches_charge():
    from simtcad.constants import EPS_0, Q_E
    Cox = 3.9 * EPS_0 / 8e-7
    sigma = -1.0 * Cox / Q_E  # expect +1 V shift
    ro = mem.mosfet_readout([0.0, sigma], t_ox_nm=8.0)
    shift = ro[1]["vth_const_current"] - ro[0]["vth_const_current"]
    assert shift == pytest.approx(1.0, abs=0.02)


def test_fg_program_erase_window_and_che_self_limiting():
    fg = mem.preset_fg_nand_cell(t_tun_nm=8.5)
    win = fg.program_erase_window(v_pgm=18.0, t_pgm=1e-3, v_ers=18.0, t_ers=5e-3)
    assert win["vt_pgm"] > win["vt_ers"]
    assert win["window_v"] > 4.0
    assert win["read_margin_v"] == pytest.approx(0.5 * win["window_v"])

    nor = mem.preset_fg_nor_cell()
    tr4 = nor.che_program_transient(vg=9.0, vd=4.0, t_end=1e-3)
    tr6 = nor.che_program_transient(vg=9.0, vd=6.0, t_end=1e-3)
    assert tr4.vt[-1] > tr4.vt[0] + 2.0
    # Higher Vd accelerates CHE programming (higher Vth at 1 us)
    vt4_1us = float(np.interp(1e-6, tr4.t, tr4.vt))
    vt6_1us = float(np.interp(1e-6, tr6.t, tr6.vt))
    assert vt6_1us > vt4_1us + 1.0
    # Self-limiting: slope in final decade is much smaller than peak slope
    assert (tr6.vt[-1] - float(np.interp(1e-4, tr6.t, tr6.vt))) < 0.2


def test_fg_tunnel_out_retention_tradeoff():
    c_thin = mem.preset_fg_nand_cell(t_tun_nm=4.0)
    c_thick = mem.preset_fg_nand_cell(t_tun_nm=8.0)
    r_thin = c_thin.retention_tunnel_out(2.5, t_end=mem.TEN_YEARS_S, T=358.15,
                                         t_eval=np.array([0.0, mem.TEN_YEARS_S]))
    r_thick = c_thick.retention_tunnel_out(2.5, t_end=mem.TEN_YEARS_S, T=358.15,
                                           t_eval=np.array([0.0, mem.TEN_YEARS_S]))
    assert r_thin.vt[-1] < 2.0
    assert r_thick.vt[-1] > 2.49


def test_sonos_tmodel_and_distributed_retention_yu2026():
    # Yu et al. (Processes 2026, 14(4), 721) Fig. 3(a)-(b), -400 mV (47% CL)
    yu_fig3a = {
        200.0: (46.99, -1024.3),
        225.0: (48.593, -977.39),
        250.0: (49.698, -908.7),
        275.0: (59.355, -937.66),
    }
    T_K = np.array([tc + 273.15 for tc in yu_fig3a])
    t_fail = np.array([math.exp((-400.0 - b) / a) for a, b in yu_fig3a.values()])
    tm = mem.TModelRetention.fit(T_K, t_fail)
    assert tm.t0_k == pytest.approx(17.32, rel=0.02)
    assert tm.effective_ea_ev(358.15) == pytest.approx(0.64, rel=0.08)
    ttf_yr = tm.predict_lifetime(358.15) / (365.25 * 86400.0)
    assert 12.0 < ttf_yr < 16.0  # paper reports 14.2 yr

    # Distributed trap retention produces log-time decay and accelerates with T
    cell = mem.SonosCell(t_tun_nm=2.0, t_n_nm=6.0, t_blk_nm=3.5, t_hk_nm=3.5, eps_hk_rel=25.0)
    cell.distributed_retention = mem.DistributedTrapRetention(
        e_min_ev=1.128, e_max_ev=1.766, nu_th_hz=10.0 ** 8.01, nu_tun_hz=1e13
    )
    t = np.geomspace(1e4, 3e5, 8)
    rem_200, _ = cell.retention_distributed(0.75, t, 473.15)
    rem_275, _ = cell.retention_distributed(0.75, t, 548.15)
    assert np.all(np.diff(rem_200) < 0)
    assert rem_275[-1] < rem_200[-1]
    # Matches Yu et al. 200 C curve within 10 mV RMS
    meas_200 = (46.99 * np.log(t) - 1024.3) / (-750.0)
    rms_mv = float(np.sqrt(np.mean(((rem_200 - meas_200) * 750.0) ** 2)))
    assert rms_mv < 10.0


def test_sonos_program_speed_vs_vpgm_and_tanos_preset():
    cell = mem.preset_tanos_cell(t_tun_nm=4.0, t_nit_nm=7.0, t_blk_nm=10.0)
    assert cell.eot_nm < 4.0 + 7.0 + 10.0  # high-k nitride and Al2O3 reduce EOT
    t14 = cell.time_to_delta_vt(14.0, 2.0, t_max=10.0)
    t16 = cell.time_to_delta_vt(16.0, 2.0, t_max=10.0)
    assert t16 < t14 * 0.2


def test_fefet_preisach_memory_window_scaling():
    fe5 = mem.preset_fefet_cell(t_fe_nm=5.0, e_c_mv_cm=1.0)
    fe10 = mem.preset_fefet_cell(t_fe_nm=10.0, e_c_mv_cm=1.0)
    fe15 = mem.preset_fefet_cell(t_fe_nm=15.0, e_c_mv_cm=1.0)
    mw5 = fe5.memory_window()["mw_v"]
    mw10 = fe10.memory_window()["mw_v"]
    mw15 = fe15.memory_window()["mw_v"]
    # Linear scaling with t_FE and < ideal 2*Ec*tFE due to linear dielectric capacitance
    assert mw10 == pytest.approx(2.0 * mw5, rel=1e-3)
    assert mw15 == pytest.approx(3.0 * mw5, rel=1e-3)
    assert 0.8 * fe10.memory_window_analytic() < mw10 < fe10.memory_window_analytic()


def test_memory_design_presets_and_design_agent():
    from simtcad.design_presets import design_fg_nand_cell, design_sonos_cell
    from simtcad.ai.design_agent import DesignAgent, DesignGoal

    s_fg = design_fg_nand_cell()
    s_so = design_sonos_cell()
    assert len(s_fg.regions) == 4
    assert len(s_so.regions) == 4

    agent = DesignAgent(provider="offline")
    r_fg = agent.design(DesignGoal.from_natural_language(
        "Design a floating-gate NAND flash cell for 1 ms program time and 10-year retention",
        max_evals=8,
    ))
    assert r_fg.verified_by_physics_solver is True
    assert r_fg.best_params["retention_10yr_frac"] >= 0.85
    assert 1e-4 <= r_fg.best_achieved <= 5e-3
    assert "fg_memory" in r_fg.toml_deck

    r_so = agent.design(DesignGoal.from_natural_language(
        "Design a SONOS charge-trap cell for 1 ms program time and 10-year retention",
        max_evals=8,
    ))
    assert r_so.verified_by_physics_solver is True
    assert r_so.best_params["retention_10yr_frac"] >= 0.70
    assert 1e-4 <= r_so.best_achieved <= 5e-3
    assert "sonos_memory" in r_so.toml_deck
