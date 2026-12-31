"""Fast tests for 4H-SiC power-device materials, structures, and GP-BO design optimization."""

from __future__ import annotations

import numpy as np
import pytest

from simtcad.ai.design_agent import DesignAgent, DesignGoal
from simtcad.design_presets import design_sic_dmosfet, design_sic_jbs, design_sic_sbd
from simtcad.device.sic import (
    build_sic_dmosfet_2d,
    build_sic_drift_diode,
    build_sic_jbs_2d,
    build_sic_jte_diode_2d,
    build_sic_umosfet_2d,
    sic_diode_forward_iv,
    sic_mosfet_transfer_and_ron,
    sic_poisson_bv_2d,
    sic_sbd_analytic_jv,
    sic_unipolar_npt_point,
    sic_unipolar_optimal_pt,
)
from simtcad.materials_sic import (
    aluminium_ionized_fraction,
    caughey_thomas_sic,
    kimoto_mobility_parallel,
    kimoto_sic_limit_ron_sp,
    nitrogen_ionized_fraction,
    schottky_barrier_lowering_ev,
)


def test_sic_anisotropic_mobility_and_pearson_bardeen() -> None:
    # Kimoto 2019 measured c-axis Hall mobility 912 cm^2/Vs at 2.4e16 cm^-3
    mu_par = float(kimoto_mobility_parallel(2.4e16))
    assert abs(mu_par - 912.0) / 912.0 < 0.02
    mu_perp = float(caughey_thomas_sic(2.4e16, carrier='n', direction='perp'))
    mu_par_ct = float(caughey_thomas_sic(2.4e16, carrier='n', direction='par'))
    assert mu_par_ct == pytest.approx(mu_perp * 1.16, rel=1e-6)
    # Pearson-Bardeen screening increases ionized fraction at high doping
    _, f0 = nitrogen_ionized_fraction(1e17, two_site=True, doping_dependent=False)
    _, f1 = nitrogen_ionized_fraction(1e17, two_site=True, doping_dependent=True)
    assert f1 > f0
    _, fa0 = aluminium_ionized_fraction(1e18, doping_dependent=False)
    _, fa1 = aluminium_ionized_fraction(1e18, doping_dependent=True)
    assert fa1 > fa0
    # Image-force barrier lowering at 2 MV/cm is ~0.17 eV
    dphi = float(schottky_barrier_lowering_ev(2.0e6))
    assert 0.14 < dphi < 0.20


def test_kimoto_unipolar_optimal_pt_tradeoff() -> None:
    for bv in (1000.0, 3000.0, 10000.0):
        pt = sic_unipolar_optimal_pt(bv)
        ref = kimoto_sic_limit_ron_sp(bv) * 1e3
        assert abs(pt['ron_sp_mohm_cm2'] - ref) / ref < 0.10
        assert 0.24 <= pt['x_ratio'] <= 0.32
    # Optimal PT beats NPT at the same BV (~20-25% lower Ron,sp)
    pt1k = sic_unipolar_optimal_pt(1000.0)
    npt = sic_unipolar_npt_point(1.9e16)
    assert pt1k['ron_sp_mohm_cm2'] < npt['ron_sp_mohm_cm2']


def test_sbd_forward_iv_conservation_and_barrier_shift() -> None:
    m1 = build_sic_drift_diode(Nd=8e15, W_drift_um=9.5, kind='schottky', barrier_eV=1.19, nx=60)
    iv1 = sic_diode_forward_iv(m1, v_max=2.0, dv=0.1)
    assert iv1['converged']
    ana = sic_sbd_analytic_jv(iv1['voltage'], barrier_eV=1.19, Nd=8e15, W_drift_um=9.5)
    r_ana_perp = ana['r_drift_ohm_cm2'] * 1.16 * 1e3
    assert abs(iv1['ron_sp_mohm_cm2'] - r_ana_perp) / r_ana_perp < 0.06
    m2 = build_sic_drift_diode(Nd=8e15, W_drift_um=9.5, kind='schottky', barrier_eV=1.00, nx=60)
    iv2 = sic_diode_forward_iv(m2, v_max=2.0, dv=0.1)
    assert iv2['converged']
    assert abs((iv1['v_on_1A_cm2'] - iv2['v_on_1A_cm2']) - 0.19) < 0.03


def test_2d_jbs_forward_and_reverse_shielding() -> None:
    m_jbs = build_sic_jbs_2d(Nd=8e15, W_drift_um=10.0, Wp_half_um=1.0, Ws_half_um=1.5, barrier_eV=1.19, nx_p=7, nx_s=10, ny_p=8, ny_drift=16, ny_sub=4)
    iv = sic_diode_forward_iv(m_jbs, v_max=2.0, dv=0.2, anode_contacts=('anode_p', 'anode_s'))
    assert iv['converged'] and 0.6 < iv['ron_sp_mohm_cm2'] < 1.5
    r_jbs = sic_poisson_bv_2d(m_jbs, v_max=1800.0, high_contacts=('cathode',), dv=100.0)
    m_sbd = build_sic_jbs_2d(Nd=8e15, W_drift_um=10.0, Wp_half_um=0.0, Ws_half_um=2.5, barrier_eV=1.19, nx_s=8, ny_p=8, ny_drift=16, ny_sub=4)
    r_sbd = sic_poisson_bv_2d(m_sbd, v_max=2000.0, high_contacts=('cathode',), dv=100.0)
    assert r_jbs['bv'] is not None and r_sbd['bv'] is not None
    ix_s = np.where(m_jbs.x > m_jbs.sic_info['Wp'] + 0.1e-4)[0]
    assert float(np.max(r_jbs['Emag'][-1, ix_s])) < 0.7 * float(np.max(r_sbd['Emag'][-1, :]))


def test_2d_jte_improves_bv_over_unterminated() -> None:
    m0 = build_sic_jte_diode_2d(Nd=1e16, W_drift_um=12.0, Q_jte_cm2=0.0)
    m1 = build_sic_jte_diode_2d(Nd=1e16, W_drift_um=12.0, Q_jte_cm2=8.0e12)
    r0 = sic_poisson_bv_2d(m0, v_max=1500.0, high_contacts=('cathode',), dv=50.0)
    r1 = sic_poisson_bv_2d(m1, v_max=1500.0, high_contacts=('cathode',), dv=50.0)
    assert r0['bv'] is not None and r1['bv'] is not None
    assert r1['bv'] > 2.0 * r0['bv']


def test_2d_planar_dmosfet_and_trench_umosfet() -> None:
    md = build_sic_dmosfet_2d(Nd_drift=2e16, W_drift_um=5.2, W_jfet_half_um=0.6, N_jfet=4e16, t_ox_nm=40.0, Dit_cm2=5e11, Qf_cm2=2e11, channel_mu_scale=0.05)
    tr_d = sic_mosfet_transfer_and_ron(md, vgs_max=20.0, vds_lin=0.1, n_pts=11)
    assert tr_d['converged'] and 0.5 < tr_d['ron_sp_mohm_cm2'] < 5.0
    bv_d = sic_poisson_bv_2d(md, v_max=1100.0, high_contacts=('drain',), dv=50.0)
    assert bv_d['bv'] is not None and 650.0 < bv_d['bv'] < 1000.0

    mu = build_sic_umosfet_2d(Nd_drift=2e16, W_drift_um=6.0, t_ox_nm=50.0, Dit_cm2=1e12, channel_mu_scale=0.05)
    tr_u = sic_mosfet_transfer_and_ron(mu, vgs_max=20.0, vds_lin=0.1, n_pts=11)
    assert tr_u['converged'] and 0.3 < tr_u['ron_sp_mohm_cm2'] < 3.0


def test_sic_design_presets_and_gpbo_agent() -> None:
    for fn in (design_sic_sbd, design_sic_jbs, design_sic_dmosfet):
        m = fn().build()
        assert m.nx >= 10 and m.ny >= 10
    agent = DesignAgent(provider='auto')
    rep = agent.design(DesignGoal(device_type='sic_power', metric='ron_sp_mohm_cm2', target_value=1200.0, max_evals=24))
    assert rep.verified_by_physics_solver
    assert rep.best_params['bv_v'] >= 1188.0
    opt = sic_unipolar_optimal_pt(1200.0)['ron_sp_mohm_cm2']
    assert rep.best_params['ron_sp_mohm_cm2'] < 1.35 * opt
