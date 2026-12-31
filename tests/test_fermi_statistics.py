"""Tests for Fermi-Dirac carrier statistics, generalized Einstein relation, and FD solvers."""

from __future__ import annotations

import math
import numpy as np
import pytest
from scipy import integrate

from simtcad.constants import MaterialParams
from simtcad.device.analytic import extract_diode_ideality, extract_mosfet_metrics
from simtcad.device.solver2d import DeviceSolver2D, SolverConfig
from simtcad.device.solver3d import DeviceSolver3D, SolverConfig3D
from simtcad.device.statistics import (
    auger_recombination_fd,
    degeneracy_quantities,
    fermi_half,
    fermi_half_aymerich_humet,
    fermi_half_blakemore,
    fermi_mhalf,
    generalized_einstein_factor,
    incomplete_ionization_fd,
    inv_fermi_half,
    inv_fermi_half_joyce_dixon,
    inv_fermi_half_nilsson,
    normalize_statistics,
    scharfetter_gummel_fd_edges,
    srh_recombination_fd,
)
from simtcad.device.transient import RampWaveform, TransientConfig
from simtcad.geom.mesh2d import build_gan_1d_cap, build_mosfet_2d, build_pn_diode_2d
from simtcad.geom.mesh3d import build_pn_diode_3d
from simtcad.materials import algan_material, ambacher_2deg_ns
from simtcad.triage import capabilities as cap

_SQRT_PI = math.sqrt(math.pi)


def _quad_f_half(eta: float) -> float:
    t0 = math.sqrt(max(eta, 0.0))
    tm = math.sqrt(max(eta, 0.0) + 700.0)
    bp = [t0] if t0 > 0.0 else []
    val, _ = integrate.quad(
        lambda t: (4.0 * t * t / _SQRT_PI) / (1.0 + math.exp(t * t - eta)) if t * t - eta < 700.0 else 0.0,
        0.0, tm, points=bp, epsabs=0.0, epsrel=1e-13, limit=400,
    )
    return float(val)


def _quad_f_mhalf(eta: float) -> float:
    t0 = math.sqrt(max(eta, 0.0))
    tm = math.sqrt(max(eta, 0.0) + 700.0)
    bp = [t0] if t0 > 0.0 else []
    val, _ = integrate.quad(
        lambda t: (2.0 / _SQRT_PI) / (1.0 + math.exp(t * t - eta)) if t * t - eta < 700.0 else 0.0,
        0.0, tm, points=bp, epsabs=0.0, epsrel=1e-13, limit=400,
    )
    return float(val)


def test_fermi_integrals_and_inverse_accuracy() -> None:
    """F_{1/2}, F_{-1/2}, and F_{1/2}^{-1} must achieve < 1e-6 relative error vs quadrature."""
    etas = np.array([-40.0, -20.0, -10.0, -4.0, -1.0, 0.0, 1.0, 4.0, 10.0, 25.0, 50.0, 120.0])
    f_exact = np.array([_quad_f_half(float(e)) for e in etas])
    fm_exact = np.array([_quad_f_mhalf(float(e)) for e in etas])

    assert float(np.max(np.abs(fermi_half(etas) - f_exact) / f_exact)) < 1.0e-9
    assert float(np.max(np.abs(fermi_mhalf(etas) - fm_exact) / fm_exact)) < 1.0e-9

    eta_inv = inv_fermi_half(f_exact)
    assert float(np.max(np.abs(eta_inv - etas) / np.maximum(np.abs(etas), 1.0))) < 1.0e-9

    # Reference literature approximations within their published tolerances
    assert float(np.max(np.abs(fermi_half_aymerich_humet(etas) - f_exact) / f_exact)) < 1.0e-2
    assert float(np.max(np.abs(fermi_half_blakemore(etas) - f_exact) / f_exact)) < 1.0e-2
    u_mod = fermi_half(np.array([-5.0, -1.0, 0.0, 1.0, 2.0]))
    assert float(np.max(np.abs(inv_fermi_half_joyce_dixon(u_mod) - np.array([-5.0, -1.0, 0.0, 1.0, 2.0])))) < 1.0e-3
    assert float(np.max(np.abs(inv_fermi_half_nilsson(f_exact) - etas) / np.maximum(np.abs(etas), 1.0))) < 3.0e-2

    # Generalized Einstein factor limits: -> 1 (non-degenerate), -> 2*eta/3 (strongly degenerate)
    assert abs(float(generalized_einstein_factor(-20.0)) - 1.0) < 1.0e-8
    assert abs(float(generalized_einstein_factor(100.0)) / (2.0 * 100.0 / 3.0) - 1.0) < 1.0e-3
    assert normalize_statistics('Fermi-Dirac') == 'fermi'
    assert normalize_statistics('Boltzmann') == 'boltzmann'
    with pytest.raises(ValueError):
        normalize_statistics('invalid_stat')


def test_modified_sg_equilibrium_zero_flux_and_jacobian() -> None:
    """Modified SG must give exact zero flux at degenerate heterojunction equilibrium and exact Jacobian."""
    vt = 0.02585199
    Nc = np.array([2.8e19, 2.2e18])
    Nv = np.array([1.04e19, 4.6e19])
    Ec0 = np.array([0.56, 0.35])
    Ev0 = np.array([-0.56, -3.05])
    psi = np.array([0.68, 0.55])  # strongly degenerate on both sides
    eta_n = (psi - Ec0) / vt
    eta_p = (Ev0 - psi) / vt
    n_eq = Nc * fermi_half(eta_n)
    p_eq = Nv * fermi_half(eta_p)
    Vn = -Ec0 + vt * np.log(Nc / 1.0e10)
    Vp = -Ev0 - vt * np.log(Nv / 1.0e10)
    dVn = np.array([Vn[1] - Vn[0]])
    dVp = np.array([Vp[1] - Vp[0]])
    mu_n, mu_p = np.array([1000.0]), np.array([400.0])
    ew, ed = np.array([1.0e-4]), np.array([1.0e-5])

    def eval_sg(psi_, n_, p_):
        _, lgn, _, _, dlgn = degeneracy_quantities(n_, Nc)
        _, lgp, _, _, dlgp = degeneracy_quantities(p_, Nv)
        return scharfetter_gummel_fd_edges(
            psi_[0:1], psi_[1:2], n_[0:1], n_[1:2], p_[0:1], p_[1:2],
            lgn[0:1], lgn[1:2], dlgn[0:1], dlgn[1:2],
            lgp[0:1], lgp[1:2], dlgp[0:1], dlgp[1:2],
            dVn, dVp, mu_n, mu_p, ew, ed, vt,
        )

    # Exact zero flux at degenerate heterojunction equilibrium
    res_eq = eval_sg(psi, n_eq, p_eq)
    scale_n = float(ew[0] * 1.602e-19 * mu_n[0] * vt / ed[0] * np.max(n_eq))
    assert abs(float(res_eq[0][0])) / scale_n < 1.0e-12
    assert abs(float(res_eq[5][0])) < 1.0e-12

    # Non-equilibrium finite-difference Jacobian check
    n_ne = np.array([8.0e19, 6.0e18])
    p_ne = np.array([5.0e18, 8.0e19])
    In0, dIn_pu, dIn_pv, dIn_nu, dIn_nv, Ip0, dIp_pu, dIp_pv, dIp_pu_p, dIp_pv_p = eval_sg(psi, n_ne, p_ne)
    eps = 1.0e-6
    for i, an in enumerate((dIn_pu[0], dIn_pv[0])):
        pp, pm = psi.copy(), psi.copy()
        pp[i] += eps; pm[i] -= eps
        fd = (eval_sg(pp, n_ne, p_ne)[0][0] - eval_sg(pm, n_ne, p_ne)[0][0]) / (2.0 * eps)
        assert abs(an - fd) / abs(fd) < 1.0e-7
    for i, an in enumerate((dIn_nu[0], dIn_nv[0])):
        dn = n_ne[i] * eps
        np_, nm_ = n_ne.copy(), n_ne.copy()
        np_[i] += dn; nm_[i] -= dn
        fd = (eval_sg(psi, np_, p_ne)[0][0] - eval_sg(psi, nm_, p_ne)[0][0]) / (2.0 * dn)
        assert abs(an - fd) / abs(fd) < 1.0e-7
    for i, an in enumerate((dIp_pu_p[0], dIp_pv_p[0])):
        dp = p_ne[i] * eps
        pp_, pm_ = p_ne.copy(), p_ne.copy()
        pp_[i] += dp; pm_[i] -= dp
        fd = (eval_sg(psi, n_ne, pp_)[5][0] - eval_sg(psi, n_ne, pm_)[5][0]) / (2.0 * dp)
        assert abs(an - fd) / abs(fd) < 1.0e-7


def test_fd_incomplete_ionization_and_recombination_consistency() -> None:
    """FD incomplete ionization & SRH/Auger derivatives match FD; equilibrium R = 0."""
    vt = 0.02585199
    Nc = np.array([2.2e18, 2.8e19])
    Nv = np.array([4.6e19, 1.04e19])
    Nd = np.array([1.0e19, 0.0])
    Na = np.array([0.0, 2.0e19])
    ED = np.array([0.015, 0.0])
    EA = np.array([0.0, 0.17])
    gD = np.array([2.0, 2.0])
    gA = np.array([4.0, 4.0])
    n = np.array([5.0e18, 1.0e10])
    p = np.array([1.0e10, 5.0e18])

    Nd_p, Na_m, dNd_dn, dNa_dp = incomplete_ionization_fd(Nd, Na, n, p, Nc, Nv, ED, EA, gD, gA, vt)
    eps = 1.0e-6
    dn = n[0] * eps
    Nd_hi = incomplete_ionization_fd(Nd, Na, n + np.array([dn, 0.0]), p, Nc, Nv, ED, EA, gD, gA, vt)[0][0]
    Nd_lo = incomplete_ionization_fd(Nd, Na, n - np.array([dn, 0.0]), p, Nc, Nv, ED, EA, gD, gA, vt)[0][0]
    assert abs(dNd_dn[0] - (Nd_hi - Nd_lo) / (2.0 * dn)) / abs(dNd_dn[0]) < 1.0e-7

    dp = p[1] * eps
    Na_hi = incomplete_ionization_fd(Nd, Na, n, p + np.array([0.0, dp]), Nc, Nv, ED, EA, gD, gA, vt)[1][1]
    Na_lo = incomplete_ionization_fd(Nd, Na, n, p - np.array([0.0, dp]), Nc, Nv, ED, EA, gD, gA, vt)[1][1]
    assert abs(dNa_dp[1] - (Na_hi - Na_lo) / (2.0 * dp)) / abs(dNa_dp[1]) < 1.0e-7

    # Equilibrium mass-action law: R_SRH = R_Auger = 0 identically even when degenerate
    eta_n = np.array([4.0, -30.0])
    Eg = np.array([1.12, 1.12])
    eta_p = -Eg / vt - eta_n
    ni = np.sqrt(Nc * Nv) * np.exp(-Eg / (2.0 * vt))
    n_eq = Nc * fermi_half(eta_n)
    p_eq = Nv * fermi_half(eta_p)
    _, _, gn, _, dlgn = degeneracy_quantities(n_eq, Nc)
    _, _, gp, _, dlgp = degeneracy_quantities(p_eq, Nv)
    R_srh, _, _ = srh_recombination_fd(n_eq, p_eq, ni, np.full(2, 1e-7), np.full(2, 1e-7), gn, gp, dlgn, dlgp)
    R_aug, _, _ = auger_recombination_fd(n_eq, p_eq, ni, np.full(2, 2.8e-31), np.full(2, 9.9e-32), gn, gp, dlgn, dlgp)
    r_scale = (n_eq * p_eq) / (1.0e-7 * (n_eq + p_eq + ni))
    assert float(np.max(np.abs(R_srh) / np.maximum(r_scale, 1.0))) < 1.0e-10
    aug_scale = (2.8e-31 * n_eq + 9.9e-32 * p_eq) * (n_eq * p_eq)
    assert float(np.max(np.abs(R_aug) / np.maximum(aug_scale, 1.0))) < 1.0e-10


def test_nondegenerate_diode_and_mosfet_limits() -> None:
    """Boltzmann reference values are unchanged; FD matches closely in non-degenerate limit."""
    mat = MaterialParams()
    m_d = build_pn_diode_2d(length_um=2.0, height_um=0.5, junction_um=1.0, Na=1.0e16, Nd=1.0e16, nx_half=35, ny=5)
    vas = np.linspace(-0.5, 0.7, 25)
    s_b = DeviceSolver2D(m_d, mat, SolverConfig(mobility_model='constant', enable_srh=True, statistics='boltzmann'))
    s_f = DeviceSolver2D(m_d, mat, SolverConfig(mobility_model='constant', enable_srh=True, statistics='fermi'))
    rb = s_b.sweep_bias('anode', vas, reset_equilibrium=True)
    rf = s_f.sweep_bias('anode', vas, reset_equilibrium=True)
    Ib = np.array([r.currents['anode'] for r in rb])
    If = np.array([r.currents['anode'] for r in rf])
    assert all(r.converged for r in rf)
    idx06 = int(np.argmin(np.abs(vas - 0.6)))
    assert abs(Ib[idx06] - 3.63933e-4) / 3.63933e-4 < 1.0e-4
    n_id_b, _ = extract_diode_ideality(vas, np.abs(Ib), mat=mat)
    assert abs(n_id_b - 1.0531) < 5.0e-4
    assert abs(If[idx06] - Ib[idx06]) / Ib[idx06] < 1.0e-3

    m_m = build_mosfet_2d(
        L_gate_um=1.0, L_sd_um=0.5, H_si_um=0.8, t_ox_nm=15.0, xj_um=0.15,
        Na_sub=1.0e17, Nd_sd=1.0e19, workfunction_shift=-0.56,
        nx_sd=10, nx_ch=24, ny_si_surf=14, ny_si_bulk=8, ny_ox=4,
    )
    vgs = np.linspace(0.0, 2.0, 21)
    sm_b = DeviceSolver2D(m_m, mat, SolverConfig(mobility_model='constant', statistics='boltzmann'))
    sm_f = DeviceSolver2D(m_m, mat, SolverConfig(mobility_model='constant', statistics='fermi'))
    sm_b.solve_equilibrium(); sm_b.solve_bias({'drain': 0.05})
    sm_f.solve_equilibrium(); sm_f.solve_bias({'drain': 0.05})
    id_b = np.array([r.currents['drain'] for r in sm_b.sweep_bias('gate', vgs, fixed_biases={'drain': 0.05})])
    id_f = np.array([r.currents['drain'] for r in sm_f.sweep_bias('gate', vgs, fixed_biases={'drain': 0.05})])
    mb = extract_mosfet_metrics(vgs, np.abs(id_b), Vd=0.05)
    mf = extract_mosfet_metrics(vgs, np.abs(id_f), Vd=0.05)
    assert abs(mb.vth_extrap - 0.645) < 2.0e-3
    assert abs(mb.ss_mv_dec - 89.93) < 0.1
    assert abs(mf.vth_extrap - mb.vth_extrap) < 5.0e-3


def test_degenerate_nplus_equilibrium_fermi_level() -> None:
    """Heavily doped n+ equilibrium Fermi level matches exact V_T * F_{1/2}^{-1}(Nd/Nc)."""
    vt = MaterialParams().V_T
    for nd in (1.0e19, 1.0e20, 5.0e20):
        m = build_pn_diode_2d(length_um=0.5, height_um=0.2, Na=nd, Nd=nd, nx_half=5, ny=3)
        m.Nd = np.full_like(m.net_doping, nd)
        m.Na = np.zeros_like(m.net_doping)
        m.net_doping = m.Nd.copy()
        m.total_doping = m.Nd.copy()
        s = DeviceSolver2D(m, config=SolverConfig(statistics='fermi', enable_incomplete_ionization=False))
        r = s.solve_equilibrium()
        assert r.converged
        ef_minus_ec = float(-r.Ec[1, 5])
        exact = float(vt * inv_fermi_half(nd / s.node_Nc[0]))
        assert abs(ef_minus_ec - exact) < 1.0e-10


def test_gan_1d_2deg_fermi_vs_ambacher() -> None:
    """GaN 1D 2DEG with FD lowers peak density, raises E_F-E_c, and matches self-consistent Ambacher."""
    m = build_gan_1d_cap(al_fraction=0.25, t_bar_nm=22.0, gate_workfunction_eV=5.15)
    r_b = DeviceSolver2D(m, config=SolverConfig(mobility_model='gan_2deg', statistics='boltzmann')).solve_equilibrium()
    r_f = DeviceSolver2D(m, config=SolverConfig(mobility_model='gan_2deg', statistics='fermi')).solve_equilibrium()
    assert r_f.converged
    ns_b = r_b.sheet_electron_density()
    ns_f = r_f.sheet_electron_density()
    ef_b = -float(np.min(r_b.Ec[:, m.nx // 2]))
    ef_f = -float(np.min(r_f.Ec[:, m.nx // 2]))
    assert ns_f < ns_b
    assert ef_f > ef_b
    phi_b = 5.15 - algan_material(0.25).chi
    ns_amb = ambacher_2deg_ns(0.25, 22.0e-7, phi_b, E_F_eV=ef_f)
    assert abs(ns_f - ns_amb) / ns_amb < 0.015


def test_solver3d_and_transient_fermi_hooks() -> None:
    """3D solver and transient solver converge and match Boltzmann closely in non-degenerate limit."""
    m3 = build_pn_diode_3d(length_um=2.0, height_um=0.5, width_um=0.5, Na=1.0e16, Nd=1.0e16, nx_half=10, ny=3, nz=3)
    s3_b = DeviceSolver3D(m3, config=SolverConfig3D(mobility_model='constant', statistics='boltzmann'))
    s3_f = DeviceSolver3D(m3, config=SolverConfig3D(mobility_model='constant', statistics='fermi'))
    r3_b = s3_b.sweep_bias('anode', [0.0, 0.2, 0.4])[-1]
    r3_f = s3_f.sweep_bias('anode', [0.0, 0.2, 0.4])[-1]
    assert r3_f.converged
    assert abs(r3_f.currents['anode'] - r3_b.currents['anode']) / abs(r3_b.currents['anode']) < 1.0e-3

    m2 = build_pn_diode_2d(length_um=2.0, height_um=0.5, Na=1.0e16, Nd=1.0e16, nx_half=12, ny=3)
    s2_f = DeviceSolver2D(m2, config=SolverConfig(mobility_model='constant', statistics='fermi'))
    wf = RampWaveform(v_start=0.0, v_end=0.3, t_start=0.0, t_end=1.0e-9)
    tr = s2_f.solve_transient({'anode': wf, 'cathode': 0.0}, config=TransientConfig(method='bdf1', t_end=2.0e-9, dt_init=1e-10, dt_max=5e-10))
    assert tr.converged


def test_triage_fermi_capability_supported() -> None:
    """Triage capability registry marks statistics.fermi as supported."""
    assert cap.lookup('statistics.fermi').status == cap.SUPPORTED
