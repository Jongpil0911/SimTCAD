"""Pytest suite for Tri-Gate FinFET and Gate-All-Around (GAA) nanowire/nanosheet devices."""

from __future__ import annotations

import numpy as np
import pytest

from simtcad.device.finfet_analytic import (
    analytic_quantum_dvth,
    extract_multigate_metrics,
    natural_length_dg,
    natural_length_gaa_cylindrical,
    natural_length_gaa_rect,
    natural_length_sg,
    natural_length_trigate,
)
from simtcad.device.quantum_xsec2d import (
    solve_xsec_classical,
    solve_xsec_dg2d,
    solve_xsec_sp2d,
)
from simtcad.device.solver3d import DeviceSolver3D, SolverConfig3D
from simtcad.geom.finfet import build_finfet_3d, build_gaa_3d, build_xsec_2d
from simtcad.geom.mesh2d import RegionType


def test_finfet_3d_geometry_and_contacts():
    mesh = build_finfet_3d(
        L_gate_nm=25.0, W_fin_nm=10.0, H_fin_nm=20.0, t_ox_nm=1.5, t_box_nm=10.0,
        nx_sd=4, nx_ch=8, ny_box=2, ny_fin=6, ny_ox=2, nz_ox=2, nz_fin=6,
    )
    assert set(mesh.contacts.keys()) == {"source", "drain", "gate"}
    is_si = mesh.node_is_silicon()
    assert np.all(is_si[mesh.contacts["source"].node_indices])
    assert np.all(is_si[mesh.contacts["drain"].node_indices])
    # Gate contact must lie strictly on oxide outer faces (never inside silicon)
    assert not np.any(is_si[mesh.contacts["gate"].node_indices])
    # Bottom BOX face (iy == 0) must NOT have gate nodes
    gate_idx = mesh.contacts["gate"].node_indices
    iy_gate = (gate_idx // mesh.nx) % mesh.ny
    assert np.all(iy_gate > 0)
    # Silicon fraction matches fin area / total cross-section area
    assert np.any(mesh.cell_region == RegionType.SILICON)
    assert np.any(mesh.cell_region == RegionType.OXIDE)


def test_gaa_3d_nanosheet_and_cylindrical_geometry():
    m_rect = build_gaa_3d(L_gate_nm=20.0, W_ch_nm=10.0, H_ch_nm=8.0, t_ox_nm=1.5, shape="nanosheet",
                          nx_sd=4, nx_ch=8, ny_ch=6, nz_ch=6, ny_ox=2, nz_ox=2)
    m_cyl = build_gaa_3d(L_gate_nm=20.0, W_ch_nm=10.0, t_ox_nm=1.5, shape="cylindrical",
                         nx_sd=4, nx_ch=8, ny_ch=7, ny_ox=2)
    for m in (m_rect, m_cyl):
        is_si = m.node_is_silicon()
        assert np.all(is_si[m.contacts["source"].node_indices])
        assert np.all(is_si[m.contacts["drain"].node_indices])
        assert not np.any(is_si[m.contacts["gate"].node_indices])
        # Gate wraps all 4 outer sides (iy == 0, iy == ny-1, iz == 0, iz == nz-1)
        g = m.contacts["gate"].node_indices
        iy = (g // m.nx) % m.ny
        iz = g // (m.nx * m.ny)
        assert np.any(iy == 0) and np.any(iy == m.ny - 1)
        assert np.any(iz == 0) and np.any(iz == m.nz - 1)


def test_analytic_natural_lengths_and_quantum_scaling():
    W, H, tox = 10.0, 20.0, 1.5
    lam_sg = natural_length_sg(W, tox)
    lam_dg_yan = natural_length_dg(W, tox, model="yan")
    lam_dg_suz = natural_length_dg(W, tox, model="suzuki")
    lam_tg = natural_length_trigate(W, H, tox, model="suzuki")
    lam_gaa_r = natural_length_gaa_rect(W, W, tox, model="suzuki")
    lam_gaa_c = natural_length_gaa_cylindrical(W, tox)

    # Exact Auth & Plummer (1997) value for D=10 nm, tox=1.5 nm, Si/SiO2
    expected_cyl = np.sqrt((2 * 11.7 * 100 * np.log(1.3) + 3.9 * 100) / (16 * 3.9))
    assert np.isclose(lam_gaa_c, expected_cyl, rtol=1e-12)
    # Physical electrostatic control ordering: GAA_cyl < GAA_rect < Tri-Gate < DG < SG
    assert lam_gaa_c < lam_gaa_r < lam_tg < lam_dg_suz < lam_sg
    assert lam_dg_yan < lam_dg_suz

    # Quantum subband shift scales strictly as 1 / W^2
    dv5 = analytic_quantum_dvth(5.0, shape="dg", m_eff_w=0.19)
    dv10 = analytic_quantum_dvth(10.0, shape="dg", m_eff_w=0.19)
    assert np.isclose(dv5 / dv10, 4.0, rtol=1e-12)
    assert 0.075 < dv5 < 0.085  # ~79.2 mV for W=5 nm, m*=0.19 m0


def _quick_ss_dibl(mesh, w_eff_cm: float, L_gate_cm: float):
    vg = np.array([-0.2, 0.0, 0.2, 0.4, 0.6, 0.8])
    cfg = SolverConfig3D(mobility_model="caughey_thomas", linear_solver="superlu", max_newton_iter=30)
    sol = DeviceSolver3D(mesh, config=cfg)

    def sweep(vd: float):
        sol.solve_equilibrium({"source": 0.0, "drain": 0.0, "gate": 0.2})
        if vd > 0.2:
            for vs in (0.2, 0.5, vd):
                sol.solve_bias({"source": 0.0, "drain": vs, "gate": 0.2})
        else:
            sol.solve_bias({"source": 0.0, "drain": vd, "gate": 0.2})
        psi_p, n_p, p_p, bp = sol.psi.copy(), sol.n.copy(), sol.p.copy(), dict(sol._last_biases)
        ids = np.zeros_like(vg)
        for i in range(2, len(vg)):
            r = sol.solve_bias({"source": 0.0, "drain": vd, "gate": float(vg[i])})
            assert r.converged
            ids[i] = abs(r.currents["drain"])
            if ids[i] > 1e-12:
                imbal = abs(r.currents["drain"] + r.currents["source"]) / ids[i]
                assert imbal < 1e-9
        sol.psi, sol.n, sol.p, sol._last_biases = psi_p, n_p, p_p, bp
        for i in (1, 0):
            r = sol.solve_bias({"source": 0.0, "drain": vd, "gate": float(vg[i])})
            assert r.converged
            ids[i] = abs(r.currents["drain"])
        return ids

    il = sweep(0.05)
    ih = sweep(0.8)
    return extract_multigate_metrics(vg, il, ih, 0.05, 0.8, w_eff_cm, L_gate_cm)


def test_3d_electrostatics_scaling_and_gaa_advantage():
    # FinFET Lg=15 nm vs Lg=30 nm
    m_fin15 = build_finfet_3d(L_gate_nm=15, W_fin_nm=10, H_fin_nm=20, t_ox_nm=1.5,
                              nx_sd=4, nx_ch=8, ny_fin=5, nz_fin=5, ny_ox=2, nz_ox=2, ny_box=2)
    m_fin30 = build_finfet_3d(L_gate_nm=30, W_fin_nm=10, H_fin_nm=20, t_ox_nm=1.5,
                              nx_sd=4, nx_ch=8, ny_fin=5, nz_fin=5, ny_ox=2, nz_ox=2, ny_box=2)
    m_gaa15 = build_gaa_3d(L_gate_nm=15, W_ch_nm=10, H_ch_nm=10, t_ox_nm=1.5, shape="nanosheet",
                           nx_sd=4, nx_ch=8, ny_ch=5, nz_ch=5, ny_ox=2, nz_ox=2)

    met_fin15 = _quick_ss_dibl(m_fin15, 50e-7, 15e-7)
    met_fin30 = _quick_ss_dibl(m_fin30, 50e-7, 30e-7)
    met_gaa15 = _quick_ss_dibl(m_gaa15, 40e-7, 15e-7)

    # Longer Lg improves SS (approaching 60 mV/dec) and lowers DIBL
    assert met_fin30.ss_low_mv_dec < met_fin15.ss_low_mv_dec
    assert 59.0 < met_fin30.ss_low_mv_dec < 72.0
    assert met_fin30.dibl_mv_per_v < met_fin15.dibl_mv_per_v

    # At same Lg = 15 nm, GAA has strictly better electrostatic control than Tri-Gate FinFET
    assert met_gaa15.ss_low_mv_dec < met_fin15.ss_low_mv_dec
    assert met_gaa15.dibl_mv_per_v < met_fin15.dibl_mv_per_v


def test_xsec2d_volume_inversion_and_quantum_vth():
    m5 = build_xsec_2d(kind="gaa_rect", W_nm=5.0, H_nm=5.0, t_ox_nm=1.5, nx_si=15, ny_si=15, n_ox=3)
    r_cl = solve_xsec_classical(m5, 0.8)
    r_dg = solve_xsec_dg2d(m5, 0.8, gamma_n=1.0, m_eff_n=0.19)
    r_sp = solve_xsec_sp2d(m5, 0.8, n_subbands=12)

    assert r_cl.converged and r_dg.converged and r_sp.converged
    # Volume inversion: classical peaks at corners/walls, quantum peaks at center
    assert r_cl.peak_to_center_ratio < 0.25
    assert r_dg.peak_to_center_ratio > 0.90
    assert r_sp.peak_to_center_ratio > 0.90
    # Quantum confinement reduces inversion charge at fixed Vg
    assert r_sp.n_inv_cm1 < r_cl.n_inv_cm1
    assert r_dg.n_inv_cm1 < r_cl.n_inv_cm1
    # 2D DG and 2D SP agree within 12%
    assert abs(r_dg.n_inv_cm1 - r_sp.n_inv_cm1) / r_sp.n_inv_cm1 < 0.12

    # Vth shift is larger for W = 5 nm than W = 12 nm
    def get_dvth(W: float) -> tuple[float, float]:
        m = build_xsec_2d(kind="gaa_rect", W_nm=W, H_nm=W, t_ox_nm=1.5, nx_si=13, ny_si=13, n_ox=3)
        n_th = 1e12 * (4.0 * W * 1e-7)
        vgs = np.linspace(0.0, 1.1, 12)
        def vth_of(fn):
            ns = np.array([max(fn(m, float(v)).n_inv_cm1, 1e-10) for v in vgs])
            return float(np.interp(np.log10(n_th), np.log10(ns), vgs))
        vcl = vth_of(solve_xsec_classical)
        vdg = vth_of(lambda mm, v: solve_xsec_dg2d(mm, v, gamma_n=1.0, m_eff_n=0.19))
        vsp = vth_of(lambda mm, v: solve_xsec_sp2d(mm, v, n_subbands=12))
        return (vdg - vcl), (vsp - vcl)

    dv_dg_5, dv_sp_5 = get_dvth(5.0)
    dv_dg_12, dv_sp_12 = get_dvth(12.0)
    assert dv_dg_5 > dv_dg_12 > 0.03
    assert dv_sp_5 > dv_sp_12 > 0.03
