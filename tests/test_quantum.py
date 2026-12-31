"""Tests for 1D Schrodinger-Poisson and 1D/2D Density-Gradient quantum confinement models."""

from __future__ import annotations

import math
import numpy as np
import pytest

from simtcad.device.analytic import extract_hemt_metrics
from simtcad.device.quantum_dg import (
    compute_cv_and_vth_1d,
    solve_classical_gan1d,
    solve_classical_mos1d,
    solve_dg_gan1d,
    solve_dg_mos1d,
)
from simtcad.device.quantum_sp1d import (
    HBAR2_OVER_2M0_EV_CM2,
    _control_volumes_1d,
    solve_schrodinger_1d,
    solve_sp_gan1d,
    solve_sp_mos1d,
)
from simtcad.device.solver2d import DeviceSolver2D, SolverConfig
from simtcad.geom.mesh2d import build_gan_hemt_pgate_2d, build_mosfet_2d


def test_schrodinger_1d_infinite_square_well() -> None:
    """Variable-mass FVM Schrodinger solver matches analytic infinite square well eigenvalues."""
    L = 10.0e-7  # 10 nm
    m_eff = 0.20
    y = np.linspace(0.0, L, 201)
    ev, wf = solve_schrodinger_1d(y, np.zeros_like(y), m_eff, n_eig=3)
    _, h = _control_volumes_1d(y)

    for idx, n in enumerate((1, 2, 3)):
        exact = (HBAR2_OVER_2M0_EV_CM2 / m_eff) * ((n * math.pi / L) ** 2)
        assert abs(ev[idx] - exact) / exact < 2.5e-4
        norm = float(np.sum(h * wf[:, idx] ** 2))
        assert norm == pytest.approx(1.0, abs=1e-12)


def test_schrodinger_1d_triangular_well_airy() -> None:
    """1D Schrodinger ground state in a linear potential matches exact Airy zero a1 = 2.33811."""
    F = 2.0e5  # V/cm
    m_eff = 0.916
    y = np.linspace(0.0, 40.0e-7, 401)
    ev, _ = solve_schrodinger_1d(y, F * y, m_eff, n_eig=2)
    a1 = 2.338107410459767
    e0_exact = ((HBAR2_OVER_2M0_EV_CM2 / m_eff) ** (1.0 / 3.0)) * (F ** (2.0 / 3.0)) * a1
    assert abs(ev[0] - e0_exact) / e0_exact < 1.0e-3


def test_sp_mos1d_si100_valley_splitting_and_centroid() -> None:
    """Si(100) 1D SP shows Delta2 valley dominance and ~1 nm charge centroid shift vs classical."""
    cl = solve_classical_mos1d(1.5, t_ox_nm=3.0, Na=1e17)
    sp = solve_sp_mos1d(1.5, t_ox_nm=3.0, Na=1e17)

    assert cl.converged and sp.converged
    # Valley splitting: Delta2 (m_z=0.916) lies below Delta4 (m_z=0.190) and carries >60% of ns
    e0_d2 = sp.subbands[0].energies_eV[0]
    e0_d4 = sp.subbands[1].energies_eV[0]
    assert e0_d2 < e0_d4
    assert sp.subbands[0].sheet_densities.sum() > 0.65 * sp.ns

    # Classical peaks at interface (0 nm); SP pushes peak ~1 nm and shifts centroid by ~1 nm
    assert cl.peak_y_cm * 1e7 == pytest.approx(0.0, abs=1e-6)
    assert 0.7 < sp.peak_y_cm * 1e7 < 1.4
    centroid_shift_nm = (sp.centroid_cm - cl.centroid_cm) * 1e7
    assert 0.8 < centroid_shift_nm < 1.5
    assert sp.ns < cl.ns


def test_dg_mos1d_matches_sp_profile_cv_and_vth() -> None:
    """1D Density-Gradient (gamma_n=1.0) reproduces 1D SP centroid, EOT increase, and Vth shift."""
    cl = solve_classical_mos1d(1.5, t_ox_nm=3.0, Na=1e17)
    sp = solve_sp_mos1d(1.5, t_ox_nm=3.0, Na=1e17)
    dg = solve_dg_mos1d(1.5, t_ox_nm=3.0, Na=1e17, gamma_n=1.0, m_eff_n=0.19)

    assert dg.converged
    assert abs(dg.ns - sp.ns) / sp.ns < 0.02
    assert abs(dg.centroid_cm - sp.centroid_cm) * 1e7 < 0.25
    assert dg.peak_y_cm * 1e7 > 0.8

    # C-V / EOT / Vth sweep for thin oxide (2 nm)
    vg = np.linspace(0.0, 1.5, 16)
    ns_cl = np.array([solve_classical_mos1d(v, t_ox_nm=2.0, Na=1e17).ns for v in vg])
    ns_sp = np.array([solve_sp_mos1d(v, t_ox_nm=2.0, Na=1e17).ns for v in vg])
    ns_dg = np.array([solve_dg_mos1d(v, t_ox_nm=2.0, Na=1e17, gamma_n=1.0, m_eff_n=0.19).ns for v in vg])
    m_cl = compute_cv_and_vth_1d(vg, ns_cl, 2.0)
    m_sp = compute_cv_and_vth_1d(vg, ns_sp, 2.0)
    m_dg = compute_cv_and_vth_1d(vg, ns_dg, 2.0)

    dvth_sp_mv = (m_sp["Vth_V"] - m_cl["Vth_V"]) * 1e3
    dvth_dg_mv = (m_dg["Vth_V"] - m_cl["Vth_V"]) * 1e3
    assert 20.0 < dvth_sp_mv < 60.0
    assert abs(dvth_dg_mv - dvth_sp_mv) < 8.0
    assert (m_dg["EOT_nm"] - m_cl["EOT_nm"]) > 0.15


def test_sp_and_dg_gan_2deg_1d() -> None:
    """AlGaN/GaN 2DEG: SP and DG remove classical interface cusp and agree on ns within 1%."""
    cl = solve_classical_gan1d(0.0, al_fraction=0.25, t_bar_nm=22.0)
    sp = solve_sp_gan1d(0.0, al_fraction=0.25, t_bar_nm=22.0)
    dg = solve_dg_gan1d(0.0, al_fraction=0.25, t_bar_nm=22.0, gamma_n=1.0)

    assert cl.converged and sp.converged and dg.converged
    assert cl.peak_y_cm * 1e7 == pytest.approx(0.0, abs=1e-6)
    assert 0.3 < sp.peak_y_cm * 1e7 < 1.2
    assert 0.3 < dg.peak_y_cm * 1e7 < 1.2
    assert abs(dg.ns - sp.ns) / sp.ns < 0.01
    assert dg.centroid_cm > cl.centroid_cm


def test_dg_2d_mosfet_vth_shift_and_default_off() -> None:
    """2D DG shifts thin-oxide MOSFET Vth upward by ~30 mV while default quantum_model='none' is unchanged."""
    m = build_mosfet_2d(t_ox_nm=3.0, Na_sub=1.0e17, nx_sd=8, nx_ch=14, ny_si_surf=18, ny_si_bulk=8)
    vgs = np.linspace(0.0, 1.2, 9)

    s_def = DeviceSolver2D(m, config=SolverConfig(statistics="fermi"))
    assert s_def._dg2d is None
    r_def = s_def.solve_equilibrium()

    s_none = DeviceSolver2D(m, config=SolverConfig(statistics="fermi", quantum_model="none"))
    r_none = s_none.solve_equilibrium()
    assert np.allclose(r_def.psi, r_none.psi, atol=1e-14)
    assert np.allclose(r_def.n, r_none.n, rtol=1e-14)

    ids_cl = []
    for vg in vgs:
        r = s_none.solve_bias({"source": 0.0, "drain": 0.05, "bulk": 0.0, "gate": float(vg)})
        assert r.converged
        ids_cl.append(abs(r.currents["drain"]))

    s_dg = DeviceSolver2D(m, config=SolverConfig(statistics="fermi", quantum_model="density_gradient", dg_gamma_n=1.0))
    s_dg.solve_equilibrium()
    ids_dg = []
    for vg in vgs:
        r = s_dg.solve_bias({"source": 0.0, "drain": 0.05, "bulk": 0.0, "gate": float(vg)})
        assert r.converged
        ids_dg.append(abs(r.currents["drain"]))

    ids_cl_a = np.array(ids_cl)
    ids_dg_a = np.array(ids_dg)
    assert ids_dg_a[-1] < ids_cl_a[-1]

    def _vth_gm(x, y):
        gm = np.gradient(y, x)
        i = int(np.argmax(gm))
        return float(x[i] - y[i] / max(gm[i], 1e-30))

    dvth_mv = (_vth_gm(vgs, ids_dg_a) - _vth_gm(vgs, ids_cl_a)) * 1e3
    assert 15.0 < dvth_mv < 60.0


def test_dg_2d_pgan_hemt_vth_shift() -> None:
    """2D DG on p-GaN HEMT converges cleanly and shifts Vth upward by ~20 mV."""
    m = build_gan_hemt_pgate_2d(al_fraction=0.16, t_bar_nm=14.0, gate_kind="ohmic")
    vgs = np.array([0.0, 0.8, 1.0, 1.1, 1.2, 1.4])

    vths = {}
    for qm in ("none", "density_gradient"):
        s = DeviceSolver2D(
            m,
            config=SolverConfig(mobility_model="gan_2deg", statistics="fermi", quantum_model=qm, dg_gamma_n=1.0),
        )
        s.solve_equilibrium()
        ids = []
        for vg in vgs:
            r = s.solve_bias({"source": 0.0, "drain": 0.05, "gate": float(vg)})
            assert r.converged
            ids.append(abs(r.currents["drain"]))
        hm = extract_hemt_metrics(vgs, np.array(ids))
        vths[qm] = hm.vth_const_curr

    dvth_mv = (vths["density_gradient"] - vths["none"]) * 1e3
    assert 8.0 < dvth_mv < 50.0
