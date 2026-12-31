"""Tests for AlGaN/GaN HEMT physics, heterojunction FVM, polarization, traps, decks, reports, and AI design."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from simtcad.ai.design_agent import DesignAgent, DesignGoal
from simtcad.constants import Q_E
from simtcad.device.analytic import extract_hemt_metrics
from simtcad.device.physics import incomplete_ionization, srh_trap_charge
from simtcad.device.solver2d import DeviceSolver2D, SolverConfig
from simtcad.flow.runner import run_deck_file
from simtcad.geom.mesh2d import (
    build_gan_1d_cap,
    build_gan_hemt_dmode_2d,
    build_gan_hemt_pgate_2d,
)
from simtcad.materials import (
    algan_material,
    aln_material,
    ambacher_2deg_ns,
    gan_material,
    get_material,
    interface_polarization_charge,
)
from simtcad.report.generate import generate_report


def test_material_database_and_polarization() -> None:
    gan = gan_material()
    aln = aln_material()
    al25 = algan_material(0.25)

    assert gan.Eg == pytest.approx(3.42, abs=1e-3)
    assert aln.Eg == pytest.approx(6.13, abs=1e-2)
    # Vegard + bowing (b = 0.7 eV): Eg(0.25) = 0.75*3.42 + 0.25*6.13 - 0.7*0.25*0.75 = 3.96625 eV
    assert al25.Eg == pytest.approx(3.96625, abs=1e-3)
    # Positive conduction band offset Delta E_c = chi_GaN - chi_AlGaN > 0
    assert gan.chi - al25.chi == pytest.approx(0.70 * (al25.Eg - gan.Eg), abs=1e-4)
    # Ga-face AlGaN on GaN gives positive bound sheet charge (~1.38e13 cm^-2 for x=0.25)
    sig_cm2 = interface_polarization_charge(al25, gan) / Q_E
    assert 1.25e13 < sig_cm2 < 1.50e13
    # p-GaN on AlGaN gives negative bound sheet charge
    assert interface_polarization_charge(gan, al25) < 0.0
    # Name parser
    assert get_material("Al0.25Ga0.75N").al_fraction == pytest.approx(0.25)
    assert get_material("AlN").al_fraction == pytest.approx(1.0)
    assert get_material("GaN").al_fraction == pytest.approx(0.0)


def test_ambacher_1d_charge_control_and_equilibrium_continuity() -> None:
    m = build_gan_1d_cap(al_fraction=0.25, t_bar_nm=22.0, gate_workfunction_eV=5.15)
    s = DeviceSolver2D(m, config=SolverConfig(mobility_model="gan_2deg"))
    r_eq = s.solve_equilibrium()
    assert r_eq.converged

    ns_sim = r_eq.sheet_electron_density()
    al25 = algan_material(0.25)
    phi_b = 5.15 - al25.chi
    ef_above_ec = -float(np.min(r_eq.Ec[:, m.nx // 2]))
    ns_amb = ambacher_2deg_ns(0.25, 22.0e-7, phi_b, E_F_eV=ef_above_ec)
    rel_err = abs(ns_sim - ns_amb) / ns_amb
    assert rel_err < 0.03, f"1D ns={ns_sim:.3e} vs Ambacher={ns_amb:.3e} (err={rel_err*100:.2f}%)"

    # Zero-bias coupled DD solve must have zero current across the heterojunction
    r0 = s.solve_bias({})
    assert r0.converged
    assert abs(r0.currents["substrate"]) < 1.0e-10

    # Polarization scale = 0 must remove the 2DEG
    s0 = DeviceSolver2D(m, config=SolverConfig(mobility_model="gan_2deg", polarization_scale=0.0))
    r_nopol = s0.solve_equilibrium()
    assert r_nopol.converged
    assert r_nopol.sheet_electron_density() < 1.0e11


def test_incomplete_ionization_and_bulk_traps() -> None:
    gan = gan_material()
    # Mg acceptor (0.17 eV) in p-GaN: at Na=1e19, p~3.5e17 -> only ~3-5% ionized
    _, Na_m, _, dNa_dp = incomplete_ionization(
        np.array([0.0]), np.array([1.0e19]), np.array([1.0e-20]), np.array([3.5e17]),
        np.array([gan.Nc]), np.array([gan.Nv]), np.array([gan.E_D]), np.array([gan.E_A]),
        np.array([gan.g_D]), np.array([gan.g_A]), gan.V_T,
    )
    assert 1.0e17 < Na_m[0] < 1.0e18
    assert dNa_dp[0] < 0.0

    # C-doped buffer acceptor trap (Ev + 0.9 eV): negatively charged when electrons are present
    rho_q, dr_dn, _ = srh_trap_charge(
        np.array([1.0e12]), np.array([1.0e-25]),
        np.array([gan.Nc]), np.array([gan.Nv]), np.array([gan.Eg]),
        gan.Eg - 0.9, 1.0e17, 1.0e-15, 1.0e-15, gan.V_T, kind="acceptor",
    )
    assert rho_q[0] == pytest.approx(-1.0e17, rel=1e-2)
    assert dr_dn[0] <= 0.0


def test_gan_hemt_dmode_2d_transfer_and_output() -> None:
    m = build_gan_hemt_dmode_2d(
        al_fraction=0.25, t_bar_nm=22.0, L_g_um=1.0, L_sg_um=0.6, L_gd_um=1.2,
        nx_ohmic=4, nx_sg=6, nx_g=10, nx_gd=8, ny_buf=6, ny_ch=16, ny_bar=8,
    )
    s = DeviceSolver2D(m, config=SolverConfig(mobility_model="gan_2deg", enable_srh=True, max_newton_iter=45))
    r_eq = s.solve_equilibrium()
    assert r_eq.converged
    assert 7.0e12 < r_eq.sheet_electron_density() < 1.4e13

    # Linear transfer sweep at Vd = 0.1 V
    s.solve_bias({"drain": 0.1})
    vgs = np.linspace(0.0, -6.0, 13)
    res_vg = s.sweep_bias("gate", vgs, fixed_biases={"drain": 0.1})
    assert all(r.converged for r in res_vg)
    ids = np.array([r.currents["drain"] for r in res_vg])
    # KCL check at Vg=0, Vd=0.1
    kcl = abs(res_vg[0].currents["drain"] + res_vg[0].currents["source"] + res_vg[0].currents["substrate"])
    assert kcl < 1.0e-5 * abs(res_vg[0].currents["drain"])

    hm = extract_hemt_metrics(vgs, ids, Vd=0.1, W_cm=m.width)
    assert -6.0 < hm.vth_const_curr < -3.0
    assert hm.ion_ioff_ratio > 1.0e5

    # Output saturation check at Vg = 0 V up to Vd = 4 V
    s.solve_equilibrium()
    res_vd = s.sweep_bias("drain", [0.1, 0.5, 1.0, 2.0, 4.0], fixed_biases={"gate": 0.0})
    assert all(r.converged for r in res_vd)
    assert res_vd[-1].currents["drain"] > res_vd[0].currents["drain"] > 0.0


def test_gan_hemt_pgate_2d_enhancement_mode() -> None:
    m = build_gan_hemt_pgate_2d(
        al_fraction=0.16, t_bar_nm=14.0, t_pgan_nm=80.0, Na_pgan=1.5e19,
        L_g_um=1.2, L_sg_um=0.8, L_gd_um=1.5,
        nx_ohmic=4, nx_sg=6, nx_g=10, nx_gd=8, ny_buf=6, ny_ch=16, ny_bar=8, ny_pgan=8,
    )
    s = DeviceSolver2D(m, config=SolverConfig(mobility_model="gan_2deg", enable_srh=True, max_newton_iter=45))
    r_eq = s.solve_equilibrium()
    assert r_eq.converged
    # Normally-off: 2DEG under p-GaN gate is depleted at Vg=0
    assert r_eq.sheet_electron_density() < 5.0e11

    s.solve_bias({"drain": 0.1})
    vgs = np.linspace(0.0, 2.5, 11)
    res_vg = s.sweep_bias("gate", vgs, fixed_biases={"drain": 0.1})
    assert all(r.converged for r in res_vg)
    ids = np.array([r.currents["drain"] for r in res_vg])
    hm = extract_hemt_metrics(vgs, ids, Vd=0.1, W_cm=m.width)
    # Positive threshold voltage (E-mode)
    assert 0.3 < hm.vth_const_curr < 2.2
    assert hm.ion_ioff_ratio > 1.0e5


def test_gan_decks_and_report(tmp_path: Path) -> None:
    res = run_deck_file(
        "decks/gan_hemt_dmode.otd",
        output_root=tmp_path,
        params=None,
    )
    assert res.nodes[0].converged
    assert res.nodes[0].metrics["vth_1mA_mm_V"] < -3.0

    pytest.importorskip("plotly", reason="interactive Plotly HTML output requires the optional plotly package")
    rep = generate_report(tmp_path, tmp_path / "report", lang="ko")
    assert Path(rep["html"]).is_file()
    # Should include IV, vertical band diagram, 2DEG density cut, ns vs Vg, and 2D fields
    assert len(rep["figures"]) >= 5


def test_ai_design_agent_gan_hemt() -> None:
    goal = DesignGoal.from_natural_language("HEMT Vth = -3.0 V", max_evals=5)
    assert goal.device_type == "gan_hemt_dmode"
    assert goal.target_value == pytest.approx(-3.0)
    agent = DesignAgent(provider="offline")
    drep = agent.design(goal)
    assert drep.verified_by_physics_solver
    assert abs(drep.best_achieved - (-3.0)) < 0.4
    assert "gan_hemt_dmode" in drep.toml_deck
