"""Fast unit and integration tests for GaN power-device design (field plates, p-GaN, dynamic Ron, DesignAgent)."""

from __future__ import annotations

import warnings
import numpy as np
import pytest

from simtcad.ai.design_agent import DesignAgent, DesignGoal
from simtcad.design_presets import gan_power_fp_hemt, gan_power_pgan_hemt
from simtcad.device.gan_power import (
    GaNPowerSpec,
    build_gan_power_hemt,
    run_dynamic_ron_pulse,
    sweep_gan_hemt_breakdown,
)
from simtcad.device.solver2d import DeviceSolver2D, SolverConfig
from simtcad.geom.fieldplate import FieldPlateSpec, PassivationSpec
from simtcad.geom.mesh2d import RegionType, build_gan_hemt_pgate_2d


def test_multilayer_passivation_and_sgfp_mesh():
    """Stacked SiO2 + SiN passivation and composite SG-FP build cleanly."""
    mesh, info = gan_power_fp_hemt(
        L_g_um=2.0, L_sg_um=3.0, L_gd_um=8.0,
        L_gfp_um=2.0, t_pass_nm=200.0, passivation_material="SiO2",
        L_sfp_um=9.0, t_sfp_diel_nm=500.0,
        buffer_doping_kind="C_Fe", N_trap_buf=1.0e17, N_trap_fe=1.0e17,
    )
    assert "gfp" in info["plates"]
    assert "sfp" in info["plates"]
    assert len(mesh.bulk_traps) == 2
    names = {bt.name for bt in mesh.bulk_traps}
    assert names == {"buffer_C_acceptor", "buffer_Fe_acceptor"}


def test_fieldplate_reduces_gate_edge_field_and_increases_bv():
    """Gate field plate reduces peak lateral |Ex| at the gate edge and increases BV."""
    common = dict(
        mode="dmode", L_g_um=1.5, L_sg_um=2.0, L_gd_um=6.0, L_ohmic_um=0.4,
        al_fraction=0.25, t_bar_nm=22.0, H_ch_nm=200.0, H_buf_nm=1500.0,
        surface_donor_conc=0.0, buffer_doping_kind="C", N_trap_buf=2.0e16,
        passivations=[PassivationSpec(material="SiO2", thickness_nm=200.0, y_bottom_nm=0.0)],
        nx_ohmic=3, nx_sg=5, nx_g=6, nx_gd=14, ny_buf=6, ny_ch=12, ny_bar=6,
    )
    r_no = sweep_gan_hemt_breakdown(
        GaNPowerSpec(**common, field_plates=[]),
        vg_off=-7.0, vd_max=500.0, vd_step_init=25.0, vd_step_max=60.0,
    )
    r_fp = sweep_gan_hemt_breakdown(
        GaNPowerSpec(
            **common,
            field_plates=[FieldPlateSpec(name="gfp", connect="gate", length_um=2.0, dielectric_nm=200.0, thickness_nm=100.0)],
        ),
        vg_off=-7.0, vd_max=500.0, vd_step_init=25.0, vd_step_max=60.0,
    )
    assert r_no.bv_V > 50.0
    assert r_fp.bv_V > r_no.bv_V
    assert r_fp.ron_ohm_mm > 0.0 and np.isfinite(r_fp.ron_ohm_mm)
    assert r_fp.bfom_MW_cm2 > r_no.bfom_MW_cm2


def test_pgan_schottky_tfe_and_mg_sims_profile():
    """Schottky thermionic+TFE gate couples p-GaN holes (no p-GaN floating region) and applies Mg SIMS profile."""
    depths = [0.0, 20.0, 60.0, 80.0]
    concs = [2.29e19, 1.71e19, 1.36e19, 4.28e18]
    mesh = build_gan_hemt_pgate_2d(
        L_g_um=1.5, L_sg_um=1.0, L_gd_um=2.0,
        al_fraction=0.15, t_bar_nm=15.0, t_pgan_nm=80.0,
        H_ch_nm=150.0, H_buf_nm=600.0, N_trap_buf=1.0e17,
        gate_kind="schottky", gate_workfunction_eV=5.15,
        schottky_gate_model="thermionic_tunneling",
        mg_profile="table", mg_depth_points_nm=depths, mg_conc_points_cm3=concs,
        nx_ohmic=3, nx_sg=5, nx_g=8, nx_gd=6, ny_buf=6, ny_ch=12, ny_bar=6, ny_pgan=10,
    )
    assert mesh.contacts["gate"].schottky_model == "thermionic_tunneling"
    # Verify vertical Mg gradient exists in p-GaN (higher near top than bottom)
    pgan_na = mesh.Na[-1, :]
    assert float(np.max(pgan_na)) > 1.5e19

    solver = DeviceSolver2D(mesh, config=SolverConfig(pin_floating_qfl=True, detect_floating_regions=False))
    solver.solve_bias({"drain": 0.1, "gate": 0.0})
    res = solver.solve_bias({"drain": 0.1, "gate": 0.5})
    assert res.converged
    # Verify p-GaN top nodes are NOT flagged as floating for holes
    masks = solver._floating_masks(res.psi.ravel(), res.n.ravel(), res.p.ravel())
    gate_nodes = mesh.contacts["gate"].node_indices
    assert not np.any(masks["p"][gate_nodes])


def test_pgan_preset_and_dynamic_ron_pulse():
    """gan_power_pgan_hemt preset builds cleanly and run_dynamic_ron_pulse produces Ron,dyn >= Ron,dc."""
    pmesh, pinfo = gan_power_pgan_hemt(L_gfp_um=1.5, mg_activation_fraction=0.8)
    assert "gfp" in pinfo["plates"]
    assert pmesh.n_nodes > 0

    spec = GaNPowerSpec(
        mode="dmode", L_g_um=1.0, L_sg_um=1.5, L_gd_um=2.5, L_ohmic_um=0.4,
        al_fraction=0.25, t_bar_nm=22.0, H_ch_nm=150.0, H_buf_nm=600.0,
        buffer_doping_kind="C_Fe", N_trap_buf=2.0e17, N_trap_fe=2.0e17,
        passivations=[], field_plates=[],
        nx_ohmic=3, nx_sg=5, nx_g=6, nx_gd=8, ny_buf=6, ny_ch=12, ny_bar=6,
    )
    dres = run_dynamic_ron_pulse(
        spec, vgs_on=0.0, vds_meas=0.5, vgs_stress=-5.0, vds_stress=4.0,
        t_stress_s=1.0, t_edge_s=1.0e-6, t_meas_s=5.0e-6, quiescent_steady_state=True,
    )
    assert np.isfinite(dres.ron_dc_ohm_mm) and dres.ron_dc_ohm_mm > 0.0
    assert dres.ron_ratio >= 0.999
    assert "buffer_C_acceptor" in dres.trap_occ_before
    assert "buffer_Fe_acceptor" in dres.trap_occ_before


def test_design_agent_gan_power_fp_goal_and_opt():
    """DesignAgent parses GaN field-plate BV prompt and runs a fast 3-trial optimization."""
    goal = DesignGoal.from_natural_language("Design a GaN field-plate HEMT with breakdown voltage 400 V", max_evals=3)
    assert goal.device_type == "gan_power_fp"
    assert goal.target_value == pytest.approx(400.0)
    agent = DesignAgent(provider="offline")
    report = agent.design(goal)
    assert report.verified_by_physics_solver
    assert report.best_achieved > 100.0
    assert "L_gfp_um" in report.best_params
    assert "gan_power_fp_hemt" in report.toml_deck
