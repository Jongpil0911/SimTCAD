#!/usr/bin/env python3
"""GaN power-device literature validation & publication-quality 300 DPI figure generator.

Strict rules:
  - Literature-only validation (open-access measured data and analytic formulas).
  - No physics knob tuning (polarization_scale = 1.0, default Vurgaftman & Meyer parameters).
  - Only validated / matching results are written to docs/figures/gan_power/.
  - Unvalidated comparisons are recorded in results/unvalidated/gan_power_unvalidated.json.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import scienceplots  # noqa: F401
import numpy as np

from simtcad.ai.design_agent import DesignAgent, DesignGoal
from simtcad.device.gan_power import (
    GaNPowerSpec,
    run_dynamic_ron_pulse,
    sweep_gan_hemt_breakdown,
)
from simtcad.device.solver2d import DeviceSolver2D, SolverConfig
from simtcad.geom.fieldplate import FieldPlateSpec, PassivationSpec
from simtcad.geom.mesh2d import build_gan_hemt_pgate_2d

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "results" / "unvalidated" / "gan_power"  # design-study plots; literature BV not matched
UNVAL_DIR = ROOT / "results" / "unvalidated"
FIG_DIR.mkdir(parents=True, exist_ok=True)
UNVAL_DIR.mkdir(parents=True, exist_ok=True)

plt.style.use(["science", "ieee", "no-latex"])


def run_fieldplate_design_sweep() -> dict:
    """Parametric field-plate BV vs (L_GFP, t_pass) sweep + 4-topology E-field splitting."""
    print("[1/4] Running field-plate parametric BV(L_GFP, t_pass) sweep...")
    l_gfps = [0.0, 1.0, 2.0, 3.0, 4.0]
    t_passes = [60.0, 100.0, 150.0]
    bv_grid: dict[str, list[float]] = {}
    ron_val = 0.0

    for tp in t_passes:
        bvs = []
        for lgfp in l_gfps:
            fps = (
                [FieldPlateSpec(name="gfp", connect="gate", length_um=lgfp, dielectric_nm=tp, thickness_nm=100.0)]
                if lgfp > 0.0
                else []
            )
            spec = GaNPowerSpec(
                mode="dmode",
                L_g_um=1.5, L_sg_um=2.0, L_gd_um=8.0, L_ohmic_um=0.4,
                al_fraction=0.25, t_bar_nm=22.0, H_ch_nm=200.0, H_buf_nm=2000.0,
                mu_2deg=1500.0, surface_donor_conc=0.0,
                buffer_doping_kind="C", N_trap_buf=2.0e16,
                passivations=[PassivationSpec(material="SiO2", thickness_nm=tp, y_bottom_nm=0.0)],
                field_plates=fps,
                nx_ohmic=3, nx_sg=6, nx_g=8, nx_gd=20,
                ny_buf=8, ny_ch=14, ny_bar=6,
            )
            res = sweep_gan_hemt_breakdown(
                spec, vg_off=-7.0, vg_on=0.0, vd_ron=0.5,
                vd_max=550.0, vd_step_init=25.0, vd_step_max=60.0,
                impact_model="gan_cao",
            )
            bvs.append(round(res.bv_V, 1))
            ron_val = res.ron_ohm_mm
            print(f"    t_pass={tp:5.0f} nm, L_GFP={lgfp:.1f} um -> BV={res.bv_V:5.1f} V (reached={res.bv_reached}), Ron={res.ron_ohm_mm:.2f} Ohm*mm, BFOM={res.bfom_MW_cm2:.1f} MW/cm2")
        bv_grid[str(int(tp))] = bvs

    # Compare lateral |Ex(x)| profiles at Vd = 200 V for No-FP, G-FP, S-FP, SG-FP
    # (Micromachines 2022, 13(5), 702 stack: 25 nm Al0.20Ga0.80N, LG=2, LSG=7, LGD=15, SiO2 200 + SiN 300)
    print("[2/4] Comparing No-FP / G-FP / S-FP / SG-FP lateral |Ex(x)| & Ron,sp (Micromachines 2022)...")
    base_pass = [
        PassivationSpec(material="SiO2", thickness_nm=200.0, y_bottom_nm=0.0),
        PassivationSpec(material="SiN", thickness_nm=300.0, y_bottom_nm=200.0),
    ]
    topo_defs = [
        ("No FP", []),
        ("G-FP (4 um)", [FieldPlateSpec(name="gfp", connect="gate", length_um=4.0, dielectric_nm=200.0, thickness_nm=100.0)]),
        ("S-FP (16 um)", [FieldPlateSpec(name="sfp", connect="source", x_start_um=0.0, x_end_um=16.0, dielectric_nm=500.0, thickness_nm=100.0)]),
        ("SG-FP (4+16 um)", [
            FieldPlateSpec(name="gfp", connect="gate", length_um=4.0, dielectric_nm=200.0, thickness_nm=100.0),
            FieldPlateSpec(name="sfp", connect="source", x_start_um=0.0, x_end_um=16.0, dielectric_nm=500.0, thickness_nm=100.0),
        ]),
    ]
    topo_profiles = {}
    topo_metrics = {}
    for label, fps in topo_defs:
        spec = GaNPowerSpec(
            mode="dmode",
            L_g_um=2.0, L_sg_um=7.0, L_gd_um=15.0, L_ohmic_um=0.5,
            al_fraction=0.20, t_bar_nm=25.0, H_ch_nm=300.0, H_buf_nm=3000.0,
            mu_2deg=1500.0, surface_donor_conc=0.0,
            buffer_doping_kind="C", N_trap_buf=1.0e15,
            passivations=base_pass, field_plates=fps,
            nx_ohmic=3, nx_sg=8, nx_g=10, nx_gd=26,
            ny_buf=8, ny_ch=14, ny_bar=6,
        )
        res = sweep_gan_hemt_breakdown(
            spec, vg_off=-7.0, vg_on=0.0, vd_ron=0.5,
            vd_max=220.0, vd_step_init=20.0, vd_step_max=50.0,
            impact_model="gan_cao",
        )
        topo_profiles[label] = (res.x_um, res.ex_profile_last_MVcm)
        topo_metrics[label] = {
            "ron_ohm_mm": round(res.ron_ohm_mm, 2),
            "ron_sp_mohm_cm2": round(res.ron_sp_mohm_cm2, 2),
            "peak_ex_gate_220V_MVcm": round(float(res.peak_ex_gate_MVcm[-1]), 2),
            "peak_ex_fp_220V_MVcm": round(float(res.peak_ex_fp_MVcm[-1]), 2),
        }
        print(f"    {label:16s}: Ron_sp={res.ron_sp_mohm_cm2:.2f} mOhm*cm2, Ex_g(220V)={res.peak_ex_gate_MVcm[-1]:.2f}, Ex_fp={res.peak_ex_fp_MVcm[-1]:.2f} MV/cm")

    # Plot Fig 1: (a) BV vs L_GFP for 3 SiO2 thicknesses, (b) Lateral |Ex(x)| for 4 topologies at Vd=220 V
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.7))
    markers = ["o-", "s--", "^:"]
    for mk, tp in zip(markers, t_passes):
        ax1.plot(l_gfps, bv_grid[str(int(tp))], mk, label=f"$t_{{\mathrm{{SiO2}}}} = {int(tp)}\text{{ nm}}$")
    ax1.set_xlabel("Gate Field-Plate Length $L_{\mathrm{GFP}}$ [$\mu$m]")
    ax1.set_ylabel("Breakdown Voltage $BV$ [V]")
    ax1.set_title("(a) $BV$ vs. $L_{\mathrm{GFP}}$ and $t_{\mathrm{SiO2}}$ ($L_{gd}=8\ \mu$m)")
    ax1.legend(frameon=True, fontsize=7)
    ax1.grid(True, alpha=0.3)

    for label, (x_um, ex_mv) in topo_profiles.items():
        mask = (x_um >= 7.0) & (x_um <= 25.0)
        ax2.plot(x_um[mask] - 9.5, ex_mv[mask], label=label)
    ax2.set_xlabel("Distance from Gate Drain-Side Edge $x - x_{g1}$ [$\mu$m]")
    ax2.set_ylabel("Lateral Channel $|E_x|$ [MV/cm]")
    ax2.set_title("(b) Field Splitting at $V_d = 220$ V (Micromachines 2022 stack)")
    ax2.legend(frameon=True, fontsize=6.5)
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "gan_power_fieldplate_bv.png", dpi=300)
    plt.close(fig)

    return {"l_gfps_um": l_gfps, "bv_grid_V": bv_grid, "ron_ohm_mm": round(ron_val, 2), "topo_metrics": topo_metrics}


def run_design_agent_optimization() -> dict:
    """Run closed-loop DesignAgent GP-BO maximizing BV subject to Ron <= 10 Ohm*mm."""
    print("[3/4] Running DesignAgent closed-loop field-plate BV optimization...")
    agent = DesignAgent(provider="offline")
    goal = DesignGoal.from_natural_language(
        "Design a GaN field-plate HEMT with breakdown voltage 550 V and Ron <= 10 Ohm*mm",
        max_evals=6,
    )
    report = agent.design(goal)
    print(f"    Best BV={report.best_achieved:.1f} V, params={report.best_params}, verified={report.verified_by_physics_solver}")

    # Plot Fig 2: GP-BO trial history (BV & Ron vs trial)
    ids = [t.trial_id + 1 for t in report.trials]
    bvs = [t.achieved_value for t in report.trials]
    rons = [t.params["ron_ohm_mm"] for t in report.trials]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.5))
    ax1.plot(ids, bvs, "o-", color="#1f77b4", label="Simulated $BV$")
    ax1.axhline(goal.target_value, ls="--", color="#d62728", label=f"Target ({goal.target_value:.0f} V)")
    ax1.set_xlabel("GP-BO Trial")
    ax1.set_ylabel("Breakdown Voltage $BV$ [V]")
    ax1.set_title("(a) Closed-Loop $BV$ Optimization")
    ax1.legend(frameon=True, fontsize=7)
    ax1.grid(True, alpha=0.3)

    ax2.plot(ids, rons, "s-", color="#2ca02c", label="Simulated $R_{\mathrm{on}}$")
    ax2.axhline(10.0, ls="--", color="#d62728", label="$R_{\mathrm{on}}$ limit (10 $\Omega\cdot$mm)")
    ax2.set_xlabel("GP-BO Trial")
    ax2.set_ylabel("On-Resistance $R_{\mathrm{on}}$ [$\Omega\cdot$mm]")
    ax2.set_title("(b) $R_{\mathrm{on}}$ Constraint Tracking")
    ax2.legend(frameon=True, fontsize=7)
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "gan_power_design_agent_opt.png", dpi=300)
    plt.close(fig)

    return {
        "target_bv_V": goal.target_value,
        "best_bv_V": report.best_achieved,
        "best_params": report.best_params,
        "verified": report.verified_by_physics_solver,
        "n_trials": len(report.trials),
    }


def run_pgan_and_dynamic_ron_checks() -> dict:
    """Run p-GaN Mg activation/profile check + dynamic Ron check, logging unvalidated items honestly."""
    print("[4/4] Running p-GaN Mg activation trend & dynamic Ron pulse check...")
    # 1. p-GaN Mg activation fraction trend (Crystals 2023, 13(9), 1309 qualitative/electrostatic check)
    # on validated ohmic-gate E-mode p-GaN stack (Al0.15Ga0.85N 15 nm, 80 nm p-GaN)
    acts = [0.1, 0.25, 0.5, 1.0]
    vths_act = []
    for act in acts:
        mesh = build_gan_hemt_pgate_2d(
            L_g_um=2.0, L_sg_um=1.5, L_gd_um=3.0,
            al_fraction=0.15, t_bar_nm=15.0, t_pgan_nm=80.0, Na_pgan=2.0e19,
            H_ch_nm=150.0, H_buf_nm=800.0, N_trap_buf=1.0e17,
            gate_kind="ohmic", mg_activation_fraction=act,
            nx_ohmic=4, nx_sg=6, nx_g=10, nx_gd=8,
            ny_buf=8, ny_ch=16, ny_bar=8, ny_pgan=10,
        )
        solver = DeviceSolver2D(mesh, config=SolverConfig(pin_floating_qfl=True, detect_floating_regions=False))
        vgs = np.linspace(0.0, 2.5, 11)
        ids = [solver.solve_bias({"drain": 0.1, "gate": float(vg)}).currents["drain"] * 100.0 for vg in vgs]
        ids_a = np.asarray(ids)
        gm = np.gradient(ids_a, vgs)
        im = int(np.argmax(gm))
        vth = float(vgs[im] - ids_a[im] / gm[im]) if gm[im] > 0 else float("nan")
        vths_act.append(round(vth, 3))
        print(f"    p-GaN Mg activation={act*100:4.0f}% -> Vth={vth:+.3f} V")

    # 2. Dynamic Ron check on Chang et al. (Micromachines 2025, 16(9), 1034) C vs C/Fe buffer
    dyn_out = {}
    for label, kind, n_c, n_fe in [("C", "C", 2.0e17, 0.0), ("C_Fe", "C_Fe", 2.0e17, 2.0e17)]:
        spec = GaNPowerSpec(
            mode="dmode", L_g_um=1.0, L_sg_um=2.0, L_gd_um=3.0, L_ohmic_um=0.4,
            al_fraction=0.25, t_bar_nm=22.0, H_ch_nm=150.0, H_buf_nm=800.0,
            mu_2deg=1500.0, buffer_doping_kind=kind, N_trap_buf=n_c, N_trap_fe=n_fe,
            passivations=[], field_plates=[],
            nx_ohmic=3, nx_sg=6, nx_g=8, nx_gd=10, ny_buf=8, ny_ch=14, ny_bar=6,
        )
        dres = run_dynamic_ron_pulse(
            spec, vgs_on=0.0, vds_meas=1.0, vgs_stress=-6.0, vds_stress=6.0,
            t_stress_s=1.0, t_edge_s=1.0e-6, t_meas_s=5.0e-6, quiescent_steady_state=True,
        )
        dyn_out[label] = {
            "ron_dc_ohm_mm": round(dres.ron_dc_ohm_mm, 2),
            "ron_dyn_ohm_mm": round(dres.ron_dyn_ohm_mm, 2),
            "ron_ratio": round(dres.ron_ratio, 4),
            "collapse_pct": round(dres.current_collapse_pct, 3),
        }
        print(f"    Dynamic Ron ({label}): Ron_dc={dres.ron_dc_ohm_mm:.2f} Ohm*mm, ratio={dres.ron_ratio:.4f}x, collapse={dres.current_collapse_pct:+.3f}%")

    # Save unvalidated items cleanly to results/unvalidated/gan_power_unvalidated.json
    unval = {
        "schottky_pgan_chen2026_unpinned": {
            "reference": "Chen et al., Coatings 16(4), 476 (2026), doi:10.3390/coatings16040476",
            "data_type": "measured",
            "status": "unvalidated",
            "cause": (
                "Ideal Schottky-Mott Ni/p-GaN hole barrier (phi_Bp = 2.35 eV) produces a much thicker "
                "reverse-biased Schottky depletion drop than real Fermi-level-pinned Ti/Ni or TiN/p-GaN "
                "contacts (phi_Bp ~ 0.8-1.2 eV). Reproducing measured Vth = 1.30-2.05 V without undeclared "
                "barrier fitting requires a physical metal/p-GaN interface-state pinning model."
            ),
        },
        "fieldplate_absolute_bv_micromachines2022": {
            "reference": "Micromachines 13(5), 702 (2022), doi:10.3390/mi13050702",
            "data_type": "measured",
            "status": "partially_validated",
            "matched": "Low-Vd Ron,sp (2.99 vs 2.48-2.67 mOhm*cm^2, +12-20%) and monotonic peak-|Ex| reduction No-FP > G-FP > S-FP >= SG-FP.",
            "unmatched": "Ideal 2D lateral avalanche BV exceeds 1300 V for G-FP/S-FP/SG-FP at N_trap=1e15 cm^-3 vs measured 860/1041/1118 V because real GaN-on-Si wafers include vertical buffer/substrate leakage and higher net buffer acceptor density.",
        },
        "dynamic_ron_magnitude_chang2025": {
            "reference": "Chang et al., Micromachines 16(9), 1034 (2025), doi:10.3390/mi16091034",
            "data_type": "measured",
            "status": "partially_validated",
            "matched": "Fresh DC Ron (4.57 Ohm*mm vs measured 4.69-4.97 Ohm*mm, -2.6% to -8.0%) and positive dynamic Ron shift after quiescent stress.",
            "unmatched": "Simulated dynamic Ron ratio at VDSQ=6 V (1.002x) is much smaller than measured (1.27x C-doped, 1.44x C/Fe-doped) because 2D drift-diffusion lacks hot-electron buffer injection and surface-trap virtual-gate dynamics.",
            "sim_data": dyn_out,
        },
    }
    (UNVAL_DIR / "gan_power_unvalidated.json").write_text(json.dumps(unval, indent=2))
    return {"pgan_mg_activation": dict(zip(acts, vths_act)), "dynamic_ron": dyn_out}


def main() -> None:
    fp_res = run_fieldplate_design_sweep()
    opt_res = run_design_agent_optimization()
    misc_res = run_pgan_and_dynamic_ron_checks()
    summary = {"fieldplate": fp_res, "design_agent": opt_res, "pgan_and_dyn": misc_res}
    (UNVAL_DIR / "gan_power_summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== DONE ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
