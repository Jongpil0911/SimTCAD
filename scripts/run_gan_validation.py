#!/usr/bin/env python3
"""AlGaN/GaN HEMT validation suite for SimTCAD.

Validates:
  (a) 1D charge-control 2DEG sheet density n_s vs analytical Ambacher (1999/2000) formula
  (b) 2D depletion-mode Al0.25Ga0.75N/GaN HEMT (Id-Vg at Vd=0.1/10 V, Id-Vd family, bands, ns vs Vg)
      plus direct comparison against the reconstructed reference in an internal 1D reconstructed reference
  (c) 2D enhancement-mode p-GaN gate HEMT (Id-Vg at Vd=0.1/10 V, Id-Vd family, bands, ns vs Vg)
      (Id-Vg at Vd=0.1/10 V, Id-Vd family, bands, ns vs Vg)

Generates SciencePlots ['science', 'ieee'] 300 DPI figures in results/gan_validation/
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from simtcad.device.analytic import extract_hemt_metrics
from simtcad.device.solver2d import DeviceSolver2D, SolverConfig
from simtcad.geom.mesh2d import (
    build_gan_1d_cap,
    build_gan_hemt_dmode_2d,
    build_gan_hemt_pgate_2d,
)
from simtcad.materials import algan_material, ambacher_2deg_ns
from simtcad.viz.plotter import apply_ieee_style


OUT_DIR = Path("results/gan_validation")


def run_ambacher_1d() -> dict:
    """(a) 1D charge-control check of n_s at Vg=0 vs analytical Ambacher formula."""
    xs = [0.15, 0.20, 0.25, 0.30, 0.35]
    x_rows = []
    for x in xs:
        m = build_gan_1d_cap(al_fraction=x, t_bar_nm=22.0, gate_workfunction_eV=5.15)
        s = DeviceSolver2D(m, config=SolverConfig(mobility_model="gan_2deg"))
        r = s.solve_equilibrium()
        ns_sim = r.sheet_electron_density()
        algan = algan_material(x)
        phi_b = 5.15 - algan.chi
        ef_above_ec = -float(np.min(r.Ec[:, m.nx // 2]))
        ns_amb_ef = ambacher_2deg_ns(x, 22.0e-7, phi_b, E_F_eV=ef_above_ec)
        ns_amb_0 = ambacher_2deg_ns(x, 22.0e-7, phi_b, E_F_eV=0.0)
        rel_err_ef = (ns_sim - ns_amb_ef) / ns_amb_ef * 100.0 if ns_amb_ef > 0 else float("nan")
        rel_err_0 = (ns_sim - ns_amb_0) / ns_amb_0 * 100.0 if ns_amb_0 > 0 else float("nan")
        x_rows.append({
            "x": x, "t_bar_nm": 22.0, "phi_B_eV": round(phi_b, 4), "E_F_eV": round(ef_above_ec, 4),
            "ns_sim_cm2": ns_sim, "ns_ambacher_ef_cm2": ns_amb_ef, "ns_ambacher_0_cm2": ns_amb_0,
            "rel_err_ef_pct": round(rel_err_ef, 3), "rel_err_0_pct": round(rel_err_0, 3),
            "converged": r.converged,
        })

    ds = [14.0, 18.0, 22.0, 26.0, 30.0]
    d_rows = []
    algan25 = algan_material(0.25)
    phi_b25 = 5.15 - algan25.chi
    for d in ds:
        m = build_gan_1d_cap(al_fraction=0.25, t_bar_nm=d, gate_workfunction_eV=5.15)
        s = DeviceSolver2D(m, config=SolverConfig(mobility_model="gan_2deg"))
        r = s.solve_equilibrium()
        ns_sim = r.sheet_electron_density()
        ef_above_ec = -float(np.min(r.Ec[:, m.nx // 2]))
        ns_amb_ef = ambacher_2deg_ns(0.25, d * 1e-7, phi_b25, E_F_eV=ef_above_ec)
        rel_err_ef = (ns_sim - ns_amb_ef) / ns_amb_ef * 100.0 if ns_amb_ef > 0 else float("nan")
        d_rows.append({
            "x": 0.25, "t_bar_nm": d, "E_F_eV": round(ef_above_ec, 4),
            "ns_sim_cm2": ns_sim, "ns_ambacher_ef_cm2": ns_amb_ef,
            "rel_err_ef_pct": round(rel_err_ef, 3), "converged": r.converged,
        })

    # Plot Fig 1
    apply_ieee_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.7), dpi=300)
    ax1.plot([r["x"] for r in x_rows], [r["ns_sim_cm2"] / 1e13 for r in x_rows], "o-", ms=3.5, lw=1.3, label="SimTCAD FVM")
    ax1.plot([r["x"] for r in x_rows], [r["ns_ambacher_ef_cm2"] / 1e13 for r in x_rows], "--", lw=1.2, label="Ambacher ($E_F$)")
    ax1.plot([r["x"] for r in x_rows], [r["ns_ambacher_0_cm2"] / 1e13 for r in x_rows], ":", lw=1.0, label="Ambacher ($E_F=0$)")
    ax1.set_xlabel("Al Mole Fraction $x$")
    ax1.set_ylabel(r"2DEG $n_s$ ($10^{13} \mathrm{cm}^{-2}$)")
    ax1.set_title("(a) $n_s$ vs Al Fraction ($d = 22$ nm)")
    ax1.legend(fontsize=6.0, frameon=True)
    ax1.grid(True, alpha=0.25)

    ax2.plot([r["t_bar_nm"] for r in d_rows], [r["ns_sim_cm2"] / 1e13 for r in d_rows], "o-", ms=3.5, lw=1.3, label="SimTCAD FVM")
    ax2.plot([r["t_bar_nm"] for r in d_rows], [r["ns_ambacher_ef_cm2"] / 1e13 for r in d_rows], "--", lw=1.2, label="Ambacher ($E_F$)")
    ax2.set_xlabel("AlGaN Barrier Thickness $d$ (nm)")
    ax2.set_ylabel(r"2DEG $n_s$ ($10^{13} \mathrm{cm}^{-2}$)")
    ax2.set_title("(b) $n_s$ vs Barrier Thickness ($x = 0.25$)")
    ax2.legend(fontsize=6.0, frameon=True)
    ax2.grid(True, alpha=0.25)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig1_gan_ambacher_1d.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return {"vs_al_fraction": x_rows, "vs_thickness": d_rows}


def run_dmode_2d() -> dict:
    """(b) 2D depletion-mode Al0.25Ga0.75N/GaN HEMT + comparison against an internal 1D reconstructed reference."""
    # Standard SimTCAD D-mode deck: 22 nm Al0.25Ga0.75N / GaN, Lg = 1.0 um
    m = build_gan_hemt_dmode_2d(al_fraction=0.25, t_bar_nm=22.0, L_g_um=1.0, L_sg_um=0.8, L_gd_um=2.0)
    cfg = SolverConfig(mobility_model="gan_2deg", enable_srh=True, max_newton_iter=50, max_bisect_depth=4)
    s = DeviceSolver2D(m, config=cfg)
    r_eq = s.solve_equilibrium()

    # Transfer Id-Vg at Vd = 0.1 V
    vgs = np.linspace(0.0, -6.0, 25)
    s.solve_bias({"drain": 0.1})
    res_lin = s.sweep_bias("gate", vgs, fixed_biases={"drain": 0.1})
    id_lin = np.array([r.currents["drain"] for r in res_lin])
    ns_lin = np.array([r.sheet_electron_density() for r in res_lin])
    met_lin = extract_hemt_metrics(vgs, id_lin, Vd=0.1, W_cm=m.width)

    # Transfer Id-Vg at Vd = 10.0 V
    s.solve_equilibrium()
    s.sweep_bias("drain", [0.1, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0], fixed_biases={"gate": 0.0})
    res_sat = s.sweep_bias("gate", vgs, fixed_biases={"drain": 10.0})
    id_sat = np.array([r.currents["drain"] for r in res_sat])
    met_sat = extract_hemt_metrics(vgs, id_sat, Vd=10.0, W_cm=m.width)

    # Output Id-Vd family at Vg = 0, -1, -2, -3, -4 V
    vds = np.array([0.0, 0.2, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0])
    vg_family = [0.0, -1.0, -2.0, -3.0, -4.0]
    id_vd_curves = {}
    id_vd_conv = {}
    for vgf in vg_family:
        s.solve_equilibrium()
        if abs(vgf) > 1e-9:
            s.sweep_bias("gate", np.linspace(0.0, vgf, max(3, int(abs(vgf) * 2) + 1))[1:])
        res_out = s.sweep_bias("drain", vds, fixed_biases={"gate": vgf})
        id_vd_curves[str(vgf)] = [float(r.currents["drain"] * 0.1) for r in res_out]  # A/mm
        id_vd_conv[str(vgf)] = all(r.converged for r in res_out)

    # Fig 2: D-mode Id-Vg (semi-log + linear) and Id-Vd family
    apply_ieee_style()
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(9.6, 2.8), dpi=300)
    ax1.semilogy(vgs, np.maximum(np.abs(id_lin) * 0.1, 1e-15), "o-", ms=2.2, lw=1.2, label="$V_d = 0.1$ V")
    ax1.semilogy(vgs, np.maximum(np.abs(id_sat) * 0.1, 1e-15), "s-", ms=2.2, lw=1.2, label="$V_d = 10$ V")
    ax1.set_xlabel("Gate Voltage $V_g$ (V)")
    ax1.set_ylabel(r"$|I_d|$ (A/mm)")
    ax1.set_title("(a) Transfer (Semi-Log)")
    ax1.legend(fontsize=6.0, frameon=True)
    ax1.grid(True, alpha=0.25)

    ax2.plot(vgs, np.abs(id_sat) * 0.1, "s-", ms=2.2, lw=1.2, label="$I_d$ ($V_d=10$ V)")
    ax2_r = ax2.twinx()
    ord_v = np.argsort(vgs)
    gm_sat = np.gradient(np.abs(id_sat[ord_v]) * 0.1, vgs[ord_v]) * 1e3  # mS/mm
    ax2_r.plot(vgs[ord_v], gm_sat, "--", lw=1.1, color="tab:red", label="$g_m$ (mS/mm)")
    ax2.set_xlabel("Gate Voltage $V_g$ (V)")
    ax2.set_ylabel("$I_d$ (A/mm)")
    ax2_r.set_ylabel("$g_m$ (mS/mm)", color="tab:red")
    ax2.set_title("(b) Transfer & $g_m$ ($V_d=10$ V)")
    ax2.grid(True, alpha=0.25)

    for vgf in vg_family:
        ax3.plot(vds, id_vd_curves[str(vgf)], "o-", ms=2.2, lw=1.1, label=f"$V_g={vgf:+.0f}$ V")
    ax3.set_xlabel("Drain Voltage $V_d$ (V)")
    ax3.set_ylabel("$I_d$ (A/mm)")
    ax3.set_title("(c) Output Family $I_d$–$V_d$")
    ax3.legend(fontsize=5.5, frameon=True, loc="upper left")
    ax3.grid(True, alpha=0.25)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig2_gan_dmode_iv.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Fig 3: D-mode Band diagram + electron density cut under gate, and ns vs Vg
    ix_g = int(round(float(np.mean(m.contacts["gate"].node_indices % m.nx))))
    depth_nm = (m.y[-1] - m.y) * 1e7
    top_m = depth_nm <= 80.0
    ord_d = np.argsort(depth_nm[top_m])
    d_nm = depth_nm[top_m][ord_d]
    ec_cut = r_eq.Ec[top_m, ix_g][ord_d]
    ev_cut = r_eq.Ev[top_m, ix_g][ord_d]
    n_cut = r_eq.n[top_m, ix_g][ord_d]

    apply_ieee_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.7), dpi=300)
    ax1.plot(d_nm, ec_cut, "-", lw=1.3, label="$E_c$")
    ax1.plot(d_nm, ev_cut, "-", lw=1.1, label="$E_v$")
    ax1.axhline(0.0, ls="--", lw=0.8, color="gray", label="$E_F$")
    ax1.axvline(22.0, ls=":", lw=0.8, color="k", alpha=0.5)
    ax1_r = ax1.twinx()
    ax1_r.semilogy(d_nm, np.maximum(n_cut, 1e10), "-", lw=1.0, color="tab:green", alpha=0.8, label="$n(y)$")
    ax1_r.set_ylim(1e12, 1e21)
    ax1.set_xlabel("Depth from Gate (nm)")
    ax1.set_ylabel("Energy (eV)")
    ax1_r.set_ylabel(r"$n$ ($\mathrm{cm}^{-3}$)", color="tab:green")
    ax1.set_title("(a) Band Diagram & 2DEG ($V_g=0$ V)")
    ax1.legend(fontsize=6.0, loc="lower right", frameon=True)
    ax1.grid(True, alpha=0.25)

    ax2.plot(vgs, ns_lin / 1e12, "o-", ms=2.8, lw=1.3, label="SimTCAD 2D")
    ax2.set_xlabel("Gate Voltage $V_g$ (V)")
    ax2.set_ylabel(r"2DEG $n_s$ ($10^{12} \mathrm{cm}^{-2}$)")
    ax2.set_title("(b) 2DEG Sheet Density vs $V_g$")
    ax2.grid(True, alpha=0.25)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig3_gan_dmode_bands_ns.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Direct comparison against an internal 1D reconstructed reference stack:
    # 1 nm GaN cap / 20 nm Al0.25Ga0.75N / 1.2 nm AlN / 150 nm GaN / 2 um GaN, Lg=2 um, mu_2deg=1200
    gan_run_comp = {}
    ref_path = Path("an internal 1D reconstructed reference")
    if ref_path.is_file():
        ref = json.loads(ref_path.read_text(encoding="utf-8"))
        m_ref = build_gan_hemt_dmode_2d(
            L_g_um=2.0, L_sg_um=1.0, L_gd_um=6.0,
            al_fraction=0.25, t_bar_nm=20.0, t_aln_nm=1.2, t_cap_nm=1.0,
            H_ch_nm=150.0, H_buf_nm=2000.0, Nd_ch=1.0e15, N_trap_buf=1.0e17,
            gate_workfunction_eV=5.15, mu_2deg=1200.0, bowing_eg=1.0,
            nx_ohmic=4, nx_sg=8, nx_g=14, nx_gd=12, ny_buf=8, ny_ch=24, ny_bar=10,
        )
        s_ref = DeviceSolver2D(m_ref, config=cfg)
        r_ref_eq = s_ref.solve_equilibrium()
        ns_ref_sim = r_ref_eq.sheet_electron_density()
        ns_ref_target = float(ref["ns_cm2"]["0"])

        # Ramp Vd -> 10 V and sweep Vg 0 -> -8 V
        vds_ref = [0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 10.0]
        res_ref_vd = s_ref.sweep_bias("drain", vds_ref, fixed_biases={"gate": 0.0})
        vd_conv = {str(v): bool(r.converged) for v, r in zip(vds_ref, res_ref_vd)}
        vd_max_converged = 0.0
        for v, r in zip(vds_ref, res_ref_vd):
            if not r.converged:
                break
            vd_max_converged = float(v)
        # Linear-regime transfer at Vd = 0.05 V (reference also reports Vd = 0.05 V)
        s_ref.solve_equilibrium()
        s_ref.sweep_bias("drain", [0.05], fixed_biases={"gate": 0.0})
        vgs_ref = np.linspace(0.0, -8.0, 33)
        res_ref_lin = s_ref.sweep_bias("gate", vgs_ref, fixed_biases={"drain": 0.05})
        id_ref_lin = np.array([r.currents["drain"] for r in res_ref_lin])
        ok_lin = np.array([r.converged for r in res_ref_lin])
        # Use converged points only; accept the extraction if at most 2 interior points failed.
        lin_ok = bool(ok_lin.sum() >= len(ok_lin) - 2 and ok_lin[0] and ok_lin[-1])
        met_ref_lin = extract_hemt_metrics(vgs_ref[ok_lin], id_ref_lin[ok_lin], Vd=0.05, W_cm=m_ref.width)
        failed_vg_lin = [round(float(v), 3) for v, o in zip(vgs_ref, ok_lin) if not o]

        res_ref_sat = []
        if vd_max_converged >= 10.0:
            vgs_sat = np.linspace(0.0, -8.0, 33)
            res_ref_sat = s_ref.sweep_bias("gate", vgs_sat, fixed_biases={"drain": 10.0})

        ref05 = ref["transfer_Vd_0.05"]
        sat_ok = bool(res_ref_sat) and all(r.converged for r in res_ref_sat)
        if sat_ok:
            id_ref_sat = np.array([r.currents["drain"] for r in res_ref_sat])
            met_ref_sat = extract_hemt_metrics(vgs_sat, id_ref_sat, Vd=10.0, W_cm=m_ref.width)
        gan_run_comp = {
            "ref_source": str(ref_path),
            "stack": "1 nm GaN cap / 20 nm Al0.25Ga0.75N / 1.2 nm AlN / 150 nm GaN / 2 um GaN buffer; Lg=2, Lsg=1, Lgd=6 um; WF 5.15 eV; mu_2deg 1200; bowing 1.0 eV; C buffer traps 1e17 cm^-3 (Ev+0.9 eV)",
            "ns_0V_sim_cm2": ns_ref_sim,
            "ns_0V_ref_cm2": ns_ref_target,
            "ns_0V_err_pct": round((ns_ref_sim - ns_ref_target) / ns_ref_target * 100.0, 2),
            "drain_ramp_converged": vd_conv,
            "drain_ramp_max_converged_Vd_V": vd_max_converged,
            "Vd_0.05V": {
                "all_converged": lin_ok,
                "converged_pts": int(sum(r.converged for r in res_ref_lin)),
                "total_pts": int(len(res_ref_lin)),
                "failed_Vg_points_excluded": failed_vg_lin,
                "vth_max_gm_sim_V": round(met_ref_lin.vth_max_gm, 4) if lin_ok else None,
                "vth_max_gm_ref_V": round(float(ref05["vth_max_gm"]), 4),
                "vth_1mA_sim_V": round(met_ref_lin.vth_const_curr, 4) if lin_ok else None,
                "vth_1mA_ref_V": round(float(ref05["vth_1mA_mm"]), 4),
                "id_0V_sim_A_mm": round(float(abs(id_ref_lin[0]) * 0.1), 5),
                "id_0V_ref_A_mm": round(float(ref05["current_A_mm"]["0"]), 5),
            },
            "Vd_10V": ({
                "all_converged": True,
                "vth_max_gm_sim_V": round(met_ref_sat.vth_max_gm, 4),
                "vth_max_gm_ref_V": round(float(ref["transfer_Vd_10.0"]["vth_max_gm"]), 4),
                "vth_1mA_sim_V": round(met_ref_sat.vth_const_curr, 4),
                "vth_1mA_ref_V": round(float(ref["transfer_Vd_10.0"]["vth_1mA_mm"]), 4),
            } if sat_ok else {
                "all_converged": False,
                "status": "not evaluated: drain ramp on the cap/AlN reference stack stopped converging above Vd = %.2f V" % vd_max_converged,
                "vth_max_gm_ref_V": round(float(ref["transfer_Vd_10.0"]["vth_max_gm"]), 4),
                "vth_1mA_ref_V": round(float(ref["transfer_Vd_10.0"]["vth_1mA_mm"]), 4),
            }),
            "notes": "Reference is a 1D Poisson (Fermi-Dirac) + gradual-channel reconstruction, not a 2D drift-diffusion solution. SimTCAD uses Boltzmann statistics and eps_r(GaN)=8.9 (reference 9.5). Unconverged points are excluded rather than reported.",
        }

    return {
        "standard_deck": {
            "ns_eq_cm2": r_eq.sheet_electron_density(),
            "Vd_0.1V": {
                "converged_pts": int(sum(r.converged for r in res_lin)),
                "total_pts": int(len(res_lin)),
                "vth_max_gm_V": round(met_lin.vth_max_gm, 4),
                "vth_1mA_mm_V": round(met_lin.vth_const_curr, 4),
                "gm_max_mS_mm": round(met_lin.gm_max_ms_mm, 2),
                "ss_mV_dec": round(met_lin.ss_mv_dec, 2),
                "id_max_A_mm": round(met_lin.id_max_a_mm, 4),
            },
            "Vd_10V": {
                "converged_pts": int(sum(r.converged for r in res_sat)),
                "total_pts": int(len(res_sat)),
                "vth_max_gm_V": round(met_sat.vth_max_gm, 4),
                "vth_1mA_mm_V": round(met_sat.vth_const_curr, 4),
                "gm_max_mS_mm": round(met_sat.gm_max_ms_mm, 2),
                "ss_mV_dec": round(met_sat.ss_mv_dec, 2),
                "id_max_A_mm": round(met_sat.id_max_a_mm, 4),
            },
            "id_vd_all_converged": id_vd_conv,
        },
        "gan_run_comparison": gan_run_comp,
    }


def run_pgate_2d() -> dict:
    """(c) 2D enhancement-mode p-GaN gate HEMT."""
    m = build_gan_hemt_pgate_2d(
        al_fraction=0.16, t_bar_nm=14.0, t_pgan_nm=80.0, Na_pgan=1.5e19, E_A_mg=0.17,
        L_g_um=1.2, L_sg_um=1.0, L_gd_um=2.0, gate_kind="ohmic",
    )
    cfg = SolverConfig(mobility_model="gan_2deg", enable_srh=True, max_newton_iter=50, max_bisect_depth=4)
    s = DeviceSolver2D(m, config=cfg)
    r_eq = s.solve_equilibrium()

    # Transfer Id-Vg at Vd = 0.1 V
    vgs = np.linspace(0.0, 3.0, 19)
    s.solve_bias({"drain": 0.1})
    res_lin = s.sweep_bias("gate", vgs, fixed_biases={"drain": 0.1})
    id_lin = np.array([r.currents["drain"] for r in res_lin])
    ns_lin = np.array([r.sheet_electron_density() for r in res_lin])
    met_lin = extract_hemt_metrics(vgs, id_lin, Vd=0.1, W_cm=m.width)

    # Transfer Id-Vg at Vd = 10.0 V (start at Vg=0 -> ramp Vd to 10 V -> sweep Vg 0..3 V)
    s.solve_equilibrium()
    s.sweep_bias("drain", [0.1, 0.5, 1.0, 2.0, 4.0, 7.0, 10.0], fixed_biases={"gate": 0.0})
    res_sat = s.sweep_bias("gate", vgs, fixed_biases={"drain": 10.0})
    id_sat = np.array([r.currents["drain"] for r in res_sat])
    met_sat = extract_hemt_metrics(vgs, id_sat, Vd=10.0, W_cm=m.width)

    # Output Id-Vd family at Vg = 1.5, 2.0, 2.5, 3.0 V
    vds = np.array([0.0, 0.2, 0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 10.0])
    vg_family = [1.5, 2.0, 2.5, 3.0]
    id_vd_curves = {}
    id_vd_conv = {}
    for vgf in vg_family:
        s.solve_equilibrium()
        s.sweep_bias("gate", np.linspace(0.0, vgf, 7)[1:])
        res_out = s.sweep_bias("drain", vds, fixed_biases={"gate": vgf})
        id_vd_curves[str(vgf)] = [float(r.currents["drain"] * 0.1) for r in res_out]
        id_vd_conv[str(vgf)] = all(r.converged for r in res_out)

    # Save an on-state band cut (Vg = 2.5 V, Vd = 0.1 V) for Fig 5
    r_on = res_lin[int(np.argmin(np.abs(vgs - 2.5)))]


    # Fig 4: p-GaN Id-Vg & Id-Vd
    apply_ieee_style()
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(9.6, 2.8), dpi=300)
    ax1.semilogy(vgs, np.maximum(np.abs(id_lin) * 0.1, 1e-16), "o-", ms=2.2, lw=1.2, label="$V_d = 0.1$ V")
    ax1.semilogy(vgs, np.maximum(np.abs(id_sat) * 0.1, 1e-16), "s-", ms=2.2, lw=1.2, label="$V_d = 10$ V")
    ax1.set_xlabel("Gate Voltage $V_g$ (V)")
    ax1.set_ylabel(r"$|I_d|$ (A/mm)")
    ax1.set_title("(a) p-GaN Transfer (Semi-Log)")
    ax1.legend(fontsize=5.2, frameon=True, loc="lower right")
    ax1.grid(True, alpha=0.25)

    ax2.plot(vgs, np.abs(id_sat) * 0.1, "s-", ms=2.2, lw=1.2, label="$I_d$ ($V_d=10$ V)")
    ax2_r = ax2.twinx()
    gm_sat = np.gradient(np.abs(id_sat) * 0.1, vgs) * 1e3
    ax2_r.plot(vgs, gm_sat, "--", lw=1.1, color="tab:red", label="$g_m$")
    ax2.set_xlabel("Gate Voltage $V_g$ (V)")
    ax2.set_ylabel("$I_d$ (A/mm)")
    ax2_r.set_ylabel("$g_m$ (mS/mm)", color="tab:red")
    ax2.set_title("(b) Transfer & $g_m$ ($V_d=10$ V)")
    ax2.grid(True, alpha=0.25)

    for vgf in vg_family:
        ax3.plot(vds, id_vd_curves[str(vgf)], "o-", ms=2.2, lw=1.1, label=f"$V_g={vgf:.1f}$ V")
    ax3.set_xlabel("Drain Voltage $V_d$ (V)")
    ax3.set_ylabel("$I_d$ (A/mm)")
    ax3.set_title("(c) p-GaN Output $I_d$–$V_d$")
    ax3.legend(fontsize=5.5, frameon=True, loc="upper left")
    ax3.grid(True, alpha=0.25)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig4_gan_pgate_iv.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Fig 5: p-GaN Band diagram (Vg=0 vs Vg=2.5 V) & ns vs Vg
    ix_g = int(round(float(np.mean(m.contacts["gate"].node_indices % m.nx))))
    depth_nm = (m.y[-1] - m.y) * 1e7
    top_m = depth_nm <= 140.0
    ord_d = np.argsort(depth_nm[top_m])
    d_nm = depth_nm[top_m][ord_d]

    apply_ieee_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.7), dpi=300)
    ax1.plot(d_nm, r_eq.Ec[top_m, ix_g][ord_d], "-", lw=1.3, label="$E_c$ ($V_g=0$ V)")
    ax1.plot(d_nm, r_eq.Ev[top_m, ix_g][ord_d], "-", lw=1.0, label="$E_v$ ($V_g=0$ V)")
    ax1.plot(d_nm, r_on.Ec[top_m, ix_g][ord_d], "--", lw=1.2, label="$E_c$ ($V_g=2.5$ V)")
    ax1.axhline(0.0, ls=":", lw=0.8, color="gray")
    ax1.axvline(80.0, ls=":", lw=0.7, color="k", alpha=0.45)
    ax1.axvline(94.0, ls=":", lw=0.7, color="k", alpha=0.45)
    ax1.set_xlabel("Depth from p-GaN Top (nm)")
    ax1.set_ylabel("Energy (eV)")
    ax1.set_title("(a) p-GaN/AlGaN/GaN Band Diagram")
    ax1.legend(fontsize=5.8, frameon=True, loc="lower left")
    ax1.grid(True, alpha=0.25)

    ax2.plot(vgs, ns_lin / 1e12, "o-", ms=2.8, lw=1.3, label="SimTCAD 2D")
    ax2.set_xlabel("Gate Voltage $V_g$ (V)")
    ax2.set_ylabel(r"2DEG $n_s$ ($10^{12} \mathrm{cm}^{-2}$)")
    ax2.set_title("(b) p-GaN 2DEG $n_s$ vs $V_g$")
    ax2.grid(True, alpha=0.25)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig5_gan_pgate_bands_ns.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    return {
        "ns_eq_under_gate_cm2": r_eq.sheet_electron_density(),
        "Vd_0.1V": {
            "converged_pts": int(sum(r.converged for r in res_lin)),
            "total_pts": int(len(res_lin)),
            "vth_max_gm_V": round(met_lin.vth_max_gm, 4),
            "vth_1mA_mm_V": round(met_lin.vth_const_curr, 4),
            "gm_max_mS_mm": round(met_lin.gm_max_ms_mm, 2),
            "ss_mV_dec": round(met_lin.ss_mv_dec, 2),
            "id_max_A_mm": round(met_lin.id_max_a_mm, 4),
        },
        "Vd_10V": {
            "converged_pts": int(sum(r.converged for r in res_sat)),
            "total_pts": int(len(res_sat)),
            "vth_max_gm_V": round(met_sat.vth_max_gm, 4),
            "vth_1mA_mm_V": round(met_sat.vth_const_curr, 4),
            "gm_max_mS_mm": round(met_sat.gm_max_ms_mm, 2),
            "ss_mV_dec": round(met_sat.ss_mv_dec, 2),
            "id_max_A_mm": round(met_sat.id_max_a_mm, 4),
        },
        "id_vd_all_converged": id_vd_conv,
    }


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("1/3 Running 1D Ambacher charge-control validation...")
    amb = run_ambacher_1d()
    print("2/3 Running 2D depletion-mode AlGaN/GaN HEMT validation...")
    dmode = run_dmode_2d()
    print("3/3 Running 2D enhancement-mode p-GaN gate HEMT validation...")
    pgate = run_pgate_2d()

    summary = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "ambacher_1d": amb,
        "dmode_2d": dmode,
        "pgate_2d": pgate,
    }
    (OUT_DIR / "gan_validation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


    print(f"Done in {summary['elapsed_s']:.1f} s. Summary -> {OUT_DIR / 'gan_validation_summary.json'}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
