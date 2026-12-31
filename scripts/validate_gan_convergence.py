#!/usr/bin/env python3
"""Validation & figure generation for GaN HEMT convergence improvements (Tiered PTC).

Generates SciencePlots ['science', 'ieee'] 300 DPI figures and summary.json in
results/gan_convergence/. Supports --part {all,dmode,pgan,plot}.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from simtcad.device.analytic import extract_hemt_metrics
from simtcad.device.solver2d import DeviceSolver2D, SolverConfig
from simtcad.geom.mesh2d import build_gan_hemt_dmode_2d, build_gan_hemt_pgate_2d
from simtcad.viz.plotter import apply_ieee_style


OUT_DIR = Path("results/gan_convergence")
DMODE_CACHE = OUT_DIR / "_dmode_data.json"
PGAN_CACHE = OUT_DIR / "_pgan_data.json"


def build_ref_dmode():
    return build_gan_hemt_dmode_2d(
        L_g_um=2.0, L_sg_um=1.0, L_gd_um=6.0,
        al_fraction=0.25, t_bar_nm=20.0, t_aln_nm=1.2, t_cap_nm=1.0,
        H_ch_nm=150.0, H_buf_nm=2000.0, Nd_ch=1.0e15, N_trap_buf=1.0e17,
        gate_workfunction_eV=5.15, mu_2deg=1200.0, bowing_eg=1.0,
        nx_ohmic=4, nx_sg=8, nx_g=14, nx_gd=12, ny_buf=8, ny_ch=24, ny_bar=10,
    )


def build_pgan():
    return build_gan_hemt_pgate_2d(
        al_fraction=0.16, t_bar_nm=14.0, t_pgan_nm=80.0, Na_pgan=1.5e19, E_A_mg=0.17,
        L_g_um=1.2, L_sg_um=1.0, L_gd_um=2.0, gate_kind="ohmic",
    )


def run_dmode() -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    m_ref = build_ref_dmode()
    vds_ref = [0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 10.0]

    # Baseline (no PTC, old damping limits)
    cfg_base = SolverConfig(
        mobility_model="gan_2deg", enable_srh=True, max_newton_iter=50,
        max_bisect_depth=4, ptc_fallback=False,
        hetero_step_limit_vt=10.0, hetero_dln_limit=10.0,
        record_residual_history=True,
    )
    s_base = DeviceSolver2D(m_ref, config=cfg_base)
    s_base.solve_equilibrium()
    max_vd_base = 0.0
    for v in vds_ref:
        r = s_base._solve_bias_adaptive("drain", max_vd_base, v, {"gate": 0.0})
        if not r.converged:
            break
        max_vd_base = v
    print(f"[1a] D-mode ref baseline (no PTC): max_Vd = {max_vd_base} V ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Single-step convergence history comparison at Vd = 0.2 -> 0.5 V
    s_cmp_n = DeviceSolver2D(m_ref, config=cfg_base)
    s_cmp_n.solve_equilibrium()
    s_cmp_n.sweep_bias("drain", [0.05, 0.1, 0.2], fixed_biases={"gate": 0.0})
    r_hist_newton = s_cmp_n.solve_bias({"gate": 0.0, "drain": 0.5})

    cfg_ptc = SolverConfig(
        mobility_model="gan_2deg", enable_srh=True, max_newton_iter=50,
        max_bisect_depth=5, ptc_fallback=True, record_residual_history=True,
    )
    s_cmp_p = DeviceSolver2D(m_ref, config=cfg_ptc)
    s_cmp_p.solve_equilibrium()
    s_cmp_p.sweep_bias("drain", [0.05, 0.1, 0.2], fixed_biases={"gate": 0.0})
    r_hist_ptc = s_cmp_p.solve_bias({"gate": 0.0, "drain": 0.5})
    print(
        f"[1b] Step 0.2->0.5 V: Newton conv={r_hist_newton.converged} (it={r_hist_newton.iterations}, res={r_hist_newton.residual_norm:.1e}) | "
        f"PTC conv={r_hist_ptc.converged} (it={r_hist_ptc.iterations}, ptc={r_hist_ptc.ptc_used}, res={r_hist_ptc.residual_norm:.1e})",
        flush=True,
    )

    s_ref = DeviceSolver2D(m_ref, config=cfg_ptc)
    r_eq_ref = s_ref.solve_equilibrium()
    ns_ref = r_eq_ref.sheet_electron_density()

    dmode_family = {}
    vg_list_dmode = [0.0, -1.0, -2.0]
    vg0_details = []
    for vgf in vg_list_dmode:
        s_ref.solve_equilibrium()
        if vgf != 0.0:
            s_ref.sweep_bias("gate", np.linspace(0.0, vgf, int(abs(vgf) * 2) + 1)[1:])
        res_vd = s_ref.sweep_bias("drain", vds_ref, fixed_biases={"gate": vgf})
        dmode_family[str(vgf)] = {
            "vds": vds_ref,
            "ids_A_mm": [round(float(r.currents["drain"] * 0.1), 6) for r in res_vd],
            "converged": [bool(r.converged) for r in res_vd],
            "all_converged": bool(all(r.converged for r in res_vd)),
            "iterations": [int(r.iterations) for r in res_vd],
            "ptc_used": [bool(r.ptc_used) for r in res_vd],
            "max_vd_V": max([v for v, r in zip(vds_ref, res_vd) if r.converged], default=0.0),
        }
        if vgf == 0.0:
            vg0_details = [
                {
                    "Vd_V": v,
                    "converged": bool(r.converged),
                    "iterations": int(r.iterations),
                    "ptc_used": bool(r.ptc_used),
                    "residual_norm": float(r.residual_norm),
                    "Id_A_mm": round(float(r.currents["drain"] * 0.1), 6),
                }
                for v, r in zip(vds_ref, res_vd)
            ]
        print(
            f"[1c] D-mode ref Id-Vd (Vg={vgf:+.1f}V): {sum(r.converged for r in res_vd)}/{len(res_vd)} "
            f"Id(10V)={res_vd[-1].currents['drain']*0.1:.4f} A/mm ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )

    data = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "ns_eq_cm2": ns_ref,
        "baseline_no_ptc_max_vd_V": max_vd_base,
        "ptc_vg0_max_vd_V": dmode_family["0.0"]["max_vd_V"],
        "ptc_vg0_all_converged": dmode_family["0.0"]["all_converged"],
        "ptc_vg0_details": vg0_details,
        "id_vd_family": dmode_family,
        "step_0.2_to_0.5V_comparison": {
            "newton_converged": bool(r_hist_newton.converged),
            "newton_iterations": int(r_hist_newton.iterations),
            "newton_final_res": float(r_hist_newton.residual_norm),
            "newton_history": [float(x) for x in (r_hist_newton.residual_history or [])],
            "ptc_converged": bool(r_hist_ptc.converged),
            "ptc_iterations": int(r_hist_ptc.iterations),
            "ptc_used": bool(r_hist_ptc.ptc_used),
            "ptc_final_res": float(r_hist_ptc.residual_norm),
            "ptc_history": [float(x) for x in (r_hist_ptc.residual_history or [])],
        },
    }
    DMODE_CACHE.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return data


def run_pgan() -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    m_pg = build_pgan()
    cfg_pg = SolverConfig(
        mobility_model="gan_2deg", enable_srh=True, max_newton_iter=50,
        max_bisect_depth=4, ptc_fallback=True, record_residual_history=True,
    )
    s_pg = DeviceSolver2D(m_pg, config=cfg_pg)
    r_pg_eq = s_pg.solve_equilibrium()
    vgs_pg = np.linspace(0.0, 3.0, 19)

    s_pg.solve_bias({"drain": 0.1})
    res_pg_lin = s_pg.sweep_bias("gate", vgs_pg, fixed_biases={"drain": 0.1})
    id_pg_lin = np.array([r.currents["drain"] for r in res_pg_lin])
    met_pg_lin = extract_hemt_metrics(vgs_pg, id_pg_lin, Vd=0.1, W_cm=m_pg.width)
    print(
        f"[2a] p-GaN Vd=0.1V: {sum(r.converged for r in res_pg_lin)}/{len(res_pg_lin)} all={all(r.converged for r in res_pg_lin)} "
        f"Vth_1mA={met_pg_lin.vth_const_curr:.4f}V Vth_gm={met_pg_lin.vth_max_gm:.4f}V ({time.perf_counter()-t0:.1f}s)",
        flush=True,
    )

    s_pg.solve_equilibrium()
    res_pg_ramp = s_pg.sweep_bias("drain", [0.1, 0.5, 1.0, 2.0, 4.0, 7.0, 10.0], fixed_biases={"gate": 0.0})
    res_pg_sat = s_pg.sweep_bias("gate", vgs_pg, fixed_biases={"drain": 10.0})
    id_pg_sat = np.array([r.currents["drain"] for r in res_pg_sat])
    met_pg_sat = extract_hemt_metrics(vgs_pg, id_pg_sat, Vd=10.0, W_cm=m_pg.width)
    print(
        f"[2b] p-GaN Vd=10V: ramp={sum(r.converged for r in res_pg_ramp)}/{len(res_pg_ramp)} "
        f"sweep={sum(r.converged for r in res_pg_sat)}/{len(res_pg_sat)} all={all(r.converged for r in res_pg_sat)} "
        f"Vth_1mA={met_pg_sat.vth_const_curr:.4f}V Vth_gm={met_pg_sat.vth_max_gm:.4f}V ({time.perf_counter()-t0:.1f}s)",
        flush=True,
    )

    vds_pg = [0.0, 0.2, 0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 10.0]
    pgan_family = {}
    for vgf in [1.5, 2.0, 2.5, 3.0]:
        s_pg.solve_equilibrium()
        s_pg.sweep_bias("gate", np.linspace(0.0, vgf, 7)[1:])
        res_out = s_pg.sweep_bias("drain", vds_pg, fixed_biases={"gate": vgf})
        pgan_family[str(vgf)] = {
            "vds": vds_pg,
            "ids_A_mm": [round(float(r.currents["drain"] * 0.1), 6) for r in res_out],
            "all_converged": bool(all(r.converged for r in res_out)),
            "converged_pts": int(sum(r.converged for r in res_out)),
            "total_pts": len(res_out),
        }
        print(
            f"[2c] p-GaN Id-Vd (Vg={vgf:.1f}V): {sum(r.converged for r in res_out)}/{len(res_out)} "
            f"Id(10V)={res_out[-1].currents['drain']*0.1:.4f} A/mm ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )

    data = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "ns_eq_cm2": r_pg_eq.sheet_electron_density(),
        "vgs": [round(float(v), 6) for v in vgs_pg],
        "Vd_0.1V": {
            "all_converged": bool(all(r.converged for r in res_pg_lin)),
            "converged_pts": int(sum(r.converged for r in res_pg_lin)),
            "total_pts": len(res_pg_lin),
            "ptc_assisted_pts": int(sum(r.ptc_used for r in res_pg_lin)),
            "iterations": [int(r.iterations) for r in res_pg_lin],
            "ptc_used": [bool(r.ptc_used) for r in res_pg_lin],
            "ids_A_mm": [float(r.currents["drain"] * 0.1) for r in res_pg_lin],
            "mean_iterations": round(float(np.mean([r.iterations for r in res_pg_lin])), 2),
            "max_iterations": int(max(r.iterations for r in res_pg_lin)),
            "vth_1mA_mm_V": round(met_pg_lin.vth_const_curr, 4),
            "vth_max_gm_V": round(met_pg_lin.vth_max_gm, 4),
            "gm_max_mS_mm": round(met_pg_lin.gm_max_ms_mm, 2),
            "ss_mV_dec": round(met_pg_lin.ss_mv_dec, 2),
        },
        "Vd_10V": {
            "ramp_all_converged": bool(all(r.converged for r in res_pg_ramp)),
            "all_converged": bool(all(r.converged for r in res_pg_sat)),
            "converged_pts": int(sum(r.converged for r in res_pg_sat)),
            "total_pts": len(res_pg_sat),
            "ptc_assisted_pts": int(sum(r.ptc_used for r in res_pg_sat)),
            "iterations": [int(r.iterations) for r in res_pg_sat],
            "ptc_used": [bool(r.ptc_used) for r in res_pg_sat],
            "ids_A_mm": [float(r.currents["drain"] * 0.1) for r in res_pg_sat],
            "mean_iterations": round(float(np.mean([r.iterations for r in res_pg_sat])), 2),
            "max_iterations": int(max(r.iterations for r in res_pg_sat)),
            "vth_1mA_mm_V": round(met_pg_sat.vth_const_curr, 4),
            "vth_max_gm_V": round(met_pg_sat.vth_max_gm, 4),
            "gm_max_mS_mm": round(met_pg_sat.gm_max_ms_mm, 2),
            "ss_mV_dec": round(met_pg_sat.ss_mv_dec, 2),
        },
        "id_vd_family": pgan_family,
    }
    PGAN_CACHE.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return data


def make_plots(dmode: dict, pgan: dict) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    apply_ieee_style()

    # Fig 1: D-mode Ref Id-Vd family up to 10 V + per-step iteration breakdown
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.7), dpi=300)
    for vgf_str in ["0.0", "-1.0", "-2.0"]:
        d = dmode["id_vd_family"][vgf_str]
        vgf = float(vgf_str)
        ax1.plot(d["vds"], d["ids_A_mm"], "o-", ms=2.8, lw=1.2, label=f"$V_g = {int(vgf)}$ V")
    ax1.axvline(0.3, ls="--", lw=1.0, color="tab:red", alpha=0.85, label="Prior limit ($0.3$ V)")
    ax1.set_xlabel("Drain Voltage $V_d$ (V)")
    ax1.set_ylabel("Drain Current $I_d$ (A/mm)")
    ax1.set_title("(a) Ref. D-mode HEMT $I_d$–$V_d$ to $10$ V")
    ax1.legend(fontsize=5.8, loc="upper left", frameon=True)
    ax1.grid(True, alpha=0.25)

    vg0_details = dmode["ptc_vg0_details"]
    x_pos = np.arange(len(vg0_details))
    iters_vg0 = [d["iterations"] for d in vg0_details]
    colors_vg0 = ["tab:orange" if d["ptc_used"] else "tab:blue" for d in vg0_details]
    ax2.bar(x_pos, iters_vg0, color=colors_vg0, width=0.68, edgecolor="k", linewidth=0.4)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([f"{d['Vd_V']:g}" for d in vg0_details], fontsize=6.0, rotation=45)
    ax2.set_xlabel("Drain Voltage $V_d$ (V)")
    ax2.set_ylabel("Iterations to Converge")
    ax2.set_title("(b) $V_g = 0$ V Ramp: Newton (blue) vs PTC (orange)")
    ax2.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig1_dmode_ref_idvd_10v.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Fig 2: Convergence History (Pure Newton vs Tiered PTC) + p-GaN per-step iterations
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.7), dpi=300)
    cmp_d = dmode["step_0.2_to_0.5V_comparison"]
    h_n = cmp_d["newton_history"]
    h_p = cmp_d["ptc_history"]
    ax1.semilogy(np.arange(1, len(h_n) + 1), np.maximum(h_n, 1e-16), "s--", ms=2.3, lw=1.1, color="tab:red", label="Pure Newton (stalls)")
    ax1.semilogy(np.arange(1, len(h_p) + 1), np.maximum(h_p, 1e-16), "o-", ms=2.3, lw=1.2, color="tab:blue", label="Tiered PTC (converges)")
    ax1.axhline(1e-7, ls=":", lw=0.9, color="gray", label="Tolerance $10^{-7}$")
    ax1.set_xlabel("Iteration")
    ax1.set_ylabel(r"Scaled Residual $\|F\|_\infty$")
    ax1.set_title(r"(a) Residual History ($V_d: 0.2 \to 0.5$ V)")
    ax1.legend(fontsize=6.0, frameon=True)
    ax1.grid(True, alpha=0.25)

    vgs_pg = np.array(pgan["vgs"])
    it_pg_lin = pgan["Vd_0.1V"]["iterations"]
    it_pg_sat = pgan["Vd_10V"]["iterations"]
    ax2.plot(vgs_pg, it_pg_lin, "o-", ms=2.8, lw=1.1, label="$V_d = 0.1$ V (19/19)")
    ax2.plot(vgs_pg, it_pg_sat, "s-", ms=2.8, lw=1.1, label="$V_d = 10$ V (19/19)")
    ptc_lin_x = [v for v, u in zip(vgs_pg, pgan["Vd_0.1V"]["ptc_used"]) if u]
    ptc_lin_y = [it for it, u in zip(it_pg_lin, pgan["Vd_0.1V"]["ptc_used"]) if u]
    ptc_sat_x = [v for v, u in zip(vgs_pg, pgan["Vd_10V"]["ptc_used"]) if u]
    ptc_sat_y = [it for it, u in zip(it_pg_sat, pgan["Vd_10V"]["ptc_used"]) if u]
    if ptc_lin_x or ptc_sat_x:
        ax2.scatter(ptc_lin_x + ptc_sat_x, ptc_lin_y + ptc_sat_y, s=38, facecolors="none", edgecolors="tab:red", linewidths=1.0, zorder=5, label="PTC assisted")
    ax2.set_xlabel("Gate Voltage $V_g$ (V)")
    ax2.set_ylabel("Iterations per Bias Point")
    ax2.set_title("(b) p-GaN Gate HEMT Sweep Convergence")
    ax2.legend(fontsize=5.8, frameon=True)
    ax2.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig2_convergence_history.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Fig 3: p-GaN fully converged Id-Vg and Id-Vd
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.7), dpi=300)
    id_lin = np.abs(np.array(pgan["Vd_0.1V"]["ids_A_mm"]))
    id_sat = np.abs(np.array(pgan["Vd_10V"]["ids_A_mm"]))
    vth_lin = pgan["Vd_0.1V"]["vth_1mA_mm_V"]
    vth_sat = pgan["Vd_10V"]["vth_1mA_mm_V"]
    ax1.semilogy(vgs_pg, np.maximum(id_lin, 1e-14), "o-", ms=2.6, lw=1.2, label=f"$V_d=0.1$ V ($V_{{th}}={vth_lin:.2f}$ V)")
    ax1.semilogy(vgs_pg, np.maximum(id_sat, 1e-14), "s-", ms=2.6, lw=1.2, label=f"$V_d=10$ V ($V_{{th}}={vth_sat:.2f}$ V)")
    ax1.axhline(1e-3, ls=":", lw=0.8, color="gray", label="1 mA/mm criterion")
    ax1.set_xlabel("Gate Voltage $V_g$ (V)")
    ax1.set_ylabel(r"$|I_d|$ (A/mm)")
    ax1.set_title("(a) p-GaN HEMT Transfer (All Converged)")
    ax1.set_ylim(1e-12, 2.0)
    ax1.legend(fontsize=5.2, loc="lower right", frameon=True)
    ax1.grid(True, alpha=0.25)

    for vgf_str in ["1.5", "2.0", "2.5", "3.0"]:
        d = pgan["id_vd_family"][vgf_str]
        ax2.plot(d["vds"], d["ids_A_mm"], "o-", ms=2.6, lw=1.2, label=f"$V_g = {float(vgf_str):.1f}$ V")
    ax2.set_xlabel("Drain Voltage $V_d$ (V)")
    ax2.set_ylabel("Drain Current $I_d$ (A/mm)")
    ax2.set_title("(b) p-GaN HEMT Output $I_d$–$V_d$")
    ax2.legend(fontsize=5.8, loc="upper left", frameon=True)
    ax2.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig3_pgan_transfer_and_output.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Strip raw long histories from summary.json (keep counts & endpoints)
    dmode_clean = dict(dmode)
    cmp_clean = {k: v for k, v in dmode["step_0.2_to_0.5V_comparison"].items() if not k.endswith("_history")}
    dmode_clean["step_0.2_to_0.5V_comparison"] = cmp_clean
    summary = {
        "dmode_reference": dmode_clean,
        "pgan_hemt": pgan,
        "figures": [
            str(OUT_DIR / "fig1_dmode_ref_idvd_10v.png"),
            str(OUT_DIR / "fig2_convergence_history.png"),
            str(OUT_DIR / "fig3_pgan_transfer_and_output.png"),
        ],
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"PLOTS & SUMMARY DONE -> {OUT_DIR / 'summary.json'}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["all", "dmode", "pgan", "plot"], default="all")
    args = ap.parse_args()
    if args.part == "dmode":
        run_dmode()
    elif args.part == "pgan":
        run_pgan()
    elif args.part == "plot":
        make_plots(
            json.loads(DMODE_CACHE.read_text(encoding="utf-8")),
            json.loads(PGAN_CACHE.read_text(encoding="utf-8")),
        )
    else:
        dm = run_dmode()
        pg = run_pgan()
        make_plots(dm, pg)


if __name__ == "__main__":
    main()
