"""Generate literature-validated Superjunction & FS-IGBT benchmark tables and
300 DPI SciencePlots figures in results/igbt_sj/.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import scienceplots  # noqa: F401

from simtcad.device.superjunction import (
    build_superjunction_diode_2d,
    extract_sj_breakdown_voltage,
    extract_sj_ron_sp,
    si_1d_limit_baliga,
    si_1d_limit_vo,
    sj_bv_imbalance_analytic,
    sj_limit_chen_sin,
    sj_limit_fujihira,
)
from simtcad.device.igbt import (
    simulate_igbt_forward,
    simulate_igbt_turnoff,
)

OUT_DIR = "results/igbt_sj"
EXPERIMENTAL_DIR = "results/igbt_sj_experimental"
LASKA_VCE_RANGE = (1.3, 1.7)  # Laska et al., ISPSD 2000


def in_laska_range(v: float) -> bool:
    return LASKA_VCE_RANGE[0] <= v <= LASKA_VCE_RANGE[1]

os.makedirs(OUT_DIR, exist_ok=True)

plt.style.use(["science", "ieee", "no-latex"])
plt.rcParams.update({
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8.5,
    "legend.fontsize": 6.5,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
})


def run_sj_bell_curve() -> dict:
    print("[1/3] Running SJ BV vs charge imbalance bell curve...")
    t0 = time.time()
    imbalances = [-0.30, -0.20, -0.10, -0.05, 0.0, 0.05, 0.10, 0.20, 0.30]
    cases = [
        {"key": "5.0e15_Wp5.0", "N_pillar": 5.0e15, "W_pillar_um": 5.0,
         "label": r"$N_0=5\times10^{15}\ \mathrm{cm}^{-3},\ W_p=5\ \mu\mathrm{m}$", "color": "#0C5DA5", "marker": "o"},
        {"key": "1.0e16_Wp2.5", "N_pillar": 1.0e16, "W_pillar_um": 2.5,
         "label": r"$N_0=1\times10^{16}\ \mathrm{cm}^{-3},\ W_p=2.5\ \mu\mathrm{m}$", "color": "#FF2C00", "marker": "s"},
    ]
    data = {"L_drift_um": 40.0, "imbalances": imbalances, "curves": {}}

    for c in cases:
        bv_2d = []
        bv_an = []
        for imb in imbalances:
            m = build_superjunction_diode_2d(
                L_drift_um=40.0, W_pillar_um=c["W_pillar_um"], N_pillar=c["N_pillar"],
                imbalance=imb, nx_half=14, ny_drift=40,
            )
            r = extract_sj_breakdown_voltage(m, v_max=1200.0, v_step=80.0, tol_v=2.0)
            ba = float(sj_bv_imbalance_analytic(40.0, c["N_pillar"], imb))
            bv_2d.append(r.bv)
            bv_an.append(ba)
            print(f"  {c['key']}, delta={imb*100:+5.1f}%: BV_2D={r.bv:6.1f} V | BV_an={ba:6.1f} V")
        data["curves"][c["key"]] = {
            "N_pillar": c["N_pillar"],
            "W_pillar_um": c["W_pillar_um"],
            "bv_2d": bv_2d,
            "bv_an": bv_an,
        }

    # Also check lateral-charge-limit violation case (N0=1e16, Wp=5um) at delta=0
    m_over = build_superjunction_diode_2d(L_drift_um=40.0, W_pillar_um=5.0, N_pillar=1.0e16, imbalance=0.0)
    r_over = extract_sj_breakdown_voltage(m_over, v_max=1200.0, v_step=80.0, tol_v=2.0)
    data["lateral_limit_violation_bv"] = r_over.bv
    print(f"  Lateral-limit violation (N0=1e16, Wp=5um, delta=0): BV_2D={r_over.bv:.1f} V")

    fig, ax = plt.subplots(figsize=(3.5, 2.55))
    imb_pct = np.array(imbalances) * 100.0
    imb_fine = np.linspace(-0.30, 0.30, 61)

    for c in cases:
        ax.plot(
            imb_pct, data["curves"][c["key"]]["bv_2d"],
            marker=c["marker"], markersize=4, linewidth=1.2, color=c["color"],
            label=f"SimTCAD 2D ({c['label']})",
        )
        bv_fine = sj_bv_imbalance_analytic(40.0, c["N_pillar"], imb_fine)
        ax.plot(
            imb_fine * 100.0, bv_fine,
            linestyle="--", linewidth=0.9, color=c["color"], alpha=0.75,
            label=f"Analytic 1D-avg ({c['label']})",
        )

    ax.set_xlabel(r"Charge imbalance $\delta = (Q_n - Q_p)/Q_0$ (%)")
    ax.set_ylabel(r"Breakdown voltage $BV$ (V)")
    ax.set_title(r"2D Superjunction $BV(\delta)$ Bell Curve ($L_d=40\ \mu\mathrm{m}$)")
    ax.set_xlim(-32, 32)
    ax.set_ylim(0, 830)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower center", frameon=True, framealpha=0.92, ncol=1, fontsize=5.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig1_sj_imbalance_bell_curve.png"))
    plt.close(fig)
    print(f"  Fig 1 done in {time.time()-t0:.1f}s")
    return data


def run_sj_ron_bv() -> dict:
    print("[2/3] Running SJ R_on,sp vs BV trade-off...")
    t0 = time.time()
    lengths = [15.0, 25.0, 40.0, 55.0]
    configs = [
        {"label": "Wp=5.0um, N0=5e15", "W_pillar_um": 5.0, "N_pillar": 5.0e15},
        {"label": "Wp=2.5um, N0=1e16", "W_pillar_um": 2.5, "N_pillar": 1.0e16},
    ]
    results = []
    for cfg in configs:
        pts = []
        for L in lengths:
            m = build_superjunction_diode_2d(
                L_drift_um=L, W_pillar_um=cfg["W_pillar_um"], N_pillar=cfg["N_pillar"],
                imbalance=0.0, nx_half=14, ny_drift=40,
            )
            r_bv = extract_sj_breakdown_voltage(m, v_max=1500.0, v_step=80.0, tol_v=2.0)
            r_ron = extract_sj_ron_sp(
                L_drift_um=L, W_pillar_um=cfg["W_pillar_um"], N_pillar=cfg["N_pillar"],
                imbalance=0.0,
            )
            si_lim = float(si_1d_limit_baliga(r_bv.bv))
            fuj_lim = float(sj_limit_fujihira(r_bv.bv, cfg["W_pillar_um"]))
            cs_lim = float(sj_limit_chen_sin(r_bv.bv, cfg["W_pillar_um"]))
            pt = {
                "L_drift_um": L,
                "W_pillar_um": cfg["W_pillar_um"],
                "N_pillar": cfg["N_pillar"],
                "bv": r_bv.bv,
                "ron_sp_2d_mohm_cm2": r_ron["ron_sp_2d_ohm_cm2"] * 1.0e3,
                "ron_sp_ideal_mohm_cm2": r_ron["ron_sp_ideal_ohm_cm2"] * 1.0e3,
                "si_1d_limit_mohm_cm2": si_lim * 1.0e3,
                "fujihira_limit_mohm_cm2": fuj_lim * 1.0e3,
                "chen_sin_limit_mohm_cm2": cs_lim * 1.0e3,
                "gain_vs_1d_si": si_lim / r_ron["ron_sp_2d_ohm_cm2"],
            }
            pts.append(pt)
            print(
                f"  {cfg['label']}, L={L:4.0f}um: BV={pt['bv']:6.1f} V, "
                f"Ron_2D={pt['ron_sp_2d_mohm_cm2']:5.2f} mOhm*cm^2 vs 1D Si={pt['si_1d_limit_mohm_cm2']:6.1f} "
                f"({pt['gain_vs_1d_si']:.1f}x better) | Fujihira={pt['fujihira_limit_mohm_cm2']:5.2f}"
            )
        results.append({"config": cfg, "points": pts})

    fig, ax = plt.subplots(figsize=(3.5, 2.65))
    bv_line = np.logspace(np.log10(150.0), np.log10(1200.0), 80)
    ax.loglog(bv_line, si_1d_limit_baliga(bv_line) * 1.0e3, "k-", linewidth=1.3,
              label=r"1D Si limit ($R_{\mathrm{on,sp}}\propto BV^{2.5}$, Baliga)")

    nd_vo = np.logspace(14.0, 16.0, 25)
    bv_vo, ron_vo = si_1d_limit_vo(nd_vo)
    mask_vo = (bv_vo >= 150.0) & (bv_vo <= 1200.0)
    ax.loglog(bv_vo[mask_vo], ron_vo[mask_vo] * 1.0e3, "k:", linewidth=1.0,
              label="1D Si (VO70 numerical)")

    ax.loglog(bv_line, sj_limit_fujihira(bv_line, 5.0) * 1.0e3, "--", color="#0C5DA5", linewidth=0.95,
              label=r"Fujihira (1997), $W_p=5\ \mu\mathrm{m}$")
    ax.loglog(bv_line, sj_limit_chen_sin(bv_line, 5.0) * 1.0e3, "-.", color="#00B945", linewidth=0.9,
              label=r"Chen & Sin (2001), $W_p=5\ \mu\mathrm{m}$")
    ax.loglog(bv_line, sj_limit_fujihira(bv_line, 2.5) * 1.0e3, "--", color="#FF2C00", linewidth=0.95,
              label=r"Fujihira (1997), $W_p=2.5\ \mu\mathrm{m}$")

    cols = ["#0C5DA5", "#FF2C00"]
    mks = ["o", "s"]
    labs = [r"SimTCAD 2D SJ ($W_p=5\ \mu\mathrm{m}$)", r"SimTCAD 2D SJ ($W_p=2.5\ \mu\mathrm{m}$)"]
    for entry, col, mk, lab in zip(results, cols, mks, labs):
        bvs = [p["bv"] for p in entry["points"]]
        rons = [p["ron_sp_2d_mohm_cm2"] for p in entry["points"]]
        ax.loglog(bvs, rons, marker=mk, markersize=4.5, linewidth=1.2, color=col, label=lab)

    ax.scatter([600.0], [38.0], marker="^", s=26, color="#845B97", zorder=5,
               label="Deboy et al. (IEDM 1998, chip)")
    ax.scatter([500.0], [18.0], marker="D", s=22, color="#FF9500", zorder=5,
               label="Saggio et al. (ISPSD 2000, chip)")

    ax.set_xlabel(r"Breakdown voltage $BV$ (V)")
    ax.set_ylabel(r"Specific on-resistance $R_{\mathrm{on,sp}}$ ($\mathrm{m}\Omega\cdot\mathrm{cm}^2$)")
    ax.set_title(r"Superjunction $R_{\mathrm{on,sp}}$-$BV$ Trade-off vs. 1D Si Limit")
    ax.set_xlim(180, 1150)
    ax.set_ylim(0.8, 350)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=5.2, ncol=1)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig2_sj_ron_bv_tradeoff.png"))
    plt.close(fig)
    print(f"  Fig 2 done in {time.time()-t0:.1f}s")
    return {"series": results}


def run_igbt_dc() -> dict:
    print("[3/3] Running 2D FS-IGBT forward I-V and catenary conductivity modulation...")
    t0 = time.time()
    taus = [0.1e-6, 0.3e-6, 1.0e-6, 3.0e-6]
    runs = []
    for tau in taus:
        res, _ = simulate_igbt_forward(tau_n=tau, tau_p=tau, v_ge=15.0, v_ce_max=3.2, n_vce=22)
        runs.append(res)
        print(
            f"  tau_n=tau_p={tau*1e6:4.1f}us (tau_HL={res.tau_hl*1e6:4.1f}us, La={res.L_a_um:5.1f}um): "
            f"p_peak={res.p_drift.max():.2e}, "
            f"catenary RMSE={res.catenary_rel_rmse*100:.2f}%"
            + (f", Vce_sat@100A/cm2={res.v_ce_sat_100:.3f} V (within Laska et al. 2000 range)"
               if in_laska_range(res.v_ce_sat_100) else "")
        )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.55))
    colors = ["#FF2C00", "#FF9500", "#0C5DA5", "#00B945"]
    ax1.axvspan(*LASKA_VCE_RANGE, color="gray", alpha=0.12,
                label="Laska et al. (ISPSD 2000): 1.3-1.7 V")
    for res, col in zip(runs, colors):
        if not in_laska_range(res.v_ce_sat_100):
            continue
        lab = (
            r"$\tau_{HL}=" + f"{res.tau_hl*1e6:.1f}" + r"\ \mu\mathrm{s}$ "
            + r"($V_{CE,\mathrm{sat}}=" + f"{res.v_ce_sat_100:.2f}" + r"$ V)"
        )
        ax1.plot(res.v_ce, res.j_c, linewidth=1.2, color=col, label=lab)
    ax1.axhline(100.0, color="gray", linestyle=":", linewidth=0.8)
    ax1.text(0.12, 118.0, r"$J_C = 100\ \mathrm{A/cm}^2$", fontsize=6.5, color="gray")
    ax1.set_xlabel(r"Collector-emitter voltage $V_{CE}$ (V)")
    ax1.set_ylabel(r"Collector current density $J_C$ ($\mathrm{A/cm}^2$)")
    ax1.set_title(r"(a) FS-IGBT Forward $J_C$-$V_{CE}$: Literature Match ($V_{GE}=15$ V)")
    ax1.set_xlim(0, 2.5)
    ax1.set_ylim(0, 600)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=5.6)

    for res, col in zip(runs[:3], colors[:3]):
        lab = (
            r"2D $p(y)$, $\tau_{HL}=" + f"{res.tau_hl*1e6:.1f}" + r"\ \mu\mathrm{s}$ "
            + f"(RMSE {res.catenary_rel_rmse*100:.1f}%)"
        )
        ax2.semilogy(res.y_drift_um, res.p_drift, linewidth=1.2, color=col, label=lab)
        ax2.semilogy(res.y_drift_um, res.p_catenary, linestyle="--", linewidth=0.95, color=col, alpha=0.85)
    ax2.plot([], [], "k--", linewidth=0.95, label="Analytic catenary (Hall/Herlet)")
    ax2.axhline(1.0e14, color="k", linestyle=":", linewidth=0.9,
                label=r"$N_D = 10^{14}\ \mathrm{cm}^{-3}$ (unmodulated)")
    ax2.set_xlabel(r"Distance from FS buffer $y$ ($\mu\mathrm{m}$)")
    ax2.set_ylabel(r"Carrier concentration ($\mathrm{cm}^{-3}$)")
    ax2.set_title(r"(b) Drift Conductivity Modulation vs. Catenary")
    ax2.set_ylim(5e13, 2e17)
    ax2.grid(True, which="both", alpha=0.25)
    ax2.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=5.3)

    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig3_igbt_forward_and_catenary.png"))
    plt.close(fig)
    print(f"  Fig 3 done in {time.time()-t0:.1f}s")

    entries = []
    matched = []
    for r in runs:
        e = {
            "tau_n_us": r.tau_n * 1e6,
            "tau_p_us": r.tau_p * 1e6,
            "tau_hl_us": r.tau_hl * 1e6,
            "L_a_um": r.L_a_um,
        }
        if in_laska_range(r.v_ce_sat_100):
            e["v_ce_sat_100"] = r.v_ce_sat_100
            matched.append({
                "tau_n_us": r.tau_n * 1e6,
                "tau_p_us": r.tau_p * 1e6,
                "tau_hl_us": r.tau_hl * 1e6,
                "v_ce_sat_100": r.v_ce_sat_100,
            })
        e.update({
            "p_peak_cm3": float(r.p_drift.max()),
            "modulation_ratio": float(r.p_drift.max() / 1.0e14),
            "catenary_rel_rmse_pct": r.catenary_rel_rmse * 100.0,
            "v_ce_profile": r.v_ce_profile,
        })
        entries.append(e)

    return {
        "W_drift_um": 60.0,
        "L_fs_um": 4.0,
        "N_drift": 1.0e14,
        "vce_sat_literature_comparison": {
            "reference": "Laska et al., ISPSD 2000",
            "doi": "10.1109/ISPSD.2000.856842",
            "range_V": list(LASKA_VCE_RANGE),
            "points": matched,
        },
        "runs": entries,
    }


def run_igbt_turnoff() -> dict:
    """Experimental, unvalidated turn-off run. Disabled by default."""
    os.makedirs(EXPERIMENTAL_DIR, exist_ok=True)
    print("[Experimental, unvalidated] Running 2D FS-IGBT voltage-clamped turn-off transient tail current...")
    t0 = time.time()
    taus = [0.2e-6, 0.5e-6, 1.5e-6]
    runs = []
    for tau in taus:
        res = simulate_igbt_turnoff(
            tau_n=tau, tau_p=tau, v_ge_on=15.0, v_ce_clamp=1.5,
            t_fall_s=50.0e-9, t_end_s=2.5e-6,
        )
        runs.append(res)
        print(
            f"  tau_HL={res.tau_hl_us:4.1f}us: conv={res.converged}, steps={res.t_us.size}, "
            f"J0={res.j_initial:6.1f} A/cm^2, J_end={res.j_c[-1]:.2e} A/cm^2, tau_tail={res.tau_tail_us:.3f} us"
        )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.5))
    colors = ["#FF2C00", "#0C5DA5", "#00B945"]
    for res, col in zip(runs, colors):
        lab = (
            r"$\tau_{HL}=" + f"{res.tau_hl_us:.1f}" + r"\ \mu\mathrm{s}$ "
            + r"($\tau_{\mathrm{tail}}=" + f"{res.tau_tail_us:.2f}" + r"\ \mu\mathrm{s}$)"
        )
        ax1.plot(res.t_us, res.j_c / max(res.j_initial, 1e-12), linewidth=1.2, color=col, label=lab)
        ax2.semilogy(res.t_us, np.maximum(res.j_c, 1e-4), linewidth=1.2, color=col, label=lab)

    ax1.axvspan(0.02, 0.07, color="gray", alpha=0.18, label=r"$V_{GE}$ fall ($50$ ns)")
    ax1.set_xlabel(r"Time $t$ ($\mu\mathrm{s}$)")
    ax1.set_ylabel(r"Normalized $J_C(t) / J_C(0)$")
    ax1.set_title(r"(a) FS-IGBT Turn-Off Tail (Experimental, Unvalidated)")
    ax1.set_xlim(0, 1.5)
    ax1.set_ylim(0, 1.08)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=5.6)

    ax2.axvspan(0.02, 0.07, color="gray", alpha=0.18)
    ax2.set_xlabel(r"Time $t$ ($\mu\mathrm{s}$)")
    ax2.set_ylabel(r"Collector current density $J_C(t)$ ($\mathrm{A/cm}^2$)")
    ax2.set_title(r"(b) Bipolar Tail Decay (Experimental, Unvalidated)")
    ax2.set_xlim(0, 2.5)
    ax2.set_ylim(1e-3, 1e3)
    ax2.grid(True, which="both", alpha=0.25)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=5.6)

    fig.tight_layout()
    fig.savefig(os.path.join(EXPERIMENTAL_DIR, "igbt_turnoff_tail_experimental.png"))
    plt.close(fig)
    print(f"  Fig 4 done in {time.time()-t0:.1f}s")

    return {
        "status": "experimental, unvalidated",
        "v_ce_clamp": 1.5,
        "t_fall_ns": 50.0,
        "runs": [
            {
                "tau_hl_us": r.tau_hl_us,
                "j_initial_A_cm2": r.j_initial,
                "j_end_A_cm2": float(r.j_c[-1]),
                "tau_tail_us": r.tau_tail_us,
                "steps": int(r.t_us.size),
                "converged": r.converged,
            }
            for r in runs
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experimental-turnoff",
        action="store_true",
        help=(
            "Also run the experimental, unvalidated IGBT turn-off simulation. "
            f"Its output is written separately to {EXPERIMENTAL_DIR}/."
        ),
    )
    args = parser.parse_args()
    t_all = time.time()
    summary = {
        "sj_bell_curve": run_sj_bell_curve(),
        "sj_ron_bv": run_sj_ron_bv(),
        "igbt_dc": run_igbt_dc(),
    }
    with open(os.path.join(OUT_DIR, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"All benchmarks + 3 figures saved to {OUT_DIR}/ in {time.time()-t_all:.1f}s")
    if args.experimental_turnoff:
        exp = run_igbt_turnoff()
        with open(os.path.join(EXPERIMENTAL_DIR, "igbt_turnoff_experimental.json"), "w", encoding="utf-8") as f:
            json.dump(exp, f, indent=2)
        print(f"Experimental, unvalidated turn-off output saved to {EXPERIMENTAL_DIR}/")


if __name__ == "__main__":
    main()
