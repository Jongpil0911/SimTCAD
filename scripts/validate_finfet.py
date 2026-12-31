"""Full Phase-1 validation & IEEE 300 DPI figure generation for FinFET & GAA MOSFETs.

Runs:
  1. 3D electrostatic scaling sweep (SS and DIBL vs Lg/lambda) for:
     - Tri-Gate FinFET (W=10 nm, H=20 nm, EOT=1.5 nm)
     - GAA Rectangular Nanosheet/Nanowire (W=10 nm, H=10 nm, EOT=1.5 nm)
     - GAA Cylindrical Nanowire (D=10 nm, EOT=1.5 nm)
  2. 2D cross-section quantum confinement study (Classical vs 2D DG vs 2D SP vs Analytic):
     - Volume inversion at W = 5 nm (Balestra et al. 1987)
     - Quantum dVth vs W in [5, 20] nm (Trivedi & Fossum 2005)
  3. Generates 4 IEEE 300 DPI figures in results/finfet/.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import scienceplots  # noqa: F401

from simtcad.geom.finfet import build_finfet_3d, build_gaa_3d, build_xsec_2d
from simtcad.device.solver3d import DeviceSolver3D, SolverConfig3D
from simtcad.device.finfet_analytic import (
    analytic_quantum_dvth,
    extract_multigate_metrics,
    natural_length_dg,
    natural_length_gaa_cylindrical,
    natural_length_gaa_rect,
    natural_length_trigate,
)
from simtcad.device.quantum_xsec2d import (
    solve_xsec_classical,
    solve_xsec_dg2d,
    solve_xsec_sp2d,
)

OUT_DIR = Path("results/finfet")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def run_id_vg_3d(mesh, vg_grid: np.ndarray, vd_low: float = 0.05, vd_high: float = 0.8):
    """Run warm-started 3D Id-Vg sweeps at vd_low and vd_high (ramping Vd at Vg=0.2 V for conditioning)."""
    cfg = SolverConfig3D(
        mobility_model="caughey_thomas",
        linear_solver="superlu",
        max_newton_iter=30,
    )
    sol = DeviceSolver3D(mesh, config=cfg)
    # Find index closest to Vg = 0.1 V as well-conditioned pivot
    i_piv = int(np.argmin(np.abs(vg_grid - 0.1)))
    vg_piv = float(vg_grid[i_piv])

    def sweep_at_vd(vd_target: float) -> np.ndarray:
        sol.solve_equilibrium({"source": 0.0, "drain": 0.0, "gate": vg_piv})
        if vd_target > 0.2:
            for vs in (0.2, 0.5, vd_target):
                sol.solve_bias({"source": 0.0, "drain": vs, "gate": vg_piv})
        else:
            sol.solve_bias({"source": 0.0, "drain": vd_target, "gate": vg_piv})
        psi_p, n_p, p_p = sol.psi.copy(), sol.n.copy(), sol.p.copy()
        bias_p = dict(sol._last_biases)

        ids = np.zeros_like(vg_grid)
        # Sweep upward from pivot
        for i in range(i_piv, len(vg_grid)):
            r = sol.solve_bias({"source": 0.0, "drain": vd_target, "gate": float(vg_grid[i])})
            ids[i] = abs(r.currents["drain"])
        # Restore pivot and sweep downward
        sol.psi, sol.n, sol.p = psi_p.copy(), n_p.copy(), p_p.copy()
        sol._last_biases = dict(bias_p)
        for i in range(i_piv - 1, -1, -1):
            r = sol.solve_bias({"source": 0.0, "drain": vd_target, "gate": float(vg_grid[i])})
            ids[i] = abs(r.currents["drain"])
        return ids

    return sweep_at_vd(vd_low), sweep_at_vd(vd_high)


def extract_xsec_vth(mesh, solver_fn, n_inv_th_cm1: float, vg_min: float = 0.0, vg_max: float = 1.2, n_pts: int = 13) -> float:
    """Extract gate voltage where linear inversion charge N_inv crosses n_inv_th_cm1."""
    vgs = np.linspace(vg_min, vg_max, n_pts)
    ninvs = np.zeros(n_pts)
    for i, vg in enumerate(vgs):
        res = solver_fn(mesh, float(vg))
        ninvs[i] = max(res.n_inv_cm1, 1e-10)
    log_n = np.log10(ninvs)
    log_th = np.log10(n_inv_th_cm1)
    for k in range(n_pts - 1):
        if log_n[k] <= log_th <= log_n[k + 1]:
            frac = (log_th - log_n[k]) / max(log_n[k + 1] - log_n[k], 1e-15)
            return float(vgs[k] + frac * (vgs[k + 1] - vgs[k]))
    return float(vgs[int(np.argmin(np.abs(log_n - log_th)))])


def main() -> None:
    t_start = time.perf_counter()
    plt.style.use(["science", "ieee", "no-latex"])

    # ------------------------------------------------------------------
    # 1. 3D Electrostatics Scaling Sweep (SS & DIBL vs Lg/lambda)
    # ------------------------------------------------------------------
    vg_grid = np.linspace(-0.3, 0.8, 12)
    vd_low, vd_high = 0.05, 0.8
    t_ox = 1.5

    scaling_results: dict[str, list[dict]] = {"finfet": [], "gaa_rect": [], "gaa_cyl": []}
    transfer_curves_20nm: dict[str, dict] = {}

    print("=== 1. 3D Electrostatics Scaling Sweep ===", flush=True)

    # (a) Tri-Gate FinFET: W=10 nm, H=20 nm, t_ox=1.5 nm
    W_fin, H_fin = 10.0, 20.0
    lam_tg = natural_length_trigate(W_fin, H_fin, t_ox, model="suzuki")
    w_eff_fin = (2.0 * H_fin + W_fin) * 1e-7
    for Lg in (10.0, 15.0, 20.0, 30.0, 45.0):
        t0 = time.perf_counter()
        mesh = build_finfet_3d(
            L_gate_nm=Lg, W_fin_nm=W_fin, H_fin_nm=H_fin, t_ox_nm=t_ox,
            L_sd_nm=15.0, nx_sd=4, nx_ch=10, ny_fin=6, nz_fin=6, ny_ox=2, nz_ox=2, ny_box=2,
        )
        il, ih = run_id_vg_3d(mesh, vg_grid, vd_low, vd_high)
        m = extract_multigate_metrics(vg_grid, il, ih, vd_low, vd_high, w_eff_fin, Lg * 1e-7)
        row = {
            "Lg_nm": Lg, "lambda_nm": lam_tg, "Lg_over_lambda": Lg / lam_tg,
            "vth_low": m.vth_low, "vth_high": m.vth_high,
            "ss_low": m.ss_low_mv_dec, "ss_high": m.ss_high_mv_dec,
            "dibl": m.dibl_mv_per_v, "i_on": m.i_on_a, "i_off": m.i_off_a,
            "dt_s": time.perf_counter() - t0,
        }
        scaling_results["finfet"].append(row)
        if Lg == 20.0:
            transfer_curves_20nm["finfet"] = {"vg": vg_grid.tolist(), "id_low": il.tolist(), "id_high": ih.tolist(), "w_eff_um": w_eff_fin * 1e4}
        print(f"  FinFET   Lg={Lg:4.1f}nm Lg/lam={Lg/lam_tg:4.2f} SS={m.ss_low_mv_dec:5.1f} mV/dec DIBL={m.dibl_mv_per_v:5.1f} mV/V ({row['dt_s']:.1f}s)", flush=True)

    # (b) GAA Rectangular Nanosheet/Nanowire: W=10 nm, H=10 nm, t_ox=1.5 nm
    W_gaa, H_gaa = 10.0, 10.0
    lam_gaa_r = natural_length_gaa_rect(W_gaa, H_gaa, t_ox, model="suzuki")
    w_eff_gaa_r = 2.0 * (W_gaa + H_gaa) * 1e-7
    for Lg in (10.0, 15.0, 20.0, 30.0, 40.0):
        t0 = time.perf_counter()
        mesh = build_gaa_3d(
            L_gate_nm=Lg, W_ch_nm=W_gaa, H_ch_nm=H_gaa, t_ox_nm=t_ox, shape="nanosheet",
            L_sd_nm=15.0, nx_sd=4, nx_ch=10, ny_ch=6, nz_ch=6, ny_ox=2, nz_ox=2,
        )
        il, ih = run_id_vg_3d(mesh, vg_grid, vd_low, vd_high)
        m = extract_multigate_metrics(vg_grid, il, ih, vd_low, vd_high, w_eff_gaa_r, Lg * 1e-7)
        row = {
            "Lg_nm": Lg, "lambda_nm": lam_gaa_r, "Lg_over_lambda": Lg / lam_gaa_r,
            "vth_low": m.vth_low, "vth_high": m.vth_high,
            "ss_low": m.ss_low_mv_dec, "ss_high": m.ss_high_mv_dec,
            "dibl": m.dibl_mv_per_v, "i_on": m.i_on_a, "i_off": m.i_off_a,
            "dt_s": time.perf_counter() - t0,
        }
        scaling_results["gaa_rect"].append(row)
        if Lg == 20.0:
            transfer_curves_20nm["gaa_rect"] = {"vg": vg_grid.tolist(), "id_low": il.tolist(), "id_high": ih.tolist(), "w_eff_um": w_eff_gaa_r * 1e4}
        print(f"  GAA_rect Lg={Lg:4.1f}nm Lg/lam={Lg/lam_gaa_r:4.2f} SS={m.ss_low_mv_dec:5.1f} mV/dec DIBL={m.dibl_mv_per_v:5.1f} mV/V ({row['dt_s']:.1f}s)", flush=True)

    # (c) GAA Cylindrical Nanowire: D=10 nm, t_ox=1.5 nm (Auth & Plummer 1997)
    D_nw = 10.0
    lam_gaa_c = natural_length_gaa_cylindrical(D_nw, t_ox)
    w_eff_gaa_c = np.pi * D_nw * 1e-7
    for Lg in (10.0, 15.0, 20.0, 30.0):
        t0 = time.perf_counter()
        mesh = build_gaa_3d(
            L_gate_nm=Lg, W_ch_nm=D_nw, t_ox_nm=t_ox, shape="cylindrical",
            L_sd_nm=15.0, nx_sd=4, nx_ch=10, ny_ch=7, ny_ox=2,
        )
        il, ih = run_id_vg_3d(mesh, vg_grid, vd_low, vd_high)
        m = extract_multigate_metrics(vg_grid, il, ih, vd_low, vd_high, w_eff_gaa_c, Lg * 1e-7)
        row = {
            "Lg_nm": Lg, "lambda_nm": lam_gaa_c, "Lg_over_lambda": Lg / lam_gaa_c,
            "vth_low": m.vth_low, "vth_high": m.vth_high,
            "ss_low": m.ss_low_mv_dec, "ss_high": m.ss_high_mv_dec,
            "dibl": m.dibl_mv_per_v, "i_on": m.i_on_a, "i_off": m.i_off_a,
            "dt_s": time.perf_counter() - t0,
        }
        scaling_results["gaa_cyl"].append(row)
        if Lg == 20.0:
            transfer_curves_20nm["gaa_cyl"] = {"vg": vg_grid.tolist(), "id_low": il.tolist(), "id_high": ih.tolist(), "w_eff_um": w_eff_gaa_c * 1e4}
        print(f"  GAA_cyl  Lg={Lg:4.1f}nm Lg/lam={Lg/lam_gaa_c:4.2f} SS={m.ss_low_mv_dec:5.1f} mV/dec DIBL={m.dibl_mv_per_v:5.1f} mV/V ({row['dt_s']:.1f}s)", flush=True)

    # ------------------------------------------------------------------
    # 2. 2D Cross-Section Quantum Confinement Study (Classical vs DG vs SP)
    # ------------------------------------------------------------------
    print("=== 2. 2D Cross-Section Quantum Confinement Study ===", flush=True)
    widths = [5.0, 6.0, 8.0, 10.0, 14.0, 20.0]
    quantum_results: dict[str, list[dict]] = {"finfet": [], "gaa_rect": []}

    # Threshold sheet density: N_inv_th = 1e12 cm^-2 * P_gate [cm]
    for kind in ("finfet", "gaa_rect"):
        for W in widths:
            H = 20.0 if kind == "finfet" else W
            p_gate_cm = (2.0 * H + W) * 1e-7 if kind == "finfet" else (4.0 * W) * 1e-7
            n_th = 1.0e12 * p_gate_cm
            m2 = build_xsec_2d(kind=kind, W_nm=W, H_nm=H, t_ox_nm=1.5, nx_si=17, ny_si=17, n_ox=3)
            vth_cl = extract_xsec_vth(m2, lambda m, vg: solve_xsec_classical(m, vg), n_th, 0.0, 1.0, 11)
            vth_dg = extract_xsec_vth(m2, lambda m, vg: solve_xsec_dg2d(m, vg, gamma_n=1.0, m_eff_n=0.19), n_th, 0.0, 1.2, 13)
            vth_sp = extract_xsec_vth(m2, lambda m, vg: solve_xsec_sp2d(m, vg, n_subbands=14), n_th, 0.0, 1.2, 13)

            # Analytic Trivedi-Fossum (2005) ground-state shift using lowest-energy Si valley:
            # For FinFET (tall fin, confinement along W): lowest valley has m_w = m_l = 0.916 or m_t = 0.190
            # Report both m_t=0.19 (single-mass DG benchmark) and lowest Si multi-valley (m_l=0.916, m_t=0.190)
            dvth_an_mt = analytic_quantum_dvth(W, H, shape="dg" if kind == "finfet" else "rect", m_eff_w=0.19, m_eff_h=0.19)
            dvth_an_si = analytic_quantum_dvth(W, H, shape="dg" if kind == "finfet" else "rect", m_eff_w=0.916, m_eff_h=0.19)

            # Also check volume inversion at Vg=0.7 V
            r_cl_07 = solve_xsec_classical(m2, 0.7)
            r_dg_07 = solve_xsec_dg2d(m2, 0.7, gamma_n=1.0, m_eff_n=0.19)
            r_sp_07 = solve_xsec_sp2d(m2, 0.7, n_subbands=14)

            row = {
                "W_nm": W, "H_nm": H,
                "vth_cl": vth_cl, "vth_dg": vth_dg, "vth_sp": vth_sp,
                "dvth_dg_mv": (vth_dg - vth_cl) * 1e3,
                "dvth_sp_mv": (vth_sp - vth_cl) * 1e3,
                "dvth_analytic_mt_mv": dvth_an_mt * 1e3,
                "dvth_analytic_si_mv": dvth_an_si * 1e3,
                "ctr_cl": r_cl_07.peak_to_center_ratio,
                "ctr_dg": r_dg_07.peak_to_center_ratio,
                "ctr_sp": r_sp_07.peak_to_center_ratio,
                "e0_sp_meV": (r_sp_07.e0_eV or 0.0) * 1e3,
            }
            quantum_results[kind].append(row)
            print(
                f"  QM {kind:8s} W={W:4.1f}nm | dVth: DG={row['dvth_dg_mv']:5.1f}mV SP={row['dvth_sp_mv']:5.1f}mV "
                f"An(Si)={row['dvth_analytic_si_mv']:5.1f}mV An(0.19)={row['dvth_analytic_mt_mv']:5.1f}mV | ctr CL={row['ctr_cl']:.2f} SP={row['ctr_sp']:.2f}",
                flush=True,
            )

    # Save JSON summary
    summary = {
        "natural_lengths_nm": {
            "finfet_10x20_eot1.5": lam_tg,
            "gaa_rect_10x10_eot1.5": lam_gaa_r,
            "gaa_cyl_10_eot1.5": lam_gaa_c,
            "dg_yan_10_eot1.5": natural_length_dg(10.0, 1.5, model="yan"),
            "dg_suzuki_10_eot1.5": natural_length_dg(10.0, 1.5, model="suzuki"),
        },
        "scaling_3d": scaling_results,
        "quantum_xsec2d": quantum_results,
        "total_runtime_s": time.perf_counter() - t_start,
    }
    (OUT_DIR / "validation_summary.json").write_text(json.dumps(summary, indent=2))

    # ------------------------------------------------------------------
    # 3. Generate IEEE 300 DPI Figures
    # ------------------------------------------------------------------
    print("=== 3. Generating IEEE 300 DPI Figures ===", flush=True)

    # Figure 1: 3D Transfer Curves at Lg = 20 nm (FinFET vs GAA Nanosheet vs GAA Cylindrical)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.8))
    styles = [
        ("finfet", "Tri-Gate FinFET (10x20 nm)", "C0", "-o"),
        ("gaa_rect", "GAA Nanosheet (10x10 nm)", "C1", "-s"),
        ("gaa_cyl", "GAA Cylindrical (D=10 nm)", "C2", "-^"),
    ]
    for key, label, col, mk in styles:
        d = transfer_curves_20nm[key]
        vg = np.array(d["vg"])
        il = np.array(d["id_low"]) / d["w_eff_um"]   # A/um
        ih = np.array(d["id_high"]) / d["w_eff_um"]  # A/um
        ax1.semilogy(vg, ih, mk, color=col, lw=1.2, ms=3.5, label=f"{label} (Vd=0.8V)")
        ax1.semilogy(vg, il, "--", color=col, lw=0.9, alpha=0.75)
        ax2.plot(vg, ih * 1e6, mk, color=col, lw=1.2, ms=3.5, label=label)
    ax1.set_xlabel(r"$V_g$ (V)")
    ax1.set_ylabel(r"$I_d / W_{mathrm{eff}}$ (A/$mu$m)")
    ax1.set_title(r"$L_g = 20$ nm (solid: $V_d=0.8$ V, dashed: $0.05$ V)")
    ax1.set_ylim(1e-14, 1e-2)
    ax1.legend(fontsize=6, loc="lower right")
    ax1.grid(True, alpha=0.3)

    ax2.set_xlabel(r"$V_g$ (V)")
    ax2.set_ylabel(r"$I_d / W_{mathrm{eff}}$ ($mu$A/$mu$m)")
    ax2.set_title(r"Linear Scale ($V_d = 0.8$ V)")
    ax2.legend(fontsize=6.5, loc="upper left")
    ax2.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig1_transfer_finfet_gaa.png", dpi=300)
    plt.close(fig)

    # Figure 2: Universal Scaling of SS and DIBL vs Lg / lambda
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.8))
    for key, label, col, mk in styles:
        rows = scaling_results[key]
        x_val = [r["Lg_over_lambda"] for r in rows]
        ss_val = [r["ss_low"] for r in rows]
        dibl_val = [r["dibl"] for r in rows]
        ax1.plot(x_val, ss_val, mk, color=col, lw=1.3, ms=4.5, label=label)
        ax2.plot(x_val, dibl_val, mk, color=col, lw=1.3, ms=4.5, label=label)

    ax1.axhline(59.6, color="k", ls=":", lw=1.0, label="Boltzmann limit (59.6 mV/dec)")
    ax1.axvline(5.0, color="gray", ls="--", lw=0.8, alpha=0.7)
    ax1.set_xlabel(r"Normalized Gate Length $L_g / lambda$")
    ax1.set_ylabel("Subthreshold Swing SS (mV/dec)")
    ax1.set_title(r"SS vs. $L_g/lambda$ (Yan 1992; Auth 1997)")
    ax1.legend(fontsize=6, loc="upper right")
    ax1.grid(True, alpha=0.3)

    ax2.axvline(5.0, color="gray", ls="--", lw=0.8, alpha=0.7, label=r"$L_g/lambda = 5$ guideline")
    ax2.set_xlabel(r"Normalized Gate Length $L_g / lambda$")
    ax2.set_ylabel("DIBL (mV/V)")
    ax2.set_title(r"DIBL vs. $L_g/lambda$ ($V_d=0.05	o 0.8$ V)")
    ax2.legend(fontsize=6, loc="upper right")
    ax2.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig2_scaling_ss_dibl_vs_lg_lambda.png", dpi=300)
    plt.close(fig)

    # Figure 3: Volume Inversion in 5 nm GAA Nanowire (Classical vs 2D DG vs 2D SP)
    m5 = build_xsec_2d(kind="gaa_rect", W_nm=5.0, H_nm=5.0, t_ox_nm=1.5, nx_si=25, ny_si=25, n_ox=4)
    r5_cl = solve_xsec_classical(m5, 0.8)
    r5_dg = solve_xsec_dg2d(m5, 0.8, gamma_n=1.0, m_eff_n=0.19)
    r5_sp = solve_xsec_sp2d(m5, 0.8, n_subbands=16)

    fig, axes = plt.subplots(1, 4, figsize=(8.2, 2.3))
    x_nm = m5.x * 1e7
    y_nm = m5.y * 1e7
    for ax, res, title in [
        (axes[0], r5_cl, "Classical (FD)"),
        (axes[1], r5_dg, "2D Density-Gradient"),
        (axes[2], r5_sp, "2D Schrodinger-Poisson"),
    ]:
        n_plot = res.n / 1e19
        im = ax.pcolormesh(x_nm, y_nm, n_plot, shading="auto", cmap="inferno")
        ax.set_title(title, fontsize=7.5)
        ax.set_xlabel("z (nm)")
        if ax is axes[0]:
            ax.set_ylabel("y (nm)")
        ax.set_aspect("equal")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label=r"$10^{19}$ cm$^{-3}$")

    # 1D horizontal cut through mid-height y = center
    iy_mid = m5.ny // 2
    axes[3].plot(x_nm, r5_cl.n[iy_mid, :] / 1e19, "--", color="C0", lw=1.2, label="Classical")
    axes[3].plot(x_nm, r5_dg.n[iy_mid, :] / 1e19, "-.", color="C1", lw=1.3, label="2D DG")
    axes[3].plot(x_nm, r5_sp.n[iy_mid, :] / 1e19, "-", color="C2", lw=1.4, label="2D SP")
    axes[3].axvline(1.5, color="gray", ls=":", lw=0.7)
    axes[3].axvline(6.5, color="gray", ls=":", lw=0.7)
    axes[3].set_xlabel("z (nm)")
    axes[3].set_ylabel(r"$n$ ($10^{19}$ cm$^{-3}$)")
    axes[3].set_title("Mid-Height Cut (5 nm GAA)")
    axes[3].legend(fontsize=6, loc="upper right")
    axes[3].grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig3_quantum_volume_inversion.png", dpi=300)
    plt.close(fig)

    # Figure 4: Quantum dVth vs Fin Width / Wire Diameter W
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.8))
    w_dense = np.linspace(4.8, 20.5, 100)
    for ax, kind, title in [
        (ax1, "finfet", r"Tri-Gate FinFET ($H_{mathrm{fin}}=20$ nm)"),
        (ax2, "gaa_rect", r"GAA Square Nanowire ($W 	imes W$)"),
    ]:
        rows = quantum_results[kind]
        ws = [r["W_nm"] for r in rows]
        ax.plot(ws, [r["dvth_sp_mv"] for r in rows], "-o", color="C2", lw=1.3, ms=4.5, label="2D SP (Si multi-valley)")
        ax.plot(ws, [r["dvth_dg_mv"] for r in rows], "-s", color="C1", lw=1.2, ms=4.0, label=r"2D DG ($m^*=0.19,m_0$)")
        an_mt = [analytic_quantum_dvth(w, 20.0 if kind == "finfet" else w, shape="dg" if kind == "finfet" else "rect", m_eff_w=0.19, m_eff_h=0.19) * 1e3 for w in w_dense]
        an_si = [analytic_quantum_dvth(w, 20.0 if kind == "finfet" else w, shape="dg" if kind == "finfet" else "rect", m_eff_w=0.916, m_eff_h=0.19) * 1e3 for w in w_dense]
        ax.plot(w_dense, an_mt, ":", color="C1", lw=1.0, label=r"Analytic $Delta E_0/q$ ($m^*=0.19$)")
        ax.plot(w_dense, an_si, "--", color="k", lw=1.0, label=r"Analytic $Delta E_0/q$ (Si $Delta$ lowest)")
        ax.set_xlabel("Fin Width / Wire Width $W$ (nm)")
        ax.set_ylabel(r"Quantum $Delta V_{mathrm{th}}$ (mV)")
        ax.set_title(title)
        ax.legend(fontsize=6, loc="upper right")
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig4_quantum_dvth_vs_width.png", dpi=300)
    plt.close(fig)

    print(f"Done in {time.perf_counter() - t_start:.1f}s. Figures saved in {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
