"""Regenerate the 4 IEEE 300 DPI figures from results/finfet/validation_summary.json."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import scienceplots  # noqa: F401
from simtcad.geom.finfet import build_finfet_3d, build_gaa_3d, build_xsec_2d
from simtcad.device.finfet_analytic import analytic_quantum_dvth
from simtcad.device.quantum_xsec2d import solve_xsec_classical, solve_xsec_dg2d, solve_xsec_sp2d
from simtcad.device.solver3d import DeviceSolver3D, SolverConfig3D

OUT_DIR = Path("results/finfet")
summary = json.loads((OUT_DIR / "validation_summary.json").read_text())
scaling_results = summary["scaling_3d"]
quantum_results = summary["quantum_xsec2d"]

plt.style.use(["science", "ieee", "no-latex"])

# Quick 20nm transfer curves for Fig 1
vg_grid = np.linspace(-0.3, 0.8, 12)
vd_low, vd_high = 0.05, 0.8
def run_20(mesh):
    sol = DeviceSolver3D(mesh, config=SolverConfig3D(mobility_model="caughey_thomas", linear_solver="superlu", max_newton_iter=30))
    i_piv = int(np.argmin(np.abs(vg_grid - 0.1)))
    vg_piv = float(vg_grid[i_piv])
    def sw(vd):
        sol.solve_equilibrium({"source": 0.0, "drain": 0.0, "gate": vg_piv})
        if vd > 0.2:
            for vs in (0.2, 0.5, vd):
                sol.solve_bias({"source": 0.0, "drain": vs, "gate": vg_piv})
        else:
            sol.solve_bias({"source": 0.0, "drain": vd, "gate": vg_piv})
        psi_p, n_p, p_p, bp = sol.psi.copy(), sol.n.copy(), sol.p.copy(), dict(sol._last_biases)
        ids = np.zeros_like(vg_grid)
        for i in range(i_piv, len(vg_grid)):
            ids[i] = abs(sol.solve_bias({"source": 0.0, "drain": vd, "gate": float(vg_grid[i])}).currents["drain"])
        sol.psi, sol.n, sol.p, sol._last_biases = psi_p, n_p, p_p, bp
        for i in range(i_piv - 1, -1, -1):
            ids[i] = abs(sol.solve_bias({"source": 0.0, "drain": vd, "gate": float(vg_grid[i])}).currents["drain"])
        return ids
    return sw(vd_low), sw(vd_high)

m_fin = build_finfet_3d(L_gate_nm=20, W_fin_nm=10, H_fin_nm=20, t_ox_nm=1.5, L_sd_nm=15, nx_sd=4, nx_ch=10, ny_fin=6, nz_fin=6, ny_ox=2, nz_ox=2, ny_box=2)
m_gr  = build_gaa_3d(L_gate_nm=20, W_ch_nm=10, H_ch_nm=10, t_ox_nm=1.5, shape="nanosheet", L_sd_nm=15, nx_sd=4, nx_ch=10, ny_ch=6, nz_ch=6, ny_ox=2, nz_ox=2)
m_gc  = build_gaa_3d(L_gate_nm=20, W_ch_nm=10, t_ox_nm=1.5, shape="cylindrical", L_sd_nm=15, nx_sd=4, nx_ch=10, ny_ch=7, ny_ox=2)
tc = {
    "finfet": (*run_20(m_fin), 0.050),
    "gaa_rect": (*run_20(m_gr), 0.040),
    "gaa_cyl": (*run_20(m_gc), np.pi * 0.010),
}

styles = [
    ("finfet", "Tri-Gate FinFET (10x20 nm)", "C0", "-o"),
    ("gaa_rect", "GAA Nanosheet (10x10 nm)", "C1", "-s"),
    ("gaa_cyl", "GAA Cylindrical (D=10 nm)", "C2", "-^"),
]

# Fig 1
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.8))
for key, label, col, mk in styles:
    il, ih, weff = tc[key]
    ax1.semilogy(vg_grid, ih / weff, mk, color=col, lw=1.2, ms=3.5, label=label)
    ax1.semilogy(vg_grid, il / weff, "--", color=col, lw=0.9, alpha=0.75)
    ax2.plot(vg_grid, (ih / weff) * 1e6, mk, color=col, lw=1.2, ms=3.5, label=label)
ax1.set_xlabel(r"$V_g$ (V)")
ax1.set_ylabel(r"$I_d / W_{\mathrm{eff}}$ (A/$\mu$m)")
ax1.set_title(r"$L_g = 20$ nm (solid: $V_d = 0.8$ V, dashed: $0.05$ V)")
ax1.set_ylim(1e-14, 1e-2)
ax1.legend(fontsize=6, loc="lower right")
ax1.grid(True, alpha=0.3)
ax2.set_xlabel(r"$V_g$ (V)")
ax2.set_ylabel(r"$I_d / W_{\mathrm{eff}}$ ($\mu$A/$\mu$m)")
ax2.set_title(r"Linear Scale ($V_d = 0.8$ V)")
ax2.legend(fontsize=6.5, loc="upper left")
ax2.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(OUT_DIR / "fig1_transfer_finfet_gaa.png", dpi=300)
plt.close(fig)

# Fig 2
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.8))
for key, label, col, mk in styles:
    rows = scaling_results[key]
    xv = [r["Lg_over_lambda"] for r in rows]
    ax1.plot(xv, [r["ss_low"] for r in rows], mk, color=col, lw=1.3, ms=4.5, label=label)
    ax2.plot(xv, [r["dibl"] for r in rows], mk, color=col, lw=1.3, ms=4.5, label=label)
ax1.axhline(59.6, color="k", ls=":", lw=1.0, label="Boltzmann limit (59.6 mV/dec)")
ax1.axvline(5.0, color="gray", ls="--", lw=0.8, alpha=0.7)
ax1.set_xlabel(r"Normalized Gate Length $L_g / \lambda$")
ax1.set_ylabel("Subthreshold Swing SS (mV/dec)")
ax1.set_title(r"SS vs. $L_g / \lambda$ (Yan 1992; Auth 1997)")
ax1.legend(fontsize=6, loc="upper right")
ax1.grid(True, alpha=0.3)
ax2.axvline(5.0, color="gray", ls="--", lw=0.8, alpha=0.7, label=r"$L_g / \lambda = 5$ guideline")
ax2.set_xlabel(r"Normalized Gate Length $L_g / \lambda$")
ax2.set_ylabel("DIBL (mV/V)")
ax2.set_title(r"DIBL vs. $L_g / \lambda$ ($V_d = 0.05 \rightarrow 0.8$ V)")
ax2.legend(fontsize=6, loc="upper right")
ax2.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(OUT_DIR / "fig2_scaling_ss_dibl_vs_lg_lambda.png", dpi=300)
plt.close(fig)

# Fig 3
m5 = build_xsec_2d(kind="gaa_rect", W_nm=5.0, H_nm=5.0, t_ox_nm=1.5, nx_si=25, ny_si=25, n_ox=4)
r5_cl = solve_xsec_classical(m5, 0.8)
r5_dg = solve_xsec_dg2d(m5, 0.8, gamma_n=1.0, m_eff_n=0.19)
r5_sp = solve_xsec_sp2d(m5, 0.8, n_subbands=16)
fig, axes = plt.subplots(1, 4, figsize=(8.4, 2.35))
x_nm, y_nm = m5.x * 1e7, m5.y * 1e7
for ax, res, title in [(axes[0], r5_cl, "Classical (FD)"), (axes[1], r5_dg, "2D Density-Gradient"), (axes[2], r5_sp, "2D Schrodinger-Poisson")]:
    im = ax.pcolormesh(x_nm, y_nm, res.n / 1e19, shading="auto", cmap="inferno")
    ax.set_title(title, fontsize=7.5)
    ax.set_xlabel("z (nm)")
    if ax is axes[0]:
        ax.set_ylabel("y (nm)")
    ax.set_aspect("equal")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label=r"$10^{19}$ cm$^{-3}$")
iy_mid = m5.ny // 2
axes[3].plot(x_nm, r5_cl.n[iy_mid, :] / 1e19, "--", color="C0", lw=1.2, label="Classical")
axes[3].plot(x_nm, r5_dg.n[iy_mid, :] / 1e19, "-.", color="C1", lw=1.3, label="2D DG")
axes[3].plot(x_nm, r5_sp.n[iy_mid, :] / 1e19, "-", color="C2", lw=1.4, label="2D SP")
axes[3].axvline(1.5, color="gray", ls=":", lw=0.7)
axes[3].axvline(6.5, color="gray", ls=":", lw=0.7)
axes[3].set_xlabel("z (nm)")
axes[3].set_ylabel(r"$n$ ($10^{19}$ cm$^{-3}$)")
axes[3].set_title("Mid-Height Cut (5 nm GAA)")
axes[3].set_ylim(0, 5.2)
axes[3].legend(fontsize=6, loc="upper center", ncol=1)
axes[3].grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(OUT_DIR / "fig3_quantum_volume_inversion.png", dpi=300)
plt.close(fig)

# Fig 4
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.8))
w_dense = np.linspace(4.8, 20.5, 100)
for ax, kind, title in [(ax1, "finfet", r"Tri-Gate FinFET ($H_{\mathrm{fin}} = 20$ nm)"), (ax2, "gaa_rect", r"GAA Square Nanowire ($W \times W$)")]:
    rows = quantum_results[kind]
    ws = [r["W_nm"] for r in rows]
    ax.plot(ws, [r["dvth_sp_mv"] for r in rows], "-o", color="C2", lw=1.3, ms=4.5, label="2D SP (Si multi-valley)")
    ax.plot(ws, [r["dvth_dg_mv"] for r in rows], "-s", color="C1", lw=1.2, ms=4.0, label=r"2D DG ($m^* = 0.19\,m_0$)")
    an_mt = [analytic_quantum_dvth(w, 20.0 if kind == "finfet" else w, shape="dg" if kind == "finfet" else "rect", m_eff_w=0.19, m_eff_h=0.19) * 1e3 for w in w_dense]
    an_si = [analytic_quantum_dvth(w, 20.0 if kind == "finfet" else w, shape="dg" if kind == "finfet" else "rect", m_eff_w=0.916, m_eff_h=0.19) * 1e3 for w in w_dense]
    ax.plot(w_dense, an_mt, ":", color="C1", lw=1.0, label=r"Analytic $\Delta E_0/q$ ($m^* = 0.19$)")
    ax.plot(w_dense, an_si, "--", color="k", lw=1.0, label=r"Analytic $\Delta E_0/q$ (Si $\Delta$ lowest)")
    ax.set_xlabel("Fin Width / Wire Width $W$ (nm)")
    ax.set_ylabel(r"Quantum $\Delta V_{\mathrm{th}}$ (mV)")
    ax.set_title(title)
    ax.legend(fontsize=6, loc="upper right")
    ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(OUT_DIR / "fig4_quantum_dvth_vs_width.png", dpi=300)
plt.close(fig)
print("Re-plotted all 4 figures cleanly.")