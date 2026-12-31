"""Generate process-simulation validation figures (SciencePlots IEEE, 300 DPI) and summary JSON."""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import erfc

from simtcad.constants import MaterialParams
from simtcad.device import DeviceSolver2D, SolverConfig, extract_mosfet_metrics
from simtcad.fab import (
    SI_CONSUMPTION_RATIO,
    compute_implant_1d,
    diffuse_1d,
    gaussian_profile_1d,
    grow_oxide_1d,
    lookup_implant_moments,
    run_process_deck,
    run_process_subset_deck,
)
from simtcad.viz.plotter import apply_ieee_style


def main() -> None:
    repo = Path(__file__).resolve().parents[1]
    out_dir = repo / "results" / "process_validation"
    out_dir.mkdir(parents=True, exist_ok=True)
    apply_ieee_style()

    summary: dict = {}

    # ------------------------------------------------------------------ #
    # Fig 1: Ion Implantation (Gaussian vs Pearson IV + Screen Oxide)
    # ------------------------------------------------------------------ #
    z = np.linspace(0.0, 0.5, 1001)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.8), dpi=300)
    specs = [("Boron", 50.0, "C0"), ("Phosphorus", 80.0, "C1"), ("Arsenic", 40.0, "C2"), ("BF2", 60.0, "C3")]
    implant_rows = []
    for sp, E, col in specs:
        cp, mp = compute_implant_1d(z, sp, 1e14, energy_kev=E, model="pearson4")
        cg, _ = compute_implant_1d(z, sp, 1e14, energy_kev=E, model="gaussian")
        ax1.semilogy(z, np.maximum(cp, 1e13), color=col, lw=1.2, label=f"{sp} {int(E)} keV (P-IV)")
        ax1.semilogy(z, np.maximum(cg, 1e13), color=col, lw=0.8, ls="--", alpha=0.7)
        implant_rows.append({
            "species": sp, "energy_kev": E, "rp_um": round(mp.rp_um, 4),
            "drp_um": round(mp.drp_um, 4), "gamma1": round(mp.gamma1, 3),
            "peak_p4_cm3": float(np.max(cp)), "peak_gauss_cm3": float(np.max(cg)),
        })
    ax1.set_xlim(0.0, 0.40)
    ax1.set_ylim(1e15, 2e20)
    ax1.set_xlabel(r"Depth $z$ ($\mu$m)")
    ax1.set_ylabel(r"Concentration (cm$^{-3}$)")
    ax1.set_title("(a) Pearson IV (solid) vs Gaussian (dashed)")
    ax1.legend(fontsize=6.5, frameon=True)

    # Screen-oxide stopping for B 30 keV
    for ox_nm, ls in [(0.0, '-'), (20.0, '--'), (50.0, '-.')]:
        c_ox, _ = compute_implant_1d(z, "Boron", 1e14, energy_kev=30.0, model="pearson4", screen_oxide_nm=ox_nm)
        ax2.semilogy(z, np.maximum(c_ox, 1e13), lw=1.2, ls=ls, label=f"$t_{{ox}} = {int(ox_nm)}$ nm")
    ax2.set_xlim(0.0, 0.30)
    ax2.set_ylim(1e15, 3e19)
    ax2.set_xlabel(r"Depth in Si $z$ ($\mu$m)")
    ax2.set_ylabel(r"Concentration (cm$^{-3}$)")
    ax2.set_title("(b) Screen-Oxide Stopping (B, 30 keV)")
    ax2.legend(fontsize=7, frameon=True)
    fig.tight_layout()
    fig1_path = out_dir / "fig1_implant_profiles.png"
    fig.savefig(fig1_path, dpi=300)
    plt.close(fig)
    summary["implant"] = implant_rows

    # ------------------------------------------------------------------ #
    # Fig 2: Diffusion Validation (Analytic erfc/Gaussian + Fair + Segregation)
    # ------------------------------------------------------------------ #
    z_d = np.linspace(0.0, 1.5, 401)
    D_c = 1.0e-13
    t_d = 1000.0
    Cs = 1.0e19
    res_erfc = diffuse_1d(
        z_d, np.zeros_like(z_d), 1000.0, t_d, species="Phosphorus",
        constant_D_cm2_s=D_c, method="crank_nicolson", n_steps=120,
        surface_bc="dirichlet", surface_conc_cm3=Cs,
    )
    exact_erfc = Cs * erfc((z_d * 1e-4) / (2.0 * np.sqrt(D_c * t_d)))
    err_erfc = float(np.linalg.norm(res_erfc.conc_cm3 - exact_erfc) / np.linalg.norm(exact_erfc))

    c_g0 = gaussian_profile_1d(z_d, 1e14, 0.30, 0.04)
    res_g = diffuse_1d(
        z_d, c_g0, 1000.0, t_d, species="Boron",
        constant_D_cm2_s=D_c, method="crank_nicolson", n_steps=100, surface_bc="neumann",
    )
    sig_t = np.sqrt(0.04**2 + 2.0 * (D_c * 1e8) * t_d)
    exact_g = gaussian_profile_1d(z_d, 1e14, 0.30, sig_t) + gaussian_profile_1d(z_d, 1e14, -0.30, sig_t)
    err_gauss = float(np.linalg.norm(res_g.conc_cm3 - exact_g) / np.linalg.norm(exact_g))

    # Fair concentration-dependent vs constant-D for high-dose As
    z_f = np.linspace(0.0, 0.4, 201)
    c_as0, _ = compute_implant_1d(z_f, "Arsenic", 5e15, energy_kev=40.0, model="pearson4")
    res_as_fair = diffuse_1d(z_f, c_as0, 1050.0, 30.0, species="Arsenic", model="fair", n_steps=80)
    res_as_arrh = diffuse_1d(z_f, c_as0, 1050.0, 30.0, species="Arsenic", model="arrhenius", n_steps=80)

    # Segregation during dry O2 1000 C 30 min
    z_s = np.linspace(0.0, 0.6, 201)
    res_seg_b = diffuse_1d(z_s, np.full_like(z_s, 1e17), 1000.0, 1800.0, species="Boron", ambient="dry", n_steps=60)
    res_seg_p = diffuse_1d(z_s, np.full_like(z_s, 1e17), 1000.0, 1800.0, species="Phosphorus", ambient="dry", n_steps=60)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.8), dpi=300)
    ax1.semilogy(z_d, np.maximum(exact_erfc, 1e13), "k-", lw=1.4, label="Analytic erfc")
    ax1.semilogy(z_d[::10], np.maximum(res_erfc.conc_cm3[::10], 1e13), "o", ms=3.0, mfc="none", color="C0", label=f"CN (err={err_erfc*100:.2f}%)")
    ax1.semilogy(z_d, np.maximum(exact_g, 1e13), "k--", lw=1.2, label="Analytic Gaussian")
    ax1.semilogy(z_d[::10], np.maximum(res_g.conc_cm3[::10], 1e13), "s", ms=2.8, mfc="none", color="C1", label=f"CN (err={err_gauss*100:.2f}%)")
    ax1.set_xlim(0.0, 0.9)
    ax1.set_ylim(1e15, 2e19)
    ax1.set_xlabel(r"Depth $z$ ($\mu$m)")
    ax1.set_ylabel(r"Concentration (cm$^{-3}$)")
    ax1.set_title("(a) Implicit CN vs Analytic Solutions")
    ax1.legend(fontsize=6.5, frameon=True)

    ax2.semilogy(z_f, np.maximum(c_as0, 1e15), "k:", lw=1.0, label="As as-implanted")
    ax2.semilogy(z_f, np.maximum(res_as_arrh.conc_cm3, 1e15), "C0--", lw=1.1, label="As constant $D$")
    ax2.semilogy(z_f, np.maximum(res_as_fair.conc_cm3, 1e15), "C3-", lw=1.3, label="As Fair $D(C)$ (box)")
    ax2.semilogy(z_s, res_seg_b.conc_cm3, "C2-", lw=1.1, label="B ox. depletion ($m=0.3$)")
    ax2.semilogy(z_s, res_seg_p.conc_cm3, "C1-", lw=1.1, label="P ox. pile-up ($m=10$)")
    ax2.set_xlim(0.0, 0.30)
    ax2.set_ylim(5e16, 2e21)
    ax2.set_xlabel(r"Depth $z$ ($\mu$m)")
    ax2.set_ylabel(r"Concentration (cm$^{-3}$)")
    ax2.set_title("(b) Fair Concentration $D(C)$ and Segregation")
    ax2.legend(fontsize=6.0, frameon=True)
    fig.tight_layout()
    fig2_path = out_dir / "fig2_diffusion_validation.png"
    fig.savefig(fig2_path, dpi=300)
    plt.close(fig)
    summary["diffusion"] = {
        "erfc_l2_rel_err": err_erfc,
        "gaussian_l2_rel_err": err_gauss,
        "boron_ox_surface_ratio": float(res_seg_b.conc_cm3[0] / res_seg_b.conc_cm3[-1]),
        "phosphorus_ox_surface_ratio": float(res_seg_p.conc_cm3[0] / res_seg_p.conc_cm3[-1]),
    }

    # ------------------------------------------------------------------ #
    # Fig 3: Deal-Grove + Massoud Thermal Oxidation
    # ------------------------------------------------------------------ #
    times_min = np.linspace(1.0, 120.0, 40)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.8), dpi=300)
    for T_c, col in [(900, 'C0'), (1000, 'C1'), (1100, 'C2')]:
        x_m = [grow_oxide_1d(0.0, T_c, tm, "dry", use_massoud=True).oxide_thickness_nm for tm in times_min]
        x_dg = [grow_oxide_1d(0.0, T_c, tm, "dry", use_massoud=False).oxide_thickness_nm for tm in times_min]
        ax1.plot(times_min, x_m, color=col, lw=1.3, label=rf"{T_c} $^\circ$C (Massoud)")
        ax1.plot(times_min, x_dg, color=col, lw=0.8, ls="--", alpha=0.7)
    # Published reference markers at 60 min dry O2 <100> (Plummer 2000; Massoud 1985)
    ax1.plot([60, 60, 60], [16.5, 48.0, 105.0], "ko", ms=3.5, label="Published ref (60 min)")
    ax1.set_xlabel("Time (min)")
    ax1.set_ylabel(r"Oxide Thickness $x_{ox}$ (nm)")
    ax1.set_title(r"(a) Dry O$_2$ $\langle 100 \rangle$: Massoud vs Pure DG")
    ax1.legend(fontsize=6.5, frameon=True)

    for T_c, col in [(900, 'C0'), (1000, 'C1'), (1100, 'C2')]:
        x_w = [grow_oxide_1d(0.0, T_c, tm, "wet", use_massoud=False).oxide_thickness_nm for tm in times_min]
        ax2.plot(times_min, x_w, color=col, lw=1.3, label=rf"{T_c} $^\circ$C wet O$_2$")
    ax2.plot([60, 60, 60], [135.0, 390.0, 640.0], "ko", ms=3.5, label="Published ref (60 min)")
    ax2.set_xlabel("Time (min)")
    ax2.set_ylabel(r"Oxide Thickness $x_{ox}$ (nm)")
    ax2.set_title(r"(b) Wet O$_2$ $\langle 100 \rangle$ (Deal-Grove)")
    ax2.legend(fontsize=6.5, frameon=True)
    fig.tight_layout()
    fig3_path = out_dir / "fig3_oxidation_deal_grove.png"
    fig.savefig(fig3_path, dpi=300)
    plt.close(fig)

    summary["oxidation"] = {
        "dry_900C_60m_dg_nm": grow_oxide_1d(0.0, 900.0, 60.0, "dry", use_massoud=False).oxide_thickness_nm,
        "dry_900C_60m_massoud_nm": grow_oxide_1d(0.0, 900.0, 60.0, "dry", use_massoud=True).oxide_thickness_nm,
        "dry_1000C_60m_dg_nm": grow_oxide_1d(0.0, 1000.0, 60.0, "dry", use_massoud=False).oxide_thickness_nm,
        "dry_1000C_60m_massoud_nm": grow_oxide_1d(0.0, 1000.0, 60.0, "dry", use_massoud=True).oxide_thickness_nm,
        "dry_1100C_60m_massoud_nm": grow_oxide_1d(0.0, 1100.0, 60.0, "dry", use_massoud=True).oxide_thickness_nm,
        "wet_1000C_60m_dg_nm": grow_oxide_1d(0.0, 1000.0, 60.0, "wet", use_massoud=False).oxide_thickness_nm,
        "si_consumption_ratio": SI_CONSUMPTION_RATIO,
    }

    # ------------------------------------------------------------------ #
    # Fig 4: Full 2D NMOS Process-to-Device Flow (.otp -> Mesh2D -> Id-Vg)
    # ------------------------------------------------------------------ #
    otp_text = (repo / "decks" / "nmos_process.otp").read_text()
    proc_out = run_process_deck(otp_text)
    assert proc_out.state_2d is not None and proc_out.device_mesh is not None
    st2d = proc_out.state_2d
    mesh = proc_out.device_mesh

    mat = MaterialParams()
    solver = DeviceSolver2D(mesh, mat, SolverConfig(mobility_model="caughey_thomas", enable_srh=True))
    solver.solve_equilibrium()
    solver.solve_bias({"drain": 0.05})
    vg = np.linspace(0.0, 2.0, 21)
    sweep = solver.sweep_bias("gate", vg, fixed_biases={"drain": 0.05})
    id_arr = np.abs(np.array([r.currents["drain"] for r in sweep]))
    dev_met = extract_mosfet_metrics(vg, id_arr, 0.05, W_cm=1.0, L_cm=1e-4)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.8), dpi=300)
    net = st2d.active_net_doping_cm3()
    signed_log = np.sign(net) * np.log10(np.maximum(np.abs(net), 1e14))
    pcm = ax1.pcolormesh(st2d.x_um, st2d.z_um, signed_log, shading="auto", cmap="RdBu_r", vmin=-20.5, vmax=20.5)
    ax1.invert_yaxis()
    ax1.set_ylim(0.45, 0.0)
    ax1.set_xlabel(r"Lateral Position $x$ ($\mu$m)")
    ax1.set_ylabel(r"Depth $z$ ($\mu$m)")
    ax1.set_title("(a) 2D NMOS Process Net Doping")
    cb = fig.colorbar(pcm, ax=ax1, pad=0.02)
    cb.set_label(r"$\mathrm{sgn}(N_{net})\log_{10}|N_{net}|$", fontsize=7)

    ax2.semilogy(vg, np.maximum(id_arr, 1e-18), "C0-o", ms=2.5, lw=1.2, label=r"$I_d$ ($V_d = 0.05$ V)")
    ax2.set_xlabel(r"Gate Voltage $V_g$ (V)")
    ax2.set_ylabel(r"Drain Current $|I_d|$ (A/cm)")
    ax2.set_title(rf"(b) Process $\rightarrow$ Device $I_d$-$V_g$ ($V_{{th}}={dev_met.vth_extrap:.2f}$ V)")
    ax2.legend(fontsize=7, frameon=True)
    fig.tight_layout()
    fig4_path = out_dir / "fig4_nmos_process_to_device.png"
    fig.savefig(fig4_path, dpi=300)
    plt.close(fig)

    summary["nmos_process_to_device"] = {
        "channel": proc_out.extracted["channel"],
        "source_drain": proc_out.extracted["source_drain"],
        "vth_extrap_V": float(dev_met.vth_extrap),
        "ss_mv_dec": float(dev_met.ss_mv_dec),
        "ion_ioff_ratio": float(dev_met.ion_ioff_ratio),
    }

    # Also record triage fixture nmos_fps.cmd run
    fixture = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "triage" / "nmos_process" / "nmos_fps.cmd"
    if fixture.exists():
        t_out = run_process_subset_deck(fixture.read_text())
        summary["triage_nmos_fps"] = t_out.extracted

    (out_dir / "process_validation_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
