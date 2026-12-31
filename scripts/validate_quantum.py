"""Comprehensive 1D/2D quantum confinement validation and IEEE 300 DPI figure generator."""

from __future__ import annotations

import json
import math
from pathlib import Path
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import scienceplots  # noqa: F401

from simtcad.constants import EPS_0, K_B, Q_E
from simtcad.device.analytic import extract_hemt_metrics
from simtcad.device.quantum_dg import (
    compute_cv_and_vth_1d,
    solve_classical_1d,
    solve_classical_gan1d,
    solve_classical_mos1d,
    solve_dg_1d,
    solve_dg_gan1d,
    solve_dg_mos1d,
)
from simtcad.device.quantum_sp1d import (
    GAN_GAMMA_VALLEYS,
    HBAR2_OVER_2M0_EV_CM2,
    solve_schrodinger_1d,
    solve_sp_1d,
    solve_sp_gan1d,
    solve_sp_mos1d,
)
from simtcad.device.solver2d import DeviceSolver2D, SolverConfig
from simtcad.geom.mesh2d import build_gan_hemt_pgate_2d, build_mosfet_2d
from simtcad.materials import algan_material, gan_material, interface_polarization_charge

OUT_DIR = Path("results/quantum")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _setup_style() -> None:
    try:
        plt.style.use(["science", "ieee", "no-latex"])
    except Exception:
        plt.style.use(["science", "no-latex"])
    plt.rcParams["figure.dpi"] = 300
    plt.rcParams["savefig.dpi"] = 300


def _solve_pgan_1d_stack(Vg: float, mode: str = "sp", gamma_n: float = 1.0):
    """1D vertical cut through p-GaN(80 nm, Na=1.5e19) / Al0.16Ga0.84N(14 nm) / GaN(150 nm)."""
    gan = gan_material()
    algan = algan_material(0.16)
    vt = K_B * 300.0 / Q_E

    t_pgan = 80.0e-7
    t_bar = 14.0e-7
    t_ch_f = 12.0e-7
    t_ch = 150.0e-7

    y_pgan = np.linspace(0.0, t_pgan, 41)
    y_bar = np.linspace(t_pgan, t_pgan + t_bar, 29)[1:]
    y_ch_f = np.linspace(t_pgan + t_bar, t_pgan + t_bar + t_ch_f, 121)[1:]
    s = np.linspace(0.0, 1.0, 41)[1:]
    y_ch_c = t_pgan + t_bar + t_ch_f + (t_ch - t_ch_f) * (s ** 1.5)
    y = np.concatenate([y_pgan, y_bar, y_ch_f, y_ch_c])

    i_p_bar = 40
    i_bar_ch = 40 + 28
    N = y.size

    eps_edge = np.full(N - 1, gan.eps_rel * EPS_0)
    eps_edge[i_p_bar:i_bar_ch] = algan.eps_rel * EPS_0

    is_semi = np.ones(N, dtype=bool)
    is_bar = (np.arange(N) >= i_p_bar) & (np.arange(N) < i_bar_ch)
    is_pgan = np.arange(N) < i_p_bar

    chi_node = np.where(is_bar, algan.chi, gan.chi)
    Eg_node = np.where(is_bar, algan.Eg, gan.Eg)
    Nc_node = np.where(is_bar, algan.Nc, gan.Nc)
    Nv_node = np.where(is_bar, algan.Nv, gan.Nv)
    # Effective ionized Mg acceptors at 300 K (E_A=0.17 eV => ~5-8% ionized, ~1e18 cm^-3 in bulk p-GaN;
    # here use standard p-GaN effective ionized Na = 1.5e18 cm^-3 for equilibrium 1D cut)
    doping_net = np.where(is_pgan, -1.5e18, np.where(is_bar, 1.0e15, -1.0e15))

    sig_top = interface_polarization_charge(gan, algan)   # negative at p-GaN/AlGaN
    sig_bot = interface_polarization_charge(algan, gan)   # positive at AlGaN/GaN

    # Ohmic contact on p-GaN top (E_F(top) = -q*Vg) and GaN substrate bottom (E_F = 0)
    psi_bot = -gan.chi - gan.Eg - vt * math.log(1.0e15 / gan.Nv)
    psi_top = -gan.chi - gan.Eg - vt * math.log(1.5e18 / gan.Nv) + Vg

    y_ref = y[i_bar_ch]
    qm_mask = (np.arange(N) >= i_p_bar) & (y <= y_ref + 60.0e-7)
    qm_idx = np.where(qm_mask)[0]
    m_edge_qm = np.where((qm_idx[:-1] >= i_p_bar) & (qm_idx[:-1] < i_bar_ch), algan.m_e, gan.m_e)
    m_node_qm = np.where((qm_idx >= i_p_bar) & (qm_idx < i_bar_ch), algan.m_e, gan.m_e)
    m_edge_full = np.where((np.arange(N - 1) >= i_p_bar) & (np.arange(N - 1) < i_bar_ch), algan.m_e, gan.m_e)
    s_zero = np.zeros(N, dtype=bool)
    s_zero[0] = True

    if mode == "classical":
        return solve_classical_1d(
            y=y, eps_edge=eps_edge, chi_node=chi_node, Eg_node=Eg_node,
            Nc_node=Nc_node, Nv_node=Nv_node, is_semi=is_semi, doping_net=doping_net,
            psi_top=psi_top, psi_bot=psi_bot,
            sheet_charges=[(i_p_bar, sig_top), (i_bar_ch, sig_bot)],
            y_ref_cm=y_ref, Vg=Vg, eval_mask=qm_mask,
        )
    elif mode == "sp":
        return solve_sp_1d(
            y=y, eps_edge=eps_edge, chi_node=chi_node, Eg_node=Eg_node,
            Nc_node=Nc_node, Nv_node=Nv_node, is_semi=is_semi, qm_mask=qm_mask,
            doping_net=doping_net, valleys=GAN_GAMMA_VALLEYS,
            psi_top=psi_top, psi_bot=psi_bot,
            sheet_charges=[(i_p_bar, sig_top), (i_bar_ch, sig_bot)],
            m_z_arrays=[m_edge_qm], m_d2d_arrays=[m_node_qm],
            n_eig=15, y_ref_cm=y_ref, Vg=Vg,
        )
    else:
        return solve_dg_1d(
            y=y, eps_edge=eps_edge, chi_node=chi_node, Eg_node=Eg_node,
            Nc_node=Nc_node, Nv_node=Nv_node, is_semi=is_semi, doping_net=doping_net,
            psi_top=psi_top, psi_bot=psi_bot, m_eff_edge=m_edge_full,
            gamma_n=gamma_n, s_dirichlet_zero=s_zero,
            sheet_charges=[(i_p_bar, sig_top), (i_bar_ch, sig_bot)],
            y_ref_cm=y_ref, Vg=Vg, eval_mask=qm_mask,
        )


def main() -> None:
    _setup_style()
    summary: dict = {}

    # 1. Analytic benchmarks: infinite square well & triangular well (Airy zero a1 = 2.33810741)
    L = 10.0e-7
    y_sw = np.linspace(0.0, L, 201)
    ev_sw, _ = solve_schrodinger_1d(y_sw, np.zeros_like(y_sw), 0.2, n_eig=3)
    exact_sw = [HBAR2_OVER_2M0_EV_CM2 / 0.2 * (n * math.pi / L) ** 2 for n in (1, 2, 3)]
    sw_rel_err = [abs(ev_sw[i] - exact_sw[i]) / exact_sw[i] for i in range(3)]

    F_tri = 2.0e5  # V/cm
    y_tri = np.linspace(0.0, 40.0e-7, 401)
    ev_tri, _ = solve_schrodinger_1d(y_tri, F_tri * y_tri, 0.916, n_eig=2)
    # Exact Airy ground state: E0 = (hbar^2 / (2 m))^(1/3) * (q F)^(2/3) * a1
    a1_airy = 2.338107410459767
    e0_tri_exact = ((HBAR2_OVER_2M0_EV_CM2 / 0.916) ** (1.0 / 3.0)) * (F_tri ** (2.0 / 3.0)) * a1_airy
    tri_rel_err = abs(ev_tri[0] - e0_tri_exact) / e0_tri_exact
    summary["analytic"] = {
        "square_well_rel_err": sw_rel_err,
        "triangular_well_E0_eV": float(ev_tri[0]),
        "triangular_well_exact_eV": float(e0_tri_exact),
        "triangular_well_rel_err": float(tri_rel_err),
    }

    # 2. Si(100) MOS 1D profile at tox=3 nm, Na=1e17, Vg=1.5 V
    cl_mos = solve_classical_mos1d(1.5, t_ox_nm=3.0, Na=1e17)
    sp_mos = solve_sp_mos1d(1.5, t_ox_nm=3.0, Na=1e17)
    dg_mos_10 = solve_dg_mos1d(1.5, t_ox_nm=3.0, Na=1e17, gamma_n=1.0, m_eff_n=0.19)
    dg_mos_08 = solve_dg_mos1d(1.5, t_ox_nm=3.0, Na=1e17, gamma_n=0.8, m_eff_n=0.19)

    summary["si_mos_1d_vg15"] = {
        "classical": {"ns": cl_mos.ns, "centroid_nm": cl_mos.centroid_cm * 1e7, "peak_nm": cl_mos.peak_y_cm * 1e7},
        "sp": {
            "ns": sp_mos.ns,
            "centroid_nm": sp_mos.centroid_cm * 1e7,
            "peak_nm": sp_mos.peak_y_cm * 1e7,
            "E0_Delta2_eV": float(sp_mos.subbands[0].energies_eV[0]),
            "E0_Delta4_eV": float(sp_mos.subbands[1].energies_eV[0]),
            "N_Delta2": float(sp_mos.subbands[0].sheet_densities.sum()),
            "N_Delta4": float(sp_mos.subbands[1].sheet_densities.sum()),
        },
        "dg_g10": {"ns": dg_mos_10.ns, "centroid_nm": dg_mos_10.centroid_cm * 1e7, "peak_nm": dg_mos_10.peak_y_cm * 1e7},
        "dg_g08": {"ns": dg_mos_08.ns, "centroid_nm": dg_mos_08.centroid_cm * 1e7, "peak_nm": dg_mos_08.peak_y_cm * 1e7},
    }

    # Figure 1: Si(100) MOS profile & band diagram
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.7))
    y_nm = (sp_mos.y - sp_mos.y_ref_cm) * 1e7
    mask_si = (y_nm >= 0.0) & (y_nm <= 8.0)
    ax1.plot(y_nm[mask_si], cl_mos.n[mask_si] * 1e-19, "--", label="Classical (FD)")
    ax1.plot(y_nm[mask_si], sp_mos.n[mask_si] * 1e-19, "-", lw=1.4, label=r"1D SP ($\Delta_2+\Delta_4$)")
    ax1.plot(y_nm[mask_si], dg_mos_10.n[mask_si] * 1e-19, "-.", label=r"1D DG ($\gamma_n=1.0$)")
    ax1.axvline(sp_mos.centroid_cm * 1e7, color="C1", ls=":", lw=0.9, alpha=0.8)
    ax1.axvline(cl_mos.centroid_cm * 1e7, color="C0", ls=":", lw=0.9, alpha=0.8)
    ax1.set_xlabel("Depth from Si/SiO$_2$ interface (nm)")
    ax1.set_ylabel(r"Electron density ($10^{19}\ \mathrm{cm}^{-3}$)")
    ax1.set_title(r"(a) Si(100) inversion profile ($t_{\mathrm{ox}}=3$ nm, $V_g=1.5$ V)")
    ax1.legend(frameon=True, fontsize=6.5)

    mask_b = (y_nm >= 0.0) & (y_nm <= 10.0)
    ax2.plot(y_nm[mask_b], sp_mos.Ec[mask_b], "-", lw=1.3, label=r"$E_c$ (SP)")
    ax2.plot(y_nm[mask_b], dg_mos_10.Ec_eff[mask_b], "-.", label=r"$E_{c,\mathrm{eff}}$ (DG)")
    ax2.axhline(sp_mos.subbands[0].energies_eV[0], color="C2", ls="--", lw=0.9, label=r"$E_{0,\Delta_2}$ (SP)")
    ax2.axhline(sp_mos.subbands[1].energies_eV[0], color="C3", ls=":", lw=0.9, label=r"$E_{0,\Delta_4}$ (SP)")
    ax2.axhline(0.0, color="k", ls="-", lw=0.6, alpha=0.5, label=r"$E_F$")
    ax2.set_ylim(-0.35, 0.55)
    ax2.set_xlabel("Depth from Si/SiO$_2$ interface (nm)")
    ax2.set_ylabel("Energy relative to $E_F$ (eV)")
    ax2.set_title("(b) Band edge, DG potential & SP subbands")
    ax2.legend(frameon=True, fontsize=6.2, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig1_si_mos_profile.png")
    plt.close(fig)

    # 3. Si(100) MOS C-V, EOT, and Vth shift for tox = 2 nm and 3 nm
    vg_grid = np.linspace(0.0, 1.6, 33)
    cv_data = {}
    for tox in (2.0, 3.0):
        ns_cl = np.array([solve_classical_mos1d(v, t_ox_nm=tox, Na=1e17).ns for v in vg_grid])
        ns_sp = np.array([solve_sp_mos1d(v, t_ox_nm=tox, Na=1e17).ns for v in vg_grid])
        ns_dg = np.array([solve_dg_mos1d(v, t_ox_nm=tox, Na=1e17, gamma_n=1.0, m_eff_n=0.19).ns for v in vg_grid])
        m_cl = compute_cv_and_vth_1d(vg_grid, ns_cl, tox)
        m_sp = compute_cv_and_vth_1d(vg_grid, ns_sp, tox)
        m_dg = compute_cv_and_vth_1d(vg_grid, ns_dg, tox)
        cv_data[tox] = (ns_cl, ns_sp, ns_dg, m_cl, m_sp, m_dg)
        summary[f"si_mos_cv_tox{int(tox)}nm"] = {
            "Vth_cl_V": m_cl["Vth_V"],
            "Vth_sp_V": m_sp["Vth_V"],
            "Vth_dg_V": m_dg["Vth_V"],
            "dVth_sp_mV": (m_sp["Vth_V"] - m_cl["Vth_V"]) * 1e3,
            "dVth_dg_mV": (m_dg["Vth_V"] - m_cl["Vth_V"]) * 1e3,
            "EOT_cl_nm": m_cl["EOT_nm"],
            "EOT_sp_nm": m_sp["EOT_nm"],
            "EOT_dg_nm": m_dg["EOT_nm"],
            "dEOT_sp_nm": m_sp["EOT_nm"] - m_cl["EOT_nm"],
            "dEOT_dg_nm": m_dg["EOT_nm"] - m_cl["EOT_nm"],
        }

    # Figure 2: C-V and Vth shift
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.7))
    for tox, col in ((2.0, "C0"), (3.0, "C1")):
        ns_cl, ns_sp, ns_dg, m_cl, m_sp, m_dg = cv_data[tox]
        ax1.plot(vg_grid, m_cl["C_inv"] / m_cl["C_ox"], "--", color=col, alpha=0.6, label=f"CL ({tox:.0f} nm)")
        ax1.plot(vg_grid, m_sp["C_inv"] / m_sp["C_ox"], "-", color=col, lw=1.3, label=f"SP ({tox:.0f} nm)")
        ax1.plot(vg_grid, m_dg["C_inv"] / m_dg["C_ox"], ":", color=col, lw=1.4, label=f"DG ({tox:.0f} nm)")
    ax1.set_xlabel("Gate voltage $V_g$ (V)")
    ax1.set_ylabel(r"Normalized capacitance $C_{\mathrm{inv}}/C_{\mathrm{ox}}$")
    ax1.set_title("(a) Inversion C-V & EOT increase")
    ax1.legend(frameon=True, fontsize=5.8, ncol=2)

    ns_cl3, ns_sp3, ns_dg3, *_ = cv_data[3.0]
    ax2.semilogy(vg_grid, np.maximum(ns_cl3, 1e6), "--", label="Classical (FD)")
    ax2.semilogy(vg_grid, np.maximum(ns_sp3, 1e6), "-", lw=1.3, label="1D SP")
    ax2.semilogy(vg_grid, np.maximum(ns_dg3, 1e6), "-.", label=r"1D DG ($\gamma_n=1.0$)")
    ax2.axhline(1e11, color="k", ls=":", lw=0.7)
    ax2.set_ylim(1e8, 2e13)
    ax2.set_xlabel("Gate voltage $V_g$ (V)")
    ax2.set_ylabel(r"Sheet electron density $n_s$ ($\mathrm{cm}^{-2}$)")
    ax2.set_title(r"(b) $n_s(V_g)$ and $V_{\mathrm{th}}$ shift ($t_{\mathrm{ox}}=3$ nm)")
    ax2.legend(frameon=True, fontsize=6.5)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig2_si_mos_cv_vth.png")
    plt.close(fig)

    # 4. AlGaN/GaN 2DEG 1D comparison (x=0.25, tbar=22 nm, Vg=0 V)
    cl_g = solve_classical_gan1d(0.0, al_fraction=0.25, t_bar_nm=22.0)
    sp_g = solve_sp_gan1d(0.0, al_fraction=0.25, t_bar_nm=22.0)
    dg_g10 = solve_dg_gan1d(0.0, al_fraction=0.25, t_bar_nm=22.0, gamma_n=1.0)
    sb_g = sp_g.subbands[0]
    summary["gan_2deg_1d"] = {
        "classical": {"ns": cl_g.ns, "centroid_nm": cl_g.centroid_cm * 1e7, "peak_nm": cl_g.peak_y_cm * 1e7},
        "sp": {
            "ns": sp_g.ns,
            "centroid_nm": sp_g.centroid_cm * 1e7,
            "peak_nm": sp_g.peak_y_cm * 1e7,
            "E0_eV": float(sb_g.energies_eV[0]),
            "E1_eV": float(sb_g.energies_eV[1]),
            "N0": float(sb_g.sheet_densities[0]),
            "N1": float(sb_g.sheet_densities[1]),
        },
        "dg_g10": {"ns": dg_g10.ns, "centroid_nm": dg_g10.centroid_cm * 1e7, "peak_nm": dg_g10.peak_y_cm * 1e7},
    }

    # Figure 3: AlGaN/GaN 2DEG
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.7))
    yg_nm = (sp_g.y - sp_g.y_ref_cm) * 1e7
    mg = (yg_nm >= -2.0) & (yg_nm <= 8.0)
    ax1.plot(yg_nm[mg], cl_g.n[mg] * 1e-19, "--", label="Classical (FD)")
    ax1.plot(yg_nm[mg], sp_g.n[mg] * 1e-19, "-", lw=1.4, label=r"1D SP ($Gamma$ valley)")
    ax1.plot(yg_nm[mg], dg_g10.n[mg] * 1e-19, "-.", label=r"1D DG ($\gamma_n=1.0$)")
    ax1.axvline(0.0, color="k", ls="-", lw=0.6, alpha=0.5)
    ax1.set_xlabel("Depth from AlGaN/GaN interface (nm)")
    ax1.set_ylabel(r"Electron density ($10^{19}\ \mathrm{cm}^{-3}$)")
    ax1.set_title(r"(a) Al$_{0.25}$Ga$_{0.75}$N/GaN 2DEG ($V_g=0$ V)")
    ax1.legend(frameon=True, fontsize=6.2)

    mg2 = (yg_nm >= -4.0) & (yg_nm <= 12.0)
    ax2.plot(yg_nm[mg2], sp_g.Ec[mg2], "-", lw=1.3, label=r"$E_c(y)$ (SP)")
    ax2.axhline(sb_g.energies_eV[0], color="C1", ls="--", lw=0.9, label=f"$E_0={sb_g.energies_eV[0]:.3f}$ eV")
    ax2.axhline(sb_g.energies_eV[1], color="C2", ls=":", lw=0.9, label=f"$E_1={sb_g.energies_eV[1]:.3f}$ eV")
    ax2.axhline(0.0, color="k", ls="-", lw=0.6, alpha=0.5, label="$E_F$")
    # Plot scaled |\psi_0|^2 on top of E0
    y_qm_nm = (sp_g.y[sp_g.qm_indices] - sp_g.y_ref_cm) * 1e7
    mqm = (y_qm_nm >= -4.0) & (y_qm_nm <= 12.0)
    p0 = sb_g.wavefunctions[:, 0] ** 2
    p0_s = 0.25 * p0 / np.max(p0)
    ax2.fill_between(y_qm_nm[mqm], sb_g.energies_eV[0], sb_g.energies_eV[0] + p0_s[mqm], color="C1", alpha=0.22)
    ax2.set_ylim(-0.35, 0.85)
    ax2.set_xlabel("Depth from AlGaN/GaN interface (nm)")
    ax2.set_ylabel("Energy relative to $E_F$ (eV)")
    ax2.set_title(r"(b) Quantum well & ground subband $|\psi_0|^2$")
    ax2.legend(frameon=True, fontsize=6.0, loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig3_gan_2deg_profile.png")
    plt.close(fig)

    # 5. 2D Si MOSFET (tox=3 nm, Na=1e17)
    m_mos = build_mosfet_2d(t_ox_nm=3.0, Na_sub=1.0e17, nx_sd=8, nx_ch=16, ny_si_surf=20, ny_si_bulk=8)
    vgs_m = np.linspace(0.0, 1.2, 13)
    mos2d_res = {}
    for qm in ("none", "density_gradient"):
        s = DeviceSolver2D(m_mos, config=SolverConfig(statistics="fermi", quantum_model=qm, dg_gamma_n=1.0))
        s.solve_equilibrium()
        ids = []
        for vg in vgs_m:
            r = s.solve_bias({"source": 0.0, "drain": 0.05, "bulk": 0.0, "gate": float(vg)})
            ids.append(abs(r.currents["drain"]))
        ids_a = np.array(ids)
        gm = np.gradient(ids_a, vgs_m)
        ig = int(np.argmax(gm))
        vth = float(vgs_m[ig] - ids_a[ig] / max(gm[ig], 1e-30))
        mos2d_res[qm] = {"Vth_V": vth, "Id_1p2V_A_cm": float(ids_a[-1])}
    summary["si_mos_2d"] = {
        **mos2d_res,
        "dVth_mV": (mos2d_res["density_gradient"]["Vth_V"] - mos2d_res["none"]["Vth_V"]) * 1e3,
    }

    # 6. p-GaN HEMT: 1D vertical cut (SP vs DG vs Classical) + 2D DeviceSolver2D (Classical vs DG)
    # Effective p-GaN gate barrier on Al0.16Ga0.84N(14 nm)/GaN: phi_m_eff = chi_GaN + Eg_GaN - 0.12 eV = 7.40 eV
    vg_1d_pg = np.linspace(0.4, 2.0, 17)
    ns_pg_cl = np.array([solve_classical_gan1d(v, al_fraction=0.16, t_bar_nm=14.0, gate_workfunction_eV=7.40).ns for v in vg_1d_pg])
    ns_pg_sp = np.array([solve_sp_gan1d(v, al_fraction=0.16, t_bar_nm=14.0, gate_workfunction_eV=7.40).ns for v in vg_1d_pg])
    ns_pg_dg = np.array([solve_dg_gan1d(v, al_fraction=0.16, t_bar_nm=14.0, gate_workfunction_eV=7.40, gamma_n=1.0).ns for v in vg_1d_pg])

    def _vth_ns(vg_arr, ns_arr, target=1e11):
        lns = np.log10(np.maximum(ns_arr, 1.0))
        t = math.log10(target)
        for i in range(len(vg_arr) - 1):
            if lns[i] <= t <= lns[i + 1] and lns[i + 1] > lns[i]:
                return float(vg_arr[i] + (t - lns[i]) / (lns[i + 1] - lns[i]) * (vg_arr[i + 1] - vg_arr[i]))
        return float("nan")

    vth1d_cl = _vth_ns(vg_1d_pg, ns_pg_cl)
    vth1d_sp = _vth_ns(vg_1d_pg, ns_pg_sp)
    vth1d_dg = _vth_ns(vg_1d_pg, ns_pg_dg)

    # 2D p-GaN HEMT sweep up to Vg=1.6 V (clean Newton convergence)
    m_pg = build_gan_hemt_pgate_2d(al_fraction=0.16, t_bar_nm=14.0, gate_kind="ohmic")
    vgs_2d_pg = np.array([0.0, 0.5, 0.8, 1.0, 1.1, 1.2, 1.4, 1.6])
    pg2d_curves = {}
    pg2d_metrics = {}
    for label, qm, g in [("classical", "none", 0.0), ("dg_g10", "density_gradient", 1.0)]:
        t1 = time.perf_counter()
        s = DeviceSolver2D(m_pg, config=SolverConfig(mobility_model="gan_2deg", statistics="fermi", quantum_model=qm, dg_gamma_n=g))
        s.solve_equilibrium()
        ids_pg = []
        conv_c = 0
        for vg in vgs_2d_pg:
            r = s.solve_bias({"source": 0.0, "drain": 0.05, "gate": float(vg)})
            ids_pg.append(abs(r.currents["drain"]))
            if r.converged:
                conv_c += 1
        ids_a = np.array(ids_pg)
        hm = extract_hemt_metrics(vgs_2d_pg, ids_a)
        pg2d_curves[label] = ids_a / 10.0  # A/mm
        pg2d_metrics[label] = {
            "Vth_1mA_mm_V": float(hm.vth_const_curr),
            "SS_mV_dec": float(hm.ss_mv_dec),
            "Id_1p6V_A_mm": float(ids_a[-1] / 10.0),
            "converged": f"{conv_c}/{len(vgs_2d_pg)}",
            "time_s": round(time.perf_counter() - t1, 2),
        }

    summary["pgan_hemt"] = {
        "1d_stack_Vth_cl_V": vth1d_cl,
        "1d_stack_Vth_sp_V": vth1d_sp,
        "1d_stack_Vth_dg_V": vth1d_dg,
        "1d_stack_dVth_sp_mV": (vth1d_sp - vth1d_cl) * 1e3,
        "1d_stack_dVth_dg_mV": (vth1d_dg - vth1d_cl) * 1e3,
        "2d_solver": pg2d_metrics,
        "2d_dVth_g10_mV": (pg2d_metrics["dg_g10"]["Vth_1mA_mm_V"] - pg2d_metrics["classical"]["Vth_1mA_mm_V"]) * 1e3,
        
    }

    # Figure 4: p-GaN HEMT Vth impact (1D SP/DG stack + 2D transfer curve)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.7))
    ax1.semilogy(vg_1d_pg, np.maximum(ns_pg_cl, 1e6), "--", label="1D Classical (FD)")
    ax1.semilogy(vg_1d_pg, np.maximum(ns_pg_sp, 1e6), "-", lw=1.3, label="1D SP (exact)")
    ax1.semilogy(vg_1d_pg, np.maximum(ns_pg_dg, 1e6), "-.", label=r"1D DG ($\gamma_n=1.0$)")
    ax1.axhline(1e11, color="k", ls=":", lw=0.7)
    ax1.set_ylim(1e7, 5e12)
    ax1.set_xlabel("Gate voltage $V_g$ (V)")
    ax1.set_ylabel(r"2DEG sheet density $n_s$ ($\mathrm{cm}^{-2}$)")
    ax1.set_title("(a) 1D p-GaN/AlGaN/GaN vertical cut")
    ax1.legend(frameon=True, fontsize=6.2)

    ax2.semilogy(vgs_2d_pg, np.maximum(pg2d_curves["classical"], 1e-14), "--", label="2D Classical (FD)")
    ax2.semilogy(vgs_2d_pg, np.maximum(pg2d_curves["dg_g10"], 1e-14), "-", lw=1.3, label=r"2D DG ($\gamma_n=1.0$)")
    ax2.axhline(1e-3, color="k", ls=":", lw=0.7, label=r"$1\ \mathrm{mA/mm}$")
    ax2.set_ylim(1e-9, 2e-2)
    ax2.set_xlabel("Gate voltage $V_g$ (V)")
    ax2.set_ylabel(r"Drain current $I_d$ (A/mm)")
    ax2.set_title(r"(b) 2D p-GaN HEMT ($V_d=0.05$ V)")
    ax2.legend(frameon=True, fontsize=5.8, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig4_pgan_hemt_vth.png")
    plt.close(fig)

    (OUT_DIR / "validation_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
