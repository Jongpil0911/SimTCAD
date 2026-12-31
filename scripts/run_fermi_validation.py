#!/usr/bin/env python3
"""Fermi-Dirac carrier statistics validation suite for SimTCAD.

Validates:
  (0) F_{1/2}(eta), F_{-1/2}(eta), F_{1/2}^{-1}(u) accuracy vs numerical quadrature (< 1e-6 rel)
  (a) Non-degenerate limit: Si pn diode (ideality 1.0531, I(0.6V)=3.63933e-4 A/cm) and
      Si MOSFET (Vth 0.645 V, SS 89.93 mV/dec) unchanged under Boltzmann, tiny FD diff at low doping
  (b) Heavily doped n+ equilibrium Fermi level (Si & GaN, Nd = 1e17..1e21 cm^-3) vs exact F_{1/2}^{-1}
  (c) GaN 1D 2DEG sheet density n_s vs Ambacher (1999/2000) with Boltzmann vs Fermi-Dirac
  (d) 2D p-GaN gate HEMT validation (Boltzmann vs Fermi-Dirac) (Boltzmann vs Fermi-Dirac)

Generates SciencePlots ['science', 'ieee'] 300 DPI figures in results/fermi_validation/.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import integrate

from simtcad.constants import MaterialParams
from simtcad.device.analytic import (
    extract_diode_ideality,
    extract_hemt_metrics,
    extract_mosfet_metrics,
)
from simtcad.device.solver2d import DeviceSolver2D, SolverConfig
from simtcad.device.statistics import (
    fermi_half,
    fermi_half_aymerich_humet,
    fermi_mhalf,
    generalized_einstein_factor,
    inv_fermi_half,
    inv_fermi_half_joyce_dixon,
    inv_fermi_half_nilsson,
)
from simtcad.geom.mesh2d import (
    build_gan_1d_cap,
    build_gan_hemt_pgate_2d,
    build_mosfet_2d,
    build_pn_diode_2d,
)
from simtcad.materials import algan_material, ambacher_2deg_ns, gan_material, silicon_material
from simtcad.viz.plotter import apply_ieee_style

OUT_DIR = Path("results/fermi_validation")
OUT_DIR.mkdir(parents=True, exist_ok=True)
SQRT_PI = math.sqrt(math.pi)


def _quad_f_half(eta: float) -> float:
    t0 = math.sqrt(max(eta, 0.0))
    tm = math.sqrt(max(eta, 0.0) + 700.0)
    bp = [t0] if t0 > 0.0 else []
    val, _ = integrate.quad(
        lambda t: (4.0 * t * t / SQRT_PI) / (1.0 + math.exp(t * t - eta)) if t * t - eta < 700.0 else 0.0,
        0.0, tm, points=bp, epsabs=0.0, epsrel=1e-13, limit=400,
    )
    return float(val)


def _quad_f_mhalf(eta: float) -> float:
    t0 = math.sqrt(max(eta, 0.0))
    tm = math.sqrt(max(eta, 0.0) + 700.0)
    bp = [t0] if t0 > 0.0 else []
    val, _ = integrate.quad(
        lambda t: (2.0 / SQRT_PI) / (1.0 + math.exp(t * t - eta)) if t * t - eta < 700.0 else 0.0,
        0.0, tm, points=bp, epsabs=0.0, epsrel=1e-13, limit=400,
    )
    return float(val)


def run_math_accuracy() -> dict:
    etas = np.linspace(-30.0, 60.0, 91)
    f_exact = np.array([_quad_f_half(float(e)) for e in etas])
    fm_exact = np.array([_quad_f_mhalf(float(e)) for e in etas])

    f_ot = fermi_half(etas)
    fm_ot = fermi_mhalf(etas)
    f_ah = fermi_half_aymerich_humet(etas)
    eta_inv = inv_fermi_half(f_exact)
    eta_nil = inv_fermi_half_nilsson(f_exact)

    err_f = np.abs(f_ot - f_exact) / f_exact
    err_fm = np.abs(fm_ot - fm_exact) / fm_exact
    err_ah = np.abs(f_ah - f_exact) / f_exact
    err_inv = np.abs(eta_inv - etas) / np.maximum(np.abs(etas), 1.0)
    err_nil = np.abs(eta_nil - etas) / np.maximum(np.abs(etas), 1.0)

    # Fig 1
    apply_ieee_style()
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(9.6, 2.8), dpi=300)
    m_plot = (etas >= -6.0) & (etas <= 12.0)
    ax1.semilogy(etas[m_plot], f_ot[m_plot], "-", lw=1.4, label=r"$F_{1/2}(\eta)$ (SimTCAD)")
    ax1.semilogy(etas[m_plot], np.exp(etas[m_plot]), "--", lw=1.1, label=r"$e^\eta$ (Boltzmann)")
    ax1.set_xlabel(r"Reduced Fermi level $\eta$")
    ax1.set_ylabel(r"$F_{1/2}(\eta)$")
    ax1.set_ylim(1e-3, 1e3)
    ax1.set_title(r"(a) $F_{1/2}(\eta)$ vs Boltzmann")
    ax1.legend(fontsize=6.0, frameon=True)
    ax1.grid(True, alpha=0.25)

    ax2.semilogy(etas, np.maximum(err_f, 1e-16), "-", lw=1.2, label=r"SimTCAD $F_{1/2}$")
    ax2.semilogy(etas, np.maximum(err_inv, 1e-16), "--", lw=1.1, label=r"SimTCAD $F_{1/2}^{-1}$")
    ax2.semilogy(etas, np.maximum(err_ah, 1e-16), ":", lw=1.1, label=r"Aymerich-Humet (1981)")
    ax2.axhline(1e-6, color="red", ls="-.", lw=0.8, label=r"$10^{-6}$ target")
    ax2.set_xlabel(r"Reduced Fermi level $\eta$")
    ax2.set_ylabel("Relative Error")
    ax2.set_ylim(1e-16, 1e-1)
    ax2.set_title("(b) Accuracy vs Quadrature")
    ax2.legend(fontsize=5.5, frameon=True, loc="lower right")
    ax2.grid(True, alpha=0.25)

    g_ein = generalized_einstein_factor(etas[m_plot])
    gamma_p = f_ot[m_plot] / np.exp(etas[m_plot])
    ax3.plot(etas[m_plot], g_ein, "-", lw=1.3, label=r"$D/(\mu V_T) = F_{1/2}/F_{-1/2}$")
    ax3.plot(etas[m_plot], gamma_p, "--", lw=1.2, label=r"$\gamma(\eta) = F_{1/2}/e^\eta$")
    ax3.set_xlabel(r"Reduced Fermi level $\eta$")
    ax3.set_ylabel("Dimensionless Factor")
    ax3.set_title(r"(c) Generalized Einstein & $\gamma$")
    ax3.legend(fontsize=5.8, frameon=True)
    ax3.grid(True, alpha=0.25)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig1_fermi_integral_accuracy.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    return {
        "max_rel_err_f_half": float(np.max(err_f)),
        "max_rel_err_f_mhalf": float(np.max(err_fm)),
        "max_rel_err_inv_f_half": float(np.max(err_inv)),
        "max_rel_err_aymerich_humet": float(np.max(err_ah)),
        "max_rel_err_nilsson": float(np.max(err_nil)),
    }


def run_nondegenerate_validation() -> dict:
    """(a) Diode and MOSFET validation: Boltzmann unchanged, FD diff tiny at low doping."""
    mat = MaterialParams()
    # 1. Exact standard Si pn diode from run_validation.py (Na=1e16, Nd=1e16, L=2 um, constant mobility)
    m_diode = build_pn_diode_2d(length_um=2.0, height_um=0.5, junction_um=1.0, Na=1.0e16, Nd=1.0e16, nx_half=35, ny=5)
    vas = np.linspace(-0.5, 0.7, 25)
    diode_out = {}
    for stat in ("boltzmann", "fermi"):
        cfg = SolverConfig(mobility_model="constant", enable_srh=True, statistics=stat)
        s = DeviceSolver2D(m_diode, mat, cfg)
        s.solve_equilibrium()
        res = s.sweep_bias("anode", vas)
        I = np.array([r.currents["anode"] for r in res])
        n_id, _ = extract_diode_ideality(vas, np.abs(I), mat=mat)
        idx06 = int(np.argmin(np.abs(vas - 0.6)))
        diode_out[stat] = {
            "ideality": round(float(n_id), 6),
            "I_0p6V_A_per_cm": float(I[idx06]),
            "vas": vas.tolist(),
            "I": I.tolist(),
            "all_converged": all(r.converged for r in res),
        }

    # 2. Exact standard Si MOSFET from run_validation.py / test_diode_and_mosfet.py
    m_mos = build_mosfet_2d(
        L_gate_um=1.0, L_sd_um=0.5, H_si_um=0.8, t_ox_nm=15.0, xj_um=0.15,
        Na_sub=1.0e17, Nd_sd=1.0e19, workfunction_shift=-0.56,
        nx_sd=10, nx_ch=24, ny_si_surf=14, ny_si_bulk=8, ny_ox=4,
    )
    vgs = np.linspace(0.0, 2.0, 21)
    mos_out = {}
    for stat in ("boltzmann", "fermi"):
        cfg = SolverConfig(mobility_model="constant", enable_srh=True, statistics=stat)
        s = DeviceSolver2D(m_mos, mat, cfg)
        s.solve_equilibrium()
        s.solve_bias({"drain": 0.05, "gate": 0.0, "source": 0.0, "bulk": 0.0})
        res = s.sweep_bias("gate", vgs, fixed_biases={"drain": 0.05, "source": 0.0, "bulk": 0.0})
        Id = np.array([r.currents["drain"] for r in res])
        met = extract_mosfet_metrics(vgs, Id, Vd=0.05)
        mos_out[stat] = {
            "Vth_V": round(float(met.vth_extrap), 6),
            "SS_mV_dec": round(float(met.ss_mv_dec), 4),
            "Ion_A_per_cm": float(Id[-1]),
            "vgs": vgs.tolist(),
            "Id": Id.tolist(),
            "all_converged": all(r.converged for r in res),
        }

    # Fig 3
    apply_ieee_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.7), dpi=300)
    ax1.semilogy(vas, np.maximum(np.abs(diode_out["boltzmann"]["I"]), 1e-18), "o-", ms=3.0, lw=1.2, label="Boltzmann")
    ax1.semilogy(vas, np.maximum(np.abs(diode_out["fermi"]["I"]), 1e-18), "x--", ms=3.5, lw=1.1, label="Fermi-Dirac")
    ax1.set_xlabel("Anode Voltage $V_a$ (V)")
    ax1.set_ylabel(r"$|I|$ (A/cm)")
    ax1.set_title(r"(a) Si p–n Diode ($10^{16}\,\mathrm{cm}^{-3}$)")
    ax1.legend(fontsize=6.5, frameon=True)
    ax1.grid(True, alpha=0.25)

    ax2.semilogy(vgs, np.maximum(np.abs(mos_out["boltzmann"]["Id"]), 1e-18), "o-", ms=3.0, lw=1.2, label="Boltzmann")
    ax2.semilogy(vgs, np.maximum(np.abs(mos_out["fermi"]["Id"]), 1e-18), "x--", ms=3.5, lw=1.1, label="Fermi-Dirac")
    ax2.set_xlabel("Gate Voltage $V_g$ (V)")
    ax2.set_ylabel(r"$|I_d|$ (A/cm)")
    ax2.set_title("(b) Si NMOS Transfer ($V_d = 0.05$ V)")
    ax2.legend(fontsize=6.5, frameon=True)
    ax2.grid(True, alpha=0.25)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig3_nondegenerate_diode_mosfet.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    diode_rel_diff = abs(diode_out["fermi"]["I_0p6V_A_per_cm"] - diode_out["boltzmann"]["I_0p6V_A_per_cm"]) / diode_out["boltzmann"]["I_0p6V_A_per_cm"]
    mos_dvth_mV = (mos_out["fermi"]["Vth_V"] - mos_out["boltzmann"]["Vth_V"]) * 1e3
    return {
        "diode": {k: {kk: vv for kk, vv in v.items() if kk not in ("vas", "I")} for k, v in diode_out.items()},
        "diode_I0p6_rel_diff_pct": round(diode_rel_diff * 100.0, 5),
        "mosfet": {k: {kk: vv for kk, vv in v.items() if kk not in ("vgs", "Id")} for k, v in mos_out.items()},
        "mosfet_dvth_mV": round(mos_dvth_mV, 3),
    }


def run_degenerate_nplus_validation() -> dict:
    """(b) Heavily doped n+ equilibrium Fermi level vs exact F_{1/2}^{-1}(Nd/Nc) in Si & GaN."""
    mat_si = silicon_material(300.0)
    mat_gan = gan_material(300.0)
    vt = MaterialParams().V_T
    nds = np.logspace(17, 21, 9)

    rows_si, rows_gan = [], []
    for nd in nds:
        # Si resistor-like mesh (uniform n+ Nd)
        m_si = build_pn_diode_2d(length_um=0.5, height_um=0.2, Na=nd, Nd=nd, nx_half=5, ny=3)
        # Override to uniform n+ doping
        m_si.Nd = np.full_like(m_si.net_doping, nd)
        m_si.Na = np.zeros_like(m_si.net_doping)
        m_si.net_doping = m_si.Nd.copy()
        m_si.total_doping = m_si.Nd.copy()
        s_fd = DeviceSolver2D(m_si, config=SolverConfig(statistics="fermi", enable_incomplete_ionization=False))
        r_fd = s_fd.solve_equilibrium()
        ef_ec_fd = float(-r_fd.Ec[1, 5])  # E_F - E_c in eV (since E_F = 0)
        ef_ec_exact = float(vt * inv_fermi_half(nd / s_fd.node_Nc[0]))
        ef_ec_boltz = float(vt * math.log(nd / s_fd.node_Nc[0]))
        rows_si.append({
            "Nd_cm3": float(nd),
            "ef_minus_ec_fd_eV": round(ef_ec_fd, 6),
            "ef_minus_ec_exact_eV": round(ef_ec_exact, 6),
            "ef_minus_ec_boltz_eV": round(ef_ec_boltz, 6),
            "abs_err_eV": abs(ef_ec_fd - ef_ec_exact),
        })

        # GaN exact inversion check (Nc_GaN = 2.24e18 cm^-3 -> degenerate much earlier!)
        ef_ec_gan_exact = float(vt * inv_fermi_half(nd / mat_gan.Nc))
        ef_ec_gan_boltz = float(vt * math.log(nd / mat_gan.Nc))
        rows_gan.append({
            "Nd_cm3": float(nd),
            "ef_minus_ec_fd_eV": round(ef_ec_gan_exact, 6),
            "ef_minus_ec_boltz_eV": round(ef_ec_gan_boltz, 6),
            "diff_eV": round(ef_ec_gan_exact - ef_ec_gan_boltz, 6),
        })

    # Fig 2
    apply_ieee_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.7), dpi=300)
    ax1.semilogx(nds, [r["ef_minus_ec_fd_eV"] for r in rows_si], "o", ms=4.0, label="SimTCAD 2D (FD)")
    ax1.semilogx(nds, [r["ef_minus_ec_exact_eV"] for r in rows_si], "-", lw=1.2, label=r"Exact $V_T F_{1/2}^{-1}(N_D/N_c)$")
    ax1.semilogx(nds, [r["ef_minus_ec_boltz_eV"] for r in rows_si], "--", lw=1.2, label="Boltzmann")
    ax1.axhline(0.0, color="gray", ls=":", lw=0.8)
    ax1.axvline(mat_si.Nc, color="k", ls=":", lw=0.7, alpha=0.6)
    ax1.set_xlabel(r"Donor Concentration $N_D$ ($\mathrm{cm}^{-3}$)")
    ax1.set_ylabel(r"$E_F - E_c$ (eV)")
    ax1.set_title(r"(a) Heavily Doped $n^+$ Silicon")
    ax1.legend(fontsize=5.8, frameon=True)
    ax1.grid(True, alpha=0.25)

    ax2.semilogx(nds, [r["ef_minus_ec_fd_eV"] for r in rows_gan], "o-", ms=3.5, lw=1.2, label="Fermi-Dirac (GaN)")
    ax2.semilogx(nds, [r["ef_minus_ec_boltz_eV"] for r in rows_gan], "--", lw=1.2, label="Boltzmann (GaN)")
    ax2.axhline(0.0, color="gray", ls=":", lw=0.8)
    ax2.axvline(mat_gan.Nc, color="k", ls=":", lw=0.7, alpha=0.6)
    ax2.set_xlabel(r"Donor Concentration $N_D$ ($\mathrm{cm}^{-3}$)")
    ax2.set_ylabel(r"$E_F - E_c$ (eV)")
    ax2.set_title(r"(b) Heavily Doped $n^+$ GaN ($N_c \approx 2.2\times 10^{18}$)")
    ax2.legend(fontsize=5.8, frameon=True)
    ax2.grid(True, alpha=0.25)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig2_degenerate_nplus_fermi_level.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    return {
        "si_max_abs_err_eV": float(max(r["abs_err_eV"] for r in rows_si)),
        "si_rows": rows_si,
        "gan_rows": rows_gan,
    }


def run_gan_fd_validation() -> dict:
    """(c) GaN 1D 2DEG ns vs Ambacher (Boltzmann vs FD) & (d) 2D p-GaN HEMT Vth (Boltzmann vs FD)."""
    xs = [0.15, 0.20, 0.25, 0.30, 0.35]
    amb_rows = []
    cut_boltz = cut_fd = None
    for x in xs:
        m = build_gan_1d_cap(al_fraction=x, t_bar_nm=22.0, gate_workfunction_eV=5.15)
        algan = algan_material(x)
        phi_b = 5.15 - algan.chi

        r_b = DeviceSolver2D(m, config=SolverConfig(mobility_model="gan_2deg", statistics="boltzmann")).solve_equilibrium()
        r_f = DeviceSolver2D(m, config=SolverConfig(mobility_model="gan_2deg", statistics="fermi")).solve_equilibrium()

        ns_b = r_b.sheet_electron_density()
        ns_f = r_f.sheet_electron_density()
        ef_b = -float(np.min(r_b.Ec[:, m.nx // 2]))
        ef_f = -float(np.min(r_f.Ec[:, m.nx // 2]))
        ns_amb_0 = ambacher_2deg_ns(x, 22.0e-7, phi_b, E_F_eV=0.0)
        ns_amb_b = ambacher_2deg_ns(x, 22.0e-7, phi_b, E_F_eV=ef_b)
        ns_amb_f = ambacher_2deg_ns(x, 22.0e-7, phi_b, E_F_eV=ef_f)
        # Also Ambacher's own 2DEG self-consistent E_F(ns) formula (Ambacher 2000 Eq. 12: E_F ~ pi*hbar^2*ns/m*)
        # Here we report both Ambacher(E_F=0) and Ambacher(E_F=E_F_sim)
        amb_rows.append({
            "x": x,
            "ns_boltz_cm2": ns_b,
            "ns_fermi_cm2": ns_f,
            "ns_ambacher_ef0_cm2": ns_amb_0,
            "ns_ambacher_ef_boltz_cm2": ns_amb_b,
            "ns_ambacher_ef_fermi_cm2": ns_amb_f,
            "ef_boltz_eV": round(ef_b, 4),
            "ef_fermi_eV": round(ef_f, 4),
            "err_boltz_vs_amb_ef_pct": round((ns_b - ns_amb_b) / ns_amb_b * 100.0, 3),
            "err_fermi_vs_amb_ef_pct": round((ns_f - ns_amb_f) / ns_amb_f * 100.0, 3),
            "err_boltz_vs_amb_ef0_pct": round((ns_b - ns_amb_0) / ns_amb_0 * 100.0, 3),
            "err_fermi_vs_amb_ef0_pct": round((ns_f - ns_amb_0) / ns_amb_0 * 100.0, 3),
        })
        if abs(x - 0.25) < 1e-6:
            depth_nm = (m.y[-1] - m.y) * 1e7
            ord_d = np.argsort(depth_nm)
            cut_boltz = (depth_nm[ord_d], r_b.n[:, m.nx // 2][ord_d], r_b.Ec[:, m.nx // 2][ord_d])
            cut_fd = (depth_nm[ord_d], r_f.n[:, m.nx // 2][ord_d], r_f.Ec[:, m.nx // 2][ord_d])

    # (d) 2D p-GaN gate HEMT validation: exact same structure as scripts/run_gan_validation.py
    m_pg = build_gan_hemt_pgate_2d(
        al_fraction=0.16, t_bar_nm=14.0, t_pgan_nm=80.0, Na_pgan=1.5e19, E_A_mg=0.17,
        L_g_um=1.2, L_sg_um=1.0, L_gd_um=2.0, gate_kind="ohmic",
    )
    vgs = np.linspace(0.0, 3.0, 19)
    pg_out = {}
    for stat in ("boltzmann", "fermi"):
        cfg = SolverConfig(mobility_model="gan_2deg", enable_srh=True, max_newton_iter=50, max_bisect_depth=4, statistics=stat)
        s = DeviceSolver2D(m_pg, config=cfg)
        s.solve_equilibrium()
        s.solve_bias({"drain": 0.1})
        res_lin = s.sweep_bias("gate", vgs, fixed_biases={"drain": 0.1})
        id_lin = np.array([r.currents["drain"] for r in res_lin])
        met_lin = extract_hemt_metrics(vgs, id_lin, Vd=0.1, W_cm=m_pg.width)

        s.solve_equilibrium()
        s.sweep_bias("drain", [0.1, 0.5, 1.0, 2.0, 4.0, 7.0, 10.0], fixed_biases={"gate": 0.0})
        res_sat = s.sweep_bias("gate", vgs, fixed_biases={"drain": 10.0})
        id_sat = np.array([r.currents["drain"] for r in res_sat])
        met_sat = extract_hemt_metrics(vgs, id_sat, Vd=10.0, W_cm=m_pg.width)

        pg_out[stat] = {
            "Vd0p1": {
                "vth_1mA_mm_V": round(float(met_lin.vth_const_curr), 4),
                "vth_extrap_V": round(float(met_lin.vth_max_gm), 4),
                "ss_mV_dec": round(float(met_lin.ss_mv_dec), 2),
                "all_converged": all(r.converged for r in res_lin),
                "id_A_mm": (np.abs(id_lin) * 0.1).tolist(),
            },
            "Vd10": {
                "vth_1mA_mm_V": round(float(met_sat.vth_const_curr), 4),
                "vth_extrap_V": round(float(met_sat.vth_max_gm), 4),
                "ss_mV_dec": round(float(met_sat.ss_mv_dec), 2),
                "all_converged": all(r.converged for r in res_sat),
                "id_A_mm": (np.abs(id_sat) * 0.1).tolist(),
            },
        }

    # Fig 4
    apply_ieee_style()
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(9.6, 2.8), dpi=300)
    ax1.plot(xs, [r["ns_ambacher_ef_fermi_cm2"] / 1e12 for r in amb_rows], "k-", lw=1.2, label="Ambacher ($E_F$)")
    ax1.plot(xs, [r["ns_boltz_cm2"] / 1e12 for r in amb_rows], "s--", ms=3.5, lw=1.1, label="SimTCAD (Boltzmann)")
    ax1.plot(xs, [r["ns_fermi_cm2"] / 1e12 for r in amb_rows], "o-", ms=3.5, lw=1.2, label="SimTCAD (Fermi-Dirac)")
    ax1.set_xlabel("Al Mole Fraction $x$")
    ax1.set_ylabel(r"2DEG $n_s$ ($10^{12}\,\mathrm{cm}^{-2}$)")
    ax1.set_title("(a) 1D AlGaN/GaN 2DEG $n_s$")
    ax1.legend(fontsize=5.5, frameon=True)
    ax1.grid(True, alpha=0.25)

    if cut_boltz is not None and cut_fd is not None:
        m_top = cut_fd[0] <= 50.0
        ax2.semilogy(cut_boltz[0][m_top], np.maximum(cut_boltz[1][m_top], 1e12), "--", lw=1.2, label="Boltzmann")
        ax2.semilogy(cut_fd[0][m_top], np.maximum(cut_fd[1][m_top], 1e12), "-", lw=1.3, label="Fermi-Dirac")
        ax2.axvline(22.0, ls=":", lw=0.8, color="k", alpha=0.5)
        ax2.set_xlabel("Depth from Gate (nm)")
        ax2.set_ylabel(r"Electron Density $n$ ($\mathrm{cm}^{-3}$)")
        ax2.set_ylim(1e14, 2e20)
        ax2.set_title("(b) 2DEG Profile ($x=0.25$)")
        ax2.legend(fontsize=6.0, frameon=True)
        ax2.grid(True, alpha=0.25)

    ax3.semilogy(vgs, np.maximum(pg_out["boltzmann"]["Vd0p1"]["id_A_mm"], 1e-16), "--", lw=1.1, label="Boltz $V_d=0.1$ V")
    ax3.semilogy(vgs, np.maximum(pg_out["fermi"]["Vd0p1"]["id_A_mm"], 1e-16), "-", lw=1.3, label="FD $V_d=0.1$ V")
    ax3.semilogy(vgs, np.maximum(pg_out["boltzmann"]["Vd10"]["id_A_mm"], 1e-16), ":", lw=1.1, label="Boltz $V_d=10$ V")
    ax3.semilogy(vgs, np.maximum(pg_out["fermi"]["Vd10"]["id_A_mm"], 1e-16), "-.", lw=1.3, label="FD $V_d=10$ V")
    ax3.set_xlabel("Gate Voltage $V_g$ (V)")
    ax3.set_ylabel(r"$|I_d|$ (A/mm)")
    ax3.set_title("(c) p-GaN HEMT: Boltz vs FD")
    ax3.legend(fontsize=5.2, frameon=True, loc="lower right")
    ax3.grid(True, alpha=0.25)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig4_gan_2deg_and_pgate_fd.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    pg_summary = {
        stat: {
            vd: {k: v for k, v in d.items() if k != "id_A_mm"}
            for vd, d in sd.items()
        }
        for stat, sd in pg_out.items()
    }
    return {
        "ambacher_1d": amb_rows,
        "pgate_2d": pg_summary,
    }


def main() -> None:
    t0 = time.perf_counter()
    summary = {
        "math_accuracy": run_math_accuracy(),
        "nondegenerate": run_nondegenerate_validation(),
        "degenerate_nplus": run_degenerate_nplus_validation(),
        "gan_fd": run_gan_fd_validation(),
    }
    summary["elapsed_s"] = round(time.perf_counter() - t0, 2)
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
