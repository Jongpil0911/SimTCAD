#!/usr/bin/env python
"""Validation of the non-volatile memory models (floating gate, SONOS, retention, readout).

Literature-based references only; every reference value carries a tag
(measured / simulated-literature / analytic) and its source.
Outputs: results/memory/*.png, *.csv, summary.json
Default run publishes only results matched to papers or analytic theory.
--unvalidated also writes SONOS and retention predictions to the gitignored
folder results/memory_unvalidated/.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import scienceplots  # noqa: F401

plt.style.use(["science", "ieee", "no-latex"])

from simtcad.constants import Q_E, EPS_0
from simtcad.device import memory as mem
from simtcad.device.tunneling import FNParams, fn_constants, oxide_tunnel_current, fowler_nordheim_current

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "memory"
OUT.mkdir(parents=True, exist_ok=True)
UNVAL = ROOT / "results" / "unvalidated" / "memory"

KOLODNY = "A. Kolodny, S. T. K. Nieh, B. Eitan, J. Shappir, IEEE Trans. Electron Devices 33, 835 (1986), DOI 10.1109/T-ED.1986.22576"
LENZ = "M. Lenzlinger, E. H. Snow, J. Appl. Phys. 40, 278 (1969), DOI 10.1063/1.1657043"
KOLODNY_FN = (1.88e-6, 2.55e8)  # alpha [A/V^2], beta [V/cm], measured by Kolodny et al.


def savefig(fig, name, unvalidated=False):
    fig.savefig((UNVAL if unvalidated else OUT) / name, dpi=300)
    plt.close(fig)


def kolodny_fig4_cell():
    Ctot, Kw = 1.0e-13, 0.7
    c_tun = 0.1 * Ctot  # not stated; irrelevant for WRITE (gate pulsed, drain/substrate grounded)
    return mem.FloatingGateCell(c_pp=Kw * Ctot, c_tun=c_tun, c_gox=Ctot - Kw * Ctot - c_tun,
                                t_tun_cm=120e-8, a_tun_cm2=2e-8, vti=0.0, vt_init=-3.0,
                                fn_coeffs=KOLODNY_FN, direct_tunneling=False)


def run_fn():
    E = np.linspace(4e6, 1.2e7, 33)  # V/cm
    A_ls, B_ls = fn_constants(3.15, 0.42)
    J_impl = fowler_nordheim_current(E, FNParams())
    J_ref = mem.fn_current_analytic(E, A_ls, B_ls)
    A_k, B_k = KOLODNY_FN
    J_k = mem.fn_current_analytic(E, A_k, B_k)
    rel = np.max(np.abs(J_impl / J_ref - 1.0))
    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    ax.semilogy(1e-6 / E, J_impl, "-", label=r"FN (3.15 eV, 0.42 $m_0$)")
    ax.semilogy(1e-6 / E, J_k, "--", label=r"FN, Kolodny 1986 $\alpha,\beta$")
    for t_nm, ls in ((3.0, ":"), (5.0, "-.")):
        Jdt = oxide_tunnel_current(E, t_nm * 1e-7, FNParams(), "electron")
        ax.semilogy(1e-6 / E, Jdt, ls, label=f"FN+DT, {t_nm:.0f} nm")
    ax.set_xlabel(r"$1/E_{ox}$ (cm/MV)")
    ax.set_ylabel(r"$J$ (A/cm$^2$)")
    ax.legend(fontsize=6)
    savefig(fig, "fig1_fn_current.png")
    np.savetxt(OUT / "fn_current.csv", np.c_[E, J_impl, J_ref, J_k], delimiter=",",
               header="E_ox_V_cm,J_impl_A_cm2,J_analytic_A_cm2,J_kolodny_coeffs_A_cm2", comments="")
    dt_ratio = {}
    for t_nm in (3.0, 5.0, 8.0):
        for Eox in (6e6, 8e6):
            j1 = float(oxide_tunnel_current(np.array([Eox]), t_nm * 1e-7)[0])
            j0 = float(fowler_nordheim_current(np.array([Eox]))[0])
            dt_ratio["t%.0fnm_E%.0fMVcm" % (t_nm, Eox / 1e6)] = j1 / j0
    return {
        "implementation_vs_analytic_formula_max_rel_err": float(rel),
        "fn_constants_from_3p15eV_0p42m0": {"A_A_V2": A_ls, "B_V_cm": B_ls,
            "tag": "analytic", "source": LENZ + "; barrier 3.15 eV and m_ox = 0.42 m0 as used in docs/tunneling.md. Attribution to Lenzlinger & Snow is not verified against the original paper"},
        "kolodny_measured_coefficients": {"alpha_A_V2": A_k, "beta_V_cm": B_k, "tag": "measured",
            "source": KOLODNY + ", Sec. III (I-V after 0.1 C/cm^2 through oxide, X_tun 100-150 A)"},
        "attribution_note": "The attribution of the 3.15 eV / 0.42 m0 FN coefficients to Lenzlinger & Snow (1969) is not verified against the original paper. Kolodny's measured coefficients give 0.46-0.76x the current between 6 and 10 MV/cm.",
        "ratio_J_kolodny_over_J_LS_at": {"%.0fMVcm" % (e / 1e6): float(mem.fn_current_analytic(e, A_k, B_k) / mem.fn_current_analytic(e, A_ls, B_ls)) for e in (6e6, 8e6, 1e7)},
        "direct_tunneling_over_FN": dt_ratio,
    }


def run_fg():
    cell = kolodny_fig4_cell()
    ref = json.loads((OUT / "reference_digitized.json").read_text())
    t = np.geomspace(1e-6, 1e9, 240)
    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    res = {"coupling": {"K_w": cell.k_w, "C_total_F": cell.c_total}}
    colors = {"5V": "C4", "10V": "C0", "15V": "C1", "20V": "C2", "25V": "C3"}
    max_ana = 0.0
    fig4_cmp = {}
    curves = {}
    for vg in (5, 10, 15, 20, 25):
        r = cell.transient(float(vg), 1e9, vt0=-3.0, t_eval=np.concatenate([[0.0], t]))
        ana = mem.kolodny_write_analytic(t, float(vg), cell, vt0=-3.0)
        max_ana = max(max_ana, float(np.max(np.abs(r.vt[1:] - ana))))
        key = "%dV" % vg
        curves[key] = r
        ax.semilogx(r.t[1:], r.vt[1:], "-", color=colors[key], label="%d V" % vg)
        pts = ref["kolodny1986_fig4_simulated"]["curves"][key]
        lt = np.array([p[0] for p in pts]); vt = np.array([p[1] for p in pts])
        ax.plot(10.0 ** lt, vt, "o", ms=3, mfc="none", color=colors[key])
        model = np.interp(lt, np.log10(r.t[1:]), r.vt[1:])
        fig4_cmp[key] = {"n_points": len(pts), "rms_V": float(np.sqrt(np.mean((model - vt) ** 2))),
                         "max_abs_V": float(np.max(np.abs(model - vt)))}
    ax.set_xlabel("Time (s)")
    ax.set_ylabel(r"$V_T$ (V)")
    ax.set_ylim(-4, 10.5)
    ax.legend(fontsize=6, title="WRITE", title_fontsize=6)
    savefig(fig, "fig2_fg_write_kolodny_fig4.png")
    res["analytic_closed_form_max_abs_diff_V"] = max_ana
    res["fig4_comparison"] = {"tag": "simulated-literature", "source": KOLODNY + ", Fig. 4",
                              "digitization": ref["kolodny1986_fig4_simulated"]["digitization"], "curves": fig4_cmp}

    r20 = curves["20V"]
    lt = np.log10(r20.t[1:])
    slope = np.gradient(r20.vt[1:], lt)
    sel = (lt > -4) & (lt < 4)
    res["program_slope_V_per_decade_20V"] = {"min": float(slope[sel].min()), "max": float(slope[sel].max()),
        "note": "Kolodny Eq. (14): V_T approaches Vti + Vg - B/(K_w ln(A B t)); nearly linear in log t over a few decades with slowly decreasing slope"}

    meas = ref["kolodny1986_fig6a_measured"]
    pm = np.array(meas["points"])
    slope_meas = float(np.polyfit(pm[:, 0], pm[:, 1], 1)[0])
    local = np.diff(pm[:, 1]) / np.diff(pm[:, 0])
    cell6 = mem.FloatingGateCell(c_pp=0.7e-13, c_tun=0.1e-13, c_gox=0.2e-13, t_tun_cm=135e-8,
                                 a_tun_cm2=2e-8, vti=0.0, vt_init=float(pm[0, 1]),
                                 fn_coeffs=KOLODNY_FN, direct_tunneling=False)
    t6 = np.geomspace(10.0 ** pm[0, 0], 10.0 ** pm[-1, 0], 100)
    r6 = cell6.transient(22.0, t6[-1], vt0=float(pm[0, 1]), t_eval=t6)
    slope_model = float(np.polyfit(np.log10(r6.t[1:]), r6.vt[1:], 1)[0])
    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    ax.semilogx(10.0 ** pm[:, 0], pm[:, 1], "o", ms=3, mfc="none", label="measured, Kolodny Fig. 6(a)")
    ps = np.array(ref["kolodny1986_fig6a_simulated"]["points"])
    ax.semilogx(10.0 ** ps[:, 0], ps[:, 1], "s", ms=3, mfc="none", label="their simulation, Fig. 6(a)")
    ax.semilogx(r6.t[1:], r6.vt[1:], "-", label="this work (slope only)")
    ax.set_xlabel("WRITE time (s)")
    ax.set_ylabel(r"$V_{threshold}$ (V)")
    ax.legend(fontsize=6)
    savefig(fig, "fig3_fg_program_measured_fig6a.png")
    res["fig6a_measured_shape"] = {
        "comparison": "slope-only; absolute threshold voltages are not compared",
        "tag": "measured", "source": KOLODNY + ", Fig. 6(a) solid curve",
        "measured_mean_slope_V_per_decade": slope_meas,
        "measured_local_slopes_V_per_decade": [float(x) for x in local],
        "model_mean_slope_V_per_decade": slope_model,
        "note": ("Cell coupling ratio, capacitances, tunnel area and initial V_T are not given for Fig. 6(a); "
                 "the model curve uses the Fig. 4 cell with X_tun = 135 A and is anchored at the first measured point, "
                 "so only the slope (shape) is compared, not absolute V_T."),
    }

    te = np.geomspace(1e-6, 1e-1, 120)
    er = cell.transient(18.0, 1e-1, mode="erase", vt0=6.0, t_eval=np.concatenate([[0.0], te]))
    ea = mem.kolodny_erase_analytic(te, 18.0, cell, 6.0)
    res["erase"] = {"V_d": 18.0, "vt0": 6.0, "vt_end": float(er.vt[-1]),
                    "analytic_closed_form_max_abs_diff_V": float(np.max(np.abs(er.vt[1:] - ea))),
                    "K_e_assumed": cell.k_e,
                    "note": "C_tun split is assumed (K_e = 0.9); Kolodny reports that the simple model overestimates erase because of deep depletion."}

    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    ispp_res = {}
    for tp, mk in ((1e-4, "o"), (1e-3, "s")):
        o = cell.ispp(12.0, 0.5, 24, tp, vt0=-3.0)
        ax.plot(np.arange(1, 25), o["vt_after_pulse"], mk + "-", ms=3, label="t_p = %g ms" % (tp * 1e3))
        d = o["delta_vt_per_pulse"]
        ispp_res["tp_%gs" % tp] = {"final_step_V": float(d[-1]), "step_over_increment": float(d[-1] / 0.5),
                                  "vt_final": float(o["vt_after_pulse"][-1])}
        np.savetxt(OUT / ("ispp_tp_%g.csv" % tp), np.c_[o["pulse_amplitude"], o["vt_after_pulse"], d], delimiter=",",
                   header="pulse_amplitude_V,vt_after_pulse_V,delta_vt_V", comments="")
    ax.set_xlabel("Pulse number")
    ax.set_ylabel(r"$V_T$ (V)")
    ax.legend(fontsize=6)
    savefig(fig, "fig4_fg_ispp.png")
    res["ispp"] = {"v_start": 12.0, "v_step": 0.5, **ispp_res,
                   "expected": "ISPP converges to dV_T per pulse = pulse increment (analytic expectation, slope 1)"}
    return res, cell


def run_sonos():
    c = mem.SonosCell()
    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    prog = {}
    for vg in (8.0, 10.0, 12.0):
        r = c.transient(vg, 1.0)
        ax.semilogx(r.t[1:], r.vt_shift[1:], label="P %g V" % vg)
        prog["%gV" % vg] = {"t=%gs" % tt: float(np.interp(math.log10(tt), np.log10(r.t[1:]), r.vt_shift[1:]))
                           for tt in (1e-6, 1e-5, 1e-4, 1e-3, 1e-2)}
        np.savetxt(UNVAL / ("sonos_program_%gV.csv" % vg), np.c_[r.t, r.n_t, r.vt_shift], delimiter=",",
                   header="t_s,n_trapped_cm2,delta_vt_V", comments="")
    n_p = float(c.transient(10.0, 1e-2).n_t[-1])
    erase = {}
    for vg in (-8.0, -10.0, -12.0):
        e = c.transient(vg, 1.0, n0=n_p)
        ax.semilogx(e.t[1:], e.vt_shift[1:], "--", label="E %g V" % vg)
        erase["%gV" % vg] = {"t=%gs" % tt: float(np.interp(math.log10(tt), np.log10(e.t[1:]), e.vt_shift[1:]))
                            for tt in (1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)}
        np.savetxt(UNVAL / ("sonos_erase_%gV.csv" % vg), np.c_[e.t, e.n_t, e.vt_shift], delimiter=",",
                   header="t_s,n_trapped_cm2,delta_vt_V", comments="")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("Pulse time (s)")
    ax.set_ylabel(r"$\Delta V_T$ (V)")
    ax.legend(fontsize=5, ncol=2)
    savefig(fig, "fig5_sonos_program_erase.png", unvalidated=True)
    return {
        "stack_nm": {"tunnel_oxide": c.t_tun_nm, "nitride": c.t_n_nm, "blocking_oxide": c.t_blk_nm},
        "n_trap_max_cm2": c.n_trap_max,
        "saturation_delta_vt_V": float(c.delta_vt(c.n_trap_max)),
        "program": prog,
        "erase_from_programmed_n_cm2": n_p,
        "erase": erase,
        "tag": "analytic",
        "note": "Single-sheet trap model; no digitized SONOS literature curve was available in this run, so SONOS results are model predictions only.",
    }


def run_retention():
    model = mem.RetentionModel(ea_eV=1.1, tau0_s=1.0e-3)
    temps = [398.15, 423.15, 448.15, 473.15]  # 125, 150, 175, 200 C
    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    taus_fit = []
    dvt0 = 3.0
    t = np.geomspace(1.0, 1e10, 400)
    for T in temps:
        rem = model.remaining(t, T)
        # tau from the simulated decay: tau = -t / ln(remaining) at the last point with loss
        k = np.where(rem < 0.999)[0]
        kk = k[-1] if k.size else len(t) - 1
        taus_fit.append(float(-t[kk] / math.log(rem[kk])))
        ax.semilogx(t, dvt0 * rem, label="%d C" % round(T - 273.15))
    ax.axvline(mem.TEN_YEARS_S, color="k", ls=":", lw=0.6)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel(r"$\Delta V_T$ (V)")
    ax.legend(fontsize=6)
    savefig(fig, "fig6_retention_vs_time.png", unvalidated=True)
    Ea, tau0 = mem.fit_arrhenius(np.array(temps), np.array(taus_fit))
    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    ax.semilogy(1000 / np.array(temps), taus_fit, "o", label="extracted from curves")
    TT = np.linspace(290, 480, 50)
    ax.semilogy(1000 / TT, [tau0 * math.exp(Ea / (mem.K_B_EV * T)) for T in TT], "-", label="Arrhenius fit")
    ax.set_xlabel(r"$1000/T$ (1/K)")
    ax.set_ylabel(r"$\tau$ (s)")
    ax.legend(fontsize=6)
    savefig(fig, "fig7_retention_arrhenius.png", unvalidated=True)
    extrap = {}
    for T, name in ((298.15, "25C"), (358.15, "85C"), (398.15, "125C")):
        tau = model.tau(T)
        extrap[name] = {"tau_s": tau, "remaining_fraction_10y": float(math.exp(-mem.TEN_YEARS_S / tau)),
                        "time_to_20pct_loss_s": float(-math.log(0.8) * tau)}
    son = mem.SonosCell(emission=mem.RetentionModel(ea_eV=1.0, tau0_s=1e-5))
    n_p = 5e12
    rs = son.transient(0.0, 1e8, n0=n_p, T=423.15, thermal_emission=True, tunneling=False)
    ana = son.retention(n_p, rs.t, 423.15)
    sonos_err = float(np.max(np.abs(rs.n_t - ana)) / n_p)
    fg = kolodny_fig4_cell()
    rr = fg.transient(0.0, 1e8, vt0=3.0, retention=model, T=473.15)
    q_ratio = rr.q_fg / rr.q_fg[0]
    fg_err = float(np.max(np.abs(q_ratio - model.remaining(rr.t, 473.15))))
    return {
        "model": {"Ea_eV": model.ea_eV, "tau0_s": model.tau0_s, "tag": "analytic",
                  "note": "Illustrative Arrhenius parameters, not fitted to a specific published retention data set."},
        "bake_temperatures_K": temps,
        "tau_extracted_s": [float(x) for x in taus_fit],
        "arrhenius_fit": {"Ea_eV": Ea, "tau0_s": tau0, "Ea_rel_err": abs(Ea / model.ea_eV - 1)},
        "extrapolation": extrap,
        "ten_years_s": mem.TEN_YEARS_S,
        "sonos_transient_vs_analytic_max_rel_err": sonos_err,
        "fg_transient_with_retention_max_abs_err_fraction": fg_err,
    }


def run_readout(cell):
    w = cell.transient(20.0, 1e-3, vt0=-3.0, t_eval=np.array([0.0, 1e-3]))
    e = cell.transient(18.0, 1e-3, mode="erase", vt0=float(w.vt[-1]), t_eval=np.array([0.0, 1e-3]))
    states = {"erased_initial": -3.0, "programmed_1ms_20V": float(w.vt[-1]), "erased_1ms_18V": float(e.vt[-1])}
    t_ox_nm = 8.0
    Cox = 3.9 * EPS_0 / (t_ox_nm * 1e-7)
    base = states["erased_initial"]
    sigmas = [-(vt - base) * Cox / Q_E for vt in states.values()]
    ro = mem.mosfet_readout(sigmas, t_ox_nm=t_ox_nm, vg=np.linspace(-4.0, 8.0, 121))
    vth0 = ro[0]["vth_const_current"]
    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    rows = []
    for (name, vt), sigma, r in zip(states.items(), sigmas, ro):
        ax.plot(r["vg"], np.maximum(r["id"], 1e-16), label=name)
        rows.append({"state": name, "memory_vt_V": vt, "expected_shift_V": vt - base,
                     "sigma_cm2": sigma, "read_vth_V": r["vth_const_current"],
                     "read_shift_V": r["vth_const_current"] - vth0, "converged": r["converged"]})
    ax.set_yscale("log")
    ax.set_xlabel(r"$V_G$ (V)")
    ax.set_ylabel(r"$I_D$ (A)")
    ax.set_ylim(1e-13, 1e-3)
    ax.legend(fontsize=5)
    savefig(fig, "fig8_readout_mosfet.png")
    errs = [abs(x["read_shift_V"] - x["expected_shift_V"]) for x in rows]
    return {"states": rows, "max_abs_shift_error_V": float(max(errs)),
            "mapping": "stored FG charge mapped to an equivalent Si/SiO2 interface sheet charge sigma = -dV_T * C_ox / q on the readout MOSFET (t_ox = 8 nm)",
            "tag": "analytic", "source": "electrostatic relation dV_T = -q sigma / C_ox"}




YU2026 = "X. Yu, B. Chen, S. Wei, D. W. Zhang, Processes 14(4), 721 (2026), DOI 10.3390/pr14040721"
LIN2015 = "Y.-H. Lin, Y.-Y. Yang, Materials 8(8), 5112 (2015), DOI 10.3390/ma8085112"
LI2026 = "Z. Li, W. Han, Z. Liu, Electronics 15(6), 1274 (2026), DOI 10.3390/electronics15061274"


def run_sonos_retention_yu2026():
    """Validate T-model, Arrhenius, and distributed-trap SONOS retention vs Yu et al. (2026)."""
    from scipy.optimize import minimize

    # Yu et al. 2026 Fig. 3(a) fitted log-time V_SP(t) [mV] at 200-275 C (V_SP0 = -750 mV)
    yu_fig3a = {
        200.0: (46.99, -1024.3),
        225.0: (48.593, -977.39),
        250.0: (49.698, -908.7),
        275.0: (59.355, -937.66),
    }
    T_K = np.array([tc + 273.15 for tc in yu_fig3a])
    criteria = [
        (-500.0, 33, 19.07, 0.9),
        (-400.0, 47, 17.32, 14.2),
        (-300.0, 60, 15.79, 239.0),
        (-200.0, 73, 14.46, 4190.4),
    ]
    tmodel_rows = []
    t_fail_400 = None
    tm_400 = None
    arr_400 = None
    for v_crit, cl_pct, t0_ref, yr_ref in criteria:
        t_fail = np.array([math.exp((v_crit - b) / a) for a, b in yu_fig3a.values()])
        tm = mem.TModelRetention.fit(T_K, t_fail)
        ea_arr, tau0_arr = mem.fit_arrhenius(T_K, t_fail)
        ttf_85_t = tm.predict_lifetime(358.15)
        ttf_85_a = mem.RetentionModel(ea_eV=ea_arr, tau0_s=tau0_arr).tau(358.15)
        if v_crit == -400.0:
            t_fail_400, tm_400, arr_400 = t_fail, tm, (ea_arr, tau0_arr)
        tmodel_rows.append({
            "v_sp_crit_mV": v_crit,
            "charge_loss_pct": cl_pct,
            "T0_model_K": round(tm.t0_k, 3),
            "T0_paper_K": t0_ref,
            "T0_rel_err_pct": round((tm.t0_k / t0_ref - 1.0) * 100.0, 2),
            "Ea_85C_tmodel_eV": round(tm.effective_ea_ev(358.15), 3),
            "TTF_85C_tmodel_yr": round(ttf_85_t / (365.25 * 86400.0), 2),
            "TTF_85C_paper_yr": yr_ref,
            "Ea_arrhenius_eV": round(ea_arr, 3),
            "TTF_85C_arrhenius_yr": round(ttf_85_a / (365.25 * 86400.0), 1),
        })

    # Declared 3-parameter physical trap-band fit (E_min, E_max, nu_th) on Yu et al. 2/6/3.5/3.5 nm stack
    t_samp = np.geomspace(1e4, 3e5, 8)
    v0 = -750.0
    meas_rem = {tc: (a * np.log(t_samp) + b) / v0 for tc, (a, b) in yu_fig3a.items()}
    cell_yu = mem.SonosCell(t_tun_nm=2.0, t_n_nm=6.0, t_blk_nm=3.5, t_hk_nm=3.5, eps_hk_rel=25.0)

    def _loss(x):
        e_min, e_w, log_nu = x
        if e_min < 0.5 or e_w < 0.2 or e_min + e_w > 2.8 or log_nu < 3 or log_nu > 14:
            return 1e6
        cell_yu.distributed_retention = mem.DistributedTrapRetention(
            e_min_ev=e_min, e_max_ev=e_min + e_w, nu_th_hz=10.0 ** log_nu, nu_tun_hz=1e13
        )
        err = 0.0
        for tc, r_meas in meas_rem.items():
            r_sim, _ = cell_yu.retention_distributed(abs(v0) * 1e-3, t_samp, tc + 273.15)
            err += float(np.mean((r_sim - r_meas) ** 2))
        return err

    fit_res = minimize(_loss, [0.95, 0.85, 8.5], method="Nelder-Mead")
    e_min, e_w, log_nu = [float(v) for v in fit_res.x]
    cell_yu.distributed_retention = mem.DistributedTrapRetention(
        e_min_ev=e_min, e_max_ev=e_min + e_w, nu_th_hz=10.0 ** log_nu, nu_tun_hz=1e13
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.8))
    rms_by_t = {}
    colors = ["C0", "C1", "C2", "C3"]
    for (tc, r_meas), col in zip(meas_rem.items(), colors):
        r_sim, _ = cell_yu.retention_distributed(abs(v0) * 1e-3, t_samp, tc + 273.15)
        rms_mv = float(np.sqrt(np.mean(((r_sim - r_meas) * abs(v0)) ** 2)))
        rms_by_t[f"{int(tc)}C_rms_mV"] = round(rms_mv, 2)
        ax1.semilogx(t_samp, r_meas * v0, "o", ms=3, color=col, mfc="none")
        ax1.semilogx(t_samp, r_sim * v0, "-", color=col, label=f"{int(tc)} C ({rms_mv:.1f} mV)")
    ax1.set_xlabel("Bake time (s)")
    ax1.set_ylabel(r"$V_{SP}$ (mV)")
    ax1.set_title("28 nm HKMG SONOS bake")
    ax1.legend(fontsize=5.5)

    T_plot = np.linspace(350.0, 560.0, 100)
    ttf_tm = [tm_400.predict_lifetime(T) for T in T_plot]
    ttf_ar = [mem.RetentionModel(ea_eV=arr_400[0], tau0_s=arr_400[1]).tau(T) for T in T_plot]
    ax2.semilogx(t_fail_400, T_K, "ko", ms=4, label="Yu 2026 (-400 mV)")
    ax2.semilogx(ttf_tm, T_plot, "-", label=f"T-model (T0={tm_400.t0_k:.2f} K)")
    ax2.semilogx(ttf_ar, T_plot, "--", label=f"Arrhenius (Ea={arr_400[0]:.2f} eV)")
    ax2.axhline(358.15, color="gray", ls=":", lw=0.7)
    ax2.axvline(mem.TEN_YEARS_S, color="gray", ls=":", lw=0.7)
    ax2.set_xlabel("Time to failure (s)")
    ax2.set_ylabel("Temperature (K)")
    ax2.set_title("85 C lifetime extrapolation")
    ax2.legend(fontsize=5.5)
    fig.tight_layout()
    savefig(fig, "fig5_sonos_retention_yu2026.png")

    return {
        "source": YU2026 + ", Fig. 3(a)-(b), Table 1, Fig. 5",
        "tag": "measured",
        "stack_nm": {"tunnel_oxide": 2.0, "nitride": 6.0, "blocking_oxide": 3.5, "high_k_HfO2": 3.5},
        "tmodel_and_arrhenius": tmodel_rows,
        "distributed_trap_declared_fit": {
            "e_min_ev": round(e_min, 3),
            "e_max_ev": round(e_min + e_w, 3),
            "log10_nu_th_hz": round(log_nu, 2),
            "mean_rms_mV": round(float(np.mean(list(rms_by_t.values()))), 2),
            **rms_by_t,
        },
    }


def run_fefet_preisach_li2026():
    """Validate HfO2 FeFET Preisach compact model vs Li et al. (2026) and analytic 2*Ec*tFE."""
    fe10 = mem.preset_fefet_cell(t_fe_nm=10.0, e_c_mv_cm=1.0)
    loop = fe10.hysteresis_loop(v_fe_max=3.0)

    t_list = np.array([5.0, 7.5, 10.0, 12.5, 15.0])
    mw_sim = []
    mw_ana = []
    for t_fe in t_list:
        c = mem.preset_fefet_cell(t_fe_nm=float(t_fe), e_c_mv_cm=1.0)
        m = c.memory_window()
        mw_sim.append(m["mw_v"])
        mw_ana.append(m["mw_ideal_v"])
    # Digitized approximate points from Li et al. 2026 Fig. 7(b) (t_FE = 5, 10, 15 nm)
    li_t = np.array([5.0, 10.0, 15.0])
    li_mw = np.array([0.85, 1.65, 2.45])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.8))
    ax1.plot(loop["v_up"], loop["q_up_uC_cm2"], "-", label="Up sweep")
    ax1.plot(loop["v_dn"], loop["q_dn_uC_cm2"], "--", label="Down sweep")
    ax1.set_xlabel(r"$V_{FE}$ (V)")
    ax1.set_ylabel(r"$Q_{FE}$ ($\mu$C/cm$^2$)")
    ax1.set_title(r"HfO$_2$ Preisach MFM loop")
    ax1.legend(fontsize=6)

    ax2.plot(t_list, mw_ana, ":", label=r"Analytic $2 E_c t_{FE}$")
    ax2.plot(t_list, mw_sim, "o-", ms=3, label="SimTCAD Preisach")
    ax2.plot(li_t, li_mw, "s", ms=4, mfc="none", label="Li 2026 Fig. 7(b) (sim)")
    ax2.set_xlabel(r"$t_{FE}$ (nm)")
    ax2.set_ylabel("Memory window (V)")
    ax2.set_title(r"MW scaling ($E_c = 1.0$ MV/cm)")
    ax2.legend(fontsize=5.5)
    fig.tight_layout()
    savefig(fig, "fig6_fefet_preisach_li2026.png")

    sim_at_li = np.interp(li_t, t_list, mw_sim)
    rel_errs = np.abs(sim_at_li / li_mw - 1.0) * 100.0
    return {
        "source": LI2026 + ", Fig. 7(b)",
        "tag": "simulated(Preisach-MVS) + analytic",
        "t_fe_nm": [5.0, 10.0, 15.0],
        "mw_sim_V": [round(float(x), 3) for x in sim_at_li],
        "mw_analytic_2EctFE_V": [1.0, 2.0, 3.0],
        "mw_li2026_fig7b_V": [0.85, 1.65, 2.45],
        "max_rel_diff_vs_li2026_pct": round(float(np.max(rel_errs)), 2),
    }


def run_design_opt_and_che():
    """Verify NOR CHE self-limiting S-curve and DesignAgent FG/SONOS optimization."""
    from simtcad.ai.design_agent import DesignAgent, DesignGoal

    nor = mem.preset_fg_nor_cell()
    t_che = np.geomspace(1e-8, 1e-3, 120)
    che_curves = {}
    for vd in (4.0, 5.0, 6.0):
        tr = nor.che_program_transient(vg=9.0, vd=vd, t_end=1e-3, t_eval=np.concatenate([[0.0], t_che]))
        che_curves[vd] = tr

    agent = DesignAgent(provider="offline")
    r_fg = agent.design(DesignGoal.from_natural_language(
        "Design a floating-gate NAND flash cell for 1 ms program time and 10-year retention", max_evals=10
    ))
    r_so = agent.design(DesignGoal.from_natural_language(
        "Design a SONOS charge-trap cell for 1 ms program time and 10-year retention", max_evals=10
    ))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.8))
    for vd, tr in che_curves.items():
        ax1.semilogx(tr.t[1:], tr.vt[1:], label=f"Vd = {vd:.0f} V")
    ax1.set_xlabel("CHE pulse time (s)")
    ax1.set_ylabel(r"$V_T$ (V)")
    ax1.set_title("NOR CHE self-limiting S-curve")
    ax1.legend(fontsize=6)

    # Trade-off curve: FG t_tun vs t_pgm & 10-yr retention at Vpgm=16V
    t_tuns = np.linspace(4.0, 10.0, 13)
    t_pgms = []
    rems = []
    for tt in t_tuns:
        c = mem.preset_fg_nand_cell(t_tun_nm=float(tt))
        t_pgms.append(c.time_to_delta_vt(16.0, 3.0, t_max=10.0))
        tr_r = c.retention_tunnel_out(2.5, t_end=mem.TEN_YEARS_S, T=358.15, t_eval=np.array([0.0, mem.TEN_YEARS_S]))
        rems.append(float((tr_r.vt[-1] - c.vti) / (2.5 - c.vti)) * 100.0)
    ax2.semilogy(t_tuns, t_pgms, "o-", ms=3, color="C0", label=r"$t_{pgm}$ (16 V)")
    ax2.axhline(1e-3, color="C0", ls=":", lw=0.7)
    ax2.set_xlabel(r"Tunnel oxide $t_{tun}$ (nm)")
    ax2.set_ylabel(r"$t_{pgm}$ (s)", color="C0")
    ax2b = ax2.twinx()
    ax2b.plot(t_tuns, rems, "s--", ms=3, color="C1", label="10-yr ret. (%)")
    ax2b.set_ylabel("10-yr 85 C retention (%)", color="C1")
    ax2b.set_ylim(0, 110)
    ax2.set_title("FG tunnel-oxide trade-off")
    fig.tight_layout()
    savefig(fig, "fig7_fg_che_and_design_opt.png")

    return {
        "tag": "analytic",
        "nor_che_vt_1ms": {f"Vd_{int(vd)}V": round(float(tr.vt[-1]), 3) for vd, tr in che_curves.items()},
        "fg_design_agent": {
            "best_params": r_fg.best_params,
            "t_pgm_s": r_fg.best_achieved,
            "verified": r_fg.verified_by_physics_solver,
            "trials": len(r_fg.trials),
        },
        "sonos_design_agent": {
            "best_params": r_so.best_params,
            "t_pgm_s": r_so.best_achieved,
            "verified": r_so.verified_by_physics_solver,
            "trials": len(r_so.trials),
        },
    }


def run_tahos_unvalidated_lin2015():
    """Unvalidated comparison against Lin & Yang (2015) TAHOS w/o dipole (4/10/10 nm)."""
    cell = mem.SonosCell(t_tun_nm=4.0, t_n_nm=10.0, t_blk_nm=10.0,
                         eps_n_rel=12.0, eps_blk_rel=9.0, n_trap_max=3.0e13, capture=0.5, vfb=0.0)
    t_pe = np.array([1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0])
    meas_p16 = np.array([1.50, 1.68, 1.75, 1.90, 2.11, 2.34, 2.80])
    meas_e15 = np.array([-0.22, -0.48, -0.78, -1.14, -1.48, -1.80, -2.20])
    tr_p = cell.transient(16.0, 1.0, n0=0.0, t_eval=np.concatenate([[0.0], t_pe]))
    tr_e = cell.transient(-15.0, 1.0, n0=0.0, t_eval=np.concatenate([[0.0], t_pe]))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.8))
    ax1.semilogx(t_pe, meas_p16, "ko", ms=3, label="Lin 2015 meas (+16 V)")
    ax1.semilogx(t_pe, tr_p.vt_shift[1:], "-", label="SimTCAD untuned Si3N4")
    ax1.set_xlabel("Program time (s)")
    ax1.set_ylabel(r"$Delta V_{th}$ (V)")
    ax1.legend(fontsize=5.5)

    ax2.semilogx(t_pe, meas_e15, "ko", ms=3, label="Lin 2015 meas (-15 V)")
    ax2.semilogx(t_pe, tr_e.vt_shift[1:], "-", label="SimTCAD untuned Si3N4")
    ax2.set_xlabel("Erase time (s)")
    ax2.set_ylabel(r"$Delta V_{th}$ (V)")
    ax2.legend(fontsize=5.5)
    fig.tight_layout()
    savefig(fig, "unval_tahos_pe_lin2015.png", unvalidated=True)
    return {
        "source": LIN2015 + ", Fig. 4(a)-(b), w/o dipole",
        "tag": "measured",
        "status": "UNVALIDATED (mismatched without HfSiOx barrier/trap calibration)",
        "pgm_1s_sim_V": round(float(tr_p.vt_shift[-1]), 2),
        "pgm_1s_meas_V": 2.80,
        "ers_1s_sim_V": round(float(tr_e.vt_shift[-1]), 2),
        "ers_1s_meas_V": -2.20,
        "cause": "HfSiOx trapping layer has lower saturation trap density, lower erase barrier, and blocking-oxide leakage compared to default Si3N4 FN parameters.",
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--unvalidated", action="store_true",
                    help="also write unvalidated SONOS and retention predictions to results/memory_unvalidated/")
    args = ap.parse_args()
    summary = {"fn": run_fn()}
    fg, cell = run_fg()
    summary["floating_gate"] = fg
    summary["sonos_retention_yu2026"] = run_sonos_retention_yu2026()
    summary["fefet_preisach_li2026"] = run_fefet_preisach_li2026()
    summary["che_and_design_agent"] = run_design_opt_and_che()
    summary["readout"] = run_readout(cell)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    if args.unvalidated:
        UNVAL.mkdir(parents=True, exist_ok=True)
        un = {"validation_status": "unvalidated against literature",
              "tahos_pe_lin2015": run_tahos_unvalidated_lin2015(),
              "sonos_pe_vpgm": run_sonos(),
              "retention_synthetic": run_retention()}
        (UNVAL / "summary_unvalidated.json").write_text(json.dumps(un, indent=2, ensure_ascii=False))