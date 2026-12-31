"""4H-SiC validation: material, incomplete ionization, mobility, drift-diode BV, MOSFET Dit.

Usage: PYTHONPATH=src python scripts/validate_sic.py [part]
part: material | bv_analytic | bv_num | pt | mos | all
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import scienceplots  # noqa: F401
import matplotlib.pyplot as plt

plt.style.use(["science", "ieee", "no-latex"])

from simtcad.constants import EPS_0, Q_E
from simtcad.device.sic import (
    KIMOTO_ECRIT_NPT, baliga_sic_bv_npt, baliga_sic_ecrit, build_sic_drift_diode,
    build_sic_mosfet_2d, kimoto_bv_npt, sic_bv_analytic, sic_bv_numerical,
)
from simtcad.device.solver2d import DeviceSolver2D, SolverConfig
from simtcad.materials_sic import (
    aluminium_ionized_fraction, caughey_thomas_sic, nitrogen_ionized_fraction, sic4h_material,
)

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "sic")
os.makedirs(OUT, exist_ok=True)


def pct(a, b):
    return 100.0 * (a - b) / b


def part_material():
    m = sic4h_material()
    rows = []
    for Nd in np.logspace(14, 19, 26):
        n2, f2 = nitrogen_ionized_fraction(Nd)
        n1, f1 = nitrogen_ionized_fraction(Nd, two_site=False)
        rows.append((Nd, f2, f1, n2))
    rows = np.array(rows)
    arows = []
    for Na in np.logspace(14, 19, 26):
        p, f = aluminium_ionized_fraction(Na)
        arows.append((Na, f, p))
    arows = np.array(arows)
    np.savetxt(os.path.join(OUT, "incomplete_ionization.csv"), rows, delimiter=",",
               header="Nd_cm-3,ionized_fraction_two_site_N,ionized_fraction_single_65meV,n_cm-3", comments="")
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    ax.semilogx(rows[:, 0], 100 * rows[:, 1], label=r"N two-site (61/126 meV)")
    ax.semilogx(rows[:, 0], 100 * rows[:, 2], "--", label=r"N single level 65 meV")
    ax.semilogx(arows[:, 0], 100 * arows[:, 1], label=r"Al (200 meV)")
    ax.axhline(98, color="gray", lw=0.5, ls=":")
    ax.set_xlabel(r"Doping concentration (cm$^{-3}$)")
    ax.set_ylabel(r"Ionized fraction (\%)")
    ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "incomplete_ionization.png"), dpi=300)
    plt.close(fig)

    N = np.logspace(14, 20, 200)
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    ax.loglog(N, caughey_thomas_sic(N, "n"), label=r"electrons (Roschke \& Schwierz 2001)")
    ax.loglog(N, caughey_thomas_sic(N, "p"), label="holes (Schaffer et al. 1994)")
    ax.set_xlabel(r"Total doping (cm$^{-3}$)")
    ax.set_ylabel(r"Low-field mobility (cm$^2$/Vs)")
    ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "mobility_caughey_thomas.png"), dpi=300)
    plt.close(fig)
    summ = {
        "Eg_eV": m.Eg, "eps_rel": m.eps_rel, "Nc": m.Nc, "Nv": m.Nv, "ni": m.ni,
        "N_ionization": {f"{Nd:.0e}": {"two_site": nitrogen_ionized_fraction(Nd)[1],
                                       "single": nitrogen_ionized_fraction(Nd, two_site=False)[1]}
                         for Nd in [1e15, 1e16, 3e16, 1e17, 2e17, 1e18]},
        "Al_ionization": {f"{Na:.0e}": aluminium_ionized_fraction(Na)[1] for Na in [1e15, 1e16, 1e17, 1e18]},
        "mu_n": {f"{Nd:.0e}": float(caughey_thomas_sic(Nd, "n")) for Nd in [1e15, 1e16, 1e17, 1e18]},
        "mu_p": {f"{Na:.0e}": float(caughey_thomas_sic(Na, "p")) for Na in [1e15, 1e16, 1e17, 1e18]},
    }
    json.dump(summ, open(os.path.join(OUT, "material_summary.json"), "w"), indent=2)
    print(json.dumps(summ, indent=1))


def part_bv_analytic():
    Ns = np.logspace(14.5, 18, 36)
    rows = []
    for N in Ns:
        h = sic_bv_analytic(N, model="hatakeyama")
        n = sic_bv_analytic(N, model="niwa")
        rows.append((N, h["bv"], h["e_peak"], n["bv"], n["e_peak"], baliga_sic_bv_npt(N),
                     baliga_sic_ecrit(N), kimoto_bv_npt(N)))
    rows = np.array(rows)
    with open(os.path.join(OUT, "npt_bv_vs_doping.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Nd_cm-3", "BV_hatakeyama_V", "Epk_hatakeyama_Vcm", "BV_niwa_V", "Epk_niwa_Vcm",
                    "BV_baliga_V", "Ecrit_baliga_Vcm", "BV_kimoto_V"])
        w.writerows(rows)
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.7))
    ax = axs[0]
    ax.loglog(rows[:, 0], rows[:, 1], label="Hatakeyama 2004")
    ax.loglog(rows[:, 0], rows[:, 3], label="Niwa 2015 (Kimoto 2019)")
    ax.loglog(rows[:, 0], rows[:, 5], "--", label="Baliga formula")
    kk = np.array(sorted(KIMOTO_ECRIT_NPT))
    ax.loglog(kk, [kimoto_bv_npt(k) for k in kk], "ks", ms=4, mfc="none", label="Kimoto 2019 $E_{crit}$")
    ax.set_xlabel(r"Drift doping $N_D$ (cm$^{-3}$)")
    ax.set_ylabel("NPT breakdown voltage (V)")
    ax.legend(fontsize=5.5)
    ax = axs[1]
    ax.semilogx(rows[:, 0], rows[:, 2] / 1e6, label="Hatakeyama 2004")
    ax.semilogx(rows[:, 0], rows[:, 4] / 1e6, label="Niwa 2015")
    ax.semilogx(rows[:, 0], rows[:, 6] / 1e6, "--", label="Baliga $E_c$")
    ax.semilogx(kk, [KIMOTO_ECRIT_NPT[k] / 1e6 for k in kk], "ks", ms=4, mfc="none", label="Kimoto 2019")
    ax.set_xlabel(r"Drift doping $N_D$ (cm$^{-3}$)")
    ax.set_ylabel("Peak field at breakdown (MV/cm)")
    ax.legend(fontsize=5.5)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "npt_bv_vs_doping.png"), dpi=300)
    plt.close(fig)
    print("N  BV_hata  Epk_hata  BV_niwa  Epk_niwa  BV_baliga  BV_kimoto  err_niwa_vs_kimoto%")
    for N in [1e15, 3e15, 1e16, 3e16, 1e17, 3e17, 1e18]:
        h = sic_bv_analytic(N, model="hatakeyama")
        n = sic_bv_analytic(N, model="niwa")
        print(f"{N:.0e} {h['bv']:.1f} {h['e_peak']/1e6:.3f} {n['bv']:.1f} {n['e_peak']/1e6:.3f} "
              f"{baliga_sic_bv_npt(N):.1f} {kimoto_bv_npt(N):.1f} {pct(n['bv'], kimoto_bv_npt(N)):+.1f} "
              f"{pct(h['bv'], kimoto_bv_npt(N)):+.1f}")


def part_bv_num():
    out = json.load(open(os.path.join(OUT, "numerical_bv.json"))) if os.path.exists(os.path.join(OUT, "numerical_bv.json")) else []
    kinds = sys.argv[2].split(",") if len(sys.argv) > 2 else ["pin", "schottky"]
    Ns = [float(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else [3e15, 1e16, 3e16, 1e17]
    for kind in kinds:
        for N in Ns:
            out = [o for o in out if not (o["kind"] == kind and abs(o["Nd"] / N - 1) < 1e-6)]
            a = sic_bv_analytic(N, model="hatakeyama")
            W = 1.3 * a["w_dep_um"]
            m = build_sic_drift_diode(Nd=N, kind=kind, W_drift_um=W, nx=70)
            t = time.time()
            r = sic_bv_numerical(m, v_max=1.25 * a["bv"], dv=a["bv"] / 25.0,
                                 config=SolverConfig(ptc_fallback=False))
            out.append(dict(kind=kind, Nd=N, W_drift_um=W, bv_num=r["bv"], bv_analytic=a["bv"],
                            v_last=r["v_last"], err_pct=None if r["bv"] is None else pct(r["bv"], a["bv"]),
                            t_s=time.time() - t))
            print(json.dumps(out[-1]), flush=True)
            np.savetxt(os.path.join(OUT, f"ii_sweep_{kind}_{N:.0e}.csv"),
                       np.c_[r["voltage"], r["integral"]], delimiter=",", header="V_reverse,ionization_integral", comments="")
    json.dump(out, open(os.path.join(OUT, "numerical_bv.json"), "w"), indent=2)


def part_pt():
    N = 1e16
    npt = sic_bv_analytic(N, model="hatakeyama")
    Ws = np.array([2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25])
    rows = []
    for W in Ws:
        h = sic_bv_analytic(N, W_drift_um=float(W), model="hatakeyama")
        n = sic_bv_analytic(N, W_drift_um=float(W), model="niwa")
        rows.append((W, h["bv"], h["e_peak"], h["e_back"], int(h["punch_through"]), n["bv"]))
    rows = np.array(rows)
    np.savetxt(os.path.join(OUT, "pt_bv_vs_thickness.csv"), rows, delimiter=",",
               header="W_drift_um,BV_hatakeyama_V,Epk_Vcm,Eback_Vcm,punch_through,BV_niwa_V", comments="")
    # numerical check for two PT thicknesses (Schottky)
    num = []
    for W in [5.0, 10.0]:
        a = sic_bv_analytic(N, W_drift_um=W, model="hatakeyama")
        m = build_sic_drift_diode(Nd=N, kind="pin", W_drift_um=W, nx=70)
        r = sic_bv_numerical(m, v_max=1.25 * a["bv"], dv=a["bv"] / 25.0, config=SolverConfig(ptc_fallback=False))
        num.append((W, r["bv"], a["bv"]))
        print("PT num", W, r["bv"], a["bv"], flush=True)
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    ax.plot(rows[:, 0], rows[:, 1], "o-", ms=3, label="Hatakeyama 2004")
    ax.plot(rows[:, 0], rows[:, 5], "s-", ms=3, label="Niwa 2015")
    ax.axhline(npt["bv"], color="gray", ls="--", lw=0.6, label=f"NPT {npt['bv']:.0f} V")
    if num:
        ax.plot([x[0] for x in num], [x[1] for x in num], "kx", ms=6, label="drift-diffusion (p+n)")
    ax.set_xlabel(r"Drift thickness $W$ ($\mu$m), $N_D = 10^{16}$ cm$^{-3}$")
    ax.set_ylabel("Breakdown voltage (V)")
    ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "pt_bv_vs_thickness.png"), dpi=300)
    plt.close(fig)
    json.dump({"npt": npt, "num": num}, open(os.path.join(OUT, "pt_summary.json"), "w"), indent=2)
    print(rows)


def _vth_gm(vg, idr, vd=0.1):
    gm = np.gradient(idr, vg)
    k = int(np.argmax(gm))
    vth = vg[k] - idr[k] / gm[k]
    cox = 3.9 * EPS_0 / (50e-7)
    mu = gm[k] * 2.0e-4 / (cox * vd)  # L_g = 2 um, W = 1 cm
    return float(vth), float(mu), float(gm[k]), float(vg[k])


def _ss_max(vg, idr, lo=1e-11, hi=1e-7, win=4):
    """Minimum subthreshold swing [mV/dec] from `win`-point log-linear slopes in lo<Id<hi.

    The lower bound sits above the numerical current floor (~1e-13 A/cm); the old
    window (1e-12..1e-6 with 0.25 V steps) never contained three points, giving NaN.
    """
    lg = np.log10(np.maximum(idr, 1e-300))
    best = float("nan")
    for i in range(len(vg) - win + 1):
        seg = idr[i:i + win]
        if np.all(seg > lo) and np.all(seg < hi):
            sl = np.polyfit(vg[i:i + win], lg[i:i + win], 1)[0]
            if sl > 0:
                best = float(np.nanmin([best, 1e3 / sl]))
    return best


def _vth_cc(vg, idr, level):
    return float(np.interp(np.log10(level), np.log10(np.maximum(idr, 1e-300)), vg))


def _surface_state(mesh, res):
    """Mid-channel surface electron density and trap occupation at the interface node."""
    nx = mesh.nx
    iy = int(np.argmin(np.abs(mesh.y - 1.0e-4)))
    return res.n[iy, nx // 2]


def part_mos():
    """Planar 4H-SiC MOSFET, Dit sweep.

    Single-level acceptor traps at Ec - E_it.  Traps near Ec are empty at the onset of
    inversion and fill only in strong inversion, so the constant-current Vth (near
    threshold) barely moves while the gm-extrapolated Vth (strong inversion) shifts by
    about q*Nit/Cox.  Both are reported together with the surface electron density.
    """
    cox = 3.9 * EPS_0 / (50e-7)
    nc = sic4h_material().Nc
    res = []
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.7))
    cases = [(d, 0.2) for d in [0.0, 5e11, 1e12, 2e12, 5e12]] + [(2e12, 0.6), (2e12, 1.0)]
    for dit, e_it in cases:
        m = build_sic_mosfet_2d(Dit_cm2=dit, E_it_eV=e_it)
        s = DeviceSolver2D(m, config=SolverConfig(ptc_fallback=False))
        s.solve_equilibrium({k: 0.0 for k in m.contacts})
        vg = np.arange(0.0, 30.01, 0.1)
        rr = s.sweep_bias("gate", vg, fixed_biases={"drain": 0.1, "source": 0.0, "bulk": 0.0})
        idr = np.array([abs(r.currents.get("drain", 0.0)) for r in rr])
        ok = all(r.converged for r in rr)
        vth, mu, gm, vg_gm = _vth_gm(vg, idr)
        ns = np.array([_surface_state(m, r) for r in rr])
        n1 = nc * np.exp(-e_it / (8.617333262e-5 * 300.0))
        # acceptor occupation ~ n/(n+n1) (Boltzmann, electrons dominate near inversion)
        f_gm = float(np.interp(vg_gm, vg, ns / (ns + n1)))
        vcc6 = _vth_cc(vg, idr, 1e-6)
        f_cc = float(np.interp(vcc6, vg, ns / (ns + n1)))
        row = dict(Dit_cm2=dit, E_it_eV=e_it, Vth_V=vth, Vg_gm_max=vg_gm, mu_fe_cm2Vs=mu, gm_max=gm,
                   SS_mVdec=_ss_max(vg, idr), Vth_cc_1uA=vcc6, Vth_cc_10nA=_vth_cc(vg, idr, 1e-8),
                   Vth_cc_1mA=_vth_cc(vg, idr, 1e-3), trap_occ_at_gm_max=f_gm, trap_occ_at_cc_1uA=f_cc,
                   qNit_over_Cox=Q_E * dit / cox, converged=ok,
                   Id_20V=float(idr[np.argmin(np.abs(vg - 20.0))]))
        res.append(row)
        print(json.dumps(row), flush=True)
        if e_it == 0.2:
            lab = "no traps" if dit == 0 else rf"$N_{{it}}$ = {dit:.0e} cm$^{{-2}}$"
            axs[0].semilogy(vg, idr, label=lab)
            axs[1].plot(vg, idr * 1e3, label=lab)
    axs[0].set_xlabel(r"$V_G$ (V)")
    axs[0].set_ylabel(r"$I_D$ (A/cm)")
    axs[0].set_ylim(1e-15, 1)
    axs[0].axhline(1e-6, color="gray", lw=0.5, ls=":")
    axs[1].set_xlabel(r"$V_G$ (V)")
    axs[1].set_ylabel(r"$I_D$ (mA/cm)")
    for a in axs:
        a.legend(fontsize=5.5)
    fig.suptitle(r"4H-SiC planar MOSFET, $V_D$ = 0.1 V", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "mosfet_dit.png"), dpi=300)
    plt.close(fig)
    json.dump(res, open(os.path.join(OUT, "mosfet_dit.json"), "w"), indent=2)

    # Vth shift vs Nit for the two definitions, with q*Nit/Cox reference
    base = res[0]
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    d = np.array([r["Dit_cm2"] for r in res[:5]])
    ax.plot(d / 1e12, [r["Vth_V"] - base["Vth_V"] for r in res[:5]], "o-", ms=3,
            label=r"$g_m$-extrapolated $V_{th}$")
    ax.plot(d / 1e12, [r["Vth_cc_1uA"] - base["Vth_cc_1uA"] for r in res[:5]], "s-", ms=3,
            label=r"constant-current $V_{th}$ (1 $\mu$A/cm)")
    ax.plot(d / 1e12, Q_E * d / cox, "k--", lw=0.7, label=r"$qN_{it}/C_{ox}$")
    deep = [r for r in res if r["E_it_eV"] > 0.2]
    if deep:
        ax.plot([r["Dit_cm2"] / 1e12 for r in deep], [r["Vth_cc_1uA"] - base["Vth_cc_1uA"] for r in deep],
                "^", ms=4, mfc="none", label=r"1 $\mu$A/cm, $E_C-E_{it}$ = 0.6/1.0 eV")
    ax.set_xlabel(r"Acceptor interface traps $N_{it}$ ($10^{12}$ cm$^{-2}$)")
    ax.set_ylabel(r"$\Delta V_{th}$ (V)")
    ax.legend(fontsize=5)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "mosfet_dit_vth_shift.png"), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else "all"
    parts = ["material", "bv_analytic", "bv_num", "pt", "mos"] if part == "all" else [part]
    for p in parts:
        globals()[f"part_{p}"]()
