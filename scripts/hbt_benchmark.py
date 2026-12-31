"""SiGe HBT phase-1 benchmark.

Default: writes the material input figure and the comparison of the graded 0->0.2,
120 nm base collector-current ratio with the analytic value to results/hbt/.
--unvalidated: additionally writes all remaining (unvalidated) results to the
git-ignored results/unvalidated/hbt/ folder.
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

from simtcad.device.hbt import HBTSpec, build_hbt_2d, gummel_sweep, kroemer_ic_ratio
from simtcad.device.solver2d import DeviceSolver2D, SolverConfig
from simtcad.device.ac import ACSolver2D
from simtcad.materials_sige import sige_bandgap_reduction, sige_valence_band_offset, sige_conduction_band_offset

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "hbt")
UNVALIDATED_OUT = os.path.join(ROOT, "results", "unvalidated", "hbt")
plt.style.use(["science", "ieee", "no-latex"])

DEVICES = {
    "Si BJT": dict(ge_profile="si"),
    "SiGe box x=0.2": dict(ge_profile="box", x_ge_max=0.2),
    "SiGe graded 0->0.2": dict(ge_profile="triangular", x_ge_emit=0.0, x_ge_max=0.2),
    "SiGe graded 0.1->0.2": dict(ge_profile="triangular", x_ge_emit=0.1, x_ge_max=0.2),
}


def fig_material():
    x = np.linspace(0, 0.4, 81)
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    ax.plot(x, sige_bandgap_reduction(x, True), label=r"strained $\Delta E_g$ (Robbins fit)")
    ax.plot(x, sige_bandgap_reduction(x, False), "--", label=r"relaxed $\Delta E_g$")
    ax.plot(x, sige_valence_band_offset(x, True), label=r"strained $\Delta E_v = 0.71x$")
    ax.plot(x, -np.asarray(sige_conduction_band_offset(x, True)), ":", label=r"strained $-\Delta E_c$")
    ax.set_xlabel("Ge fraction $x$")
    ax.set_ylabel("Energy (eV)")
    ax.legend(fontsize=6)
    fig.savefig(os.path.join(OUT, "sige_bands_vs_x.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def ft_curve(spec, vbes, vcb=1.0):
    """Unvalidated fT extraction."""
    mesh, info = build_hbt_2d(spec)
    s = DeviceSolver2D(mesh, config=SolverConfig())
    s.solve_equilibrium({k: 0.0 for k in mesh.contacts})
    ac = ACSolver2D(s)
    freqs = np.logspace(6, 11.8, 15)
    ic, ft, ok = [], [], []
    for vb in vbes:
        b = {"emitter": 0.0, "base": float(vb), "collector": float(vb) + vcb}
        r = s.solve_bias(b)
        h = []
        for f in freqs:
            p = ac.solve_frequency(float(f), biases=b, ports=["collector", "base"], solve_dc=False)
            h.append(abs(p.y("collector", "base") / p.y("base", "base")))
        h = np.array(h)
        lf, lh = np.log10(freqs), np.log10(np.maximum(h, 1e-30))
        ftv = np.nan
        for k in range(len(h) - 1):
            if lh[k] >= 0 >= lh[k + 1]:
                fr = (0 - lh[k]) / (lh[k + 1] - lh[k])
                ftv = 10 ** (lf[k] + fr * (lf[k + 1] - lf[k]))
                break
        ic.append(r.currents["collector"] / info["emitter_area_cm"])
        ft.append(ftv)
        ok.append(bool(r.converged))
    return np.array(ic), np.array(ft), np.array(ok)


def write_validated():
    """Graded 0->0.2 SiGe base, 120 nm, V_BE = 0.6 V, V_CB = 0, alloy mobility off."""
    si = gummel_sweep(HBTSpec(ge_profile="si", base_um=0.12, mobility_alloy=False), [0.6])
    ge = gummel_sweep(HBTSpec(ge_profile="triangular", base_um=0.12, x_ge_emit=0.0, x_ge_max=0.2,
                              mobility_alloy=False, n_base_layers=24), [0.6])
    if not (si["converged"].all() and ge["converged"].all()):
        raise RuntimeError("HBT benchmark did not converge")
    ratio = float(ge["ic"][0] / si["ic"][0])
    analytic = kroemer_ic_ratio(0.0, 0.2, profile="triangular", mobility=False)
    result = dict(profile="triangular", x_ge_emit=0.0, x_ge_max=0.2, base_um=0.12,
                  vbe=0.6, vcb=0.0, mobility_alloy=False, n_base_layers=24,
                  ic_ratio=ratio, analytic=analytic)
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    bars = ax.bar([0, 1], [ratio, analytic], width=0.5, color=["C0", "C1"])
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Numerical", "Analytic"])
    ax.set_ylabel(r"$I_C$(SiGe) / $I_C$(Si)")
    ax.set_ylim(0, 8.5)
    ax.bar_label(bars, fmt="%.2f", padding=2, fontsize=7)
    fig.savefig(os.path.join(OUT, "ic_ratio_vs_analytic.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    with open(os.path.join(OUT, "hbt_summary.json"), "w") as f:
        json.dump(dict(graded_thick_base=result), f, indent=1)
    print(result)


def main(argv=None):
    ap = argparse.ArgumentParser(description="SiGe HBT benchmark")
    ap.add_argument("--unvalidated", action="store_true",
                    help="also write unvalidated results to results/unvalidated/hbt/ (git-ignored)")
    args = ap.parse_args(argv)
    os.makedirs(OUT, exist_ok=True)
    fig_material()
    write_validated()
    if args.unvalidated:
        os.makedirs(UNVALIDATED_OUT, exist_ok=True)
        write_unvalidated()


def write_unvalidated():
    """Unvalidated results: only written with --unvalidated."""
    t0 = time.time()
    vbe = np.round(np.arange(0.30, 0.951, 0.025), 4)
    gum = {}
    for name, kw in DEVICES.items():
        gum[name] = gummel_sweep(HBTSpec(**kw), vbe)
    area_note = "currents per 1 cm depth; Jc = Ic / emitter stripe width (1 um)"

    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    for (name, g), col in zip(gum.items(), ["k", "r", "b", "g"]):
        ax.semilogy(g["vbe"], np.abs(g["jc"]), "-", color=col, label=name + r" $J_C$")
        ax.semilogy(g["vbe"], np.abs(g["jb"]), "--", color=col, label=name + r" $J_B$")
    ax.set_xlabel(r"$V_{BE}$ (V)")
    ax.set_ylabel(r"Current density (A/cm$^2$)")
    ax.set_ylim(1e-8, 1e7)
    ax.legend(fontsize=4.5, ncol=2)
    fig.savefig(os.path.join(UNVALIDATED_OUT, "gummel_plot.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    for name, g in gum.items():
        ax.semilogx(np.abs(g["jc"]), g["beta"], label=name)
    ax.set_xlabel(r"$J_C$ (A/cm$^2$)")
    ax.set_ylabel(r"Current gain $\beta = I_C/I_B$")
    ax.legend(fontsize=6)
    fig.savefig(os.path.join(UNVALIDATED_OUT, "beta_vs_jc.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ratios at Vbe = 0.6 V (low injection) and comparison with analytic
    k6 = int(np.argmin(np.abs(vbe - 0.6)))
    si = gum["Si BJT"]
    rows = []
    for name, kw in DEVICES.items():
        if kw["ge_profile"] == "si":
            continue
        g = gum[name]
        prof = "box" if kw["ge_profile"] == "box" else "triangular"
        xe = kw.get("x_ge_emit", 0.0) if prof == "triangular" else kw["x_ge_max"]
        a = kroemer_ic_ratio(xe, kw["x_ge_max"], profile=prof)
        a_plain = kroemer_ic_ratio(xe, kw["x_ge_max"], profile=prof, dos=False, mobility=False)
        rows.append(dict(device=name, ic_ratio=float(g["ic"][k6] / si["ic"][k6]),
                         beta_ratio=float(g["beta"][k6] / si["beta"][k6]),
                         ib_ratio=float(g["ib"][k6] / si["ib"][k6]),
                         analytic_full=a, analytic_bandgap_only=a_plain,
                         beta_si=float(si["beta"][k6]), beta=float(g["beta"][k6])))
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    for name, kw in DEVICES.items():
        if kw["ge_profile"] == "si":
            continue
        g = gum[name]
        ax.semilogy(vbe, g["ic"] / si["ic"], label=name + " (num.)")
    for r in rows:
        ax.axhline(r["analytic_full"], ls=":", lw=0.8)
    ax.set_xlabel(r"$V_{BE}$ (V)")
    ax.set_ylabel(r"$I_C$(SiGe) / $I_C$(Si)")
    ax.set_xlim(0.3, 0.8)
    ax.legend(fontsize=6)
    fig.savefig(os.path.join(UNVALIDATED_OUT, "ic_ratio_vs_analytic.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # thicker base check (neutral-base approximation improves)
    thick = []
    for wb in (0.06, 0.12):
        s_ = gummel_sweep(HBTSpec(ge_profile="si", base_um=wb, mobility_alloy=False), [0.6])
        for prof, xe in (("box", 0.2), ("triangular", 0.0)):
            g = gummel_sweep(HBTSpec(ge_profile=prof, base_um=wb, x_ge_emit=xe, mobility_alloy=False, n_base_layers=24), [0.6])
            thick.append(dict(base_um=wb, profile=prof, ic_ratio=float(g["ic"][0] / s_["ic"][0]),
                              analytic=kroemer_ic_ratio(xe if prof == "triangular" else 0.2, 0.2, profile=prof, mobility=False)))

    fts = {}
    vb_ft = np.round(np.arange(0.65, 0.976, 0.025), 4)
    for name, kw in DEVICES.items():
        fts[name] = ft_curve(HBTSpec(**kw), vb_ft)
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    peak = {}
    for name, (ic, ft, ok) in fts.items():
        ax.semilogx(ic, ft / 1e9, "o-", ms=2.5, label=name)
        if np.any(np.isfinite(ft)):
            j = int(np.nanargmax(ft))
            peak[name] = dict(fT_peak_GHz=float(ft[j] / 1e9), Jc_A_cm2=float(ic[j]), vbe=float(vb_ft[j]))
    ax.set_xlabel(r"$J_C$ (A/cm$^2$)")
    ax.set_ylabel(r"$f_T$ (GHz)")
    ax.legend(fontsize=6)
    fig.savefig(os.path.join(UNVALIDATED_OUT, "ft_vs_jc.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    summary = dict(status="unvalidated", vbe_ratio_point=float(vbe[k6]), ratios=rows, thick_base_check=thick, ft_peak=peak,
                   gummel={n: dict(vbe=g["vbe"].tolist(), ic=g["ic"].tolist(), ib=g["ib"].tolist(),
                                   beta=g["beta"].tolist(), all_converged=bool(g["converged"].all()))
                           for n, g in gum.items()},
                   ft={n: dict(jc=v[0].tolist(), ft_hz=v[1].tolist()) for n, v in fts.items()},
                   note=area_note, elapsed_s=time.time() - t0)
    with open(os.path.join(UNVALIDATED_OUT, "hbt_summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    for r in rows:
        print(r)
    for t in thick:
        print(t)
    print(peak)
    print("elapsed", time.time() - t0)


if __name__ == "__main__":
    main()
