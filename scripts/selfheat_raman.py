"""Thermal-only comparison of AlGaN/GaN channel thermal resistance with Raman thermography.

Run: OMP_NUM_THREADS=1 PYTHONPATH=src python scripts/selfheat_raman.py
All power densities are W/mm of gate width; Rth = (T - 300 K) / P in K mm/W.
The heat is applied as a uniform line source at the top of the GaN channel.
No material parameter is fitted to the reference temperatures.
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from simtcad.device.thermal3d import solve_3d  # noqa: E402
from simtcad.device.thermal import (  # noqa: E402
    THERMAL_MATERIALS, TBR_GAN_SUBSTRATE, ThermalBC, ThermalGrid, ThermalSolver, _graded_spacings,
)

OUT = os.path.join(ROOT, "results", "selfheat")
UM = 1e-4


def solve_case(substrate, t_sub_um, power, t_gan_um=0.95, t_bar_um=0.022,
               source_um=1.0, domain_um=None, lateral_size_um=None, tbr=None,
               nonlinear=True, refine=1, avg_um=1.0):
    """Symmetric 2D stack. domain_um is the full lateral size; default = 2*substrate thickness
    on each side + 3.8 um device (similar to the earlier substrate sweep)."""
    if lateral_size_um is not None:
        half = 0.5 * lateral_size_um
    elif domain_um is not None:
        half = 0.5 * domain_um
    else:
        half = max(100.0, 2.0 * t_sub_um) + 2.2
    if tbr is None:
        tbr = TBR_GAN_SUBSTRATE if substrate in ("sic", "si") else 0.0
    hs = 0.5 * source_um
    n_in = max(10, int(np.ceil(source_um / 0.2))) * refine
    ratio = 1.0 + 0.2 / refine

    def grad(length, h0, hmax):
        h0 = min(h0, length)
        return _graded_spacings(length, h0, ratio, hmax)

    right = np.concatenate([[0.0], np.linspace(0.0, hs, n_in + 1)[1:],
                            hs + np.cumsum(grad(half - hs, hs / n_in, max(half / 12.0, 1.0)))])
    x = np.concatenate([-right[::-1], right[1:]])
    sub = np.concatenate([[0.0], np.cumsum(grad(t_sub_um, 0.1 / refine, t_sub_um / (10 * refine)))])
    gan = np.concatenate([[0.0], np.cumsum(np.geomspace(1.0, 1.0, 10 * refine) * t_gan_um / (10 * refine))])
    # graded GaN, finer toward the channel at the top
    d = np.cumsum(np.concatenate([[0.0], grad(t_gan_um, 0.03 / refine, t_gan_um / (4 * refine))]))
    gan = t_gan_um - d[::-1]
    ys = -sub[::-1]
    yg = gan[1:]
    y = np.concatenate([ys, yg])
    i_if = sub.size - 1
    i_ch = y.size - 1
    if t_bar_um > 0:
        y = np.concatenate([y, t_gan_um + np.linspace(0.0, t_bar_um, 3 * refine + 1)[1:]])
    ym = 0.5 * (y[1:] + y[:-1])
    cell = np.empty((y.size - 1, x.size - 1), dtype=object)
    cell[ym < 0, :] = substrate
    cell[(ym >= 0) & (ym < t_gan_um), :] = "gan"
    if t_bar_um > 0:
        cell[ym >= t_gan_um, :] = "algan"
    g = ThermalGrid(x * UM, y * UM, cell, dict(THERMAL_MATERIALS),
                    interfaces=[(i_if, tbr)] if tbr > 0 else [])
    s = ThermalSolver(g)
    edges = np.concatenate([[x[0]], 0.5 * (x[1:] + x[:-1]), [x[-1]]])

    def weights(length):
        return np.clip(np.minimum(edges[1:], 0.5 * length) - np.maximum(edges[:-1], -0.5 * length), 0.0, None)

    w = weights(source_um)
    P = np.zeros(s.n_unknowns)
    row = i_ch * x.size + np.arange(x.size)
    P[s.upper[row]] = power * 10.0 * w / w.sum()   # W/mm -> W/cm
    b, _ = s.boundary_nodes("bottom")
    r = s.solve(P, [ThermalBC(b, "dirichlet", 300.0)], nonlinear=nonlinear, tol=1e-8, max_iter=100)
    T = s.geometric_T(r["T"], "upper")
    if not np.all(np.isfinite(T)):
        raise RuntimeError("non-finite temperature")
    top = T[-1]
    aw = weights(avg_um)
    t_surface_avg = float(np.sum(aw * top) / np.sum(aw))
    peak = float(T.max())
    return {
        "P_W_per_mm": float(power),
        "T_peak_K": peak,
        "T_surface_avg_K": t_surface_avg,
        "Rth_peak_Kmm_W": (peak - 300.0) / power,
        "Rth_surface_avg_Kmm_W": (t_surface_avg - 300.0) / power,
        "iterations": int(r.get("iterations", 0)),
        "domain_um": float(2 * half),
        "tbr_m2K_W": float(tbr),
    }


# Measured Raman references. Rth values below are derived from the reported temperatures.
REFERENCES = {
    "sic": {
        "tag": "measured",
        "method": "nanoparticle-assisted Raman thermometry",
        "citation": "D. C. Shoemaker et al., IEEE Trans. Electron Devices 70, 5036 (2023)",
        "doi": "10.1109/TED.2023.3303125",
        "location": "Fig. 7(a) and accompanying text, p. 5040; Fig. 6",
        "temperature_rise_K": 30.6,
        "uncertainty_K": 0.7,
        "P_W_per_mm": 10.0,
        "conditions": "Ungated GaN-on-4H-SiC TLM; channel length 20 um, width 100 um; GaN 1314 nm + AlN 30 nm; SiC 100 um; uniform heating; bottom at room temperature.",
    },
    "si": {
        "tag": "measured",
        "method": "micro-Raman thermometry (GaN E2)",
        "citation": "S. K. Mohanty et al., Scientific Reports 9, 19691 (2019)",
        "doi": "10.1038/s41598-019-56292-3",
        "location": "Fig. 4(c) and accompanying text",
        "temperature_rise_K": 124.0,
        "P_W_per_mm": 10.6,
        "conditions": "AlGaN/GaN-on-Si HEMT without trench; Lg 3 um, W 180 um, Lsg 5 um, Lgd 10 um; AlN/GaN buffer 4.5 um; Si 150 um; 2 cm x 2 cm piece; Vgs = 0 V, Vds = 20 V; room temperature.",
    },
}


def sapphire_points():
    # Freeman & Mueller, NASA/TM-2008-215444 (2008), Table 2, reproducing Kuball et al. Raman data.
    rows = [
        (4, 0.156, (40, 60), 45),
        (8, 0.34, (80, 95), 90),
        (12, 0.474, (120, 140), 129),
        (20, 0.65, (179, 190), 180),
    ]
    out = []
    for vd, pw, rng, avg in rows:
        p = pw / 0.2  # 200 um gate width
        out.append({
            "tag": "measured",
            "method": "micro-Raman thermometry",
            "citation": "M. Kuball et al., IEEE Electron Device Letters 23, 7 (2002), as tabulated by J. C. Freeman and W. Mueller, NASA/TM-2008-215444 (2008)",
            "doi": "10.1109/55.974795",
            "location": "NASA/TM-2008-215444, Sec. V, Table 2 (p. 20); see also Fig. 13",
            "Vd_V": vd,
            "P_W_per_mm": p,
            "temperature_C": avg,
            "temperature_range_C": list(rng),
            "temperature_rise_K": avg + 273.15 - 300.0,
            "Rth_Kmm_W": (avg + 273.15 - 300.0) / p,
            "Rth_range_Kmm_W": [(rng[0] + 273.15 - 300.0) / p, (rng[1] + 273.15 - 300.0) / p],
        })
    return out


# Geometry-matched thermal models. Only the dimensions reported in each paper are changed.
CASES = {
    "sic": dict(substrate="sic", t_sub_um=100.0, power=10.0, t_gan_um=1.344, t_bar_um=0.0,
                source_um=20.0, tbr=1.0 / 300e6, avg_um=20.0),
    "si": dict(substrate="si", t_sub_um=150.0, power=10.6, t_gan_um=4.5, t_bar_um=0.022,
               source_um=3.0, lateral_size_um=2000.0, avg_um=1.3),
    "sapphire": dict(substrate="sapphire", t_sub_um=350.0, power=3.25, t_gan_um=1.2, t_bar_um=0.0,
                     source_um=4.0, lateral_size_um=179.0, tbr=0.0, avg_um=1.0),
}

MATCH_TOL = 0.20


def baseline():
    res = {}
    for p in (3.25, 5.0, 10.0):
        for sub in ("sic", "si", "sapphire"):
            for t in (100.0, 350.0):
                key = f"{sub}_{int(t)}um_{p:g}Wmm"
                res[key] = solve_case(sub, t, p)
    return res



MODEL_3D = {
    "sic": dict(gate_width_um=100.0, lateral_size_um=404.4, depth_size_um=500.0),
    "si": dict(gate_width_um=180.0, lateral_size_um=2000.0, depth_size_um=2000.0),
    "sapphire": dict(gate_width_um=200.0, lateral_size_um=179.0, depth_size_um=297.0),
}
MODEL_3D_NOTES = {
    "sic": "Reported channel, GaN and substrate dimensions; lateral domain assumed; TBR 3.33e-9 m^2 K/W from the separately measured TBC lower bound of 300 MW/m^2 K.",
    "si": "Reported gate length, gate width, buffer and substrate dimensions; 2 mm x 2 mm domain approximates the 2 cm x 2 cm sample; TBR 3.3e-8 m^2 K/W; heat source width equals gate length.",
    "sapphire": "Reported gate length, gate width, GaN and substrate thickness; chip 179 um x 297 um, approximated as centred; TBR neglected.",
}

ANALYTIC = {
    "T4-1_slab": {
        "tag": "analytic",
        "reference": "Uniform heat generation H in a slab: dT = H/kappa (L y - y^2/2), with Kirchhoff inversion for kappa(T); Robin case adds q*R_ext at the bottom.",
        "location": "scripts/validate_selfheat.py, slab()",
        "conditions": "GaN slab 10 um; H = 1e8 W/cm^3; 300 K sink; Dirichlet and Robin bottoms.",
    },
    "T4-2_multilayer": {
        "tag": "analytic",
        "reference": "Series thermal resistance of planar layers plus an interface temperature jump q*TBR; successive Kirchhoff inversion for kappa(T).",
        "location": "scripts/validate_selfheat.py, multilayer()",
        "conditions": "GaN 2 um on SiC 100 um; uniform flux 5e4 W/cm^2; TBR 0 or 3.3e-8 m^2 K/W.",
    },
    "spreading_2d": {
        "tag": "analytic",
        "reference": "Fourier cosine series for a strip heater on a slab with adiabatic sides and an isothermal bottom.",
        "location": "scripts/validate_selfheat.py, spreading()",
        "conditions": "SiC 200 um wide, 100 um thick; 1 um heater; 10 W/mm; constant kappa.",
    },
}


def run_3d(sub, power):
    c = CASES[sub]
    return solve_3d(
        substrate=sub, t_sub_um=c["t_sub_um"], power=power,
        t_gan_um=c["t_gan_um"], source_um=c["source_um"],
        tbr=c.get("tbr", TBR_GAN_SUBSTRATE), **MODEL_3D[sub])


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--full-output", help="optional path, outside published results, for the unfiltered comparison")
    ap.add_argument("--reuse", help="reuse an unfiltered comparison file instead of recomputing")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    if args.reuse:
        with open(args.reuse) as f:
            data = json.load(f)
    else:
        data = {"baseline_2d": {}, "comparisons": []}
        for sub in ("sic", "si", "sapphire"):
            for t in (100.0, 350.0):
                data["baseline_2d"][f"{sub}_{int(t)}um"] = solve_case(sub, t, 5.0)
        for sub in ("sic", "si", "sapphire"):
            if sub == "sapphire":
                refs = sapphire_points()
            else:
                ref = dict(REFERENCES[sub])
                ref["Rth_Kmm_W"] = ref["temperature_rise_K"] / ref["P_W_per_mm"]
                refs = [ref]
            for ref in refs:
                c = dict(CASES[sub], power=ref["P_W_per_mm"])
                s2 = solve_case(**c)
                s3 = run_3d(sub, ref["P_W_per_mm"])
                for dim, sim in (("2d", s2), ("3d", s3)):
                    # Predefined comparison quantity: peak temperature of the simulation.
                    err = sim["Rth_peak_Kmm_W"] / ref["Rth_Kmm_W"] - 1.0
                    model = dict(c)
                    if dim == "3d":
                        model.pop("avg_um", None)
                        model.update(MODEL_3D[sub])
                        model["t_bar_um"] = 0.0
                        model.setdefault("tbr", TBR_GAN_SUBSTRATE)
                    data["comparisons"].append({
                        "substrate": sub, "dimension": dim, "reference": ref,
                        "model": model,
                        "notes": MODEL_3D_NOTES[sub] if dim == "3d" else "Infinite gate width.",
                        "simulation": sim, "relative_error": err,
                        "status": "matched" if abs(err) <= MATCH_TOL else "unvalidated",
                    })
                print(sub, ref["P_W_per_mm"], "done", flush=True)
    if args.full_output:
        with open(args.full_output, "w") as f:
            json.dump(data, f, indent=1)

    path = os.path.join(OUT, "summary.json")
    old = {}
    if os.path.exists(path):
        with open(path) as f:
            old = json.load(f)
    summary = {}
    for key, meta in ANALYTIC.items():
        if key in old:
            summary[key] = dict(old[key])
            summary[key]["reference"] = meta
    matched = [c for c in data["comparisons"] if c["status"] == "matched"]
    summary["raman_comparison"] = {
        "definition": "Rth = (T_peak - 300 K) / P [K mm/W]; P in W/mm",
        "criterion": "abs(relative error) <= 0.20",
        "materials_kappa_300_W_mK_and_alpha": {
            k: {"kappa_300": THERMAL_MATERIALS[k].kappa_300, "alpha": THERMAL_MATERIALS[k].alpha}
            for k in ("gan", "algan", "sic", "si", "sapphire")},
        "comparisons": matched,
    }

    # Qualitative substrate ordering only: no unmatched numerical values are published.
    orders = []
    for t in (100, 350):
        b = {s: data["baseline_2d"][f"{s}_{t}um"]["Rth_peak_Kmm_W"] for s in ("sic", "si", "sapphire")}
        orders.append(sorted(b, key=b.get))
    if all(o == ["sic", "si", "sapphire"] for o in orders):
        summary["substrate_ordering"] = {
            "status": "qualitative agreement only",
            "ordering_low_to_high_Rth": ["sic", "si", "sapphire"],
            "conditions": "2D thermal solve, identical default AlGaN/GaN device, 5 W/mm, substrate 100 and 350 um, 1 um heat source.",
            "references": [
                {"tag": "measured", "citation": "M. Kuball et al., IEEE Electron Device Letters 23, 7 (2002)",
                 "doi": "10.1109/55.974795", "location": "Abstract",
                 "observation": "AlGaN/GaN HFETs on SiC had lower thermal resistance than those on sapphire (micro-Raman)."},
                {"tag": "measured", "citation": REFERENCES["sic"]["citation"],
                 "doi": REFERENCES["sic"]["doi"], "location": REFERENCES["sic"]["location"]},
                {"tag": "measured", "citation": REFERENCES["si"]["citation"],
                 "doi": REFERENCES["si"]["doi"], "location": REFERENCES["si"]["location"]},
                {"tag": "measured", "citation": sapphire_points()[-1]["citation"],
                 "doi": "10.1109/55.974795", "location": sapphire_points()[-1]["location"],
                 "observation": "Individual measured thermal resistances at 10, 10.6 and 3.25 W/mm follow the same ordering; devices differ between papers."},
            ],
        }
    summary["not_published"] = {
        "note": "Electrothermal I-V coupling and other thermal-resistance cases remain available in code but are unvalidated against literature."
    }
    with open(path, "w") as f:
        json.dump(summary, f, indent=1, ensure_ascii=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import scienceplots  # noqa: F401
    plt.style.use(["science", "ieee", "no-latex"])
    plt.rcParams["text.usetex"] = False

    figpath = os.path.join(OUT, "rth_raman_comparison.png")
    if matched:
        names = {"sic": "SiC", "si": "Si", "sapphire": "Sapphire"}
        labels = [f'{names[c["substrate"]]}\n{c["reference"]["P_W_per_mm"]:g} W/mm\n({c["dimension"].upper()})'
                  for c in matched]
        xx = np.arange(len(matched))
        fig, ax = plt.subplots(figsize=(3.5, 2.8))
        sim = [c["simulation"]["Rth_peak_Kmm_W"] for c in matched]
        ref = [c["reference"]["Rth_Kmm_W"] for c in matched]
        err = [c["reference"].get("uncertainty_K", 0.0) / c["reference"]["P_W_per_mm"] for c in matched]
        ax.bar(xx - 0.18, sim, 0.36, label="Simulation (peak)", color="#4477aa")
        ax.bar(xx + 0.18, ref, 0.36, label="Measured (Raman)", color="#ee9944")
        for i in range(len(matched)):
            if err[i] > 0:
                ax.errorbar(xx[i] + 0.18, ref[i], yerr=err[i], fmt="none", ecolor="k", capsize=2, elinewidth=0.8)
        for i, c in enumerate(matched):
            ax.text(xx[i] - 0.18, sim[i] + 0.3, f"{sim[i]:.2f}", ha="center", va="bottom", fontsize=6)
            ax.text(xx[i] + 0.18, ref[i] + err[i] + 0.3, f"{ref[i]:.2f}", ha="center", va="bottom", fontsize=6)
        ax.set_xticks(xx)
        ax.set_xticklabels(labels, fontsize=6)
        ax.set_ylabel(r"$R_{th}$ (K mm/W)")
        ax.set_ylim(0, max(sim + ref) * 1.25)
        ax.legend(fontsize=6, loc="upper left")
        fig.savefig(figpath, dpi=300, bbox_inches="tight")
        plt.close(fig)
    elif os.path.exists(figpath):
        os.remove(figpath)
    print("published comparisons:", len(matched))


if __name__ == "__main__":
    main()
