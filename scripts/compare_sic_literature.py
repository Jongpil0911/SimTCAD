"""Literature-only comparison of 4H-SiC drift-diode breakdown (no commercial TCAD data).

Sources (original papers / open-access reviews):
  * Sung & Baliga, Hybrid-JTE PiN:
    "A Near Ideal Edge Termination Technique for 4500V 4H-SiC Devices", IEEE Electron Device Lett. 37, 1609 (2016),
    doi 10.1109/LED.2016.2623423 (OA via OSTI): 40 um, 2e15 cm^-3 drift, measured 5450 V (~99 % of ideal).
  * Kimoto & Watanabe, Appl. Phys. Express 13, 120101 (2020), doi 10.35848/1882-0786/abc787 (OA):
    PiN diodes, n-layer (1-2)e14 cm^-3: BV 13.0 kV at 98 um, > 26.9 kV at 267 um (after Kaji et al., TED 62, 374 (2015)).
  * Kimoto, Jpn. J. Appl. Phys. 58, 018002 (2019), doi 10.7567/1347-4065/aae896 (OA): Fig. 5 design chart
    (digitized from the OA PDF, +-5 % reading uncertainty).
"""
from __future__ import annotations

import csv
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import scienceplots  # noqa: F401
import matplotlib.pyplot as plt

plt.style.use(["science", "ieee", "no-latex"])

from simtcad.device.sic import sic_bv_analytic

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "sic")

# measured devices: (label, Nd, W_um, BV_meas, kind, doi)
MEAS = [
    ("Hybrid-JTE PiN, 40 um, 2e15", 2e15, 40.0, 5450.0, "measured", "10.1109/LED.2016.2623423"),
    ("PiN, 98 um, (1-2)e14", 1.5e14, 98.0, 13000.0, "measured", "10.35848/1882-0786/abc787"),
    ("PiN, 267 um, (1-2)e14", 1.5e14, 267.0, 26900.0, "measured lower bound (>)", "10.35848/1882-0786/abc787"),
]

# Kimoto 2019 Fig. 5, digitized: BV -> (NPT ND, NPT W, PT ND, PT W)
FIG5 = {
    200: (7.37e16, 1.48, 6.89e16, 1.08),
    500: (2.31e16, 4.11, 2.16e16, 3.00),
    1000: (9.56e15, 8.51, 8.95e15, 6.51),
    2000: (3.96e15, None, 3.70e15, 14.1),
    5000: (1.23e15, None, 1.15e15, 39.6),
    10000: (5.09e14, None, 4.76e14, 85.9),
}


def nd_for_bv(bv, model):
    Ns = np.logspace(13.6, 18.3, 120)
    bvs = []
    keep = []
    for N in Ns:
        try:
            bvs.append(sic_bv_analytic(N, model=model)["bv"])
            keep.append(N)
        except Exception:
            pass
    lb = np.log(bvs)
    o = np.argsort(lb)
    return float(np.exp(np.interp(np.log(bv), lb[o], np.log(np.array(keep))[o])))


def main():
    rows = []
    for lab, N, W, bvm, kind, doi in MEAS:
        h = sic_bv_analytic(N, W_drift_um=W, model="hatakeyama")
        n = sic_bv_analytic(N, W_drift_um=W, model="niwa")
        npt = sic_bv_analytic(N, model="niwa")
        rows.append(dict(label=lab, Nd=N, W_um=W, BV_meas=bvm, type=kind, doi=doi,
                         BV_niwa=n["bv"], BV_hatakeyama=h["bv"], punch_through=n["punch_through"],
                         BV_niwa_NPT_same_Nd=npt["bv"],
                         err_niwa_pct=100 * (n["bv"] - bvm) / bvm,
                         err_hatakeyama_pct=100 * (h["bv"] - bvm) / bvm))
        if N == 1.5e14:
            for NN in (1e14, 2e14):
                nn = sic_bv_analytic(NN, W_drift_um=W, model="niwa")
                rows[-1][f"BV_niwa_Nd_{NN:.0e}"] = nn["bv"]
    fig5 = []
    for bv, (nd_npt, w_npt, nd_pt, w_pt) in FIG5.items():
        rn = nd_for_bv(bv, "niwa")
        rh = nd_for_bv(bv, "hatakeyama")
        wn = sic_bv_analytic(rn, model="niwa")["w_dep_um"]
        fig5.append(dict(BV=bv, ND_fig_NPT=nd_npt, ND_niwa=rn, ND_hatakeyama=rh,
                         ND_niwa_over_fig=rn / nd_npt, W_fig_NPT=w_npt, W_niwa_NPT=wn,
                         ND_fig_PT=nd_pt, W_fig_PT=w_pt,
                         BV_niwa_at_fig_ND=sic_bv_analytic(nd_npt, model="niwa")["bv"]))
    with open(os.path.join(OUT, "literature_bv.csv"), "w", newline="") as f:
        w = csv.writer(f)
        keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
        w.writerow(keys)
        for r in rows:
            w.writerow([r.get(k, "") for k in keys])
    with open(os.path.join(OUT, "kimoto2019_fig5_digitized.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(fig5[0]))
        w.writeheader()
        w.writerows(fig5)
    json.dump({"measured": rows, "kimoto_fig5": fig5}, open(os.path.join(OUT, "literature_bv.json"), "w"), indent=2)

    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.8))
    ax = axs[0]
    Ns = np.logspace(14, 17.5, 40)
    ax.loglog(Ns, [sic_bv_analytic(N, model="niwa")["bv"] for N in Ns], label="NPT, Niwa 2015 coeff.")
    ax.loglog(Ns, [sic_bv_analytic(N, model="hatakeyama")["bv"] for N in Ns], "--", label="NPT, Hatakeyama 2004 coeff.")
    fb = np.array(sorted(FIG5))
    ax.loglog([FIG5[b][0] for b in fb], fb, "ks", ms=4, mfc="none", label="Kimoto 2019 Fig. 5 NPT (digitized)")
    for r in rows:
        mk = "v" if ">" in r["type"] else "o"
        ax.loglog(r["Nd"], r["BV_meas"], mk, ms=5, label=r["label"] + ("" if r["punch_through"] is False else " (PT)"))
    ax.set_xlabel(r"Drift doping $N_D$ (cm$^{-3}$)")
    ax.set_ylabel("Breakdown voltage (V)")
    ax.legend(fontsize=4.5)
    ax = axs[1]
    ax.loglog([FIG5[b][3] for b in fb], fb, "ks", ms=4, mfc="none", label="Kimoto 2019 Fig. 5 PT $N_D$")
    ax.loglog([FIG5[b][0] for b in fb], fb, "k^", ms=4, mfc="none", label="Kimoto 2019 Fig. 5 NPT $N_D$")
    ax.loglog([nd_for_bv(b, "niwa") for b in fb], fb, label="NPT, Niwa coeff.")
    ax.set_xlim(1e14, 3e17)
    ax.set_xlabel(r"Drift doping $N_D$ (cm$^{-3}$)")
    ax.set_ylabel("Breakdown voltage (V)")
    ax.legend(fontsize=5)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "literature_bv.png"), dpi=300)
    plt.close(fig)
    for r in rows:
        print(json.dumps(r))
    for r in fig5:
        print(json.dumps(r))


if __name__ == "__main__":
    main()
