"""GaN non-punch-through abrupt p+/n BV: ionization integral with Cao 2021 coefficients vs Cao Eq. (9)."""
from __future__ import annotations

import csv
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scienceplots  # noqa: F401

from simtcad.device.breakdown import cao_gan_bv, gan_abrupt_bv

OUT = Path(__file__).resolve().parents[1] / "results" / "breakdown_validation"
OUT.mkdir(parents=True, exist_ok=True)
plt.style.use(["science", "ieee"])
plt.rcParams["text.usetex"] = False


def main():
    dopings = [1e15, 2e15, 3e15, 5e15, 1e16, 2e16, 3e16, 5e16, 1e17]
    rows = []
    for Nd in dopings:
        ref = cao_gan_bv(Nd)
        cao = gan_abrupt_bv(Nd, 298.0, "cao")
        ji = gan_abrupt_bv(Nd, 298.0, "ji")
        hot = gan_abrupt_bv(Nd, 398.0, "cao")
        rows.append(dict(Nd=Nd, bv_cao2021_integral=cao["bv"], e_peak_cao=cao["e_peak"],
                         bv_ji2019_integral=ji["bv"], bv_cao_eq9=ref,
                         err_cao_pct=100 * (cao["bv"] / ref - 1), err_ji_pct=100 * (ji["bv"] / ref - 1),
                         bv_cao_398K=hot["bv"], tc_pct_per_K=100 * (hot["bv"] / cao["bv"] - 1) / 100.0))
        print({k: (float(f"{v:.5g}") if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
    unvalidated = Path(__file__).resolve().parents[1] / "results" / "unvalidated" / "breakdown"
    unvalidated.mkdir(parents=True, exist_ok=True)
    public_rows = [{k: v for k, v in r.items() if k not in ("bv_ji2019_integral", "err_ji_pct")} for r in rows]
    with (OUT / "gan_bv_table.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(public_rows[0].keys()))
        w.writeheader()
        w.writerows(public_rows)
    ji_rows = [dict(Nd=r["Nd"], bv_ji2019_integral=r["bv_ji2019_integral"],
                    bv_cao_eq9=r["bv_cao_eq9"], err_ji_pct=r["err_ji_pct"]) for r in rows]
    with (unvalidated / "gan_bv_ji2019.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ji_rows[0].keys()))
        w.writeheader()
        w.writerows(ji_rows)
    (unvalidated / "gan_bv_ji2019.md").write_text(
        "# Unvalidated: GaN avalanche breakdown with Ji 2019 coefficients\n\n"
        "The breakdown voltages computed with the Ji 2019 impact ionization coefficients "
        "are compared with Cao 2021 Eq. (9).\n\n"
        "Cause: Ji 2019 and Cao 2021 report different measured impact ionization coefficients. "
        "Ji 2019 was not fitted to or calibrated against Cao 2021 Eq. (9), so the resulting "
        "breakdown voltages are higher than that reference. The Ji 2019 results have not been "
        "validated against an independent reference.\n",
        encoding="utf-8")
    jf, ja = plt.subplots()
    Ns_j = np.geomspace(dopings[0], dopings[-1], 50)
    ja.loglog(Ns_j, cao_gan_bv(Ns_j), "k-", label="Cao 2021 Eq. (9)")
    ja.loglog(dopings, [r["bv_ji2019_integral"] for r in rows], "s", mfc="none", label="Ji 2019 coeff., integral")
    ja.set_xlabel(r"$N_D$ (cm$^{-3}$)")
    ja.set_ylabel(r"$BV$ (V)")
    ja.set_title("Unvalidated")
    ja.legend(fontsize=6)
    jf.savefig(unvalidated / "gan_bv_ji2019.png", dpi=300)
    plt.close(jf)

    fig, ax = plt.subplots()
    Ns = np.geomspace(1e15, 1e17, 50)
    ax.loglog(Ns, cao_gan_bv(Ns), "k-", label=r"Cao 2021 Eq. (9)")
    ax.loglog(dopings, [r["bv_cao2021_integral"] for r in rows], "o", mfc="none", label="Cao 2021 coeff., integral")
    ax.set_xlabel(r"$N_D$ (cm$^{-3}$)")
    ax.set_ylabel(r"$BV$ (V)")
    ax.legend(fontsize=6)
    fig.savefig(OUT / "gan_bv_vs_doping.png", dpi=300)
    plt.close(fig)
    public_fig = Path(__file__).resolve().parents[1] / "docs" / "figures" / "breakdown" / "gan_bv_vs_doping.png"
    public_fig.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(OUT / "gan_bv_vs_doping.png", public_fig)


if __name__ == "__main__":
    main()
