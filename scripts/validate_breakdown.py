"""Breakdown validation: abrupt p+/n BV vs Sze-Gibbons, reach-through, multiplication, MOSFET BV."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scienceplots  # noqa: F401

from simtcad.device.breakdown import (
    abrupt_bv_analytic, breakdown_sweep, build_abrupt_junction, ionization_integral_bv, miller_fit,
    multiplication_curve, resistor_sweep, sze_gibbons_bv,
)
from simtcad.device.solver2d import DeviceSolver2D, SolverConfig
from simtcad.geom.mesh2d import build_mosfet_2d

OUT = Path(__file__).resolve().parents[1] / "results" / "breakdown_validation"
OUT.mkdir(parents=True, exist_ok=True)
plt.style.use(["science", "ieee"])
plt.rcParams["text.usetex"] = False


def solver_for(mesh):
    return DeviceSolver2D(mesh, config=SolverConfig(max_newton_iter=80))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="all", help="all | abrupt | rest")
    ap.add_argument("--dd-driving-force", default="electric_field",
                    help="driving force for the DD avalanche sweep (electric_field | grad_quasi_fermi)")
    args = ap.parse_args()
    t0 = time.time()
    summary = {}
    if args.only in ("all", "abrupt"):
        abrupt_part(summary, args.dd_driving_force)
    if args.only in ("all", "rest"):
        rest_part(summary)
    summary["elapsed_s"] = time.time() - t0
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print("elapsed", summary["elapsed_s"])


def abrupt_part(summary, dd_drive="electric_field"):
    from simtcad.device.impact import ImpactIonizationModel
    dopings = [3e14, 1e15, 3e15, 1e16, 3e16, 1e17, 3e17]
    rows = []
    for model in ("van_overstraeten", "okuto_crowell"):
        for Nd in dopings:
            mesh = build_abrupt_junction(Nd=Nd, nx=180)
            vmax = -4000 if Nd < 1e15 else (-1200 if Nd < 1e16 else -250)
            ii = ionization_integral_bv(solver_for(mesh), "anode", vmax, model=model)
            dd = breakdown_sweep(solver_for(mesh), "anode", vmax, compliance=1e-5,
                                 model=ImpactIonizationModel(model, driving_force=dd_drive))
            sg = sze_gibbons_bv(Nd)
            an = abrupt_bv_analytic(Nd, model)["bv"]
            rows.append(dict(model=model, Nd=Nd, bv_integral=ii["bv"], bv_dd=dd.bv, bv_analytic=an,
                             bv_sze_gibbons=sg, dd_stopped_by=dd.stopped_by,
                             err_integral_pct=100 * (ii["bv"] - sg) / sg if ii["bv"] else None,
                             err_dd_pct=100 * (dd.bv - sg) / sg if dd.bv else None,
                             err_analytic_pct=100 * (an - sg) / sg))
            print(rows[-1], flush=True)
    summary["abrupt"] = rows
    with (OUT / "abrupt_bv_table.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    fig, ax = plt.subplots()
    Ns = np.array(dopings)
    ax.loglog(Ns, [sze_gibbons_bv(n) for n in Ns], "k-", label="Sze--Gibbons")
    for model, mk in (("van_overstraeten", "o"), ("okuto_crowell", "s")):
        rr = [r for r in rows if r["model"] == model]
        ax.loglog([r["Nd"] for r in rr], [r["bv_integral"] for r in rr], mk, mfc="none", label=f"{model} integral")
        ax.loglog([r["Nd"] for r in rr], [r["bv_dd"] for r in rr], mk, ms=3, label=f"{model} DD")
        ax.loglog([r["Nd"] for r in rr], [r["bv_analytic"] for r in rr], ":", label=f"{model} analytic")
    ax.set_xlabel(r"$N_D$ (cm$^{-3}$)")
    ax.set_ylabel(r"$BV$ (V)")
    ax.legend(fontsize=5)
    fig.savefig(OUT / "abrupt_bv_vs_doping.png", dpi=300)
    plt.close(fig)



def rest_part(summary):
    # reach-through
    rt = []
    for Ln in [3.0, 5.0, 7.5, 10.0, 15.0, 20.0, 30.0]:
        mesh = build_abrupt_junction(Nd=1e15, Ln_um=Ln, n_plus=1e19, Ln_plus_um=1.0, nx=200)
        ii = ionization_integral_bv(solver_for(mesh), "anode", -600)
        dd = breakdown_sweep(solver_for(mesh), "anode", -600, compliance=1e-5)
        rt.append(dict(Ln_um=Ln, bv_integral=ii["bv"], bv_dd=dd.bv))
        print(rt[-1], flush=True)
    npt = ionization_integral_bv(solver_for(build_abrupt_junction(Nd=1e15)), "anode", -600)["bv"]
    summary["reach_through"] = rt
    summary["npt_bv_1e15"] = npt
    fig, ax = plt.subplots()
    ax.plot([r["Ln_um"] for r in rt], [r["bv_integral"] for r in rt], "o-", label="integral")
    ax.plot([r["Ln_um"] for r in rt], [r["bv_dd"] for r in rt], "s--", label="DD avalanche")
    ax.axhline(npt, color="k", ls=":", label=f"non-punch-through {npt:.0f} V")
    # ideal reach-through limit: triangular -> trapezoid; BV_pt = E_c W - q N W^2 / 2 eps (approx with E_c from NPT)
    ax.set_xlabel(r"n drift width $W$ ($\mu$m)")
    ax.set_ylabel(r"$BV$ (V)")
    ax.legend(fontsize=6)
    fig.savefig(OUT / "reach_through_bv.png", dpi=300)
    plt.close(fig)

    # multiplication
    mesh = build_abrupt_junction(Nd=1e16)
    V = -np.arange(5.0, 51.0, 2.5)
    mc = multiplication_curve(solver_for(mesh), "anode", V)
    bv = [r for r in rows if r["model"] == "van_overstraeten" and r["Nd"] == 1e16][0]["bv_dd"]
    n_m, fit = miller_fit(mc["voltage"], mc["M_dd"], bv)
    summary["multiplication"] = dict(bv=bv, miller_n=n_m,
                                     voltage=[float(v) for v in mc["voltage"]],
                                     M_dd=[float(v) for v in mc["M_dd"]],
                                     M_integral=[float(v) for v in mc["M_integral"]])
    fig, ax = plt.subplots()
    ax.semilogy(np.abs(mc["voltage"]), mc["M_dd"], "o", label="DD with avalanche")
    ax.semilogy(np.abs(mc["voltage"]), mc["M_integral"], "-", label="ionization integral")
    ax.semilogy(np.abs(mc["voltage"]), fit, "--", label=f"Miller fit $n={n_m:.2f}$")
    ax.set_xlabel(r"$|V_R|$ (V)")
    ax.set_ylabel(r"$M-1$" if False else r"$M$")
    ax.set_ylim(0.9, 100)
    ax.legend(fontsize=6)
    fig.savefig(OUT / "multiplication_miller.png", dpi=300)
    plt.close(fig)

    # MOSFET
    mos = build_mosfet_2d(workfunction_shift=-0.56)
    s = DeviceSolver2D(mos, config=SolverConfig(mobility_model="canali", enable_auger=True, max_newton_iter=80))
    rm = breakdown_sweep(s, "drain", 60.0, fixed_biases={"gate": 0.0}, compliance=1e-4, initial_step=2.0)
    summary["mosfet"] = dict(bv=rm.bv, criterion=rm.bv_criterion, stopped_by=rm.stopped_by)
    fig, ax = plt.subplots()
    ax.semilogy(rm.voltage, rm.current, "-")
    ax.set_xlabel(r"$V_D$ (V)")
    ax.set_ylabel(r"$|I_D|$ (A/cm)")
    fig.savefig(OUT / "mosfet_drain_breakdown.png", dpi=300)
    plt.close(fig)

    # resistor continuation on the diode
    mesh = build_abrupt_junction(Nd=1e16)
    rr = resistor_sweep(solver_for(mesh), "anode", -80.0, resistance=1e7, steps=40, compliance=None)
    summary["resistor"] = dict(stopped_by=rr.stopped_by, points=len(rr.voltage),
                               v_terminal_last=rr.voltage[-1] if rr.voltage else None,
                               i_last=rr.current[-1] if rr.current else None,
                               v_terminal_max=max(abs(v) for v in rr.voltage) if rr.voltage else None)
    fig, ax = plt.subplots()
    ax.semilogy(np.abs(rr.voltage), rr.current, ".-", label="terminal")
    ax.set_xlabel(r"$|V|$ (V)")
    ax.set_ylabel(r"$|I|$ (A/cm)")
    fig.savefig(OUT / "resistor_continuation.png", dpi=300)
    plt.close(fig)



if __name__ == "__main__":
    main()
