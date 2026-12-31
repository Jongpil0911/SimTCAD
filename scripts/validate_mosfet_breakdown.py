"""Off-state drain breakdown of the planar n-MOSFET (decks/mosfet_bv.otd, triage fixture mos_bv)."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scienceplots  # noqa: F401

from simtcad.device.breakdown import breakdown_sweep
from simtcad.device.breakdown_deck import run_breakdown_deck
from simtcad.device.impact import ImpactIonizationModel
from simtcad.device.impact_solver import disable_impact_ionization
from simtcad.device.ionization_integral import edge_electric_field, ionization_integrals, _cumtrapz
from simtcad.geom.mesh2d import build_mosfet_2d
from simtcad.device.solver2d import DeviceSolver2D, SolverConfig

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "breakdown_validation" / "mosfet"
OUT.mkdir(parents=True, exist_ok=True)
plt.style.use(["science", "ieee"])
plt.rcParams["text.usetex"] = False


def surface_integrals(s, model):
    """Ionization integrals along the Si surface row: driving force |E| and |grad phi_n,p|."""
    m = s.mesh
    vt = s.V_T
    psi = np.asarray(s.psi).reshape(m.ny, m.nx)
    n = np.maximum(np.asarray(s.n).reshape(m.ny, m.nx), 1e-100)
    p = np.maximum(np.asarray(s.p).reshape(m.ny, m.nx), 1e-100)
    phin = psi - vt * np.log(n / s.mat.ni)
    phip = psi + vt * np.log(p / s.mat.ni)
    x, y, Ex, Ey = edge_electric_field(s)
    semi_rows = np.where(s.is_si.reshape(m.ny, m.nx).any(axis=1))[0]
    j = semi_rows[-1]
    Em = np.hypot(Ex, Ey)[j]
    ie = ionization_integrals(x, Em, model)["I"]
    gn = np.abs(np.gradient(phin[j], x))
    gp = np.abs(np.gradient(phip[j], x))
    an = model.coefficients(gn, gn)[0]
    ap = model.coefficients(gp, gp)[1]
    cum = _cumtrapz(an - ap, x)
    I_n = float(np.trapezoid(an * np.exp(np.clip(-cum, -700, 700)), x))
    I_p = float(np.trapezoid(ap * np.exp(np.clip(cum[-1] - cum, -700, 700)), x))
    return ie, max(I_n, I_p)


def main():
    summary = {}
    curves = {}
    for drive in ("electric_field", "grad_quasi_fermi"):
        mos = build_mosfet_2d(workfunction_shift=-0.56)
        s = DeviceSolver2D(mos, config=SolverConfig(mobility_model="canali", enable_auger=True, max_newton_iter=80))
        mdl = ImpactIonizationModel("van_overstraeten", driving_force=drive)
        r = breakdown_sweep(s, "drain", 60.0, fixed_biases={"gate": 0.0}, compliance=1e-4,
                            initial_step=1.0, model=mdl)
        curves[drive] = (np.asarray(r.voltage), np.asarray(r.current))
        summary[drive] = dict(bv=r.bv, criterion=r.bv_criterion, stopped_by=r.stopped_by)
        print(drive, summary[drive], flush=True)
    mos = build_mosfet_2d(workfunction_shift=-0.56)
    s = DeviceSolver2D(mos, config=SolverConfig(mobility_model="canali", enable_auger=True, max_newton_iter=80))
    r = breakdown_sweep(s, "drain", 30.0, fixed_biases={"gate": 0.0}, compliance=None, initial_step=1.0, model=None)
    curves["no_avalanche"] = (np.asarray(r.voltage), np.asarray(r.current))

    # ionization integrals vs drain bias (no avalanche feedback)
    mos = build_mosfet_2d(workfunction_shift=-0.56)
    s = DeviceSolver2D(mos, config=SolverConfig(mobility_model="canali", enable_auger=True, max_newton_iter=80))
    s.solve_equilibrium()
    model = ImpactIonizationModel("van_overstraeten")
    iv = []
    for v in np.arange(1.0, 14.01, 0.5):
        s.solve_bias({"drain": float(v), "gate": 0.0})
        ie, iq = surface_integrals(s, model)
        iv.append((float(v), ie, iq))
    iv = np.asarray(iv)

    def cross(col):
        for k in range(1, len(iv)):
            if iv[k - 1, col] < 1.0 <= iv[k, col]:
                f = (1.0 - iv[k - 1, col]) / (iv[k, col] - iv[k - 1, col])
                return float(iv[k - 1, 0] + f * (iv[k, 0] - iv[k - 1, 0]))
        return None
    summary["bv_integral_surface_E"] = cross(1)
    summary["bv_integral_surface_qfl"] = cross(2)
    print(summary, flush=True)

    with (OUT / "mosfet_bv_curves.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["drive", "V_drain", "I_drain_A_per_cm"])
        for k, (V, I) in curves.items():
            for v, i in zip(V, I):
                w.writerow([k, f"{v:.6g}", f"{i:.6e}"])
    with (OUT / "mosfet_surface_integrals.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["V_drain", "I_surface_absE", "I_surface_grad_quasi_fermi"])
        w.writerows([[f"{a:.4g}", f"{b:.6e}", f"{c:.6e}"] for a, b, c in iv])
    (OUT / "mosfet_bv_summary.json").write_text(json.dumps(summary, indent=2))

    fig, ax = plt.subplots()
    for k, lab, st in (("electric_field", r"avalanche, $F=|E_{\parallel}|$", "-"),
                       ("grad_quasi_fermi", r"avalanche, $F=|\nabla\phi_{n,p}|$", "--"),
                       ("no_avalanche", "no avalanche", ":")):
        V, I = curves[k]
        ax.semilogy(V, np.maximum(I, 1e-16), st, label=lab)
    ax.axhline(1e-4, color="gray", lw=0.5)
    ax.set_xlabel(r"$V_D$ (V)")
    ax.set_ylabel(r"$|I_D|$ (A/cm)")
    ax.set_xlim(0, 32)
    ax.legend(fontsize=6)
    fig.savefig(OUT / "mosfet_drain_breakdown.png", dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots()
    ax.semilogy(iv[:, 0], iv[:, 1], "o-", ms=3, label=r"surface, $F=|\mathbf{E}|$")
    ax.semilogy(iv[:, 0], iv[:, 2], "s--", ms=3, label=r"surface, $F=|\nabla\phi_{n,p}|$")
    ax.axhline(1.0, color="k", lw=0.5)
    ax.set_xlabel(r"$V_D$ (V)")
    ax.set_ylabel("ionization integral")
    ax.legend(fontsize=6)
    fig.savefig(OUT / "mosfet_ionization_integral.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
