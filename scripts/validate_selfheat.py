"""Self-heating validation: analytic slab, multilayer + TBR, 2D spreading, substrate comparison,
GaN HEMT Id-Vd with negative differential output conductance.

Run: PYTHONPATH=src python scripts/validate_selfheat.py
"""
from __future__ import annotations

import json
import os
import time

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import scienceplots  # noqa: F401

plt.style.use(["science", "ieee", "no-latex"])

from simtcad.device.thermal import (  # noqa: E402
    THERMAL_MATERIALS, TBR_GAN_SUBSTRATE, ElectrothermalConfig, ElectrothermalDevice,
    ThermalBC, ThermalGrid, ThermalSolver, joule_heat, theta300, theta300_inverse,
)
from simtcad.geom.mesh2d import build_gan_hemt_dmode_2d  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "..", "results", "selfheat")
os.makedirs(OUT, exist_ok=True)
summary: dict = {}


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- T4-1 1D slab
def slab():
    L = 10e-4
    ny, nx = 41, 3
    y = np.linspace(0, L, ny)
    x = np.linspace(0, 1e-4, nx)
    H = 1e8
    res = {}
    fig, ax = plt.subplots()
    for nl in (False, True):
        g = ThermalGrid(x, y, np.full((ny - 1, nx - 1), "gan", dtype=object), dict(THERMAL_MATERIALS))
        s = ThermalSolver(g)
        P = H * (s.vol_lower + s.vol_upper)
        b, _ = s.boundary_nodes("bottom")
        r = s.solve(P, [ThermalBC(b, "dirichlet", 300.0)], nonlinear=nl)
        T = s.geometric_T(r["T"])[:, 1]
        k = 2.0
        th = H / k * (L * y - y ** 2 / 2)
        Ta = 300 + th if not nl else theta300_inverse(THERMAL_MATERIALS["gan"], th)
        err = float(np.max(np.abs(T - Ta)) / np.max(Ta - 300))
        res["nonlinear" if nl else "constant_kappa"] = {"max_rel_err": err, "dT_top": float(T[-1] - 300),
                                                        "dT_top_analytic": float(Ta[-1] - 300)}
        ax.plot(y * 1e4, Ta - 300, "-", label=("analytic, $\\kappa(T)$" if nl else "analytic, const $\\kappa$"))
        ax.plot(y * 1e4, T - 300, "o", ms=2, mfc="none", label=("FVM, $\\kappa(T)$" if nl else "FVM, const $\\kappa$"))
    # Robin bottom
    g = ThermalGrid(x, y, np.full((ny - 1, nx - 1), "gan", dtype=object), dict(THERMAL_MATERIALS))
    s = ThermalSolver(g)
    P = H * (s.vol_lower + s.vol_upper)
    b, lb = s.boundary_nodes("bottom")
    Rext = 1e-7
    r = s.solve(P, [ThermalBC(b, "robin", 300.0, Rext, lb)], nonlinear=True)
    T = s.geometric_T(r["T"])[:, 1]
    Tb = 300 + H * L * Rext * 1e4
    Ta = theta300_inverse(THERMAL_MATERIALS["gan"], theta300(THERMAL_MATERIALS["gan"], Tb) + H / 2.0 * (L * y - y ** 2 / 2))
    res["robin_nonlinear"] = {"max_rel_err": float(np.max(np.abs(T - Ta)) / np.max(Ta - 300)),
                              "dT_bottom": float(T[0] - 300), "dT_bottom_analytic": float(Tb - 300)}
    ax.plot(y * 1e4, T - 300, "s", ms=2, mfc="none", label="FVM, Robin bottom")
    ax.set_xlabel(r"Distance from heat sink $y$ ($\mu$m)")
    ax.set_ylabel(r"$T - 300$ (K)")
    ax.legend(fontsize=5)
    save(fig, "slab_1d_analytic.png")
    summary["T4-1_slab"] = res
    print("slab", json.dumps(res))


# ---------------------------------------------------------- T4-2 multilayer + TBR
def multilayer():
    t_gan, t_sub = 2e-4, 100e-4
    yg = np.linspace(0, t_gan, 11)
    ys = -np.linspace(0, t_sub, 60)[::-1][:-1]
    y = np.concatenate([ys, yg])
    x = np.linspace(0, 1e-4, 3)
    ny = y.size
    ymid = 0.5 * (y[1:] + y[:-1])
    cell = np.empty((ny - 1, 2), dtype=object)
    cell[ymid < 0] = "sic"
    cell[ymid >= 0] = "gan"
    iy_if = int(np.argmin(np.abs(y)))
    q = 5e4
    res = {}
    for tbr in (0.0, TBR_GAN_SUBSTRATE):
        for nl in (False, True):
            g = ThermalGrid(x, y, cell, dict(THERMAL_MATERIALS), interfaces=[(iy_if, tbr)] if tbr else [])
            s = ThermalSolver(g)
            P = np.zeros(s.n_unknowns)
            top, lt = s.boundary_nodes("top")
            P[top] += q * lt
            b, _ = s.boundary_nodes("bottom")
            r = s.solve(P, [ThermalBC(b, "dirichlet", 300.0)], nonlinear=nl)
            Ttop = s.geometric_T(r["T"])[-1, 1]
            mg, ms = THERMAL_MATERIALS["gan"], THERMAL_MATERIALS["sic"]
            if not nl:
                dTa = q * (t_gan / (mg.kappa_300 * 0.01) + t_sub / (ms.kappa_300 * 0.01) + tbr * 1e4)
            else:
                T_sub_top = theta300_inverse(ms, q * t_sub / (ms.kappa_300 * 0.01))
                T_gan_bot = T_sub_top + q * tbr * 1e4
                dTa = theta300_inverse(mg, theta300(mg, T_gan_bot) + q * t_gan / (mg.kappa_300 * 0.01)) - 300
            key = f"tbr_{tbr:.1e}_{'nl' if nl else 'const'}"
            res[key] = {"dT": float(Ttop - 300), "dT_analytic": float(dTa), "rel_err": float((Ttop - 300 - dTa) / dTa)}
            if tbr and nl:
                res[key]["tbr_jump"] = float(r["T"][s.upper[iy_if * 3 + 1]] - r["T"][iy_if * 3 + 1])
                res[key]["tbr_jump_expected"] = q * tbr * 1e4
    summary["T4-2_multilayer"] = res
    print("multilayer", json.dumps(res))


# ------------------------------------------------ 2D spreading resistance, Fourier series
def spreading_analytic(xq, W, t, kappa, q_flux, n_terms=4000):
    """Top-surface temperature rise of a slab (isothermal bottom, adiabatic sides) with a
    uniform heat flux q_flux on the top over the strips given by boolean mask evaluation xq."""
    # q(x) cosine coefficients computed by sampling on a fine grid
    xs = (np.arange(200001) + 0.5) / 200001 * W
    q = np.where(xq(xs), q_flux, 0.0)
    dxs = W / xs.size
    T = np.full(xq_eval.size, np.sum(q) * dxs / W * t / kappa)
    for mm in range(1, n_terms + 1):
        k = mm * np.pi / W
        qm = 2.0 / W * np.sum(q * np.cos(k * xs)) * dxs
        T += qm / (kappa * k) * np.tanh(k * t) * np.cos(k * xq_eval)
    return T


def spreading():
    global xq_eval
    W, t = 200e-4, 100e-4
    Lg = 1e-4  # 1 um heater
    q = 1e6  # W/cm2 -> 10 W/mm
    from simtcad.geom.mesh2d import merge_grid_segments
    x = merge_grid_segments([np.linspace(0, W / 2 - Lg, 60)[:-1], np.linspace(W / 2 - Lg, W / 2 + Lg, 81),
                             np.linspace(W / 2 + Lg, W, 60)[1:]])
    nx = x.size
    y = np.concatenate([[0.0], np.cumsum(np.geomspace(4e-4, 0.002e-4, 160))])
    y = y / y[-1] * t
    ny = y.size
    cell = np.full((ny - 1, nx - 1), "sic", dtype=object)
    g = ThermalGrid(x, y, cell, dict(THERMAL_MATERIALS))
    s = ThermalSolver(g)
    P = np.zeros(s.n_unknowns)
    top, lt = s.boundary_nodes("top")
    xt = g.x
    # overlap of each boundary node's control length with the heater strip
    xl = xt - np.concatenate([[0.0], 0.5 * np.diff(xt)])
    xr = xt + np.concatenate([0.5 * np.diff(xt), [0.0]])
    ov = np.clip(np.minimum(xr, W / 2 + Lg / 2) - np.maximum(xl, W / 2 - Lg / 2), 0.0, None)
    P[top] += q * ov
    b, _ = s.boundary_nodes("bottom")
    r = s.solve(P, [ThermalBC(b, "dirichlet", 300.0)], nonlinear=False)
    Ttop = s.geometric_T(r["T"])[-1]
    xq_eval = xt
    Ta = 300 + spreading_analytic(lambda xx: np.abs(xx - W / 2) <= Lg / 2, W, t, 3.3, q)
    ic = nx // 2
    summary["spreading_2d"] = {"T_peak_fvm": float(Ttop[ic]), "T_peak_series": float(Ta[ic]),
                               "rel_err_peak": float((Ttop[ic] - Ta[ic]) / (Ta[ic] - 300))}
    fig, ax = plt.subplots()
    ax.plot((xt - W / 2) * 1e4, Ta - 300, "-", label="Fourier series")
    ax.plot((xt - W / 2) * 1e4, Ttop - 300, "o", ms=2, mfc="none", label="FVM")
    ax.set_xlim(-30, 30)
    ax.set_xlabel(r"$x$ ($\mu$m)")
    ax.set_ylabel(r"Surface $T - 300$ (K)")
    ax.legend()
    save(fig, "spreading_2d_series.png")
    print("spreading", summary["spreading_2d"])


# ---------------------------------------------- GaN HEMT Rth vs substrate / thickness
def rth_substrates():
    res = {}
    curves = {}
    for sub in ("sic", "si", "sapphire"):
        for t_um in (50, 100, 200, 350):
            m = build_gan_hemt_dmode_2d()
            cfg = ElectrothermalConfig(substrate=sub, substrate_thickness_cm=t_um * 1e-4,
                                       lateral_margin_cm=max(100e-4, 2 * t_um * 1e-4), nonlinear_kappa=False)
            et = ElectrothermalDevice(m, None, cfg)
            et.solve_equilibrium()
            vd = 0.0
            while vd < 10 - 1e-9:
                vd += 1.0
                r = et.solver.solve_bias({"source": 0.0, "drain": vd, "gate": 0.0, "substrate": 0.0})
            h = joule_heat(et.solver, r)
            P = et.thermal.deposit_device_power(h["node_power"], et.dev_map)
            tr = et.thermal.solve(P, et.bcs, nonlinear=False)
            Tg = et.thermal.geometric_T(tr["T"], "upper").ravel()[et.dev_map]
            Pw = h["joule_total"]  # W/cm
            rth_peak = (Tg.max() - 300) / Pw * 10  # K mm / W
            # power-weighted
            w = np.maximum(h["node_power"], 0)
            rth_avg = (np.sum(w * Tg) / np.sum(w) - 300) / Pw * 10
            res[f"{sub}_{t_um}um"] = {"Rth_peak_Kmm_W": float(rth_peak), "Rth_pwavg_Kmm_W": float(rth_avg),
                                      "P_W_per_mm": float(Pw / 10)}
            print(sub, t_um, res[f"{sub}_{t_um}um"], flush=True)
    summary["Rth_substrates"] = res
    fig, ax = plt.subplots()
    for sub, mk in (("sic", "o"), ("si", "s"), ("sapphire", "^")):
        ts = [50, 100, 200, 350]
        ax.plot(ts, [res[f"{sub}_{t}um"]["Rth_peak_Kmm_W"] for t in ts], mk + "-", label=sub)
    ax.set_xlabel(r"Substrate thickness ($\mu$m)")
    ax.set_ylabel(r"$R_{th}$ (K mm/W)")
    ax.legend()
    save(fig, "rth_vs_substrate.png")


# --------------------------------------------------------- GaN HEMT Id-Vd self-heating
def hemt_iv():
    out = {}
    fig, ax = plt.subplots()
    fig2, ax2 = plt.subplots()
    cases = [("sic", 100, TBR_GAN_SUBSTRATE), ("si", 100, TBR_GAN_SUBSTRATE), ("sapphire", 100, 0.0)]
    vds = np.arange(1.0, 30.1, 1.0)
    for sub, t_um, tbr in cases:
        m = build_gan_hemt_dmode_2d()
        cfg = ElectrothermalConfig(substrate=sub, substrate_thickness_cm=t_um * 1e-4, tbr_m2K_W=tbr,
                                   lateral_margin_cm=200e-4, relaxation=1.0, tol_T=0.01)
        et = ElectrothermalDevice(m, None, cfg)
        et.solve_equilibrium()
        iso, sh, tp, pw = [], [], [], []
        t0 = time.time()
        for vd in vds:
            ri = et.solve_bias({"drain": float(vd)}, isothermal=True)
            iso.append(ri["currents"]["drain"] / 10)
        et.T_dev[:] = 300.0
        et.state = None
        # restart from equilibrium for the coupled sweep
        et.solver = None
        et.solve_equilibrium()
        last = None
        for vd in vds:
            r = et.solve_bias({"drain": float(vd)})
            sh.append(r["currents"]["drain"] / 10)
            tp.append(r["T_peak"])
            pw.append(r["heat"]["joule_total"] / 10)
            last = r
        out[sub] = {"Vd": vds.tolist(), "Id_isothermal_A_per_mm": iso, "Id_selfheating_A_per_mm": sh,
                    "T_peak_K": tp, "P_W_per_mm": pw, "time_s": time.time() - t0}
        gd = np.gradient(sh, vds)
        out[sub]["min_gd_mS_per_mm"] = float(gd.min() * 1e3)
        out[sub]["Vd_at_min_gd"] = float(vds[int(np.argmin(gd))])
        print(sub, "done", round(time.time() - t0, 1), "s", flush=True)
        ax.plot(vds, iso, "--", label=f"isothermal" if sub == "sic" else None, color="k" if sub == "sic" else "none")
        ax.plot(vds, sh, "-", label=f"self-heating, {sub}")
        ax2.plot(vds, tp, "-", label=sub)
        if sub == "sic" and last is not None:
            Tg = et.thermal.geometric_T(et.T_thermal, "upper")
            fig3, ax3 = plt.subplots()
            X, Y = np.meshgrid(et.grid.x * 1e4, et.grid.y * 1e4)
            pc = ax3.pcolormesh(X, Y, Tg, shading="gouraud", cmap="inferno")
            fig3.colorbar(pc, ax=ax3, label="T (K)")
            ax3.set_xlabel(r"$x$ ($\mu$m)")
            ax3.set_ylabel(r"$y$ ($\mu$m)")
            ax3.set_ylim(-30, 1)
            ax3.set_xlim(et.grid.x[0] * 1e4 + 150, et.grid.x[-1] * 1e4 - 150)
            save(fig3, "hemt_temperature_map_sic.png")
    ax.set_xlabel(r"$V_{DS}$ (V)")
    ax.set_ylabel(r"$I_D$ (A/mm)")
    ax.legend(fontsize=5)
    save(fig, "hemt_idvd_selfheating.png")
    ax2.set_xlabel(r"$V_{DS}$ (V)")
    ax2.set_ylabel(r"Peak lattice temperature (K)")
    ax2.legend()
    save(fig2, "hemt_tpeak_vs_vd.png")
    summary["hemt_iv"] = out


if __name__ == "__main__":
    import sys
    # Default: analytic verification only. "rth" and "iv" are unvalidated against literature;
    # their outputs are written to results/selfheat_unvalidated/.
    which = sys.argv[1:] or ["slab", "multilayer", "spreading"]
    legacy = [w for w in which if w in ("rth", "iv")]
    if legacy and len(legacy) != len(which):
        raise SystemExit("run unvalidated steps (rth, iv) separately from analytic steps")
    if legacy:
        OUT = os.path.join(OUT, "..", "selfheat_unvalidated")
        os.makedirs(OUT, exist_ok=True)
    for w in which:
        {"slab": slab, "multilayer": multilayer, "spreading": spreading, "rth": rth_substrates, "iv": hemt_iv}[w]()
    if not legacy:
        from selfheat_raman import ANALYTIC
        for key in ANALYTIC:
            if key in summary:
                summary[key]["reference"] = ANALYTIC[key]
    else:
        summary["validation_status"] = "unvalidated against literature"
    path = os.path.join(OUT, "summary.json")
    old = json.load(open(path)) if os.path.exists(path) else {}
    old.update(summary)
    json.dump(old, open(path, "w"), indent=1)
