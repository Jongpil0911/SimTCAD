"""UNVALIDATED against literature for electrothermal I-V. Outputs go to results/selfheat_unvalidated/.

GaN HEMT (D-mode) Id-Vd: isothermal vs self-consistent electrothermal, several substrates.

Run: PYTHONPATH=src python scripts/selfheat_hemt_iv.py [substrates...]
Bias is ramped in 0.5 V steps (large jumps fail to converge on the GaN heterojunction).
"""
from __future__ import annotations

import json
import os

RAMP = float(os.environ.get("RAMP", "0.5"))
import sys
import time

import numpy as np

from simtcad.device.solver2d import SolverConfig
from simtcad.device.thermal import TBR_GAN_SUBSTRATE, ElectrothermalConfig, ElectrothermalDevice
from simtcad.geom.mesh2d import build_gan_hemt_dmode_2d

OUT = os.path.join(os.path.dirname(__file__), "..", "results", "selfheat_unvalidated")


def ramp(et, targets, isothermal, step=RAMP, log=None, budget_s=None, t_start=None):
    rows = []
    vd = 0.0
    for tgt in targets:
        if budget_s is not None and time.time() - t_start > budget_s:
            rows.append({"Vd": float(tgt), "converged": False, "stopped": "time budget"})
            break
        ok = True
        while vd < tgt - 1e-9:
            vd = min(vd + step, tgt)
            r = et.solve_bias({"drain": float(vd)}, isothermal=isothermal)
            if not r["converged"]:
                ok = False
                break
        if not ok:
            rows.append({"Vd": float(tgt), "converged": False})
            break
        h = r["heat"]
        w = np.maximum(h["node_power"], 0.0)
        tavg = float(np.sum(w * r["T_device"]) / np.sum(w)) if np.sum(w) > 0 else 300.0
        rows.append({"Vd": float(tgt), "converged": True,
                     "Id_A_per_mm": r["currents"]["drain"] / 10.0,
                     "P_joule_W_per_mm": h["joule_total"] / 10.0,
                     "P_contact_W_per_mm": h["contact_power"] / 10.0,
                     "T_peak_K": r["T_peak"], "T_pwavg_K": tavg,
                     "outer": r["outer_iterations"],
                     "t_s": (time.time() - t_start) if t_start else None})
        if log:
            q = rows[-1]
            print(f"  {log} Vd {q['Vd']:5.1f} Id {q['Id_A_per_mm']:.4f} P {q['P_joule_W_per_mm']:.3f}/"
                  f"{q['P_contact_W_per_mm']:.3f} Tpk {q['T_peak_K']:.1f} Tavg {q['T_pwavg_K']:.1f} "
                  f"outer {q['outer']} t {q['t_s']:.0f}s", flush=True)
    return rows


def run(sub, t_um=100, tbr=TBR_GAN_SUBSTRATE, vd_max=30.0, gamma=1.5, budget_s=None, step_vd=1.0):
    targets = list(np.arange(step_vd, vd_max + 1e-9, step_vd))
    t0 = time.time()
    sc = SolverConfig(mobility_model="gan_2deg", enable_srh=True, enable_incomplete_ionization=True,
                      enable_traps=True)
    cfg = ElectrothermalConfig(substrate=sub, substrate_thickness_cm=t_um * 1e-4, tbr_m2K_W=tbr,
                               lateral_margin_cm=200e-4, tol_T=0.01, mobility_exponent=gamma)
    out = {"substrate": sub, "thickness_um": t_um, "tbr_m2K_W": tbr, "mobility_exponent": gamma}
    et = ElectrothermalDevice(build_gan_hemt_dmode_2d(), sc, cfg)
    et.solve_equilibrium()
    if os.environ.get("SH_ONLY") == "1":
        out["isothermal"] = []
    else:
        out["isothermal"] = ramp(et, targets, True, log=f"{sub} iso", budget_s=budget_s, t_start=t0)
    et = ElectrothermalDevice(build_gan_hemt_dmode_2d(), sc, cfg)
    et.solve_equilibrium()
    out["selfheating"] = ramp(et, targets, False, log=f"{sub} sh ", budget_s=budget_s, t_start=t0)
    out["time_s"] = time.time() - t0
    # temperature map at the last converged self-heating bias
    if et.T_thermal is not None and np.all(np.isfinite(et.T_thermal)):
        np.savez(os.path.join(OUT, f"hemt_Tmap_{sub}.npz"), x=et.grid.x, y=et.grid.y,
                 T=et.thermal.geometric_T(et.T_thermal, "upper"))
    return out


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    subs = sys.argv[1:] or ["sic"]
    path = os.path.join(OUT, "hemt_iv.json")
    data = json.load(open(path)) if os.path.exists(path) else {}
    for s in subs:
        tbr = 0.0 if s == "sapphire" else TBR_GAN_SUBSTRATE
        vd_max = float(os.environ.get("VD_MAX", "30"))
        budget = float(os.environ.get("BUDGET_S", "270"))
        t_um = float(os.environ.get("T_UM", "100"))
        key = s if t_um == 100 else f"{s}_{int(t_um)}um"
        res_ = run(s, t_um=t_um, tbr=tbr, vd_max=vd_max, budget_s=budget)
        data = json.load(open(path)) if os.path.exists(path) else {}
        res_["validation_status"] = "unvalidated against literature"
        data[key] = res_
        json.dump(data, open(path, "w"), indent=1)
        s = key
        sh = [r for r in data[s]["selfheating"] if r["converged"]]
        iso = [r for r in data[s]["isothermal"] if r["converged"]]
        print(s, "iso pts", len(iso), "sh pts", len(sh), "t", round(data[s]["time_s"], 1), flush=True)
        for a, b in zip(iso, sh):
            print(f"  Vd {a['Vd']:5.1f}  iso {a['Id_A_per_mm']:.4f}  sh {b['Id_A_per_mm']:.4f}  "
                  f"P {b['P_joule_W_per_mm']:.3f}/{b['P_contact_W_per_mm']:.3f}  Tpk {b['T_peak_K']:.1f} "
                  f"Tavg {b['T_pwavg_K']:.1f} outer {b['outer']}", flush=True)
