"""Validation Cases 1, 2, and 3 for SimTCAD mixed-mode simulation.

1. Resistor-loaded TCAD PN diode: DC OP vs standalone device I-V load-line.
2. PN diode reverse recovery in an R-L circuit vs analytic stored-charge model
   (t_s = tau * ln(1 + I_F / I_R) and Kingston/Lax-Neustadter erf(sqrt(t_s/tau)) = I_F/(I_F+I_R)).
3. Resistor-loaded 2D NMOS inverter: mixed-mode DC sweep VTC vs standalone device load-line.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
from scipy.special import erfinv

import simtcad as ot
from simtcad.constants import MaterialParams
from simtcad.device.solver2d import DeviceSolver2D, SolverConfig
from simtcad.geom.mesh2d import build_mosfet_2d, build_pn_diode_2d
from simtcad.mixedmode import MixedModeConfig, PulseWaveform

OUT = Path(__file__).resolve().parents[1] / "results" / "mixedmode_val"
OUT.mkdir(parents=True, exist_ok=True)


def run_case1_diode_loadline() -> dict:
    print("=== Case 1: Resistor-Loaded TCAD Diode DC OP vs Load-Line ===")
    t0 = time.perf_counter()
    mesh = build_pn_diode_2d(
        length_um=2.0, height_um=0.5, junction_um=1.0,
        Na=1e16, Nd=1e16, nx_half=25, ny=3, width_cm=1.0,
    )
    cfg = SolverConfig(mobility_model="caughey_thomas", enable_srh=True)

    # Standalone device I-V curve
    sa = DeviceSolver2D(mesh, config=cfg)
    sa.solve_equilibrium()
    v_grid = np.linspace(0.0, 0.90, 91)
    i_grid = np.zeros_like(v_grid)
    for k, v in enumerate(v_grid):
        r = sa.solve_bias({"anode": float(v), "cathode": 0.0})
        i_grid[k] = float(r.currents["anode"])

    # Test 3 load-line operating points
    cases = [
        {"v_sup": 0.8, "r_load": 2000.0},
        {"v_sup": 1.0, "r_load": 500.0},
        {"v_sup": 1.5, "r_load": 100.0},
    ]
    rows = []
    for c in cases:
        v_sup, r_load = c["v_sup"], c["r_load"]
        ckt = (
            ot.circuit("diode_load")
            .add_vsource("V1", "in", "0", v_sup)
            .add_resistor("R1", "in", "n1", r_load)
            .add_device("D1", DeviceSolver2D(mesh, config=cfg), {"anode": "n1", "cathode": "0"})
        )
        dc = ckt.solve_dc()
        assert dc.converged
        vd_mm = dc.v("n1")
        id_mm = dc.device_currents["D1"]["anode"]

        # Load-line intersection on standalone I-V: f(v) = I_D(v) - (V_sup - v)/R
        diff = i_grid - (v_sup - v_grid) / r_load
        idx = int(np.where(np.diff(np.sign(diff)) != 0)[0][0])
        frac = -diff[idx] / (diff[idx + 1] - diff[idx])
        vd_ll = float(v_grid[idx] + frac * (v_grid[idx + 1] - v_grid[idx]))
        id_ll = (v_sup - vd_ll) / r_load

        # Exact standalone solve at vd_mm
        sa2 = DeviceSolver2D(mesh, config=cfg)
        sa2.solve_equilibrium()
        for vs in np.linspace(0.0, vd_mm, 8)[1:]:
            r_ex = sa2.solve_bias({"anode": float(vs), "cathode": 0.0})
        id_ex = float(r_ex.currents["anode"])

        dv_mv = abs(vd_mm - vd_ll) * 1e3
        di_pct = 100.0 * abs(id_mm - id_ll) / abs(id_ll)
        di_exact_pct = 100.0 * abs(id_mm - id_ex) / abs(id_ex)
        rows.append({
            "v_sup_V": v_sup, "r_load_Ohm": r_load,
            "vd_mm_V": vd_mm, "vd_ll_V": vd_ll, "dv_mV": dv_mv,
            "id_mm_A": id_mm, "id_ll_A": id_ll, "di_ll_pct": di_pct,
            "di_exact_pct": di_exact_pct, "outer_iters": dc.outer_iters,
        })
        print(f"  Vsup={v_sup}V R={r_load}Ohm: Vd={vd_mm:.6f}V (LL {vd_ll:.6f}V, dV={dv_mv:.4f}mV), "
              f"Id={id_mm:.4e}A (exact err={di_exact_pct:.4e}%), iters={dc.outer_iters}")

    np.savez(OUT / "case1_diode_loadline.npz", v_grid=v_grid, i_grid=i_grid)
    return {"rows": rows, "wall_time_s": time.perf_counter() - t0}


def run_case2_diode_reverse_recovery() -> dict:
    print("\n=== Case 2: Diode Reverse Recovery vs Analytic Stored-Charge Model ===")
    t0 = time.perf_counter()
    # Asymmetric p+-n long-base diode: tau_p = tau_n = 10 ns -> Lp ~ 3.5 um << 20 um n-base
    tau = 10.0e-9
    mesh = build_pn_diode_2d(
        length_um=25.0, height_um=0.5, junction_um=5.0,
        Na=1.0e18, Nd=1.0e16, nx_half=35, ny=3, width_cm=1.0,
    )
    mat = MaterialParams(tau_n=tau, tau_p=tau)
    cfg = SolverConfig(mobility_model="constant", enable_srh=True, enable_auger=False)

    # Test 2 ratios of I_F / I_R in an RL-limited reverse recovery circuit
    # Small L = 20 nH gives smooth di/dt while keeping L/R << t_s
    r_lim = 500.0
    l_ser = 50.0e-9  # L/R = 0.1 ns << t_s (~4-10 ns)
    vf = 1.25  # Forward supply -> I_F ~ (1.25 - 0.72)/500 ~ 1.06 mA
    vr_list = [0.6, 1.2, 2.4]
    rows = []
    traces = {}

    for vr in vr_list:
        t_sw = 2.0e-9
        t_fall = 0.2e-9
        t_end = 25.0e-9
        ckt = (
            ot.circuit(f"rr_vr_{vr}")
            .add_vsource("V1", "in", "0", PulseWaveform(vf, -vr, td=t_sw, tr=t_fall, tf=t_fall, pw=1e-6))
            .add_resistor("R1", "in", "n_rl", r_lim)
            .add_inductor("L1", "n_rl", "n_a", l_ser)
            .add_device("D1", DeviceSolver2D(mesh, mat=mat, config=cfg), {"anode": "n_a", "cathode": "0"})
        )
        tr = ckt.solve_transient(t_end=t_end, dt=0.15e-9, method="bdf2", adaptive=True, dt_max=0.25e-9)
        assert tr.converged
        t_arr = tr.time
        i_d = tr.device_currents["D1"]["anode"]
        v_d = tr.v("n_a")

        i_f = float(i_d[0])
        # Peak reverse current during storage plateau
        i_r_peak = float(-np.min(i_d))
        # Find zero-crossing t_zero after t_sw and end of storage t_s_end where V_d crosses 0 V
        # (classical definition: storage time ends when junction voltage drops to 0 V / current leaves plateau at 0.9*I_R)
        after_sw = t_arr >= t_sw
        t_post = t_arr[after_sw]
        i_post = i_d[after_sw]
        v_post = v_d[after_sw]

        # t_zero: where current crosses 0
        zc_idx = np.where(i_post <= 0.0)[0]
        t_zero = float(t_post[zc_idx[0]]) if len(zc_idx) else t_sw
        # t_rec_90: after peak reverse current, where |I_d| drops below 0.9 * I_R_peak
        idx_min = int(np.argmin(i_post))
        post_min_t = t_post[idx_min:]
        post_min_i = i_post[idx_min:]
        below_90 = np.where(post_min_i >= -0.90 * i_r_peak)[0]
        t_end_90 = float(post_min_t[below_90[0]]) if len(below_90) else float(t_post[-1])
        # Also where V_d crosses 0 V
        v_neg = np.where(v_post <= 0.0)[0]
        t_vzero = float(t_post[v_neg[0]]) if len(v_neg) else float(t_post[-1])

        t_s_90 = t_end_90 - t_zero
        t_s_v0 = t_vzero - t_zero

        # Analytic models:
        # 1) Lumped charge-control: t_s = tau * ln(1 + I_F / I_R)
        ratio = i_f / max(i_r_peak, 1e-12)
        t_s_cc = tau * math.log(1.0 + ratio)
        # 2) Exact 1D diffusion (Kingston 1954 / Lax & Neustadter 1954): erf(sqrt(t_s / tau)) = I_F / (I_F + I_R)
        erf_arg = i_f / (i_f + i_r_peak)
        t_s_kn = tau * float(erfinv(erf_arg) ** 2)

        err_cc_pct = 100.0 * (t_s_90 - t_s_cc) / t_s_cc
        err_kn_pct = 100.0 * (t_s_90 - t_s_kn) / t_s_kn
        err_kn_v0_pct = 100.0 * (t_s_v0 - t_s_kn) / t_s_kn

        rows.append({
            "vr_V": vr, "i_f_mA": i_f * 1e3, "i_r_mA": i_r_peak * 1e3, "if_ir_ratio": ratio,
            "t_s_90_ns": t_s_90 * 1e9, "t_s_v0_ns": t_s_v0 * 1e9,
            "t_s_cc_ns": t_s_cc * 1e9, "t_s_kn_ns": t_s_kn * 1e9,
            "err_cc_pct": err_cc_pct, "err_kn_pct": err_kn_pct, "err_kn_v0_pct": err_kn_v0_pct,
            "n_steps": tr.n_steps, "wall_time_s": tr.wall_time_s,
        })
        traces[f"t_{vr}"] = t_arr
        traces[f"i_{vr}"] = i_d
        traces[f"v_{vr}"] = v_d
        print(f"  Vr={vr}V: I_F={i_f*1e3:.3f}mA, I_R={i_r_peak*1e3:.3f}mA (IF/IR={ratio:.2f}) | "
              f"ts(90%)={t_s_90*1e9:.2f}ns, ts(V=0)={t_s_v0*1e9:.2f}ns | "
              f"Kingston={t_s_kn*1e9:.2f}ns (err={err_kn_pct:+.1f}% / {err_kn_v0_pct:+.1f}%), "
              f"CC={t_s_cc*1e9:.2f}ns (err={err_cc_pct:+.1f}%)")

    np.savez(OUT / "case2_diode_rr.npz", **traces)
    return {"tau_ns": tau * 1e9, "rows": rows, "wall_time_s": time.perf_counter() - t0}


def run_case3_nmos_resistor_inverter() -> dict:
    print("\n=== Case 3: Resistor-Loaded 2D NMOS Inverter VTC vs Standalone Load-Line ===")
    t0 = time.perf_counter()
    mesh = build_mosfet_2d(
        L_gate_um=1.0, t_ox_nm=15.0, Na_sub=1.0e17, Nd_sd=1.0e20,
        workfunction_shift=-0.56, width_cm=1.0, nx_ch=18,
    )
    cfg = SolverConfig(mobility_model="canali", enable_srh=True, enable_auger=False)
    vdd = 1.8
    w_um = 2.0
    r_load = 10.0e3  # 10 kOhm load resistor

    vin_vals = np.linspace(0.0, vdd, 19)
    ckt = (
        ot.circuit("nmos_res_inv")
        .add_vsource("VDD", "vdd", "0", vdd)
        .add_vsource("VIN", "in", "0", 0.0)
        .add_resistor("RL", "vdd", "out", r_load)
        .add_device(
            "M1",
            DeviceSolver2D(mesh, config=cfg),
            {"drain": "out", "gate": "in", "source": "0", "bulk": "0"},
            width_um=w_um,
        )
    )
    sw = ckt.dc_sweep("VIN", vin_vals)
    assert sw.converged
    vout_mm = sw.v("out")
    id_mm = sw.device_currents["M1"]["drain"]

    # Standalone verification at every sweep point: solve standalone 2D NMOS at (vg=vin, vd=vout_mm)
    # and check I_D_standalone * (W_cm) == (Vdd - Vout) / R_load
    sa = DeviceSolver2D(mesh, config=cfg)
    sa.solve_equilibrium()
    w_cm = w_um * 1e-4
    id_sa = np.zeros_like(vin_vals)
    i_rl = (vdd - vout_mm) / r_load
    for k, (vg, vd) in enumerate(zip(vin_vals, vout_mm)):
        r = sa.solve_bias({"source": 0.0, "bulk": 0.0, "drain": float(vd), "gate": float(vg)})
        id_sa[k] = float(r.currents["drain"]) * w_cm

    max_kcl_err_A = float(np.max(np.abs(id_mm - i_rl)))
    max_sa_err_A = float(np.max(np.abs(id_mm - id_sa)))
    rel_sa_err_pct = 100.0 * max_sa_err_A / float(np.max(np.abs(id_sa)))
    # Equivalent voltage error on VTC: dV = dI * R_load
    max_vtc_err_mV = float(np.max(np.abs(id_sa - i_rl)) * r_load * 1e3)

    print(f"  19-point VTC converged in {sw.wall_time_s:.2f}s")
    print(f"  Vout(0V)={vout_mm[0]:.4f}V, Vout(1.8V)={vout_mm[-1]:.4f}V")
    print(f"  Max KCL err={max_kcl_err_A:.3e}A, Max standalone Id err={rel_sa_err_pct:.4e}% (equiv dV={max_vtc_err_mV:.4f}mV)")

    np.savez(OUT / "case3_nmos_inv.npz", vin=vin_vals, vout=vout_mm, id_mm=id_mm, id_sa=id_sa, i_rl=i_rl)
    return {
        "vdd_V": vdd, "r_load_Ohm": r_load, "w_um": w_um,
        "vout_low_V": float(vout_mm[-1]), "vout_high_V": float(vout_mm[0]),
        "max_kcl_err_A": max_kcl_err_A,
        "max_sa_rel_err_pct": rel_sa_err_pct,
        "max_vtc_equiv_err_mV": max_vtc_err_mV,
        "wall_time_s": time.perf_counter() - t0,
    }


if __name__ == "__main__":
    out = {
        "case1": run_case1_diode_loadline(),
        "case2": run_case2_diode_reverse_recovery(),
        "case3": run_case3_nmos_resistor_inverter(),
    }
    (OUT / "val_123.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\nSaved val_123.json")
