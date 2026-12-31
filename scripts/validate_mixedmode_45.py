"""Validation Cases 4 and 5 for SimTCAD mixed-mode simulation.

4. TCAD CMOS inverter (DC VTC + transient t_pHL, t_pLH, t_pd) vs BSIM4/ngspice
   fitted from the exact same 2D TCAD NMOS and PMOS devices via simtcad.dtco.
5. 3-stage TCAD CMOS ring oscillator (6 live 2D DD MOSFETs) vs 1 / (2 * N * t_pd)
   and vs BSIM4/ngspice 3-stage ring oscillator.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

import simtcad as ot
from simtcad.device.solver2d import DeviceSolver2D, SolverConfig
from simtcad.dtco.bsim4 import BSIM4ModelCard, fit_bsim4
from simtcad.dtco.ngspice import run_ngspice_batch
from simtcad.dtco.tcad_extract import simulate_mosfet_dataset
from simtcad.geom.mesh2d import build_mosfet_2d, build_pmos_2d
from simtcad.mixedmode import MixedModeConfig, PulseWaveform

OUT = Path(__file__).resolve().parents[1] / "results" / "mixedmode_val"
OUT.mkdir(parents=True, exist_ok=True)


def first_crossing(t: np.ndarray, v: np.ndarray, thresh: float, rising: bool, t_min: float = 0.0) -> float:
    mask = t >= t_min
    tm, vm = t[mask], v[mask]
    for i in range(len(tm) - 1):
        if rising and vm[i] < thresh <= vm[i + 1]:
            f = (thresh - vm[i]) / max(vm[i + 1] - vm[i], 1e-30)
            return float(tm[i] + f * (tm[i + 1] - tm[i]))
        if (not rising) and vm[i] > thresh >= vm[i + 1]:
            f = (vm[i] - thresh) / max(vm[i] - vm[i + 1], 1e-30)
            return float(tm[i] + f * (tm[i + 1] - tm[i]))
    raise RuntimeError(f"No {'rising' if rising else 'falling'} crossing at {thresh} V after t={t_min}")


def all_rising_crossings(t: np.ndarray, v: np.ndarray, thresh: float, t_min: float = 0.0) -> list[float]:
    mask = t >= t_min
    tm, vm = t[mask], v[mask]
    out: list[float] = []
    for i in range(len(tm) - 1):
        if vm[i] < thresh <= vm[i + 1]:
            f = (thresh - vm[i]) / max(vm[i + 1] - vm[i], 1e-30)
            out.append(float(tm[i] + f * (tm[i + 1] - tm[i])))
    return out


def main() -> None:
    t_total0 = time.perf_counter()
    vdd = 1.8
    wn_um, wp_um = 2.0, 4.0
    wn_m, wp_m, l_m = wn_um * 1e-6, wp_um * 1e-6, 1.0e-6
    cload = 10.0e-15  # 10 fF
    nx_ch = 16

    print("=== Step A: Extract 2D TCAD NMOS/PMOS datasets & fit BSIM4 (nx_ch=16) ===")
    t0 = time.perf_counter()
    n_json, p_json = OUT / "nmos_bsim4.json", OUT / "pmos_bsim4.json"
    if n_json.exists() and p_json.exists():
        nmos_card = BSIM4ModelCard.from_json(n_json)
        pmos_card = BSIM4ModelCard.from_json(p_json)
    else:
        ds_n = simulate_mosfet_dataset("nmos", L_gate_um=1.0, t_ox_nm=15.0, nx_ch=nx_ch, n_vg=13, n_vd=11, idvd_vgs=(0.8, 1.2, 1.8), include_cv=False)
        ds_p = simulate_mosfet_dataset("pmos", L_gate_um=1.0, t_ox_nm=15.0, nx_ch=nx_ch, n_vg=13, n_vd=11, idvd_vgs=(0.8, 1.2, 1.8), include_cv=False)
        fit_n = fit_bsim4(ds_n, max_nfev=25)
        fit_p = fit_bsim4(ds_p, max_nfev=25)
        nmos_card, pmos_card = fit_n.model, fit_p.model
        n_json.write_text(json.dumps(asdict(nmos_card), indent=2), encoding="utf-8")
        p_json.write_text(json.dumps(asdict(pmos_card), indent=2), encoding="utf-8")
    print(f"  BSIM4 fit done in {time.perf_counter() - t0:.1f}s "
          f"(NMOS Vth0={nmos_card.vth0:.3f}V, PMOS Vth0={pmos_card.vth0:.3f}V)")

    # Build the exact same 2D meshes for mixed-mode TCAD
    mesh_n = build_mosfet_2d(
        L_gate_um=1.0, t_ox_nm=15.0, Na_sub=1.0e17, Nd_sd=1.0e20,
        workfunction_shift=-0.56, width_cm=1.0, nx_ch=nx_ch,
    )
    mesh_p = build_pmos_2d(
        L_gate_um=1.0, t_ox_nm=15.0, Nd_sub=1.0e17, Na_sd=1.0e20,
        workfunction_shift=+0.56, width_cm=1.0, nx_ch=nx_ch,
    )
    cfg = SolverConfig(mobility_model="canali", enable_srh=True, enable_auger=False)

    # ------------------------------------------------------------------
    # Case 4a: CMOS Inverter DC VTC (TCAD Mixed-Mode vs BSIM4/ngspice)
    # ------------------------------------------------------------------
    print("\n=== Case 4a: CMOS Inverter DC VTC (TCAD Mixed-Mode vs BSIM4/ngspice) ===")
    vin_vtc = np.linspace(0.0, vdd, 19)
    ckt_vtc = (
        ot.circuit("cmos_inv_vtc")
        .add_vsource("VDD", "vdd", "0", vdd)
        .add_vsource("VIN", "in", "0", 0.0)
        .add_device("MN", DeviceSolver2D(mesh_n, config=cfg), {"drain": "out", "gate": "in", "source": "0", "bulk": "0"}, width_um=wn_um)
        .add_device("MP", DeviceSolver2D(mesh_p, config=cfg), {"drain": "out", "gate": "in", "source": "vdd", "bulk": "vdd"}, width_um=wp_um)
    )
    sw_vtc = ckt_vtc.dc_sweep("VIN", vin_vtc)
    assert sw_vtc.converged
    vout_tcad_vtc = sw_vtc.v("out")
    # Switching threshold Vm where Vout == Vin
    diff_tcad = vout_tcad_vtc - vin_vtc
    idx_m = int(np.where(np.diff(np.sign(diff_tcad)) != 0)[0][0])
    vm_tcad = float(vin_vtc[idx_m] - diff_tcad[idx_m] * (vin_vtc[idx_m + 1] - vin_vtc[idx_m]) / (diff_tcad[idx_m + 1] - diff_tcad[idx_m]))

    # BSIM4/ngspice VTC
    vtc_net = f"""* BSIM4 CMOS inverter VTC
{nmos_card.to_spice()}
{pmos_card.to_spice()}
VDD vdd 0 {vdd}
VIN in 0 0
MN out in 0 0 {nmos_card.name} W={wn_m:.6e} L={l_m:.6e}
MP out in vdd vdd {pmos_card.name} W={wp_m:.6e} L={l_m:.6e}
.control
dc VIN 0 {vdd} {vdd/18:.6f}
wrdata vtc.dat v(in) v(out)
quit
.endc
.end
"""
    ng_vtc = run_ngspice_batch(vtc_net, output_files=["vtc.dat"]).data["vtc.dat"]
    vin_bsim, vout_bsim = ng_vtc[:, 1], ng_vtc[:, 3]
    diff_b = vout_bsim - vin_bsim
    idx_mb = int(np.where(np.diff(np.sign(diff_b)) != 0)[0][0])
    vm_bsim = float(vin_bsim[idx_mb] - diff_b[idx_mb] * (vin_bsim[idx_mb + 1] - vin_bsim[idx_mb]) / (diff_b[idx_mb + 1] - diff_b[idx_mb]))
    vm_err_mV = abs(vm_tcad - vm_bsim) * 1e3
    vm_err_pct = 100.0 * abs(vm_tcad - vm_bsim) / vdd
    print(f"  TCAD VTC: Vm={vm_tcad:.4f}V (in {sw_vtc.wall_time_s:.1f}s) | BSIM4 Vm={vm_bsim:.4f}V | diff={vm_err_mV:.1f}mV ({vm_err_pct:.2f}% VDD)")

    # ------------------------------------------------------------------
    # Case 4b: CMOS Inverter Transient (TCAD Mixed-Mode vs BSIM4/ngspice)
    # ------------------------------------------------------------------
    print("\n=== Case 4b: CMOS Inverter Transient t_pd (TCAD Mixed-Mode vs BSIM4/ngspice) ===")
    # Pulse: 0 -> 1.8V at t=0.5ns (tr=0.1ns), hold 2.5ns, 1.8 -> 0V at t=3.1ns (tf=0.1ns), t_end=6.0ns
    td_p, tr_p, tf_p, pw_p, t_end_inv = 0.5e-9, 0.1e-9, 0.1e-9, 2.5e-9, 6.0e-9
    ckt_tr = (
        ot.circuit("cmos_inv_tran")
        .add_vsource("VDD", "vdd", "0", vdd)
        .add_vsource("VIN", "in", "0", PulseWaveform(0.0, vdd, td=td_p, tr=tr_p, tf=tf_p, pw=pw_p))
        .add_capacitor("CL", "out", "0", cload)
        .add_device("MN", DeviceSolver2D(mesh_n, config=cfg), {"drain": "out", "gate": "in", "source": "0", "bulk": "0"}, width_um=wn_um)
        .add_device("MP", DeviceSolver2D(mesh_p, config=cfg), {"drain": "out", "gate": "in", "source": "vdd", "bulk": "vdd"}, width_um=wp_um)
    )
    tr_tcad = ckt_tr.solve_transient(t_end=t_end_inv, dt=0.05e-9, method="bdf2", adaptive=True, dt_max=0.08e-9)
    assert tr_tcad.converged

    t_in_rise = first_crossing(tr_tcad.time, tr_tcad.v("in"), 0.5 * vdd, rising=True)
    t_out_fall = first_crossing(tr_tcad.time, tr_tcad.v("out"), 0.5 * vdd, rising=False, t_min=td_p)
    t_in_fall = first_crossing(tr_tcad.time, tr_tcad.v("in"), 0.5 * vdd, rising=False, t_min=td_p + pw_p)
    t_out_rise = first_crossing(tr_tcad.time, tr_tcad.v("out"), 0.5 * vdd, rising=True, t_min=td_p + pw_p)
    t_phl_tcad = t_out_fall - t_in_rise
    t_plh_tcad = t_out_rise - t_in_fall
    t_pd_tcad = 0.5 * (t_phl_tcad + t_plh_tcad)

    # Identical single-stage inverter in BSIM4/ngspice
    tran_net = f"""* BSIM4 CMOS inverter transient
{nmos_card.to_spice()}
{pmos_card.to_spice()}
VDD vdd 0 {vdd}
VIN in 0 PULSE(0 {vdd} {td_p:.6e} {tr_p:.6e} {tf_p:.6e} {pw_p:.6e} 1)
CL out 0 {cload:.6e}
MN out in 0 0 {nmos_card.name} W={wn_m:.6e} L={l_m:.6e}
MP out in vdd vdd {pmos_card.name} W={wp_m:.6e} L={l_m:.6e}
.control
tran 10p {t_end_inv:.6e}
wrdata tran.dat v(in) v(out)
quit
.endc
.end
"""
    ng_tr = run_ngspice_batch(tran_net, output_files=["tran.dat"]).data["tran.dat"]
    t_ng, vin_ng, vout_ng = ng_tr[:, 0], ng_tr[:, 1], ng_tr[:, 3]
    t_phl_bsim = first_crossing(t_ng, vout_ng, 0.5 * vdd, False, td_p) - first_crossing(t_ng, vin_ng, 0.5 * vdd, True)
    t_plh_bsim = first_crossing(t_ng, vout_ng, 0.5 * vdd, True, td_p + pw_p) - first_crossing(t_ng, vin_ng, 0.5 * vdd, False, td_p + pw_p)
    t_pd_bsim = 0.5 * (t_phl_bsim + t_plh_bsim)

    tpd_err_pct = 100.0 * (t_pd_tcad - t_pd_bsim) / t_pd_bsim
    print(f"  TCAD inv: t_pHL={t_phl_tcad*1e12:.1f}ps, t_pLH={t_plh_tcad*1e12:.1f}ps, t_pd={t_pd_tcad*1e12:.1f}ps "
          f"({tr_tcad.n_steps} steps, {tr_tcad.wall_time_s:.1f}s)")
    print(f"  BSIM4 inv: t_pHL={t_phl_bsim*1e12:.1f}ps, t_pLH={t_plh_bsim*1e12:.1f}ps, t_pd={t_pd_bsim*1e12:.1f}ps | diff={tpd_err_pct:+.1f}%")

    # ------------------------------------------------------------------
    # Case 5: 3-Stage TCAD CMOS Ring Oscillator (6 live 2D DD MOSFETs!)
    # ------------------------------------------------------------------
    print("\n=== Case 5: 3-Stage TCAD CMOS Ring Oscillator (6 live 2D MOSFETs) ===")
    # Use a 20 uA kick current pulse on n0 for 0.1 ns to break metastable DC symmetry
    ckt_ro = (
        ot.circuit("cmos_ring3")
        .add_vsource("VDD", "vdd", "0", vdd)
        .add_isource("IKICK", "n0", "0", PulseWaveform(0.0, 40.0e-6, td=0.05e-9, tr=0.02e-9, tf=0.02e-9, pw=0.10e-9))
        .add_capacitor("C0", "n0", "0", cload)
        .add_capacitor("C1", "n1", "0", cload)
        .add_capacitor("C2", "n2", "0", cload)
    )
    stage_pairs = [("n0", "n1"), ("n1", "n2"), ("n2", "n0")]
    for idx, (nin, nout) in enumerate(stage_pairs):
        ckt_ro.add_device(
            f"MN{idx}", DeviceSolver2D(mesh_n, config=cfg),
            {"drain": nout, "gate": nin, "source": "0", "bulk": "0"}, width_um=wn_um,
        )
        ckt_ro.add_device(
            f"MP{idx}", DeviceSolver2D(mesh_p, config=cfg),
            {"drain": nout, "gate": nin, "source": "vdd", "bulk": "vdd"}, width_um=wp_um,
        )

    # 3-stage ring period ~ 6 * t_pd ~ 6 * 0.4 ns ~ 2.4 ns -> run 7.5 ns for ~3 cycles
    t_end_ro = 7.5e-9
    tr_ro = ckt_ro.solve_transient(t_end=t_end_ro, dt=0.04e-9, method="bdf2", adaptive=True, dt_max=0.06e-9)
    assert tr_ro.converged
    crossings = all_rising_crossings(tr_ro.time, tr_ro.v("n0"), 0.5 * vdd, t_min=0.5e-9)
    periods = np.diff(crossings)
    if len(periods) >= 1:
        period_tcad = float(periods[-1])
        freq_tcad_mhz = 1.0 / (period_tcad * 1e6)
        t_pd_ring_tcad = period_tcad / (2.0 * 3.0)
    else:
        period_tcad = float("nan")
        freq_tcad_mhz = float("nan")
        t_pd_ring_tcad = float("nan")

    # Compare with BSIM4/ngspice 3-stage ring oscillator
    ro_net = f"""* BSIM4 3-stage ring oscillator
{nmos_card.to_spice()}
{pmos_card.to_spice()}
VDD vdd 0 {vdd}
IKICK n0 0 PULSE(0 40u 0.05n 0.02n 0.02n 0.10n 1)
C0 n0 0 {cload:.6e}
C1 n1 0 {cload:.6e}
C2 n2 0 {cload:.6e}
MN0 n1 n0 0 0 {nmos_card.name} W={wn_m:.6e} L={l_m:.6e}
MP0 n1 n0 vdd vdd {pmos_card.name} W={wp_m:.6e} L={l_m:.6e}
MN1 n2 n1 0 0 {nmos_card.name} W={wn_m:.6e} L={l_m:.6e}
MP1 n2 n1 vdd vdd {pmos_card.name} W={wp_m:.6e} L={l_m:.6e}
MN2 n0 n2 0 0 {nmos_card.name} W={wn_m:.6e} L={l_m:.6e}
MP2 n0 n2 vdd vdd {pmos_card.name} W={wp_m:.6e} L={l_m:.6e}
.control
tran 10p {t_end_ro:.6e}
wrdata ro.dat v(n0) v(n1) v(n2)
quit
.endc
.end
"""
    ng_ro = run_ngspice_batch(ro_net, output_files=["ro.dat"]).data["ro.dat"]
    t_ro_ng, vn0_ng = ng_ro[:, 0], ng_ro[:, 1]
    cr_ng = all_rising_crossings(t_ro_ng, vn0_ng, 0.5 * vdd, t_min=0.5e-9)
    per_ng = float(np.diff(cr_ng)[-1]) if len(cr_ng) >= 2 else float("nan")
    freq_ng_mhz = 1.0 / (per_ng * 1e6) if math.isfinite(per_ng) else float("nan")

    # Analytic 1/(2*N*t_pd) from stage-to-stage delay inside the ring (n0->n1->n2)
    # Also compare directly against single-stage t_pd (note: ring has FO1 gate cap + Cload whereas single-stage has Cload only)
    f_from_single_mhz = 1.0 / (2.0 * 3.0 * t_pd_tcad * 1e6)
    # Measure actual per-stage t_pd directly between n0 and n1 in the ring!
    t_r0 = crossings[-2] if len(crossings) >= 2 else crossings[0]
    t_f1 = first_crossing(tr_ro.time, tr_ro.v("n1"), 0.5 * vdd, False, t_min=t_r0)
    t_r2 = first_crossing(tr_ro.time, tr_ro.v("n2"), 0.5 * vdd, True, t_min=t_f1)
    t_phl_stage = t_f1 - t_r0
    t_plh_stage = t_r2 - t_f1
    t_pd_stage_meas = 0.5 * (t_phl_stage + t_plh_stage)
    f_from_stage_mhz = 1.0 / (2.0 * 3.0 * t_pd_stage_meas * 1e6)
    f_consistency_pct = 100.0 * abs(freq_tcad_mhz - f_from_stage_mhz) / f_from_stage_mhz
    f_vs_bsim_pct = 100.0 * (freq_tcad_mhz - freq_ng_mhz) / freq_ng_mhz

    print(f"  3-stage TCAD RO: {len(crossings)} rising crossings, T={period_tcad*1e9:.3f}ns, "
          f"f_osc={freq_tcad_mhz:.1f}MHz ({tr_ro.n_steps} steps, {tr_ro.wall_time_s:.1f}s)")
    print(f"  Per-stage t_pd in ring={t_pd_stage_meas*1e12:.1f}ps -> 1/(2N*t_pd)={f_from_stage_mhz:.1f}MHz "
          f"(consistency err={f_consistency_pct:.2f}%)")
    print(f"  BSIM4/ngspice 3-stage RO: f_osc={freq_ng_mhz:.1f}MHz (TCAD vs BSIM4 diff={f_vs_bsim_pct:+.1f}%)")

    np.savez(
        OUT / "case45_cmos.npz",
        vin_vtc=vin_vtc, vout_tcad_vtc=vout_tcad_vtc,
        vin_bsim=vin_bsim, vout_bsim=vout_bsim,
        t_inv_tcad=tr_tcad.time, vin_inv_tcad=tr_tcad.v("in"), vout_inv_tcad=tr_tcad.v("out"),
        t_inv_bsim=t_ng, vin_inv_bsim=vin_ng, vout_inv_bsim=vout_ng,
        t_ro_tcad=tr_ro.time, vn0_ro_tcad=tr_ro.v("n0"), vn1_ro_tcad=tr_ro.v("n1"), vn2_ro_tcad=tr_ro.v("n2"),
        t_ro_bsim=t_ro_ng, vn0_ro_bsim=vn0_ng,
    )

    summary = {
        "case4a_vtc": {
            "vm_tcad_V": vm_tcad, "vm_bsim_V": vm_bsim,
            "diff_mV": vm_err_mV, "diff_pct_vdd": vm_err_pct,
            "wall_time_s": sw_vtc.wall_time_s,
        },
        "case4b_inv_tran": {
            "t_phl_tcad_ps": t_phl_tcad * 1e12, "t_plh_tcad_ps": t_plh_tcad * 1e12, "t_pd_tcad_ps": t_pd_tcad * 1e12,
            "t_phl_bsim_ps": t_phl_bsim * 1e12, "t_plh_bsim_ps": t_plh_bsim * 1e12, "t_pd_bsim_ps": t_pd_bsim * 1e12,
            "t_pd_diff_pct": tpd_err_pct,
            "n_steps": tr_tcad.n_steps, "n_rejected": tr_tcad.n_rejected, "wall_time_s": tr_tcad.wall_time_s,
        },
        "case5_ring3": {
            "n_crossings": len(crossings),
            "period_tcad_ns": period_tcad * 1e9,
            "freq_tcad_MHz": freq_tcad_mhz,
            "t_pd_stage_ps": t_pd_stage_meas * 1e12,
            "freq_analytic_1_2Ntpd_MHz": f_from_stage_mhz,
            "consistency_err_pct": f_consistency_pct,
            "freq_bsim_MHz": freq_ng_mhz,
            "vs_bsim_diff_pct": f_vs_bsim_pct,
            "n_steps": tr_ro.n_steps, "n_rejected": tr_ro.n_rejected, "wall_time_s": tr_ro.wall_time_s,
        },
        "total_wall_time_s": time.perf_counter() - t_total0,
    }
    (OUT / "val_45.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nSaved val_45.json")


if __name__ == "__main__":
    main()
