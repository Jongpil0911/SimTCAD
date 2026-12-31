"""CMOS inverter and ring oscillator ngspice simulations and analytic checks."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

import numpy as np

from simtcad.dtco.bsim4 import BSIM4ModelCard
from simtcad.dtco.ngspice import run_ngspice_batch
from simtcad.dtco.parasitics_circuit import LayoutSpec, WireSpec, instance_suffix


def _inv_subckt(nmos: BSIM4ModelCard, pmos: BSIM4ModelCard, wn_m: float, wp_m: float, l_m: float,
                layout: LayoutSpec | None) -> list[str]:
    lay = layout or LayoutSpec()
    return [
        ".subckt inv in out vdd gnd",
        f"Mp out in vdd vdd {pmos.name} W={wp_m:.6e} L={l_m:.6e}" + instance_suffix(pmos, wp_m, lay),
        f"Mn out in gnd gnd {nmos.name} W={wn_m:.6e} L={l_m:.6e}" + instance_suffix(nmos, wn_m, lay),
        ".ends inv",
    ]


def _link(k: int, a: str, b: str, cload_f: float, wire: WireSpec | None) -> list[str]:
    """Connect stage output a to next stage input b: optional lumped load and wire pi-model."""
    lines: list[str] = []
    if wire is None or wire.length_um <= 0.0:
        if b != a:
            lines.append(f"Rlink{k} {a} {b} 1e-3")
        if cload_f > 0.0:
            lines.append(f"C{k} {a} 0 {cload_f:.6e}")
        return lines
    half = 0.5 * wire.c_f
    lines.append(f"Rw{k} {a} {b} {max(wire.r_ohm, 1e-3):.6e}")
    lines.append(f"Cwa{k} {a} 0 {half:.6e}")
    lines.append(f"Cwb{k} {b} 0 {half:.6e}")
    if cload_f > 0.0:
        lines.append(f"C{k} {b} 0 {cload_f:.6e}")
    return lines


@dataclass
class InverterVTCResult:
    """DC voltage transfer characteristic of a CMOS inverter."""

    vdd: float
    wn_m: float
    wp_m: float
    l_m: float
    vin: np.ndarray
    vout: np.ndarray
    vm: float
    vil: float
    vih: float
    nml: float
    nmh: float
    peak_gain: float

    def summary_dict(self) -> dict[str, Any]:
        return {
            "vdd_V": self.vdd,
            "wn_um": self.wn_m * 1e6,
            "wp_um": self.wp_m * 1e6,
            "l_um": self.l_m * 1e6,
            "vm_V": self.vm,
            "vil_V": self.vil,
            "vih_V": self.vih,
            "nml_V": self.nml,
            "nmh_V": self.nmh,
            "peak_gain": self.peak_gain,
        }


@dataclass
class AnalyticVMResult:
    """Analytic CMOS inverter switching threshold comparison."""

    vm_sim_V: float
    vm_square_law_V: float
    vm_vel_sat_V: float
    r_sqrt_kn_kp: float
    err_square_law_mV: float
    err_square_law_pct: float
    err_vel_sat_mV: float
    err_vel_sat_pct: float
    vth_n_V: float
    vth_p_V: float
    mu_n_eff_m2_Vs: float
    mu_p_eff_m2_Vs: float

    def summary_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class InverterTransientResult:
    """Transient propagation delay of a loaded CMOS inverter stage."""

    vdd: float
    wn_m: float
    wp_m: float
    l_m: float
    cload_f: float
    time_s: np.ndarray
    vin_stage: np.ndarray
    vout_stage: np.ndarray
    t_phl_s: float
    t_plh_s: float
    t_pd_s: float

    def summary_dict(self) -> dict[str, Any]:
        return {
            "vdd_V": self.vdd,
            "wn_um": self.wn_m * 1e6,
            "wp_um": self.wp_m * 1e6,
            "l_um": self.l_m * 1e6,
            "cload_fF": self.cload_f * 1e15,
            "t_phl_ps": self.t_phl_s * 1e12,
            "t_plh_ps": self.t_plh_s * 1e12,
            "t_pd_ps": self.t_pd_s * 1e12,
        }


@dataclass
class RingOscillatorResult:
    """N-stage CMOS ring oscillator simulation and delay consistency check."""

    stages: int
    vdd: float
    wn_m: float
    wp_m: float
    l_m: float
    cload_f: float
    time_s: np.ndarray
    v_node0: np.ndarray
    freq_hz: float
    period_s: float
    t_pd_ro_s: float
    n_cycles_measured: int
    freq_analytic_hz: float | None = None
    freq_err_pct: float | None = None

    def summary_dict(self) -> dict[str, Any]:
        return {
            "stages": self.stages,
            "vdd_V": self.vdd,
            "wn_um": self.wn_m * 1e6,
            "wp_um": self.wp_m * 1e6,
            "l_um": self.l_m * 1e6,
            "cload_fF": self.cload_f * 1e15,
            "freq_MHz": self.freq_hz * 1e-6,
            "period_ns": self.period_s * 1e9,
            "t_pd_ro_ps": self.t_pd_ro_s * 1e12,
            "n_cycles_measured": self.n_cycles_measured,
            "freq_analytic_MHz": None if self.freq_analytic_hz is None else self.freq_analytic_hz * 1e-6,
            "freq_err_pct": self.freq_err_pct,
        }


def build_inverter_vtc_netlist(
    nmos: BSIM4ModelCard,
    pmos: BSIM4ModelCard,
    *,
    vdd: float = 1.8,
    wn_m: float = 2.0e-6,
    wp_m: float = 4.0e-6,
    l_m: float = 1.0e-6,
    n_pts: int = 181,
    temp_c: float = 26.85,
    layout: LayoutSpec | None = None,
) -> str:
    """Generate an ngspice netlist for a CMOS inverter DC VTC sweep."""
    dv = vdd / max(n_pts - 1, 1)
    lay = layout or LayoutSpec()
    return "\n".join([
        "* SimTCAD DTCO CMOS Inverter VTC",
        f".temp {temp_c:.4f}",
        nmos.to_spice(),
        pmos.to_spice(),
        f"Vdd vdd 0 {vdd:.6g}",
        "Vin in 0 0",
        f"Mp out in vdd vdd {pmos.name} W={wp_m:.6e} L={l_m:.6e}" + instance_suffix(pmos, wp_m, lay),
        f"Mn out in 0 0 {nmos.name} W={wn_m:.6e} L={l_m:.6e}" + instance_suffix(nmos, wn_m, lay),
        ".control",
        "set wr_singlescale",
        "set wr_vecnames",
        f"dc Vin 0 {vdd:.6g} {dv:.8g}",
        "wrdata vtc.dat v(out)",
        "quit",
        ".endc",
        ".end",
    ])


def simulate_inverter_vtc(
    nmos: BSIM4ModelCard,
    pmos: BSIM4ModelCard,
    *,
    vdd: float = 1.8,
    wn_m: float = 2.0e-6,
    wp_m: float = 4.0e-6,
    l_m: float = 1.0e-6,
    n_pts: int = 181,
    layout: LayoutSpec | None = None,
) -> InverterVTCResult:
    """Run CMOS inverter DC VTC in ngspice and extract VM, noise margins, and gain."""
    netlist = build_inverter_vtc_netlist(
        nmos, pmos, vdd=vdd, wn_m=wn_m, wp_m=wp_m, l_m=l_m, n_pts=n_pts, layout=layout,
    )
    run = run_ngspice_batch(netlist, output_files=["vtc.dat"])
    if run.returncode != 0 or run.data["vtc.dat"].size == 0:
        raise RuntimeError(f"Inverter VTC failed: {run.stderr[:400]}")

    arr = run.data["vtc.dat"]
    vin = arr[:, 0]
    vout = arr[:, 1]

    # Exact VM where vout - vin == 0
    diff = vout - vin
    idx = int(np.where(np.diff(np.signbit(diff)))[0][0])
    t = diff[idx] / (diff[idx] - diff[idx + 1])
    vm = float(vin[idx] + t * (vin[idx + 1] - vin[idx]))

    slope = np.gradient(vout, vin)
    peak_gain = float(np.max(np.abs(slope)))

    # Unity-gain points (slope == -1) on left and right of VM
    below = np.where(slope <= -1.0)[0]
    if below.size >= 2:
        vil = float(vin[below[0]])
        vih = float(vin[below[-1]])
    else:
        vil = vm
        vih = vm

    return InverterVTCResult(
        vdd=vdd,
        wn_m=wn_m,
        wp_m=wp_m,
        l_m=l_m,
        vin=vin,
        vout=vout,
        vm=vm,
        vil=vil,
        vih=vih,
        nml=vil,
        nmh=vdd - vih,
        peak_gain=peak_gain,
    )


def analytic_inverter_vm(
    vtc: InverterVTCResult,
    nmos: BSIM4ModelCard,
    pmos: BSIM4ModelCard,
    *,
    vth_n: float | None = None,
    vth_p: float | None = None,
) -> AnalyticVMResult:
    """Compare simulated inverter VM against textbook square-law and velocity-saturation formulas.

    References (textbook expressions written in our own words):
      - Long-channel square-law (Sedra & Smith; Rabaey et al.):
            r = sqrt(k_n / k_p),  k = mu_eff * C_ox * (W / L)
            V_M = (r * V_thn + V_DD + V_thp) / (1 + r)
      - Short-channel / velocity-saturated (Rabaey et al., Ch. 5):
            r_vsat = (k_n * V_dsatn) / (k_p * V_dsatp),  V_dsat = 2 * v_sat * L / mu_eff
            V_M = (r_vsat * (V_thn + V_dsatn/2) + (V_DD + V_thp - V_dsatp/2)) / (1 + r_vsat)
    """
    vtn = float(nmos.vth0 if vth_n is None else vth_n)
    vtp = float(pmos.vth0 if vth_p is None else vth_p)  # negative for PMOS
    vdd = vtc.vdd

    # Effective vertical field at VM for mobility degradation: E_eff ~ (Vg + Vth) / (6 * toxe)
    # Using BSIM4 MOBMOD=0 approximation: mu_eff = u0 / (1 + ua * E_eff)
    e_eff_n = max(vtc.vm + vtn, 0.2) / (6.0 * nmos.toxe)
    e_eff_p = max((vdd - vtc.vm) + abs(vtp), 0.2) / (6.0 * pmos.toxe)
    mu_n = nmos.u0 / max(1.0 + nmos.ua * e_eff_n, 0.2)
    mu_p = pmos.u0 / max(1.0 + pmos.ua * e_eff_p, 0.2)

    kn = mu_n * (vtc.wn_m / vtc.l_m)
    kp = mu_p * (vtc.wp_m / vtc.l_m)
    r_sq = math.sqrt(kn / kp)
    vm_sq = (r_sq * vtn + (vdd + vtp)) / (1.0 + r_sq)

    # Velocity-saturated expression (note: only physically valid when V_ov > V_dsat;
    # included for comparison with the long-channel square-law regime)
    vdsat_n = min(2.0 * nmos.vsat * vtc.l_m / max(mu_n, 1e-4), max(vdd - vtn, 0.1))
    vdsat_p = min(2.0 * pmos.vsat * vtc.l_m / max(mu_p, 1e-4), max(vdd - abs(vtp), 0.1))
    r_vs = (kn * vdsat_n) / (kp * vdsat_p)
    vm_vs = (r_vs * (vtn + 0.5 * vdsat_n) + (vdd + vtp - 0.5 * vdsat_p)) / (1.0 + r_vs)

    err_sq = vtc.vm - vm_sq
    err_vs = vtc.vm - vm_vs
    return AnalyticVMResult(
        vm_sim_V=vtc.vm,
        vm_square_law_V=vm_sq,
        vm_vel_sat_V=vm_vs,
        r_sqrt_kn_kp=r_sq,
        err_square_law_mV=err_sq * 1e3,
        err_square_law_pct=100.0 * abs(err_sq) / vdd,
        err_vel_sat_mV=err_vs * 1e3,
        err_vel_sat_pct=100.0 * abs(err_vs) / vdd,
        vth_n_V=vtn,
        vth_p_V=vtp,
        mu_n_eff_m2_Vs=mu_n,
        mu_p_eff_m2_Vs=mu_p,
    )


def _first_crossing(t: np.ndarray, v: np.ndarray, v_thresh: float, rising: bool, t_min: float = 0.0) -> float:
    mask = t >= t_min
    tm = t[mask]
    vm = v[mask]
    for i in range(len(tm) - 1):
        if rising and vm[i] < v_thresh <= vm[i + 1]:
            frac = (v_thresh - vm[i]) / max(vm[i + 1] - vm[i], 1e-30)
            return float(tm[i] + frac * (tm[i + 1] - tm[i]))
        if (not rising) and vm[i] > v_thresh >= vm[i + 1]:
            frac = (vm[i] - v_thresh) / max(vm[i] - vm[i + 1], 1e-30)
            return float(tm[i] + frac * (tm[i + 1] - tm[i]))
    raise RuntimeError(f"No {'rising' if rising else 'falling'} crossing found at {v_thresh} V")



def _chain_links(cload_f: float, wire: WireSpec | None) -> list[str]:
    """Four-stage inverter chain. Without a wire the stage output is the next input."""
    use_wire = wire is not None and wire.length_um > 0.0
    lines: list[str] = []
    for k in range(1, 5):
        src = f"n{k - 1}"
        if use_wire:
            lines.append(f"X{k} {src} o{k} vdd 0 inv")
            lines.extend(_link(k, f"o{k}", f"n{k}", cload_f, wire))
        else:
            lines.append(f"X{k} {src} n{k} vdd 0 inv")
            if cload_f > 0.0:
                lines.append(f"C{k} n{k} 0 {cload_f:.6e}")
    return lines

def build_inverter_transient_netlist(
    nmos: BSIM4ModelCard,
    pmos: BSIM4ModelCard,
    *,
    vdd: float = 1.8,
    wn_m: float = 2.0e-6,
    wp_m: float = 4.0e-6,
    l_m: float = 1.0e-6,
    cload_f: float = 10.0e-15,
    t_stop_s: float = 15.0e-9,
    t_step_s: float = 20.0e-12,
    temp_c: float = 26.85,
    layout: LayoutSpec | None = None,
    wire: WireSpec | None = None,
) -> str:
    """Build a 4-stage loaded CMOS inverter chain netlist to measure realistic FO1+Cload t_pd."""
    t_d1 = 0.2 * t_stop_s
    t_pw = 0.4 * t_stop_s
    return "\n".join([
        "* SimTCAD DTCO CMOS Inverter Chain Transient (measure stage 3: n2 -> n3)",
        f".temp {temp_c:.4f}",
        nmos.to_spice(),
        pmos.to_spice(),
        f"Vdd vdd 0 {vdd:.6g}",
        f"Vin n0 0 PULSE(0 {vdd:.6g} {t_d1:.6e} 50p 50p {t_pw:.6e} {t_stop_s:.6e})",
        *_inv_subckt(nmos, pmos, wn_m, wp_m, l_m, layout),
        *_chain_links(cload_f, wire),
        ".control",
        "set wr_singlescale",
        "set wr_vecnames",
        f"tran {t_step_s:.6e} {t_stop_s:.6e}",
        "wrdata inv_tran.dat v(n2) v(n3)",
        "quit",
        ".endc",
        ".end",
    ])


def simulate_inverter_transient(
    nmos: BSIM4ModelCard,
    pmos: BSIM4ModelCard,
    *,
    vdd: float = 1.8,
    wn_m: float = 2.0e-6,
    wp_m: float = 4.0e-6,
    l_m: float = 1.0e-6,
    cload_f: float = 10.0e-15,
    t_stop_s: float = 15.0e-9,
    t_step_s: float = 20.0e-12,
    layout: LayoutSpec | None = None,
    wire: WireSpec | None = None,
) -> InverterTransientResult:
    """Measure t_pHL, t_pLH, and t_pd of a FO1 + Cload CMOS inverter in ngspice."""
    netlist = build_inverter_transient_netlist(
        nmos, pmos, vdd=vdd, wn_m=wn_m, wp_m=wp_m, l_m=l_m,
        cload_f=cload_f, t_stop_s=t_stop_s, t_step_s=t_step_s, layout=layout, wire=wire,
    )
    run = run_ngspice_batch(netlist, output_files=["inv_tran.dat"], timeout_s=60.0)
    if run.returncode != 0 or run.data["inv_tran.dat"].size == 0:
        raise RuntimeError(f"Inverter transient failed: {run.stderr[:400]}")

    arr = run.data["inv_tran.dat"]
    t = arr[:, 0]
    vin = arr[:, 1]
    vout = arr[:, 2]
    v_mid = 0.5 * vdd

    # Stage 3 input n2 rises on first edge -> output n3 falls (t_pHL)
    t_in_rise = _first_crossing(t, vin, v_mid, rising=True, t_min=0.05 * t_stop_s)
    t_out_fall = _first_crossing(t, vout, v_mid, rising=False, t_min=t_in_rise)
    t_phl = t_out_fall - t_in_rise

    # Stage 3 input n2 falls on second edge -> output n3 rises (t_pLH)
    t_in_fall = _first_crossing(t, vin, v_mid, rising=False, t_min=t_out_fall)
    t_out_rise = _first_crossing(t, vout, v_mid, rising=True, t_min=t_in_fall)
    t_plh = t_out_rise - t_in_fall

    return InverterTransientResult(
        vdd=vdd,
        wn_m=wn_m,
        wp_m=wp_m,
        l_m=l_m,
        cload_f=cload_f,
        time_s=t,
        vin_stage=vin,
        vout_stage=vout,
        t_phl_s=t_phl,
        t_plh_s=t_plh,
        t_pd_s=0.5 * (t_phl + t_plh),
    )


def build_ring_oscillator_netlist(
    nmos: BSIM4ModelCard,
    pmos: BSIM4ModelCard,
    *,
    stages: int = 5,
    vdd: float = 1.8,
    wn_m: float = 2.0e-6,
    wp_m: float = 4.0e-6,
    l_m: float = 1.0e-6,
    cload_f: float = 10.0e-15,
    t_stop_s: float = 40.0e-9,
    t_step_s: float = 5.0e-12,
    temp_c: float = 26.85,
    layout: LayoutSpec | None = None,
    wire: WireSpec | None = None,
) -> str:
    """Build an N-stage (odd N >= 3) CMOS ring oscillator ngspice netlist."""
    if stages < 3 or stages % 2 == 0:
        raise ValueError(f"Ring oscillator requires an odd number of stages >= 3, got {stages}")

    stage_lines: list[str] = []
    use_wire = wire is not None and wire.length_um > 0.0
    for k in range(stages):
        n_in = f"n{k}"
        n_next = f"n{(k + 1) % stages}"
        n_out = f"o{k}" if use_wire else n_next
        stage_lines.append(f"X{k+1} {n_in} {n_out} vdd 0 inv")
        if use_wire:
            stage_lines.extend(_link(k + 1, n_out, n_next, cload_f, wire))
        elif cload_f > 0.0:
            stage_lines.append(f"C{k+1} {n_out} 0 {cload_f:.6e}")

    return "\n".join([
        f"* SimTCAD DTCO {stages}-Stage CMOS Ring Oscillator",
        f".temp {temp_c:.4f}",
        nmos.to_spice(),
        pmos.to_spice(),
        f"Vdd vdd 0 {vdd:.6g}",
        *_inv_subckt(nmos, pmos, wn_m, wp_m, l_m, layout),
        *stage_lines,
        ".ic v(n0)=0",
        ".control",
        "set wr_singlescale",
        "set wr_vecnames",
        f"tran {t_step_s:.6e} {t_stop_s:.6e} uic",
        "wrdata ro.dat v(n0)",
        "quit",
        ".endc",
        ".end",
    ])


def simulate_ring_oscillator(
    nmos: BSIM4ModelCard,
    pmos: BSIM4ModelCard,
    *,
    stages: int = 5,
    vdd: float = 1.8,
    wn_m: float = 2.0e-6,
    wp_m: float = 4.0e-6,
    l_m: float = 1.0e-6,
    cload_f: float = 10.0e-15,
    t_stop_s: float | None = None,
    t_step_s: float | None = None,
    t_pd_inv_s: float | None = None,
    layout: LayoutSpec | None = None,
    wire: WireSpec | None = None,
) -> RingOscillatorResult:
    """Simulate an N-stage CMOS ring oscillator in ngspice and measure steady-state frequency."""
    if t_stop_s is None:
        # Auto-size stop time to capture ~12 cycles
        est_tpd = t_pd_inv_s if t_pd_inv_s is not None else 250.0e-12
        t_stop_s = max(12.0 * 2.0 * stages * est_tpd, 20.0e-9)
    if t_step_s is None:
        t_step_s = t_stop_s / 1500.0

    netlist = build_ring_oscillator_netlist(
        nmos, pmos, stages=stages, vdd=vdd, wn_m=wn_m, wp_m=wp_m, l_m=l_m,
        cload_f=cload_f, t_stop_s=t_stop_s, t_step_s=t_step_s, layout=layout, wire=wire,
    )
    run = run_ngspice_batch(netlist, output_files=["ro.dat"], timeout_s=60.0)
    if run.returncode != 0 or run.data["ro.dat"].size == 0:
        raise RuntimeError(f"Ring oscillator simulation failed: {run.stderr[:400]}")

    arr = run.data["ro.dat"]
    t = arr[:, 0]
    v = arr[:, 1]
    v_mid = 0.5 * vdd

    # Find all rising crossings of Vdd/2 after initial 30% startup transient
    t_start = 0.3 * t[-1]
    crossings: list[float] = []
    for i in range(len(t) - 1):
        if t[i] >= t_start and v[i] < v_mid <= v[i + 1]:
            frac = (v_mid - v[i]) / max(v[i + 1] - v[i], 1e-30)
            crossings.append(float(t[i] + frac * (t[i + 1] - t[i])))

    if len(crossings) < 2:
        raise RuntimeError(f"Ring oscillator did not produce >= 2 steady-state cycles (found {len(crossings)})")

    periods = np.diff(crossings)
    period_s = float(np.mean(periods))
    freq_hz = 1.0 / period_s
    t_pd_ro_s = 1.0 / (2.0 * stages * freq_hz)

    freq_analytic: float | None = None
    freq_err_pct: float | None = None
    if t_pd_inv_s is not None and t_pd_inv_s > 0.0:
        freq_analytic = 1.0 / (2.0 * stages * t_pd_inv_s)
        freq_err_pct = 100.0 * abs(freq_hz - freq_analytic) / freq_analytic

    return RingOscillatorResult(
        stages=stages,
        vdd=vdd,
        wn_m=wn_m,
        wp_m=wp_m,
        l_m=l_m,
        cload_f=cload_f,
        time_s=t,
        v_node0=v,
        freq_hz=freq_hz,
        period_s=period_s,
        t_pd_ro_s=t_pd_ro_s,
        n_cycles_measured=len(periods),
        freq_analytic_hz=freq_analytic,
        freq_err_pct=freq_err_pct,
    )
