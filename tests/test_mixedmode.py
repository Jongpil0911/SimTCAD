"""Unit and verification tests for mixed-mode (TCAD + circuit) MNA simulation."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

import simtcad as ot
from simtcad.device.solver2d import DeviceSolver2D, SolverConfig
from simtcad.geom.mesh2d import build_mosfet_2d, build_pn_diode_2d
from simtcad.mixedmode import (
    Circuit,
    DCWaveform,
    MixedModeConfig,
    PulseWaveform,
    PWLWaveform,
    SinWaveform,
    TCADDeviceElement,
    circuit,
)
from simtcad.mixedmode.netlist import parse_eng, parse_netlist


# ------------------------------------------------------------------
# 1. Pure Circuit MNA & Waveforms
# ------------------------------------------------------------------
def test_resistive_divider_dc():
    ckt = (
        ot.circuit("divider")
        .add_vsource("V1", "in", "0", 5.0)
        .add_resistor("R1", "in", "out", 2.0e3)
        .add_resistor("R2", "out", "0", 3.0e3)
    )
    res = ckt.solve_dc()
    assert res.converged
    assert abs(res.v("in") - 5.0) < 1e-10
    assert abs(res.v("out") - 3.0) < 1e-8
    # Branch current leaves V1+ into R1 -> V1 branch current = -1 mA
    assert abs(res.branch_currents["V1"] + 1.0e-3) < 1e-10


@pytest.mark.parametrize("method,tol", [("bdf1", 3.5e-2), ("bdf2", 5.0e-3), ("trapezoidal", 5.0e-3)])
def test_rc_step_transient_methods(method: str, tol: float):
    r_val = 1.0e3
    c_val = 1.0e-9  # tau = 1 us
    tau = r_val * c_val
    v0 = 2.0
    ckt = (
        circuit("rc_step")
        .add_vsource("V1", "in", "0", PulseWaveform(0.0, v0, td=0.0, tr=1e-12, tf=1e-12, pw=10 * tau))
        .add_resistor("R1", "in", "out", r_val)
        .add_capacitor("C1", "out", "0", c_val)
    )
    tr = ckt.solve_transient(t_end=3.0 * tau, dt=0.05 * tau, method=method, adaptive=False)
    assert tr.converged
    v_analytic = v0 * (1.0 - np.exp(-tr.time / tau))
    max_err = float(np.max(np.abs(tr.v("out") - v_analytic))) / v0
    assert max_err < tol, f"{method}: max rel error {max_err:.4e} >= {tol}"


def test_rl_step_transient():
    r_val = 100.0
    l_val = 1.0e-6  # tau = L/R = 10 ns
    tau = l_val / r_val
    v0 = 5.0
    ckt = (
        circuit("rl_step")
        .add_vsource("V1", "in", "0", PulseWaveform(0.0, v0, td=0.0, tr=1e-13, tf=1e-13, pw=10 * tau))
        .add_resistor("R1", "in", "n1", r_val)
        .add_inductor("L1", "n1", "0", l_val)
    )
    tr = ckt.solve_transient(t_end=3.0 * tau, dt=0.04 * tau, method="bdf2", adaptive=False)
    assert tr.converged
    i_analytic = (v0 / r_val) * (1.0 - np.exp(-tr.time / tau))
    i_sim = tr.branch_currents["L1"]
    rel_err = float(np.max(np.abs(i_sim - i_analytic))) / (v0 / r_val)
    assert rel_err < 1.0e-2


def test_waveforms_and_eng_parser():
    pwl = PWLWaveform([(0.0, 0.0), (1e-9, 1.8), (2e-9, 1.8)])
    assert abs(pwl(0.5e-9) - 0.9) < 1e-12
    assert pwl.breakpoints(0.0, 3e-9) == [1e-9, 2e-9]

    sinw = SinWaveform(vo=1.0, va=0.5, freq=1e6)
    assert abs(sinw(0.25e-6) - 1.5) < 1e-12

    assert abs(parse_eng("10k") - 1e4) < 1e-12
    assert abs(parse_eng("1.5meg") - 1.5e6) < 1e-6
    assert abs(parse_eng("20p") - 20e-12) < 1e-24
    assert abs(parse_eng("4.7u") - 4.7e-6) < 1e-18


def test_compact_shockley_diode_load_line():
    ckt = (
        circuit("shockley_dc")
        .add_vsource("V1", "in", "0", 1.5)
        .add_resistor("R1", "in", "n1", 100.0)
        .add_diode("D1", "n1", "0", i_s=1e-14, n_ideal=1.0)
    )
    dc = ckt.solve_dc()
    assert dc.converged
    vd = dc.v("n1")
    i_r = (1.5 - vd) / 100.0
    i_d = 1e-14 * (math.exp(vd / 0.02585199) - 1.0)
    assert abs(i_r - i_d) / i_r < 1e-6


# ------------------------------------------------------------------
# 2. TCAD Device Element: Schur-Complement Conductance Exactness
# ------------------------------------------------------------------
def test_tcad_diode_schur_complement_exactness():
    mesh = build_pn_diode_2d(
        length_um=2.0, height_um=0.5, junction_um=1.0,
        Na=1e16, Nd=1e16, nx_half=20, ny=3, width_cm=1.0,
    )
    solver = DeviceSolver2D(mesh, config=SolverConfig(mobility_model="constant", enable_srh=True))
    elem = TCADDeviceElement("D1", solver, {"anode": "n1", "cathode": "0"})
    elem.initialize_equilibrium()

    ev = elem.evaluate({"anode": 0.55, "cathode": 0.0}, mode="steady")
    assert ev.converged
    G = ev.conductance
    # KCL: column sums == 0; potential shift invariance: row sums == 0
    scale = float(np.max(np.abs(G)))
    assert scale > 0.0
    assert float(np.max(np.abs(np.sum(G, axis=0)))) / scale < 1e-7
    assert float(np.max(np.abs(np.sum(G, axis=1)))) / scale < 1e-6

    # Compare Schur G[0,0] against direct two-point finite difference of device solves
    dv = 1.0e-5
    ev_p = elem.evaluate({"anode": 0.55 + dv, "cathode": 0.0}, mode="steady")
    ev_m = elem.evaluate({"anode": 0.55 - dv, "cathode": 0.0}, mode="steady")
    g_fd = (ev_p.currents_total["anode"] - ev_m.currents_total["anode"]) / (2.0 * dv)
    rel_err = abs(G[0, 0] - g_fd) / abs(g_fd)
    assert rel_err < 1e-4, f"Schur G[0,0]={G[0,0]:.6e} vs FD={g_fd:.6e} (rel={rel_err:.2e})"


# ------------------------------------------------------------------
# 3. Validation Case 1: Resistor-Loaded TCAD Diode vs Load-Line
# ------------------------------------------------------------------
def test_resistor_loaded_tcad_diode_vs_load_line():
    mesh = build_pn_diode_2d(
        length_um=2.0, height_um=0.5, junction_um=1.0,
        Na=1e16, Nd=1e16, nx_half=25, ny=3, width_cm=1.0,
    )
    cfg = SolverConfig(mobility_model="caughey_thomas", enable_srh=True)
    v_sup = 1.0
    r_load = 500.0  # Ohm (with width_cm=1.0, I is in A for 1 cm width)

    # Mixed-mode DC OP
    ckt = (
        ot.circuit("diode_resistor")
        .add_vsource("V1", "in", "0", v_sup)
        .add_resistor("R1", "in", "n1", r_load)
        .add_device("D1", DeviceSolver2D(mesh, config=cfg), {"anode": "n1", "cathode": "0"})
    )
    dc = ckt.solve_dc()
    assert dc.converged
    vd_mm = dc.v("n1")
    id_mm = dc.device_currents["D1"]["anode"]

    # Verify exact KCL with resistor
    i_res = (v_sup - vd_mm) / r_load
    assert abs(id_mm - i_res) / abs(i_res) < 1e-6

    # Standalone TCAD device solve at the exact same operating voltage
    standalone = DeviceSolver2D(mesh, config=cfg)
    standalone.solve_equilibrium()
    for v_step in np.linspace(0.0, vd_mm, 6)[1:]:
        res_sa = standalone.solve_bias({"anode": float(v_step), "cathode": 0.0})
    id_sa = res_sa.currents["anode"]
    assert abs(id_mm - id_sa) / abs(id_sa) < 1e-5


# ------------------------------------------------------------------
# 4. Netlist Parser & CLI
# ------------------------------------------------------------------
def test_netlist_parser_and_cli(tmp_path: Path):
    net = """* Mixed-mode TCAD diode test
V1 in 0 0.8
R1 in n1 1k
XD1 anode=n1 cathode=0 type=pn_diode nx_half=15 ny=3
.op
.end
"""
    net_path = tmp_path / "diode.cir"
    net_path.write_text(net, encoding="utf-8")
    parsed = parse_netlist(net)
    assert len(parsed.circuit.tcad_devices) == 1
    dc = parsed.circuit.solve_dc()
    assert dc.converged
    assert 0.3 < dc.v("n1") < 0.8

    from simtcad.cli import main as cli_main
    out_dir = tmp_path / "out"
    rc = cli_main(["mixed", str(net_path), "-o", str(out_dir)])
    assert rc == 0
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["analyses"][0]["converged"] is True


def test_netlist_first_line_is_title_even_if_it_starts_with_element_letter():
    net = "Resistor-loaded TCAD diode\nV1 in 0 1.0\nR1 in n1 500\nXD1 anode=n1 cathode=0 type=pn_diode\n.op\n.end\n"
    parsed = parse_netlist(net)
    assert parsed.title == "Resistor-loaded TCAD diode"
    assert len(parsed.circuit.resistors) == 1
    assert len(parsed.circuit.tcad_devices) == 1
