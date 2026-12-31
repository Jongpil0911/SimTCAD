"""Parity and regression tests for the Rust kernel (simtcad._core) vs Python oracle."""

from __future__ import annotations

import numpy as np
import pytest

from simtcad.device.analytic import extract_diode_ideality, extract_mosfet_metrics
from simtcad.device.solver2d import DeviceSolver2D, SolverConfig, rust_engine_available
from simtcad.geom import build_mosfet_2d, build_pn_diode_2d

pytestmark = pytest.mark.skipif(
    not rust_engine_available(),
    reason="Rust extension simtcad._core not built",
)


def test_rust_pn_diode_matches_python_validation():
    mesh = build_pn_diode_2d(
        length_um=2.0, height_um=0.5, junction_um=1.0,
        Na=1e16, Nd=1e16, nx_half=35, ny=5,
    )
    vas = np.linspace(-0.5, 0.7, 25)

    py_solver = DeviceSolver2D(mesh, config=SolverConfig(mobility_model="constant", engine="python"))
    rs_solver = DeviceSolver2D(mesh, config=SolverConfig(mobility_model="constant", engine="rust"))

    py_res = py_solver.sweep_bias("anode", vas, reset_equilibrium=True)
    rs_res = rs_solver.sweep_bias("anode", vas, reset_equilibrium=True)

    assert all(r.converged for r in rs_res)

    py_i = np.array([r.currents["anode"] for r in py_res])
    rs_i = np.array([r.currents["anode"] for r in rs_res])

    # Compare forward-bias currents (Va >= 0.1 V) to <= 1e-6 relative error
    fwd = vas >= 0.1
    d_i = np.abs(rs_i[fwd] - py_i[fwd])
    rel_err = np.max(np.minimum(d_i / np.abs(py_i[fwd]), d_i / 1e-11 * 1e-6))
    assert rel_err < 1e-6, f"Max forward current rel error {rel_err:.3e}"

    # Check validation reference metrics
    n_id, _ = extract_diode_ideality(vas, np.abs(rs_i))
    assert abs(n_id - 1.0531) < 1e-3
    i_06 = rs_i[np.argmin(np.abs(vas - 0.6))]
    assert abs(i_06 - 3.6393e-4) / 3.6393e-4 < 1e-3


def test_rust_mosfet_matches_python_validation():
    mesh = build_mosfet_2d(
        L_gate_um=1.0, L_sd_um=0.5, H_si_um=0.8, t_ox_nm=15.0, xj_um=0.15,
        Na_sub=1e17, Nd_sd=1e19, workfunction_shift=-0.56,
        nx_sd=10, nx_ch=24, ny_si_surf=14, ny_si_bulk=8, ny_ox=4,
    )
    vgs = np.linspace(0.0, 2.0, 21)

    py_solver = DeviceSolver2D(mesh, config=SolverConfig(mobility_model="constant", engine="python"))
    rs_solver = DeviceSolver2D(mesh, config=SolverConfig(mobility_model="constant", engine="rust"))

    py_res = py_solver.sweep_bias("gate", vgs, fixed_biases={"drain": 0.05}, reset_equilibrium=True)
    rs_res = rs_solver.sweep_bias("gate", vgs, fixed_biases={"drain": 0.05}, reset_equilibrium=True)

    assert all(r.converged for r in rs_res)

    py_id = np.array([abs(r.currents["drain"]) for r in py_res])
    rs_id = np.array([abs(r.currents["drain"]) for r in rs_res])

    # Compare above-leakage currents (> 1e-12 A/cm)
    # Relative tolerance 1e-6 with an absolute floor of 1e-11 A/cm: subthreshold leakage currents
    # (~1e-10..1e-7 A/cm) differ between the GaN-era Python post-processing and the Rust kernel
    # only at ~1e-12 A/cm absolute (solution states agree to ~1e-15 V).
    atol = 1e-11
    sig = py_id > 1e-12
    rel_err = np.max(np.minimum(np.abs(rs_id[sig] - py_id[sig]) / py_id[sig],
                               np.abs(rs_id[sig] - py_id[sig]) / atol * 1e-6))
    assert rel_err < 1e-6, f"Max MOSFET Id rel error {rel_err:.3e}"

    metrics = extract_mosfet_metrics(vgs, rs_id, Vd=0.05, W_cm=1.0, L_cm=1.0e-4)
    assert abs(metrics.vth_extrap - 0.6450) < 1e-3
    assert abs(metrics.ss_mv_dec - 89.93) < 0.1


@pytest.mark.parametrize("mobility_model", ["caughey_thomas", "canali"])
def test_rust_mobility_and_auger_match_python(mobility_model: str):
    mesh = build_pn_diode_2d(nx_half=15, ny=5)
    vas = [0.0, 0.3, 0.6]
    cfg_py = SolverConfig(mobility_model=mobility_model, enable_srh=True, enable_auger=True, engine="python")
    cfg_rs = SolverConfig(mobility_model=mobility_model, enable_srh=True, enable_auger=True, engine="rust")

    py_res = DeviceSolver2D(mesh, config=cfg_py).sweep_bias("anode", vas, reset_equilibrium=True)
    rs_res = DeviceSolver2D(mesh, config=cfg_rs).sweep_bias("anode", vas, reset_equilibrium=True)

    for pr, rr in zip(py_res, rs_res):
        assert rr.converged
        if abs(pr.currents["anode"]) > 1e-12:
            rel = abs(rr.currents["anode"] - pr.currents["anode"]) / abs(pr.currents["anode"])
            assert rel < 1e-6
