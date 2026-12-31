"""Integration tests for 2D PN diode and 2D long-channel MOSFET solvers."""

import numpy as np

from simtcad.constants import MaterialParams
from simtcad.device import (
    DeviceSolver2D,
    SolverConfig,
    extract_diode_ideality,
    extract_mosfet_metrics,
    mosfet_analytic_vth,
)
from simtcad.geom import build_mosfet_2d, build_pn_diode_2d


def test_pn_diode_convergence_conservation_and_ideality():
    mat = MaterialParams()
    mesh = build_pn_diode_2d(length_um=2.0, height_um=0.5, Na=1e16, Nd=1e16, nx_half=25, ny=3)
    solver = DeviceSolver2D(mesh, mat, SolverConfig(mobility_model="canali", enable_srh=True, enable_auger=True))
    va = np.linspace(-0.3, 0.65, 16)
    results = solver.sweep_bias("anode", va, reset_equilibrium=True)
    assert all(r.converged for r in results)

    ia = np.array([r.currents["anode"] for r in results])
    ic = np.array([r.currents["cathode"] for r in results])
    # Exact current conservation I_anode + I_cathode == 0
    assert np.max(np.abs(ia + ic)) < 1e-12
    # Exponential rectification
    assert ia[-1] > 1e-4
    assert abs(ia[0]) < 1e-10
    n_id, _ = extract_diode_ideality(va, np.abs(ia), mat=mat)
    assert 1.0 <= n_id <= 1.25


def test_mosfet_transfer_and_vth_vs_analytic():
    mat = MaterialParams()
    mesh = build_mosfet_2d(
        L_gate_um=1.0,
        t_ox_nm=15.0,
        Na_sub=1e17,
        Nd_sd=1e19,
        workfunction_shift=-0.56,
        nx_sd=8,
        nx_ch=18,
        ny_si_surf=10,
        ny_si_bulk=6,
        ny_ox=3,
    )
    solver = DeviceSolver2D(mesh, mat, SolverConfig(mobility_model="caughey_thomas", enable_srh=True))
    solver.solve_equilibrium()
    solver.solve_bias({"drain": 0.05})
    vg = np.linspace(0.0, 2.0, 17)
    results = solver.sweep_bias("gate", vg, fixed_biases={"drain": 0.05})
    assert all(r.converged for r in results)

    id_arr = np.abs(np.array([r.currents["drain"] for r in results]))
    met = extract_mosfet_metrics(vg, id_arr, 0.05, W_cm=1.0, L_cm=1e-4)
    vth_ana = mosfet_analytic_vth(1e17, 15e-7, -0.56, mat)
    assert abs(met.vth_extrap - vth_ana) < 0.15
    assert 60.0 < met.ss_mv_dec < 130.0
    assert met.ion_ioff_ratio > 1e6
