"""Regression tests for Fermi-Dirac transport and heterojunction current weighting.

Background: the triage GaN HEMT deck gave Id(Vg=0) 40% lower with Fermi-Dirac than with
Boltzmann although the 2DEG sheet density changed by only ~4%.  Root cause: edges running
parallel to the AlGaN/GaN interface used the geometric control-surface width, so the AlGaN
half of the interface edge carried current with the GaN-side 2DEG density stored at the
interface node.  The overcount scales with the interface-node density, which is much larger
under Boltzmann statistics than under Fermi-Dirac statistics.
"""

from __future__ import annotations

import numpy as np

from simtcad.constants import Q_E
from simtcad.device.solver2d import DeviceSolver2D, SolverConfig
from simtcad.geom.mesh2d import build_gan_hemt_dmode_2d, build_pn_diode_2d


def _nplus_resistor(nd: float):
    m = build_pn_diode_2d(Na=0.0, Nd=nd)
    m.net_doping[:] = nd
    m.total_doping[:] = nd
    return m


def test_fd_degenerate_resistor_equilibrium_zero_and_linear_ratio() -> None:
    for nd in (1.0e18, 1.0e19, 5.0e19):
        cur = {}
        dens = {}
        for stat in ("boltzmann", "fermi"):
            s = DeviceSolver2D(
                _nplus_resistor(nd),
                config=SolverConfig(statistics=stat, mobility_model="constant",
                                    enable_incomplete_ionization=False),
            )
            eq = s.solve_equilibrium()
            assert eq.converged
            # Equilibrium: terminal current must vanish even in the degenerate regime.
            scale = Q_E * nd * 1000.0 * 0.026 / 2.0e-4  # q N mu V_T / L, order of magnitude
            assert abs(eq.currents["cathode"]) < 1.0e-10 * scale
            r0 = s.solve_bias({"anode": 0.0, "cathode": 0.0})
            assert abs(r0.currents["cathode"]) < 1.0e-10 * scale
            r1 = s.solve_bias({"anode": 0.0, "cathode": 0.01})
            assert r1.converged
            cur[stat] = abs(r1.currents["cathode"])
            dens[stat] = float(np.median(r1.n))
        # Uniform resistor: n = Nd for both statistics, so the ohmic currents must agree
        # and the FD/Boltzmann ratio equals n_FD / n_B.
        ratio_n = dens["fermi"] / dens["boltzmann"]
        assert abs(ratio_n - 1.0) < 1.0e-9
        assert abs(cur["fermi"] / cur["boltzmann"] / ratio_n - 1.0) < 1.0e-6


def _gan_linear(stat: str):
    m = build_gan_hemt_dmode_2d()
    s = DeviceSolver2D(
        m,
        config=SolverConfig(mobility_model="gan_2deg", enable_srh=True,
                            statistics=stat, enable_incomplete_ionization=False,
                            enable_traps=True),
    )
    eq = s.solve_equilibrium()
    s.sweep_bias("drain", [0.05, 0.1])
    r = s.solve_bias({"drain": 0.1, "gate": 0.0})
    assert r.converged
    nx = m.nx
    n = s.n.reshape(m.ny, nx)
    vn = s.vol_n.reshape(m.ny, nx)
    mun = np.asarray(s.mu_n_low)
    if mun.size == s.si_edge_u.size:
        acc = np.zeros(s.n_nodes)
        cnt = np.zeros(s.n_nodes)
        for idx in (s.si_edge_u, s.si_edge_v):
            np.add.at(acc, idx, mun)
            np.add.at(cnt, idx, 1)
        mun = acc / np.maximum(cnt, 1)
    mun = mun.reshape(m.ny, nx)
    G = np.zeros(nx)
    for ix in range(nx):
        dx = 0.0
        if ix > 0:
            dx += 0.5 * (m.x[ix] - m.x[ix - 1])
        if ix < nx - 1:
            dx += 0.5 * (m.x[ix + 1] - m.x[ix])
        G[ix] = Q_E * np.sum(vn[:, ix] * n[:, ix] * mun[:, ix]) / dx
    res = 0.0
    for ix in range(nx - 1):
        res += (m.x[ix + 1] - m.x[ix]) * 0.5 * (1.0 / G[ix] + 1.0 / G[ix + 1])
    return {
        "Id": abs(r.currents["drain"]),
        "Id_drift": 0.1 / res,
        "ns": r.sheet_electron_density(),
        "I_eq": abs(eq.currents["drain"]),
    }


def test_gan_hemt_fd_current_consistent_with_sheet_density() -> None:
    b = _gan_linear("boltzmann")
    f = _gan_linear("fermi")
    # Equilibrium current is zero for both statistics.
    assert b["I_eq"] < 1.0e-10
    assert f["I_eq"] < 1.0e-10
    # The FD 2DEG density is only a few percent below Boltzmann.
    ns_ratio = f["ns"] / b["ns"]
    assert 0.90 < ns_ratio < 1.0
    # Linear-regime current ratio must follow the sheet-density ratio (was ~0.60 before the fix).
    i_ratio = f["Id"] / b["Id"]
    assert abs(i_ratio / ns_ratio - 1.0) < 0.05, (i_ratio, ns_ratio)
    # Absolute current must agree with the drift estimate q * integral(n mu) * Vd / L.
    for d in (b, f):
        assert 0.75 < d["Id"] / d["Id_drift"] < 1.05, d


def test_hetero_edge_widths_only_change_edges_parallel_to_junction() -> None:
    m = build_gan_hemt_dmode_2d()
    s = DeviceSolver2D(m, config=SolverConfig(mobility_model="gan_2deg"))
    changed = np.where(s.si_edge_w_n < s.si_edge_w * (1.0 - 1.0e-12))[0]
    assert changed.size > 0
    horiz = (s.si_edge_u // m.nx) == (s.si_edge_v // m.nx)
    assert np.all(horiz[changed])
    rows = np.unique(s.si_edge_u[changed] // m.nx)
    y_if = m.y[rows]
    assert np.allclose(y_if, y_if[0])  # single AlGaN/GaN interface row
    # Si homojunction meshes keep the geometric width.
    s2 = DeviceSolver2D(_nplus_resistor(1.0e17))
    assert np.array_equal(s2.si_edge_w_n, s2.si_edge_w)
