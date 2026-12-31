"""Regression tests: terminal-current conservation of accepted GaN HEMT states and
floating-region (history-dependent quasi-Fermi level) warnings.

The apparent conservation failure of the trap-free GaN HEMT (Is = -1.69e-2 vs Id = 6.69e-2 A/cm
at Vg = -5 V) is not a violation: the n-type buffer carries a substrate leakage of about
-5.0e-2 A/cm, and the sum over all contacts is zero to ~1e-12 relative.
"""

from __future__ import annotations

import warnings

import numpy as np

from simtcad.device.solver2d import DeviceSolver2D, SolverConfig
from simtcad.geom.mesh2d import build_gan_hemt_dmode_2d
from simtcad.materials import MaterialParams


def _solver(stats: str, traps: bool) -> DeviceSolver2D:
    mesh = build_gan_hemt_dmode_2d()
    mat = MaterialParams(T=300.0, mu_n0=1000.0, mu_p0=400.0, tau_n=1.0e-7, tau_p=1.0e-7)
    cfg = SolverConfig(
        mobility_model="gan_2deg",
        enable_srh=True,
        enable_auger=False,
        enable_incomplete_ionization=False,
        enable_traps=traps,
        statistics=stats,
    )
    s = DeviceSolver2D(mesh, mat, cfg)
    s.solve_equilibrium()
    s.sweep_bias("drain", np.linspace(0.0, 0.1, 3))
    return s


def _imbalance(currents: dict[str, float]) -> float:
    scale = max(abs(v) for v in currents.values())
    return abs(sum(currents.values())) / scale if scale > 0.0 else 0.0


def test_gan_hemt_accepted_points_conserve_terminal_current() -> None:
    for stats in ("fermi", "boltzmann"):
        for traps in (True, False):
            s = _solver(stats, traps)
            checked = 0
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                for vg in np.linspace(0.0, -6.0, 61):
                    r = s.sweep_bias("gate", [vg], fixed_biases={"drain": 0.1})[0]
                    scale = max(abs(v) for v in r.currents.values())
                    if not r.converged or scale <= 1.0e-12 or vg < -5.6:
                        continue
                    checked += 1
                    imb = _imbalance(r.currents)
                    assert imb < 1.0e-3, (
                        f"{stats} traps={traps} Vg={vg:.2f}: |sum I|/max|I| = {imb:.2e}, {r.currents}"
                    )
            assert checked > 40


def test_trap_free_gan_substrate_carries_leakage_but_sum_is_zero() -> None:
    s = _solver("fermi", traps=False)
    res = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for vg in np.linspace(0.0, -6.0, 61):
            r = s.sweep_bias("gate", [vg], fixed_biases={"drain": 0.1})[0]
            if abs(vg + 5.0) < 1.0e-9:
                res = r
                break
    assert res is not None and res.converged
    c = res.currents
    assert abs(c["substrate"]) > 1.0e-3  # substrate leakage is real for the trap-free buffer
    assert _imbalance(c) < 1.0e-9


def test_floating_hole_region_warning_in_semi_insulating_gan_buffer() -> None:
    s = _solver("fermi", traps=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r = None
        for vg in np.linspace(0.0, -6.0, 61):
            r = s.sweep_bias("gate", [vg], fixed_biases={"drain": 0.1})[0]
            if abs(vg + 5.0) < 1.0e-9:
                break
    assert r is not None and r.converged
    assert any("floating hole region" in w and "bias history" in w for w in r.warnings), r.warnings
    assert any("floating hole region" in str(w.message) for w in caught)
