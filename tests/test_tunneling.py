"""Tests for band-to-band tunneling, Hurkx TAT and gate-oxide tunneling."""

import numpy as np
import pytest

from simtcad.constants import MaterialParams, Q_E
from simtcad.device.breakdown import build_abrupt_junction
from simtcad.device.solver2d import DeviceSolver2D, SolverConfig
from simtcad.device.tunneling import (
    KANE_SI_INDIRECT,
    FNParams,
    HurkxTATParams,
    fowler_nordheim_current,
    fn_constants,
    hurkx_gamma,
    kane_rate,
    oxide_tunnel_current,
    statistical_factor,
)
from simtcad.device.tunneling_solver import disable_tunneling, enable_tunneling, tunneling_terms


def _diode(N=5e18, Na=None):
    mesh = build_abrupt_junction(Na=N if Na is None else Na, Nd=N, Lp_um=0.3, Ln_um=0.3, nx=160)
    s = DeviceSolver2D(mesh, MaterialParams(), SolverConfig(enable_auger=True))
    s.solve_equilibrium()
    return mesh, s


def test_kane_rate_and_derivative():
    E = np.array([3e5, 6e5, 1e6, 2e6])
    g, dg = kane_rate(E, KANE_SI_INDIRECT)
    fd = (kane_rate(E * 1.0001, KANE_SI_INDIRECT)[0] - kane_rate(E * 0.9999, KANE_SI_INDIRECT)[0]) / (2e-4 * E)
    assert np.allclose(dg, fd, rtol=1e-5)
    # reference value at 1 MV/cm
    assert g[2] == pytest.approx(3.29e15 * 1e6 ** 2.5 * np.exp(-23.8), rel=1e-12)


def test_statistical_factor_limits():
    ni = 1e10
    D, dn, dp = statistical_factor(np.array([ni, 1e3, 1e16]), np.array([ni, 1e3, 1e16]), ni)
    assert D[0] == pytest.approx(0.0)
    assert D[1] == pytest.approx(-1.0, abs=1e-5)
    assert D[2] > 0.0


def test_hurkx_gamma_limits():
    E = np.array([1e2, 1e5, 5e5, 1e6])
    G, dG = hurkx_gamma(E, HurkxTATParams())
    assert G[0] < 1e-2
    assert np.all(np.diff(G) > 0)
    fd = (hurkx_gamma(E * 1.0001, HurkxTATParams())[0] - hurkx_gamma(E * 0.9999, HurkxTATParams())[0]) / (2e-4 * E)
    assert np.allclose(dG[1:], fd[1:], rtol=1e-4)


def test_equilibrium_unchanged_by_tunneling():
    mesh, s = _diode()
    r0 = s.solve_bias({"anode": 0.0, "cathode": 0.0})
    enable_tunneling(s, btbt="kane_indirect", tat=True)
    r1 = s.solve_bias({"anode": 0.0, "cathode": 0.0})
    assert abs(r1.currents["anode"]) < 1e-12
    assert np.allclose(r0.psi, r1.psi, atol=1e-9)


def test_reverse_current_increases_with_btbt_and_turns_off():
    mesh, s = _diode()
    base = []
    prev = 0.0
    for V in (0.5, 1.0, 1.5):
        r = s._solve_bias_adaptive("anode", -prev, -V, {"anode": 0.0, "cathode": 0.0})
        assert r.converged
        prev = V
        base.append(abs(r.currents["anode"]))
    mesh, s = _diode()
    enable_tunneling(s, btbt="kane_indirect")
    tun = []
    prev = 0.0
    for V in (0.5, 1.0, 1.5):
        r = s._solve_bias_adaptive("anode", -prev, -V, {"anode": 0.0, "cathode": 0.0})
        assert r.converged, V
        assert r.iterations < 40
        prev = V
        tun.append(abs(r.currents["anode"]))
    assert tun[-1] > 100 * base[-1]
    assert tun[2] > tun[1] > tun[0]
    # terminal current equals q times integrated generation
    t = tunneling_terms(s, s.psi, s.n, s.p, False)
    gen = -Q_E * np.sum(t["R"] * s.vol_semi[s.si_nodes])
    assert gen == pytest.approx(tun[-1], rel=0.05)
    disable_tunneling(s)
    r = s.solve_bias({"anode": -1.5, "cathode": 0.0})
    assert abs(r.currents["anode"]) == pytest.approx(base[-1], rel=1e-3)


def test_tat_enhances_reverse_leakage():
    mesh, s = _diode(N=1e17, Na=1e18)
    r = s._solve_bias_adaptive("anode", 0.0, -2.0, {"anode": 0.0, "cathode": 0.0})
    i0 = abs(r.currents["anode"])
    mesh, s = _diode(N=1e17, Na=1e18)
    enable_tunneling(s, btbt=None, tat=True)
    r = s._solve_bias_adaptive("anode", 0.0, -2.0, {"anode": 0.0, "cathode": 0.0})
    assert r.converged
    assert abs(r.currents["anode"]) > 2.0 * i0


def test_fn_constants_and_direct_limit():
    A, B = fn_constants(3.15, 0.42)
    assert A == pytest.approx(1.165e-6, rel=1e-3)
    assert B == pytest.approx(2.475e8, rel=1e-3)
    E = np.array([1.2e7])
    # thick oxide: trapezoidal correction inactive when V_ox > barrier
    assert oxide_tunnel_current(E, 10e-7)[0] == pytest.approx(fowler_nordheim_current(E)[0])
    # thin oxide at low field: direct tunneling exceeds the triangular FN extrapolation
    E = np.array([3e6])
    assert oxide_tunnel_current(E, 3e-7)[0] > fowler_nordheim_current(E)[0]


def test_deck_keys_enable_tunneling(tmp_path):
    from simtcad.flow.runner import FlowRunner

    deck = tmp_path / "z.otd"
    deck.write_text(
        """Workspace {
    name = "z"
    device_type = "pn_diode"
    length_um = 0.6
    junction_um = 0.3
    Na = 5.0e18
    Nd = 5.0e18
}
Terminal {
    anode { bias = 0.0 }
    cathode { bias = 0.0 }
}
Models {
    band2band = "kane_indirect"
}
Sequence {
    Equilibrium { Poisson }
    Ramp(terminal="anode", start=0.0, stop=-1.5, steps=4) {
        Coupled { Poisson Electron Hole }
    }
}
"""
    )
    res = FlowRunner(tmp_path / "out").run_native(deck)
    node = res.nodes[0]
    assert node.converged
    assert abs(node.currents["anode"][-1]) > 1e-9


def test_triage_registry_marks_tunneling_supported():
    from simtcad.triage import capabilities as cap

    for key in ("recomb.band2band", "tunneling", "recomb.tat"):
        assert cap.lookup(key).status == cap.SUPPORTED
