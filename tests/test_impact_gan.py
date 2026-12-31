import numpy as np
import pytest

from simtcad.constants import Q_E
from simtcad.device import impact_solver
from simtcad.device.breakdown import build_abrupt_junction
from simtcad.device.impact import GAN_CAO_ELECTRON, GAN_JI_ELECTRON, ChynowethParams, ImpactIonizationModel
from simtcad.device.solver2d import DeviceSolver2D, SolverConfig
from simtcad.geom.mesh2d import build_gan_hemt_dmode_2d

BIAS = {"drain": 0.1, "source": 0.0, "gate": 0.0, "substrate": 0.0}


def test_gan_detects_cao_and_adds_generation_once():
    s = DeviceSolver2D(build_gan_hemt_dmode_2d(), config=SolverConfig(mobility_model="gan_2deg"))
    s.solve_equilibrium()
    assert s.solve_bias(BIAS).converged
    model = impact_solver.enable_impact_ionization(s)
    assert model.material == "GaN"
    assert model.electron == GAN_CAO_ELECTRON
    assert s.solve_bias(BIAS).converged
    assert getattr(s, "_impact_error", None) is None

    # Easy-to-measure generation for checking the residual assembly itself.
    test_model = ImpactIonizationModel(
        "cao", material="GaN",
        electron=ChynowethParams(a=100.0, b=0.0),
        hole=ChynowethParams(a=100.0, b=0.0),
    )
    # The default driving force of this state is small but nonzero.
    impact_solver.enable_impact_ionization(s, test_model)

    def solve_bias(self):
        psi, n, p = self.psi, self.n, self.p
        F_psi = np.zeros(self.n_nodes)
        F_n = np.zeros(self.n_si)
        F_p = np.zeros(self.n_si)
        impact_solver._hook_concatenate([F_psi, F_n, F_p])
        # Heterostructure solver assembles the same arrays again.
        F = impact_solver._hook_concatenate([F_psi, F_n, F_p])
        return psi, n, p, F

    _, _, _, F = solve_bias(s)
    terms = impact_solver.avalanche_edge_terms(s, {"psi": s.psi, "n": s.n, "p": s.p}, jacobian=False)
    expected = impact_solver._scaling(s, {"n": s.n, "p": s.p})[0] * Q_E * terms["g_node"][s.si_nodes]
    expected = np.array(expected, dtype=float)
    expected[s.ohmic_node_mask[s.si_nodes]] = 0.0
    assert np.sum(np.abs(expected)) > 0
    o1 = s.n_nodes
    o2 = s.n_nodes + s.n_si
    np.testing.assert_allclose(F[o1:o2], expected, rtol=1e-12, atol=1e-30)
    np.testing.assert_allclose(F[o2:], -expected, rtol=1e-12, atol=1e-30)

    ji = impact_solver.enable_impact_ionization(s, "ji")
    assert ji.electron == GAN_JI_ELECTRON


def test_silicon_default_unchanged_and_rust_rejected():
    s = DeviceSolver2D(build_abrupt_junction(nx=60))
    m = impact_solver.enable_impact_ionization(s)
    assert m.material == "Si"
    assert m.label == "Si (van_overstraeten)"

    class RustLike:
        _rust_solver = object()

    with pytest.raises(ValueError, match="Rust"):
        impact_solver.enable_impact_ionization(RustLike())
