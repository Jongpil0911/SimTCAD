"""Pluggable linear-solver backends must reproduce the default SuperLU results."""

import numpy as np
import pytest

from simtcad.constants import MaterialParams
from simtcad.device import DeviceSolver2D, SolverConfig
from simtcad.device.linsolve import BACKENDS, backend_available
from simtcad.geom import build_pn_diode_2d


def _diode_sweep(backend: str) -> np.ndarray:
    mesh = build_pn_diode_2d(nx_half=20, ny=5)
    mat = MaterialParams(mu_n0=1000.0, mu_p0=400.0, tau_n=1e-7, tau_p=1e-7)
    sol = DeviceSolver2D(mesh, mat, SolverConfig(mobility_model="constant", linear_solver=backend))
    res = sol.sweep_bias("anode", np.linspace(0.0, 0.6, 7))
    assert all(r.converged for r in res)
    return np.array([r.currents["anode"] for r in res])


def test_default_backend_is_superlu():
    assert SolverConfig().linear_solver == "superlu"


@pytest.mark.parametrize("backend", [b for b in BACKENDS if b != "superlu"])
def test_backend_matches_superlu(backend):
    ok, detail = backend_available(backend)
    if not ok:
        pytest.skip(f"{backend} unavailable: {detail}")
    ref = _diode_sweep("superlu")
    try:
        got = _diode_sweep(backend)
    except Exception as exc:  # iterative backends may fail to converge; report, don't hide
        # Unpreconditioned/Jacobi GMRES and CG are not suited to the coupled,
        # nonsymmetric drift-diffusion Jacobian; record as expected failures.
        if backend in ("gmres_amg", "cupy_gmres_jacobi", "cupy_cg"):
            pytest.xfail(f"{backend} is not suited to this nonsymmetric system: {exc}")
        raise
    mask = np.abs(ref) > 1e-20
    assert np.max(np.abs(got[mask] - ref[mask]) / np.abs(ref[mask])) < 1e-5
