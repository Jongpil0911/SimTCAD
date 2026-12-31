"""Tests for 3D unstructured tetrahedral Gmsh mesh loader and 3D FVM solver."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from simtcad.constants import K_B, Q_E
from simtcad.device.solver2d import SolverConfig
from simtcad.device.solver3d import DeviceSolver3D
from simtcad.device.unstructured_solver3d import Unstructured3DConfig, UnstructuredSolver3D
from simtcad.geom.gmsh_mesh3d import (
    build_pn_diode_tet_3d,
    load_gmsh_msh_3d,
    write_gmsh_msh_v2_3d,
)
from simtcad.geom.mesh3d import build_pn_diode_3d


def test_3d_tet_volume_and_laplace_exact() -> None:
    """Volume conservation and exact linear 3D Laplace solution on tetrahedral mesh."""
    mesh = build_pn_diode_tet_3d(length_um=2.0, width_y_um=0.6, width_z_um=0.4, nx=9, ny=4, nz=3)
    V_exact = (2.0e-4) * (0.6e-4) * (0.4e-4)
    assert float(np.sum(mesh.vol_total)) == pytest.approx(V_exact, rel=1e-12)

    solver = UnstructuredSolver3D(mesh)
    psi = solver.solve_laplace({"anode": 0.0, "cathode": 1.2})
    psi_exact = 1.2 * mesh.points[:, 0] / (2.0e-4)
    assert np.allclose(psi, psi_exact, atol=1e-12)


def test_gmsh_msh_v2_3d_roundtrip(tmp_path: Path) -> None:
    mesh = build_pn_diode_tet_3d(length_um=1.0, width_y_um=0.4, width_z_um=0.4, nx=6, ny=3, nz=3)
    msh_path = write_gmsh_msh_v2_3d(tmp_path / "diode3d.msh", mesh)
    loaded = load_gmsh_msh_3d(msh_path)
    assert loaded.n_nodes == mesh.n_nodes
    assert loaded.n_tets == mesh.n_tets
    assert set(loaded.contacts.keys()) == {"anode", "cathode"}
    assert float(np.sum(loaded.vol_total)) == pytest.approx(float(np.sum(mesh.vol_total)), rel=1e-12)


def test_3d_tet_pn_diode_vbi_and_iv_vs_structured_3d() -> None:
    """3D tetrahedral PN diode matches analytic V_bi and structured 3D DeviceSolver3D I-V."""
    L_um, Wy_um, Wz_um = 2.0, 0.5, 0.5
    Na, Nd = 1.0e16, 1.0e16
    nx, ny, nz = 31, 3, 3

    tet_mesh = build_pn_diode_tet_3d(L_um, Wy_um, Wz_um, Na=Na, Nd=Nd, nx=nx, ny=ny, nz=nz)
    cfg = Unstructured3DConfig(T=300.0, ni=1.0e10, mu_n=1000.0, mu_p=400.0, tau_n=1e-7, tau_p=1e-7, enable_srh=True)
    tet_solver = UnstructuredSolver3D(tet_mesh, cfg)

    # Equilibrium built-in potential check vs analytic
    res_eq = tet_solver.solve_bias({"anode": 0.0, "cathode": 0.0})
    assert res_eq.converged
    Vt = K_B * 300.0 / Q_E
    vbi_analytic = Vt * np.log(Na * Nd / (1.0e10 ** 2))
    vbi_sim = float(np.max(res_eq.psi) - np.min(res_eq.psi))
    assert vbi_sim == pytest.approx(vbi_analytic, rel=5e-3)

    # Cross-check forward I-V against structured 3D DeviceSolver3D
    str_mesh = build_pn_diode_3d(length_um=L_um, height_um=Wy_um, width_um=Wz_um, Na=Na, Nd=Nd, nx_half=15, ny=ny, nz=nz, grading=1.0)
    str_solver = DeviceSolver3D(str_mesh, config=SolverConfig(mobility_model="constant", enable_srh=True, enable_auger=False))

    voltages = np.array([0.0, 0.2, 0.4, 0.5, 0.6])
    _, tet_I, last_tet = tet_solver.sweep_bias("anode", voltages, fixed_biases={"cathode": 0.0})
    assert last_tet.converged
    # Current conservation: I_anode + I_cathode == 0
    assert abs(tet_I["anode"][-1] + tet_I["cathode"][-1]) / max(abs(tet_I["anode"][-1]), 1e-30) < 1e-6

    # Compare at V=0.6 V against structured 3D solver
    str_res = str_solver.solve_bias({"anode": 0.6, "cathode": 0.0})
    assert str_res.converged
    I_tet = abs(tet_I["anode"][-1])
    I_str = abs(str_res.currents["anode"])
    rel_err = abs(I_tet - I_str) / max(I_str, 1e-30)
    assert rel_err < 0.02, f"3D tet I={I_tet:.4e} vs structured 3D I={I_str:.4e} (err={rel_err*100:.2f}%)"
