"""Tests for DEVSIM-ported features: Gmsh unstructured mesh, SymPy models, quad precision, DEVSIM xcheck.

SPDX-License-Identifier: Apache-2.0
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest
from scipy.spatial import Delaunay

from simtcad.constants import Q_E
from simtcad.materials import silicon_material, sio2_material
from simtcad.materials_sic import sic4h_material
from simtcad.geom.mesh2d import Mesh2D, Contact, RegionType
from simtcad.geom.gmsh_mesh2d import (
    UnstructuredMesh2D,
    load_gmsh_msh,
    write_gmsh_msh_v2,
    make_unstructured_rect_mesh,
)
from simtcad.device.solver2d import DeviceSolver2D, SolverConfig
from simtcad.device.unstructured_solver2d import UnstructuredSolver2D, UnstructuredSolverConfig
from simtcad.device.symbolic_model import (
    SymbolicNodeModel,
    SymbolicEdgeModel,
    symbolic_srh_model,
    symbolic_acceptor_trap_charge_model,
)
from simtcad.device.physics import srh_recombination_arrays
from simtcad.device.extended_precision import ExtendedPrecisionDiode1D, bernoulli_mp
from simtcad.device.devsim_backend import is_devsim_available, run_devsim_pn_diode_1d


def test_gmsh_v2_roundtrip_and_voronoi_area(tmp_path: Path) -> None:
    x = np.linspace(0.0, 1.0e-4, 11)
    y = np.linspace(0.0, 0.5e-4, 6)
    nx, ny = x.size, y.size
    m0 = make_unstructured_rect_mesh(
        x, y,
        contacts={"left": ("ohmic", np.arange(ny) * nx), "right": ("ohmic", np.arange(ny) * nx + (nx - 1))},
        use_delaunay=True,
    )
    assert m0.n_negative_couples == 0
    assert abs(float(np.sum(m0.vol_total)) - m0.total_area()) / m0.total_area() < 1e-12

    msh_file = tmp_path / "rect_v2.msh"
    write_gmsh_msh_v2(m0, msh_file)
    m1 = load_gmsh_msh(msh_file)
    assert m1.n_nodes == m0.n_nodes
    assert m1.n_triangles == m0.n_triangles
    assert set(m1.contacts.keys()) == {"left", "right"}
    assert abs(float(np.sum(m1.vol_total)) - m1.total_area()) / m1.total_area() < 1e-12


def test_gmsh_v4_1_loader(tmp_path: Path) -> None:
    """Verify Gmsh v4.1 ASCII $Entities / $Nodes / $Elements parsing."""
    msh_v4 = """$MeshFormat
4.1 0 8
$EndMeshFormat
$PhysicalNames
3
1 1 "anode"
1 2 "cathode"
2 3 "silicon"
$EndPhysicalNames
$Entities
4 4 1 0
1 0 0 0 0
2 1e-4 0 0 0
3 1e-4 1e-4 0 0
4 0 1e-4 0 0
1 0 0 0 0 1e-4 0 1 1 2 1 -4
2 1e-4 0 0 1e-4 1e-4 0 1 2 2 2 -3
3 0 0 0 1e-4 0 0 0 2 1 -2
4 0 1e-4 0 1e-4 1e-4 0 0 2 4 -3
1 0 0 0 1e-4 1e-4 0 1 3 4 1 2 3 4
$EndEntities
$Nodes
1 4 1 4
2 1 0 4
1
2
3
4
0 0 0
1e-4 0 0
1e-4 1e-4 0
0 1e-4 0
$EndNodes
$Elements
3 4 1 4
1 1 1 1
1 1 4
1 2 1 1
2 2 3
2 1 2 2
3 1 2 3
4 1 3 4
$EndElements
"""
    p = tmp_path / "unit_v4.msh"
    p.write_text(msh_v4, encoding="utf-8")
    m = load_gmsh_msh(p)
    assert m.n_nodes == 4
    assert m.n_triangles == 2
    assert set(m.contacts.keys()) == {"anode", "cathode"}
    assert abs(m.total_area() - 1.0e-8) / 1.0e-8 < 1e-12
    assert abs(float(np.sum(m.vol_total)) - 1.0e-8) / 1.0e-8 < 1e-12


def test_pn_diode_unstructured_matches_structured_and_analytic() -> None:
    L, W = 2.0e-4, 0.5e-4
    nx, ny = 41, 5
    x = np.linspace(0.0, L, nx)
    y = np.linspace(0.0, W, ny)
    Na_val, Nd_val = 1.0e17, 1.0e16
    mat_si = silicon_material()
    X, Y = np.meshgrid(x, y)
    Na_2d = np.where(X < 0.5 * L, Na_val, 0.0)
    Nd_2d = np.where(X >= 0.5 * L, Nd_val, 0.0)
    left_idx = np.arange(ny) * nx
    right_idx = np.arange(ny) * nx + (nx - 1)

    mesh_s = Mesh2D(
        x=x, y=y,
        cell_region=np.full((ny - 1, nx - 1), int(RegionType.SILICON), dtype=np.int32),
        net_doping=Nd_2d - Na_2d, total_doping=Nd_2d + Na_2d,
        Nd=Nd_2d, Na=Na_2d,
        contacts={"anode": Contact("anode", "ohmic", left_idx), "cathode": Contact("cathode", "ohmic", right_idx)},
        region_materials={int(RegionType.SILICON): mat_si},
    )
    sol_s = DeviceSolver2D(mesh_s, config=SolverConfig(mobility_model="constant", enable_srh=True, enable_incomplete_ionization=False))
    eq_s = sol_s.solve_equilibrium()

    mesh_u = make_unstructured_rect_mesh(
        x, y,
        region_materials={int(RegionType.SILICON): mat_si},
        contacts={"anode": ("ohmic", left_idx), "cathode": ("ohmic", right_idx)},
        use_delaunay=False,
    )
    mesh_u.Na = np.where(mesh_u.x < 0.5 * L, Na_val, 0.0)
    mesh_u.Nd = np.where(mesh_u.x >= 0.5 * L, Nd_val, 0.0)
    sol_u = UnstructuredSolver2D(mesh_u, config=UnstructuredSolverConfig(mobility_model="constant", enable_srh=True))
    eq_u = sol_u.solve_equilibrium()

    Vbi_an = mat_si.V_T * np.log(Na_val * Nd_val / (mat_si.ni ** 2))
    Vbi_u = float(np.max(eq_u.psi) - np.min(eq_u.psi))
    assert abs(Vbi_u - Vbi_an) < 1e-4

    rs = sol_s.solve_bias({"anode": 0.5, "cathode": 0.0})
    ru = sol_u.solve_bias({"anode": 0.5, "cathode": 0.0})
    assert rs.converged and ru.converged
    assert abs(ru.currents["anode"] - rs.currents["anode"]) / abs(rs.currents["anode"]) < 1e-3


def test_mos_capacitor_unstructured_matches_structured() -> None:
    tox, tsi, Lx = 10.0e-7, 0.5e-4, 0.2e-4
    x = np.linspace(0.0, Lx, 5)
    y = np.concatenate([np.linspace(0.0, tox, 5), np.linspace(tox, tox + tsi, 35)[1:]])
    nx, ny = x.size, y.size
    ymid = 0.5 * (y[:-1] + y[1:])
    creg = np.broadcast_to(np.where(ymid[:, None] < tox, int(RegionType.OXIDE), int(RegionType.SILICON)).astype(np.int32), (ny - 1, nx - 1)).copy()
    X, Y = np.meshgrid(x, y)
    Na_2d = np.where(Y >= tox - 1e-12, 1.0e17, 0.0)
    gate_idx = np.arange(nx)
    sub_idx = (ny - 1) * nx + np.arange(nx)
    mat_si, mat_ox = silicon_material(), sio2_material()

    mesh_s = Mesh2D(
        x=x, y=y, cell_region=creg, net_doping=-Na_2d, total_doping=Na_2d,
        Nd=np.zeros_like(Na_2d), Na=Na_2d,
        contacts={"gate": Contact("gate", "gate", gate_idx), "substrate": Contact("substrate", "ohmic", sub_idx)},
        region_materials={int(RegionType.SILICON): mat_si, int(RegionType.OXIDE): mat_ox},
    )
    sol_s = DeviceSolver2D(mesh_s, config=SolverConfig(mobility_model="constant", enable_srh=False, enable_incomplete_ionization=False))

    mesh_u = make_unstructured_rect_mesh(
        x, y,
        region_fn=lambda cx, cy: int(RegionType.OXIDE) if cy < tox else int(RegionType.SILICON),
        region_materials={int(RegionType.SILICON): mat_si, int(RegionType.OXIDE): mat_ox},
        contacts={"gate": ("gate", gate_idx), "substrate": ("ohmic", sub_idx)},
        use_delaunay=False,
    )
    mesh_u.Na = np.where(mesh_u.y >= tox - 1e-12, 1.0e17, 0.0)
    sol_u = UnstructuredSolver2D(mesh_u, config=UnstructuredSolverConfig(mobility_model="constant", enable_srh=False))

    if_nodes = np.where(np.abs(mesh_u.y - tox) < 1e-12)[0]
    for Vg in (-1.0, 0.0, 1.0):
        rms = sol_s.solve_equilibrium({"gate": Vg, "substrate": 0.0})
        rmu = sol_u.solve_equilibrium({"gate": Vg, "substrate": 0.0})
        assert abs(float(np.mean(rmu.psi[if_nodes])) - float(np.mean(rms.psi[4, :]))) < 1e-12


def test_symbolic_model_derivatives_and_exact_srh_equivalence() -> None:
    mat_si = silicon_material()
    sym_srh = symbolic_srh_model(mat_si.ni, mat_si.tau_n, mat_si.tau_p)
    psi = np.array([0.1, 0.3, -0.2])
    n = np.array([1e14, 1e16, 1e8])
    p = np.array([1e10, 1e12, 1e16])
    r_sym, dr_psi, dr_n, dr_p = sym_srh.evaluate(psi, n, p)
    r_ref, drn_ref, drp_ref = srh_recombination_arrays(n, p, mat_si.ni, mat_si.tau_n, mat_si.tau_p)
    assert np.allclose(r_sym, r_ref, rtol=1e-12, atol=0.0)
    assert np.allclose(dr_n, drn_ref, rtol=1e-12, atol=0.0)
    assert np.allclose(dr_p, drp_ref, rtol=1e-12, atol=0.0)
    assert np.all(dr_psi == 0.0)

    # Unbound symbol should raise ValueError
    with pytest.raises(ValueError, match="unbound symbols"):
        SymbolicNodeModel("bad", "n * unknown_param")

    # Edge model derivative check against finite difference
    em = SymbolicEdgeModel("test_edge", "(psi_v - psi_u) / d * (n_u + n_v) * 0.5")
    val, derivs = em.evaluate(
        np.array([0.0]), np.array([0.2]), np.array([1e15]), np.array([2e15]),
        np.array([1e10]), np.array([1e10]), np.array([1e-5]),
    )
    assert abs(float(derivs["psi_v"][0]) - 1.5e20) / 1.5e20 < 1e-12

    # Full 2D solver exact SRH equivalence
    L, W = 2.0e-4, 0.5e-4
    nx, ny = 31, 3
    x = np.linspace(0.0, L, nx)
    y = np.linspace(0.0, W, ny)
    mesh = make_unstructured_rect_mesh(
        x, y,
        region_materials={int(RegionType.SILICON): mat_si},
        contacts={"anode": ("ohmic", np.arange(ny) * nx), "cathode": ("ohmic", np.arange(ny) * nx + (nx - 1))},
        use_delaunay=False,
    )
    mesh.Na = np.where(mesh.x < 0.5 * L, 1e17, 0.0)
    mesh.Nd = np.where(mesh.x >= 0.5 * L, 1e16, 0.0)

    s_builtin = UnstructuredSolver2D(mesh, config=UnstructuredSolverConfig(enable_srh=True))
    s_sym = UnstructuredSolver2D(mesh, config=UnstructuredSolverConfig(enable_srh=False, custom_recombination=[sym_srh]))
    r1 = s_builtin.solve_bias({"anode": 0.5, "cathode": 0.0})
    r2 = s_sym.solve_bias({"anode": 0.5, "cathode": 0.0})
    assert r1.converged and r2.converged
    assert abs(r2.currents["anode"] - r1.currents["anode"]) / abs(r1.currents["anode"]) < 1e-10

    # Custom acceptor trap charge model converges cleanly
    trap = symbolic_acceptor_trap_charge_model(N_t=1e14, n1=1e10, p1=1e10)
    s_trap = UnstructuredSolver2D(mesh, config=UnstructuredSolverConfig(enable_srh=True, custom_charge=[trap]))
    rt = s_trap.solve_equilibrium()
    assert rt.converged


def test_extended_precision_sic_off_state_leakage() -> None:
    mat_sic = sic4h_material()
    L = 4.0e-4
    x = np.linspace(0.0, L, 31)
    Na = np.where(x < 0.5 * L, 1.0e17, 0.0)
    Nd = np.where(x >= 0.5 * L, 1.0e16, 0.0)

    sol_q = ExtendedPrecisionDiode1D(x, Nd, Na, material=mat_sic, dps=34, enable_srh=True)
    r_eq = sol_q.solve_equilibrium()
    assert r_eq.converged
    assert abs(r_eq.current_A_cm2) < 1e-29

    r_rev = sol_q.solve_bias(-1.0)
    assert r_rev.converged
    # True reverse SRH generation leakage must be negative and in the 1e-28..1e-25 A/cm^2 physical range
    assert r_rev.current_A_cm2 < 0.0
    assert 1e-28 < abs(r_rev.current_A_cm2) < 1e-24


@pytest.mark.skipif(not is_devsim_available(), reason="Optional devsim package not installed")
def test_optional_devsim_crosscheck_backend() -> None:
    mat_si = silicon_material()
    L = 2.0e-4
    xc = run_devsim_pn_diode_1d(
        L, 1.0e17, 1.0e16, [0.4, 0.5],
        n_points=61, mu_n=mat_si.mu_n0, mu_p=mat_si.mu_p0,
        ni=mat_si.ni, tau_n=mat_si.tau_n, tau_p=mat_si.tau_p,
        eps_r=mat_si.eps_rel, T=mat_si.T,
    )
    assert all(xc.converged)
    assert abs(xc.Vbi_V - 0.774) < 0.005
    assert xc.currents_A_cm2[1] > xc.currents_A_cm2[0] > 0.0
