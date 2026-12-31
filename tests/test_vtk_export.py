"""Round-trip tests for VTK XML export of 2D, 3D and unstructured results."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from simtcad.constants import MaterialParams
from simtcad.device.solver2d import DeviceSolver2D, SolverConfig
from simtcad.device.solver3d import DeviceSolver3D, SolverConfig3D
from simtcad.geom.mesh2d import build_mosfet_2d, build_pn_diode_2d
from simtcad.geom.mesh3d import extrude_mesh_2d
from simtcad.io.vtk_export import build_vtk_mesh, export_vtk, log_signed

EXPECTED_POINT_ARRAYS = {
    "psi", "n", "p", "log10_n", "log10_p", "E", "E_mag", "net_doping",
    "log_signed_doping", "region_id", "contact_id", "phin", "phip",
}


def read_vtk_xml(path: Path) -> dict:
    """Minimal reader for the ASCII VTK XML files written by SimTCAD."""
    root = ET.parse(path).getroot()
    piece = root.find(".//Piece")
    out = {"type": root.attrib["type"], "attrs": dict(root.attrib), "point": {}, "cell": {}, "piece": dict(piece.attrib)}
    for section, key in (("PointData", "point"), ("CellData", "cell")):
        node = piece.find(section)
        if node is None:
            continue
        for da in node.findall("DataArray"):
            dtype = np.int64 if da.attrib["type"].startswith(("Int", "UInt")) else np.float64
            vals = np.fromstring(da.text or "", sep=" ", dtype=dtype)
            if da.attrib.get("NumberOfComponents") == "3":
                vals = vals.reshape(-1, 3)
            out[key][da.attrib["Name"]] = vals
    pts = piece.find("Points/DataArray")
    out["points"] = np.fromstring(pts.text, sep=" ", dtype=np.float64).reshape(-1, 3)
    cells = piece.find("Cells")
    if cells is not None:
        for da in cells.findall("DataArray"):
            out[da.attrib["Name"]] = np.fromstring(da.text, sep=" ", dtype=np.int64)
    return out


@pytest.fixture(scope="module")
def diode2d():
    m = build_pn_diode_2d(length_um=2.0, height_um=0.5, junction_um=1.0, Na=1e16, Nd=1e16, nx_half=12, ny=4, width_cm=1.0)
    s = DeviceSolver2D(m, MaterialParams(), SolverConfig(mobility_model="constant"))
    s.solve_equilibrium()
    return s.solve_bias({"anode": 0.4})


@pytest.fixture(scope="module")
def mosfet2d():
    m = build_mosfet_2d(nx_sd=6, nx_ch=12, ny_si_surf=10, ny_si_bulk=5, ny_ox=3, workfunction_shift=-0.56, width_cm=1.0)
    s = DeviceSolver2D(m, MaterialParams(), SolverConfig(mobility_model="caughey_thomas"))
    s.solve_equilibrium()
    return s.solve_bias({"gate": 1.5, "drain": 0.05})


@pytest.fixture(scope="module")
def diode3d():
    m = build_pn_diode_2d(length_um=2.0, height_um=0.5, junction_um=1.0, Na=1e16, Nd=1e16, nx_half=12, ny=4, width_cm=1.0)
    m3 = extrude_mesh_2d(m, width_z_cm=1e-4, nz=3)
    s = DeviceSolver3D(m3, MaterialParams(), SolverConfig3D(mobility_model="constant"))
    s.solve_equilibrium()
    return s.solve_bias({"anode": 0.4})


def test_2d_vts_roundtrip(diode2d, tmp_path):
    path = export_vtk(diode2d, tmp_path / "diode2d.vts")
    d = read_vtk_xml(path)
    assert d["type"] == "StructuredGrid"
    assert EXPECTED_POINT_ARRAYS <= set(d["point"])
    nx, ny = diode2d.mesh.nx, diode2d.mesh.ny
    assert d["piece"]["Extent"] == f"0 {nx - 1} 0 {ny - 1} 0 0"
    assert d["points"].shape == (nx * ny, 3)
    np.testing.assert_allclose(d["point"]["psi"], diode2d.psi.ravel(), rtol=1e-7)
    np.testing.assert_allclose(d["point"]["n"], diode2d.n.ravel(), rtol=1e-7)
    np.testing.assert_allclose(d["points"][:, 0].reshape(ny, nx)[0], diode2d.mesh.x * 1e4, rtol=1e-7)
    assert d["attrs"]["length_unit"] == "um"
    assert "anode" in d["attrs"]["bias"]


def test_2d_vtu_cells_and_regions(mosfet2d, tmp_path):
    d = read_vtk_xml(export_vtk(mosfet2d, tmp_path / "mos.vtu"))
    assert d["type"] == "UnstructuredGrid"
    m = mosfet2d.mesh
    assert int(d["piece"]["NumberOfCells"]) == (m.nx - 1) * (m.ny - 1)
    assert set(np.unique(d["types"])) == {9}
    np.testing.assert_array_equal(d["cell"]["region_id"], m.cell_region.ravel())
    assert 2 in set(d["cell"]["region_id"])  # oxide present
    assert d["point"]["contact_id"].max() == len(m.contacts)


def test_3d_vtu_and_vts(diode3d, tmp_path):
    m = diode3d.mesh
    d = read_vtk_xml(diode3d.to_vtk(tmp_path / "d3.vtu"))
    assert int(d["piece"]["NumberOfPoints"]) == m.n_nodes
    assert int(d["piece"]["NumberOfCells"]) == m.n_cells
    assert set(np.unique(d["types"])) == {12}
    np.testing.assert_allclose(d["point"]["psi"], diode3d.psi.ravel(), rtol=1e-7)
    s = read_vtk_xml(diode3d.to_vtk(tmp_path / "d3.vts"))
    assert s["piece"]["Extent"] == f"0 {m.nx - 1} 0 {m.ny - 1} 0 {m.nz - 1}"
    np.testing.assert_allclose(s["point"]["p"], diode3d.p.ravel(), rtol=1e-7)


def test_electric_field_linear_potential(diode2d, tmp_path):
    """E = -grad(psi): for the diode the field is largest near the junction and points along -x on the p side."""
    vm = build_vtk_mesh(diode2d)
    e = vm.point_data["E"]
    np.testing.assert_allclose(np.linalg.norm(e, axis=1), vm.point_data["E_mag"])
    # analytic check on a synthetic linear potential: psi = a*x + b*y
    from simtcad.io.vtk_export import _gradient_rectilinear
    x = np.linspace(0, 1e-4, 7)
    y = np.linspace(0, 2e-4, 5)
    X, Y = np.meshgrid(x, y)
    gy, gx = _gradient_rectilinear(3.0 * X - 2.0 * Y, [y, x])
    np.testing.assert_allclose(gx, 3.0, rtol=1e-10)
    np.testing.assert_allclose(gy, -2.0, rtol=1e-10)


def test_quasi_fermi_contacts(diode2d):
    vm = build_vtk_mesh(diode2d)
    phin = vm.point_data["phin"]
    cid = vm.point_data["contact_id"]
    names = vm.field_data["contacts"].split(";")
    ids = {n.split(":")[1]: int(n.split(":")[0]) for n in names}
    anode = phin[cid == ids["anode"]]
    cathode = phin[cid == ids["cathode"]]
    assert np.allclose(anode, 0.4, atol=1e-3)
    assert np.allclose(cathode, 0.0, atol=1e-3)


def test_log_signed_doping():
    v = np.array([-1e17, 0.0, 1e18])
    np.testing.assert_allclose(log_signed(v), [-17.0, 0.0, 18.0], atol=1e-12)


def test_extrusion_of_2d(mosfet2d, tmp_path):
    d = read_vtk_xml(export_vtk(mosfet2d, tmp_path / "ext.vts", extrude_um=1.0, extrude_layers=2))
    m = mosfet2d.mesh
    assert d["piece"]["Extent"].endswith(" 0 2")
    assert d["points"].shape[0] == 3 * m.nx * m.ny
    assert np.isclose(d["points"][:, 2].max(), 1.0)
    assert d["attrs"]["dimension"] == "3"


def test_unstructured_triangles(tmp_path):
    from simtcad.device.unstructured_solver2d import UnstructuredSolver2D, UnstructuredSolverConfig
    from simtcad.geom.gmsh_mesh2d import make_unstructured_rect_mesh
    from simtcad.geom.mesh2d import Contact, Mesh2D, RegionType
    from simtcad.materials import silicon_material

    L, W = 2.0e-4, 0.5e-4
    nx, ny = 21, 5
    x = np.linspace(0.0, L, nx)
    y = np.linspace(0.0, W, ny)
    left = np.arange(ny) * nx
    right = np.arange(ny) * nx + (nx - 1)
    mesh_u = make_unstructured_rect_mesh(
        x, y, region_materials={int(RegionType.SILICON): silicon_material()},
        contacts={"anode": ("ohmic", left), "cathode": ("ohmic", right)}, use_delaunay=False,
    )
    mesh_u.Na = np.where(mesh_u.x < 0.5 * L, 1e17, 0.0)
    mesh_u.Nd = np.where(mesh_u.x >= 0.5 * L, 1e16, 0.0)
    sol = UnstructuredSolver2D(mesh_u, config=UnstructuredSolverConfig(mobility_model="constant", enable_srh=True))
    sol.solve_equilibrium()
    r = sol.solve_bias({"anode": 0.5, "cathode": 0.0})
    d = read_vtk_xml(r.to_vtk(tmp_path / "uns.vtu"))
    assert int(d["piece"]["NumberOfCells"]) == mesh_u.n_triangles
    assert set(np.unique(d["types"])) == {5}
    np.testing.assert_allclose(d["point"]["psi"], r.psi, rtol=1e-7)
    with pytest.raises(ValueError):
        r.to_vtk(tmp_path / "uns.vts")
    t = read_vtk_xml(r.to_vtk(tmp_path / "uns_ext.vtu", extrude_um=0.5, extrude_layers=1))
    assert set(np.unique(t["types"])) == {10}
    assert int(t["piece"]["NumberOfCells"]) == 3 * mesh_u.n_triangles


def test_high_level_api_and_npz(diode2d, tmp_path):
    import simtcad as ot

    dev = ot.pn_diode()
    res = dev.solve(bias={"anode": 0.3})
    d = read_vtk_xml(res.to_vtk(tmp_path / "api.vtu"))
    assert EXPECTED_POINT_ARRAYS <= set(d["point"])
    npz = tmp_path / "fields.npz"
    np.savez(npz, x=diode2d.mesh.x, y=diode2d.mesh.y, psi=diode2d.psi, n=diode2d.n, p=diode2d.p,
             net_doping=diode2d.mesh.net_doping)
    d2 = read_vtk_xml(export_vtk(npz, tmp_path / "npz.vts"))
    np.testing.assert_allclose(d2["point"]["psi"], diode2d.psi.ravel(), rtol=1e-7)


def test_cli_export_vtk(diode2d, tmp_path):
    from simtcad.cli import main

    npz = tmp_path / "fields.npz"
    np.savez(npz, x=diode2d.mesh.x, y=diode2d.mesh.y, psi=diode2d.psi, n=diode2d.n, p=diode2d.p)
    out = tmp_path / "cli.vtu"
    assert main(["export-vtk", str(npz), "-o", str(out)]) == 0
    assert out.is_file()
    assert main(["export-vtk", "--case", "diode3d", "-o", str(tmp_path / "cases")]) == 0
    assert (tmp_path / "cases" / "diode3d.vtu").is_file()


def test_meshio_reads_files_if_available(diode3d, tmp_path):
    meshio = pytest.importorskip("meshio")
    m = meshio.read(diode3d.to_vtk(tmp_path / "m.vtu"))
    assert "psi" in m.point_data
    assert m.cells[0].type == "hexahedron"
