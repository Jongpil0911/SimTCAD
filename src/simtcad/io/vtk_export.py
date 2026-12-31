"""VTK XML export of SimTCAD 2D/3D device results for ParaView and other VTK readers.

Writes ASCII VTK XML files without external dependencies:

* .vts StructuredGrid for tensor-product (rectilinear) meshes, 2D and 3D.
* .vtu UnstructuredGrid for tensor-product meshes (quads / hexahedra) and for
  2D unstructured triangular meshes (triangles).

Point data written for a solved bias point:

======================  =====================================================
name                    meaning
======================  =====================================================
psi                     electrostatic potential [V]
n, p                    electron / hole density [cm^-3]
log10_n, log10_p        log10 of the carrier densities [cm^-3]
E                       electric field vector -grad(psi) [V/cm], 3 components
E_mag                   |E| [V/cm]
net_doping              N_D - N_A [cm^-3]
log_signed_doping       sign(N) * log10(1 + |N|) with N = N_D - N_A
region_id               material region id of the node (see REGION_NAMES)
contact_id              0 for interior nodes, otherwise 1-based contact index
phin, phip              quasi-Fermi potentials [V] (Boltzmann, semiconductors)
======================  =====================================================

Cell data region_id holds the material region of every cell.

Coordinates are written in micrometres by default (length_unit="um");
field values keep the solver CGS units (V, cm^-3, V/cm).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping
from xml.sax.saxutils import escape

import numpy as np

from simtcad.constants import MaterialParams
from simtcad.geom.mesh2d import RegionType

REGION_NAMES: dict[int, str] = {int(r): r.name for r in RegionType}

_LENGTH_SCALE = {"um": 1.0e4, "cm": 1.0, "nm": 1.0e7}

VTK_TRIANGLE = 5
VTK_QUAD = 9
VTK_TETRA = 10
VTK_HEXAHEDRON = 12


@dataclass
class VTKMesh:
    """Neutral mesh and field container consumed by the VTK writers."""

    points: np.ndarray                      # (N, 3) in the chosen length unit
    kind: str                               # "structured" | "quads" | "triangles" | "hexes" | "tets"
    cells: np.ndarray | None = None         # (M, k) connectivity for unstructured kinds
    extent: tuple[int, int, int, int, int, int] | None = None
    point_data: dict[str, np.ndarray] = field(default_factory=dict)
    cell_data: dict[str, np.ndarray] = field(default_factory=dict)
    field_data: dict[str, str] = field(default_factory=dict)
    dimension: int = 2


# ---------------------------------------------------------------------------
# Field helpers
# ---------------------------------------------------------------------------

def log_signed(values: np.ndarray) -> np.ndarray:
    """Signed logarithm sign(v) * log10(1 + |v|)."""
    v = np.asarray(values, dtype=np.float64)
    return np.sign(v) * np.log10(1.0 + np.abs(v))


def _gradient_rectilinear(values: np.ndarray, axes: list[np.ndarray]) -> list[np.ndarray]:
    """Gradient of a nodal array on a rectilinear grid (coordinates in cm)."""
    grads = []
    for ax_i, coord in enumerate(axes):
        if coord.size < 2:
            grads.append(np.zeros_like(values))
            continue
        edge_order = 2 if coord.size >= 3 else 1
        grads.append(np.gradient(values, coord, axis=ax_i, edge_order=edge_order))
    return grads


def _node_gradient_triangles(points_cm: np.ndarray, triangles: np.ndarray,
                             values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Area-weighted nodal gradient of a piecewise-linear field on triangles."""
    p = points_cm[triangles]
    v = values[triangles]
    x1, y1 = p[:, 0, 0], p[:, 0, 1]
    x2, y2 = p[:, 1, 0], p[:, 1, 1]
    x3, y3 = p[:, 2, 0], p[:, 2, 1]
    det = (x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1)
    det = np.where(np.abs(det) < 1e-300, 1e-300, det)
    gx = ((v[:, 1] - v[:, 0]) * (y3 - y1) - (v[:, 2] - v[:, 0]) * (y2 - y1)) / det
    gy = ((v[:, 2] - v[:, 0]) * (x2 - x1) - (v[:, 1] - v[:, 0]) * (x3 - x1)) / det
    area = 0.5 * np.abs(det)
    n_nodes = points_cm.shape[0]
    wsum = np.zeros(n_nodes)
    ax = np.zeros(n_nodes)
    ay = np.zeros(n_nodes)
    for k in range(3):
        idx = triangles[:, k]
        np.add.at(wsum, idx, area)
        np.add.at(ax, idx, area * gx)
        np.add.at(ay, idx, area * gy)
    wsum = np.where(wsum > 0.0, wsum, 1.0)
    return ax / wsum, ay / wsum


def _quasi_fermi(psi: np.ndarray, n: np.ndarray, p: np.ndarray, semi: np.ndarray,
                 ni: float, vt: float) -> tuple[np.ndarray, np.ndarray]:
    """Boltzmann quasi-Fermi potentials [V]; NaN outside semiconductor nodes."""
    phin = np.full(psi.shape, np.nan)
    phip = np.full(psi.shape, np.nan)
    ok_n = semi & (n > 0.0)
    ok_p = semi & (p > 0.0)
    phin[ok_n] = psi[ok_n] - vt * np.log(n[ok_n] / ni)
    phip[ok_p] = psi[ok_p] + vt * np.log(p[ok_p] / ni)
    return phin, phip


def _region_nodes_from_cells_structured(cell_region: np.ndarray, node_shape: tuple[int, ...]) -> np.ndarray:
    """Assign each node the region of an adjacent cell; semiconductor wins at interfaces."""
    out = np.zeros(node_shape, dtype=np.int32)
    cells = list(np.ndindex(cell_region.shape))
    # oxide first so that semiconductor ids overwrite shared interface nodes
    cells.sort(key=lambda c: 0 if int(cell_region[c]) == int(RegionType.OXIDE) else 1)
    for c in cells:
        rid = int(cell_region[c])
        if cell_region.ndim == 2:
            iy, ix = c
            out[iy:iy + 2, ix:ix + 2] = rid
        else:
            iz, iy, ix = c
            out[iz:iz + 2, iy:iy + 2, ix:ix + 2] = rid
    return out


def _contact_ids(n_nodes: int, contacts: Mapping[str, Any] | None) -> tuple[np.ndarray, list[str]]:
    ids = np.zeros(n_nodes, dtype=np.int32)
    names: list[str] = []
    if contacts:
        for i, (name, c) in enumerate(contacts.items(), start=1):
            names.append(str(name))
            idx = np.asarray(getattr(c, "node_indices", []), dtype=np.int64).ravel()
            idx = idx[(idx >= 0) & (idx < n_nodes)]
            ids[idx] = i
    return ids, names


def _bias_label(biases: Mapping[str, float] | None) -> str:
    if not biases:
        return ""
    return ", ".join(f"{k}={float(v):.4g} V" for k, v in biases.items())


def _common_point_fields(psi: np.ndarray, n: np.ndarray, p: np.ndarray, net: np.ndarray,
                         region: np.ndarray, semi: np.ndarray, contact: np.ndarray,
                         evec: np.ndarray, ni: float, vt: float) -> dict[str, np.ndarray]:
    phin, phip = _quasi_fermi(psi, n, p, semi, ni, vt)
    return {
        "psi": psi,
        "n": n,
        "p": p,
        "log10_n": np.log10(np.maximum(n, 1.0)),
        "log10_p": np.log10(np.maximum(p, 1.0)),
        "E": evec,
        "E_mag": np.linalg.norm(evec, axis=1),
        "net_doping": net,
        "log_signed_doping": log_signed(net),
        "region_id": region.astype(np.int32),
        "contact_id": contact,
        "phin": phin,
        "phip": phip,
    }


# ---------------------------------------------------------------------------
# Conversion from solver results
# ---------------------------------------------------------------------------

def _unwrap(result: Any) -> Any:
    """Accept SolveResult / SweepResult wrappers from the high-level API."""
    if hasattr(result, "raw") and hasattr(result.raw, "mesh"):
        return result.raw
    if getattr(result, "last_state", None) is not None and not hasattr(result, "mesh"):
        return _unwrap(result.last_state)
    return result


def _is_unstructured_result(obj: Any) -> bool:
    mesh = getattr(obj, "mesh", None)
    return mesh is not None and hasattr(mesh, "triangles") and hasattr(mesh, "points")


def build_vtk_mesh(
    result: Any,
    *,
    length_unit: str = "um",
    material: MaterialParams | None = None,
    extrude_um: float | None = None,
    extrude_layers: int = 1,
    mesh_format: str = "auto",
) -> VTKMesh:
    """Convert a 2D, 3D or unstructured 2D solver result into a VTKMesh.

    extrude_um extrudes a 2D result along z by the given thickness in micrometres
    (fields are copied to every z plane). mesh_format is "structured" (.vts),
    "unstructured" (.vtu) or "auto".
    """
    if length_unit not in _LENGTH_SCALE:
        raise ValueError(f"length_unit must be one of {sorted(_LENGTH_SCALE)}, got {length_unit!r}")
    scale = _LENGTH_SCALE[length_unit]
    res = _unwrap(result)
    mat = material or MaterialParams()
    ni = float(getattr(mat, "ni", 1.0e10))
    vt = float(mat.V_T)

    if _is_unstructured_result(res):
        vm = _from_unstructured(res, scale, ni, vt)
    else:
        psi = np.asarray(res.psi, dtype=np.float64)
        if psi.ndim == 3:
            vm = _from_structured_3d(res, scale, ni, vt)
        elif psi.ndim == 2:
            vm = _from_structured_2d(res, scale, ni, vt)
        else:
            raise TypeError(f"Unsupported result array dimension {psi.ndim}")

    if extrude_um is not None and vm.dimension == 2:
        thickness = float(extrude_um) * 1.0e-4 * scale  # um -> output unit
        vm = _extrude(vm, thickness, int(extrude_layers))

    if mesh_format == "structured" and vm.kind != "structured":
        raise ValueError("Structured .vts output is only available for tensor-product meshes")
    if mesh_format == "unstructured" and vm.kind == "structured":
        vm = _structured_to_unstructured(vm)
    vm.field_data.setdefault("length_unit", length_unit)
    vm.field_data.setdefault("field_units", "psi,phin,phip: V; n,p,net_doping: cm^-3; E: V/cm")
    return vm


def _from_structured_2d(res: Any, scale: float, ni: float, vt: float) -> VTKMesh:
    m = res.mesh
    x = np.asarray(m.x, dtype=np.float64)
    y = np.asarray(m.y, dtype=np.float64)
    ny, nx = y.size, x.size
    psi = np.asarray(res.psi, dtype=np.float64).reshape(ny, nx)
    n = np.asarray(res.n, dtype=np.float64).reshape(ny, nx)
    p = np.asarray(res.p, dtype=np.float64).reshape(ny, nx)
    gy, gx = _gradient_rectilinear(psi, [y, x])
    evec = np.stack([-gx.ravel(), -gy.ravel(), np.zeros(nx * ny)], axis=1)
    cell_region = np.asarray(m.cell_region, dtype=np.int32)
    region = _region_nodes_from_cells_structured(cell_region, (ny, nx)).ravel()
    semi = ~_node_touches_only_insulator(cell_region, (ny, nx)).ravel()
    contact, cnames = _contact_ids(nx * ny, getattr(m, "contacts", None))
    pd = _common_point_fields(psi.ravel(), n.ravel(), p.ravel(),
                              np.asarray(m.net_doping, dtype=np.float64).reshape(-1),
                              region, semi, contact, evec, ni, vt)
    X, Y = np.meshgrid(x * scale, y * scale, indexing="xy")
    pts = np.stack([X.ravel(), Y.ravel(), np.zeros(nx * ny)], axis=1)
    fd = {"bias": _bias_label(getattr(res, "biases", None)), "dimension": "2"}
    if cnames:
        fd["contacts"] = ";".join(f"{i}:{c}" for i, c in enumerate(cnames, start=1))
    return VTKMesh(points=pts, kind="structured", extent=(0, nx - 1, 0, ny - 1, 0, 0),
                   point_data=pd, cell_data={"region_id": cell_region.ravel()},
                   field_data=fd, dimension=2)


_INSULATORS = {int(RegionType.OXIDE), int(RegionType.SIN)}


def _node_touches_only_insulator(cell_region: np.ndarray, node_shape: tuple[int, ...]) -> np.ndarray:
    """True for nodes whose adjacent cells are all insulators (oxide / nitride)."""
    semi_cells = ~np.isin(cell_region, list(_INSULATORS))
    touch = np.zeros(node_shape, dtype=bool)
    if cell_region.ndim == 2:
        for oy in (0, 1):
            for ox in (0, 1):
                ny, nx = node_shape
                touch[oy:ny - 1 + oy, ox:nx - 1 + ox] |= semi_cells
    else:
        nz, ny, nx = node_shape
        for oz in (0, 1):
            for oy in (0, 1):
                for ox in (0, 1):
                    touch[oz:nz - 1 + oz, oy:ny - 1 + oy, ox:nx - 1 + ox] |= semi_cells
    return ~touch


def _from_structured_3d(res: Any, scale: float, ni: float, vt: float) -> VTKMesh:
    m = res.mesh
    x = np.asarray(m.x, dtype=np.float64)
    y = np.asarray(m.y, dtype=np.float64)
    z = np.asarray(m.z, dtype=np.float64)
    nz, ny, nx = z.size, y.size, x.size
    shape = (nz, ny, nx)
    psi = np.asarray(res.psi, dtype=np.float64).reshape(shape)
    n = np.asarray(res.n, dtype=np.float64).reshape(shape)
    p = np.asarray(res.p, dtype=np.float64).reshape(shape)
    gz, gy, gx = _gradient_rectilinear(psi, [z, y, x])
    evec = np.stack([-gx.ravel(), -gy.ravel(), -gz.ravel()], axis=1)
    cell_region = np.asarray(m.cell_region, dtype=np.int32)
    region = _region_nodes_from_cells_structured(cell_region, shape).ravel()
    semi = ~_node_touches_only_insulator(cell_region, shape).ravel()
    contact, cnames = _contact_ids(nx * ny * nz, getattr(m, "contacts", None))
    pd = _common_point_fields(psi.ravel(), n.ravel(), p.ravel(),
                              np.asarray(m.net_doping, dtype=np.float64).reshape(-1),
                              region, semi, contact, evec, ni, vt)
    Z, Y, X = np.meshgrid(z * scale, y * scale, x * scale, indexing="ij")
    pts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
    fd = {"bias": _bias_label(getattr(res, "biases", None)), "dimension": "3"}
    if cnames:
        fd["contacts"] = ";".join(f"{i}:{c}" for i, c in enumerate(cnames, start=1))
    return VTKMesh(points=pts, kind="structured", extent=(0, nx - 1, 0, ny - 1, 0, nz - 1),
                   point_data=pd, cell_data={"region_id": cell_region.ravel()},
                   field_data=fd, dimension=3)


def _from_unstructured(res: Any, scale: float, ni: float, vt: float) -> VTKMesh:
    m = res.mesh
    pts2 = np.asarray(m.points, dtype=np.float64)
    tris = np.asarray(m.triangles, dtype=np.int64)
    nn = pts2.shape[0]
    psi = np.asarray(res.psi, dtype=np.float64).ravel()
    n = np.asarray(res.n, dtype=np.float64).ravel()
    p = np.asarray(res.p, dtype=np.float64).ravel()
    gx, gy = _node_gradient_triangles(pts2, tris, psi)
    evec = np.stack([-gx, -gy, np.zeros(nn)], axis=1)
    tri_region = np.asarray(m.tri_region, dtype=np.int32)
    region = np.zeros(nn, dtype=np.int32)
    semi = np.zeros(nn, dtype=bool)
    for t, rid in zip(tris, tri_region):
        if int(rid) not in _INSULATORS or not semi[t].any():
            region[t] = int(rid)
        if int(rid) not in _INSULATORS:
            semi[t] = True
    semi_mask = getattr(m, "is_semi", None)
    if semi_mask is not None:
        semi = np.asarray(semi_mask, dtype=bool)
    contact, cnames = _contact_ids(nn, getattr(m, "contacts", None))
    net = np.asarray(m.net_doping, dtype=np.float64).ravel()
    pd = _common_point_fields(psi, n, p, net, region, semi, contact, evec, ni, vt)
    pts = np.column_stack([pts2[:, 0] * scale, pts2[:, 1] * scale, np.zeros(nn)])
    fd = {"bias": _bias_label(getattr(res, "biases", None)), "dimension": "2", "mesh": "unstructured"}
    if cnames:
        fd["contacts"] = ";".join(f"{i}:{c}" for i, c in enumerate(cnames, start=1))
    return VTKMesh(points=pts, kind="triangles", cells=tris, point_data=pd,
                   cell_data={"region_id": tri_region}, field_data=fd, dimension=2)


def _extrude(vm: VTKMesh, thickness: float, layers: int) -> VTKMesh:
    """Extrude a 2D VTKMesh along z into layers slabs (thickness in output units)."""
    layers = max(int(layers), 1)
    z = np.linspace(0.0, thickness, layers + 1)
    n0 = vm.points.shape[0]
    pts = np.vstack([np.column_stack([vm.points[:, 0], vm.points[:, 1], np.full(n0, zk)]) for zk in z])
    pd = {k: np.concatenate([v] * (layers + 1), axis=0) for k, v in vm.point_data.items()}
    fd = dict(vm.field_data)
    fd["dimension"] = "3"
    fd["extruded_from_2d"] = f"{thickness:g}"
    if vm.kind == "structured":
        nx = vm.extent[1] + 1
        ny = vm.extent[3] + 1
        return VTKMesh(points=pts, kind="structured", extent=(0, nx - 1, 0, ny - 1, 0, layers),
                       point_data=pd,
                       cell_data={"region_id": np.tile(vm.cell_data["region_id"], layers)},
                       field_data=fd, dimension=3)
    base = np.asarray(vm.cells)
    tets = []
    for k in range(layers):
        b0 = k * n0
        b1 = (k + 1) * n0
        a, b, c = base[:, 0] + b0, base[:, 1] + b0, base[:, 2] + b0
        d, e, f = base[:, 0] + b1, base[:, 1] + b1, base[:, 2] + b1
        tets.append(np.stack([a, b, c, f], axis=1))
        tets.append(np.stack([a, b, f, e], axis=1))
        tets.append(np.stack([a, e, f, d], axis=1))
    cells = np.vstack(tets)
    return VTKMesh(points=pts, kind="tets", cells=cells, point_data=pd,
                   cell_data={"region_id": np.tile(vm.cell_data["region_id"], 3 * layers)},
                   field_data=fd, dimension=3)


def _structured_to_unstructured(vm: VTKMesh) -> VTKMesh:
    e = vm.extent
    nx, ny, nz = e[1] - e[0] + 1, e[3] - e[2] + 1, e[5] - e[4] + 1
    cells: list[list[int]] = []
    if vm.dimension == 3 and nz > 1:
        for k in range(nz - 1):
            for j in range(ny - 1):
                for i in range(nx - 1):
                    a = i + nx * (j + ny * k)
                    b = a + nx * ny
                    cells.append([a, a + 1, a + 1 + nx, a + nx, b, b + 1, b + 1 + nx, b + nx])
        kind = "hexes"
    else:
        for j in range(ny - 1):
            for i in range(nx - 1):
                a = i + nx * j
                cells.append([a, a + 1, a + 1 + nx, a + nx])
        kind = "quads"
    width = 8 if kind == "hexes" else 4
    return VTKMesh(points=vm.points, kind=kind, cells=np.asarray(cells, dtype=np.int64).reshape(-1, width),
                   extent=vm.extent, point_data=vm.point_data, cell_data=vm.cell_data,
                   field_data=vm.field_data, dimension=vm.dimension)


# ---------------------------------------------------------------------------
# Writers
# ---------------------------------------------------------------------------

def _fmt_scalar(v: float) -> str:
    if np.isnan(v):
        return "nan"
    return f"{float(v):.8e}"


def _data_array(name: str, arr: np.ndarray, indent: str) -> list[str]:
    a = np.asarray(arr)
    safe = escape(name)
    if np.issubdtype(a.dtype, np.integer):
        typ = "Int32"
        ncomp = ""
        vals = " ".join(str(int(v)) for v in a.ravel())
    else:
        typ = "Float64"
        ncomp = ' NumberOfComponents="3"' if (a.ndim == 2 and a.shape[1] == 3) else ""
        vals = " ".join(_fmt_scalar(v) for v in a.ravel())
    return [f'{indent}<DataArray type="{typ}" Name="{safe}"{ncomp} format="ascii">',
            f"{indent}  {vals}",
            f"{indent}</DataArray>"]


def _arrays_block(tag: str, arrays: Mapping[str, np.ndarray], indent: str) -> list[str]:
    out = [f"{indent}<{tag}>"]
    for name, arr in arrays.items():
        out.extend(_data_array(name, arr, indent + "  "))
    out.append(f"{indent}</{tag}>")
    return out


def write_vtk_mesh(vm: VTKMesh, path: str | Path) -> Path:
    """Write a VTKMesh to path; the extension selects .vts or .vtu."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    suffix = out.suffix.lower()
    meta = " ".join(f'{escape(k)}="{escape(str(v))}"' for k, v in vm.field_data.items() if k.isidentifier())
    pts_block = [
        "      <Points>",
        '        <DataArray type="Float64" NumberOfComponents="3" format="ascii">',
        "          " + " ".join(f"{v:.8e}" for v in vm.points.ravel()),
        "        </DataArray>",
        "      </Points>",
    ]
    if suffix == ".vts":
        if vm.kind != "structured":
            raise ValueError(".vts (StructuredGrid) requires a tensor-product mesh; use .vtu instead")
        e = vm.extent
        ext = f"{e[0]} {e[1]} {e[2]} {e[3]} {e[4]} {e[5]}"
        lines = ['<?xml version="1.0" encoding="utf-8"?>',
                 f'<VTKFile type="StructuredGrid" version="0.1" byte_order="LittleEndian" {meta}>',
                 f'  <StructuredGrid WholeExtent="{ext}">',
                 f'    <Piece Extent="{ext}">']
        lines.extend(_arrays_block("PointData", vm.point_data, "      "))
        lines.extend(_arrays_block("CellData", vm.cell_data, "      "))
        lines.extend(pts_block)
        lines += ["    </Piece>", "  </StructuredGrid>", "</VTKFile>"]
    elif suffix == ".vtu":
        if vm.kind == "structured":
            vm = _structured_to_unstructured(vm)
            return write_vtk_mesh(vm, out)
        ctype = {"triangles": VTK_TRIANGLE, "quads": VTK_QUAD, "hexes": VTK_HEXAHEDRON, "tets": VTK_TETRA}[vm.kind]
        cells = np.asarray(vm.cells, dtype=np.int64)
        offsets = np.cumsum(np.full(cells.shape[0], cells.shape[1]))
        lines = ['<?xml version="1.0" encoding="utf-8"?>',
                 f'<VTKFile type="UnstructuredGrid" version="0.1" byte_order="LittleEndian" {meta}>',
                 "  <UnstructuredGrid>",
                 f'    <Piece NumberOfPoints="{vm.points.shape[0]}" NumberOfCells="{cells.shape[0]}">']
        lines.extend(_arrays_block("PointData", vm.point_data, "      "))
        lines.extend(_arrays_block("CellData", vm.cell_data, "      "))
        lines.extend(pts_block)
        lines.append("      <Cells>")
        lines.append('        <DataArray type="Int64" Name="connectivity" format="ascii">')
        lines.append("          " + " ".join(str(int(v)) for v in cells.ravel()))
        lines.append("        </DataArray>")
        lines.append('        <DataArray type="Int64" Name="offsets" format="ascii">')
        lines.append("          " + " ".join(str(int(v)) for v in offsets))
        lines.append("        </DataArray>")
        lines.append('        <DataArray type="UInt8" Name="types" format="ascii">')
        lines.append("          " + " ".join([str(ctype)] * cells.shape[0]))
        lines.append("        </DataArray>")
        lines += ["      </Cells>", "    </Piece>", "  </UnstructuredGrid>", "</VTKFile>"]
    else:
        raise ValueError(f"Unsupported VTK extension {suffix!r}; expected .vtu or .vts")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def export_vtk(
    result: Any,
    path: str | Path,
    *,
    length_unit: str = "um",
    material: MaterialParams | None = None,
    extrude_um: float | None = None,
    extrude_layers: int = 1,
) -> Path:
    """Export a solver result (2D, 3D, unstructured 2D, or API wrappers) to .vtu or .vts.

    The file format follows the extension of path. A mapping or NPZ archive with
    x, y, (z) and field arrays is also accepted.
    """
    if isinstance(result, (str, Path, Mapping)):
        result = _result_from_fields(result)
    out = Path(path)
    fmt = "structured" if out.suffix.lower() == ".vts" else "auto"
    vm = build_vtk_mesh(result, length_unit=length_unit, material=material,
                        extrude_um=extrude_um, extrude_layers=extrude_layers, mesh_format=fmt)
    return write_vtk_mesh(vm, out)


@dataclass
class _FieldMesh:
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray | None
    cell_region: np.ndarray
    net_doping: np.ndarray
    contacts: dict = field(default_factory=dict)


@dataclass
class _FieldResult:
    mesh: _FieldMesh
    psi: np.ndarray
    n: np.ndarray
    p: np.ndarray
    biases: dict = field(default_factory=dict)


def _result_from_fields(source: Any) -> _FieldResult:
    """Build a minimal result from an NPZ archive or mapping of field arrays."""
    if isinstance(source, (str, Path)):
        with np.load(Path(source), allow_pickle=False) as npz:
            data = {k: np.asarray(npz[k]) for k in npz.files}
    else:
        data = {k: np.asarray(v) for k, v in source.items()}
    if "x" not in data or "y" not in data:
        raise ValueError("Field data must contain 'x' and 'y' coordinate arrays")
    x = np.asarray(data["x"], dtype=np.float64).ravel()
    y = np.asarray(data["y"], dtype=np.float64).ravel()
    z = np.asarray(data["z"], dtype=np.float64).ravel() if "z" in data else None
    if z is not None and z.size > 1:
        shape: tuple[int, ...] = (z.size, y.size, x.size)
    else:
        shape = (y.size, x.size)
    if "psi" not in data:
        raise ValueError("Field data must contain a 'psi' array")
    psi = np.asarray(data["psi"], dtype=np.float64)
    if psi.shape != shape:
        if psi.size == int(np.prod(shape)):
            psi = psi.reshape(shape)
        else:
            raise ValueError(f"psi shape {psi.shape} does not match mesh shape {shape}")

    def pick(name: str) -> np.ndarray:
        if name in data:
            return np.asarray(data[name], dtype=np.float64).reshape(shape)
        return np.zeros(shape)

    cshape = tuple(s - 1 for s in shape)
    if "region_id" in data and np.asarray(data["region_id"]).size == int(np.prod(cshape)):
        region = np.asarray(data["region_id"]).reshape(cshape).astype(np.int32)
    else:
        region = np.full(cshape, int(RegionType.SILICON), dtype=np.int32)
    mesh = _FieldMesh(x=x, y=y, z=z if z is not None else np.array([0.0]),
                      cell_region=region, net_doping=pick("net_doping"))
    return _FieldResult(mesh=mesh, psi=psi, n=pick("n"), p=pick("p"))


def to_vtk(self: Any, path: str | Path, **kwargs: Any) -> Path:
    """Method form: result.to_vtk('out.vtu')."""
    return export_vtk(self, path, **kwargs)


__all__ = ["VTKMesh", "REGION_NAMES", "build_vtk_mesh", "export_vtk", "write_vtk_mesh", "log_signed", "to_vtk"]
