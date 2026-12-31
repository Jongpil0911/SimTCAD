"""Compatible output exporters: CSV, plain-text DF-ISE curve (.plt), and VTK/VTU fields.

All writers are pure Python + NumPy with zero external dependencies so outputs
work out of the box with ParaView, VisIt, PyVista, Python/Octave scripts, and
typical TCAD post-processing pipelines.
"""

from __future__ import annotations

import csv
from pathlib import Path
import re
from typing import Any, Mapping
from xml.sax.saxutils import escape

import numpy as np


def export_csv(path: str | Path, columns: Mapping[str, Any]) -> Path:
    """Write a dictionary of 1D numeric columns to a standard CSV file."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    names = list(columns.keys())
    arrays = [np.asarray(columns[k], dtype=np.float64).ravel() for k in names]
    n = min((len(a) for a in arrays), default=0)
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(names)
        for i in range(n):
            writer.writerow([f"{float(a[i]):.8e}" for a in arrays])
    return out


def export_plt(path: str | Path, datasets: Mapping[str, Any]) -> Path:
    """Write 1D curve datasets in plain-text DF-ISE .plt format."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    names = list(datasets.keys())
    arrays = [np.asarray(datasets[k], dtype=np.float64).ravel() for k in names]
    n = min((len(a) for a in arrays), default=0)
    header_names = " ".join(f'"{nm}"' for nm in names)
    lines = [
        "DF-ISE text",
        "",
        "Info {",
        f"  datasets = [ {header_names} ]",
        "}",
        "",
        "Data {",
    ]
    for i in range(n):
        lines.append(" ".join(f"{float(a[i]):.8e}" for a in arrays))
    lines.append("}")
    lines.append("")
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def read_plt(path: str | Path) -> dict[str, np.ndarray]:
    """Read a plain-text DF-ISE .plt curve file into a dict of NumPy arrays."""
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    m_info = re.search(r"datasets\s*=\s*\[([^\]]*)\]", text, re.S)
    if not m_info:
        raise ValueError(f"Could not find datasets list in {path}")
    names = re.findall(r'"([^"]+)"', m_info.group(1))
    m_data = re.search(r"Data\s*\{([^}]*)\}", text, re.S)
    if not m_data:
        raise ValueError(f"Could not find Data block in {path}")
    vals = [float(tok) for tok in m_data.group(1).split()]
    ncols = len(names)
    if ncols == 0:
        return {}
    nrows = len(vals) // ncols
    arr = np.asarray(vals[: nrows * ncols], dtype=np.float64).reshape(nrows, ncols)
    return {names[j]: arr[:, j] for j in range(ncols)}


def export_iv_plt_from_csv(
    csv_path: str | Path,
    plt_path: str | Path,
    fixed_biases: Mapping[str, float] | None = None,
) -> Path:
    """Convert an SimTCAD IV/BV/transient CSV into a plain-text .plt curve file."""
    src = Path(csv_path)
    with src.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    if not rows:
        raise ValueError(f"Empty CSV file: {csv_path}")
    headers = rows[0]
    data_rows = rows[1:]
    cols: dict[str, list[float]] = {h: [] for h in headers}
    for row in data_rows:
        if len(row) < len(headers):
            continue
        for h, cell in zip(headers, row):
            try:
                cols[h].append(float(cell))
            except ValueError:
                cols[h].append(float("nan"))

    datasets: dict[str, np.ndarray] = {}
    swept_terminals: set[str] = set()
    n_pts = len(next(iter(cols.values()), []))
    for h, vals in cols.items():
        arr = np.asarray(vals, dtype=np.float64)
        if h.startswith("V_"):
            term = h[2:]
            swept_terminals.add(term)
            datasets[f"{term} OuterVoltage"] = arr
        elif h.startswith("I_"):
            term = h[2:]
            datasets[f"{term} TotalCurrent"] = arr
        elif h.lower() in ("t", "time", "time_s"):
            datasets["time"] = arr
        else:
            datasets[h] = arr

    if fixed_biases and n_pts > 0:
        for term, val in fixed_biases.items():
            if term not in swept_terminals and f"{term} OuterVoltage" not in datasets:
                datasets[f"{term} OuterVoltage"] = np.full(n_pts, float(val), dtype=np.float64)

    return export_plt(plt_path, datasets)


def _load_field_dict(source: str | Path | Mapping[str, Any]) -> dict[str, np.ndarray]:
    if isinstance(source, (str, Path)):
        with np.load(Path(source), allow_pickle=False) as npz:
            return {k: np.asarray(npz[k]) for k in npz.files}
    return {k: np.asarray(v) for k, v in source.items()}


def export_vtk(path: str | Path, fields: str | Path | Mapping[str, Any]) -> Path:
    """Export 2D or 3D rectilinear device fields to VTK XML UnstructuredGrid (.vtu) or legacy .vtk."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    data = _load_field_dict(fields)
    if "x" not in data or "y" not in data:
        raise ValueError("Field data must contain 'x' and 'y' coordinate arrays")

    x = np.asarray(data["x"], dtype=np.float64).ravel()
    y = np.asarray(data["y"], dtype=np.float64).ravel()
    z = np.asarray(data["z"], dtype=np.float64).ravel() if "z" in data else np.array([0.0], dtype=np.float64)
    nx, ny, nz = len(x), len(y), len(z)
    is_3d = "z" in data and nz > 1

    n_points = nx * ny * nz
    point_arrays: dict[str, np.ndarray] = {}
    for k, arr in data.items():
        if k in ("x", "y", "z"):
            continue
        a = np.asarray(arr, dtype=np.float64)
        if is_3d:
            if a.shape == (nz, ny, nx):
                point_arrays[k] = a.ravel()
            elif a.shape == (nx, ny, nz):
                point_arrays[k] = np.transpose(a, (2, 1, 0)).ravel()
            elif a.shape == (ny, nx, nz):
                point_arrays[k] = np.transpose(a, (2, 0, 1)).ravel()
            elif a.ndim == 1 and a.size == n_points:
                point_arrays[k] = a
        else:
            if a.shape == (ny, nx):
                point_arrays[k] = a.ravel()
            elif a.shape == (nx, ny):
                point_arrays[k] = a.T.ravel()
            elif a.ndim == 1 and a.size == n_points:
                point_arrays[k] = a

    if out.suffix.lower() == ".vtk":
        return _write_legacy_vtk(out, x, y, z, point_arrays)
    return _write_vtu_xml(out, x, y, z, is_3d, point_arrays)


def _write_legacy_vtk(
    out: Path,
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    point_arrays: dict[str, np.ndarray],
) -> Path:
    nx, ny, nz = len(x), len(y), len(z)
    lines = [
        "# vtk DataFile Version 3.0",
        "SimTCAD field export",
        "ASCII",
        "DATASET RECTILINEAR_GRID",
        f"DIMENSIONS {nx} {ny} {nz}",
        f"X_COORDINATES {nx} double",
        " ".join(f"{v:.8e}" for v in x),
        f"Y_COORDINATES {ny} double",
        " ".join(f"{v:.8e}" for v in y),
        f"Z_COORDINATES {nz} double",
        " ".join(f"{v:.8e}" for v in z),
        f"POINT_DATA {nx * ny * nz}",
    ]
    for name, flat in point_arrays.items():
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", name)
        lines.append(f"SCALARS {safe} double 1")
        lines.append("LOOKUP_TABLE default")
        lines.append(" ".join(f"{float(v):.8e}" for v in flat))
    lines.append("")
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def _write_vtu_xml(
    out: Path,
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    is_3d: bool,
    point_arrays: dict[str, np.ndarray],
) -> Path:
    nx, ny, nz = len(x), len(y), len(z)
    n_points = nx * ny * nz

    pts: list[str] = []
    for k in range(nz):
        zk = z[k]
        for j in range(ny):
            yj = y[j]
            for i in range(nx):
                pts.append(f"{x[i]:.8e} {yj:.8e} {zk:.8e}")

    conn: list[str] = []
    offsets: list[str] = []
    types: list[str] = []
    if is_3d:
        n_cells = (nx - 1) * (ny - 1) * (nz - 1)
        off = 0
        for k in range(nz - 1):
            for j in range(ny - 1):
                for i in range(nx - 1):
                    p000 = i + nx * (j + ny * k)
                    p100 = (i + 1) + nx * (j + ny * k)
                    p110 = (i + 1) + nx * ((j + 1) + ny * k)
                    p010 = i + nx * ((j + 1) + ny * k)
                    p001 = i + nx * (j + ny * (k + 1))
                    p101 = (i + 1) + nx * (j + ny * (k + 1))
                    p111 = (i + 1) + nx * ((j + 1) + ny * (k + 1))
                    p011 = i + nx * ((j + 1) + ny * (k + 1))
                    conn.append(f"{p000} {p100} {p110} {p010} {p001} {p101} {p111} {p011}")
                    off += 8
                    offsets.append(str(off))
                    types.append("12")
    else:
        n_cells = (nx - 1) * (ny - 1)
        off = 0
        for j in range(ny - 1):
            for i in range(nx - 1):
                p00 = i + nx * j
                p10 = (i + 1) + nx * j
                p11 = (i + 1) + nx * (j + 1)
                p01 = i + nx * (j + 1)
                conn.append(f"{p00} {p10} {p11} {p01}")
                off += 4
                offsets.append(str(off))
                types.append("9")

    xml_lines = [
        '<?xml version="1.0" encoding="utf-8"?>',
        '<VTKFile type="UnstructuredGrid" version="0.1" byte_order="LittleEndian">',
        "  <UnstructuredGrid>",
        f'    <Piece NumberOfPoints="{n_points}" NumberOfCells="{n_cells}">',
        "      <PointData>",
    ]
    for name, flat in point_arrays.items():
        safe = escape(name)
        vals = " ".join(f"{float(v):.8e}" for v in flat)
        xml_lines.append(f'        <DataArray type="Float64" Name="{safe}" format="ascii">')
        xml_lines.append(f"          {vals}")
        xml_lines.append("        </DataArray>")
    xml_lines.extend([
        "      </PointData>",
        "      <Points>",
        '        <DataArray type="Float64" NumberOfComponents="3" format="ascii">',
        "          " + " ".join(pts),
        "        </DataArray>",
        "      </Points>",
        "      <Cells>",
        '        <DataArray type="Int32" Name="connectivity" format="ascii">',
        "          " + " ".join(conn),
        "        </DataArray>",
        '        <DataArray type="Int32" Name="offsets" format="ascii">',
        "          " + " ".join(offsets),
        "        </DataArray>",
        '        <DataArray type="UInt8" Name="types" format="ascii">',
        "          " + " ".join(types),
        "        </DataArray>",
        "      </Cells>",
        "    </Piece>",
        "  </UnstructuredGrid>",
        "</VTKFile>",
        "",
    ])
    out.write_text("\n".join(xml_lines), encoding="utf-8")
    return out
