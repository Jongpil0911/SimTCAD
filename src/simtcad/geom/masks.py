"""Axis-aligned polygon / region masks on structured tensor-product meshes.

Clean-room geometry utilities for SimTCAD Phase 3-A (structured grid + region masks).
Polygons are rasterized by cell-centre inclusion; axis-aligned edges are snapped to
grid lines inserted at polygon vertices.

Units: centimetres [cm], consistent with simtcad.geom.mesh2d.Mesh2D.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Iterable, Sequence

import numpy as np

from simtcad.geom.mesh2d import Mesh2D

_TOL = 1e-12


@dataclass
class Polygon:
    """Simple polygon in the (x, y) plane, coordinates in cm.

    ``material`` is a free label (e.g. "SiN", "SiO2", "metal") interpreted by the caller.
    """

    name: str
    points: np.ndarray  # (nv, 2)
    material: str = ""
    meta: dict = field(default_factory=dict)

    @staticmethod
    def box(name: str, x0: float, y0: float, x1: float, y1: float, material: str = "", **meta) -> "Polygon":
        xa, xb = sorted((float(x0), float(x1)))
        ya, yb = sorted((float(y0), float(y1)))
        pts = np.array([[xa, ya], [xb, ya], [xb, yb], [xa, yb]], dtype=float)
        return Polygon(name=name, points=pts, material=material, meta=dict(meta))

    @staticmethod
    def from_points(name: str, pts: Sequence[Sequence[float]], material: str = "", **meta) -> "Polygon":
        return Polygon(name=name, points=np.asarray(pts, dtype=float).reshape(-1, 2), material=material,
                       meta=dict(meta))

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        return (
            float(self.points[:, 0].min()),
            float(self.points[:, 1].min()),
            float(self.points[:, 0].max()),
            float(self.points[:, 1].max()),
        )

    def is_axis_aligned(self) -> bool:
        p = self.points
        q = np.roll(p, -1, axis=0)
        dx = np.abs(q[:, 0] - p[:, 0])
        dy = np.abs(q[:, 1] - p[:, 1])
        return bool(np.all((dx < _TOL) | (dy < _TOL)))

    def contains(self, px: np.ndarray, py: np.ndarray) -> np.ndarray:
        """Even-odd point-in-polygon test (vectorised over px, py)."""
        px = np.asarray(px, dtype=float)
        py = np.asarray(py, dtype=float)
        inside = np.zeros(px.shape, dtype=bool)
        p = self.points
        n = p.shape[0]
        j = n - 1
        for i in range(n):
            xi, yi = p[i]
            xj, yj = p[j]
            cond = (yi > py) != (yj > py)
            dy = yj - yi
            xint = (xj - xi) * (py - yi) / (dy if abs(dy) > 1e-300 else 1e-300) + xi
            inside ^= cond & (px < xint)
            j = i
        return inside


def insert_lines(coords: np.ndarray, values: Iterable[float], min_spacing: float = 1e-11) -> np.ndarray:
    """Insert grid lines at ``values`` that lie inside [coords[0], coords[-1]]."""
    c = np.asarray(coords, dtype=float)
    add = [float(v) for v in values if c[0] - _TOL <= float(v) <= c[-1] + _TOL]
    if not add:
        return c.copy()
    allv = np.sort(np.concatenate([c, np.array(add)]))
    keep = np.ones(allv.size, dtype=bool)
    keep[1:] = np.diff(allv) > min_spacing
    return allv[keep]


def refine_near(coords: np.ndarray, positions: Sequence[float], h_min: float, h_max: float,
                growth: float = 1.35) -> np.ndarray:
    """Insert geometrically graded lines around each position (plate edges / corners)."""
    new: list[float] = []
    for p in positions:
        d = float(h_min)
        while d < h_max:
            new.extend([p - d, p + d])
            d *= growth
    return insert_lines(coords, new)


def rasterize(poly: Polygon, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Boolean cell mask (ny-1, nx-1): True where the cell centre lies inside ``poly``."""
    xc = 0.5 * (x[:-1] + x[1:])
    yc = 0.5 * (y[:-1] + y[1:])
    XC, YC = np.meshgrid(xc, yc)
    return poly.contains(XC, YC)


def _nearest_index(old: np.ndarray, new: np.ndarray) -> np.ndarray:
    idx = np.clip(np.searchsorted(old, new), 1, old.size - 1)
    left = old[idx - 1]
    right = old[idx]
    mp = np.where(np.abs(new - left) <= np.abs(right - new), idx - 1, idx)
    j = np.clip(np.searchsorted(old, new), 0, old.size - 1)
    exact = np.abs(old[j] - new) < 1e-13
    mp[exact] = j[exact]
    return mp


def regrid_mesh(mesh: Mesh2D, x_new: np.ndarray, y_new: np.ndarray) -> Mesh2D:
    """Transfer a mesh onto new tensor-product lines (which must contain all old lines).

    Cell quantities come from the old cell containing the new cell centre; nodal quantities
    use the nearest old node along each axis (exact on retained lines). Contacts, sheet
    charges and surface traps are remapped by node coordinates.
    """
    x_new = np.asarray(x_new, dtype=float)
    y_new = np.asarray(y_new, dtype=float)
    ox, oy = mesh.x, mesh.y
    onx = mesh.nx

    xc = 0.5 * (x_new[:-1] + x_new[1:])
    yc = 0.5 * (y_new[:-1] + y_new[1:])
    cx = np.clip(np.searchsorted(ox, xc, side="right") - 1, 0, ox.size - 2)
    cy = np.clip(np.searchsorted(oy, yc, side="right") - 1, 0, oy.size - 2)
    cell_region = mesh.cell_region[np.ix_(cy, cx)].copy()

    nx_map = _nearest_index(ox, x_new)
    ny_map = _nearest_index(oy, y_new)

    def nodal(a):
        if a is None:
            return None
        a2 = np.asarray(a).reshape(mesh.ny, onx)
        return a2[np.ix_(ny_map, nx_map)].copy()

    nnx = x_new.size

    def remap_nodes(nodes):
        nodes = np.asarray(nodes, dtype=np.int64)
        iy = nodes // onx
        ix = nodes % onx
        xi = np.clip(np.searchsorted(x_new, ox[ix]), 0, nnx - 1)
        yi = np.clip(np.searchsorted(y_new, oy[iy]), 0, y_new.size - 1)
        ok = (np.abs(x_new[xi] - ox[ix]) < 1e-13) & (np.abs(y_new[yi] - oy[iy]) < 1e-13)
        return (yi[ok] * nnx + xi[ok]).astype(np.int64), ok

    contacts = {}
    for name, c in mesh.contacts.items():
        new_nodes, _ = remap_nodes(c.node_indices)
        contacts[name] = replace(c, node_indices=new_nodes)

    sheets = []
    for sc in mesh.sheet_charges:
        nn, ok = remap_nodes(sc.node_indices)
        sheets.append(replace(sc, node_indices=nn, edge_lengths_cm=np.asarray(sc.edge_lengths_cm)[ok]))
    straps = []
    for st in mesh.surface_traps:
        nn, ok = remap_nodes(st.node_indices)
        straps.append(replace(st, node_indices=nn, edge_lengths_cm=np.asarray(st.edge_lengths_cm)[ok]))
    btraps = []
    for bt in mesh.bulk_traps:
        nm = None if bt.node_mask is None else (nodal(np.asarray(bt.node_mask, dtype=float)) > 0.5)
        btraps.append(replace(bt, node_mask=nm))
    ch = None
    if mesh.channel_2deg_mask is not None:
        ch = nodal(np.asarray(mesh.channel_2deg_mask, dtype=float)) > 0.5

    return Mesh2D(
        x=x_new,
        y=y_new,
        cell_region=cell_region.astype(mesh.cell_region.dtype),
        net_doping=nodal(mesh.net_doping),
        total_doping=nodal(mesh.total_doping),
        contacts=contacts,
        width=mesh.width,
        region_materials=dict(mesh.region_materials),
        Nd=nodal(mesh.Nd),
        Na=nodal(mesh.Na),
        sheet_charges=sheets,
        bulk_traps=btraps,
        surface_traps=straps,
        auto_polarization=mesh.auto_polarization,
        polarization_scale=mesh.polarization_scale,
        channel_2deg_mask=ch,
    )


def node_mask_of_cells(cell_mask: np.ndarray) -> np.ndarray:
    """Nodes (ny, nx) touching at least one True cell."""
    nyc, nxc = cell_mask.shape
    nm = np.zeros((nyc + 1, nxc + 1), dtype=bool)
    nm[:-1, :-1] |= cell_mask
    nm[:-1, 1:] |= cell_mask
    nm[1:, :-1] |= cell_mask
    nm[1:, 1:] |= cell_mask
    return nm
