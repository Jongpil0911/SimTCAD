"""2D unstructured triangular FVM mesh with Gmsh (.msh v2/v4) import and Voronoi duals.

SPDX-License-Identifier: Apache-2.0

Derived in part from DEVSIM (Copyright 2013--2026 DEVSIM LLC, Apache-2.0):
  - Gmsh physical-name / element-group mapping adapted from src/meshing/GmshLoader.cc
  - 2D Voronoi circumcenter edge-couple formula adapted from
    src/GeomModels/TriangleEdgeCouple.cc (calcTriangleEdgeCouple)
  - 2D element node-volume formula (0.25 * edge_couple * edge_length) adapted from
    src/GeomModels/TriangleNodeVolume.cc
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import warnings
import numpy as np
from scipy.spatial import Delaunay

from simtcad.geom.mesh2d import Contact, RegionType, SheetCharge
from simtcad.materials import Material, silicon_material, sio2_material


@dataclass
class Interface2D:
    """1D interface between two regions on an unstructured 2D mesh."""

    name: str
    node_indices: np.ndarray       # Unique sorted node indices on the interface
    edge_pairs: np.ndarray         # Shape (n_if_edges, 2) of endpoint node indices
    edge_lengths_cm: np.ndarray    # Dual length [cm] belonging to each node in node_indices
    region_a: int | None = None
    region_b: int | None = None


@dataclass
class UnstructuredMesh2D:
    """2D unstructured triangular finite-volume (Voronoi box) mesh.

    Coordinates are in cm. Each triangle belongs to a region ID in tri_region.
    Voronoi dual geometry (edge_u, edge_v, edge_d, edge_eps_w, edge_semi_w,
    vol_total, vol_semi) is computed via circumcenters following DEVSIM's
    TriangleEdgeCouple and TriangleNodeVolume definitions.
    """

    points: np.ndarray                              # Shape (n_nodes, 2) [cm]
    triangles: np.ndarray                           # Shape (n_tri, 3) int64
    tri_region: np.ndarray                          # Shape (n_tri,) int32
    region_materials: dict[int, Material] = field(default_factory=dict)
    region_names: dict[int, str] = field(default_factory=dict)
    contacts: dict[str, Contact] = field(default_factory=dict)
    interfaces: dict[str, Interface2D] = field(default_factory=dict)
    sheet_charges: list[SheetCharge] = field(default_factory=list)
    Nd: np.ndarray | None = None                    # Shape (n_nodes,) [cm^-3]
    Na: np.ndarray | None = None                    # Shape (n_nodes,) [cm^-3]
    signed_element_edge_couple: bool = True

    # Computed Voronoi dual arrays (populated in __post_init__)
    edge_u: np.ndarray = field(init=False)
    edge_v: np.ndarray = field(init=False)
    edge_d: np.ndarray = field(init=False)
    edge_couple: np.ndarray = field(init=False)     # Total Voronoi dual width per edge [cm]
    edge_eps_w: np.ndarray = field(init=False)      # Sum of eps_r * eps0 * w_tri per edge [F]
    edge_semi_w: np.ndarray = field(init=False)     # Semiconductor Voronoi dual width per edge [cm]
    vol_total: np.ndarray = field(init=False)       # Total Voronoi area per node [cm^2]
    vol_semi: np.ndarray = field(init=False)        # Semiconductor Voronoi area per node [cm^2]
    node_region: np.ndarray = field(init=False)     # Narrowest-Eg touching semi region, else insulator
    is_semi: np.ndarray = field(init=False)         # Boolean (n_nodes,)
    n_negative_couples: int = field(init=False, default=0)

    def __post_init__(self) -> None:
        self.points = np.asarray(self.points, dtype=np.float64)
        self.triangles = np.asarray(self.triangles, dtype=np.int64)
        self.tri_region = np.asarray(self.tri_region, dtype=np.int32)
        if self.points.ndim != 2 or self.points.shape[1] != 2:
            raise ValueError(f"points must have shape (N, 2), got {self.points.shape}")
        if self.triangles.ndim != 2 or self.triangles.shape[1] != 3:
            raise ValueError(f"triangles must have shape (M, 3), got {self.triangles.shape}")
        if not self.region_materials:
            self.region_materials = {
                int(RegionType.SILICON): silicon_material(),
                int(RegionType.OXIDE): sio2_material(),
            }
        n_nodes = self.points.shape[0]
        if self.Nd is None:
            self.Nd = np.zeros(n_nodes, dtype=np.float64)
        else:
            self.Nd = np.asarray(self.Nd, dtype=np.float64).ravel()
        if self.Na is None:
            self.Na = np.zeros(n_nodes, dtype=np.float64)
        else:
            self.Na = np.asarray(self.Na, dtype=np.float64).ravel()

        self._ensure_ccw_triangles()
        self._build_voronoi_dual()

    @property
    def n_nodes(self) -> int:
        return int(self.points.shape[0])

    @property
    def n_triangles(self) -> int:
        return int(self.triangles.shape[0])

    @property
    def x(self) -> np.ndarray:
        return self.points[:, 0]

    @property
    def y(self) -> np.ndarray:
        return self.points[:, 1]

    @property
    def net_doping(self) -> np.ndarray:
        return self.Nd - self.Na

    @property
    def total_doping(self) -> np.ndarray:
        return self.Nd + self.Na

    def _ensure_ccw_triangles(self) -> None:
        """Orient all triangles counter-clockwise and verify positive area."""
        p0 = self.points[self.triangles[:, 0]]
        p1 = self.points[self.triangles[:, 1]]
        p2 = self.points[self.triangles[:, 2]]
        area2 = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0])
        flip = area2 < 0.0
        if np.any(flip):
            self.triangles = self.triangles.copy()
            self.triangles[flip, 1], self.triangles[flip, 2] = (
                self.triangles[flip, 2].copy(),
                self.triangles[flip, 1].copy(),
            )
        if np.any(np.abs(area2) <= 1.0e-30):
            raise ValueError("Degenerate zero-area triangle detected in mesh")

    def _build_voronoi_dual(self) -> None:
        """Compute Voronoi circumcenter edge couples and node control volumes.

        Follows DEVSIM's TriangleEdgeCouple::calcTriangleEdgeCouple and
        TriangleNodeVolume::calcTriangleEdgeScalarValues:
          - For each triangle (p0, p1, p2) with circumcenter c:
            edge k is opposite vertex k, with midpoint m_k.
            v_op = m_k - p_k, v_m = m_k - c.
            w_{t,k} = +|v_m| if (v_op . v_m) >= 0 else -|v_m|.
          - Element node volume contribution to each endpoint of edge k is:
            0.25 * w_{t,k} * L_k.
        """
        n_nodes = self.n_nodes
        n_tri = self.n_triangles
        tris = self.triangles
        pts = self.points

        p0 = pts[tris[:, 0]]
        p1 = pts[tris[:, 1]]
        p2 = pts[tris[:, 2]]

        ax = p1[:, 0] - p0[:, 0]
        ay = p1[:, 1] - p0[:, 1]
        bx = p2[:, 0] - p0[:, 0]
        by = p2[:, 1] - p0[:, 1]
        d = 2.0 * (ax * by - ay * bx)
        a2 = ax * ax + ay * ay
        b2 = bx * bx + by * by
        cx = p0[:, 0] + (by * a2 - ay * b2) / d
        cy = p0[:, 1] + (ax * b2 - bx * a2) / d
        cc = np.column_stack([cx, cy])

        tri_eps = np.zeros(n_tri, dtype=np.float64)
        tri_is_semi = np.zeros(n_tri, dtype=bool)
        for rid, rmat in self.region_materials.items():
            mask = self.tri_region == rid
            tri_eps[mask] = rmat.eps
            tri_is_semi[mask] = rmat.is_semiconductor

        node_reg = np.full(n_nodes, -1, dtype=np.int32)
        node_best_eg = np.full(n_nodes, np.inf, dtype=np.float64)
        for rid, rmat in self.region_materials.items():
            mask = self.tri_region == rid
            if not np.any(mask):
                continue
            nodes_in_reg = np.unique(tris[mask].ravel())
            if rmat.is_semiconductor:
                better = rmat.Eg < node_best_eg[nodes_in_reg]
                chosen = nodes_in_reg[better]
                node_reg[chosen] = rid
                node_best_eg[chosen] = rmat.Eg
            else:
                unassigned = node_reg[nodes_in_reg] < 0
                node_reg[nodes_in_reg[unassigned]] = rid
        self.node_region = node_reg
        self.is_semi = np.isfinite(node_best_eg)

        opp_pairs = ((1, 2, 0), (2, 0, 1), (0, 1, 2))
        edge_map: dict[tuple[int, int], int] = {}
        u_list: list[int] = []
        v_list: list[int] = []
        couple_list: list[float] = []
        eps_w_list: list[float] = []
        semi_w_list: list[float] = []

        vol_total = np.zeros(n_nodes, dtype=np.float64)
        vol_semi = np.zeros(n_nodes, dtype=np.float64)

        for i_a, i_b, i_opp in opp_pairs:
            na = tris[:, i_a]
            nb = tris[:, i_b]
            nopp = tris[:, i_opp]
            pa = pts[na]
            pb = pts[nb]
            popp = pts[nopp]
            mid = 0.5 * (pa + pb)
            v_op = mid - popp
            v_m = mid - cc
            dot = v_op[:, 0] * v_m[:, 0] + v_op[:, 1] * v_m[:, 1]
            mag = np.hypot(v_m[:, 0], v_m[:, 1])
            w = np.where(dot < 0.0, -mag, mag)
            if not self.signed_element_edge_couple:
                w = np.maximum(w, 0.0)

            elen = np.hypot(pb[:, 0] - pa[:, 0], pb[:, 1] - pa[:, 1])
            evol = 0.25 * w * elen
            np.add.at(vol_total, na, evol)
            np.add.at(vol_total, nb, evol)
            evol_semi = np.where(tri_is_semi, evol, 0.0)
            np.add.at(vol_semi, na, evol_semi)
            np.add.at(vol_semi, nb, evol_semi)

            for t in range(n_tri):
                u = int(na[t])
                v = int(nb[t])
                if u > v:
                    u, v = v, u
                key = (u, v)
                idx = edge_map.get(key)
                wt = float(w[t])
                ew = float(tri_eps[t] * wt)
                sw = wt if tri_is_semi[t] else 0.0
                if idx is None:
                    edge_map[key] = len(u_list)
                    u_list.append(u)
                    v_list.append(v)
                    couple_list.append(wt)
                    eps_w_list.append(ew)
                    semi_w_list.append(sw)
                else:
                    couple_list[idx] += wt
                    eps_w_list[idx] += ew
                    semi_w_list[idx] += sw

        self.edge_u = np.asarray(u_list, dtype=np.int64)
        self.edge_v = np.asarray(v_list, dtype=np.int64)
        pu = pts[self.edge_u]
        pv = pts[self.edge_v]
        self.edge_d = np.hypot(pv[:, 0] - pu[:, 0], pv[:, 1] - pu[:, 1])
        self.edge_couple = np.asarray(couple_list, dtype=np.float64)
        self.edge_eps_w = np.asarray(eps_w_list, dtype=np.float64)
        self.edge_semi_w = np.asarray(semi_w_list, dtype=np.float64)

        neg_mask = self.edge_couple < -1.0e-15
        self.n_negative_couples = int(np.sum(neg_mask))
        if self.n_negative_couples > 0:
            warnings.warn(
                f"UnstructuredMesh2D has {self.n_negative_couples} edges with negative "
                "Voronoi edge couples (non-Delaunay triangles); clamping to 0 for stability.",
                RuntimeWarning,
                stacklevel=2,
            )
            self.edge_couple = np.maximum(self.edge_couple, 0.0)
            self.edge_eps_w = np.maximum(self.edge_eps_w, 0.0)
            self.edge_semi_w = np.maximum(self.edge_semi_w, 0.0)

        self.vol_total = np.maximum(vol_total, 0.0)
        self.vol_semi = np.maximum(vol_semi, 0.0)

    def total_area(self) -> float:
        """Exact geometric sum of all triangle areas [cm^2]."""
        p0 = self.points[self.triangles[:, 0]]
        p1 = self.points[self.triangles[:, 1]]
        p2 = self.points[self.triangles[:, 2]]
        area = 0.5 * np.abs(
            (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1])
            - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0])
        )
        return float(np.sum(area))

    def add_sheet_charge_on_interface(self, interface_name: str, sigma_cm2: float, name: str | None = None) -> SheetCharge:
        """Attach a fixed sheet charge density [cm^-2] along a named 1D interface."""
        if interface_name not in self.interfaces:
            raise KeyError(f"Unknown interface {interface_name!r}")
        iface = self.interfaces[interface_name]
        sc = SheetCharge(
            name=name or f"sigma_{interface_name}",
            sigma_cm2=float(sigma_cm2),
            node_indices=iface.node_indices.copy(),
            edge_lengths_cm=iface.edge_lengths_cm.copy(),
        )
        self.sheet_charges.append(sc)
        return sc


def _compute_interface_dual_lengths(points: np.ndarray, edge_pairs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute unique sorted node indices and dual boundary edge lengths [cm] from 1D line segments."""
    if edge_pairs.size == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
    uniq = np.unique(edge_pairs.ravel())
    idx_map = {int(n): i for i, n in enumerate(uniq)}
    lengths = np.zeros(uniq.size, dtype=np.float64)
    for a, b in edge_pairs:
        pa, pb = points[int(a)], points[int(b)]
        half_l = 0.5 * float(np.hypot(pb[0] - pa[0], pb[1] - pa[1]))
        lengths[idx_map[int(a)]] += half_l
        lengths[idx_map[int(b)]] += half_l
    return uniq, lengths


def load_gmsh_msh(
    path: str | Path,
    *,
    region_materials: dict[str, Material] | None = None,
    contact_kinds: dict[str, str] | None = None,
    contact_workfunctions: dict[str, float] | None = None,
    interface_names: set[str] | list[str] | None = None,
    coord_scale: float = 1.0,
    signed_element_edge_couple: bool = True,
) -> UnstructuredMesh2D:
    """Load a 2D Gmsh ASCII mesh (.msh v2.x or v4.1) into an UnstructuredMesh2D.

    Physical group mapping follows DEVSIM's GmshLoader convention:
      - 2D physical groups (dim=2) map to device regions (triangles).
      - 1D physical groups (dim=1) map to contacts (default kind="ohmic") or
        interfaces (when listed in interface_names).
    """
    text = Path(path).read_text(encoding="utf-8")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]

    version = 2.2
    phys_names: dict[tuple[int, int], str] = {}
    node_id_to_idx: dict[int, int] = {}
    coords: list[tuple[float, float]] = []
    lines_1d: list[tuple[int, int, int]] = []
    tris_2d: list[tuple[int, int, int, int]] = []
    entity_to_phys: dict[tuple[int, int], int] = {}

    i = 0
    n_lines = len(lines)
    while i < n_lines:
        tok = lines[i]
        if tok == "$MeshFormat":
            i += 1
            parts = lines[i].split()
            version = float(parts[0])
            if int(parts[1]) != 0:
                raise ValueError("Only ASCII Gmsh .msh files are supported")
            while lines[i] != "$EndMeshFormat":
                i += 1
        elif tok == "$PhysicalNames":
            i += 1
            n_phys = int(lines[i])
            i += 1
            for _ in range(n_phys):
                parts = lines[i].split(None, 2)
                dim = int(parts[0])
                tag = int(parts[1])
                name = parts[2].strip().strip('"')
                phys_names[(dim, tag)] = name
                i += 1
            while lines[i] != "$EndPhysicalNames":
                i += 1
        elif tok == "$Entities":
            i += 1
            counts = [int(x) for x in lines[i].split()]
            n_pts, n_curves, n_surfs, n_vols = counts[0], counts[1], counts[2], counts[3]
            i += 1
            for _ in range(n_pts):
                parts = lines[i].split()
                etag = int(parts[0])
                n_ptags = int(parts[4])
                if n_ptags > 0:
                    entity_to_phys[(0, etag)] = int(parts[5])
                i += 1
            for dim, cnt in ((1, n_curves), (2, n_surfs), (3, n_vols)):
                for _ in range(cnt):
                    parts = lines[i].split()
                    etag = int(parts[0])
                    n_ptags = int(parts[7])
                    if n_ptags > 0:
                        entity_to_phys[(dim, etag)] = int(parts[8])
                    i += 1
            while lines[i] != "$EndEntities":
                i += 1
        elif tok == "$Nodes":
            i += 1
            if version < 4.0:
                n_nodes = int(lines[i])
                i += 1
                for _ in range(n_nodes):
                    parts = lines[i].split()
                    nid = int(parts[0])
                    x = float(parts[1]) * coord_scale
                    y = float(parts[2]) * coord_scale
                    node_id_to_idx[nid] = len(coords)
                    coords.append((x, y))
                    i += 1
            else:
                header = [int(x) for x in lines[i].split()]
                n_blocks = header[0]
                i += 1
                for _ in range(n_blocks):
                    binfo = [int(x) for x in lines[i].split()]
                    n_in_block = binfo[3]
                    i += 1
                    nids = []
                    for _ in range(n_in_block):
                        nids.append(int(lines[i]))
                        i += 1
                    for nid in nids:
                        parts = lines[i].split()
                        x = float(parts[0]) * coord_scale
                        y = float(parts[1]) * coord_scale
                        node_id_to_idx[nid] = len(coords)
                        coords.append((x, y))
                        i += 1
            while lines[i] != "$EndNodes":
                i += 1
        elif tok == "$Elements":
            i += 1
            if version < 4.0:
                n_el = int(lines[i])
                i += 1
                for _ in range(n_el):
                    parts = [int(x) for x in lines[i].split()]
                    etype = parts[1]
                    ntags = parts[2]
                    ptag = parts[3] if ntags >= 1 else 0
                    conn = parts[3 + ntags :]
                    if etype == 1 and len(conn) >= 2:
                        lines_1d.append((ptag, conn[0], conn[1]))
                    elif etype == 2 and len(conn) >= 3:
                        tris_2d.append((ptag, conn[0], conn[1], conn[2]))
                    i += 1
            else:
                header = [int(x) for x in lines[i].split()]
                n_blocks = header[0]
                i += 1
                for _ in range(n_blocks):
                    binfo = [int(x) for x in lines[i].split()]
                    edim, etag, etype, n_in_block = binfo[0], binfo[1], binfo[2], binfo[3]
                    ptag = entity_to_phys.get((edim, etag), etag)
                    i += 1
                    for _ in range(n_in_block):
                        parts = [int(x) for x in lines[i].split()]
                        conn = parts[1:]
                        if etype == 1 and len(conn) >= 2:
                            lines_1d.append((ptag, conn[0], conn[1]))
                        elif etype == 2 and len(conn) >= 3:
                            tris_2d.append((ptag, conn[0], conn[1], conn[2]))
                        i += 1
            while lines[i] != "$EndElements":
                i += 1
        i += 1

    if not tris_2d:
        raise ValueError(f"No 2D triangle elements found in Gmsh file {path}")

    points = np.asarray(coords, dtype=np.float64)
    triangles = np.array(
        [[node_id_to_idx[a], node_id_to_idx[b], node_id_to_idx[c]] for _, a, b, c in tris_2d],
        dtype=np.int64,
    )
    tri_region = np.array([ptag for ptag, _, _, _ in tris_2d], dtype=np.int32)

    region_names_map: dict[int, str] = {}
    reg_mats: dict[int, Material] = {}
    user_mats = region_materials or {}
    for rid in sorted(set(int(r) for r in np.unique(tri_region))):
        rname = phys_names.get((2, rid), f"region_{rid}")
        region_names_map[rid] = rname
        if rname in user_mats:
            reg_mats[rid] = user_mats[rname]
        else:
            low = rname.lower()
            if any(k in low for k in ("ox", "sio2", "ins", "gate_dielectric")):
                reg_mats[rid] = sio2_material()
            else:
                reg_mats[rid] = silicon_material()

    iface_set = set(interface_names or ())
    ckinds = contact_kinds or {}
    cwf = contact_workfunctions or {}
    grouped_1d: dict[str, list[tuple[int, int]]] = {}
    for ptag, a, b in lines_1d:
        cname = phys_names.get((1, ptag), f"boundary_{ptag}")
        grouped_1d.setdefault(cname, []).append((node_id_to_idx[a], node_id_to_idx[b]))

    contacts: dict[str, Contact] = {}
    interfaces: dict[str, Interface2D] = {}
    for cname, segs in grouped_1d.items():
        ep = np.asarray(segs, dtype=np.int64)
        uniq, dual_l = _compute_interface_dual_lengths(points, ep)
        if cname in iface_set:
            interfaces[cname] = Interface2D(
                name=cname,
                node_indices=uniq,
                edge_pairs=ep,
                edge_lengths_cm=dual_l,
            )
        else:
            contacts[cname] = Contact(
                name=cname,
                kind=ckinds.get(cname, "ohmic"),
                node_indices=uniq,
                workfunction_shift=float(cwf.get(cname, 0.0)),
            )

    return UnstructuredMesh2D(
        points=points,
        triangles=triangles,
        tri_region=tri_region,
        region_materials=reg_mats,
        region_names=region_names_map,
        contacts=contacts,
        interfaces=interfaces,
        signed_element_edge_couple=signed_element_edge_couple,
    )


def write_gmsh_msh_v2(mesh: UnstructuredMesh2D, path: str | Path) -> Path:
    """Write an UnstructuredMesh2D to Gmsh v2.2 ASCII format (.msh)."""
    out = Path(path)
    lines: list[str] = ["$MeshFormat", "2.2 0 8", "$EndMeshFormat"]

    phys_entries: list[tuple[int, int, str]] = []
    next_tag = 1
    c_tags: dict[str, int] = {}
    c_segs: dict[str, list[tuple[int, int]]] = {}

    edge_pairs = np.column_stack([mesh.edge_u, mesh.edge_v])
    for cname, contact in mesh.contacts.items():
        cset = set(int(x) for x in contact.node_indices)
        segs = [(int(u), int(v)) for u, v in edge_pairs if int(u) in cset and int(v) in cset]
        if segs:
            c_tags[cname] = next_tag
            c_segs[cname] = segs
            phys_entries.append((1, next_tag, cname))
            next_tag += 1

    if_tags: dict[str, int] = {}
    for iname, iface in mesh.interfaces.items():
        if iface.edge_pairs.size > 0:
            if_tags[iname] = next_tag
            phys_entries.append((1, next_tag, iname))
            next_tag += 1

    r_tags: dict[int, int] = {}
    for rid in sorted(set(int(r) for r in np.unique(mesh.tri_region))):
        r_tags[rid] = next_tag
        rname = mesh.region_names.get(rid, f"region_{rid}")
        phys_entries.append((2, next_tag, rname))
        next_tag += 1

    lines.append("$PhysicalNames")
    lines.append(str(len(phys_entries)))
    for dim, tag, name in phys_entries:
        lines.append(f'{dim} {tag} "{name}"')
    lines.append("$EndPhysicalNames")

    lines.append("$Nodes")
    lines.append(str(mesh.n_nodes))
    for idx in range(mesh.n_nodes):
        lines.append(f"{idx + 1} {mesh.points[idx, 0]:.16e} {mesh.points[idx, 1]:.16e} 0")
    lines.append("$EndNodes")

    elems: list[str] = []
    eid = 1
    for cname, segs in c_segs.items():
        tag = c_tags[cname]
        for u, v in segs:
            elems.append(f"{eid} 1 2 {tag} {tag} {u + 1} {v + 1}")
            eid += 1
    for iname, iface in mesh.interfaces.items():
        if iname in if_tags:
            tag = if_tags[iname]
            for u, v in iface.edge_pairs:
                elems.append(f"{eid} 1 2 {tag} {tag} {int(u) + 1} {int(v) + 1}")
                eid += 1
    for t in range(mesh.n_triangles):
        tag = r_tags[int(mesh.tri_region[t])]
        a, b, c = mesh.triangles[t]
        elems.append(f"{eid} 2 2 {tag} {tag} {int(a) + 1} {int(b) + 1} {int(c) + 1}")
        eid += 1

    lines.append("$Elements")
    lines.append(str(len(elems)))
    lines.extend(elems)
    lines.append("$EndElements")

    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def make_unstructured_rect_mesh(
    x_coords: np.ndarray,
    y_coords: np.ndarray,
    *,
    region_fn=None,
    region_materials: dict[int, Material] | None = None,
    region_names: dict[int, str] | None = None,
    contacts: dict[str, tuple[str, np.ndarray]] | None = None,
    use_delaunay: bool = True,
) -> UnstructuredMesh2D:
    """Create a 2D unstructured triangular mesh over a rectangular point grid."""
    x_arr = np.asarray(x_coords, dtype=np.float64)
    y_arr = np.asarray(y_coords, dtype=np.float64)
    nx, ny = x_arr.size, y_arr.size
    X, Y = np.meshgrid(x_arr, y_arr)
    points = np.column_stack([X.ravel(), Y.ravel()])

    if use_delaunay:
        Lx = max(float(x_arr[-1] - x_arr[0]), 1.0e-30)
        Ly = max(float(y_arr[-1] - y_arr[0]), 1.0e-30)
        scale = max(Lx, Ly)
        pts_norm = np.column_stack([(points[:, 0] - x_arr[0]) / scale, (points[:, 1] - y_arr[0]) / scale])
        tri = Delaunay(pts_norm)
        triangles = tri.simplices.astype(np.int64)
        p0, p1, p2 = points[triangles[:, 0]], points[triangles[:, 1]], points[triangles[:, 2]]
        area2 = np.abs((p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0]))
        triangles = triangles[area2 > 1.0e-24 * Lx * Ly]
    else:
        tlist = []
        for iy in range(ny - 1):
            for ix in range(nx - 1):
                n00 = iy * nx + ix
                n10 = iy * nx + (ix + 1)
                n01 = (iy + 1) * nx + ix
                n11 = (iy + 1) * nx + (ix + 1)
                tlist.append((n00, n10, n11))
                tlist.append((n00, n11, n01))
        triangles = np.asarray(tlist, dtype=np.int64)

    centroids = points[triangles].mean(axis=1)
    if region_fn is None:
        tri_region = np.full(triangles.shape[0], int(RegionType.SILICON), dtype=np.int32)
    else:
        tri_region = np.array([int(region_fn(float(cx), float(cy))) for cx, cy in centroids], dtype=np.int32)

    contact_objs: dict[str, Contact] = {}
    if contacts:
        for cname, (kind, nidx) in contacts.items():
            contact_objs[cname] = Contact(name=cname, kind=kind, node_indices=np.asarray(nidx, dtype=np.int64))

    return UnstructuredMesh2D(
        points=points,
        triangles=triangles,
        tri_region=tri_region,
        region_materials=region_materials or {int(RegionType.SILICON): silicon_material(), int(RegionType.OXIDE): sio2_material()},
        region_names=region_names or {int(RegionType.SILICON): "silicon", int(RegionType.OXIDE): "oxide"},
        contacts=contact_objs,
    )
