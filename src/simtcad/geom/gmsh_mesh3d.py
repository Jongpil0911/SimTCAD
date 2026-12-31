"""3D unstructured tetrahedral FVM mesh with Gmsh (.msh v2/v4) import and exact P1/Voronoi edge weights.

SPDX-License-Identifier: Apache-2.0

Uses exact 3D P1 Galerkin / Voronoi-equivalent edge stiffness weights
g_ab = -V_T * (grad phi_a . grad phi_b) and lumped dual control volumes
Omega_a = sum(V_T / 4), which are identical to Voronoi box dual weights
on Delaunay and Kuhn-subdivided hexahedral meshes (Bank & Rose 1987;
Xu & Zikatanov 1999).

Gmsh CLI (GPL-2.0+) is invoked only via external subprocess when requested.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import subprocess
import numpy as np

from simtcad.constants import EPS_0
from simtcad.materials import Material, silicon_material

# 6 Kuhn (Freudenthal) tetrahedra subdividing unit cube [0,1]^3 with vertices:
# 0:(0,0,0), 1:(1,0,0), 2:(0,1,0), 3:(1,1,0), 4:(0,0,1), 5:(1,0,1), 6:(0,1,1), 7:(1,1,1)
_KUHN_TETS = (
    (0, 1, 3, 7),
    (0, 1, 5, 7),
    (0, 2, 3, 7),
    (0, 2, 6, 7),
    (0, 4, 5, 7),
    (0, 4, 6, 7),
)

_TET_LOCAL_EDGES = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))


@dataclass
class UnstructuredMesh3D:
    """3D unstructured tetrahedral finite-volume mesh (coordinates in cm)."""

    points: np.ndarray                          # (n_nodes, 3) [cm]
    tets: np.ndarray                            # (n_tets, 4) int64
    tet_region: np.ndarray                      # (n_tets,) int32
    region_materials: dict[int, Material] = field(default_factory=dict)
    region_names: dict[int, str] = field(default_factory=dict)
    contacts: dict[str, np.ndarray] = field(default_factory=dict)
    Nd: np.ndarray | None = None                # (n_nodes,) [cm^-3]
    Na: np.ndarray | None = None                # (n_nodes,) [cm^-3]

    # Computed dual geometry
    edge_u: np.ndarray = field(init=False)
    edge_v: np.ndarray = field(init=False)
    edge_d: np.ndarray = field(init=False)      # Edge length [cm]
    edge_eps_g: np.ndarray = field(init=False)  # sum eps_r * eps0 * g_ab [F]
    edge_semi_g: np.ndarray = field(init=False) # sum_{semi} g_ab [cm]
    vol_total: np.ndarray = field(init=False)   # Dual node volume [cm^3]
    vol_semi: np.ndarray = field(init=False)    # Semiconductor dual volume [cm^3]
    is_semi: np.ndarray = field(init=False)     # Boolean (n_nodes,)

    def __post_init__(self) -> None:
        self.points = np.asarray(self.points, dtype=float)
        self.tets = np.asarray(self.tets, dtype=np.int64)
        self.tet_region = np.asarray(self.tet_region, dtype=np.int32)
        n_nodes = len(self.points)
        if self.Nd is None:
            self.Nd = np.zeros(n_nodes, dtype=float)
        else:
            self.Nd = np.asarray(self.Nd, dtype=float)
        if self.Na is None:
            self.Na = np.zeros(n_nodes, dtype=float)
        else:
            self.Na = np.asarray(self.Na, dtype=float)
        if not self.region_materials:
            self.region_materials = {1: silicon_material()}
        self._build_dual_geometry()

    @property
    def n_nodes(self) -> int:
        return len(self.points)

    @property
    def n_tets(self) -> int:
        return len(self.tets)

    @property
    def net_doping(self) -> np.ndarray:
        assert self.Nd is not None and self.Na is not None
        return self.Nd - self.Na

    @property
    def total_doping(self) -> np.ndarray:
        assert self.Nd is not None and self.Na is not None
        return self.Nd + self.Na

    def _build_dual_geometry(self) -> None:
        pts = self.points
        tets = self.tets
        n_nodes = len(pts)
        n_tets = len(tets)

        # Vectorized barycentric gradients for all tetrahedra
        p0 = pts[tets[:, 0]]
        p1 = pts[tets[:, 1]]
        p2 = pts[tets[:, 2]]
        p3 = pts[tets[:, 3]]

        # M[:, :, k] has columns (p1-p0, p2-p0, p3-p0)
        M = np.stack([p1 - p0, p2 - p0, p3 - p0], axis=2)  # (n_tets, 3, 3)
        detM = np.linalg.det(M)
        vol_t = np.abs(detM) / 6.0  # (n_tets,)
        if np.any(vol_t <= 0.0):
            raise ValueError("Degenerate tetrahedron with zero volume encountered.")

        # grad phi_{1,2,3} are rows of M^{-1}, grad phi_0 = -sum(grad phi_{1,2,3})
        Minv = np.linalg.inv(M)  # (n_tets, 3, 3)
        grads = np.empty((n_tets, 4, 3), dtype=float)
        grads[:, 1:, :] = Minv
        grads[:, 0, :] = -np.sum(Minv, axis=1)

        # Material properties per tet
        eps_r_tet = np.empty(n_tets, dtype=float)
        semi_tet = np.zeros(n_tets, dtype=bool)
        for rid, mat in self.region_materials.items():
            mask = self.tet_region == rid
            eps_r_tet[mask] = float(mat.eps_rel)
            semi_tet[mask] = getattr(mat, "kind", "semiconductor") != "insulator"

        # Lumped node volumes: V_T / 4 to each of the 4 vertices
        vol_total = np.zeros(n_nodes, dtype=float)
        vol_semi = np.zeros(n_nodes, dtype=float)
        is_semi = np.zeros(n_nodes, dtype=bool)
        for a in range(4):
            np.add.at(vol_total, tets[:, a], 0.25 * vol_t)
            np.add.at(vol_semi, tets[:, a], np.where(semi_tet, 0.25 * vol_t, 0.0))
            is_semi[tets[semi_tet, a]] = True

        # Accumulate edge stiffness g_ab = -V_T * (grad_a . grad_b)
        u_list, v_list, eps_list, semi_list = [], [], [], []
        for a, b in _TET_LOCAL_EDGES:
            va = tets[:, a]
            vb = tets[:, b]
            uu = np.minimum(va, vb)
            vv = np.maximum(va, vb)
            dot = np.sum(grads[:, a, :] * grads[:, b, :], axis=1)
            g_ab = -vol_t * dot
            u_list.append(uu)
            v_list.append(vv)
            eps_list.append(eps_r_tet * EPS_0 * g_ab)
            semi_list.append(np.where(semi_tet, g_ab, 0.0))

        all_u = np.concatenate(u_list)
        all_v = np.concatenate(v_list)
        all_eps = np.concatenate(eps_list)
        all_semi = np.concatenate(semi_list)

        # Group by unique undirected edge key
        keys = all_u.astype(np.int64) * np.int64(n_nodes) + all_v.astype(np.int64)
        uniq_keys, inv = np.unique(keys, return_inverse=True)
        n_edges = len(uniq_keys)

        edge_u = (uniq_keys // np.int64(n_nodes)).astype(np.int64)
        edge_v = (uniq_keys % np.int64(n_nodes)).astype(np.int64)
        edge_eps_g = np.zeros(n_edges, dtype=float)
        edge_semi_g = np.zeros(n_edges, dtype=float)
        np.add.at(edge_eps_g, inv, all_eps)
        np.add.at(edge_semi_g, inv, all_semi)

        # Drop zero-weight diagonal edges from Kuhn subdivision cleanly (keep positive or nonzero)
        keep = (np.abs(edge_eps_g) > 1e-30) | (np.abs(edge_semi_g) > 1e-30)
        self.edge_u = edge_u[keep]
        self.edge_v = edge_v[keep]
        self.edge_eps_g = edge_eps_g[keep]
        self.edge_semi_g = edge_semi_g[keep]
        self.edge_d = np.linalg.norm(pts[self.edge_v] - pts[self.edge_u], axis=1)
        self.vol_total = vol_total
        self.vol_semi = vol_semi
        self.is_semi = is_semi


def build_box_tet_mesh_3d(
    x_cm: np.ndarray,
    y_cm: np.ndarray,
    z_cm: np.ndarray,
    material: Material | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a 3D Kuhn (6-tetrahedra-per-brick) tetrahedral mesh from 1D coordinate arrays."""
    x = np.asarray(x_cm, dtype=float)
    y = np.asarray(y_cm, dtype=float)
    z = np.asarray(z_cm, dtype=float)
    nx, ny, nz = len(x), len(y), len(z)
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    points = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])

    def idx(i: int, j: int, k: int) -> int:
        return (i * ny + j) * nz + k

    tets: list[tuple[int, int, int, int]] = []
    for i in range(nx - 1):
        for j in range(ny - 1):
            for k in range(nz - 1):
                c = (
                    idx(i, j, k),
                    idx(i + 1, j, k),
                    idx(i, j + 1, k),
                    idx(i + 1, j + 1, k),
                    idx(i, j, k + 1),
                    idx(i + 1, j, k + 1),
                    idx(i, j + 1, k + 1),
                    idx(i + 1, j + 1, k + 1),
                )
                for a, b, d, e in _KUHN_TETS:
                    tets.append((c[a], c[b], c[d], c[e]))
    return points, np.array(tets, dtype=np.int64)


def build_pn_diode_tet_3d(
    length_um: float = 2.0,
    width_y_um: float = 0.5,
    width_z_um: float = 0.5,
    Na: float = 1.0e16,
    Nd: float = 1.0e16,
    nx: int = 33,
    ny: int = 3,
    nz: int = 3,
) -> UnstructuredMesh3D:
    """Build a 3D tetrahedral Silicon PN junction diode mesh."""
    x_cm = np.linspace(0.0, length_um * 1e-4, nx)
    y_cm = np.linspace(0.0, width_y_um * 1e-4, ny)
    z_cm = np.linspace(0.0, width_z_um * 1e-4, nz)
    pts, tets = build_box_tet_mesh_3d(x_cm, y_cm, z_cm)

    xj = 0.5 * length_um * 1e-4
    Nd_arr = np.where(pts[:, 0] > xj, Nd, 0.0)
    Na_arr = np.where(pts[:, 0] < xj, Na, 0.0)
    # Junction plane nodes get zero net doping (symmetric)
    anode_nodes = np.flatnonzero(np.isclose(pts[:, 0], 0.0))
    cathode_nodes = np.flatnonzero(np.isclose(pts[:, 0], length_um * 1e-4))

    return UnstructuredMesh3D(
        points=pts,
        tets=tets,
        tet_region=np.ones(len(tets), dtype=np.int32),
        region_materials={1: silicon_material()},
        region_names={1: "Silicon"},
        contacts={"anode": anode_nodes, "cathode": cathode_nodes},
        Nd=Nd_arr,
        Na=Na_arr,
    )


def write_gmsh_msh_v2_3d(path: str | Path, mesh: UnstructuredMesh3D, scale_to_cm: float = 1.0) -> Path:
    """Write an UnstructuredMesh3D to a standard ASCII Gmsh .msh v2.2 file."""
    p = Path(path)
    lines: list[str] = [
        "$MeshFormat",
        "2.2 0 8",
        "$EndMeshFormat",
        "$PhysicalNames",
    ]
    phys_entries: list[tuple[int, int, str]] = []
    # 3D volume regions
    for rid, rname in sorted(mesh.region_names.items()):
        phys_entries.append((3, int(rid), rname))
    next_id = max((rid for rid in mesh.region_names), default=1) + 10
    contact_phys_id: dict[str, int] = {}
    for cname in sorted(mesh.contacts):
        contact_phys_id[cname] = next_id
        phys_entries.append((2, next_id, cname))
        next_id += 1
    lines.append(str(len(phys_entries)))
    for dim, pid, name in phys_entries:
        lines.append(f'{dim} {pid} "{name}"')
    lines.append("$EndPhysicalNames")

    # Nodes (1-based)
    lines.append("$Nodes")
    lines.append(str(mesh.n_nodes))
    pts = mesh.points / scale_to_cm
    for i, (x, y, z) in enumerate(pts, start=1):
        lines.append(f"{i} {x:.12g} {y:.12g} {z:.12g}")
    lines.append("$EndNodes")

    # Elements: type 4 = 4-node tetrahedron, type 15 = 1-node point for contacts
    elem_lines: list[str] = []
    eid = 1
    for cname, nodes in sorted(mesh.contacts.items()):
        pid = contact_phys_id[cname]
        for nid in nodes:
            elem_lines.append(f"{eid} 15 2 {pid} {pid} {int(nid) + 1}")
            eid += 1
    for t_idx, (n0, n1, n2, n3) in enumerate(mesh.tets):
        rid = int(mesh.tet_region[t_idx])
        elem_lines.append(f"{eid} 4 2 {rid} {rid} {n0 + 1} {n1 + 1} {n2 + 1} {n3 + 1}")
        eid += 1

    lines.append("$Elements")
    lines.append(str(len(elem_lines)))
    lines.extend(elem_lines)
    lines.append("$EndElements")
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def load_gmsh_msh_3d(
    path: str | Path,
    scale_to_cm: float = 1.0,
    region_materials: dict[int, Material] | None = None,
) -> UnstructuredMesh3D:
    """Load an ASCII Gmsh .msh v2.2 or v4.1 3D tetrahedral mesh."""
    p = Path(path)
    lines = p.read_text(encoding="utf-8").splitlines()
    i, n = 0, len(lines)

    fmt_ver = 2.2
    phys_names: dict[int, tuple[int, str]] = {}
    node_id_to_idx: dict[int, int] = {}
    coords: list[tuple[float, float, float]] = []
    tets: list[tuple[int, int, int, int]] = []
    tet_regs: list[int] = []
    contact_node_sets: dict[int, set[int]] = {}

    while i < n:
        ln = lines[i].strip()
        if ln == "$MeshFormat":
            i += 1
            fmt_ver = float(lines[i].strip().split()[0])
            while i < n and lines[i].strip() != "$EndMeshFormat":
                i += 1
        elif ln == "$PhysicalNames":
            i += 1
            cnt = int(lines[i].strip())
            for _ in range(cnt):
                i += 1
                parts = lines[i].strip().split(None, 2)
                phys_names[int(parts[1])] = (int(parts[0]), parts[2].strip('"'))
            while i < n and lines[i].strip() != "$EndPhysicalNames":
                i += 1
        elif ln == "$Nodes":
            i += 1
            if fmt_ver < 4.0:
                cnt = int(lines[i].strip())
                for _ in range(cnt):
                    i += 1
                    parts = lines[i].strip().split()
                    nid = int(parts[0])
                    node_id_to_idx[nid] = len(coords)
                    coords.append((float(parts[1]) * scale_to_cm, float(parts[2]) * scale_to_cm, float(parts[3]) * scale_to_cm))
            else:
                header = lines[i].strip().split()
                n_blocks = int(header[0])
                for _ in range(n_blocks):
                    i += 1
                    bh = lines[i].strip().split()
                    n_in_blk = int(bh[3])
                    ids = []
                    for _ in range(n_in_blk):
                        i += 1
                        ids.append(int(lines[i].strip()))
                    for nid in ids:
                        i += 1
                        parts = lines[i].strip().split()
                        node_id_to_idx[nid] = len(coords)
                        coords.append((float(parts[0]) * scale_to_cm, float(parts[1]) * scale_to_cm, float(parts[2]) * scale_to_cm))
            while i < n and lines[i].strip() != "$EndNodes":
                i += 1
        elif ln == "$Elements":
            i += 1
            if fmt_ver < 4.0:
                cnt = int(lines[i].strip())
                for _ in range(cnt):
                    i += 1
                    parts = lines[i].strip().split()
                    etype = int(parts[1])
                    ntags = int(parts[2])
                    phys_id = int(parts[3]) if ntags >= 1 else 1
                    node_ids = [node_id_to_idx[int(t)] for t in parts[3 + ntags:]]
                    if etype == 4 and len(node_ids) == 4:
                        tets.append((node_ids[0], node_ids[1], node_ids[2], node_ids[3]))
                        tet_regs.append(phys_id)
                    elif etype in (2, 15) and phys_id in phys_names and phys_names[phys_id][0] < 3:
                        contact_node_sets.setdefault(phys_id, set()).update(node_ids)
            else:
                header = lines[i].strip().split()
                n_blocks = int(header[0])
                for _ in range(n_blocks):
                    i += 1
                    bh = lines[i].strip().split()
                    edim, etag, etype, n_in_blk = int(bh[0]), int(bh[1]), int(bh[2]), int(bh[3])
                    for _ in range(n_in_blk):
                        i += 1
                        parts = lines[i].strip().split()
                        node_ids = [node_id_to_idx[int(t)] for t in parts[1:]]
                        if etype == 4 and len(node_ids) == 4:
                            tets.append((node_ids[0], node_ids[1], node_ids[2], node_ids[3]))
                            tet_regs.append(etag)
                        elif etype in (2, 15) and edim < 3:
                            contact_node_sets.setdefault(etag, set()).update(node_ids)
            while i < n and lines[i].strip() != "$EndElements":
                i += 1
        i += 1

    if not tets:
        raise ValueError(f"No 3D tetrahedral elements (Gmsh type 4) found in {p}")

    reg_names = {pid: name for pid, (dim, name) in phys_names.items() if dim == 3}
    contacts: dict[str, np.ndarray] = {}
    for pid, nset in contact_node_sets.items():
        cname = phys_names[pid][1] if pid in phys_names else f"contact_{pid}"
        contacts[cname] = np.array(sorted(nset), dtype=np.int64)

    uniq_regs = sorted(set(tet_regs))
    rmats = dict(region_materials) if region_materials else {r: silicon_material() for r in uniq_regs}
    return UnstructuredMesh3D(
        points=np.array(coords, dtype=float),
        tets=np.array(tets, dtype=np.int64),
        tet_region=np.array(tet_regs, dtype=np.int32),
        region_materials=rmats,
        region_names=reg_names or {r: f"region_{r}" for r in uniq_regs},
        contacts=contacts,
    )


def run_gmsh_cli_3d(geo_path: str | Path, msh_path: str | Path, executable: str = "gmsh", timeout_s: float = 120.0) -> Path:
    """Invoke external Gmsh CLI (GPL-2.0+) strictly via subprocess to generate a 3D .msh file."""
    proc = subprocess.run(
        [executable, "-3", str(geo_path), "-format", "msh2", "-o", str(msh_path)],
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Gmsh CLI failed (code {proc.returncode}): {proc.stderr or proc.stdout}")
    return Path(msh_path)
