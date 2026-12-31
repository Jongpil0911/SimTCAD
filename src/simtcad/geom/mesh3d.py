"""3D structured non-uniform tensor-product FVM (Voronoi box) mesh, regions, contacts, and doping."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence
import numpy as np

from simtcad.geom.mesh2d import (
    Contact,
    Mesh2D,
    RegionType,
    graded_1d,
    merge_grid_segments,
)


def build_axis_with_refinements(
    lo: float,
    hi: float,
    base_n: int = 10,
    refinements: Sequence[tuple[float, float, float]] | None = None,
    min_gap: float = 1e-12,
) -> np.ndarray:
    """Build a 1D coordinate axis in [lo, hi] with optional interval refinement lines.

    Each refinement tuple is (r_lo, r_hi, spacing) in the same units as lo and hi.
    If r_lo == r_hi, a fine point-refinement cluster is inserted around r_lo.
    """
    if hi <= lo:
        raise ValueError(f"Axis upper bound ({hi}) must exceed lower bound ({lo})")
    pts = [np.linspace(lo, hi, max(int(base_n), 2), dtype=np.float64)]
    if refinements:
        for r_lo, r_hi, spacing in refinements:
            if spacing <= 0.0:
                continue
            a = max(lo, min(float(r_lo), float(r_hi)))
            b = min(hi, max(float(r_lo), float(r_hi)))
            if b <= a + min_gap:
                a = max(lo, a - 2.0 * spacing)
                b = min(hi, b + 2.0 * spacing)
            n_seg = max(int(np.ceil((b - a) / spacing)) + 1, 2)
            pts.append(np.linspace(a, b, n_seg, dtype=np.float64))
    return merge_grid_segments(pts)


@dataclass
class Mesh3D:
    """3D tensor-product finite-volume (Voronoi box) mesh.

    Coordinates are in centimeters [cm].
    Node index convention (C-order of (nz, ny, nx)):
      k = (iz * ny + iy) * nx + ix
      x: left -> right (channel length direction)
      y: bottom -> top (vertical depth / gate stack direction)
      z: front -> back (device width direction)
    Cell (iz, iy, ix) lies in [x[ix], x[ix+1]] x [y[iy], y[iy+1]] x [z[iz], z[iz+1]]
    and has a single material RegionType.
    """

    x: np.ndarray  # shape (nx,) [cm]
    y: np.ndarray  # shape (ny,) [cm]
    z: np.ndarray  # shape (nz,) [cm]
    cell_region: np.ndarray  # shape (nz-1, ny-1, nx-1) of RegionType
    net_doping: np.ndarray  # shape (nz, ny, nx) [cm^-3], N_D - N_A
    total_doping: np.ndarray  # shape (nz, ny, nx) [cm^-3], N_D + N_A
    contacts: dict[str, Contact] = field(default_factory=dict)

    @property
    def nx(self) -> int:
        return int(self.x.size)

    @property
    def ny(self) -> int:
        return int(self.y.size)

    @property
    def nz(self) -> int:
        return int(self.z.size)

    @property
    def n_nodes(self) -> int:
        return self.nx * self.ny * self.nz

    @property
    def n_cells(self) -> int:
        return int(self.cell_region.size)

    @property
    def width_z(self) -> float:
        """Total z-extent [cm] of the 3D domain."""
        return float(self.z[-1] - self.z[0])

    def idx(self, ix: int, iy: int, iz: int) -> int:
        return (iz * self.ny + iy) * self.nx + ix

    def node_is_silicon(self) -> np.ndarray:
        """Boolean mask (n_nodes,) True if node touches at least one SILICON cell."""
        nz, ny, nx = self.nz, self.ny, self.nx
        mask = np.zeros((nz, ny, nx), dtype=bool)
        si = self.cell_region == RegionType.SILICON
        for oz in (0, 1):
            for oy in (0, 1):
                for ox in (0, 1):
                    mask[oz : nz - 1 + oz, oy : ny - 1 + oy, ox : nx - 1 + ox] |= si
        return mask.ravel()

    def silicon_control_volume(self) -> np.ndarray:
        """Volume [cm^3] of each node Voronoi box inside SILICON cells."""
        nz, ny, nx = self.nz, self.ny, self.nx
        dx = np.diff(self.x)
        dy = np.diff(self.y)
        dz = np.diff(self.z)
        cell_vol = dz[:, None, None] * dy[None, :, None] * dx[None, None, :]
        eighth = np.where(self.cell_region == RegionType.SILICON, 0.125 * cell_vol, 0.0)
        vol = np.zeros((nz, ny, nx), dtype=np.float64)
        for oz in (0, 1):
            for oy in (0, 1):
                for ox in (0, 1):
                    vol[oz : nz - 1 + oz, oy : ny - 1 + oy, ox : nx - 1 + ox] += eighth
        return vol.ravel()

    def total_control_volume(self) -> np.ndarray:
        """Total 3D Voronoi box volume [cm^3] (Si + Oxide) for each node."""
        nz, ny, nx = self.nz, self.ny, self.nx
        dx = np.diff(self.x)
        dy = np.diff(self.y)
        dz = np.diff(self.z)
        eighth = 0.125 * dz[:, None, None] * dy[None, :, None] * dx[None, None, :]
        vol = np.zeros((nz, ny, nx), dtype=np.float64)
        for oz in (0, 1):
            for oy in (0, 1):
                for ox in (0, 1):
                    vol[oz : nz - 1 + oz, oy : ny - 1 + oy, ox : nx - 1 + ox] += eighth
        return vol.ravel()


def extrude_mesh_2d(
    mesh2d: Mesh2D,
    width_z_cm: float | None = None,
    nz: int = 4,
    z_coords: np.ndarray | None = None,
) -> Mesh3D:
    """Extrude a 2D tensor-product mesh uniformly along z into a 3D Mesh3D."""
    if z_coords is not None:
        z = np.asarray(z_coords, dtype=np.float64)
        if z.ndim != 1 or z.size < 2 or np.any(np.diff(z) <= 0.0):
            raise ValueError("z_coords must be a strictly increasing 1D array with >= 2 points")
    else:
        w = float(mesh2d.width if width_z_cm is None else width_z_cm)
        z = np.linspace(0.0, w, max(int(nz), 2), dtype=np.float64)

    nz_n = z.size
    ny_n, nx_n = mesh2d.ny, mesh2d.nx
    cell_region = np.broadcast_to(mesh2d.cell_region[None, :, :], (nz_n - 1, ny_n - 1, nx_n - 1)).copy()
    net = np.broadcast_to(mesh2d.net_doping[None, :, :], (nz_n, ny_n, nx_n)).copy()
    tot = np.broadcast_to(mesh2d.total_doping[None, :, :], (nz_n, ny_n, nx_n)).copy()

    plane_stride = ny_n * nx_n
    contacts: dict[str, Contact] = {}
    for name, c in mesh2d.contacts.items():
        base_idx = np.asarray(c.node_indices, dtype=np.int64)
        all_idx = np.concatenate([base_idx + iz * plane_stride for iz in range(nz_n)])
        contacts[name] = Contact(
            name=c.name,
            kind=c.kind,
            node_indices=all_idx,
            workfunction_shift=c.workfunction_shift,
        )

    return Mesh3D(
        x=mesh2d.x.copy(),
        y=mesh2d.y.copy(),
        z=z,
        cell_region=cell_region,
        net_doping=net,
        total_doping=tot,
        contacts=contacts,
    )


def build_pn_diode_3d(
    length_um: float = 2.0,
    height_um: float = 0.5,
    width_um: float = 1.0,
    junction_um: float = 1.0,
    Na: float = 1.0e16,
    Nd: float = 1.0e16,
    nx_half: int = 24,
    ny: int = 4,
    nz: int = 4,
    grading: float = 2.2,
    x_refinements: Sequence[tuple[float, float, float]] | None = None,
    y_refinements: Sequence[tuple[float, float, float]] | None = None,
    z_refinements: Sequence[tuple[float, float, float]] | None = None,
) -> Mesh3D:
    """Build a 3D abrupt pn-junction diode mesh with graded refinement around the junction."""
    L = length_um * 1e-4
    H = height_um * 1e-4
    W = width_um * 1e-4
    xj = junction_um * 1e-4

    x_left = xj - graded_1d(0.0, xj, nx_half, bias=grading)[::-1]
    x_right = xj + graded_1d(0.0, L - xj, nx_half, bias=grading)
    x_segs = [x_left, x_right]
    if x_refinements:
        x_segs.append(
            build_axis_with_refinements(
                0.0, L, base_n=2,
                refinements=[(a * 1e-4, b * 1e-4, s * 1e-4) for a, b, s in x_refinements],
            )
        )
    x = merge_grid_segments(x_segs)

    y = build_axis_with_refinements(
        0.0, H, base_n=ny,
        refinements=[(a * 1e-4, b * 1e-4, s * 1e-4) for a, b, s in y_refinements] if y_refinements else None,
    )
    z = build_axis_with_refinements(
        0.0, W, base_n=nz,
        refinements=[(a * 1e-4, b * 1e-4, s * 1e-4) for a, b, s in z_refinements] if z_refinements else None,
    )

    nx_n, ny_n, nz_n = x.size, y.size, z.size
    cell_region = np.full((nz_n - 1, ny_n - 1, nx_n - 1), RegionType.SILICON, dtype=np.int32)

    _, _, X = np.meshgrid(z, y, x, indexing="ij")
    net = np.where(X < xj - 1e-12, -Na, np.where(X > xj + 1e-12, Nd, 0.5 * (Nd - Na)))
    tot = np.where(X < xj - 1e-12, Na, np.where(X > xj + 1e-12, Nd, 0.5 * (Nd + Na)))

    iz_g, iy_g = np.meshgrid(np.arange(nz_n), np.arange(ny_n), indexing="ij")
    anode_nodes = ((iz_g * ny_n + iy_g) * nx_n + 0).ravel().astype(np.int64)
    cathode_nodes = ((iz_g * ny_n + iy_g) * nx_n + (nx_n - 1)).ravel().astype(np.int64)

    contacts = {
        "anode": Contact(name="anode", kind="ohmic", node_indices=anode_nodes),
        "cathode": Contact(name="cathode", kind="ohmic", node_indices=cathode_nodes),
    }
    return Mesh3D(
        x=x,
        y=y,
        z=z,
        cell_region=cell_region,
        net_doping=net,
        total_doping=tot,
        contacts=contacts,
    )


def build_mosfet_3d(
    L_gate_um: float = 1.0,
    L_sd_um: float = 0.5,
    H_si_um: float = 0.8,
    W_um: float = 1.0,
    t_ox_nm: float = 15.0,
    xj_um: float = 0.15,
    Na_sub: float = 1.0e17,
    Nd_sd: float = 1.0e19,
    workfunction_shift: float = 0.0,
    nx_sd: int = 8,
    nx_ch: int = 16,
    ny_si_surf: int = 12,
    ny_si_bulk: int = 6,
    ny_ox: int = 3,
    nz_active: int = 6,
    W_fox_side_um: float = 0.0,
    fox_recess_um: float = 0.0,
    gate_overhang_um: float = 0.0,
    nz_fox: int = 4,
    doping_profile: str = "box",
    x_refinements: Sequence[tuple[float, float, float]] | None = None,
    y_refinements: Sequence[tuple[float, float, float]] | None = None,
    z_refinements: Sequence[tuple[float, float, float]] | None = None,
) -> Mesh3D:
    """Build a 3D planar n-MOSFET mesh (Si substrate + SiO2 gate oxide + optional lateral field oxide).

    When W_fox_side_um == 0.0, the structure is uniform along z in [0, W_um] and matches
    build_mosfet_2d extruded in z.

    When W_fox_side_um > 0.0, the active channel occupies z in [W_fox, W_fox + W_um],
    flanked on both sides by field-isolation regions [0, W_fox] and [W_fox + W_um, W_tot]
    where the p-type silicon substrate extends laterally beneath the field oxide (recessed by
    fox_recess_um) and the gate overlaps by gate_overhang_um. This captures the 3D
    narrow-width effect (lateral depletion charge sharing -> positive Vth shift as W decreases;
    Kroell & Ackermann 1976; Taur & Ning).
    """
    L_sd = L_sd_um * 1e-4
    L_g = L_gate_um * 1e-4
    L_tot = 2.0 * L_sd + L_g
    H_si = H_si_um * 1e-4
    t_ox = t_ox_nm * 1e-7
    xj = xj_um * 1e-4
    W_act = W_um * 1e-4
    W_fox = max(W_fox_side_um, 0.0) * 1e-4
    W_tot = W_act + 2.0 * W_fox
    fox_recess = max(fox_recess_um, 0.0) * 1e-4
    gate_ov = min(max(gate_overhang_um, 0.0) * 1e-4, W_fox)

    x_src = L_sd - graded_1d(0.0, L_sd, nx_sd, bias=1.5)[::-1]
    x_ch_l = graded_1d(L_sd, L_sd + 0.5 * L_g, nx_ch // 2 + 1, bias=1.6)
    x_ch_r = (L_sd + L_g) - graded_1d(0.0, 0.5 * L_g, nx_ch // 2 + 1, bias=1.6)[::-1]
    x_drn = graded_1d(L_sd + L_g, L_tot, nx_sd, bias=1.5)
    x_segs = [x_src, x_ch_l, x_ch_r, x_drn]
    if x_refinements:
        x_segs.append(
            build_axis_with_refinements(
                0.0, L_tot, base_n=2,
                refinements=[(a * 1e-4, b * 1e-4, s * 1e-4) for a, b, s in x_refinements],
            )
        )
    x = merge_grid_segments(x_segs)

    y_bulk = (H_si - xj) - graded_1d(0.0, H_si - xj, ny_si_bulk, bias=1.6)[::-1]
    y_surf = H_si - graded_1d(0.0, xj, ny_si_surf, bias=2.5)[::-1]
    y_ox = np.linspace(H_si, H_si + t_ox, max(ny_ox, 2))
    y_segs = [y_bulk, y_surf, y_ox]
    if fox_recess > 1e-12 and fox_recess < H_si - 1e-12:
        y_segs.append(np.array([H_si - fox_recess], dtype=np.float64))
    if y_refinements:
        y_segs.append(
            build_axis_with_refinements(
                0.0, H_si + t_ox, base_n=2,
                refinements=[(a * 1e-4, b * 1e-4, s * 1e-4) for a, b, s in y_refinements],
            )
        )
    y = merge_grid_segments(y_segs)

    if W_fox > 1e-12:
        z_fl = W_fox - graded_1d(0.0, W_fox, max(nz_fox, 3), bias=1.8)[::-1]
        z_al = graded_1d(W_fox, W_fox + 0.5 * W_act, max(nz_active // 2 + 1, 3), bias=1.6)
        z_ar = (W_fox + W_act) - graded_1d(0.0, 0.5 * W_act, max(nz_active // 2 + 1, 3), bias=1.6)[::-1]
        z_fr = (W_fox + W_act) + graded_1d(0.0, W_fox, max(nz_fox, 3), bias=1.8)
        z_segs = [z_fl, z_al, z_ar, z_fr]
    else:
        z_segs = [np.linspace(0.0, W_act, max(nz_active, 2), dtype=np.float64)]
    if z_refinements:
        z_segs.append(
            build_axis_with_refinements(
                0.0, W_tot, base_n=2,
                refinements=[(a * 1e-4, b * 1e-4, s * 1e-4) for a, b, s in z_refinements],
            )
        )
    z = merge_grid_segments(z_segs)

    nx_n, ny_n, nz_n = x.size, y.size, z.size
    iy_iface = int(np.argmin(np.abs(y - H_si)))

    cell_region = np.full((nz_n - 1, ny_n - 1, nx_n - 1), RegionType.SILICON, dtype=np.int32)
    cell_region[:, iy_iface:, :] = RegionType.OXIDE

    if W_fox > 1e-12 and fox_recess > 1e-12:
        z_mid = 0.5 * (z[:-1] + z[1:])
        y_mid = 0.5 * (y[:-1] + y[1:])
        outside_z = (z_mid < W_fox) | (z_mid > W_fox + W_act)
        above_recess = y_mid > (H_si - fox_recess)
        cell_region[np.ix_(outside_z, above_recess, np.ones(nx_n - 1, dtype=bool))] = RegionType.OXIDE

    Z, Y, X = np.meshgrid(z, y, x, indexing="ij")
    depth = H_si - Y
    in_active_z = (Z >= W_fox - 1e-12) & (Z <= W_fox + W_act + 1e-12)

    tmp_mesh = Mesh3D(
        x=x, y=y, z=z, cell_region=cell_region,
        net_doping=np.zeros((nz_n, ny_n, nx_n)),
        total_doping=np.zeros((nz_n, ny_n, nx_n)),
    )
    is_si_3d = tmp_mesh.node_is_silicon().reshape(nz_n, ny_n, nx_n)

    if doping_profile == "gaussian":
        sigma_y = xj / np.sqrt(np.log(max(Nd_sd / Na_sub, 10.0)))
        sigma_x = 0.7 * sigma_y
        dx_s = np.maximum(X - L_sd, 0.0)
        dx_d = np.maximum((L_sd + L_g) - X, 0.0)
        dy_pos = np.maximum(depth, 0.0)
        nd_s = Nd_sd * np.exp(-0.5 * (dx_s / sigma_x) ** 2 - 0.5 * (dy_pos / sigma_y) ** 2)
        nd_d = Nd_sd * np.exp(-0.5 * (dx_d / sigma_x) ** 2 - 0.5 * (dy_pos / sigma_y) ** 2)
        Nd = np.where(is_si_3d & in_active_z, nd_s + nd_d, 0.0)
        Na = np.where(is_si_3d, Na_sub, 0.0)
    else:
        in_src = (X <= L_sd + 1e-12) & (depth >= -1e-12) & (depth <= xj + 1e-12)
        in_drn = (X >= L_sd + L_g - 1e-12) & (depth >= -1e-12) & (depth <= xj + 1e-12)
        Nd = np.where((in_src | in_drn) & is_si_3d & in_active_z, Nd_sd, 0.0)
        Na = np.where(is_si_3d, Na_sub, 0.0)

    net = Nd - Na
    tot = Nd + Na

    src_mask = (np.abs(Y - H_si) < 1e-12) & (X <= 0.6 * L_sd + 1e-12) & in_active_z
    drn_mask = (np.abs(Y - H_si) < 1e-12) & (X >= L_tot - 0.6 * L_sd - 1e-12) & in_active_z
    in_gate_z = (Z >= W_fox - gate_ov - 1e-12) & (Z <= W_fox + W_act + gate_ov + 1e-12)
    gate_mask = (np.abs(Y - y[-1]) < 1e-12) & (X >= L_sd - 1e-12) & (X <= L_sd + L_g + 1e-12) & in_gate_z
    bulk_mask = np.abs(Y - y[0]) < 1e-12

    def mask_to_indices(m: np.ndarray) -> np.ndarray:
        izs, iys, ixs = np.where(m)
        return ((izs * ny_n + iys) * nx_n + ixs).astype(np.int64)

    contacts = {
        "source": Contact(name="source", kind="ohmic", node_indices=mask_to_indices(src_mask)),
        "drain": Contact(name="drain", kind="ohmic", node_indices=mask_to_indices(drn_mask)),
        "gate": Contact(
            name="gate",
            kind="gate",
            node_indices=mask_to_indices(gate_mask),
            workfunction_shift=workfunction_shift,
        ),
        "bulk": Contact(name="bulk", kind="ohmic", node_indices=mask_to_indices(bulk_mask)),
    }

    return Mesh3D(
        x=x,
        y=y,
        z=z,
        cell_region=cell_region,
        net_doping=net,
        total_doping=tot,
        contacts=contacts,
    )
