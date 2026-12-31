"""3D structured mesh builders for Tri-Gate FinFET and Gate-All-Around (GAA) nanowire/nanosheet devices.

Coordinate convention (matching Mesh3D, all coordinates in cm):
  x : channel length direction  [0, 2*L_sd + L_gate]
  y : vertical height direction [0, H_tot]
  z : lateral width direction   [0, W_tot]

Also provides 2D (z, y) cross-section builders for quantum confinement studies
(2D Schrödinger–Poisson and 2D Density-Gradient).
"""

from __future__ import annotations

import numpy as np

from simtcad.geom.mesh2d import Contact, Mesh2D, RegionType, graded_1d, merge_grid_segments
from simtcad.geom.mesh3d import Mesh3D


def _symmetric_graded(lo: float, hi: float, n_pts: int, bias: float = 1.4) -> np.ndarray:
    """Create a symmetric 1D grid in [lo, hi] refined near both ends lo and hi."""
    n_pts = max(int(n_pts), 3)
    mid = 0.5 * (lo + hi)
    half_n = max(n_pts // 2 + 1, 2)
    left = graded_1d(lo, mid, half_n, bias=bias)
    right = hi - graded_1d(0.0, hi - mid, half_n, bias=bias)[::-1]
    return merge_grid_segments([left, right])


def build_finfet_3d(
    L_gate_nm: float = 30.0,
    W_fin_nm: float = 10.0,
    H_fin_nm: float = 20.0,
    t_ox_nm: float = 1.5,
    L_sd_nm: float = 15.0,
    t_box_nm: float = 10.0,
    Na_ch: float = 1.0e15,
    Nd_sd: float = 1.0e20,
    workfunction_shift: float = 0.0,
    nx_sd: int = 6,
    nx_ch: int = 14,
    ny_box: int = 3,
    ny_fin: int = 9,
    ny_ox: int = 3,
    nz_ox: int = 3,
    nz_fin: int = 7,
    grading_x: float = 1.4,
    grading_fin: float = 1.3,
) -> Mesh3D:
    """Build a 3D SOI Tri-Gate n-FinFET mesh on a structured tensor-product grid.

    The silicon fin occupies:
      x in [0, 2*L_sd + L_gate]
      y in [t_box, t_box + H_fin]
      z in [t_ox, t_ox + W_fin]

    Gate oxide (EOT = t_ox_nm, eps_ox = 3.9 eps_0) wraps the left, right, and top
    surfaces of the fin; buried oxide (t_box_nm) lies beneath y = t_box.
    The gate electrode wraps the top and both sidewalls over x in [L_sd, L_sd + L_gate].
    """
    L_g = L_gate_nm * 1e-7
    L_sd = L_sd_nm * 1e-7
    L_tot = 2.0 * L_sd + L_g
    W_fin = W_fin_nm * 1e-7
    H_fin = H_fin_nm * 1e-7
    t_ox = t_ox_nm * 1e-7
    t_box = t_box_nm * 1e-7

    # X axis (channel length): refined near S/D-channel junctions
    x_src = L_sd - graded_1d(0.0, L_sd, max(nx_sd, 3), bias=grading_x)[::-1]
    x_ch = _symmetric_graded(L_sd, L_sd + L_g, max(nx_ch, 5), bias=grading_x)
    x_drn = graded_1d(L_sd + L_g, L_tot, max(nx_sd, 3), bias=grading_x)
    x = merge_grid_segments([x_src, x_ch, x_drn])

    # Y axis (vertical): BOX + fin (refined near top interface) + top oxide
    y_box = np.linspace(0.0, t_box, max(ny_box, 2))
    y_fin = _symmetric_graded(t_box, t_box + H_fin, max(ny_fin, 5), bias=grading_fin)
    y_ox = np.linspace(t_box + H_fin, t_box + H_fin + t_ox, max(ny_ox, 2))
    y = merge_grid_segments([y_box, y_fin, y_ox])

    # Z axis (width): left oxide + fin (refined near both sidewalls) + right oxide
    z_ox_l = np.linspace(0.0, t_ox, max(nz_ox, 2))
    z_fin = _symmetric_graded(t_ox, t_ox + W_fin, max(nz_fin, 5), bias=grading_fin)
    z_ox_r = np.linspace(t_ox + W_fin, W_fin + 2.0 * t_ox, max(nz_ox, 2))
    z = merge_grid_segments([z_ox_l, z_fin, z_ox_r])

    nx_n, ny_n, nz_n = x.size, y.size, z.size
    xc = 0.5 * (x[:-1] + x[1:])
    yc = 0.5 * (y[:-1] + y[1:])
    zc = 0.5 * (z[:-1] + z[1:])
    Zc, Yc, _ = np.meshgrid(zc, yc, xc, indexing="ij")

    in_fin_cell = (
        (Yc > t_box) & (Yc < t_box + H_fin) & (Zc > t_ox) & (Zc < t_ox + W_fin)
    )
    cell_region = np.where(in_fin_cell, RegionType.SILICON, RegionType.OXIDE).astype(np.int32)

    Z, Y, X = np.meshgrid(z, y, x, indexing="ij")
    tol_x = 1e-12
    tol_yz = 1e-12
    in_fin_node = (
        (Y >= t_box - tol_yz)
        & (Y <= t_box + H_fin + tol_yz)
        & (Z >= t_ox - tol_yz)
        & (Z <= t_ox + W_fin + tol_yz)
    )
    in_sd = (X < L_sd - tol_x) | (X > L_sd + L_g + tol_x)
    on_junc = (np.abs(X - L_sd) <= tol_x) | (np.abs(X - (L_sd + L_g)) <= tol_x)

    net = np.zeros((nz_n, ny_n, nx_n), dtype=np.float64)
    tot = np.zeros((nz_n, ny_n, nx_n), dtype=np.float64)
    net[in_fin_node & (~in_sd) & (~on_junc)] = -Na_ch
    tot[in_fin_node & (~in_sd) & (~on_junc)] = Na_ch
    net[in_fin_node & in_sd] = Nd_sd
    tot[in_fin_node & in_sd] = Nd_sd
    net[in_fin_node & on_junc] = 0.5 * (Nd_sd - Na_ch)
    tot[in_fin_node & on_junc] = 0.5 * (Nd_sd + Na_ch)

    # Contacts
    # Source (x == 0, silicon fin nodes only) and Drain (x == L_tot, silicon fin nodes only)
    src_mask = np.zeros((nz_n, ny_n, nx_n), dtype=bool)
    src_mask[:, :, 0] = in_fin_node[:, :, 0]
    drn_mask = np.zeros((nz_n, ny_n, nx_n), dtype=bool)
    drn_mask[:, :, nx_n - 1] = in_fin_node[:, :, nx_n - 1]

    # Tri-gate contact: over x in [L_sd, L_sd + L_g], top oxide face + left/right sidewall faces (y >= t_box)
    gate_x = (X >= L_sd - tol_x) & (X <= L_sd + L_g + tol_x)
    gate_top = np.zeros((nz_n, ny_n, nx_n), dtype=bool)
    gate_top[:, ny_n - 1, :] = True
    gate_sides = np.zeros((nz_n, ny_n, nx_n), dtype=bool)
    y_above_box = Y >= t_box - tol_yz
    gate_sides[0, :, :] = y_above_box[0, :, :]
    gate_sides[nz_n - 1, :, :] = y_above_box[nz_n - 1, :, :]
    gate_mask = gate_x & (gate_top | gate_sides)

    contacts = {
        "source": Contact(name="source", kind="ohmic", node_indices=np.where(src_mask.ravel())[0].astype(np.int64)),
        "drain": Contact(name="drain", kind="ohmic", node_indices=np.where(drn_mask.ravel())[0].astype(np.int64)),
        "gate": Contact(
            name="gate",
            kind="gate",
            node_indices=np.where(gate_mask.ravel())[0].astype(np.int64),
            workfunction_shift=float(workfunction_shift),
        ),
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


def build_gaa_3d(
    L_gate_nm: float = 25.0,
    W_ch_nm: float = 10.0,
    H_ch_nm: float | None = None,
    t_ox_nm: float = 1.5,
    L_sd_nm: float = 15.0,
    shape: str = "nanosheet",
    Na_ch: float = 1.0e15,
    Nd_sd: float = 1.0e20,
    workfunction_shift: float = 0.0,
    nx_sd: int = 6,
    nx_ch: int = 14,
    ny_ox: int = 3,
    ny_ch: int = 7,
    nz_ox: int = 3,
    nz_ch: int = 7,
    grading_x: float = 1.4,
    grading_ch: float = 1.3,
) -> Mesh3D:
    """Build a 3D Gate-All-Around (GAA) nanowire or nanosheet n-MOSFET mesh.

    Parameters
    ----------
    shape : {"nanosheet", "rectangular", "square", "cylindrical"}
        - "nanosheet" / "rectangular" / "square": rectangular Si cross-section W_ch x H_ch
          wrapped on all 4 sides by gate oxide of thickness t_ox_nm.
        - "cylindrical": circular nanowire of diameter D = W_ch_nm (H_ch_nm ignored if None,
          otherwise must equal W_ch_nm) represented on a fine Cartesian grid with circular
          Si core (r <= R) and outer circular gate electrode (r >= R + t_ox).
    """
    shape_norm = shape.strip().lower()
    if shape_norm not in {"nanosheet", "rectangular", "square", "cylindrical"}:
        raise ValueError(f"Unsupported GAA shape: {shape!r}")

    if H_ch_nm is None:
        H_ch_nm = W_ch_nm

    L_g = L_gate_nm * 1e-7
    L_sd = L_sd_nm * 1e-7
    L_tot = 2.0 * L_sd + L_g
    W_ch = W_ch_nm * 1e-7
    H_ch = (W_ch_nm if shape_norm == "cylindrical" else H_ch_nm) * 1e-7
    t_ox = t_ox_nm * 1e-7

    # X axis
    x_src = L_sd - graded_1d(0.0, L_sd, max(nx_sd, 3), bias=grading_x)[::-1]
    x_ch = _symmetric_graded(L_sd, L_sd + L_g, max(nx_ch, 5), bias=grading_x)
    x_drn = graded_1d(L_sd + L_g, L_tot, max(nx_sd, 3), bias=grading_x)
    x = merge_grid_segments([x_src, x_ch, x_drn])

    if shape_norm == "cylindrical":
        R = 0.5 * W_ch
        R_out = R + t_ox
        n_yz = max(int(ny_ch) + 2 * max(int(ny_ox) - 1, 1), 11)
        y = np.linspace(0.0, 2.0 * R_out, n_yz)
        z = np.linspace(0.0, 2.0 * R_out, n_yz)
    else:
        y_ox_b = np.linspace(0.0, t_ox, max(ny_ox, 2))
        y_ch = _symmetric_graded(t_ox, t_ox + H_ch, max(ny_ch, 5), bias=grading_ch)
        y_ox_t = np.linspace(t_ox + H_ch, H_ch + 2.0 * t_ox, max(ny_ox, 2))
        y = merge_grid_segments([y_ox_b, y_ch, y_ox_t])

        z_ox_l = np.linspace(0.0, t_ox, max(nz_ox, 2))
        z_ch = _symmetric_graded(t_ox, t_ox + W_ch, max(nz_ch, 5), bias=grading_ch)
        z_ox_r = np.linspace(t_ox + W_ch, W_ch + 2.0 * t_ox, max(nz_ox, 2))
        z = merge_grid_segments([z_ox_l, z_ch, z_ox_r])

    nx_n, ny_n, nz_n = x.size, y.size, z.size
    xc = 0.5 * (x[:-1] + x[1:])
    yc = 0.5 * (y[:-1] + y[1:])
    zc = 0.5 * (z[:-1] + z[1:])
    Zc, Yc, _ = np.meshgrid(zc, yc, xc, indexing="ij")

    Z, Y, X = np.meshgrid(z, y, x, indexing="ij")
    tol_x = 1e-12
    tol_yz = 1e-12

    if shape_norm == "cylindrical":
        R = 0.5 * W_ch
        R_out = R + t_ox
        rc = np.sqrt((Yc - R_out) ** 2 + (Zc - R_out) ** 2)
        in_si_cell = rc <= R + 1e-15
        cell_region = np.where(in_si_cell, RegionType.SILICON, RegionType.OXIDE).astype(np.int32)

        # Compute exact node-is-silicon mask from cell_region
        in_si_node = np.zeros((nz_n, ny_n, nx_n), dtype=bool)
        for oz in (0, 1):
            for oy in (0, 1):
                for ox in (0, 1):
                    in_si_node[oz : nz_n - 1 + oz, oy : ny_n - 1 + oy, ox : nx_n - 1 + ox] |= in_si_cell

        r_node = np.sqrt((Y - R_out) ** 2 + (Z - R_out) ** 2)
        h_min = float(min(np.min(np.diff(y)), np.min(np.diff(z))))
        gate_shell = (r_node >= R_out - 0.35 * h_min) & (~in_si_node)
        # Ensure outer boundary faces are always part of gate shell over gate region
        gate_shell[0, :, :] = True
        gate_shell[nz_n - 1, :, :] = True
        gate_shell[:, 0, :] = True
        gate_shell[:, ny_n - 1, :] = True
        gate_shell &= ~in_si_node
    else:
        in_si_cell = (
            (Yc > t_ox) & (Yc < t_ox + H_ch) & (Zc > t_ox) & (Zc < t_ox + W_ch)
        )
        cell_region = np.where(in_si_cell, RegionType.SILICON, RegionType.OXIDE).astype(np.int32)
        in_si_node = (
            (Y >= t_ox - tol_yz)
            & (Y <= t_ox + H_ch + tol_yz)
            & (Z >= t_ox - tol_yz)
            & (Z <= t_ox + W_ch + tol_yz)
        )
        gate_shell = np.zeros((nz_n, ny_n, nx_n), dtype=bool)
        gate_shell[0, :, :] = True
        gate_shell[nz_n - 1, :, :] = True
        gate_shell[:, 0, :] = True
        gate_shell[:, ny_n - 1, :] = True

    in_sd = (X < L_sd - tol_x) | (X > L_sd + L_g + tol_x)
    on_junc = (np.abs(X - L_sd) <= tol_x) | (np.abs(X - (L_sd + L_g)) <= tol_x)

    net = np.zeros((nz_n, ny_n, nx_n), dtype=np.float64)
    tot = np.zeros((nz_n, ny_n, nx_n), dtype=np.float64)
    net[in_si_node & (~in_sd) & (~on_junc)] = -Na_ch
    tot[in_si_node & (~in_sd) & (~on_junc)] = Na_ch
    net[in_si_node & in_sd] = Nd_sd
    tot[in_si_node & in_sd] = Nd_sd
    net[in_si_node & on_junc] = 0.5 * (Nd_sd - Na_ch)
    tot[in_si_node & on_junc] = 0.5 * (Nd_sd + Na_ch)

    src_mask = np.zeros((nz_n, ny_n, nx_n), dtype=bool)
    src_mask[:, :, 0] = in_si_node[:, :, 0]
    drn_mask = np.zeros((nz_n, ny_n, nx_n), dtype=bool)
    drn_mask[:, :, nx_n - 1] = in_si_node[:, :, nx_n - 1]

    gate_x = (X >= L_sd - tol_x) & (X <= L_sd + L_g + tol_x)
    gate_mask = gate_x & gate_shell

    contacts = {
        "source": Contact(name="source", kind="ohmic", node_indices=np.where(src_mask.ravel())[0].astype(np.int64)),
        "drain": Contact(name="drain", kind="ohmic", node_indices=np.where(drn_mask.ravel())[0].astype(np.int64)),
        "gate": Contact(
            name="gate",
            kind="gate",
            node_indices=np.where(gate_mask.ravel())[0].astype(np.int64),
            workfunction_shift=float(workfunction_shift),
        ),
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


def build_xsec_2d(
    kind: str = "finfet",
    W_nm: float = 10.0,
    H_nm: float = 20.0,
    t_ox_nm: float = 1.5,
    t_box_nm: float = 8.0,
    Na_ch: float = 1.0e15,
    workfunction_shift: float = 0.0,
    nx_si: int = 21,
    ny_si: int = 21,
    n_ox: int = 4,
    n_box: int = 4,
) -> Mesh2D:
    """Build a 2D transverse cross-section Mesh2D (x=width z_3d, y=height y_3d) for quantum studies.

    Parameters
    ----------
    kind : {"finfet", "gaa_rect", "gaa_cyl"}
        - "finfet": Tri-gate fin (W_nm x H_nm) on BOX (t_box_nm), gate on left, right, top.
        - "gaa_rect": Rectangular GAA nanosheet/nanowire (W_nm x H_nm), gate on all 4 sides.
        - "gaa_cyl": Cylindrical GAA nanowire (diameter W_nm), circular Si core + outer circular gate.
    """
    kind_norm = kind.strip().lower()
    if kind_norm not in {"finfet", "gaa_rect", "gaa_cyl"}:
        raise ValueError(f"Unsupported cross-section kind: {kind!r}")

    W = W_nm * 1e-7
    H = (W_nm if kind_norm == "gaa_cyl" else H_nm) * 1e-7
    t_ox = t_ox_nm * 1e-7
    t_box = t_box_nm * 1e-7

    if kind_norm == "gaa_cyl":
        R = 0.5 * W
        R_out = R + t_ox
        n_grid = max(int(nx_si) + 2 * max(int(n_ox) - 1, 1), 19)
        x = np.linspace(0.0, 2.0 * R_out, n_grid)
        y = np.linspace(0.0, 2.0 * R_out, n_grid)
        nx_n, ny_n = x.size, y.size
        xc = 0.5 * (x[:-1] + x[1:])
        yc = 0.5 * (y[:-1] + y[1:])
        Xc, Yc = np.meshgrid(xc, yc)
        rc = np.sqrt((Xc - R_out) ** 2 + (Yc - R_out) ** 2)
        in_si_cell = rc <= R + 1e-15
        cell_region = np.where(in_si_cell, RegionType.SILICON, RegionType.OXIDE).astype(np.int32)

        in_si_node = np.zeros((ny_n, nx_n), dtype=bool)
        for oy in (0, 1):
            for ox in (0, 1):
                in_si_node[oy : ny_n - 1 + oy, ox : nx_n - 1 + ox] |= in_si_cell

        X, Y = np.meshgrid(x, y)
        r_node = np.sqrt((X - R_out) ** 2 + (Y - R_out) ** 2)
        h_min = float(min(np.min(np.diff(x)), np.min(np.diff(y))))
        gate_mask = (r_node >= R_out - 0.35 * h_min) & (~in_si_node)
        gate_mask[0, :] = True
        gate_mask[-1, :] = True
        gate_mask[:, 0] = True
        gate_mask[:, -1] = True
        gate_mask &= ~in_si_node
    elif kind_norm == "gaa_rect":
        x = merge_grid_segments([
            np.linspace(0.0, t_ox, max(n_ox, 2)),
            np.linspace(t_ox, t_ox + W, max(nx_si, 7)),
            np.linspace(t_ox + W, W + 2.0 * t_ox, max(n_ox, 2)),
        ])
        y = merge_grid_segments([
            np.linspace(0.0, t_ox, max(n_ox, 2)),
            np.linspace(t_ox, t_ox + H, max(ny_si, 7)),
            np.linspace(t_ox + H, H + 2.0 * t_ox, max(n_ox, 2)),
        ])
        nx_n, ny_n = x.size, y.size
        xc = 0.5 * (x[:-1] + x[1:])
        yc = 0.5 * (y[:-1] + y[1:])
        Xc, Yc = np.meshgrid(xc, yc)
        in_si_cell = (Xc > t_ox) & (Xc < t_ox + W) & (Yc > t_ox) & (Yc < t_ox + H)
        cell_region = np.where(in_si_cell, RegionType.SILICON, RegionType.OXIDE).astype(np.int32)
        X, Y = np.meshgrid(x, y)
        in_si_node = (X >= t_ox - 1e-12) & (X <= t_ox + W + 1e-12) & (Y >= t_ox - 1e-12) & (Y <= t_ox + H + 1e-12)
        gate_mask = np.zeros((ny_n, nx_n), dtype=bool)
        gate_mask[0, :] = True
        gate_mask[-1, :] = True
        gate_mask[:, 0] = True
        gate_mask[:, -1] = True
    else:  # finfet
        x = merge_grid_segments([
            np.linspace(0.0, t_ox, max(n_ox, 2)),
            np.linspace(t_ox, t_ox + W, max(nx_si, 7)),
            np.linspace(t_ox + W, W + 2.0 * t_ox, max(n_ox, 2)),
        ])
        y = merge_grid_segments([
            np.linspace(0.0, t_box, max(n_box, 2)),
            np.linspace(t_box, t_box + H, max(ny_si, 7)),
            np.linspace(t_box + H, t_box + H + t_ox, max(n_ox, 2)),
        ])
        nx_n, ny_n = x.size, y.size
        xc = 0.5 * (x[:-1] + x[1:])
        yc = 0.5 * (y[:-1] + y[1:])
        Xc, Yc = np.meshgrid(xc, yc)
        in_si_cell = (Xc > t_ox) & (Xc < t_ox + W) & (Yc > t_box) & (Yc < t_box + H)
        cell_region = np.where(in_si_cell, RegionType.SILICON, RegionType.OXIDE).astype(np.int32)
        X, Y = np.meshgrid(x, y)
        in_si_node = (X >= t_ox - 1e-12) & (X <= t_ox + W + 1e-12) & (Y >= t_box - 1e-12) & (Y <= t_box + H + 1e-12)
        gate_mask = np.zeros((ny_n, nx_n), dtype=bool)
        gate_mask[-1, :] = True
        gate_mask[:, 0] = Y[:, 0] >= t_box - 1e-12
        gate_mask[:, -1] = Y[:, -1] >= t_box - 1e-12

    net = np.where(in_si_node, -Na_ch, 0.0)
    tot = np.where(in_si_node, Na_ch, 0.0)
    contacts = {
        "gate": Contact(
            name="gate",
            kind="gate",
            node_indices=np.where(gate_mask.ravel())[0].astype(np.int64),
            workfunction_shift=float(workfunction_shift),
        ),
    }
    return Mesh2D(
        x=x,
        y=y,
        cell_region=cell_region,
        net_doping=net,
        total_doping=tot,
        contacts=contacts,
    )
