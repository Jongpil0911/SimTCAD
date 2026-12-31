"""2D cross-section quantum solvers (Schrödinger–Poisson and Density-Gradient) for FinFET and GAA.

Operates on a transverse 2D Mesh2D (x = width, y = height, cm) produced by
simtcad.geom.finfet.build_xsec_2d.

Primary references (docs/refs/finfet.bib, docs/refs/quantum.bib):
- Stern (Phys. Rev. B 5, 4891, 1972): Si multi-valley effective masses.
- Balestra et al. (IEEE EDL 8, 410, 1987): volume inversion in thin-body multi-gate channels.
- Ancona & Iafrate (Phys. Rev. B 39, 9536, 1989): density-gradient quantum potential.
- Trellakis et al. (J. Appl. Phys. 81, 7880, 1997): predictor-corrector SP iteration.
- Trivedi & Fossum (IEEE EDL 26, 579, 2005): quantum Vth shift in undoped thin-body MOSFETs.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigsh, spsolve

from simtcad.constants import K_B, MaterialParams, Q_E
from simtcad.device.quantum_dg import dg_b_coeff
from simtcad.device.statistics import fermi_half, fermi_mhalf, inv_fermi_half
from simtcad.geom.mesh2d import Mesh2D, RegionType
from simtcad.materials import silicon_material

HBAR_SI: float = 1.054571817e-34  # [J*s]
M_0_SI: float = 9.1093837015e-31  # [kg]
# hbar^2 / (2 * q * m0) in [eV * cm^2]
HBAR2_2QM0_EV_CM2: float = (HBAR_SI * HBAR_SI) / (2.0 * Q_E * M_0_SI) * 1.0e4

# Si <100> 6 conduction valleys grouped into 3 pairs (g_v = 2 each):
# (name, g_v, m_x, m_y, m_transport) in units of m_0
SI_XSEC_VALLEYS: tuple[tuple[str, int, float, float, float], ...] = (
    ("Delta_x", 2, 0.916, 0.190, 0.190),
    ("Delta_y", 2, 0.190, 0.916, 0.190),
    ("Delta_z", 2, 0.190, 0.190, 0.916),
)


@dataclass
class XSecQuantumResult:
    vg: float
    psi: np.ndarray            # (ny, nx) electrostatic potential [V]
    n: np.ndarray              # (ny, nx) electron density [cm^-3]
    p: np.ndarray              # (ny, nx) hole density [cm^-3]
    n_inv_cm1: float           # Integrated inversion charge per unit channel length [cm^-1]
    e0_eV: float | None        # Ground-state subband energy relative to Ec_min [eV] (SP only)
    peak_to_center_ratio: float # n_center / n_max (> 0.8 indicates volume inversion)
    converged: bool
    iterations: int


def _assemble_poisson_2d(mesh: Mesh2D, mat: MaterialParams):
    """Assemble 2D FVM Poisson matrix L_pois, silicon mask, silicon Voronoi areas, and gate mask."""
    nx, ny = mesh.nx, mesh.ny
    n_nodes = nx * ny
    x, y = mesh.x, mesh.y
    dx = np.diff(x)
    dy = np.diff(y)

    is_si_cell = mesh.cell_region == RegionType.SILICON
    eps_cell = np.where(is_si_cell, mat.eps_si, mat.eps_ox)

    # Silicon node mask and Voronoi area
    is_si_node = np.zeros((ny, nx), dtype=bool)
    vol_si = np.zeros((ny, nx), dtype=np.float64)
    cell_area = dy[:, None] * dx[None, :]
    q_area = np.where(is_si_cell, 0.25 * cell_area, 0.0)
    for oy in (0, 1):
        for ox in (0, 1):
            is_si_node[oy : ny - 1 + oy, ox : nx - 1 + ox] |= is_si_cell
            vol_si[oy : ny - 1 + oy, ox : nx - 1 + ox] += q_area

    # Silicon interface mask (silicon node touching at least one oxide cell or domain boundary)
    touches_ox = np.zeros((ny, nx), dtype=bool)
    ox_cell = ~is_si_cell
    for oy in (0, 1):
        for ox in (0, 1):
            touches_ox[oy : ny - 1 + oy, ox : nx - 1 + ox] |= ox_cell
    is_si_interface = is_si_node & touches_ox

    # Poisson stiffness matrix
    rows, cols, vals = [], [], []
    # Horizontal edges
    for iy in range(ny):
        for ix in range(nx - 1):
            u = iy * nx + ix
            v = u + 1
            ew = 0.0
            if iy > 0:
                ew += eps_cell[iy - 1, ix] * 0.5 * dy[iy - 1]
            if iy < ny - 1:
                ew += eps_cell[iy, ix] * 0.5 * dy[iy]
            c = ew / dx[ix]
            rows.extend([u, v, u, v])
            cols.extend([u, v, v, u])
            vals.extend([c, c, -c, -c])

    # Vertical edges
    for iy in range(ny - 1):
        for ix in range(nx):
            u = iy * nx + ix
            v = u + nx
            ew = 0.0
            if ix > 0:
                ew += eps_cell[iy, ix - 1] * 0.5 * dx[ix - 1]
            if ix < nx - 1:
                ew += eps_cell[iy, ix] * 0.5 * dx[ix]
            c = ew / dy[iy]
            rows.extend([u, v, u, v])
            cols.extend([u, v, v, u])
            vals.extend([c, c, -c, -c])

    L_pois = sparse.coo_matrix((vals, (rows, cols)), shape=(n_nodes, n_nodes)).tocsc()

    gate_mask = np.zeros(n_nodes, dtype=bool)
    wf_shift = 0.0
    for c in mesh.contacts.values():
        if c.kind == "gate":
            gate_mask[c.node_indices] = True
            wf_shift = float(c.workfunction_shift)

    return (
        L_pois,
        is_si_node.ravel(),
        is_si_interface.ravel(),
        vol_si.ravel(),
        gate_mask,
        wf_shift,
    )


def _peak_to_center_ratio(mesh: Mesh2D, n_2d: np.ndarray, is_si_flat: np.ndarray) -> float:
    """Compute n(center of Si) / max(n in Si) to quantify volume inversion."""
    ny, nx = mesh.ny, mesh.nx
    is_si = is_si_flat.reshape((ny, nx))
    ys, xs = np.where(is_si)
    if ys.size == 0:
        return 0.0
    yc = int(np.round(np.mean(ys)))
    xc = int(np.round(np.mean(xs)))
    n_max = float(np.max(n_2d[is_si]))
    if n_max <= 1e-30:
        return 0.0
    return float(n_2d[yc, xc] / n_max)


def solve_xsec_classical(
    mesh: Mesh2D,
    vg: float,
    mat: MaterialParams | None = None,
    statistics: str = "fermi",
    max_iter: int = 60,
    tol: float = 1e-9,
) -> XSecQuantumResult:
    """Solve 2D cross-section nonlinear Poisson (classical FD or Boltzmann) at gate bias vg."""
    mat = mat or MaterialParams()
    rmat = silicon_material(T=mat.T, params=mat)
    Nc, Nv = rmat.Nc, rmat.Nv
    vt = mat.V_T
    ec0 = vt * float(np.log(Nc / mat.ni))
    ev0 = -vt * float(np.log(Nv / mat.ni))
    use_fd = statistics.lower() == "fermi"

    L_pois, is_si, _, vol_si, gate_mask, wf_shift = _assemble_poisson_2d(mesh, mat)
    n_nodes = mesh.n_nodes
    net_dop = mesh.net_doping.ravel().astype(np.float64)
    v_gate = float(vg) - wf_shift

    psi = np.full(n_nodes, v_gate * 0.5, dtype=np.float64)
    psi[gate_mask] = v_gate
    dir_idx = np.where(gate_mask)[0]

    L_lil = L_pois.tolil()
    for d in dir_idx:
        L_lil[d, :] = 0.0
        L_lil[d, d] = 1.0
    L_bc = L_lil.tocsc()

    converged = False
    it = 0
    for it in range(1, max_iter + 1):
        if use_fd:
            en = np.clip((psi - ec0) / vt, -200.0, 200.0)
            ep = np.clip((ev0 - psi) / vt, -200.0, 200.0)
            n = np.where(is_si, Nc * fermi_half(en), 0.0)
            p = np.where(is_si, Nv * fermi_half(ep), 0.0)
            dn = np.where(is_si, Nc * fermi_mhalf(en) / vt, 0.0)
            dp = np.where(is_si, -Nv * fermi_mhalf(ep) / vt, 0.0)
        else:
            en = np.clip((psi - ec0) / vt, -60.0, 60.0)
            ep = np.clip((ev0 - psi) / vt, -60.0, 60.0)
            n = np.where(is_si, Nc * np.exp(en), 0.0)
            p = np.where(is_si, Nv * np.exp(ep), 0.0)
            dn = n / vt
            dp = -p / vt

        res = L_pois @ psi - Q_E * vol_si * (p - n + net_dop)
        res[gate_mask] = psi[gate_mask] - v_gate

        diag = -Q_E * vol_si * (dp - dn)
        diag[gate_mask] = 0.0
        J = L_bc + sparse.diags(diag, format="csc")
        dpsi = spsolve(J, -res)
        max_step = float(np.max(np.abs(dpsi)))
        if max_step > 5.0 * vt:
            dpsi *= (5.0 * vt) / max_step
        psi = psi + dpsi
        psi[gate_mask] = v_gate
        if float(np.max(np.abs(dpsi))) < tol:
            converged = True
            break

    n_inv = float(np.sum(vol_si * n))
    shape = (mesh.ny, mesh.nx)
    n_2d = n.reshape(shape)
    return XSecQuantumResult(
        vg=float(vg),
        psi=psi.reshape(shape),
        n=n_2d,
        p=p.reshape(shape),
        n_inv_cm1=n_inv,
        e0_eV=None,
        peak_to_center_ratio=_peak_to_center_ratio(mesh, n_2d, is_si),
        converged=converged,
        iterations=it,
    )


def solve_xsec_dg2d(
    mesh: Mesh2D,
    vg: float,
    mat: MaterialParams | None = None,
    gamma_n: float = 1.0,
    m_eff_n: float = 0.19,
    statistics: str = "fermi",
    max_iter: int = 50,
    tol: float = 1e-8,
) -> XSecQuantumResult:
    """Solve coupled 2D cross-section Poisson + Density-Gradient (Ancona-Iafrate 1989).

    Solves simultaneously for (psi, s = sqrt(n / n_ref)) with hard-wall s = 0 on
    Si/SiO2 interface nodes and exact coupled Newton Jacobian.
    """
    mat = mat or MaterialParams()
    rmat = silicon_material(T=mat.T, params=mat)
    Nc, Nv = rmat.Nc, rmat.Nv
    vt = mat.V_T
    ec0 = vt * float(np.log(Nc / mat.ni))
    ev0 = -vt * float(np.log(Nv / mat.ni))
    use_fd = statistics.lower() == "fermi"

    L_pois, is_si, is_si_if, vol_si, gate_mask, wf_shift = _assemble_poisson_2d(mesh, mat)
    n_nodes = mesh.n_nodes
    nx, ny = mesh.nx, mesh.ny
    x, y = mesh.x, mesh.y
    is_si_cell = mesh.cell_region == RegionType.SILICON
    net_dop = mesh.net_doping.ravel().astype(np.float64)
    v_gate = float(vg) - wf_shift

    # Start from classical solution
    cl = solve_xsec_classical(mesh, vg=vg, mat=mat, statistics=statistics)
    psi = cl.psi.ravel().copy()

    # Build 2D DG operator A_b on silicon nodes
    si_idx = np.where(is_si)[0]
    Ns = si_idx.size
    si_map = np.full(n_nodes, -1, dtype=np.int64)
    si_map[si_idx] = np.arange(Ns)
    vol_s = vol_si[si_idx]
    dir_zero_s = is_si_if[si_idx]

    b_n = float(dg_b_coeff(m_eff_n, gamma_n))
    rows, cols, vals = [], [], []
    for iy in range(ny):
        for ix in range(nx - 1):
            u, v = iy * nx + ix, iy * nx + ix + 1
            iu, iv = si_map[u], si_map[v]
            if iu < 0 or iv < 0:
                continue
            dx = x[ix + 1] - x[ix]
            w = 0.0
            if iy > 0 and is_si_cell[iy - 1, ix]:
                w += 0.5 * (y[iy] - y[iy - 1])
            if iy < ny - 1 and is_si_cell[iy, ix]:
                w += 0.5 * (y[iy + 1] - y[iy])
            if w > 0.0:
                g = b_n * w / dx
                rows.extend([iu, iv, iu, iv])
                cols.extend([iu, iv, iv, iu])
                vals.extend([g, g, -g, -g])

    for iy in range(ny - 1):
        for ix in range(nx):
            u, v = iy * nx + ix, (iy + 1) * nx + ix
            iu, iv = si_map[u], si_map[v]
            if iu < 0 or iv < 0:
                continue
            dy = y[iy + 1] - y[iy]
            w = 0.0
            if ix > 0 and is_si_cell[iy, ix - 1]:
                w += 0.5 * (x[ix] - x[ix - 1])
            if ix < nx - 1 and is_si_cell[iy, ix]:
                w += 0.5 * (x[ix + 1] - x[ix])
            if w > 0.0:
                g = b_n * w / dy
                rows.extend([iu, iv, iu, iv])
                cols.extend([iu, iv, iv, iu])
                vals.extend([g, g, -g, -g])

    A_b = sparse.coo_matrix((vals, (rows, cols)), shape=(Ns, Ns)).tocsc()

    n_ref = max(float(np.max(cl.n)), 1.0e14)
    s = np.sqrt(np.maximum(cl.n.ravel()[si_idx], 1e-10) / n_ref)
    s[dir_zero_s] = 0.0
    s[~dir_zero_s] = np.maximum(s[~dir_zero_s], 1e-12)

    # Pre-build Dirichlet-masked L_pois
    dir_gate = np.where(gate_mask)[0]
    L_lil = L_pois.tolil()
    for d in dir_gate:
        L_lil[d, :] = 0.0
        L_lil[d, d] = 1.0
    L_bc = L_lil.tocsc()

    # Scaling for Poisson equation
    s_pois = 1.0 / max(float(np.max(np.abs(L_pois.diagonal()))), 1e-30)

    converged = False
    it = 0
    for it in range(1, max_iter + 1):
        # Holes (classical)
        ep = np.clip((ev0 - psi) / vt, -200.0, 200.0)
        if use_fd:
            p = np.where(is_si, Nv * fermi_half(ep), 0.0)
            dp_dpsi = np.where(is_si, -Nv * fermi_mhalf(ep) / vt, 0.0)
        else:
            p = np.where(is_si, Nv * np.exp(np.clip(ep, -60.0, 60.0)), 0.0)
            dp_dpsi = -p / vt

        n_s = n_ref * s * s
        n_full = np.zeros(n_nodes, dtype=np.float64)
        n_full[si_idx] = n_s

        # Residual 1: Poisson
        F_psi = (L_pois @ psi - Q_E * vol_si * (p - n_full + net_dop)) * s_pois
        F_psi[gate_mask] = psi[gate_mask] - v_gate

        # Residual 2: DG equation
        # A_b @ s + vol_s * s * (ec0 - psi + vt * eta(n_s / Nc)) = 0
        ratio = np.clip(n_s / Nc, 1e-30, 1e8)
        if use_fd:
            eta = inv_fermi_half(ratio)
            fmh = np.maximum(fermi_mhalf(eta), 1e-30)
            d_eta_dr = 1.0 / fmh
        else:
            eta = np.log(np.maximum(ratio, 1e-300))
            d_eta_dr = 1.0 / np.maximum(ratio, 1e-300)

        # d(s * eta)/ds = eta + s * d_eta_dr * (2 * n_ref * s / Nc) = eta + 2 * ratio * d_eta_dr
        psi_s = psi[si_idx]
        F_s = A_b @ s + vol_s * s * (ec0 - psi_s + vt * eta)
        F_s[dir_zero_s] = s[dir_zero_s]

        # Jacobian blocks
        # J_pp
        diag_pp = (-Q_E * vol_si * dp_dpsi) * s_pois
        diag_pp[gate_mask] = 0.0
        J_pp = L_bc * s_pois + sparse.diags(diag_pp, format="csc")
        # Restore exact 1 on gate_mask diagonal
        if dir_gate.size > 0:
            J_pp = J_pp.tolil()
            for d in dir_gate:
                J_pp[d, :] = 0.0
                J_pp[d, d] = 1.0
            J_pp = J_pp.tocsc()

        # J_ps: dF_psi / ds = +Q_E * vol_s * 2 * n_ref * s * s_pois
        j_ps_vals = Q_E * vol_s * (2.0 * n_ref * s) * s_pois
        j_ps_vals[gate_mask[si_idx]] = 0.0
        J_ps = sparse.csc_matrix((j_ps_vals, (si_idx, np.arange(Ns))), shape=(n_nodes, Ns))

        # J_sp: dF_s / dpsi = -vol_s * s
        j_sp_vals = -vol_s * s
        j_sp_vals[dir_zero_s] = 0.0
        J_sp = sparse.csc_matrix((j_sp_vals, (np.arange(Ns), si_idx)), shape=(Ns, n_nodes))

        # J_ss: A_b + diag(vol_s * (ec0 - psi_s + vt * (eta + 2 * ratio * d_eta_dr)))
        diag_ss = vol_s * (ec0 - psi_s + vt * (eta + 2.0 * ratio * d_eta_dr))
        J_ss = (A_b + sparse.diags(diag_ss, format="csc")).tolil()
        for iz in np.where(dir_zero_s)[0]:
            J_ss[iz, :] = 0.0
            J_ss[iz, iz] = 1.0
        J_ss = J_ss.tocsc()

        J = sparse.bmat([[J_pp, J_ps], [J_sp, J_ss]], format="csc")
        F = np.concatenate([F_psi, F_s])
        dx = spsolve(J, -F)
        dpsi = dx[:n_nodes]
        ds = dx[n_nodes:]

        # Damping to keep s > 0 and |dpsi| <= 5 V_T
        alpha = 1.0
        max_dp = float(np.max(np.abs(dpsi)))
        if max_dp > 5.0 * vt:
            alpha = min(alpha, (5.0 * vt) / max_dp)
        neg = (~dir_zero_s) & (ds < 0.0) & (s > 1e-16)
        if np.any(neg):
            min_r = float(np.min(-0.8 * s[neg] / ds[neg]))
            if min_r < alpha:
                alpha = max(min_r, 1e-4)

        psi = psi + alpha * dpsi
        psi[gate_mask] = v_gate
        s = s + alpha * ds
        s[dir_zero_s] = 0.0
        s[~dir_zero_s] = np.maximum(s[~dir_zero_s], 1e-18)

        err_psi = float(np.max(np.abs(alpha * dpsi)))
        err_s = float(np.max(np.abs(alpha * ds) / np.maximum(s, 1e-8)))
        if err_psi < tol and err_s < 1e-6:
            converged = True
            break

    n_full = np.zeros(n_nodes, dtype=np.float64)
    n_full[si_idx] = n_ref * s * s
    n_inv = float(np.sum(vol_si * n_full))
    shape = (ny, nx)
    n_2d = n_full.reshape(shape)
    return XSecQuantumResult(
        vg=float(vg),
        psi=psi.reshape(shape),
        n=n_2d,
        p=p.reshape(shape),
        n_inv_cm1=n_inv,
        e0_eV=None,
        peak_to_center_ratio=_peak_to_center_ratio(mesh, n_2d, is_si),
        converged=converged,
        iterations=it,
    )


def solve_xsec_sp2d(
    mesh: Mesh2D,
    vg: float,
    mat: MaterialParams | None = None,
    n_subbands: int = 16,
    max_iter: int = 35,
    tol_v: float = 1e-4,
    damping: float = 0.4,
) -> XSecQuantumResult:
    """Solve 2D cross-section self-consistent multi-valley Schrödinger–Poisson (1D subband DOS).

    Uses 3 Si <100> valley pairs (g_v = 2 each) with hard-wall Dirichlet Psi = 0 on
    Si/SiO2 interface nodes and exact 1D Fermi-Dirac subband population via F_{-1/2}.
    """
    mat = mat or MaterialParams()
    rmat = silicon_material(T=mat.T, params=mat)
    Nc, Nv = rmat.Nc, rmat.Nv
    vt = mat.V_T
    ec0 = vt * float(np.log(Nc / mat.ni))
    ev0 = -vt * float(np.log(Nv / mat.ni))

    L_pois, is_si, is_si_if, vol_si, gate_mask, wf_shift = _assemble_poisson_2d(mesh, mat)
    n_nodes = mesh.n_nodes
    nx, ny = mesh.nx, mesh.ny
    x, y = mesh.x, mesh.y
    is_si_cell = mesh.cell_region == RegionType.SILICON
    net_dop = mesh.net_doping.ravel().astype(np.float64)
    v_gate = float(vg) - wf_shift

    # Interior silicon nodes (strictly inside silicon, not touching oxide)
    is_int = is_si & (~is_si_if)
    int_idx = np.where(is_int)[0]
    N_int = int_idx.size
    if N_int < 2:
        raise ValueError("Cross-section mesh needs at least 2 interior silicon nodes for 2D SP")
    int_map = np.full(n_nodes, -1, dtype=np.int64)
    int_map[int_idx] = np.arange(N_int)
    vol_int = vol_si[int_idx]
    sqrt_vol = np.sqrt(vol_int)

    # Pre-assemble symmetrized kinetic matrices T_x and T_y on interior silicon nodes
    # H_kin = (HBAR2_2QM0 / m_x) * T_x + (HBAR2_2QM0 / m_y) * T_y
    def build_kinetic(axis: str) -> sparse.csc_matrix:
        rows, cols, vals = [], [], []
        if axis == "x":
            for iy in range(ny):
                for ix in range(nx - 1):
                    u, v = iy * nx + ix, iy * nx + ix + 1
                    if not (is_si[u] and is_si[v]):
                        continue
                    dx = x[ix + 1] - x[ix]
                    w = 0.0
                    if iy > 0 and is_si_cell[iy - 1, ix]:
                        w += 0.5 * (y[iy] - y[iy - 1])
                    if iy < ny - 1 and is_si_cell[iy, ix]:
                        w += 0.5 * (y[iy + 1] - y[iy])
                    if w <= 0.0:
                        continue
                    g = w / dx
                    iu, iv = int_map[u], int_map[v]
                    if iu >= 0:
                        rows.append(iu); cols.append(iu); vals.append(g / vol_int[iu])
                    if iv >= 0:
                        rows.append(iv); cols.append(iv); vals.append(g / vol_int[iv])
                    if iu >= 0 and iv >= 0:
                        off = -g / (sqrt_vol[iu] * sqrt_vol[iv])
                        rows.extend([iu, iv]); cols.extend([iv, iu]); vals.extend([off, off])
        else:
            for iy in range(ny - 1):
                for ix in range(nx):
                    u, v = iy * nx + ix, (iy + 1) * nx + ix
                    if not (is_si[u] and is_si[v]):
                        continue
                    dy = y[iy + 1] - y[iy]
                    w = 0.0
                    if ix > 0 and is_si_cell[iy, ix - 1]:
                        w += 0.5 * (x[ix] - x[ix - 1])
                    if ix < nx - 1 and is_si_cell[iy, ix]:
                        w += 0.5 * (x[ix + 1] - x[ix])
                    if w <= 0.0:
                        continue
                    g = w / dy
                    iu, iv = int_map[u], int_map[v]
                    if iu >= 0:
                        rows.append(iu); cols.append(iu); vals.append(g / vol_int[iu])
                    if iv >= 0:
                        rows.append(iv); cols.append(iv); vals.append(g / vol_int[iv])
                    if iu >= 0 and iv >= 0:
                        off = -g / (sqrt_vol[iu] * sqrt_vol[iv])
                        rows.extend([iu, iv]); cols.extend([iv, iu]); vals.extend([off, off])
        return sparse.coo_matrix((vals, (rows, cols)), shape=(N_int, N_int)).tocsc()

    T_x = build_kinetic("x")
    T_y = build_kinetic("y")
    H_kin_valleys = [
        (
            g_v,
            m_tr,
            (HBAR2_2QM0_EV_CM2 / m_x) * T_x + (HBAR2_2QM0_EV_CM2 / m_y) * T_y,
        )
        for (_, g_v, m_x, m_y, m_tr) in SI_XSEC_VALLEYS
    ]

    k_eig = min(int(n_subbands), N_int - 2)
    if k_eig < 1:
        k_eig = 1

    # Start from classical solution
    cl = solve_xsec_classical(mesh, vg=vg, mat=mat, statistics="fermi")
    psi = cl.psi.ravel().copy()

    dir_gate = np.where(gate_mask)[0]
    L_lil = L_pois.tolil()
    for d in dir_gate:
        L_lil[d, :] = 0.0
        L_lil[d, d] = 1.0
    L_bc = L_lil.tocsc()

    n_full = np.zeros(n_nodes, dtype=np.float64)
    p_full = np.zeros(n_nodes, dtype=np.float64)
    e0_min = float("inf")
    converged = False
    it = 0

    for it in range(1, max_iter + 1):
        # Conduction band edge Ec(r) = ec0 - psi(r) [eV] relative to E_F = 0
        ec_int = ec0 - psi[int_idx]
        ec_min = float(np.min(ec_int))
        V_diag = sparse.diags(ec_int, format="csc")

        n_int = np.zeros(N_int, dtype=np.float64)
        e0_min = float("inf")
        for g_v, m_tr, H_kin in H_kin_valleys:
            H = H_kin + V_diag
            if N_int <= 40:
                evals, evecs = np.linalg.eigh(H.toarray())
                evals = evals[:k_eig]
                evecs = evecs[:, :k_eig]
            else:
                evals, evecs = eigsh(H, k=k_eig, which="SA", tol=1e-7)
            e0_min = min(e0_min, float(np.min(evals)) - ec_min)
            # 1D DOS prefactor [cm^-1]: g_v * sqrt(2 * m_tr * m0 * k_B * T / (pi * hbar^2)) * 1e-2
            dos_1d = g_v * np.sqrt(2.0 * m_tr * M_0_SI * K_B * mat.T / (np.pi * HBAR_SI * HBAR_SI)) * 1.0e-2
            eta = np.clip(-evals / vt, -200.0, 200.0)
            N_1d = dos_1d * fermi_mhalf(eta)
            # |Psi_i(r)|^2 = evecs[:, i]^2 / vol_int
            prob = (evecs * evecs) / vol_int[:, None]
            n_int += prob @ N_1d

        n_full[:] = 0.0
        n_full[int_idx] = n_int

        # Predictor-corrector nonlinear Poisson update (Trellakis 1997)
        # Solve L_pois @ (psi + dpsi) - q*vol*(p(psi+dpsi) - n*exp(dpsi/vt) + net_dop) = 0
        # Linearized around current psi:
        ep = np.clip((ev0 - psi) / vt, -200.0, 200.0)
        p_full = np.where(is_si, Nv * fermi_half(ep), 0.0)
        dp_dpsi = np.where(is_si, -Nv * fermi_mhalf(ep) / vt, 0.0)
        dn_dpsi_pred = n_full / vt

        res = L_pois @ psi - Q_E * vol_si * (p_full - n_full + net_dop)
        res[gate_mask] = psi[gate_mask] - v_gate
        diag = -Q_E * vol_si * (dp_dpsi - dn_dpsi_pred)
        diag[gate_mask] = 0.0
        J = L_bc + sparse.diags(diag, format="csc")
        dpsi = spsolve(J, -res)
        max_dp = float(np.max(np.abs(dpsi)))
        step = damping * dpsi
        if float(np.max(np.abs(step))) > 4.0 * vt:
            step *= (4.0 * vt) / float(np.max(np.abs(step)))
        psi = psi + step
        psi[gate_mask] = v_gate

        if max_dp < tol_v:
            converged = True
            break

    n_inv = float(np.sum(vol_si * n_full))
    shape = (ny, nx)
    n_2d = n_full.reshape(shape)
    return XSecQuantumResult(
        vg=float(vg),
        psi=psi.reshape(shape),
        n=n_2d,
        p=p_full.reshape(shape),
        n_inv_cm1=n_inv,
        e0_eV=float(e0_min),
        peak_to_center_ratio=_peak_to_center_ratio(mesh, n_2d, is_si),
        converged=converged,
        iterations=it,
    )
