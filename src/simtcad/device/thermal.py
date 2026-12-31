"""Steady-state lattice heat transport and electrothermal (self-heating) coupling.

Physics (original literature only):
  * Lattice heat equation  -div(kappa(T) grad T) = H            [Wachutka 1990]
  * Heat source H = J_n . grad(phi_n) + J_p . grad(phi_p)        (Joule, quasi-Fermi driving forces)
                  + q (R - G) (E_g + 3 k_B T)                    (recombination, optional)
  * kappa(T) = kappa_300 (T/300)^(-alpha)   GaN ~200 W/mK, alpha 1.2-1.5 [Zheng 2019];
    Si [Glassbrenner & Slack 1964]; SiC [Slack 1964, Zheng 2019]
  * Thermal boundary resistance GaN/substrate ~3.3e-8 m^2K/W [Sarua 2007]
  * Coupling: Gummel-type block iteration T -> mu(T), V_T(T), n_i(T), E_g(T) -> DD solve -> H -> T

Discretization: vertex-centred finite volumes on the structured tensor mesh, the same edge
layout as DeviceSolver2D.  Units are the solver units (cm, W, K): kappa [W/cm/K] = 0.01 kappa[W/m/K],
TBR [cm^2 K/W] = 1e4 TBR[m^2 K/W].  All powers are per unit out-of-plane width (W/cm).

Nonlinear kappa(T): the Kirchhoff transform Theta(T) = int^T kappa dT' turns steady conduction into
a linear operator in Theta for Dirichlet/adiabatic boundaries.  Here every unknown stores the
absolute Kirchhoff potential Theta_k = kappa_m(300) * theta_300(T_k) of its own material m, so the
edge heat flow is sum_parts kappa_part(300) * w * (theta_u - theta_v) / d exactly, also across
material interfaces.  Robin boundaries and TBR links depend on the temperature jump and are
handled by Newton iteration on Theta.
"""


from __future__ import annotations

import math

from dataclasses import dataclass, field

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from simtcad.constants import K_B, Q_E, MaterialParams


@dataclass(frozen=True)
class ThermalMaterial:
    name: str
    kappa_300: float          # W/(m K)
    alpha: float              # kappa = kappa_300 (T/300)^(-alpha)
    source: str = ""


THERMAL_MATERIALS: dict[str, ThermalMaterial] = {
    # Zheng et al., Phys. Rev. Materials 3, 014601 (2019): ~200 W/mK at 300 K, T^-1.2 (300-600 K)
    "gan": ThermalMaterial("GaN", 200.0, 1.2, "Zheng 2019"),
    "algan": ThermalMaterial("AlGaN", 30.0, 1.2, "alloy; order of magnitude, thin barrier"),
    "aln": ThermalMaterial("AlN", 285.0, 1.2, "typical bulk value"),
    # Glassbrenner & Slack, Phys. Rev. 134, A1058 (1964): ~150 W/mK at 300 K
    "si": ThermalMaterial("Si", 148.0, 1.3, "Glassbrenner & Slack 1964"),
    "silicon": ThermalMaterial("Si", 148.0, 1.3, "Glassbrenner & Slack 1964"),
    # 4H-SiC cross-plane ~300-350 W/mK (Zheng 2019 summary of prior measurements); alpha ~1.2
    "sic": ThermalMaterial("4H-SiC", 330.0, 1.2, "Slack 1964; Zheng 2019"),
    "sapphire": ThermalMaterial("Sapphire", 35.0, 1.0, "typical value"),
    "sio2": ThermalMaterial("SiO2", 1.4, 0.0, "amorphous"),
    "oxide": ThermalMaterial("SiO2", 1.4, 0.0, "amorphous"),
    "sin": ThermalMaterial("SiN", 2.0, 0.0, "amorphous"),
}

# Sarua et al., IEEE TED 54, 3152 (2007): GaN/SiC and GaN/Si ~3.3e-8 m^2 K/W
TBR_GAN_SUBSTRATE = 3.3e-8  # m^2 K / W


def kappa_of_T(mat: ThermalMaterial, T):
    """Thermal conductivity [W/m/K] at temperature T [K]."""
    return mat.kappa_300 * (np.asarray(T, dtype=np.float64) / 300.0) ** (-mat.alpha)


def theta300(mat: ThermalMaterial, T):
    """theta(T) = int_300^T kappa(T')/kappa(300) dT'  [K]."""
    T = np.asarray(T, dtype=np.float64)
    a = mat.alpha
    r = T / 300.0
    if abs(a - 1.0) < 1e-12:
        return 300.0 * np.log(r)
    return 300.0 / (1.0 - a) * (r ** (1.0 - a) - 1.0)


def theta300_inverse(mat: ThermalMaterial, th):
    th = np.asarray(th, dtype=np.float64)
    a = mat.alpha
    if abs(a - 1.0) < 1e-12:
        r = np.exp(th / 300.0)
    else:
        r = np.maximum(1.0 + (1.0 - a) * th / 300.0, 1e-12) ** (1.0 / (1.0 - a))
    return 300.0 * r


def _apply_dirichlet_T(A, F, dset, Tbc):
    """Eliminate Dirichlet unknowns from A x = F (returns modified A, F)."""
    N = F.size
    if dset.size == 0:
        return A.tocsc(), F
    A = A.tocsc()
    fixed = np.zeros(N)
    fixed[dset] = Tbc[dset]
    F = F - A @ fixed + fixed * 0.0
    F[dset] = Tbc[dset]
    mask = np.ones(N)
    mask[dset] = 0.0
    Dm = sparse.diags(mask)
    A = Dm @ A @ Dm + sparse.diags(1.0 - mask)
    # rows of Dirichlet equations must not contain column couplings: Dm @ A already zeroed rows;
    # columns were zeroed by A @ Dm, and the diagonal was restored.
    return A.tocsc(), F


@dataclass
class ThermalGrid:
    """Structured thermal mesh.

    x, y: node coordinates [cm]; cell_mat: (ny-1, nx-1) object array of keys into materials.
    interfaces: list of (iy, tbr_m2K_W) horizontal interfaces at y[iy] with a thermal boundary
    resistance (implemented by splitting the interface nodes into lower/upper unknowns).
    """

    x: np.ndarray
    y: np.ndarray
    cell_mat: np.ndarray
    materials: dict[str, ThermalMaterial]
    interfaces: list = field(default_factory=list)
    width: float = 1.0

    @property
    def nx(self) -> int:
        return int(self.x.size)

    @property
    def ny(self) -> int:
        return int(self.y.size)


def _graded_spacings(length: float, h0: float, ratio: float, hmax: float) -> np.ndarray:
    hs = []
    s = 0.0
    h = h0
    while s < length * (1 - 1e-12):
        hs.append(h)
        s += h
        h = min(h * ratio, hmax)
    hs = np.array(hs)
    return hs * (length / hs.sum())


def _material_key(name: str, mats: dict) -> str:
    nm = name.lower()
    if nm.startswith("gan") or nm == "pgan":
        return "gan"
    if nm.startswith("al") and nm.endswith("n") and nm != "aln":
        return "algan"
    if nm in mats:
        return nm
    return "si"


def thermal_grid_from_device(
    mesh,
    substrate: str | None = None,
    substrate_thickness_cm: float = 100e-4,
    tbr_m2K_W: float = 0.0,
    materials: dict[str, ThermalMaterial] | None = None,
    lateral_margin_cm: float = 0.0,
) -> tuple[ThermalGrid, np.ndarray]:
    """Thermal grid covering the device mesh, optionally extended downward by a substrate.

    Returns (grid, device_to_thermal): device_to_thermal maps flattened device node indices to
    geometric thermal node indices (k = iy * nx + ix on the thermal grid).
    """
    mats = dict(THERMAL_MATERIALS)
    if materials:
        mats.update(materials)
    nx_d = mesh.nx
    x = np.array(mesh.x, dtype=np.float64)
    reg = mesh.cell_region
    names = {int(r): m.name for r, m in mesh.region_materials.items()} if mesh.region_materials else {1: "Silicon", 2: "SiO2"}
    dev_cell = np.empty(reg.shape, dtype=object)
    for rid in np.unique(reg):
        dev_cell[reg == rid] = _material_key(names.get(int(rid), "Silicon"), mats)

    nxl = 0
    if lateral_margin_cm > 0.0:
        h = float(np.min(np.diff(x)))
        sp = _graded_spacings(lateral_margin_cm, h, 1.3, lateral_margin_cm / 4)
        left = x[0] - np.cumsum(sp)[::-1]
        right = x[-1] + np.cumsum(sp)
        nxl = left.size
        x = np.concatenate([left, x, right])

    y_dev = np.array(mesh.y, dtype=np.float64)
    ny_sub = 0
    if substrate is None:
        y = y_dev
    else:
        h0 = float(y_dev[1] - y_dev[0])
        hs = _graded_spacings(substrate_thickness_cm, h0, 1.25, substrate_thickness_cm / 8)
        y = np.concatenate([y_dev[0] - np.cumsum(hs)[::-1], y_dev])
        ny_sub = hs.size
    cell = np.empty((y.size - 1, x.size - 1), dtype=object)
    if ny_sub:
        cell[:ny_sub, :] = substrate.lower()
    for j in range(x.size - 1):
        src = min(max(j - nxl, 0), nx_d - 2)
        cell[ny_sub:, j] = dev_cell[:, src]
    interfaces = []
    if substrate is not None and tbr_m2K_W > 0.0:
        interfaces.append((ny_sub, float(tbr_m2K_W)))
    grid = ThermalGrid(x=x, y=y, cell_mat=cell, materials=mats, interfaces=interfaces, width=mesh.width)
    ii, jj = np.meshgrid(np.arange(mesh.ny) + ny_sub, np.arange(nx_d) + nxl, indexing="ij")
    dev_map = (ii * x.size + jj).ravel().astype(np.int64)
    grid.ny_sub = ny_sub
    grid.nxl = nxl
    return grid, dev_map


@dataclass
class ThermalBC:
    nodes: np.ndarray                 # thermal unknown indices
    kind: str = "dirichlet"           # dirichlet | robin
    T0: float = 300.0
    r_ext: float = 0.0                # external thermal resistance [m^2 K/W] (Robin)
    lengths: np.ndarray | None = None # boundary length per node [cm]


class ThermalSolver:
    """Finite-volume steady lattice heat solver on a ThermalGrid."""

    def __init__(self, grid: ThermalGrid) -> None:
        self.g = grid
        self._build_unknowns()
        self._build_edges()

    def _kap300(self, idx) -> np.ndarray:
        return np.array([self.g.materials[m].kappa_300 for m in self.unk_mat[idx]]) * 0.01

    def _build_unknowns(self) -> None:
        g = self.g
        nx, ny = g.nx, g.ny
        self.n_geo = nx * ny
        self.lower = np.arange(self.n_geo)
        self.upper = np.arange(self.n_geo)
        self.split_rows: dict[int, float] = {}
        extra = self.n_geo
        self.tbr_pairs: list[tuple[int, int, float, float]] = []
        for iy, tbr in g.interfaces:
            iy = int(iy)
            self.split_rows[iy] = float(tbr)
            for ix in range(nx):
                k = iy * nx + ix
                w = (0.5 * (g.x[ix] - g.x[ix - 1]) if ix > 0 else 0.0) + \
                    (0.5 * (g.x[ix + 1] - g.x[ix]) if ix < nx - 1 else 0.0)
                self.upper[k] = extra
                self.tbr_pairs.append((k, extra, w, float(tbr) * 1e4))
                extra += 1
        self.n_unknowns = extra
        self.unk_mat = np.empty(self.n_unknowns, dtype=object)
        for iy in range(ny):
            for ix in range(nx):
                k = iy * nx + ix
                cx = min(ix, nx - 2)
                below = g.cell_mat[iy - 1, cx] if iy > 0 else None
                above = g.cell_mat[iy, cx] if iy < ny - 1 else None
                self.unk_mat[self.lower[k]] = below if below is not None else above
                if self.upper[k] != k:
                    self.unk_mat[self.upper[k]] = above
        self.vol_lower = np.zeros(self.n_geo)
        self.vol_upper = np.zeros(self.n_geo)
        dx = np.diff(g.x)
        dy = np.diff(g.y)
        for cy in range(ny - 1):
            for cx in range(nx - 1):
                a = 0.25 * dy[cy] * dx[cx]
                self.vol_upper[cy * nx + cx] += a
                self.vol_upper[cy * nx + cx + 1] += a
                self.vol_lower[(cy + 1) * nx + cx] += a
                self.vol_lower[(cy + 1) * nx + cx + 1] += a

    def _build_edges(self) -> None:
        g = self.g
        nx, ny = g.nx, g.ny
        dx = np.diff(g.x)
        dy = np.diff(g.y)
        E_u, E_v, E_d, E_parts = [], [], [], []
        for iy in range(ny):
            for ix in range(nx - 1):
                k0 = iy * nx + ix
                k1 = iy * nx + ix + 1
                below = (g.cell_mat[iy - 1, ix], 0.5 * dy[iy - 1]) if iy > 0 else None
                above = (g.cell_mat[iy, ix], 0.5 * dy[iy]) if iy < ny - 1 else None
                if iy in self.split_rows:
                    if below is not None:
                        E_u.append(k0); E_v.append(k1); E_d.append(dx[ix]); E_parts.append([below])
                    if above is not None:
                        E_u.append(int(self.upper[k0])); E_v.append(int(self.upper[k1])); E_d.append(dx[ix]); E_parts.append([above])
                else:
                    E_u.append(k0); E_v.append(k1); E_d.append(dx[ix])
                    E_parts.append([p for p in (below, above) if p is not None])
        for iy in range(ny - 1):
            for ix in range(nx):
                k0 = iy * nx + ix
                k1 = (iy + 1) * nx + ix
                parts = []
                if ix > 0:
                    parts.append((g.cell_mat[iy, ix - 1], 0.5 * dx[ix - 1]))
                if ix < nx - 1:
                    parts.append((g.cell_mat[iy, ix], 0.5 * dx[ix]))
                E_u.append(int(self.upper[k0])); E_v.append(k1); E_d.append(dy[iy]); E_parts.append(parts)
        self.e_u = np.array(E_u, dtype=np.int64)
        self.e_v = np.array(E_v, dtype=np.int64)
        self.e_d = np.array(E_d, dtype=np.float64)
        self.e_parts = E_parts
        self._prepare_parts()
        G = np.zeros(len(E_u))
        for e, parts in enumerate(E_parts):
            for mat, w in parts:
                G[e] += w
        self.e_G = G / self.e_d

    def boundary_nodes(self, side: str) -> tuple[np.ndarray, np.ndarray]:
        """Unknown indices and boundary lengths [cm] on side in {bottom, top, left, right}."""
        g = self.g
        nx, ny = g.nx, g.ny
        idx, lens = [], []
        if side in ("bottom", "top"):
            ks = np.arange(nx) if side == "bottom" else (ny - 1) * nx + np.arange(nx)
            for k in ks:
                ix = int(k) % nx
                w = (0.5 * (g.x[ix] - g.x[ix - 1]) if ix > 0 else 0.0) + (0.5 * (g.x[ix + 1] - g.x[ix]) if ix < nx - 1 else 0.0)
                idx.append(int(k) if side == "bottom" else int(self.upper[k]))
                lens.append(w)
        elif side in ("left", "right"):
            ks = np.arange(ny) * nx + (0 if side == "left" else nx - 1)
            for k in ks:
                iy = int(k) // nx
                w = (0.5 * (g.y[iy] - g.y[iy - 1]) if iy > 0 else 0.0) + (0.5 * (g.y[iy + 1] - g.y[iy]) if iy < ny - 1 else 0.0)
                if iy in self.split_rows:
                    fl = self.vol_lower[k] / max(self.vol_lower[k] + self.vol_upper[k], 1e-300)
                    idx += [int(k), int(self.upper[k])]
                    lens += [w * fl, w * (1 - fl)]
                else:
                    idx.append(int(k)); lens.append(w)
        else:
            raise ValueError(side)
        return np.array(idx, dtype=np.int64), np.array(lens)

    def theta_to_T(self, Theta: np.ndarray, nonlinear: bool = True) -> np.ndarray:
        out = np.empty(self.n_unknowns)
        for mname in set(self.unk_mat.tolist()):
            sel = self.unk_mat == mname
            m = self.g.materials[mname]
            if nonlinear:
                out[sel] = theta300_inverse(m, Theta[sel] / (m.kappa_300 * 0.01))
            else:
                out[sel] = 300.0 + Theta[sel] / (m.kappa_300 * 0.01)
        return out

    def T_to_theta(self, T: np.ndarray, nonlinear: bool = True) -> np.ndarray:
        out = np.empty(self.n_unknowns)
        for mname in set(self.unk_mat.tolist()):
            sel = self.unk_mat == mname
            m = self.g.materials[mname]
            if nonlinear:
                out[sel] = theta300(m, T[sel]) * (m.kappa_300 * 0.01)
            else:
                out[sel] = (T[sel] - 300.0) * (m.kappa_300 * 0.01)
        return out

    def _dT_dTheta(self, Theta: np.ndarray, idx: np.ndarray, nonlinear: bool) -> np.ndarray:
        kap = self._kap300(idx)
        if not nonlinear:
            return 1.0 / kap
        T = self.theta_to_T(Theta)[idx]
        al = np.array([self.g.materials[m].alpha for m in self.unk_mat[idx]])
        return 1.0 / (kap * (T / 300.0) ** (-al))

    def solve(
        self,
        node_power: np.ndarray,
        bcs: list[ThermalBC],
        nonlinear: bool = True,
        tol: float = 1e-11,
        max_iter: int = 60,
    ) -> dict:
        """Solve the steady heat equation.

        node_power: heat [W per cm width] deposited at each thermal unknown.
        nonlinear=False forces constant kappa = kappa(300 K) (for analytic checks).
        """
        N = self.n_unknowns
        P = np.asarray(node_power, dtype=np.float64)
        dirich = np.zeros(N, dtype=bool)
        Theta_bc = np.zeros(N)
        robin: list[ThermalBC] = []
        for bc in bcs:
            if bc.kind == "dirichlet":
                dirich[bc.nodes] = True
                Theta_bc[bc.nodes] = self.T_to_theta(np.full(N, bc.T0), nonlinear)[bc.nodes]
            elif bc.kind == "robin":
                robin.append(bc)
            else:
                raise ValueError(bc.kind)
        if not np.any(dirich) and not robin:
            raise ValueError("thermal problem needs at least one Dirichlet or Robin boundary")

        multi = len(set(self.g.cell_mat.ravel().tolist())) > 1
        if multi:
            # The absolute Kirchhoff potential is discontinuous across material interfaces
            # (different kappa references), so multi-material grids are solved in T by Picard.
            T, it = self._picard(P, bcs, dirich, tol, max_iter, nonlinear=nonlinear, robin=robin)
            return {"T": T, "Theta": self.T_to_theta(T, True), "iterations": it}
        u, v = self.e_u, self.e_v
        G = self.e_G
        rows = np.concatenate([u, v, u, v])
        cols = np.concatenate([u, v, v, u])
        vals = np.concatenate([G, G, -G, -G])
        A = sparse.coo_matrix((vals, (rows, cols)), shape=(N, N)).tocsr()
        dset = np.where(dirich)[0]

        it = 0
        if not robin and not self.tbr_pairs:
            F = P.copy()
            Acsc = A.tocsc()
            for k in dset:
                F -= Acsc.getcol(int(k)).toarray().ravel() * Theta_bc[k]
            M = A.tolil()
            ds = set(dset.tolist())
            for r in range(N):
                if r in ds:
                    F[r] = Theta_bc[r]
                    M.rows[r] = [int(r)]
                    M.data[r] = [1.0]
                else:
                    for j, c in enumerate(M.rows[r]):
                        if c in ds:
                            M.data[r][j] = 0.0
            Theta = spsolve(M.tocsc(), F)
            it = 1
        else:
            Theta = np.where(dirich, Theta_bc, 0.0)
            for it in range(1, max_iter + 1):
                Tall = self.theta_to_T(Theta, nonlinear)
                F = A @ Theta - P
                J = A.tolil()
                for kl, ku, w, r_cm in self.tbr_pairs:
                    q = w * (Tall[kl] - Tall[ku]) / r_cm
                    F[kl] += q
                    F[ku] -= q
                    dl = self._dT_dTheta(Theta, np.array([kl]), nonlinear)[0]
                    du = self._dT_dTheta(Theta, np.array([ku]), nonlinear)[0]
                    gg = w / r_cm
                    J[kl, kl] += gg * dl; J[kl, ku] -= gg * du
                    J[ku, kl] -= gg * dl; J[ku, ku] += gg * du
                for bc in robin:
                    r_cm = bc.r_ext * 1e4
                    q = bc.lengths * (Tall[bc.nodes] - bc.T0) / r_cm
                    np.add.at(F, bc.nodes, q)
                    dd = self._dT_dTheta(Theta, bc.nodes, nonlinear)
                    for k, l, d in zip(bc.nodes, bc.lengths, dd):
                        J[k, k] += l / r_cm * d
                for k in dset:
                    F[k] = Theta[k] - Theta_bc[k]
                    J.rows[k] = [int(k)]
                    J.data[k] = [1.0]
                d = spsolve(J.tocsc(), -F)
                Theta = Theta + d
                if np.max(np.abs(d)) < tol * max(1.0, np.max(np.abs(Theta))):
                    break
        T = self.theta_to_T(Theta, nonlinear)
        return {"T": T, "Theta": Theta, "iterations": it}

    def _edge_conductance_T(self, T: np.ndarray, nonlinear: bool) -> np.ndarray:
        """Edge conductance in temperature units: sum kappa_part(T_edge) w / d (vectorized)."""
        G = np.zeros(self.e_u.size)
        Tu_all = T[self.e_u]
        Tv_all = T[self.e_v]
        for pidx in range(self._max_parts):
            has = self._part_mask[:, pidx]
            if not np.any(has):
                continue
            w = self._part_w[:, pidx]
            for mname in self._part_mats_set[pidx]:
                sel = has & (self._part_mat[:, pidx] == mname)
                m = self.g.materials[mname]
                if nonlinear:
                    Tu = Tu_all[sel]
                    Tv = Tv_all[sel]
                    dT = Tu - Tv
                    big = np.abs(dT) > 1e-9 * np.maximum(Tu, Tv)
                    k = np.empty(Tu.size)
                    if np.any(big):
                        k[big] = m.kappa_300 * (theta300(m, Tu[big]) - theta300(m, Tv[big])) / dT[big]
                    if np.any(~big):
                        k[~big] = kappa_of_T(m, 0.5 * (Tu[~big] + Tv[~big]))
                else:
                    k = m.kappa_300
                G[sel] += k * 0.01 * w[sel]
        return G / self.e_d

    def _prepare_parts(self) -> None:
        self._max_parts = max(len(p) for p in self.e_parts)
        ne = len(self.e_parts)
        self._part_mask = np.zeros((ne, self._max_parts), dtype=bool)
        self._part_w = np.zeros((ne, self._max_parts))
        self._part_mat = np.empty((ne, self._max_parts), dtype=object)
        self._part_mat[:] = ""
        for e, parts in enumerate(self.e_parts):
            for j, (mat, w) in enumerate(parts):
                self._part_mask[e, j] = True
                self._part_w[e, j] = w
                self._part_mat[e, j] = mat
        self._part_mats_set = [set(self._part_mat[self._part_mask[:, j], j].tolist()) for j in range(self._max_parts)]

    def _picard(self, P, bcs, dirich, tol, max_iter, nonlinear=True, robin=()):
        """Picard iteration in T (multi-material grids), with TBR links and Robin boundaries."""
        N = self.n_unknowns
        Tbc = np.full(N, 300.0)
        for bc in bcs:
            if bc.kind == "dirichlet":
                Tbc[bc.nodes] = bc.T0
        T = Tbc.copy()
        dset = np.where(dirich)[0]
        u, v = self.e_u, self.e_v
        it = 0
        for it in range(1, max_iter + 1):
            G = self._edge_conductance_T(T, nonlinear)
            rows = [u, v, u, v]
            cols = [u, v, v, u]
            vals = [G, G, -G, -G]
            F = P.copy()
            for kl, ku, w, r_cm in self.tbr_pairs:
                g = w / r_cm
                rows.append(np.array([kl, ku, kl, ku])); cols.append(np.array([kl, ku, ku, kl]))
                vals.append(np.array([g, g, -g, -g]))
            for bc in robin:
                g = bc.lengths / (bc.r_ext * 1e4)
                rows.append(bc.nodes); cols.append(bc.nodes); vals.append(g)
                np.add.at(F, bc.nodes, g * bc.T0)
            A = sparse.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                                  shape=(N, N)).tocsc()
            A, F = _apply_dirichlet_T(A, F, dset, Tbc)
            Tn = spsolve(A, F)
            err = np.max(np.abs(Tn - T))
            T = Tn
            if not nonlinear or err < tol * max(1.0, np.max(np.abs(T - 300.0))):
                break
        return T, it

    def geometric_T(self, T: np.ndarray, side: str = "upper") -> np.ndarray:
        idx = self.upper if side == "upper" else self.lower
        return T[idx].reshape(self.g.ny, self.g.nx)

    def deposit_device_power(self, dev_power: np.ndarray, dev_map: np.ndarray) -> np.ndarray:
        """Map device-node heat [W/cm] to thermal unknowns (upper side of a split interface)."""
        P = np.zeros(self.n_unknowns)
        np.add.at(P, self.upper[dev_map], dev_power)
        return P

# --------------------------------------------------------------------------------------
# Heat generation from a drift-diffusion solution
# --------------------------------------------------------------------------------------


def edge_currents_and_qfl(solver, psi, n, p):
    """Edge currents [A/cm per cm width] and quasi-Fermi drops on semiconductor edges.

    Boltzmann: n = n_i,ref exp((psi + V_n - phi_n)/V_T), p = n_i,ref exp((phi_p - psi - V_p)/V_T),
    so phi_n = psi + V_n - V_T ln(n/n_i,ref), phi_p = psi + V_p + V_T ln(p/n_i,ref).
    Fermi-Dirac adds the degeneracy correction ln(gamma).
    Returns (eu, ev, In_uv, Ip_uv, dphi_n, dphi_p) with dphi = phi_v - phi_u.
    """
    from simtcad.device.physics import bernoulli

    vt = solver.V_T
    eu, ev, ed = solver.si_edge_u, solver.si_edge_v, solver.si_edge_d
    ew_n, ew_p = solver.si_edge_w_n, solver.si_edge_w_p
    mu_n_e, mu_p_e = solver._edge_mobilities(psi, n=n, p=p)
    ln_gn = np.zeros(solver.n_nodes)
    ln_gp = np.zeros(solver.n_nodes)
    if solver._use_fermi:
        from simtcad.device.statistics import degeneracy_quantities
        si = solver.si_nodes
        _, gn, _, _, _ = degeneracy_quantities(n[si], solver.node_Nc[si])
        _, gp, _, _, _ = degeneracy_quantities(p[si], solver.node_Nv[si])
        ln_gn[si] = gn
        ln_gp[si] = gp
    delta_n = (psi[ev] - psi[eu] + solver.si_edge_dVn) / vt + (ln_gn[ev] - ln_gn[eu])
    delta_p = (psi[ev] - psi[eu] + solver.si_edge_dVp) / vt - (ln_gp[ev] - ln_gp[eu])
    In = (ew_n * Q_E * mu_n_e * vt / ed) * (bernoulli(delta_n) * n[ev] - bernoulli(-delta_n) * n[eu])
    Ip = (ew_p * Q_E * mu_p_e * vt / ed) * (bernoulli(delta_p) * p[eu] - bernoulli(-delta_p) * p[ev])
    ni_ref = max(solver.ref_mat.ni, 1e-200)
    floor = 1e-100
    phi_n = psi + solver.V_n - vt * (np.log(np.maximum(n, floor) / ni_ref) + ln_gn)
    phi_p = psi + solver.V_p + vt * (np.log(np.maximum(p, floor) / ni_ref) + ln_gp)
    return eu, ev, In, Ip, phi_n[ev] - phi_n[eu], phi_p[ev] - phi_p[eu]


def joule_heat(solver, result, recombination: bool = False, lattice_T: float | None = None) -> dict:
    """Nodal heat generation [W/cm] from Joule heating (and optionally recombination heat).

    Edge dissipation P_uv = -I_n,uv * (phi_n,v - phi_n,u) - I_p,uv * (phi_p,v - phi_p,u) is split
    equally between the two edge nodes (Wachutka 1990, Joule part with quasi-Fermi driving forces).
    """
    psi = result.psi.ravel()
    n = result.n.ravel()
    p = result.p.ravel()
    eu, ev, In, Ip, dphin, dphip = edge_currents_and_qfl(solver, psi, n, p)
    # currents below the numerical noise floor carry no meaningful dissipation
    P_e = -(In * dphin + Ip * dphip)
    P_node = np.zeros(solver.n_nodes)
    np.add.at(P_node, eu, 0.5 * P_e)
    np.add.at(P_node, ev, 0.5 * P_e)
    out = {"joule_edge": P_e, "joule_total": float(np.sum(P_e)), "negative_edges": int(np.count_nonzero(P_e < 0))}
    P_rec = np.zeros(solver.n_nodes)
    if recombination and solver.config.enable_srh:
        from simtcad.device.physics import srh_recombination_arrays
        si = solver.si_nodes
        R = srh_recombination_arrays(n[si], p[si], solver.node_ni[si], solver.node_tau_n[si],
                                     solver.node_tau_p[si])[0]
        T = 300.0 if lattice_T is None else lattice_T
        Eg = solver.node_Eg[si]
        # recombination volume: use the carrier control volumes
        vol = solver.vol_semi[si]
        P_rec[si] = Q_E * R * vol * (Eg + 3.0 * K_B * T / Q_E)
    out["recombination_node"] = P_rec
    out["recombination_total"] = float(np.sum(P_rec))
    out["node_power"] = P_node + P_rec
    # electrical power delivered through the contacts: sum_c I_c V_c
    pw = 0.0
    for name, c in solver.mesh.contacts.items():
        if c.kind == "ohmic":
            pw += result.currents.get(name, 0.0) * float(result.biases.get(name, 0.0))
    out["contact_power"] = float(pw / solver.mesh.width)
    return out


# --------------------------------------------------------------------------------------
# Electrothermal coupling (Gummel-type block iteration)
# --------------------------------------------------------------------------------------

import copy as _copy


def mesh_at_temperature(mesh, T: float):
    """Shallow copy of a mesh whose region materials are rebuilt at lattice temperature T."""
    from simtcad.materials import algan_material, aln_material, gan_material, silicon_material, sin_material, sio2_material

    m2 = _copy.copy(mesh)
    if not mesh.region_materials:
        return m2
    new = {}
    for rid, mat in mesh.region_materials.items():
        nm = mat.name.lower()
        if nm.startswith("al") and nm.endswith("n") and nm != "aln":
            new[rid] = algan_material(mat.al_fraction, T=T)
        elif nm == "aln":
            new[rid] = aln_material(T=T)
        elif "gan" in nm:
            new[rid] = gan_material(T=T, mu_2deg=mat.mu_2deg, E_A=mat.E_A if mat.E_A > 0 else 0.17)
        elif nm in ("silicon", "si"):
            # Si: Varshni band gap (Varshni 1967) and n_i(T) with T^(3/2) DOS scaling
            vt = K_B * T / Q_E
            Eg = 1.17 - 4.73e-4 * T * T / (T + 636.0)
            Eg300 = 1.17 - 4.73e-4 * 300.0 ** 2 / (300.0 + 636.0)
            ni = 1.0e10 * (T / 300.0) ** 1.5 * math.exp(-Eg / (2 * vt) + Eg300 / (2 * 0.025851999786435535))
            new[rid] = silicon_material(params=MaterialParams(T=T, ni=ni, Eg=Eg))
        elif nm in ("sio2",):
            new[rid] = sio2_material(T=T)
        elif nm in ("sin", "si3n4"):
            new[rid] = sin_material(T=T)
        else:
            new[rid] = mat
    m2.region_materials = new
    return m2


@dataclass
class ElectrothermalConfig:
    T_ambient: float = 300.0
    mobility_exponent: float = 1.5     # mu(T) = mu(300) (T/300)^(-gamma); GaN 2DEG phonon scattering ~T^-1.5
    coupling: str = "local"           # local (edge T) | uniform (power-weighted T)
    update_statistics: bool = True    # rebuild V_T, n_i, E_g at the (power-weighted) lattice temperature
    max_outer: int = 40
    tol_T: float = 1e-3               # K
    relaxation: float = 1.0
    recombination_heat: bool = False
    substrate: str | None = "sic"
    substrate_thickness_cm: float = 100e-4
    tbr_m2K_W: float = TBR_GAN_SUBSTRATE
    lateral_margin_cm: float = 0.0
    bottom_bc: str = "dirichlet"      # dirichlet | robin
    r_ext_m2K_W: float = 0.0
    nonlinear_kappa: bool = True


class ElectrothermalDevice:
    """Self-consistent drift-diffusion + lattice heat by Gummel block iteration.

    Coupled electrothermal I-V predictions are unvalidated against literature.

    Outer loop: T(x, y) -> temperature-dependent mobility (edge-local power law), and
    V_T, n_i, E_g at the dissipation-weighted lattice temperature -> DD solve -> Joule heat
    -> heat equation on the device + substrate grid (with TBR) -> T.
    """

    def __init__(self, mesh, solver_config=None, config: ElectrothermalConfig | None = None) -> None:
        from simtcad.device.solver2d import DeviceSolver2D, SolverConfig

        self.mesh = mesh
        self.solver_config = solver_config or SolverConfig()
        self.cfg = config or ElectrothermalConfig()
        self.grid, self.dev_map = thermal_grid_from_device(
            mesh, substrate=self.cfg.substrate, substrate_thickness_cm=self.cfg.substrate_thickness_cm,
            tbr_m2K_W=self.cfg.tbr_m2K_W, lateral_margin_cm=self.cfg.lateral_margin_cm)
        self.thermal = ThermalSolver(self.grid)
        b, lb = self.thermal.boundary_nodes("bottom")
        if self.cfg.bottom_bc == "robin":
            self.bcs = [ThermalBC(b, "robin", self.cfg.T_ambient, self.cfg.r_ext_m2K_W, lb)]
        else:
            self.bcs = [ThermalBC(b, "dirichlet", self.cfg.T_ambient)]
        self.T_dev = np.full(mesh.n_nodes, self.cfg.T_ambient)
        self.T_thermal = None
        self.solver = None
        self.solver_T = None
        self._base_mu = None
        self.biases: dict[str, float] = {k: 0.0 for k in mesh.contacts}
        self.state = None

    # -- electrical -----------------------------------------------------------------
    def _make_solver(self, T_stat: float):
        from simtcad.device.solver2d import DeviceSolver2D
        mesh = mesh_at_temperature(self.mesh, T_stat) if self.cfg.update_statistics else self.mesh
        s = DeviceSolver2D(mesh, config=_copy.copy(self.solver_config))
        self._base_mu = (s.mu_n_low.copy(), s.mu_p_low.copy())
        return s

    def _apply_mobility(self, s) -> None:
        g = self.cfg.mobility_exponent
        eu, ev = s.si_edge_u, s.si_edge_v
        if self.cfg.coupling == "local":
            Te = 0.5 * (self.T_dev[eu] + self.T_dev[ev])
        else:
            Te = np.full(eu.size, self.T_eff)
        f = (Te / 300.0) ** (-g)
        s.mu_n_low = self._base_mu[0] * f
        s.mu_p_low = self._base_mu[1] * f

    def solve_equilibrium(self):
        self.T_eff = self.cfg.T_ambient
        self.solver = self._make_solver(self.cfg.T_ambient)
        self.solver_T = self.cfg.T_ambient
        return self.solver.solve_equilibrium()

    def solve_bias(self, biases: dict[str, float], isothermal: bool = False) -> dict:
        if self.solver is None:
            self.solve_equilibrium()
        b = dict(self.biases)
        b.update({k: float(v) for k, v in biases.items()})
        self.biases = b
        if isothermal:
            self.T_dev[:] = self.cfg.T_ambient
        hist = []
        T_prev = self.T_dev.copy()
        res = None
        for outer in range(1, self.cfg.max_outer + 1):
            # dissipation-weighted temperature for statistics
            if self.state is not None and not isothermal:
                h0 = joule_heat(self.solver, self.state)
                w = np.maximum(h0["node_power"], 0.0)
                T_stat = float(np.sum(w * self.T_dev) / np.sum(w)) if np.sum(w) > 0 else self.cfg.T_ambient
            else:
                T_stat = self.cfg.T_ambient
            if self.cfg.update_statistics and abs(T_stat - self.solver_T) > 0.05:
                # ramp the statistics temperature in small steps; a large jump of V_T / n_i
                # between solver instances can make the copied state diverge
                step = 4.0
                nstep = max(1, int(np.ceil(abs(T_stat - self.solver_T) / step)))
                for Ts in np.linspace(self.solver_T, T_stat, nstep + 1)[1:]:
                    old = self.solver
                    self.solver = self._make_solver(float(Ts))
                    self.solver_T = float(Ts)
                    self.solver.psi = old.psi.copy(); self.solver.n = old.n.copy(); self.solver.p = old.p.copy()
                    self.solver._initialized = True
                    self._apply_mobility(self.solver)
                    rr = self.solver.solve_bias(b)
                    if rr.converged:
                        self.state = rr
            self._apply_mobility(self.solver)
            res = self.solver.solve_bias(b)
            if not res.converged and self.state is not None:
                # retry from the last converged state
                self.solver.psi = self.state.psi.ravel().copy()
                self.solver.n = self.state.n.ravel().copy()
                self.solver.p = self.state.p.ravel().copy()
                res = self.solver.solve_bias(b)
            # A non-converged DD solve is reported as such (previously the last converged
            # state was silently substituted, which froze Id-Vd curves at the last good bias).
            self.state = res
            h = joule_heat(self.solver, res, recombination=self.cfg.recombination_heat)
            if isothermal:
                hist.append(self.cfg.T_ambient)
                break
            P = self.thermal.deposit_device_power(h["node_power"], self.dev_map)
            tr = self.thermal.solve(P, self.bcs, nonlinear=self.cfg.nonlinear_kappa)
            self.T_thermal = tr["T"]
            Tg = self.thermal.geometric_T(tr["T"], "upper").ravel()
            T_new = Tg[self.dev_map]
            T_rel = T_prev + self.cfg.relaxation * (T_new - T_prev)
            dT = float(np.max(np.abs(T_rel - T_prev)))
            self.T_dev = T_rel
            T_prev = T_rel.copy()
            hist.append(float(np.max(T_new)))
            if dT < self.cfg.tol_T:
                break
        cur = dict(res.currents)
        return {
            "result": res, "currents": cur, "T_peak": float(np.max(self.T_dev)),
            "T_device": self.T_dev.copy(), "outer_iterations": outer, "history": hist,
            "heat": h, "converged": bool(res.converged), "biases": dict(b),
        }
