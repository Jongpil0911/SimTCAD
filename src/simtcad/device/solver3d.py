"""3D Finite-Volume (Voronoi Box-Integration) coupled Poisson + Drift-Diffusion device solver.

Features:
  - 3D tensor-product hexahedral mesh with exact Voronoi box control volumes and edge face areas
  - Scharfetter-Gummel edge flux discretization in x, y, and z for electrons and holes
  - Silicon + SiO2 multi-region support (Poisson-only in oxide, exact flux continuity at interfaces)
  - Exact sparse 3D analytical Jacobian with Bank-Rose / damped Newton-Raphson
  - Reuses 2D physics models from simtcad.device.physics: SRH, Auger, Caughey-Thomas, Canali
  - Linear solver selection: PARDISO (pypardiso) if available else SciPy SuperLU, plus iterative
    GMRES+ILU / BiCGSTAB+ILU for large 3D meshes
  - Equilibrium Poisson initialization + quasi-stationary bias continuation with adaptive step-halving
"""

from __future__ import annotations

from dataclasses import dataclass, field
import time
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from simtcad.constants import Q_E, MaterialParams
from simtcad.materials import silicon_material
from simtcad.device.linsolve import backend_available, normalize_backend, solve_linear
from simtcad.device.statistics import (
    auger_recombination_fd,
    degeneracy_quantities,
    fermi_half,
    fermi_mhalf,
    normalize_statistics,
    scharfetter_gummel_fd_edges,
    srh_recombination_fd,
)
from simtcad.device.physics import (
    auger_recombination,
    bernoulli,
    bernoulli_deriv,
    canali_mobility,
    caughey_thomas_mobility,
    srh_recombination,
)
from simtcad.geom.mesh2d import RegionType
from simtcad.geom.mesh3d import Mesh3D


def resolve_default_3d_linear_solver(requested: str = "auto") -> str:
    """Select PARDISO if available when requested == "auto", else SciPy SuperLU."""
    if requested.strip().lower() == "auto":
        ok, _ = backend_available("pardiso")
        return "pardiso" if ok else "superlu"
    return normalize_backend(requested)


@dataclass
class SolverConfig3D:
    """Numerical and physical model options for DeviceSolver3D."""

    mobility_model: str = "caughey_thomas"  # "constant" | "caughey_thomas" | "canali"
    enable_srh: bool = True
    enable_auger: bool = False
    max_newton_iter: int = 60
    psi_tol: float = 1e-8           # [V] max potential update tolerance
    rel_carrier_tol: float = 1e-6   # relative carrier update tolerance
    res_tol: float = 1e-10          # scaled residual norm tolerance
    max_psi_step_vt: float = 6.0    # Bank-Rose damping threshold in units of V_T
    verbose: bool = False
    linear_solver: str = "auto"     # auto (pardiso->superlu) | superlu | pardiso | umfpack | gmres_ilu | bicgstab_ilu
    linear_rtol: float = 1e-10      # relative tolerance for iterative backends
    linear_maxiter: int = 80        # GMRES restart cycles / BiCGSTAB budget unit
    adaptive_step_max_depth: int = 4  # max recursive bias-step halvings on non-convergence
    statistics: str = "boltzmann"     # "boltzmann" (default) | "fermi"


@dataclass
class SolverResult3D:
    """Solution state at a single 3D DC bias point."""

    biases: dict[str, float]
    psi: np.ndarray                 # shape (nz, ny, nx) electrostatic potential [V]
    n: np.ndarray                   # shape (nz, ny, nx) electron concentration [cm^-3]
    p: np.ndarray                   # shape (nz, ny, nx) hole concentration [cm^-3]
    currents: dict[str, float]      # contact currents [A] (full 3D integrated current)
    converged: bool
    iterations: int
    residual_norm: float
    mesh: Mesh3D = field(repr=False)

    def to_vtk(self, path, *, length_unit: str = "um", extrude_um=None, extrude_layers: int = 1):
        """Export this bias point to VTK XML (.vtu or .vts) for ParaView.

        See simtcad.io.vtk_export for the list of written point-data arrays.
        """
        from simtcad.io.vtk_export import export_vtk as _export_vtk_rich

        return _export_vtk_rich(self, path, length_unit=length_unit,
                                extrude_um=extrude_um, extrude_layers=extrude_layers)



class DeviceSolver3D:
    """Coupled 3D FVM Poisson + Drift-Diffusion solver."""

    def __init__(
        self,
        mesh: Mesh3D,
        mat: MaterialParams | None = None,
        config: SolverConfig3D | None = None,
    ) -> None:
        self.mesh = mesh
        self.mat = mat or MaterialParams()
        self.config = config or SolverConfig3D()
        self._statistics = normalize_statistics(self.config.statistics)
        self._use_fermi = self._statistics == "fermi"
        _rmat = silicon_material(T=self.mat.T, params=self.mat)
        self._Nc = _rmat.Nc
        self._Nv = _rmat.Nv

        self.n_nodes = mesh.n_nodes
        self.is_si = mesh.node_is_silicon()
        self.vol_si = mesh.silicon_control_volume()
        self.net_dop = mesh.net_doping.ravel().astype(np.float64)
        self.tot_dop = mesh.total_doping.ravel().astype(np.float64)

        self._build_edges()
        self._compute_low_field_mobility()

        self.si_nodes = np.where(self.is_si)[0]
        self.n_si = int(self.si_nodes.size)
        self.node_to_si = np.full(self.n_nodes, -1, dtype=np.int64)
        self.node_to_si[self.si_nodes] = np.arange(self.n_si, dtype=np.int64)
        self.n_dof = self.n_nodes + 2 * self.n_si

        self.N_scale = float(max(np.max(np.abs(self.net_dop[self.is_si])), 1.0e15))
        self.V_T = self.mat.V_T

        self._precompute_contact_masks()

        self._linear_backend = resolve_default_3d_linear_solver(self.config.linear_solver)
        self.linear_solve_count = 0
        self.linear_solve_time_s = 0.0

        self.psi = np.zeros(self.n_nodes, dtype=np.float64)
        self.n = np.zeros(self.n_nodes, dtype=np.float64)
        self.p = np.zeros(self.n_nodes, dtype=np.float64)
        self._last_biases: dict[str, float] = {name: 0.0 for name in self.mesh.contacts}
        self._initialized = False

    @property
    def linear_backend(self) -> str:
        return self._linear_backend

    def _linsolve(self, J: sparse.spmatrix, rhs: np.ndarray) -> np.ndarray:
        """Solve the 3D Newton linear system using the configured backend."""
        self.linear_solve_count += 1
        t0 = time.perf_counter()
        try:
            if self._linear_backend == "superlu":
                return spsolve(J.tocsc(), rhs)
            return solve_linear(
                J,
                rhs,
                self._linear_backend,
                rtol=self.config.linear_rtol,
                maxiter=self.config.linear_maxiter,
            )
        finally:
            self.linear_solve_time_s += time.perf_counter() - t0

    def _build_edges(self) -> None:
        """Vectorized construction of 3D undirected x, y, z edges with Voronoi face areas."""
        m = self.mesh
        nx, ny, nz = m.nx, m.ny, m.nz
        dx = np.diff(m.x)
        dy = np.diff(m.y)
        dz = np.diff(m.z)

        eps_cell = np.where(m.cell_region == RegionType.SILICON, self.mat.eps_si, self.mat.eps_ox)
        is_si_cell = m.cell_region == RegionType.SILICON

        iz_arr = np.arange(nz, dtype=np.int64)
        iy_arr = np.arange(ny, dtype=np.int64)
        ix_arr = np.arange(nx, dtype=np.int64)

        # --- X-directed edges: (iz, iy, ix) <-> (iz, iy, ix+1) ---
        u_x = (
            (iz_arr[:, None, None] * ny + iy_arr[None, :, None]) * nx
            + ix_arr[:-1][None, None, :]
        ).ravel()
        v_x = u_x + 1
        d_x = np.broadcast_to(dx[None, None, :], (nz, ny, nx - 1)).ravel()

        area_yz = 0.25 * dz[:, None, None] * dy[None, :, None]
        eps_yz = eps_cell * area_yz
        si_yz = np.where(is_si_cell, area_yz, 0.0)
        ew_x = np.zeros((nz, ny, nx - 1), dtype=np.float64)
        sw_x = np.zeros((nz, ny, nx - 1), dtype=np.float64)
        for oz in (0, 1):
            for oy in (0, 1):
                ew_x[oz : nz - 1 + oz, oy : ny - 1 + oy, :] += eps_yz
                sw_x[oz : nz - 1 + oz, oy : ny - 1 + oy, :] += si_yz

        # --- Y-directed edges: (iz, iy, ix) <-> (iz, iy+1, ix) ---
        u_y = (
            (iz_arr[:, None, None] * ny + iy_arr[:-1][None, :, None]) * nx
            + ix_arr[None, None, :]
        ).ravel()
        v_y = u_y + nx
        d_y = np.broadcast_to(dy[None, :, None], (nz, ny - 1, nx)).ravel()

        area_xz = 0.25 * dz[:, None, None] * dx[None, None, :]
        eps_xz = eps_cell * area_xz
        si_xz = np.where(is_si_cell, area_xz, 0.0)
        ew_y = np.zeros((nz, ny - 1, nx), dtype=np.float64)
        sw_y = np.zeros((nz, ny - 1, nx), dtype=np.float64)
        for oz in (0, 1):
            for ox in (0, 1):
                ew_y[oz : nz - 1 + oz, :, ox : nx - 1 + ox] += eps_xz
                sw_y[oz : nz - 1 + oz, :, ox : nx - 1 + ox] += si_xz

        # --- Z-directed edges: (iz, iy, ix) <-> (iz+1, iy, ix) ---
        u_z = (
            (iz_arr[:-1][:, None, None] * ny + iy_arr[None, :, None]) * nx
            + ix_arr[None, None, :]
        ).ravel()
        v_z = u_z + (ny * nx)
        d_z = np.broadcast_to(dz[:, None, None], (nz - 1, ny, nx)).ravel()

        area_xy = 0.25 * dy[None, :, None] * dx[None, None, :]
        eps_xy = eps_cell * area_xy
        si_xy = np.where(is_si_cell, area_xy, 0.0)
        ew_z = np.zeros((nz - 1, ny, nx), dtype=np.float64)
        sw_z = np.zeros((nz - 1, ny, nx), dtype=np.float64)
        for oy in (0, 1):
            for ox in (0, 1):
                ew_z[:, oy : ny - 1 + oy, ox : nx - 1 + ox] += eps_xy
                sw_z[:, oy : ny - 1 + oy, ox : nx - 1 + ox] += si_xy

        self.edge_u = np.concatenate([u_x, u_y, u_z])
        self.edge_v = np.concatenate([v_x, v_y, v_z])
        self.edge_d = np.concatenate([d_x, d_y, d_z])
        self.edge_eps_w = np.concatenate([ew_x.ravel(), ew_y.ravel(), ew_z.ravel()])
        self.edge_si_w = np.concatenate([sw_x.ravel(), sw_y.ravel(), sw_z.ravel()])
        self.edge_pois_coeff = self.edge_eps_w / self.edge_d

        si_e = self.edge_si_w > 0.0
        self.si_edge_u = self.edge_u[si_e]
        self.si_edge_v = self.edge_v[si_e]
        self.si_edge_d = self.edge_d[si_e]
        self.si_edge_w = self.edge_si_w[si_e]

    def _compute_low_field_mobility(self) -> None:
        if self.config.mobility_model == "constant":
            n_e = self.si_edge_u.size
            self.mu_n_low = np.full(n_e, self.mat.mu_n0, dtype=np.float64)
            self.mu_p_low = np.full(n_e, self.mat.mu_p0, dtype=np.float64)
        else:
            N_edge = 0.5 * (self.tot_dop[self.si_edge_u] + self.tot_dop[self.si_edge_v])
            self.mu_n_low, self.mu_p_low = caughey_thomas_mobility(N_edge, self.mat)

    def _edge_mobilities(self, psi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.config.mobility_model == "canali":
            E_edge = np.abs(psi[self.si_edge_v] - psi[self.si_edge_u]) / self.si_edge_d
            return canali_mobility(self.mu_n_low, self.mu_p_low, E_edge, self.mat)
        return self.mu_n_low, self.mu_p_low

    def _precompute_contact_masks(self) -> None:
        ni = self.mat.ni
        vt = self.V_T
        C = self.net_dop
        self._ec0 = vt * float(np.log(self._Nc / ni))
        self._ev0 = -vt * float(np.log(self._Nv / ni))
        psi_g = vt * np.arcsinh(0.5 * C / ni)
        if self._use_fermi:
            Nc, Nv = self._Nc, self._Nv
            for _ in range(40):
                en = np.clip((psi_g - self._ec0) / vt, -200.0, 500.0)
                ep = np.clip((self._ev0 - psi_g) / vt, -200.0, 500.0)
                n_l = Nc * fermi_half(en)
                p_l = Nv * fermi_half(ep)
                f = p_l - n_l + C
                df = -(Nc * fermi_mhalf(en) + Nv * fermi_mhalf(ep)) / vt
                step = np.clip(np.where(np.abs(df) > 1e-200, -f / df, 0.0), -5.0 * vt, 5.0 * vt)
                psi_g = psi_g + step
                if float(np.max(np.abs(step))) < 1e-12:
                    break
            self.psi_eq_neutral = psi_g
            self.n_eq_neutral = Nc * fermi_half(np.clip((psi_g - self._ec0) / vt, -200.0, 500.0))
            self.p_eq_neutral = Nv * fermi_half(np.clip((self._ev0 - psi_g) / vt, -200.0, 500.0))
        else:
            self.psi_eq_neutral = psi_g
            half_c = 0.5 * np.abs(C)
            rad = np.sqrt(half_c * half_c + ni * ni)
            self.n_eq_neutral = np.where(C >= 0.0, half_c + rad, (ni * ni) / (half_c + rad))
            self.p_eq_neutral = np.where(C <= 0.0, half_c + rad, (ni * ni) / (half_c + rad))

        self.ohmic_node_mask = np.zeros(self.n_nodes, dtype=bool)
        self.gate_node_mask = np.zeros(self.n_nodes, dtype=bool)
        for c in self.mesh.contacts.values():
            if c.kind == "ohmic":
                self.ohmic_node_mask[c.node_indices] = True
            elif c.kind == "gate":
                self.gate_node_mask[c.node_indices] = True
        self.psi_dirichlet_mask = self.ohmic_node_mask | self.gate_node_mask

    def _contact_dirichlet_values(
        self, biases: dict[str, float]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        psi_bc = np.zeros(self.n_nodes, dtype=np.float64)
        n_bc = self.n_eq_neutral.copy()
        p_bc = self.p_eq_neutral.copy()
        for name, c in self.mesh.contacts.items():
            vb = float(biases.get(name, 0.0))
            if c.kind == "ohmic":
                psi_bc[c.node_indices] = self.psi_eq_neutral[c.node_indices] + vb
            elif c.kind == "gate":
                psi_bc[c.node_indices] = vb - c.workfunction_shift
        return psi_bc, n_bc, p_bc

    def solve_equilibrium(self, biases: dict[str, float] | None = None) -> SolverResult3D:
        """Solve nonlinear 3D Poisson equation at thermal equilibrium to initialize state."""
        biases = biases or {name: 0.0 for name in self.mesh.contacts}
        psi_bc, n_bc, p_bc = self._contact_dirichlet_values(biases)
        ni = self.mat.ni
        vt = self.V_T

        psi = np.where(self.is_si, self.psi_eq_neutral, 0.0)
        psi[self.psi_dirichlet_mask] = psi_bc[self.psi_dirichlet_mask]

        u, v, c = self.edge_u, self.edge_v, self.edge_pois_coeff
        rows = np.concatenate([u, v, u, v])
        cols = np.concatenate([u, v, v, u])
        vals = np.concatenate([c, c, -c, -c])
        L_pois = sparse.coo_matrix((vals, (rows, cols)), shape=(self.n_nodes, self.n_nodes)).tocsr()

        free_mask = ~self.psi_dirichlet_mask
        dir_idx = np.where(self.psi_dirichlet_mask)[0]
        L_coo = L_pois.tocoo()
        keep_L = ~self.psi_dirichlet_mask[L_coo.row]
        L_free_rows = L_coo.row[keep_L]
        L_free_cols = L_coo.col[keep_L]
        L_free_data = L_coo.data[keep_L]
        free_idx = np.where(free_mask)[0]

        converged = False
        res_norm = np.inf
        it = 0

        for it in range(1, self.config.max_newton_iter + 1):
            if self._use_fermi:
                en = np.clip((psi - self._ec0) / vt, -200.0, 500.0)
                ep = np.clip((self._ev0 - psi) / vt, -200.0, 500.0)
                n = np.where(self.is_si, self._Nc * fermi_half(en), 0.0)
                p = np.where(self.is_si, self._Nv * fermi_half(ep), 0.0)
                dn_dpsi = np.where(self.is_si, self._Nc * fermi_mhalf(en) / vt, 0.0)
                dp_dpsi = np.where(self.is_si, -self._Nv * fermi_mhalf(ep) / vt, 0.0)
                rho = Q_E * self.vol_si * (p - n + self.net_dop)
                drho_dpsi = Q_E * self.vol_si * (dp_dpsi - dn_dpsi)
            else:
                psi_clip = np.clip(psi / vt, -40.0, 40.0)
                n = np.where(self.is_si, ni * np.exp(psi_clip), 0.0)
                p = np.where(self.is_si, ni * np.exp(-psi_clip), 0.0)
                rho = Q_E * self.vol_si * (p - n + self.net_dop)
                drho_dpsi = -Q_E * self.vol_si * (p + n) / vt

            F = L_pois.dot(psi) - rho
            F[dir_idx] = psi[dir_idx] - psi_bc[dir_idx]

            j_rows = np.concatenate([L_free_rows, free_idx, dir_idx])
            j_cols = np.concatenate([L_free_cols, free_idx, dir_idx])
            j_vals = np.concatenate([L_free_data, -drho_dpsi[free_idx], np.ones(dir_idx.size)])
            J = sparse.coo_matrix((j_vals, (j_rows, j_cols)), shape=(self.n_nodes, self.n_nodes)).tocsr()

            dpsi = self._linsolve(J, -F)
            if float(np.max(np.abs(dpsi)) / vt) > 1.0:
                dpsi = np.sign(dpsi) * vt * np.log1p(np.abs(dpsi) / vt)

            psi = psi + dpsi
            psi[dir_idx] = psi_bc[dir_idx]
            res_norm = float(np.linalg.norm(F[free_mask], ord=np.inf)) if np.any(free_mask) else 0.0

            if float(np.max(np.abs(dpsi))) < self.config.psi_tol:
                converged = True
                break

        if self._use_fermi:
            n = np.where(self.is_si, self._Nc * fermi_half(np.clip((psi - self._ec0) / vt, -200.0, 500.0)), 0.0)
            p = np.where(self.is_si, self._Nv * fermi_half(np.clip((self._ev0 - psi) / vt, -200.0, 500.0)), 0.0)
        else:
            psi_clip = np.clip(psi / vt, -45.0, 45.0)
            n = np.where(self.is_si, ni * np.exp(psi_clip), 0.0)
            p = np.where(self.is_si, ni * np.exp(-psi_clip), 0.0)
        n[self.ohmic_node_mask] = n_bc[self.ohmic_node_mask]
        p[self.ohmic_node_mask] = p_bc[self.ohmic_node_mask]

        self.psi, self.n, self.p = psi, n, p
        self._last_biases = {name: float(biases.get(name, 0.0)) for name in self.mesh.contacts}
        self._initialized = True
        currents = self._compute_contact_currents(psi, n, p)
        shape = (self.mesh.nz, self.mesh.ny, self.mesh.nx)
        return SolverResult3D(
            biases=dict(self._last_biases),
            psi=psi.reshape(shape).copy(),
            n=n.reshape(shape).copy(),
            p=p.reshape(shape).copy(),
            currents=currents,
            converged=converged,
            iterations=it,
            residual_norm=res_norm,
            mesh=self.mesh,
        )

    def _solve_bias_once(self, biases: dict[str, float]) -> SolverResult3D:
        """Single coupled 3D Newton solve from current (self.psi, self.n, self.p)."""
        psi_bc, n_bc, p_bc = self._contact_dirichlet_values(biases)
        psi = self.psi.copy()
        n = self.n.copy()
        p = self.p.copy()

        psi[self.psi_dirichlet_mask] = psi_bc[self.psi_dirichlet_mask]
        n[self.ohmic_node_mask] = n_bc[self.ohmic_node_mask]
        p[self.ohmic_node_mask] = p_bc[self.ohmic_node_mask]

        vt = self.V_T
        Ns = self.N_scale
        n_nodes = self.n_nodes
        n_si = self.n_si
        n_dof = self.n_dof

        vol_ref = float(np.median(self.vol_si[self.is_si]))
        s_pois = 1.0 / (Q_E * Ns * vol_ref)
        D_ref = max(self.mat.mu_n0 * vt, 1.0)
        geom_ref = float(np.median(self.si_edge_w / self.si_edge_d))
        s_cont = 1.0 / (Q_E * D_ref * Ns * max(geom_ref, 1e-12))

        pu, pv, pc = self.edge_u, self.edge_v, self.edge_pois_coeff
        eu, ev, ed, ew = self.si_edge_u, self.si_edge_v, self.si_edge_d, self.si_edge_w
        eu_si = self.node_to_si[eu]
        ev_si = self.node_to_si[ev]

        si_nodes = self.si_nodes
        ohmic_si_idx = np.where(self.ohmic_node_mask[si_nodes])[0]
        dir_psi_idx = np.where(self.psi_dirichlet_mask)[0]

        off_n = n_nodes
        off_p = n_nodes + n_si
        dir_dof_mask = np.zeros(n_dof, dtype=bool)
        dir_dof_mask[dir_psi_idx] = True
        dir_dof_mask[off_n + ohmic_si_idx] = True
        dir_dof_mask[off_p + ohmic_si_idx] = True
        dir_dofs = np.where(dir_dof_mask)[0]
        dir_ones = np.ones(dir_dofs.size, dtype=np.float64)

        idx_n_all = off_n + np.arange(n_si)
        idx_p_all = off_p + np.arange(n_si)
        r_eu_n = off_n + eu_si
        r_ev_n = off_n + ev_si
        r_eu_p = off_p + eu_si
        r_ev_p = off_p + ev_si

        c_sc = pc * vt * s_pois
        q_vol_Ns = Q_E * self.vol_si[si_nodes] * Ns * s_pois
        rec_sc = Q_E * self.vol_si[si_nodes] * Ns * s_cont

        converged = False
        res_norm = np.inf
        it = 0

        for it in range(1, self.config.max_newton_iter + 1):
            mu_n_e, mu_p_e = self._edge_mobilities(psi)
            Dn_e = mu_n_e * vt
            Dp_e = mu_p_e * vt

            n_si_val = n[si_nodes]
            p_si_val = p[si_nodes]
            if self._use_fermi:
                Nc_a = np.full(n_si, self._Nc, dtype=np.float64)
                Nv_a = np.full(n_si, self._Nv, dtype=np.float64)
                _, ln_gn_si, gn_si, _, dlgn_si = degeneracy_quantities(n_si_val, Nc_a)
                _, ln_gp_si, gp_si, _, dlgp_si = degeneracy_quantities(p_si_val, Nv_a)
                z_e = np.zeros_like(ed)
                (
                    In_uv, dIn_dpsi_u, dIn_dpsi_v, dIn_dn_u, dIn_dn_v,
                    Ip_uv, dIp_dpsi_u, dIp_dpsi_v, dIp_dp_u, dIp_dp_v,
                ) = scharfetter_gummel_fd_edges(
                    psi[eu], psi[ev], n[eu], n[ev], p[eu], p[ev],
                    ln_gn_si[eu_si], ln_gn_si[ev_si], dlgn_si[eu_si], dlgn_si[ev_si],
                    ln_gp_si[eu_si], ln_gp_si[ev_si], dlgp_si[eu_si], dlgp_si[ev_si],
                    z_e, z_e, mu_n_e, mu_p_e, ew, ed, vt,
                )
            else:
                delta = (psi[ev] - psi[eu]) / vt
                Bp = bernoulli(delta)
                Bm = bernoulli(-delta)
                dBp = bernoulli_deriv(delta)
                dBm = bernoulli_deriv(-delta)
                kn = ew * Q_E * Dn_e / ed
                In_uv = kn * (Bp * n[ev] - Bm * n[eu])
                dIn_ddelta = kn * (dBp * n[ev] + dBm * n[eu])
                dIn_dpsi_v = dIn_ddelta / vt
                dIn_dpsi_u = -dIn_dpsi_v
                dIn_dn_v = kn * Bp
                dIn_dn_u = -kn * Bm
                kp = ew * Q_E * Dp_e / ed
                Ip_uv = kp * (Bp * p[eu] - Bm * p[ev])
                dIp_ddelta = kp * (dBp * p[eu] + dBm * p[ev])
                dIp_dpsi_v = dIp_ddelta / vt
                dIp_dpsi_u = -dIp_dpsi_v
                dIp_dp_u = kp * Bp
                dIp_dp_v = -kp * Bm

            R = np.zeros(n_si, dtype=np.float64)
            dR_dn = np.zeros(n_si, dtype=np.float64)
            dR_dp = np.zeros(n_si, dtype=np.float64)
            if self.config.enable_srh:
                if self._use_fermi:
                    ni_a = np.full(n_si, self.mat.ni)
                    r_s, drn_s, drp_s = srh_recombination_fd(
                        n_si_val, p_si_val, ni_a, np.full(n_si, self.mat.tau_n), np.full(n_si, self.mat.tau_p),
                        gn_si, gp_si, dlgn_si, dlgp_si,
                    )
                else:
                    r_s, drn_s, drp_s = srh_recombination(n_si_val, p_si_val, self.mat)
                R += r_s
                dR_dn += drn_s
                dR_dp += drp_s
            if self.config.enable_auger:
                if self._use_fermi:
                    ni_a = np.full(n_si, self.mat.ni)
                    r_a, drn_a, drp_a = auger_recombination_fd(
                        n_si_val, p_si_val, ni_a, np.full(n_si, self.mat.C_n), np.full(n_si, self.mat.C_p),
                        gn_si, gp_si, dlgn_si, dlgp_si,
                    )
                else:
                    r_a, drn_a, drp_a = auger_recombination(n_si_val, p_si_val, self.mat)
                R += r_a
                dR_dn += drn_a
                dR_dp += drp_a

            F_psi = np.zeros(n_nodes, dtype=np.float64)
            pois_flux = pc * (psi[pu] - psi[pv])
            np.add.at(F_psi, pu, pois_flux)
            np.add.at(F_psi, pv, -pois_flux)
            F_psi[si_nodes] -= Q_E * self.vol_si[si_nodes] * (p_si_val - n_si_val + self.net_dop[si_nodes])
            F_psi *= s_pois

            F_n = np.zeros(n_si, dtype=np.float64)
            np.add.at(F_n, eu_si, In_uv)
            np.add.at(F_n, ev_si, -In_uv)
            F_n -= Q_E * self.vol_si[si_nodes] * R
            F_n *= s_cont

            F_p = np.zeros(n_si, dtype=np.float64)
            np.add.at(F_p, eu_si, Ip_uv)
            np.add.at(F_p, ev_si, -Ip_uv)
            F_p += Q_E * self.vol_si[si_nodes] * R
            F_p *= s_cont

            F_psi[dir_psi_idx] = (psi[dir_psi_idx] - psi_bc[dir_psi_idx]) / vt
            F_n[ohmic_si_idx] = (n_si_val[ohmic_si_idx] - n_bc[si_nodes[ohmic_si_idx]]) / Ns
            F_p[ohmic_si_idx] = (p_si_val[ohmic_si_idx] - p_bc[si_nodes[ohmic_si_idx]]) / Ns

            F = np.concatenate([F_psi, F_n, F_p])
            res_norm = float(np.linalg.norm(F, ord=np.inf))

            rows_all = np.concatenate([
                pu, pv, pu, pv,
                si_nodes, si_nodes,
                r_eu_n, r_eu_n, r_ev_n, r_ev_n,
                r_eu_n, r_eu_n, r_ev_n, r_ev_n,
                idx_n_all, idx_n_all,
                r_eu_p, r_eu_p, r_ev_p, r_ev_p,
                r_eu_p, r_eu_p, r_ev_p, r_ev_p,
                idx_p_all, idx_p_all,
            ])
            cols_all = np.concatenate([
                pu, pv, pv, pu,
                idx_n_all, idx_p_all,
                eu, ev, eu, ev,
                r_eu_n, r_ev_n, r_eu_n, r_ev_n,
                idx_n_all, idx_p_all,
                eu, ev, eu, ev,
                r_eu_p, r_ev_p, r_eu_p, r_ev_p,
                idx_n_all, idx_p_all,
            ])
            vals_all = np.concatenate([
                c_sc, c_sc, -c_sc, -c_sc,
                q_vol_Ns, -q_vol_Ns,
                dIn_dpsi_u * vt * s_cont, dIn_dpsi_v * vt * s_cont,
                -dIn_dpsi_u * vt * s_cont, -dIn_dpsi_v * vt * s_cont,
                dIn_dn_u * Ns * s_cont, dIn_dn_v * Ns * s_cont,
                -dIn_dn_u * Ns * s_cont, -dIn_dn_v * Ns * s_cont,
                -rec_sc * dR_dn, -rec_sc * dR_dp,
                dIp_dpsi_u * vt * s_cont, dIp_dpsi_v * vt * s_cont,
                -dIp_dpsi_u * vt * s_cont, -dIp_dpsi_v * vt * s_cont,
                dIp_dp_u * Ns * s_cont, dIp_dp_v * Ns * s_cont,
                -dIp_dp_u * Ns * s_cont, -dIp_dp_v * Ns * s_cont,
                rec_sc * dR_dn, rec_sc * dR_dp,
            ])

            keep = ~dir_dof_mask[rows_all]
            rows_f = np.concatenate([rows_all[keep], dir_dofs])
            cols_f = np.concatenate([cols_all[keep], dir_dofs])
            vals_f = np.concatenate([vals_all[keep], dir_ones])

            J = sparse.coo_matrix((vals_f, (rows_f, cols_f)), shape=(n_dof, n_dof)).tocsr()
            dx_vec = self._linsolve(J, -F)
            if not np.all(np.isfinite(dx_vec)):
                break

            dpsi = dx_vec[:n_nodes] * vt
            dn_si = dx_vec[off_n:off_p] * Ns
            dp_si = dx_vec[off_p:] * Ns

            max_dpsi_vt = float(np.max(np.abs(dpsi)) / vt)
            if max_dpsi_vt > self.config.max_psi_step_vt:
                damp = float(np.log1p(max_dpsi_vt) / max_dpsi_vt)
            elif max_dpsi_vt > 1.0:
                damp = 1.0 / (1.0 + 0.5 * (max_dpsi_vt - 1.0))
            else:
                damp = 1.0

            psi = psi + damp * dpsi
            n_new_si = np.maximum(n_si_val + damp * dn_si, 1e-10)
            p_new_si = np.maximum(p_si_val + damp * dp_si, 1e-10)
            n[si_nodes] = n_new_si
            p[si_nodes] = p_new_si

            psi[dir_psi_idx] = psi_bc[dir_psi_idx]
            n[self.ohmic_node_mask] = n_bc[self.ohmic_node_mask]
            p[self.ohmic_node_mask] = p_bc[self.ohmic_node_mask]

            psi_err = float(np.max(np.abs(damp * dpsi)))
            n_err = float(np.max(np.abs(damp * dn_si) / np.maximum(n_new_si, 1.0)))
            p_err = float(np.max(np.abs(damp * dp_si) / np.maximum(p_new_si, 1.0)))

            if self.config.verbose:
                print(
                    f"[3D it={it:02d}] |F|={res_norm:.3e} |dpsi|={psi_err:.3e} "
                    f"rel_n={n_err:.3e} rel_p={p_err:.3e} damp={damp:.2f}"
                )

            if (
                psi_err < self.config.psi_tol
                and max(n_err, p_err) < self.config.rel_carrier_tol
                and res_norm < max(self.config.res_tol * 1e3, 1e-7)
            ):
                converged = True
                break

        if converged:
            self.psi, self.n, self.p = psi, n, p
            self._last_biases = {name: float(biases.get(name, 0.0)) for name in self.mesh.contacts}

        currents = self._compute_contact_currents(psi, n, p)
        shape = (self.mesh.nz, self.mesh.ny, self.mesh.nx)
        return SolverResult3D(
            biases={name: float(biases.get(name, 0.0)) for name in self.mesh.contacts},
            psi=psi.reshape(shape).copy(),
            n=n.reshape(shape).copy(),
            p=p.reshape(shape).copy(),
            currents=currents,
            converged=converged,
            iterations=it,
            residual_norm=res_norm,
            mesh=self.mesh,
        )

    def solve_bias(self, biases: dict[str, float], _depth: int = 0) -> SolverResult3D:
        """Solve coupled 3D Poisson + Drift-Diffusion with optional adaptive step-halving."""
        if not self._initialized:
            self.solve_equilibrium({name: 0.0 for name in self.mesh.contacts})

        target = {name: float(biases.get(name, 0.0)) for name in self.mesh.contacts}
        res = self._solve_bias_once(target)
        if res.converged or _depth >= self.config.adaptive_step_max_depth:
            if not res.converged:
                self.psi = res.psi.ravel().copy()
                self.n = res.n.ravel().copy()
                self.p = res.p.ravel().copy()
            return res

        start = dict(self._last_biases)
        mid = {k: 0.5 * (start[k] + target[k]) for k in target}
        r1 = self.solve_bias(mid, _depth=_depth + 1)
        if not r1.converged:
            return r1
        return self.solve_bias(target, _depth=_depth + 1)

    def sweep_bias(
        self,
        terminal: str,
        values: np.ndarray | list[float],
        fixed_biases: dict[str, float] | None = None,
        reset_equilibrium: bool = False,
    ) -> list[SolverResult3D]:
        """Quasi-stationary bias ramp on one terminal using continuation from previous state."""
        if reset_equilibrium or not self._initialized:
            self.solve_equilibrium({name: 0.0 for name in self.mesh.contacts})
        base = {name: 0.0 for name in self.mesh.contacts}
        if fixed_biases:
            base.update({k: float(v) for k, v in fixed_biases.items()})

        results: list[SolverResult3D] = []
        for val in values:
            biases = dict(base)
            biases[terminal] = float(val)
            results.append(self.solve_bias(biases))
        return results

    def _compute_contact_currents(
        self, psi: np.ndarray, n: np.ndarray, p: np.ndarray
    ) -> dict[str, float]:
        """Compute exact 3D DC terminal currents [A] entering the device from each ohmic contact."""
        vt = self.V_T
        mu_n_e, mu_p_e = self._edge_mobilities(psi)
        eu, ev, ed, ew = self.si_edge_u, self.si_edge_v, self.si_edge_d, self.si_edge_w
        if self._use_fermi:
            eu_si = self.node_to_si[eu]
            ev_si = self.node_to_si[ev]
            _, ln_gn_si, _, _, _ = degeneracy_quantities(n[self.si_nodes], np.full(self.n_si, self._Nc))
            _, ln_gp_si, _, _, _ = degeneracy_quantities(p[self.si_nodes], np.full(self.n_si, self._Nv))
            delta_n = (psi[ev] - psi[eu]) / vt + (ln_gn_si[ev_si] - ln_gn_si[eu_si])
            delta_p = (psi[ev] - psi[eu]) / vt - (ln_gp_si[ev_si] - ln_gp_si[eu_si])
        else:
            delta_n = (psi[ev] - psi[eu]) / vt
            delta_p = delta_n
        In_uv = (ew * Q_E * mu_n_e * vt / ed) * (bernoulli(delta_n) * n[ev] - bernoulli(-delta_n) * n[eu])
        Ip_uv = (ew * Q_E * mu_p_e * vt / ed) * (bernoulli(delta_p) * p[eu] - bernoulli(-delta_p) * p[ev])
        Itot_uv = In_uv + Ip_uv

        node_flux = np.zeros(self.n_nodes, dtype=np.float64)
        np.add.at(node_flux, eu, Itot_uv)
        np.add.at(node_flux, ev, -Itot_uv)

        currents: dict[str, float] = {}
        for name, c in self.mesh.contacts.items():
            if c.kind == "ohmic":
                currents[name] = float(np.sum(node_flux[c.node_indices]))
            else:
                currents[name] = 0.0
        return currents
