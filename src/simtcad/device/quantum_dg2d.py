"""2D Density-Gradient (DG) quantum confinement coupling for DeviceSolver2D.

Implements the Ancona-Iafrate (1989) / Wettstein-Schenk-Fichtner (2001) density-gradient
equation on the 2D tensor-product FVM mesh and couples it self-consistently into
DeviceSolver2D via the electron quantum potential Lambda_n [V]:

    2 b_n nabla^2 s - Lambda_n * s = 0,     s = sqrt(n / n_ref)
    b_n = gamma_n * hbar^2 / (12 * q * m_n^*)

which enters DeviceSolver2D as an effective conduction-band shift
    E_{c0,eff} = E_{c0,base} - Lambda_n,    V_{n,eff} = V_{n,base} + Lambda_n
so that Poisson, Scharfetter-Gummel drift-diffusion, and Fermi-Dirac statistics all
incorporate the quantum potential consistently with minimal changes to solver2d.py.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from simtcad.device.quantum_dg import _eta_and_deta_ds, dg_b_coeff
from simtcad.device.statistics import inv_fermi_half

if TYPE_CHECKING:
    from simtcad.device.solver2d import DeviceSolver2D, SolverResult


class DensityGradient2D:
    """2D FVM Density-Gradient solver coupled to DeviceSolver2D."""

    def __init__(
        self,
        solver: DeviceSolver2D,
        gamma_n: float = 1.0,
        m_eff_n: float | None = None,
        lambda_min: float = -0.40,
        lambda_max: float = 0.05,
        max_outer_iter: int = 4,
        outer_tol_v: float = 2e-3,
        damping: float = 0.6,
    ) -> None:
        self.solver = solver
        self.gamma_n = float(gamma_n)
        self.m_eff_n = m_eff_n
        self.lambda_min = float(lambda_min)
        self.lambda_max = float(lambda_max)
        self.max_outer_iter = int(max_outer_iter)
        self.outer_tol_v = float(outer_tol_v)
        self.damping = float(damping)
        self.n_ref = 1.0e16

        self.lambda_n = np.zeros(solver.n_nodes, dtype=np.float64)
        self._build_operator()

    def _build_operator(self) -> None:
        """Assemble the 2D symmetric positive semi-definite FVM operator A_b on semiconductor nodes."""
        s = self.solver
        mesh = s.mesh
        nx, ny = mesh.nx, mesh.ny
        x, y = mesh.x, mesh.y
        mats = mesh.effective_region_materials()

        self.semi_idx = np.where(s.is_semi)[0]
        self.Ns = self.semi_idx.size
        self.semi_map = np.full(s.n_nodes, -1, dtype=np.int64)
        self.semi_map[self.semi_idx] = np.arange(self.Ns)

        # Effective mass per cell
        cell_m = np.full((ny - 1, nx - 1), 0.19, dtype=np.float64)
        cell_semi = mesh.cell_is_semiconductor()
        for rtype, mat in mats.items():
            if mat.is_semiconductor:
                mask = mesh.cell_region == int(rtype)
                if self.m_eff_n is not None:
                    cell_m[mask] = float(self.m_eff_n)
                elif mat.name.lower().startswith("si"):
                    # Si (100) confinement effective mass (transverse mass 0.19 m0)
                    cell_m[mask] = 0.19
                else:
                    cell_m[mask] = float(mat.m_e)

        # Identify semiconductor/insulator interface nodes (hard wall s = 0)
        # A semiconductor node is on an insulator interface if it touches at least one non-semi cell.
        node_touches_ins = np.zeros((ny, nx), dtype=bool)
        ins_cells = ~cell_semi
        if np.any(ins_cells):
            node_touches_ins[:-1, :-1] |= ins_cells
            node_touches_ins[:-1, 1:] |= ins_cells
            node_touches_ins[1:, :-1] |= ins_cells
            node_touches_ins[1:, 1:] |= ins_cells

        dir_zero_full = s.is_semi & node_touches_ins.ravel()
        # Exclude ohmic contact nodes from hard-wall zeroing
        dir_zero_full &= ~s.ohmic_node_mask
        # Also apply hard wall at Schottky gate contact nodes on semiconductor
        for c in mesh.contacts.values():
            if c.kind == "schottky":
                dir_zero_full[c.node_indices] = True
        dir_zero_full &= s.is_semi
        self.dir_zero_semi = dir_zero_full[self.semi_idx]

        # Pure geometric semiconductor control volume (no heterojunction band-offset weighting)
        self.vol_semi = mesh.semiconductor_control_volume().ravel()[self.semi_idx]

        # Assemble 2D FVM Laplacian A_b over all semiconductor edges (horizontal & vertical)
        rows: list[int] = []
        cols: list[int] = []
        vals: list[float] = []

        # Horizontal edges (iy, ix) -> (iy, ix+1)
        for iy in range(ny):
            for ix in range(nx - 1):
                u = iy * nx + ix
                v = u + 1
                iu = self.semi_map[u]
                iv = self.semi_map[v]
                if iu < 0 or iv < 0:
                    continue
                dx = x[ix + 1] - x[ix]
                g = 0.0
                if iy > 0 and cell_semi[iy - 1, ix]:
                    dy_top = 0.5 * (y[iy] - y[iy - 1])
                    g += float(dg_b_coeff(cell_m[iy - 1, ix], self.gamma_n)) * dy_top / dx
                if iy < ny - 1 and cell_semi[iy, ix]:
                    dy_bot = 0.5 * (y[iy + 1] - y[iy])
                    g += float(dg_b_coeff(cell_m[iy, ix], self.gamma_n)) * dy_bot / dx
                if g > 0.0:
                    rows.extend([iu, iu, iv, iv])
                    cols.extend([iu, iv, iu, iv])
                    vals.extend([g, -g, -g, g])

        # Vertical edges (iy, ix) -> (iy+1, ix)
        for iy in range(ny - 1):
            for ix in range(nx):
                u = iy * nx + ix
                v = u + nx
                iu = self.semi_map[u]
                iv = self.semi_map[v]
                if iu < 0 or iv < 0:
                    continue
                dy = y[iy + 1] - y[iy]
                g = 0.0
                if ix > 0 and cell_semi[iy, ix - 1]:
                    dx_l = 0.5 * (x[ix] - x[ix - 1])
                    g += float(dg_b_coeff(cell_m[iy, ix - 1], self.gamma_n)) * dx_l / dy
                if ix < nx - 1 and cell_semi[iy, ix]:
                    dx_r = 0.5 * (x[ix + 1] - x[ix])
                    g += float(dg_b_coeff(cell_m[iy, ix], self.gamma_n)) * dx_r / dy
                if g > 0.0:
                    rows.extend([iu, iu, iv, iv])
                    cols.extend([iu, iv, iu, iv])
                    vals.extend([g, -g, -g, g])

        self.A_b = sparse.csc_matrix((vals, (rows, cols)), shape=(self.Ns, self.Ns))

    def compute_lambda(
        self,
        psi: np.ndarray,
        n: np.ndarray,
        phi_n: np.ndarray | None = None,
    ) -> np.ndarray:
        """Solve 2D elliptic DG equation for s = sqrt(n/n_ref) given (psi, phi_n) and return Lambda_n [V]."""
        s_sol = self.solver
        vt = s_sol.V_T
        stats = "fermi" if s_sol._use_fermi else "boltzmann"
        psi_s = psi[self.semi_idx]
        Nc_s = s_sol.node_Nc[self.semi_idx]
        Ec0_base_s = s_sol._E_c0_base[self.semi_idx]

        # Extract electron quasi-Fermi potential phi_n from current (psi, n, current E_c0) if not given
        if phi_n is None:
            n_s = np.maximum(n[self.semi_idx], 1e-10)
            ratio = np.clip(n_s / Nc_s, 1e-30, 1e8)
            eta_cur = inv_fermi_half(ratio) if stats == "fermi" else np.log(np.maximum(ratio, 1e-300))
            phi_n_s = psi_s - s_sol.E_c0[self.semi_idx] - vt * eta_cur
        else:
            phi_n_s = phi_n[self.semi_idx]

        # Initial guess s from current n
        s = np.sqrt(np.maximum(n[self.semi_idx], 1e-10) / self.n_ref)
        s[self.dir_zero_semi] = 0.0

        vol = self.vol_semi
        rhs_pot = phi_n_s - psi_s + Ec0_base_s  # = -(psi - Ec0_base - phi_n)

        for _ in range(25):
            s_eta, d_s_eta_ds = _eta_and_deta_ds(s, Nc_s, self.n_ref, statistics=stats)
            res = self.A_b @ s + vol * (s * rhs_pot + vt * s_eta)
            res[self.dir_zero_semi] = s[self.dir_zero_semi]

            diag = vol * (rhs_pot + vt * d_s_eta_ds)
            J = (self.A_b + sparse.diags(diag, format="csc")).tolil()
            if np.any(self.dir_zero_semi):
                for iz in np.where(self.dir_zero_semi)[0]:
                    J[iz, :] = 0.0
                    J[iz, iz] = 1.0
            ds = spsolve(J.tocsc(), -res)

            alpha = 1.0
            active = (~self.dir_zero_semi) & (ds < 0.0) & (s > 1e-16)
            if np.any(active):
                min_ratio = float(np.min(-0.80 * s[active] / ds[active]))
                if min_ratio < alpha:
                    alpha = max(min_ratio, 1e-4)
            s = s + alpha * ds
            s[self.dir_zero_semi] = 0.0
            s[~self.dir_zero_semi] = np.maximum(s[~self.dir_zero_semi], 1e-18)

            rel_ds = float(np.max(np.abs(alpha * ds) / np.maximum(s, 1e-8)))
            if rel_ds < 1e-6:
                break

        Ab_s = self.A_b @ s
        lam_s = np.zeros(self.Ns, dtype=np.float64)
        valid = (~self.dir_zero_semi) & (s > 1e-6)
        lam_s[valid] = -Ab_s[valid] / (vol[valid] * s[valid])
        # Hard-wall nodes get the floor quantum barrier so DeviceSolver2D drives n -> 0 smoothly
        lam_s[self.dir_zero_semi] = np.where(n[self.semi_idx][self.dir_zero_semi] > 1e6, self.lambda_min, 0.0)
        lam_s = np.clip(lam_s, self.lambda_min, self.lambda_max)

        # Keep ohmic contact nodes strictly classical (Lambda_n = 0)
        ohmic_s = s_sol.ohmic_node_mask[self.semi_idx]
        lam_s[ohmic_s] = 0.0

        lam_full = np.zeros(s_sol.n_nodes, dtype=np.float64)
        lam_full[self.semi_idx] = lam_s
        return lam_full

    def apply_lambda(self, lam: np.ndarray) -> None:
        """Apply quantum potential Lambda_n to DeviceSolver2D band-edge arrays."""
        s = self.solver
        self.lambda_n = lam.copy()
        s.E_c0 = s._E_c0_base - self.lambda_n
        s.V_n = s._V_n_base + self.lambda_n
        s.si_edge_dVn = s.V_n[s.si_edge_v] - s.V_n[s.si_edge_u]

    def solve_equilibrium(self, biases: dict[str, float] | None = None) -> SolverResult:
        """Self-consistent outer loop coupling DeviceSolver2D equilibrium with 2D DG."""
        s = self.solver
        # Start from classical equilibrium
        self.apply_lambda(np.zeros(s.n_nodes))
        res = s._solve_equilibrium_classical(biases)
        lam = self.lambda_n.copy()

        for _ in range(self.max_outer_iter):
            lam_new = self.compute_lambda(s.psi, s.n, phi_n=np.zeros(s.n_nodes))
            dlam = lam_new - lam
            max_d = float(np.max(np.abs(dlam)))
            lam = lam + self.damping * dlam
            self.apply_lambda(lam)
            res = s._solve_equilibrium_classical(biases)
            if max_d < self.outer_tol_v:
                break
        return res

    def solve_bias(self, biases: dict[str, float]) -> SolverResult:
        """Self-consistent outer loop coupling DeviceSolver2D bias solve with 2D DG."""
        s = self.solver
        if not s._initialized:
            self.solve_equilibrium({name: 0.0 for name in s.mesh.contacts})

        res = s._solve_bias_classical(biases)
        if not res.converged:
            return res

        lam = self.lambda_n.copy()
        for _ in range(self.max_outer_iter):
            lam_new = self.compute_lambda(s.psi, s.n)
            dlam = lam_new - lam
            max_d = float(np.max(np.abs(dlam)))
            lam = lam + self.damping * dlam
            self.apply_lambda(lam)
            res_next = s._solve_bias_classical(biases)
            if not res_next.converged:
                # Back off to previous converged lambda
                self.apply_lambda(lam - self.damping * dlam)
                break
            res = res_next
            if max_d < self.outer_tol_v:
                break
        return res
