"""2D unstructured triangular finite-volume Poisson + Drift-Diffusion solver.

SPDX-License-Identifier: Apache-2.0

Uses Voronoi circumcenter dual control volumes and edge couples (adapted from
DEVSIM's TriangleEdgeCouple / TriangleNodeVolume) with Scharfetter-Gummel edge
fluxes, exact analytical sparse Jacobian, Bank-Rose damped Newton-Raphson, and
plug-in SymPy SymbolicNodeModel hooks for user-defined recombination and charge.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from simtcad.constants import Q_E
from simtcad.device.physics import (
    auger_recombination_arrays,
    bernoulli,
    bernoulli_deriv,
    caughey_thomas_arrays,
    srh_recombination_arrays,
)
from simtcad.device.symbolic_model import SymbolicNodeModel
from simtcad.geom.gmsh_mesh2d import UnstructuredMesh2D


@dataclass
class UnstructuredSolverConfig:
    """Numerical and physical model options for UnstructuredSolver2D."""

    mobility_model: str = "constant"   # "constant" | "caughey_thomas"
    enable_srh: bool = True
    enable_auger: bool = False
    max_newton_iter: int = 60
    psi_tol: float = 1.0e-8
    rel_carrier_tol: float = 1.0e-6
    res_tol: float = 1.0e-10
    max_psi_step_vt: float = 6.0
    adaptive_bias_step: bool = True
    max_bisect_depth: int = 5
    custom_recombination: list[SymbolicNodeModel] = field(default_factory=list)
    custom_charge: list[SymbolicNodeModel] = field(default_factory=list)


@dataclass
class UnstructuredSolverResult:
    """Solution state on an UnstructuredMesh2D."""

    biases: dict[str, float]
    psi: np.ndarray               # (n_nodes,) [V]
    n: np.ndarray                 # (n_nodes,) [cm^-3]
    p: np.ndarray                 # (n_nodes,) [cm^-3]
    currents: dict[str, float]    # [A/cm] per unit depth
    converged: bool
    iterations: int
    residual_norm: float
    mesh: UnstructuredMesh2D

    def to_vtk(self, path, *, length_unit: str = "um", extrude_um=None, extrude_layers: int = 1):
        """Export this bias point to VTK XML (.vtu or .vts) for ParaView.

        See simtcad.io.vtk_export for the list of written point-data arrays.
        """
        from simtcad.io.vtk_export import export_vtk as _export_vtk_rich

        return _export_vtk_rich(self, path, length_unit=length_unit,
                                extrude_um=extrude_um, extrude_layers=extrude_layers)



class UnstructuredSolver2D:
    """Coupled 2D triangular FVM Poisson + Drift-Diffusion solver on UnstructuredMesh2D."""

    def __init__(
        self,
        mesh: UnstructuredMesh2D,
        config: UnstructuredSolverConfig | None = None,
    ) -> None:
        self.mesh = mesh
        self.config = config or UnstructuredSolverConfig()
        self.n_nodes = mesh.n_nodes
        self.is_semi = mesh.is_semi.copy()
        self.vol_semi = mesh.vol_semi.copy()

        semi_mats = [m for m in mesh.region_materials.values() if m.is_semiconductor]
        if not semi_mats:
            raise ValueError("UnstructuredMesh2D must contain at least one semiconductor region")
        self.ref_mat = min(semi_mats, key=lambda m: m.Eg)
        self.V_T = float(self.ref_mat.V_T)

        self.node_ni = np.full(self.n_nodes, self.ref_mat.ni, dtype=np.float64)
        self.node_tau_n = np.full(self.n_nodes, self.ref_mat.tau_n, dtype=np.float64)
        self.node_tau_p = np.full(self.n_nodes, self.ref_mat.tau_p, dtype=np.float64)
        self.node_Cn = np.full(self.n_nodes, self.ref_mat.C_n, dtype=np.float64)
        self.node_Cp = np.full(self.n_nodes, self.ref_mat.C_p, dtype=np.float64)
        self.node_mu_n0 = np.full(self.n_nodes, self.ref_mat.mu_n0, dtype=np.float64)
        self.node_mu_p0 = np.full(self.n_nodes, self.ref_mat.mu_p0, dtype=np.float64)
        for rid, rmat in mesh.region_materials.items():
            if not rmat.is_semiconductor:
                continue
            mask = mesh.node_region == rid
            if not np.any(mask):
                continue
            self.node_ni[mask] = rmat.ni
            self.node_tau_n[mask] = rmat.tau_n
            self.node_tau_p[mask] = rmat.tau_p
            self.node_Cn[mask] = rmat.C_n
            self.node_Cp[mask] = rmat.C_p
            self.node_mu_n0[mask] = rmat.mu_n0
            self.node_mu_p0[mask] = rmat.mu_p0

        self.Nd = mesh.Nd.copy()
        self.Na = mesh.Na.copy()
        self.net_dop = self.Nd - self.Na
        self.tot_dop = self.Nd + self.Na

        self.edge_u = mesh.edge_u
        self.edge_v = mesh.edge_v
        self.edge_d = mesh.edge_d
        self.edge_pois_coeff = mesh.edge_eps_w / np.maximum(self.edge_d, 1.0e-30)

        si_e = mesh.edge_semi_w > 0.0
        self.si_edge_u = self.edge_u[si_e]
        self.si_edge_v = self.edge_v[si_e]
        self.si_edge_d = self.edge_d[si_e]
        self.si_edge_w = mesh.edge_semi_w[si_e]

        if self.config.mobility_model == "caughey_thomas":
            n_tot_edge = 0.5 * (self.tot_dop[self.si_edge_u] + self.tot_dop[self.si_edge_v])
            self.mu_n_edge, self.mu_p_edge = caughey_thomas_arrays(n_tot_edge)
        else:
            self.mu_n_edge = 0.5 * (self.node_mu_n0[self.si_edge_u] + self.node_mu_n0[self.si_edge_v])
            self.mu_p_edge = 0.5 * (self.node_mu_p0[self.si_edge_u] + self.node_mu_p0[self.si_edge_v])

        self.fixed_sheet_q = np.zeros(self.n_nodes, dtype=np.float64)
        for sc in mesh.sheet_charges:
            np.add.at(self.fixed_sheet_q, sc.node_indices, sc.sigma_cm2 * sc.edge_lengths_cm)

        self.si_nodes = np.where(self.is_semi)[0]
        self.n_si = int(self.si_nodes.size)
        self.node_to_si = np.full(self.n_nodes, -1, dtype=np.int64)
        self.node_to_si[self.si_nodes] = np.arange(self.n_si, dtype=np.int64)
        self.n_dof = self.n_nodes + 2 * self.n_si

        max_dop = float(np.max(np.abs(self.net_dop[self.is_semi]))) if self.n_si > 0 else 1.0e15
        self.N_scale = max(max_dop, 1.0e15)

        self.is_dirichlet_psi = np.zeros(self.n_nodes, dtype=bool)
        self.is_ohmic = np.zeros(self.n_nodes, dtype=bool)
        self.contact_names_ordered = list(mesh.contacts.keys())
        for c in mesh.contacts.values():
            idx = c.node_indices
            self.is_dirichlet_psi[idx] = True
            if c.kind == "ohmic":
                self.is_ohmic[idx] = True

        self.psi = np.zeros(self.n_nodes, dtype=np.float64)
        self.n = np.zeros(self.n_nodes, dtype=np.float64)
        self.p = np.zeros(self.n_nodes, dtype=np.float64)
        self._initialized = False

    def _equilibrium_carriers_from_doping(self, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        nd = self.net_dop[idx]
        ni = np.maximum(self.node_ni[idx], 1.0e-30)
        half = 0.5 * nd
        root = np.sqrt(half * half + ni * ni)
        n_eq = np.where(nd >= 0.0, half + root, (ni * ni) / np.maximum(-half + root, 1.0e-300))
        p_eq = np.where(nd >= 0.0, (ni * ni) / np.maximum(half + root, 1.0e-300), -half + root)
        psi_eq = self.V_T * np.arcsinh(half / ni)
        return psi_eq, n_eq, p_eq

    def _contact_dirichlet_values(self, biases: dict[str, float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        psi_bc = np.zeros(self.n_nodes, dtype=np.float64)
        n_bc = np.zeros(self.n_nodes, dtype=np.float64)
        p_bc = np.zeros(self.n_nodes, dtype=np.float64)
        for cname, c in self.mesh.contacts.items():
            v_app = float(biases.get(cname, 0.0))
            idx = c.node_indices
            if c.kind == "ohmic":
                psi_eq, n_eq, p_eq = self._equilibrium_carriers_from_doping(idx)
                psi_bc[idx] = psi_eq + v_app
                n_bc[idx] = n_eq
                p_bc[idx] = p_eq
            elif c.kind == "gate":
                psi_bc[idx] = v_app - c.workfunction_shift
            elif c.kind == "schottky":
                phi_b = c.barrier_height_eV if c.barrier_height_eV is not None else 0.8
                psi_bc[idx] = v_app + (0.5 * self.ref_mat.Eg - phi_b)
                ni = self.node_ni[idx]
                n_bc[idx] = ni * np.exp(np.clip((0.5 * self.ref_mat.Eg - phi_b) / self.V_T, -200.0, 200.0))
                p_bc[idx] = (ni * ni) / np.maximum(n_bc[idx], 1.0e-300)
        return psi_bc, n_bc, p_bc

    def solve_equilibrium(self, biases: dict[str, float] | None = None) -> UnstructuredSolverResult:
        """Solve nonlinear equilibrium Poisson equation (zero current, Boltzmann carriers)."""
        biases = dict(biases or {})
        psi_bc, _, _ = self._contact_dirichlet_values(biases)
        psi = np.zeros(self.n_nodes, dtype=np.float64)
        psi_eq_si, _, _ = self._equilibrium_carriers_from_doping(self.si_nodes)
        psi[self.si_nodes] = psi_eq_si
        psi[self.is_dirichlet_psi] = psi_bc[self.is_dirichlet_psi]

        eu, ev = self.edge_u, self.edge_v
        pc = self.edge_pois_coeff
        vt = self.V_T
        ni_si = self.node_ni[self.si_nodes]
        vol_si = self.vol_semi[self.si_nodes]
        nd_si = self.net_dop[self.si_nodes]

        rows = np.concatenate([eu, ev, eu, ev])
        cols = np.concatenate([eu, ev, ev, eu])
        vals = np.concatenate([pc, pc, -pc, -pc])
        L_pois = sparse.coo_matrix((vals, (rows, cols)), shape=(self.n_nodes, self.n_nodes)).tocsr()

        converged = False
        res_norm = np.inf
        it = 0
        for it in range(1, self.config.max_newton_iter + 1):
            psi_si = psi[self.si_nodes]
            arg = np.clip(psi_si / vt, -200.0, 200.0)
            n_si = ni_si * np.exp(arg)
            p_si = ni_si * np.exp(-arg)

            res = L_pois @ psi
            res[self.si_nodes] -= Q_E * (p_si - n_si + nd_si) * vol_si
            res -= Q_E * self.fixed_sheet_q

            diag_add = np.zeros(self.n_nodes, dtype=np.float64)
            diag_add[self.si_nodes] = Q_E * ((n_si + p_si) / vt) * vol_si

            for cm in self.config.custom_charge:
                cq, dcq_dpsi, dcq_dn, dcq_dp = cm.evaluate(psi_si, n_si, p_si)
                res[self.si_nodes] -= Q_E * cq * vol_si
                dcq_tot = dcq_dpsi + dcq_dn * (n_si / vt) - dcq_dp * (p_si / vt)
                diag_add[self.si_nodes] -= Q_E * dcq_tot * vol_si

            J = (L_pois + sparse.diags(diag_add, format="csr")).tolil()
            for idx in np.where(self.is_dirichlet_psi)[0]:
                J.rows[idx] = [int(idx)]
                J.data[idx] = [1.0]
                res[idx] = psi[idx] - psi_bc[idx]

            dpsi = spsolve(J.tocsr(), -res)
            max_step = float(np.max(np.abs(dpsi)))
            limit = self.config.max_psi_step_vt * vt
            if max_step > limit:
                dpsi *= limit / max_step
            psi += dpsi
            res_norm = float(np.max(np.abs(dpsi)))
            if res_norm < self.config.psi_tol:
                converged = True
                break

        n = np.zeros(self.n_nodes, dtype=np.float64)
        p = np.zeros(self.n_nodes, dtype=np.float64)
        arg = np.clip(psi[self.si_nodes] / vt, -200.0, 200.0)
        n[self.si_nodes] = ni_si * np.exp(arg)
        p[self.si_nodes] = ni_si * np.exp(-arg)

        self.psi = psi.copy()
        self.n = n.copy()
        self.p = p.copy()
        self._initialized = True
        return UnstructuredSolverResult(
            biases=biases,
            psi=psi,
            n=n,
            p=p,
            currents={k: 0.0 for k in self.contact_names_ordered},
            converged=converged,
            iterations=it,
            residual_norm=res_norm,
            mesh=self.mesh,
        )

    def _compute_currents(self, psi: np.ndarray, n: np.ndarray, p: np.ndarray) -> dict[str, float]:
        vt = self.V_T
        eu, ev = self.si_edge_u, self.si_edge_v
        dpsi = (psi[ev] - psi[eu]) / vt
        Bp = bernoulli(dpsi)
        Bm = bernoulli(-dpsi)
        kn = Q_E * self.mu_n_edge * vt * (self.si_edge_w / self.si_edge_d)
        kp = Q_E * self.mu_p_edge * vt * (self.si_edge_w / self.si_edge_d)
        In_e = kn * (Bp * n[ev] - Bm * n[eu])
        Ip_e = kp * (Bp * p[eu] - Bm * p[ev])
        Itot_e = In_e + Ip_e

        I_out = np.zeros(self.n_nodes, dtype=np.float64)
        np.add.at(I_out, eu, Itot_e)
        np.add.at(I_out, ev, -Itot_e)

        currents: dict[str, float] = {}
        for cname, c in self.mesh.contacts.items():
            if c.kind == "gate":
                currents[cname] = 0.0
            else:
                currents[cname] = float(np.sum(I_out[c.node_indices]))
        return currents

    def _solve_bias_once(
        self,
        biases: dict[str, float],
        psi_init: np.ndarray,
        n_init: np.ndarray,
        p_init: np.ndarray,
    ) -> UnstructuredSolverResult:
        psi = psi_init.copy()
        n = n_init.copy()
        p = p_init.copy()
        psi_bc, n_bc, p_bc = self._contact_dirichlet_values(biases)
        psi[self.is_dirichlet_psi] = psi_bc[self.is_dirichlet_psi]
        n[self.is_ohmic] = n_bc[self.is_ohmic]
        p[self.is_ohmic] = p_bc[self.is_ohmic]

        vt = self.V_T
        n_nodes = self.n_nodes
        n_si = self.n_si
        si_nodes = self.si_nodes
        n2s = self.node_to_si
        eu_p, ev_p = self.edge_u, self.edge_v
        pc = self.edge_pois_coeff
        eu, ev = self.si_edge_u, self.si_edge_v
        su = n2s[eu]
        sv = n2s[ev]
        vol_si = self.vol_semi[si_nodes]
        nd_si = self.net_dop[si_nodes]
        ni_si = self.node_ni[si_nodes]
        taun_si = self.node_tau_n[si_nodes]
        taup_si = self.node_tau_p[si_nodes]
        Cn_si = self.node_Cn[si_nodes]
        Cp_si = self.node_Cp[si_nodes]

        kn = self.mu_n_edge * vt * (self.si_edge_w / self.si_edge_d)
        kp = self.mu_p_edge * vt * (self.si_edge_w / self.si_edge_d)

        c_scale = self.N_scale
        p_scale = Q_E * c_scale * max(float(np.mean(vol_si)), 1.0e-14)
        j_scale = max(float(np.mean(kn)) * c_scale, 1.0e-12)

        off_n = n_nodes
        off_p = n_nodes + n_si

        ohmic_si_mask = self.is_ohmic[si_nodes]
        dir_psi_idx = np.where(self.is_dirichlet_psi)[0]
        ohmic_si_idx = np.where(ohmic_si_mask)[0]

        converged = False
        res_norm = np.inf
        it = 0

        for it in range(1, self.config.max_newton_iter + 1):
            n_si_val = n[si_nodes]
            p_si_val = p[si_nodes]
            psi_si_val = psi[si_nodes]

            dpsi_p = psi[eu_p] - psi[ev_p]
            fp_edge = pc * dpsi_p
            res_psi = np.zeros(n_nodes, dtype=np.float64)
            np.add.at(res_psi, eu_p, fp_edge)
            np.add.at(res_psi, ev_p, -fp_edge)
            res_psi[si_nodes] -= Q_E * (p_si_val - n_si_val + nd_si) * vol_si
            res_psi -= Q_E * self.fixed_sheet_q

            cq_dpsi = np.zeros(n_si, dtype=np.float64)
            cq_dn = np.zeros(n_si, dtype=np.float64)
            cq_dp = np.zeros(n_si, dtype=np.float64)
            for cm in self.config.custom_charge:
                cq, d_psi, d_n, d_p = cm.evaluate(psi_si_val, n_si_val, p_si_val)
                res_psi[si_nodes] -= Q_E * cq * vol_si
                cq_dpsi -= Q_E * d_psi * vol_si
                cq_dn -= Q_E * d_n * vol_si
                cq_dp -= Q_E * d_p * vol_si

            x_e = (psi[ev] - psi[eu]) / vt
            Bp = bernoulli(x_e)
            Bm = bernoulli(-x_e)
            dBp = bernoulli_deriv(x_e)
            dBm = bernoulli_deriv(-x_e)

            nu, nv = n[eu], n[ev]
            pu, pv = p[eu], p[ev]

            fn_e = kn * (Bm * nu - Bp * nv)
            dfn_dpsi_v = kn * (-dBm * nu - dBp * nv) / vt
            dfn_dpsi_u = -dfn_dpsi_v
            dfn_dnu = kn * Bm
            dfn_dnv = -kn * Bp

            fp_e = kp * (Bp * pu - Bm * pv)
            dfp_dpsi_v = kp * (dBp * pu + dBm * pv) / vt
            dfp_dpsi_u = -dfp_dpsi_v
            dfp_dpu = kp * Bp
            dfp_dpv = -kp * Bm

            res_n = np.zeros(n_si, dtype=np.float64)
            res_p = np.zeros(n_si, dtype=np.float64)
            np.add.at(res_n, su, fn_e)
            np.add.at(res_n, sv, -fn_e)
            np.add.at(res_p, su, fp_e)
            np.add.at(res_p, sv, -fp_e)

            R = np.zeros(n_si, dtype=np.float64)
            dR_dpsi = np.zeros(n_si, dtype=np.float64)
            dR_dn = np.zeros(n_si, dtype=np.float64)
            dR_dp = np.zeros(n_si, dtype=np.float64)
            if self.config.enable_srh:
                r_s, drn_s, drp_s = srh_recombination_arrays(n_si_val, p_si_val, ni_si, taun_si, taup_si)
                R += r_s
                dR_dn += drn_s
                dR_dp += drp_s
            if self.config.enable_auger:
                r_a, drn_a, drp_a = auger_recombination_arrays(n_si_val, p_si_val, ni_si, Cn_si, Cp_si)
                R += r_a
                dR_dn += drn_a
                dR_dp += drp_a
            for rm in self.config.custom_recombination:
                r_c, drpsi_c, drn_c, drp_c = rm.evaluate(psi_si_val, n_si_val, p_si_val)
                R += r_c
                dR_dpsi += drpsi_c
                dR_dn += drn_c
                dR_dp += drp_c

            res_n += R * vol_si
            res_p += R * vol_si

            rows_l: list[np.ndarray] = []
            cols_l: list[np.ndarray] = []
            vals_l: list[np.ndarray] = []

            def add_blk(r: np.ndarray, c: np.ndarray, v: np.ndarray) -> None:
                rows_l.append(r)
                cols_l.append(c)
                vals_l.append(v)

            sp_inv = 1.0 / p_scale
            add_blk(eu_p, eu_p, pc * sp_inv)
            add_blk(ev_p, ev_p, pc * sp_inv)
            add_blk(eu_p, ev_p, -pc * sp_inv)
            add_blk(ev_p, eu_p, -pc * sp_inv)
            add_blk(si_nodes, off_n + np.arange(n_si), (Q_E * vol_si + cq_dn) * c_scale * sp_inv)
            add_blk(si_nodes, off_p + np.arange(n_si), (-Q_E * vol_si + cq_dp) * c_scale * sp_inv)
            if np.any(cq_dpsi != 0.0):
                add_blk(si_nodes, si_nodes, cq_dpsi * sp_inv)

            sj_inv = 1.0 / j_scale
            rn_u = off_n + su
            rn_v = off_n + sv
            add_blk(rn_u, eu, dfn_dpsi_u * sj_inv)
            add_blk(rn_u, ev, dfn_dpsi_v * sj_inv)
            add_blk(rn_v, eu, -dfn_dpsi_u * sj_inv)
            add_blk(rn_v, ev, -dfn_dpsi_v * sj_inv)
            add_blk(rn_u, rn_u, dfn_dnu * c_scale * sj_inv)
            add_blk(rn_u, rn_v, dfn_dnv * c_scale * sj_inv)
            add_blk(rn_v, rn_u, -dfn_dnu * c_scale * sj_inv)
            add_blk(rn_v, rn_v, -dfn_dnv * c_scale * sj_inv)

            si_idx = np.arange(n_si)
            add_blk(off_n + si_idx, off_n + si_idx, (dR_dn * vol_si) * c_scale * sj_inv)
            add_blk(off_n + si_idx, off_p + si_idx, (dR_dp * vol_si) * c_scale * sj_inv)
            if np.any(dR_dpsi != 0.0):
                add_blk(off_n + si_idx, si_nodes, (dR_dpsi * vol_si) * sj_inv)

            rp_u = off_p + su
            rp_v = off_p + sv
            add_blk(rp_u, eu, dfp_dpsi_u * sj_inv)
            add_blk(rp_u, ev, dfp_dpsi_v * sj_inv)
            add_blk(rp_v, eu, -dfp_dpsi_u * sj_inv)
            add_blk(rp_v, ev, -dfp_dpsi_v * sj_inv)
            add_blk(rp_u, rp_u, dfp_dpu * c_scale * sj_inv)
            add_blk(rp_u, rp_v, dfp_dpv * c_scale * sj_inv)
            add_blk(rp_v, rp_u, -dfp_dpu * c_scale * sj_inv)
            add_blk(rp_v, rp_v, -dfp_dpv * c_scale * sj_inv)
            add_blk(off_p + si_idx, off_n + si_idx, (dR_dn * vol_si) * c_scale * sj_inv)
            add_blk(off_p + si_idx, off_p + si_idx, (dR_dp * vol_si) * c_scale * sj_inv)
            if np.any(dR_dpsi != 0.0):
                add_blk(off_p + si_idx, si_nodes, (dR_dpsi * vol_si) * sj_inv)

            res = np.concatenate([res_psi * sp_inv, res_n * sj_inv, res_p * sj_inv])
            J = sparse.coo_matrix(
                (np.concatenate(vals_l), (np.concatenate(rows_l), np.concatenate(cols_l))),
                shape=(self.n_dof, self.n_dof),
            ).tocsr()

            dir_rows = np.concatenate([
                dir_psi_idx,
                off_n + ohmic_si_idx,
                off_p + ohmic_si_idx,
            ])
            dir_mask = np.zeros(self.n_dof, dtype=bool)
            dir_mask[dir_rows] = True

            J_csr = J.tocsr()
            row_ids = np.repeat(np.arange(self.n_dof), np.diff(J_csr.indptr))
            J_csr.data[dir_mask[row_ids]] = 0.0
            J_csr = J_csr + sparse.diags(dir_mask.astype(np.float64), format="csr")

            res[dir_psi_idx] = psi[dir_psi_idx] - psi_bc[dir_psi_idx]
            res[off_n + ohmic_si_idx] = (n[si_nodes[ohmic_si_idx]] - n_bc[si_nodes[ohmic_si_idx]]) / c_scale
            res[off_p + ohmic_si_idx] = (p[si_nodes[ohmic_si_idx]] - p_bc[si_nodes[ohmic_si_idx]]) / c_scale

            res_norm = float(np.linalg.norm(res, ord=np.inf))
            dx = spsolve(J_csr, -res)
            if not np.all(np.isfinite(dx)):
                break

            dpsi = dx[:n_nodes]
            dn = dx[off_n:off_p] * c_scale
            dp = dx[off_p:] * c_scale

            max_dpsi = float(np.max(np.abs(dpsi)))
            limit = self.config.max_psi_step_vt * vt
            damp = 1.0
            if max_dpsi > limit:
                damp = np.log(1.0 + max_dpsi / vt) / (max_dpsi / vt)

            psi += damp * dpsi
            n_new = n[si_nodes] + damp * dn
            p_new = p[si_nodes] + damp * dp
            n[si_nodes] = np.where(n_new > 0.0, n_new, 0.5 * np.maximum(n[si_nodes], 1.0e-30))
            p[si_nodes] = np.where(p_new > 0.0, p_new, 0.5 * np.maximum(p[si_nodes], 1.0e-30))

            rel_n = float(np.max(np.abs(dn) / np.maximum(n[si_nodes], 1.0e6))) if n_si > 0 else 0.0
            rel_p = float(np.max(np.abs(dp) / np.maximum(p[si_nodes], 1.0e6))) if n_si > 0 else 0.0
            if max_dpsi < self.config.psi_tol and max(rel_n, rel_p) < self.config.rel_carrier_tol and res_norm < 1.0e-6:
                converged = True
                break

        currents = self._compute_currents(psi, n, p) if converged else {k: np.nan for k in self.contact_names_ordered}
        return UnstructuredSolverResult(
            biases=dict(biases),
            psi=psi,
            n=n,
            p=p,
            currents=currents,
            converged=converged,
            iterations=it,
            residual_norm=res_norm,
            mesh=self.mesh,
        )

    def solve_bias(self, biases: dict[str, float]) -> UnstructuredSolverResult:
        """Solve at target biases with optional adaptive continuation from current state."""
        if not self._initialized:
            self.solve_equilibrium({k: 0.0 for k in self.contact_names_ordered})
        target = {k: float(biases.get(k, 0.0)) for k in self.contact_names_ordered}
        res = self._solve_bias_once(target, self.psi, self.n, self.p)
        if res.converged or not self.config.adaptive_bias_step:
            if res.converged:
                self.psi, self.n, self.p = res.psi.copy(), res.n.copy(), res.p.copy()
                self._last_biases = dict(target)
            return res

        cur_b = dict(getattr(self, "_last_biases", {k: 0.0 for k in self.contact_names_ordered}))
        psi_c, n_c, p_c = self.psi.copy(), self.n.copy(), self.p.copy()

        def step_recursive(b0: dict[str, float], b1: dict[str, float], depth: int) -> UnstructuredSolverResult:
            nonlocal psi_c, n_c, p_c
            r = self._solve_bias_once(b1, psi_c, n_c, p_c)
            if r.converged:
                psi_c, n_c, p_c = r.psi.copy(), r.n.copy(), r.p.copy()
                return r
            if depth >= self.config.max_bisect_depth:
                return r
            bm = {k: 0.5 * (b0[k] + b1[k]) for k in b0}
            r1 = step_recursive(b0, bm, depth + 1)
            if not r1.converged:
                return r1
            return step_recursive(bm, b1, depth + 1)

        out = step_recursive(cur_b, target, 0)
        if out.converged:
            self.psi, self.n, self.p = out.psi.copy(), out.n.copy(), out.p.copy()
            self._last_biases = dict(target)
        return out
