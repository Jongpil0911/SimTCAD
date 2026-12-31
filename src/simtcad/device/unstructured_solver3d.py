"""3D Unstructured Tetrahedral Finite-Volume Poisson + Drift-Diffusion Solver.

SPDX-License-Identifier: Apache-2.0

Couples 3D Poisson, electron continuity, and hole continuity on any
UnstructuredMesh3D using Scharfetter-Gummel edge fluxes, SRH recombination,
exact analytical sparse Jacobian, and damped Newton iteration.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import spsolve

from simtcad.constants import K_B, Q_E
from simtcad.geom.gmsh_mesh3d import UnstructuredMesh3D


@dataclass
class Unstructured3DConfig:
    T: float = 300.0
    ni: float = 1.0e10
    mu_n: float = 1000.0
    mu_p: float = 400.0
    tau_n: float = 1.0e-7
    tau_p: float = 1.0e-7
    enable_srh: bool = True
    max_iter: int = 50
    tol: float = 1e-8


@dataclass
class Unstructured3DResult:
    psi: np.ndarray
    n: np.ndarray
    p: np.ndarray
    currents: dict[str, float]
    converged: bool
    iterations: int


def _bernoulli_and_deriv(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return B(x) and dB/dx safely across all x."""
    x = np.asarray(x, dtype=float)
    B = np.empty_like(x)
    dB = np.empty_like(x)
    small = np.abs(x) < 1e-4
    xs = x[small]
    B[small] = 1.0 - 0.5 * xs + xs * xs / 12.0 - (xs ** 4) / 720.0
    dB[small] = -0.5 + xs / 6.0 - (xs ** 3) / 180.0
    big_p = x > 50.0
    B[big_p] = 0.0
    dB[big_p] = 0.0
    big_n = x < -50.0
    B[big_n] = -x[big_n]
    dB[big_n] = -1.0
    mid = ~(small | big_p | big_n)
    xm = x[mid]
    ex = np.exp(xm)
    em1 = np.expm1(xm)
    B[mid] = xm / em1
    dB[mid] = (em1 - xm * ex) / (em1 * em1)
    return B, dB


class UnstructuredSolver3D:
    """3D unstructured tetrahedral coupled Poisson + Drift-Diffusion FVM solver."""

    def __init__(self, mesh: UnstructuredMesh3D, config: Unstructured3DConfig | None = None) -> None:
        self.mesh = mesh
        self.cfg = config or Unstructured3DConfig()
        self.Vt = K_B * self.cfg.T / Q_E
        self._build_contact_lookup()

    def _build_contact_lookup(self) -> None:
        n = self.mesh.n_nodes
        self.is_contact = np.zeros(n, dtype=bool)
        self.node_contact: dict[int, str] = {}
        for cname, nodes in self.mesh.contacts.items():
            for nid in nodes:
                self.is_contact[int(nid)] = True
                self.node_contact[int(nid)] = cname

    def _contact_bc(self, biases: dict[str, float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Dirichlet (psi, n, p) at ohmic contact nodes."""
        n_nodes = self.mesh.n_nodes
        psi_bc = np.zeros(n_nodes, dtype=float)
        n_bc = np.zeros(n_nodes, dtype=float)
        p_bc = np.zeros(n_nodes, dtype=float)
        net = self.mesh.net_doping
        ni = self.cfg.ni
        for cname, nodes in self.mesh.contacts.items():
            vb = float(biases.get(cname, 0.0))
            for nid in nodes:
                nid_i = int(nid)
                d = float(net[nid_i])
                if d >= 0.0:
                    n0 = 0.5 * (d + np.sqrt(d * d + 4.0 * ni * ni))
                    p0 = (ni * ni) / n0
                    psi0 = self.Vt * np.log(n0 / ni)
                else:
                    p0 = 0.5 * (-d + np.sqrt(d * d + 4.0 * ni * ni))
                    n0 = (ni * ni) / p0
                    psi0 = -self.Vt * np.log(p0 / ni)
                psi_bc[nid_i] = psi0 + vb
                n_bc[nid_i] = n0
                p_bc[nid_i] = p0
        return psi_bc, n_bc, p_bc

    def solve_laplace(self, biases: dict[str, float]) -> np.ndarray:
        """Solve pure 3D Laplace equation div(eps grad psi) = 0 with Dirichlet contact BCs."""
        m = self.mesh
        N = m.n_nodes
        rows, cols, vals = [], [], []
        rhs = np.zeros(N, dtype=float)

        # Edge stiffness contributions
        u, v, g = m.edge_u, m.edge_v, m.edge_eps_g
        rows.extend([u, v, u, v])
        cols.extend([u, v, v, u])
        vals.extend([g, g, -g, -g])

        A = csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(N, N)).tolil()
        for cname, nodes in m.contacts.items():
            vb = float(biases.get(cname, 0.0))
            for nid in nodes:
                nid_i = int(nid)
                A.rows[nid_i] = [nid_i]
                A.data[nid_i] = [1.0]
                rhs[nid_i] = vb
        return spsolve(A.tocsc(), rhs)

    def solve_bias(
        self,
        biases: dict[str, float],
        init_state: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    ) -> Unstructured3DResult:
        """Solve coupled 3D Poisson + Electron/Hole Continuity via damped Newton."""
        m = self.mesh
        N = m.n_nodes
        Vt = self.Vt
        ni = self.cfg.ni
        psi_bc, n_bc, p_bc = self._contact_bc(biases)

        if init_state is not None:
            psi, n, p = init_state[0].copy(), init_state[1].copy(), init_state[2].copy()
        else:
            net = m.net_doping
            psi = np.where(
                net >= 0.0,
                Vt * np.log(0.5 * (net + np.sqrt(net * net + 4.0 * ni * ni)) / ni),
                -Vt * np.log(0.5 * (-net + np.sqrt(net * net + 4.0 * ni * ni)) / ni),
            )
            n = np.where(net >= 0.0, 0.5 * (net + np.sqrt(net * net + 4.0 * ni * ni)), (ni * ni) / np.maximum(0.5 * (-net + np.sqrt(net * net + 4.0 * ni * ni)), 1.0))
            p = (ni * ni) / np.maximum(n, 1.0)

        # Enforce Dirichlet at contacts
        c_mask = self.is_contact
        psi[c_mask] = psi_bc[c_mask]
        n[c_mask] = n_bc[c_mask]
        p[c_mask] = p_bc[c_mask]

        # Slotboom-like log scaling: unknowns are (psi, ln_n, ln_p) -> guaranteed positivity!
        # Wait: linear (psi, n, p) with clamping or log(n), log(p):
        # Using (psi, phi_n_log = ln(n/ni), phi_p_log = ln(p/ni)) guarantees n > 0, p > 0!
        ln_n = np.log(np.maximum(n, 1.0) / ni)
        ln_p = np.log(np.maximum(p, 1.0) / ni)
        ln_n_bc = np.log(np.maximum(n_bc, 1.0) / ni)
        ln_p_bc = np.log(np.maximum(p_bc, 1.0) / ni)

        u = m.edge_u
        v = m.edge_v
        g_eps = m.edge_eps_g
        g_semi = m.edge_semi_g
        vol_semi = m.vol_semi
        net = m.net_doping

        converged = False
        iters = 0
        # Scaling factors for well-conditioned Jacobian
        c_n_pref = Q_E * self.cfg.mu_n * Vt * g_semi
        c_p_pref = Q_E * self.cfg.mu_p * Vt * g_semi

        for it in range(1, self.cfg.max_iter + 1):
            iters = it
            n = ni * np.exp(np.clip(ln_n, -60.0, 60.0))
            p = ni * np.exp(np.clip(ln_p, -60.0, 60.0))

            # --- Residuals ---
            F_psi = np.zeros(N, dtype=float)
            F_n = np.zeros(N, dtype=float)
            F_p = np.zeros(N, dtype=float)

            # Poisson edge fluxes: g_eps * (psi_u - psi_v)
            flux_psi = g_eps * (psi[u] - psi[v])
            np.add.at(F_psi, u, flux_psi)
            np.add.at(F_psi, v, -flux_psi)
            F_psi -= Q_E * (p - n + net) * vol_semi

            # Scharfetter-Gummel carrier fluxes
            dpsi = (psi[v] - psi[u]) / Vt
            Bp, dBp = _bernoulli_and_deriv(dpsi)
            Bm, dBm = _bernoulli_and_deriv(-dpsi)

            # Electron current from u to v: I_n = c_n_pref * (Bp * n_v - Bm * n_u)
            I_n = c_n_pref * (Bp * n[v] - Bm * n[u])
            np.add.at(F_n, u, I_n)
            np.add.at(F_n, v, -I_n)

            # Hole current from u to v: I_p = c_p_pref * (Bp * p_u - Bm * p_v)
            I_p = c_p_pref * (Bp * p[u] - Bm * p[v])
            np.add.at(F_p, u, I_p)
            np.add.at(F_p, v, -I_p)

            # SRH recombination
            if self.cfg.enable_srh:
                denom = self.cfg.tau_p * (n + ni) + self.cfg.tau_n * (p + ni)
                R_srh = (n * p - ni * ni) / denom
                dR_dn = (p * denom - (n * p - ni * ni) * self.cfg.tau_p) / (denom * denom)
                dR_dp = (n * denom - (n * p - ni * ni) * self.cfg.tau_n) / (denom * denom)
                F_n -= Q_E * R_srh * vol_semi
                F_p += Q_E * R_srh * vol_semi
            else:
                dR_dn = np.zeros(N)
                dR_dp = np.zeros(N)

            # Apply Dirichlet BC residuals at contacts
            F_psi[c_mask] = psi[c_mask] - psi_bc[c_mask]
            F_n[c_mask] = ln_n[c_mask] - ln_n_bc[c_mask]
            F_p[c_mask] = ln_p[c_mask] - ln_p_bc[c_mask]

            # --- Assemble analytical sparse Jacobian in (psi, ln_n, ln_p) ---
            # Indices: 3*i + 0 (psi), 3*i + 1 (ln_n), 3*i + 2 (ln_p)
            iu, iv = 3 * u, 3 * v
            free_u = ~c_mask[u]
            free_v = ~c_mask[v]

            rr, cc, vv = [], [], []

            def _add(r_idx: np.ndarray, c_idx: np.ndarray, val: np.ndarray, mask: np.ndarray) -> None:
                if np.any(mask):
                    rr.append(r_idx[mask])
                    cc.append(c_idx[mask])
                    vv.append(val[mask])

            # Poisson edge terms
            _add(iu, iu, g_eps, free_u)
            _add(iu, iv, -g_eps, free_u)
            _add(iv, iv, g_eps, free_v)
            _add(iv, iu, -g_eps, free_v)

            # Electron edge terms: I_n = c_n_pref * (Bp * n_v - Bm * n_u)
            dIn_dpsi_v = c_n_pref * (dBp * n[v] + dBm * n[u]) / Vt
            dIn_dpsi_u = -dIn_dpsi_v
            dIn_dlnn_v = c_n_pref * Bp * n[v]
            dIn_dlnn_u = -c_n_pref * Bm * n[u]

            _add(iu + 1, iu, dIn_dpsi_u, free_u)
            _add(iu + 1, iv, dIn_dpsi_v, free_u)
            _add(iu + 1, iu + 1, dIn_dlnn_u, free_u)
            _add(iu + 1, iv + 1, dIn_dlnn_v, free_u)

            _add(iv + 1, iu, -dIn_dpsi_u, free_v)
            _add(iv + 1, iv, -dIn_dpsi_v, free_v)
            _add(iv + 1, iu + 1, -dIn_dlnn_u, free_v)
            _add(iv + 1, iv + 1, -dIn_dlnn_v, free_v)

            # Hole edge terms: I_p = c_p_pref * (Bp * p_u - Bm * p_v)
            dIp_dpsi_v = c_p_pref * (dBp * p[u] + dBm * p[v]) / Vt
            dIp_dpsi_u = -dIp_dpsi_v
            dIp_dlnp_u = c_p_pref * Bp * p[u]
            dIp_dlnp_v = -c_p_pref * Bm * p[v]

            _add(iu + 2, iu, dIp_dpsi_u, free_u)
            _add(iu + 2, iv, dIp_dpsi_v, free_u)
            _add(iu + 2, iu + 2, dIp_dlnp_u, free_u)
            _add(iu + 2, iv + 2, dIp_dlnp_v, free_u)

            _add(iv + 2, iu, -dIp_dpsi_u, free_v)
            _add(iv + 2, iv, -dIp_dpsi_v, free_v)
            _add(iv + 2, iu + 2, -dIp_dlnp_u, free_v)
            _add(iv + 2, iv + 2, -dIp_dlnp_v, free_v)

            # Node local terms (free nodes)
            free_nodes = np.flatnonzero(~c_mask)
            fn3 = 3 * free_nodes
            # Poisson charge: -q*(p - n + net)*vol -> d/dln_n = +q*n*vol, d/dln_p = -q*p*vol
            rr.append(fn3)
            cc.append(fn3 + 1)
            vv.append(Q_E * n[free_nodes] * vol_semi[free_nodes])
            rr.append(fn3)
            cc.append(fn3 + 2)
            vv.append(-Q_E * p[free_nodes] * vol_semi[free_nodes])

            if self.cfg.enable_srh:
                rr.append(fn3 + 1)
                cc.append(fn3 + 1)
                vv.append(-Q_E * dR_dn[free_nodes] * n[free_nodes] * vol_semi[free_nodes])
                rr.append(fn3 + 1)
                cc.append(fn3 + 2)
                vv.append(-Q_E * dR_dp[free_nodes] * p[free_nodes] * vol_semi[free_nodes])
                rr.append(fn3 + 2)
                cc.append(fn3 + 1)
                vv.append(Q_E * dR_dn[free_nodes] * n[free_nodes] * vol_semi[free_nodes])
                rr.append(fn3 + 2)
                cc.append(fn3 + 2)
                vv.append(Q_E * dR_dp[free_nodes] * p[free_nodes] * vol_semi[free_nodes])

            # Contact Dirichlet identity rows
            cnodes = np.flatnonzero(c_mask)
            cn3 = 3 * cnodes
            for off in (0, 1, 2):
                rr.append(cn3 + off)
                cc.append(cn3 + off)
                vv.append(np.ones(len(cnodes), dtype=float))

            J = csc_matrix((np.concatenate(vv), (np.concatenate(rr), np.concatenate(cc))), shape=(3 * N, 3 * N))
            F = np.empty(3 * N, dtype=float)
            F[0::3] = F_psi
            F[1::3] = F_n
            F[2::3] = F_p

            dx = spsolve(J, -F)
            d_psi = dx[0::3]
            d_lnn = dx[1::3]
            d_lnp = dx[2::3]

            # Damping: limit psi step to 0.2 V and log-density step to 4.0
            scale = 1.0
            max_dp = float(np.max(np.abs(d_psi)))
            max_dl = max(float(np.max(np.abs(d_lnn))), float(np.max(np.abs(d_lnp))))
            if max_dp > 0.2:
                scale = min(scale, 0.2 / max_dp)
            if max_dl > 4.0:
                scale = min(scale, 4.0 / max_dl)

            psi += scale * d_psi
            ln_n += scale * d_lnn
            ln_p += scale * d_lnp

            if max_dp < self.cfg.tol and max_dl < self.cfg.tol * 10.0:
                converged = True
                break

        n = ni * np.exp(np.clip(ln_n, -60.0, 60.0))
        p = ni * np.exp(np.clip(ln_p, -60.0, 60.0))

        # Compute terminal currents by summing outgoing carrier fluxes from each contact
        dpsi = (psi[v] - psi[u]) / Vt
        Bp, _ = _bernoulli_and_deriv(dpsi)
        Bm, _ = _bernoulli_and_deriv(-dpsi)
        I_n = c_n_pref * (Bp * n[v] - Bm * n[u])
        I_p = c_p_pref * (Bp * p[u] - Bm * p[v])
        I_tot_edge = I_n + I_p

        currents: dict[str, float] = {}
        for cname, nodes in m.contacts.items():
            nset = set(int(x) for x in nodes)
            I_c = 0.0
            for e_idx in range(len(u)):
                ui, vi = int(u[e_idx]), int(v[e_idx])
                in_u = ui in nset
                in_v = vi in nset
                if in_u and not in_v:
                    I_c += float(I_tot_edge[e_idx])
                elif in_v and not in_u:
                    I_c -= float(I_tot_edge[e_idx])
            currents[cname] = I_c

        return Unstructured3DResult(
            psi=psi,
            n=n,
            p=p,
            currents=currents,
            converged=converged,
            iterations=iters,
        )

    def sweep_bias(
        self,
        terminal: str,
        voltages: np.ndarray,
        fixed_biases: dict[str, float] | None = None,
    ) -> tuple[np.ndarray, dict[str, np.ndarray], Unstructured3DResult]:
        """Continuation sweep on terminal across voltages."""
        vs = np.asarray(voltages, dtype=float)
        base = dict(fixed_biases or {})
        out_I: dict[str, list[float]] = {c: [] for c in self.mesh.contacts}
        state = None
        last_res: Unstructured3DResult | None = None
        for v_val in vs:
            b = {**base, terminal: float(v_val)}
            res = self.solve_bias(b, init_state=state)
            state = (res.psi, res.n, res.p)
            last_res = res
            for c in out_I:
                out_I[c].append(res.currents[c])
        assert last_res is not None
        return vs, {c: np.array(arr, dtype=float) for c, arr in out_I.items()}, last_res
