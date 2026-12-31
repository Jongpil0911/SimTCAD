"""2D Small-Signal AC Admittance, C-V, and f_T Solver for SimTCAD.

Implements clean-room frequency-domain small-signal analysis by linearizing the
coupled 2D finite-volume Poisson + Drift-Diffusion (+ optional SRH trap) system
around a converged DC operating point and solving:

    (J_DC + j * omega * M) * delta_x = b_port

in quasi-Fermi-potential perturbation variables (delta_psi, delta_phi_n, delta_phi_p),
where:
    delta_n = (n_0 / V_T) * (delta_psi - delta_phi_n)
    delta_p = (p_0 / V_T) * (delta_phi_p - delta_psi)

This Slotboom / quasi-Fermi formulation analytically cancels the equilibrium drift-diffusion
terms and keeps the complex AC Jacobian well-conditioned across >20 orders of magnitude
of carrier concentration and sub-Hz to THz frequencies (Laux 1985).

Computes:
  - Full complex terminal admittance matrix Y_ij(omega) = G_ij(omega) + j * omega * C_ij(omega)
    including both conduction current perturbation and displacement current j * omega * delta_Q_i
  - MOS capacitor C-V curves at low frequency (LF) and high frequency (HF)
  - MOSFET short-circuit current gain h_21(omega) = Y_dg(omega) / Y_gg(omega) and cutoff frequency f_T
  - Analytic MOS-C C-V reference curves (Sze & Ng 2007; Nicollian & Brews 1982)

References:
  - S. E. Laux, "Techniques for Small-Signal Analysis of Semiconductor Devices,"
    IEEE Trans. Electron Devices, vol. ED-32, no. 10, pp. 2028-2037, Oct. 1985.
  - S. M. Sze and K. K. Ng, "Physics of Semiconductor Devices," 3rd ed., Wiley, 2007, Ch. 4.
  - E. H. Nicollian and J. R. Brews, "MOS (Metal Oxide Semiconductor) Physics and Technology,"
    Wiley, 1982.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from simtcad.constants import Q_E, MaterialParams
from simtcad.device.physics import (
    auger_recombination,
    bernoulli,
    bernoulli_deriv,
    srh_recombination,
)
from simtcad.device.solver2d import DeviceSolver2D
from simtcad.device.transient import (
    mesh_bulk_traps,
    trap_emission_rates_si,
    trap_region_node_mask,
    TrapSpec,
    TransientSolver2D,
    steady_state_trap_occupancy,
)
from simtcad.geom.mesh2d import Contact, Mesh2D, RegionType


def build_mos_capacitor_2d(
    width_x_um: float = 0.5,
    H_si_um: float = 1.0,
    t_ox_nm: float = 15.0,
    Na_sub: float = 1.0e17,
    workfunction_shift: float = 0.0,
    width_cm: float = 1.0,
    nx: int = 6,
    ny_ox: int = 4,
    ny_si_surf: int = 24,
    ny_si_bulk: int = 12,
) -> Mesh2D:
    """Build a 2D planar p-substrate MOS capacitor mesh (gate on top of SiO2, ohmic bulk at bottom)."""
    Lx = width_x_um * 1.0e-4
    H_si = H_si_um * 1.0e-4
    t_ox = t_ox_nm * 1.0e-7

    x = np.linspace(0.0, Lx, nx)
    y_ox = np.linspace(-t_ox, 0.0, ny_ox + 1)[:-1]
    y_surf_end = min(0.15e-4, 0.4 * H_si)
    s = np.linspace(0.0, 1.0, ny_si_surf + 1)
    y_surf = y_surf_end * (s ** 1.6)
    y_bulk = np.linspace(y_surf_end, H_si, ny_si_bulk + 1)[1:]
    y = np.concatenate([y_ox, y_surf, y_bulk])

    n_x, n_y = x.size, y.size
    y_mid = 0.5 * (y[:-1] + y[1:])
    cell_region = np.full((n_y - 1, n_x - 1), RegionType.SILICON, dtype=np.int8)
    cell_region[y_mid < 0.0, :] = RegionType.OXIDE

    net_doping = np.zeros((n_y, n_x), dtype=np.float64)
    total_doping = np.zeros((n_y, n_x), dtype=np.float64)
    si_y = y >= -1.0e-12
    net_doping[si_y, :] = -Na_sub
    total_doping[si_y, :] = Na_sub

    gate_nodes = np.arange(n_x, dtype=np.int64)
    bulk_nodes = (n_y - 1) * n_x + np.arange(n_x, dtype=np.int64)

    contacts = {
        "gate": Contact(
            name="gate",
            kind="gate",
            node_indices=gate_nodes,
            workfunction_shift=workfunction_shift,
        ),
        "bulk": Contact(
            name="bulk",
            kind="ohmic",
            node_indices=bulk_nodes,
        ),
    }
    return Mesh2D(
        x=x,
        y=y,
        cell_region=cell_region,
        net_doping=net_doping,
        total_doping=total_doping,
        contacts=contacts,
        width=width_cm,
    )


def analytic_mosc_cv(
    Vg: np.ndarray,
    Na: float,
    t_ox_cm: float,
    area_cm2: float = 1.0,
    workfunction_shift: float = 0.0,
    mat: MaterialParams | None = None,
) -> dict[str, np.ndarray]:
    """Analytic 1D p-substrate MOS capacitor C-V curves (Sze & Ng 2007, Ch. 4)."""
    mat = mat or MaterialParams()
    vt = mat.V_T
    ni = mat.ni
    eps_si = mat.eps_si
    eps_ox = mat.eps_ox

    Cox_a = eps_ox / t_ox_cm
    phi_F = vt * math.log(Na / ni)
    V_fb = workfunction_shift - phi_F
    L_D = math.sqrt(eps_si * vt / (Q_E * Na))
    C_fb_a = 1.0 / (1.0 / Cox_a + L_D / eps_si)

    W_max = math.sqrt(2.0 * eps_si * (2.0 * phi_F) / (Q_E * Na))
    C_dmin_a = eps_si / W_max
    C_min_a = 1.0 / (1.0 / Cox_a + 1.0 / C_dmin_a)
    Q_dep_max = math.sqrt(2.0 * eps_si * Q_E * Na * (2.0 * phi_F))
    V_th = V_fb + 2.0 * phi_F + Q_dep_max / Cox_a

    u_grid = np.linspace(-15.0, 2.0 * phi_F / vt + 20.0, 4000)
    p0 = Na
    n0 = (ni * ni) / Na
    ratio = n0 / p0

    term_p = np.exp(-np.clip(u_grid, -40.0, 40.0)) + u_grid - 1.0
    term_n = ratio * (np.exp(np.clip(u_grid, -40.0, 40.0)) - u_grid - 1.0)
    F_sq = np.maximum(term_p + term_n, 0.0)
    F_u = np.sqrt(F_sq)
    sgn = np.where(u_grid >= 0.0, 1.0, -1.0)

    pref = math.sqrt(2.0) * eps_si * vt / L_D
    Qs = -sgn * pref * F_u
    Vg_grid = V_fb + u_grid * vt - Qs / Cox_a

    dFsq_du = (-np.exp(-np.clip(u_grid, -40.0, 40.0)) + 1.0) + ratio * (
        np.exp(np.clip(u_grid, -40.0, 40.0)) - 1.0
    )
    near_zero = np.abs(u_grid) < 1.0e-4
    Cs_lf = np.where(
        near_zero,
        eps_si / L_D,
        (eps_si / (math.sqrt(2.0) * L_D)) * np.abs(dFsq_du) / np.maximum(F_u, 1.0e-30),
    )
    C_lf_grid = 1.0 / (1.0 / Cox_a + 1.0 / Cs_lf)

    Cs_hf_dep = np.where(
        u_grid <= 0.0,
        Cs_lf,
        np.where(
            u_grid * vt < 2.0 * phi_F,
            (eps_si / (math.sqrt(2.0) * L_D))
            * np.abs(1.0 - np.exp(-np.clip(u_grid, 0.0, 40.0)))
            / np.maximum(np.sqrt(np.maximum(term_p, 1.0e-30)), 1.0e-30),
            C_dmin_a,
        ),
    )
    Cs_hf = np.where(near_zero, eps_si / L_D, Cs_hf_dep)
    C_hf_grid = 1.0 / (1.0 / Cox_a + 1.0 / Cs_hf)

    order = np.argsort(Vg_grid)
    Vg_s = Vg_grid[order]
    C_lf_out = np.interp(Vg, Vg_s, C_lf_grid[order]) * area_cm2
    C_hf_out = np.interp(Vg, Vg_s, C_hf_grid[order]) * area_cm2

    return {
        "Cox": np.full_like(Vg, Cox_a * area_cm2, dtype=np.float64),
        "C_lf": C_lf_out,
        "C_hf": C_hf_out,
        "C_fb": np.array([C_fb_a * area_cm2]),
        "C_min": np.array([C_min_a * area_cm2]),
        "V_fb": np.array([V_fb]),
        "V_th": np.array([V_th]),
    }


@dataclass
class ACPointResult:
    """Small-signal AC admittance solution at a single DC bias and frequency."""

    freq_hz: float
    omega: float
    biases: dict[str, float]
    ports: list[str]
    Y: np.ndarray        # (n_ports, n_ports) complex128 admittance matrix [S]
    G: np.ndarray        # (n_ports, n_ports) float64 conductance Re(Y) [S]
    C: np.ndarray        # (n_ports, n_ports) float64 capacitance Im(Y)/omega [F]

    def y(self, i: str, j: str) -> complex:
        return complex(self.Y[self.ports.index(i), self.ports.index(j)])

    def g(self, i: str, j: str) -> float:
        return float(self.G[self.ports.index(i), self.ports.index(j)])

    def c(self, i: str, j: str) -> float:
        return float(self.C[self.ports.index(i), self.ports.index(j)])


@dataclass
class CVSweepResult:
    """Small-signal C-V sweep result."""

    terminal: str
    measure_terminal: str
    freq_hz: float
    biases: np.ndarray
    C: np.ndarray        # [F]
    G: np.ndarray        # [S]
    converged: bool


@dataclass
class FTResult:
    """MOSFET small-signal current gain h_21(f) and cutoff frequency f_T extraction."""

    biases: dict[str, float]
    freqs_hz: np.ndarray
    h21_mag: np.ndarray
    Y_dg: np.ndarray
    Y_gg: np.ndarray
    gm_dc: float
    Cgg_lf: float
    fT_hz: float
    fT_quasistatic_hz: float


class ACSolver2D:
    """Frequency-domain small-signal AC solver for 2D FVM Poisson + Drift-Diffusion.

    Uses quasi-Fermi perturbation variables (dpsi, dphi_n, dphi_p) [V] to avoid
    catastrophic cancellation in equilibrium and deep-inversion regimes.
    """

    def __init__(
        self,
        solver: DeviceSolver2D,
        traps: Sequence[TrapSpec] | None = None,
    ) -> None:
        self.solver = solver
        self.mesh = solver.mesh
        self.mat = solver.mat
        self.traps: list[TrapSpec] = list(traps) if traps is not None else mesh_bulk_traps(solver.mesh)

        self.n_nodes = solver.n_nodes
        self.si_nodes = solver.si_nodes
        self.n_si = solver.n_si
        self.n_dof = solver.n_dof
        self.V_T = solver.V_T

        self._eu_si = solver.node_to_si[solver.si_edge_u]
        self._ev_si = solver.node_to_si[solver.si_edge_v]
        self._ohmic_si_idx = np.where(solver.ohmic_node_mask[self.si_nodes])[0]
        self._dir_psi_idx = np.where(solver.psi_dirichlet_mask)[0]

        self._dir_dof_mask = np.zeros(self.n_dof, dtype=bool)
        self._dir_dof_mask[self._dir_psi_idx] = True
        self._dir_dof_mask[self.n_nodes + self._ohmic_si_idx] = True
        self._dir_dof_mask[self.n_nodes + self.n_si + self._ohmic_si_idx] = True
        self._dir_dofs = np.where(self._dir_dof_mask)[0]

    def _assemble_ac_system(
        self,
        psi: np.ndarray,
        n: np.ndarray,
        p: np.ndarray,
        omega: float,
    ) -> tuple[sparse.csc_matrix, dict[str, np.ndarray]]:
        """Assemble complex AC matrix in (dpsi, dphi_n, dphi_p) [V] variables.

        Using delta_n = (n/V_T)*(dpsi - dphi_n), delta_p = (p/V_T)*(dphi_p - dpsi):
          - Edge electron current perturbation:
              dI_n = c_psi_u * dpsi_u + c_psi_v * dpsi_v + c_phin_u * dphi_n_u + c_phin_v * dphi_n_v
            with c_psi_v = (k_n/V_T) * B'(-delta) * (n_u - e^{-delta}*n_v)  [= 0 at eq!]
                 c_psi_u = -(k_n/V_T) * B'(delta) * (n_v - e^{delta}*n_u)   [= 0 at eq!]
                 c_phin_u = +(k_n/V_T) * B(-delta) * n_u
                 c_phin_v = -(k_n/V_T) * B(delta) * n_v
          - Edge hole current perturbation:
              dI_p = p_psi_u * dpsi_u + p_psi_v * dpsi_v + p_phip_u * dphi_p_u + p_phip_v * dphi_p_v
            with p_psi_v = (k_p/V_T) * B'(delta) * (p_u - e^{delta}*p_v)    [= 0 at eq!]
                 p_psi_u = (k_p/V_T) * B'(-delta) * (e^{-delta}*p_u - p_v)  [= 0 at eq!]
                 p_phip_u = +(k_p/V_T) * B(delta) * p_u
                 p_phip_v = -(k_p/V_T) * B(-delta) * p_v
          - Ohmic contact BCs: dn = dp = 0 => dphi_n = dpsi, dphi_p = dpsi (= dV_contact).
        """
        s = self.solver
        vt = self.V_T
        n_nodes = self.n_nodes
        n_si = self.n_si
        n_dof = self.n_dof

        pu, pv, pc = s.edge_u, s.edge_v, s.edge_pois_coeff
        eu, ev, ed, ew = s.si_edge_u, s.si_edge_v, s.si_edge_d, s.si_edge_w
        ew_n, ew_p = getattr(s, 'si_edge_w_n', ew), getattr(s, 'si_edge_w_p', ew)
        eu_si = self._eu_si
        ev_si = self._ev_si
        si_nodes = self.si_nodes
        vol_si = s.vol_si[si_nodes]
        off_n = n_nodes
        off_p = n_nodes + n_si
        idx_n_all = off_n + np.arange(n_si)
        idx_p_all = off_p + np.arange(n_si)

        mu_n_e, mu_p_e = s._edge_mobilities(psi)
        Dn_e = mu_n_e * vt
        Dp_e = mu_p_e * vt

        delta = (psi[ev] - psi[eu]) / vt
        Bp = bernoulli(delta)
        Bm = bernoulli(-delta)
        dBp = bernoulli_deriv(delta)
        dBm = bernoulli_deriv(-delta)

        # Safe exponentials for exact cancellation terms (clipped only where B' vanishes anyway)
        exp_pos = np.exp(np.clip(delta, -50.0, 50.0))
        exp_neg = np.exp(np.clip(-delta, -50.0, 50.0))

        kn_vt = (ew_n * Q_E * Dn_e / ed) / vt
        # Exact cancellation form (identically zero when n_v = n_u * exp(delta))
        dIn_dpsi_v = kn_vt * dBm * (n[eu] - exp_neg * n[ev])
        dIn_dpsi_u = -kn_vt * dBp * (n[ev] - exp_pos * n[eu])
        dIn_dphin_u = kn_vt * Bm * n[eu]
        dIn_dphin_v = -kn_vt * Bp * n[ev]

        kp_vt = (ew_p * Q_E * Dp_e / ed) / vt
        # Exact cancellation form (identically zero when p_u = p_v * exp(delta))
        dIp_dpsi_v = kp_vt * dBp * (p[eu] - exp_pos * p[ev])
        dIp_dpsi_u = kp_vt * dBm * (exp_neg * p[eu] - p[ev])
        dIp_dphip_u = kp_vt * Bp * p[eu]
        dIp_dphip_v = -kp_vt * Bm * p[ev]

        n_si_val = n[si_nodes]
        p_si_val = p[si_nodes]
        n_vt = n_si_val / vt
        p_vt = p_si_val / vt

        dR_dn = np.zeros(n_si, dtype=np.float64)
        dR_dp = np.zeros(n_si, dtype=np.float64)
        if s.config.enable_srh:
            _, drn_s, drp_s = srh_recombination(n_si_val, p_si_val, self.mat)
            dR_dn += drn_s
            dR_dp += drp_s
        if s.config.enable_auger:
            _, drn_a, drp_a = auger_recombination(n_si_val, p_si_val, self.mat)
            dR_dn += drn_a
            dR_dp += drp_a

        # Frequency-dependent SRH trap contributions
        drho_t_dn = np.zeros(n_si, dtype=np.complex128)
        drho_t_dp = np.zeros(n_si, dtype=np.complex128)
        dUn_t_dn = np.zeros(n_si, dtype=np.complex128)
        dUn_t_dp = np.zeros(n_si, dtype=np.complex128)
        dUp_t_dn = np.zeros(n_si, dtype=np.complex128)
        dUp_t_dp = np.zeros(n_si, dtype=np.complex128)

        for tr in self.traps:
            cn, cp, en, ep = tr.rate_parameters(self.mat)
            en, ep = trap_emission_rates_si(s, tr, cn, cp, en, ep)
            if tr.node_mask is not None:
                mask = np.asarray(tr.node_mask, dtype=bool).ravel()
                Nt = np.where(mask[si_nodes], tr.conc, 0.0)
            else:
                Nt = np.full(n_si, tr.conc, dtype=np.float64)
            if tr.region_ids:
                Nt = np.where(trap_region_node_mask(s.mesh, tr.region_ids)[si_nodes], Nt, 0.0)
            Nt = np.where(s.ohmic_node_mask[si_nodes], 0.0, Nt)

            ft0 = steady_state_trap_occupancy(n_si_val, p_si_val, tr, self.mat)
            B0 = cn * n_si_val + en + cp * p_si_val + ep
            denom = B0 + 1j * omega
            dft_dn = (cn * (1.0 - ft0)) / denom
            dft_dp = (-cp * ft0) / denom

            drho_t_dn -= Nt * dft_dn
            drho_t_dp -= Nt * dft_dp
            dUn_t_dn += Nt * (cn * (1.0 - ft0) - (cn * n_si_val + en) * dft_dn)
            dUn_t_dp += Nt * (-(cn * n_si_val + en) * dft_dp)
            dUp_t_dn += Nt * ((cp * p_si_val + ep) * dft_dn)
            dUp_t_dp += Nt * (cp * ft0 + (cp * p_si_val + ep) * dft_dp)

        # Chain rule from (dn, dp) to (dpsi, dphi_n, dphi_p):
        #   dn = n_vt * (dpsi - dphi_n),  dp = p_vt * (dphi_p - dpsi)
        rows_l, cols_l, vals_l = [], [], []

        def add_blk(r: np.ndarray, c_: np.ndarray, v_: np.ndarray) -> None:
            rows_l.append(r)
            cols_l.append(c_)
            vals_l.append(np.asarray(v_, dtype=np.complex128))

        # 1. Poisson: L_pois * dpsi - q*vol*(dp - dn + drho_t_dn*dn + drho_t_dp*dp) = 0
        #    = L_pois * dpsi + q*vol*( (1 - drho_t_dn)*dn + (-1 - drho_t_dp)*dp )
        add_blk(pu, pu, pc)
        add_blk(pv, pv, pc)
        add_blk(pu, pv, -pc)
        add_blk(pv, pu, -pc)

        q_vol = Q_E * vol_si
        c_dn_pois = q_vol * (1.0 - drho_t_dn) * n_vt
        c_dp_pois = q_vol * (-1.0 - drho_t_dp) * p_vt
        add_blk(si_nodes, si_nodes, c_dn_pois - c_dp_pois)
        add_blk(si_nodes, idx_n_all, -c_dn_pois)
        add_blk(si_nodes, idx_p_all, c_dp_pois)

        # 2. Electron continuity: div(dI_n) - q*vol*((dR_dn + dUn_t_dn + j*w)*dn + (dR_dp + dUn_t_dp)*dp) = 0
        r_eu_n = off_n + eu_si
        r_ev_n = off_n + ev_si
        add_blk(r_eu_n, eu, dIn_dpsi_u)
        add_blk(r_eu_n, ev, dIn_dpsi_v)
        add_blk(r_ev_n, eu, -dIn_dpsi_u)
        add_blk(r_ev_n, ev, -dIn_dpsi_v)
        add_blk(r_eu_n, r_eu_n, dIn_dphin_u)
        add_blk(r_eu_n, r_ev_n, dIn_dphin_v)
        add_blk(r_ev_n, r_eu_n, -dIn_dphin_u)
        add_blk(r_ev_n, r_ev_n, -dIn_dphin_v)

        gn_dn = -q_vol * (dR_dn + dUn_t_dn + 1j * omega) * n_vt
        gn_dp = -q_vol * (dR_dp + dUn_t_dp) * p_vt
        add_blk(idx_n_all, si_nodes, gn_dn - gn_dp)
        add_blk(idx_n_all, idx_n_all, -gn_dn)
        add_blk(idx_n_all, idx_p_all, gn_dp)

        # 3. Hole continuity: div(dI_p) + q*vol*((dR_dn + dUp_t_dn)*dn + (dR_dp + dUp_t_dp + j*w)*dp) = 0
        r_eu_p = off_p + eu_si
        r_ev_p = off_p + ev_si
        add_blk(r_eu_p, eu, dIp_dpsi_u)
        add_blk(r_eu_p, ev, dIp_dpsi_v)
        add_blk(r_ev_p, eu, -dIp_dpsi_u)
        add_blk(r_ev_p, ev, -dIp_dpsi_v)
        add_blk(r_eu_p, r_eu_p, dIp_dphip_u)
        add_blk(r_eu_p, r_ev_p, dIp_dphip_v)
        add_blk(r_ev_p, r_eu_p, -dIp_dphip_u)
        add_blk(r_ev_p, r_ev_p, -dIp_dphip_v)

        gp_dn = q_vol * (dR_dn + dUp_t_dn) * n_vt
        gp_dp = q_vol * (dR_dp + dUp_t_dp + 1j * omega) * p_vt
        add_blk(idx_p_all, si_nodes, gp_dn - gp_dp)
        add_blk(idx_p_all, idx_n_all, -gp_dn)
        add_blk(idx_p_all, idx_p_all, gp_dp)

        rows_all = np.concatenate(rows_l)
        cols_all = np.concatenate(cols_l)
        vals_all = np.concatenate(vals_l)

        keep = ~self._dir_dof_mask[rows_all]
        rows_final = np.concatenate([rows_all[keep], self._dir_dofs])
        cols_final = np.concatenate([cols_all[keep], self._dir_dofs])
        vals_final = np.concatenate([vals_all[keep], np.ones(self._dir_dofs.size, dtype=np.complex128)])

        J_ac = sparse.coo_matrix((vals_final, (rows_final, cols_final)), shape=(n_dof, n_dof)).tocsc()

        edge_derivs = {
            "dIn_dpsi_u": dIn_dpsi_u,
            "dIn_dpsi_v": dIn_dpsi_v,
            "dIn_dphin_u": dIn_dphin_u,
            "dIn_dphin_v": dIn_dphin_v,
            "dIp_dpsi_u": dIp_dpsi_u,
            "dIp_dpsi_v": dIp_dpsi_v,
            "dIp_dphip_u": dIp_dphip_u,
            "dIp_dphip_v": dIp_dphip_v,
        }
        return J_ac, edge_derivs

    def _compute_ac_currents(
        self,
        dpsi: np.ndarray,
        dphin: np.ndarray,
        dphip: np.ndarray,
        omega: float,
        edge_derivs: dict[str, np.ndarray],
        ports: Sequence[str],
    ) -> np.ndarray:
        """Compute complex small-signal terminal currents I_i = I_cond_i + j * omega * Q_i."""
        s = self.solver
        eu, ev = s.si_edge_u, s.si_edge_v
        pu, pv, pc = s.edge_u, s.edge_v, s.edge_pois_coeff

        dIn_uv = (
            edge_derivs["dIn_dpsi_u"] * dpsi[eu]
            + edge_derivs["dIn_dpsi_v"] * dpsi[ev]
            + edge_derivs["dIn_dphin_u"] * dphin[eu]
            + edge_derivs["dIn_dphin_v"] * dphin[ev]
        )
        dIp_uv = (
            edge_derivs["dIp_dpsi_u"] * dpsi[eu]
            + edge_derivs["dIp_dpsi_v"] * dpsi[ev]
            + edge_derivs["dIp_dphip_u"] * dphip[eu]
            + edge_derivs["dIp_dphip_v"] * dphip[ev]
        )
        dItot_uv = dIn_uv + dIp_uv

        node_cond = np.zeros(self.n_nodes, dtype=np.complex128)
        np.add.at(node_cond, eu, dItot_uv)
        np.add.at(node_cond, ev, -dItot_uv)

        dD_uv = pc * (dpsi[pu] - dpsi[pv])
        node_q = np.zeros(self.n_nodes, dtype=np.complex128)
        np.add.at(node_q, pu, dD_uv)
        np.add.at(node_q, pv, -dD_uv)

        I_out = np.zeros(len(ports), dtype=np.complex128)
        for idx, name in enumerate(ports):
            c = self.mesh.contacts[name]
            i_cond = np.sum(node_cond[c.node_indices]) if c.kind == "ohmic" else 0.0 + 0.0j
            q_c = np.sum(node_q[c.node_indices])
            I_out[idx] = self.mesh.width * (i_cond + 1j * omega * q_c)
        return I_out

    def solve_frequency(
        self,
        freq_hz: float,
        biases: dict[str, float] | None = None,
        ports: Sequence[str] | None = None,
        solve_dc: bool = True,
    ) -> ACPointResult:
        """Compute the complex small-signal admittance matrix Y(f) at a DC bias point."""
        s = self.solver
        port_list = list(ports) if ports is not None else list(self.mesh.contacts.keys())
        n_ohmic = sum(1 for c in self.mesh.contacts.values() if c.kind == "ohmic")

        if biases is not None and solve_dc:
            if self.traps:
                if n_ohmic <= 1:
                    s.solve_equilibrium(biases)
                ts = TransientSolver2D(s, traps=self.traps)
                ts.solve_dc_with_traps(biases)
            elif n_ohmic <= 1:
                s.solve_equilibrium(biases)
            else:
                if not s._initialized:
                    s.solve_equilibrium({name: 0.0 for name in self.mesh.contacts})
                s.solve_bias(biases)
        elif not s._initialized:
            s.solve_equilibrium({name: 0.0 for name in self.mesh.contacts})

        cur_biases = dict(biases) if biases is not None else {name: 0.0 for name in self.mesh.contacts}
        omega = 2.0 * math.pi * float(freq_hz)
        J_ac, edge_derivs = self._assemble_ac_system(s.psi, s.n, s.p, omega)

        # Row-equilibrate before LU factorization
        row_scale = np.asarray(np.abs(J_ac).max(axis=1).toarray()).ravel()
        row_scale = np.where(row_scale > 0.0, row_scale, 1.0)
        inv_row_scale = 1.0 / row_scale
        J_scaled = (sparse.diags(inv_row_scale) @ J_ac).tocsc()
        lu = splu(J_scaled)

        n_ports = len(port_list)
        Y = np.zeros((n_ports, n_ports), dtype=np.complex128)
        off_n = self.n_nodes
        off_p = self.n_nodes + self.n_si

        for j_col, exc_port in enumerate(port_list):
            rhs = np.zeros(self.n_dof, dtype=np.complex128)
            c_exc = self.mesh.contacts[exc_port]
            # Unit voltage excitation dV = 1 V:
            #   dpsi = 1 V on all nodes of exc_port
            #   dphi_n = 1 V, dphi_p = 1 V on ohmic nodes of exc_port (since dn = dp = 0)
            rhs[c_exc.node_indices] = 1.0
            if c_exc.kind == "ohmic":
                si_c = s.node_to_si[c_exc.node_indices]
                si_c = si_c[si_c >= 0]
                rhs[off_n + si_c] = 1.0
                rhs[off_p + si_c] = 1.0

            dx = lu.solve(rhs * inv_row_scale)
            dpsi = dx[: self.n_nodes]
            dphin = np.zeros(self.n_nodes, dtype=np.complex128)
            dphip = np.zeros(self.n_nodes, dtype=np.complex128)
            dphin[self.si_nodes] = dx[off_n:off_p]
            dphip[self.si_nodes] = dx[off_p:]

            Y[:, j_col] = self._compute_ac_currents(dpsi, dphin, dphip, omega, edge_derivs, port_list)

        G = np.real(Y)
        C = np.imag(Y) / omega if omega > 0.0 else np.zeros_like(G)
        return ACPointResult(
            freq_hz=float(freq_hz),
            omega=omega,
            biases=cur_biases,
            ports=port_list,
            Y=Y,
            G=G,
            C=C,
        )

    def sweep_cv(
        self,
        terminal: str,
        values: np.ndarray | Sequence[float],
        freq_hz: float,
        fixed_biases: dict[str, float] | None = None,
        measure_terminal: str | None = None,
        reset_equilibrium: bool = False,
    ) -> CVSweepResult:
        """Sweep DC bias on one terminal and extract small-signal C(V) and G(V)."""
        s = self.solver
        if reset_equilibrium or not s._initialized:
            s.solve_equilibrium({name: 0.0 for name in self.mesh.contacts})

        base = {name: 0.0 for name in self.mesh.contacts}
        if fixed_biases:
            base.update(fixed_biases)

        meas = measure_terminal or terminal
        vals = np.asarray(values, dtype=np.float64)
        C_arr = np.zeros(vals.size, dtype=np.float64)
        G_arr = np.zeros(vals.size, dtype=np.float64)
        all_ok = True

        ts = TransientSolver2D(s, traps=self.traps) if self.traps else None
        n_ohmic = sum(1 for c in self.mesh.contacts.values() if c.kind == "ohmic")

        for k, v in enumerate(vals):
            biases = dict(base)
            biases[terminal] = float(v)
            if ts is not None:
                if n_ohmic <= 1:
                    s.solve_equilibrium(biases)
                _, _, _, _, ok = ts.solve_dc_with_traps(biases)
            elif n_ohmic <= 1:
                res = s.solve_equilibrium(biases)
                ok = res.converged
            else:
                res = s.solve_bias(biases)
                ok = res.converged
            all_ok = all_ok and ok

            ports_req = [meas, terminal] if meas != terminal else [terminal]
            ac_pt = self.solve_frequency(freq_hz, biases=biases, ports=ports_req, solve_dc=False)
            C_arr[k] = ac_pt.c(meas, terminal)
            G_arr[k] = ac_pt.g(meas, terminal)

        return CVSweepResult(
            terminal=terminal,
            measure_terminal=meas,
            freq_hz=float(freq_hz),
            biases=vals,
            C=C_arr,
            G=G_arr,
            converged=all_ok,
        )

    def extract_ft(
        self,
        biases: dict[str, float],
        freqs_hz: np.ndarray | Sequence[float] | None = None,
        gate: str = "gate",
        drain: str = "drain",
    ) -> FTResult:
        """Extract MOSFET small-signal current gain |h_21(f)| = |Y_dg / Y_gg| and cutoff frequency f_T."""
        s = self.solver
        if not s._initialized:
            s.solve_equilibrium({name: 0.0 for name in self.mesh.contacts})
        if self.traps:
            ts = TransientSolver2D(s, traps=self.traps)
            ts.solve_dc_with_traps(biases)
        else:
            s.solve_bias(biases)

        freqs = np.logspace(6, 11, 26) if freqs_hz is None else np.asarray(freqs_hz, dtype=np.float64)
        ports = list(self.mesh.contacts.keys())
        Y_dg = np.zeros(freqs.size, dtype=np.complex128)
        Y_gg = np.zeros(freqs.size, dtype=np.complex128)

        for k, f in enumerate(freqs):
            pt = self.solve_frequency(float(f), biases=biases, ports=ports, solve_dc=False)
            Y_dg[k] = pt.y(drain, gate)
            Y_gg[k] = pt.y(gate, gate)

        h21_mag = np.abs(Y_dg) / np.maximum(np.abs(Y_gg), 1.0e-30)
        gm_dc = float(abs(np.real(Y_dg[0])))
        Cgg_lf = float(np.imag(Y_gg[0]) / (2.0 * math.pi * freqs[0]))
        fT_qs = gm_dc / (2.0 * math.pi * Cgg_lf) if Cgg_lf > 0.0 else float("nan")

        log_f = np.log10(freqs)
        log_h = np.log10(np.maximum(h21_mag, 1.0e-30))
        fT_cross = fT_qs
        for k in range(freqs.size - 1):
            if (log_h[k] >= 0.0 and log_h[k + 1] <= 0.0) or (log_h[k] <= 0.0 and log_h[k + 1] >= 0.0):
                if abs(log_h[k + 1] - log_h[k]) > 1.0e-12:
                    frac = (0.0 - log_h[k]) / (log_h[k + 1] - log_h[k])
                    fT_cross = float(10.0 ** (log_f[k] + frac * (log_f[k + 1] - log_f[k])))
                    break

        return FTResult(
            biases=dict(biases),
            freqs_hz=freqs,
            h21_mag=h21_mag,
            Y_dg=Y_dg,
            Y_gg=Y_gg,
            gm_dc=gm_dc,
            Cgg_lf=Cgg_lf,
            fT_hz=fT_cross,
            fT_quasistatic_hz=fT_qs,
        )
