"""Density-Gradient (DG) quantum confinement model in 1D and 2D.

Clean-room implementation based on primary peer-reviewed literature:
  - M. G. Ancona and H. F. Tiersten, "Macroscopic physics of the silicon inversion layer,"
    Phys. Rev. B 35, 7959-7965 (1987).
  - M. G. Ancona and G. J. Iafrate, "Quantum correction to the equation of state of an
    electron gas in a semiconductor," Phys. Rev. B 39, 9536-9540 (1989).
  - M. G. Ancona et al., "Density-gradient analysis of MOS tunneling,"
    IEEE Trans. Electron Devices 47, 2310-2319 (2000).
  - A. Wettstein, A. Schenk, and W. Fichtner, "Quantum device-simulation with the
    density-gradient model on unstructured grids,"
    IEEE Trans. Electron Devices 48, 279-284 (2001).

Sign convention (matching simtcad.device.quantum_sp1d and DeviceSolver2D):
  With E_c(r) = -q * psi(r) - chi(r) and E_F = -q * phi_n:
    Lambda_n = +2 * b_n * (nabla^2 s) / s  [V],   where s = sqrt(n / n_ref)
    b_n = gamma_n * hbar^2 / (12 * q * m_n^*)  [V * cm^2]
  Near a repulsive interface (s -> 0), nabla^2 s / s < 0 so Lambda_n < 0, which lowers
  the effective electron potential psi_eff = psi + Lambda_n (equivalently raises the
  effective conduction band edge E_{c,eff} = E_c - q * Lambda_n) and suppresses n.

  The electron density obeys:
    n = N_c * F_{1/2}( (psi + chi + Lambda_n - phi_n) / V_T )   (Fermi-Dirac)
    n = N_c * exp( (psi + chi + Lambda_n - phi_n) / V_T )       (Boltzmann)

Units: CGS-cm-V-s (cm, V, C, s, K, eV, cm^-3, cm^-2).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from simtcad.constants import EPS_0, K_B, Q_E
from simtcad.device.quantum_sp1d import (
    HBAR2_OVER_2M0_EV_CM2,
    _assemble_poisson_1d,
    _control_volumes_1d,
    build_gan1d_grid,
    build_mos1d_grid,
)
from simtcad.device.statistics import (
    fermi_half,
    fermi_mhalf,
    inv_fermi_half,
)
from simtcad.materials import (
    algan_material,
    gan_material,
    interface_polarization_charge,
    silicon_material,
    sio2_material,
)


def dg_b_coeff(m_eff: np.ndarray | float, gamma: float = 1.0) -> np.ndarray | float:
    """Return 2 * b_n = gamma * hbar^2 / (6 * q * m_n^*) in [V * cm^2].

    Note: HBAR2_OVER_2M0_EV_CM2 = hbar^2 / (2 * m_0 * q) [V * cm^2], so
          2 * b_n = (gamma / (3 * m_eff)) * HBAR2_OVER_2M0_EV_CM2.
    """
    return (gamma / (3.0 * np.asarray(m_eff, dtype=np.float64))) * HBAR2_OVER_2M0_EV_CM2


@dataclass
class DG1DResult:
    """1D Density-Gradient (or Classical) equilibrium solution."""

    y: np.ndarray                  # Full 1D grid [cm]
    psi: np.ndarray                # Electrostatic potential [V]
    Ec: np.ndarray                 # Classical conduction band edge [eV]
    Ec_eff: np.ndarray             # Effective conduction band edge Ec - q*Lambda_n [eV]
    Ev: np.ndarray                 # Valence band edge [eV]
    n: np.ndarray                  # Electron density [cm^-3]
    p: np.ndarray                  # Hole density [cm^-3]
    lambda_n: np.ndarray           # Quantum potential Lambda_n [V] (<=0 near interface)
    ns: float                      # Integrated sheet electron density [cm^-2]
    centroid_cm: float             # Charge centroid relative to y_ref_cm [cm]
    peak_y_cm: float               # Peak electron density position relative to y_ref_cm [cm]
    y_ref_cm: float
    converged: bool
    iterations: int
    residual_norm: float
    Vg: float = 0.0
    gamma_n: float = 1.0
    m_eff_n: float = 0.19


def _eta_and_deta_ds(
    s: np.ndarray,
    Nc: np.ndarray,
    n_ref: float,
    statistics: str = "fermi",
    s_floor: float = 1e-18,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute eta_n(s) and d(s * eta_n(s))/ds safely for s >= 0.

    Returns (s * eta_n, d(s * eta_n)/ds) so the product vanishes smoothly as s -> 0.
    """
    s_safe = np.maximum(s, s_floor)
    ratio = (n_ref * s_safe * s_safe) / Nc
    if statistics == "fermi":
        # Clip ratio for inv_fermi_half domain
        ratio_c = np.clip(ratio, 1e-30, 1e8)
        eta = inv_fermi_half(ratio_c)
        fmh = np.maximum(fermi_mhalf(eta), 1e-30)
        # d(eta)/ds = (d(eta)/d(ratio)) * (2 * n_ref * s / Nc) = (1 / F_{-1/2}(eta)) * (2 * ratio / s)
        # Therefore s * d(eta)/ds = 2 * ratio / F_{-1/2}(eta)
        s_deta_ds = 2.0 * ratio_c / fmh
    else:
        eta = np.log(np.maximum(ratio, 1e-300))
        s_deta_ds = np.full_like(s_safe, 2.0)

    s_eta = s * eta
    d_s_eta_ds = eta + s_deta_ds
    # For strictly zero Dirichlet nodes, keep finite
    zero_mask = s <= 0.0
    if np.any(zero_mask):
        s_eta = np.where(zero_mask, 0.0, s_eta)
        d_s_eta_ds = np.where(zero_mask, 0.0, d_s_eta_ds)
    return s_eta, d_s_eta_ds


def solve_classical_1d(
    y: np.ndarray,
    eps_edge: np.ndarray,
    chi_node: np.ndarray,
    Eg_node: np.ndarray,
    Nc_node: np.ndarray,
    Nv_node: np.ndarray,
    is_semi: np.ndarray,
    doping_net: np.ndarray,
    psi_top: float,
    psi_bot: float,
    sheet_charges: list[tuple[int, float]] | None = None,
    T: float = 300.0,
    statistics: str = "fermi",
    y_ref_cm: float = 0.0,
    Vg: float = 0.0,
    eval_mask: np.ndarray | None = None,
    include_holes: bool = True,
) -> DG1DResult:
    """Solve 1D classical (Boltzmann or Fermi-Dirac) Poisson equation on grid y."""
    N = y.size
    vt = K_B * T / Q_E
    _, h = _control_volumes_1d(y)
    A_pois = _assemble_poisson_1d(y, eps_edge)

    sigma_vec = np.zeros(N, dtype=np.float64)
    if sheet_charges:
        for idx_s, sig_c_cm2 in sheet_charges:
            sigma_vec[idx_s] += sig_c_cm2

    psi = np.linspace(psi_top, psi_bot, N, dtype=np.float64)
    psi[0] = psi_top
    psi[-1] = psi_bot

    converged = False
    res_norm = 1.0
    n = np.zeros(N)
    p = np.zeros(N)

    for it in range(1, 80):
        Ec = -psi - chi_node
        Ev = Ec - Eg_node
        n = np.zeros(N)
        dn = np.zeros(N)
        p = np.zeros(N)
        dp = np.zeros(N)

        eta_n = np.clip(-Ec[is_semi] / vt, -80.0, 45.0)
        if statistics == "fermi":
            n[is_semi] = Nc_node[is_semi] * fermi_half(eta_n)
            dn[is_semi] = (Nc_node[is_semi] / vt) * fermi_mhalf(eta_n)
        else:
            en = np.exp(eta_n)
            n[is_semi] = Nc_node[is_semi] * en
            dn[is_semi] = n[is_semi] / vt

        if include_holes:
            eta_p = np.clip(Ev[is_semi] / vt, -80.0, 45.0)
            if statistics == "fermi":
                p[is_semi] = Nv_node[is_semi] * fermi_half(eta_p)
                dp[is_semi] = -(Nv_node[is_semi] / vt) * fermi_mhalf(eta_p)
            else:
                ep = np.exp(eta_p)
                p[is_semi] = Nv_node[is_semi] * ep
                dp[is_semi] = -p[is_semi] / vt

        res = A_pois @ psi - Q_E * h * (p - n + doping_net) - sigma_vec
        res[0] = 0.0
        res[-1] = 0.0
        res_norm = float(np.max(np.abs(res)))

        jac = (A_pois + sparse.diags(Q_E * h * (dn - dp), format="csc")).tolil()
        jac[0, :] = 0.0
        jac[0, 0] = 1.0
        jac[-1, :] = 0.0
        jac[-1, -1] = 1.0
        dpsi = spsolve(jac.tocsc(), -res)
        max_step = float(np.max(np.abs(dpsi)))
        if max_step > 4.0 * vt:
            dpsi *= (4.0 * vt) / max_step
        psi += dpsi
        psi[0] = psi_top
        psi[-1] = psi_bot
        if max_step < 1e-9:
            converged = True
            break

    Ec = -psi - chi_node
    Ev = Ec - Eg_node
    mask = is_semi if eval_mask is None else eval_mask
    ns = float(np.sum(h[mask] * n[mask]))
    if ns > 1e-10:
        centroid_cm = float(np.sum(h[mask] * n[mask] * (y[mask] - y_ref_cm)) / ns)
        peak_idx = np.where(mask)[0][int(np.argmax(n[mask]))]
        peak_y_cm = float(y[peak_idx] - y_ref_cm)
    else:
        centroid_cm = 0.0
        peak_y_cm = 0.0

    return DG1DResult(
        y=y,
        psi=psi,
        Ec=Ec,
        Ec_eff=Ec.copy(),
        Ev=Ev,
        n=n,
        p=p,
        lambda_n=np.zeros(N),
        ns=ns,
        centroid_cm=centroid_cm,
        peak_y_cm=peak_y_cm,
        y_ref_cm=y_ref_cm,
        converged=converged,
        iterations=it,
        residual_norm=res_norm,
        Vg=Vg,
        gamma_n=0.0,
        m_eff_n=0.0,
    )


def solve_dg_1d(
    y: np.ndarray,
    eps_edge: np.ndarray,
    chi_node: np.ndarray,
    Eg_node: np.ndarray,
    Nc_node: np.ndarray,
    Nv_node: np.ndarray,
    is_semi: np.ndarray,
    doping_net: np.ndarray,
    psi_top: float,
    psi_bot: float,
    m_eff_edge: np.ndarray | float,
    gamma_n: float = 1.0,
    s_dirichlet_zero: np.ndarray | None = None,
    sheet_charges: list[tuple[int, float]] | None = None,
    T: float = 300.0,
    statistics: str = "fermi",
    y_ref_cm: float = 0.0,
    Vg: float = 0.0,
    eval_mask: np.ndarray | None = None,
    include_holes: bool = True,
    max_iter: int = 80,
    tol: float = 1e-8,
    psi_init: np.ndarray | None = None,
    n_init: np.ndarray | None = None,
) -> DG1DResult:
    """Solve coupled 1D Poisson + Density-Gradient (Wettstein, Schenk & Fichtner 2001).

    Unknowns: psi on all N nodes, and s = sqrt(n / n_ref) on semiconductor nodes.
    Hard-wall boundary nodes in s_dirichlet_zero enforce s = 0 (e.g. Si/SiO2 interface or gate).
    Other semiconductor boundary nodes naturally enforce Neumann ds/dy = 0.
    """
    N = y.size
    vt = K_B * T / Q_E
    dy, h = _control_volumes_1d(y)
    A_pois = _assemble_poisson_1d(y, eps_edge)

    sigma_vec = np.zeros(N, dtype=np.float64)
    if sheet_charges:
        for idx_s, sig_c_cm2 in sheet_charges:
            sigma_vec[idx_s] += sig_c_cm2

    # Semiconductor nodes participating in DG
    semi_idx = np.where(is_semi)[0]
    Ns = semi_idx.size
    semi_map = np.full(N, -1, dtype=np.int64)
    semi_map[semi_idx] = np.arange(Ns)

    # Assemble DG FVM operator A_b on semiconductor edges:
    # (A_b s)_i = -2b_{i+1/2}/dy (s_{i+1}-s_i) + 2b_{i-1/2}/dy (s_i-s_{i-1})
    if np.ndim(m_eff_edge) == 0:
        b2_edge = np.full(N - 1, float(dg_b_coeff(float(m_eff_edge), gamma_n)), dtype=np.float64)
    else:
        b2_edge = np.asarray(dg_b_coeff(m_eff_edge, gamma_n), dtype=np.float64)

    rows_b: list[int] = []
    cols_b: list[int] = []
    vals_b: list[float] = []
    for k in range(N - 1):
        i0 = semi_map[k]
        i1 = semi_map[k + 1]
        if i0 >= 0 and i1 >= 0:
            g = b2_edge[k] / dy[k]
            rows_b.extend([i0, i0, i1, i1])
            cols_b.extend([i0, i1, i0, i1])
            vals_b.extend([g, -g, -g, g])
    A_b = sparse.csc_matrix((vals_b, (rows_b, cols_b)), shape=(Ns, Ns))

    dir_zero_semi = np.zeros(Ns, dtype=bool)
    if s_dirichlet_zero is not None:
        dir_zero_semi = s_dirichlet_zero[semi_idx].copy()

    # Scaling reference n_ref for s = sqrt(n / n_ref)
    n_ref = 1.0e16

    # Initial guess from classical solution if not provided
    if psi_init is None or n_init is None:
        cl = solve_classical_1d(
            y=y, eps_edge=eps_edge, chi_node=chi_node, Eg_node=Eg_node,
            Nc_node=Nc_node, Nv_node=Nv_node, is_semi=is_semi, doping_net=doping_net,
            psi_top=psi_top, psi_bot=psi_bot, sheet_charges=sheet_charges,
            T=T, statistics=statistics, y_ref_cm=y_ref_cm, Vg=Vg,
            eval_mask=eval_mask, include_holes=include_holes,
        )
        psi = cl.psi.copy()
        s = np.sqrt(np.maximum(cl.n[semi_idx], 1e-10) / n_ref)
    else:
        psi = psi_init.astype(np.float64).copy()
        s = np.sqrt(np.maximum(n_init[semi_idx], 1e-10) / n_ref)

    psi[0] = psi_top
    psi[-1] = psi_bot
    s[dir_zero_semi] = 0.0

    # Homotopy ramp on gamma if initial classical step is far from hard-wall DG solution
    h_s = h[semi_idx]
    chi_s = chi_node[semi_idx]
    Nc_s = Nc_node[semi_idx]

    converged = False
    res_norm = 1.0
    n = np.zeros(N)
    p = np.zeros(N)

    for it in range(1, max_iter + 1):
        n = np.zeros(N)
        n[semi_idx] = n_ref * s * s
        p = np.zeros(N)
        dp_dpsi = np.zeros(N)
        if include_holes:
            Ev = -psi - chi_node - Eg_node
            eta_p = np.clip(Ev[is_semi] / vt, -80.0, 45.0)
            if statistics == "fermi":
                p[is_semi] = Nv_node[is_semi] * fermi_half(eta_p)
                dp_dpsi[is_semi] = -(Nv_node[is_semi] / vt) * fermi_mhalf(eta_p)
            else:
                p[is_semi] = Nv_node[is_semi] * np.exp(eta_p)
                dp_dpsi[is_semi] = -p[is_semi] / vt

        # Poisson residual: R_psi = A_pois @ psi - q * h * (p - n + N_net) - sigma
        R_psi = A_pois @ psi - Q_E * h * (p - n + doping_net) - sigma_vec
        R_psi[0] = 0.0
        R_psi[-1] = 0.0

        # DG residual: R_s = A_b @ s + h_s * [ s * (-psi_s - chi_s) + V_T * (s * eta_n(s)) ]
        s_eta, d_s_eta_ds = _eta_and_deta_ds(s, Nc_s, n_ref, statistics=statistics)
        psi_s = psi[semi_idx]
        R_s = A_b @ s + h_s * (s * (-psi_s - chi_s) + vt * s_eta)
        R_s[dir_zero_semi] = s[dir_zero_semi]  # enforce s = 0

        # Coupled Jacobian blocks:
        # J_pp = A_pois - diag(q * h * dp_dpsi)
        J_pp = (A_pois - sparse.diags(Q_E * h * dp_dpsi, format="csc")).tolil()
        J_pp[0, :] = 0.0
        J_pp[0, 0] = 1.0
        J_pp[-1, :] = 0.0
        J_pp[-1, -1] = 1.0

        # J_ps = dR_psi / ds = +2 * q * h_s * n_ref * s  (at semi_idx rows, zero on psi Dirichlet rows)
        jps_vals = 2.0 * Q_E * h_s * n_ref * s
        jps_vals = np.where((semi_idx == 0) | (semi_idx == N - 1), 0.0, jps_vals)
        J_ps = sparse.csc_matrix((jps_vals, (semi_idx, np.arange(Ns))), shape=(N, Ns))

        # J_sp = dR_s / dpsi = -h_s * s (zero on s Dirichlet rows)
        jsp_vals = np.where(dir_zero_semi, 0.0, -h_s * s)
        J_sp = sparse.csc_matrix((jsp_vals, (np.arange(Ns), semi_idx)), shape=(Ns, N))

        # J_ss = A_b + diag(h_s * ((-psi_s - chi_s) + vt * d_s_eta_ds))
        diag_ss = h_s * ((-psi_s - chi_s) + vt * d_s_eta_ds)
        J_ss = (A_b + sparse.diags(diag_ss, format="csc")).tolil()
        if np.any(dir_zero_semi):
            for idx_z in np.where(dir_zero_semi)[0]:
                J_ss[idx_z, :] = 0.0
                J_ss[idx_z, idx_z] = 1.0

        J = sparse.bmat([[J_pp.tocsc(), J_ps], [J_sp, J_ss.tocsc()]], format="csc")
        R = np.concatenate([R_psi, R_s])

        # Scale Poisson residual to Volts-like magnitude for convergence check
        res_norm = float(max(np.max(np.abs(R_psi)), np.max(np.abs(R_s))))
        delta = spsolve(J, -R)
        dpsi = delta[:N]
        ds = delta[N:]

        # Damped Newton with positivity preservation for s on interior semiconductor nodes
        alpha = 1.0
        max_dpsi = float(np.max(np.abs(dpsi)))
        if max_dpsi > 3.0 * vt:
            alpha = min(alpha, (3.0 * vt) / max_dpsi)

        # Ensure s + alpha * ds remains strictly positive on non-Dirichlet nodes
        active = (~dir_zero_semi) & (ds < 0.0) & (s > 1e-16)
        if np.any(active):
            # Allow s to decrease by at most 80% per step
            ratios = -0.80 * s[active] / ds[active]
            min_ratio = float(np.min(ratios))
            if min_ratio < alpha:
                alpha = max(min_ratio, 1e-4)

        psi = psi + alpha * dpsi
        s = s + alpha * ds
        psi[0] = psi_top
        psi[-1] = psi_bot
        s[dir_zero_semi] = 0.0
        s[~dir_zero_semi] = np.maximum(s[~dir_zero_semi], 1e-18)

        rel_ds = float(np.max(np.abs(alpha * ds) / np.maximum(s, 1e-8)))
        if max_dpsi < tol and rel_ds < 1e-7:
            converged = True
            break

    # Final fields and quantum potential Lambda_n = - (A_b @ s) / (h_s * s)
    n = np.zeros(N)
    n[semi_idx] = n_ref * s * s
    Ec = -psi - chi_node
    Ev = Ec - Eg_node
    if include_holes:
        eta_p = np.clip(Ev[is_semi] / vt, -80.0, 45.0)
        p = np.zeros(N)
        p[is_semi] = Nv_node[is_semi] * (fermi_half(eta_p) if statistics == "fermi" else np.exp(eta_p))

    lambda_n = np.zeros(N)
    Ab_s = A_b @ s
    valid_s = (~dir_zero_semi) & (s > 1e-14)
    lam_s = np.zeros(Ns)
    lam_s[valid_s] = -Ab_s[valid_s] / (h_s[valid_s] * s[valid_s])
    lambda_n[semi_idx] = lam_s
    Ec_eff = Ec - lambda_n  # since Ec is in eV and lambda_n in V (q=1 in eV/V)

    mask = is_semi if eval_mask is None else eval_mask
    ns = float(np.sum(h[mask] * n[mask]))
    if ns > 1e-10:
        centroid_cm = float(np.sum(h[mask] * n[mask] * (y[mask] - y_ref_cm)) / ns)
        peak_idx = np.where(mask)[0][int(np.argmax(n[mask]))]
        peak_y_cm = float(y[peak_idx] - y_ref_cm)
    else:
        centroid_cm = 0.0
        peak_y_cm = 0.0

    m_eff_scalar = float(np.mean(m_eff_edge))
    return DG1DResult(
        y=y,
        psi=psi,
        Ec=Ec,
        Ec_eff=Ec_eff,
        Ev=Ev,
        n=n,
        p=p,
        lambda_n=lambda_n,
        ns=ns,
        centroid_cm=centroid_cm,
        peak_y_cm=peak_y_cm,
        y_ref_cm=y_ref_cm,
        converged=converged,
        iterations=it,
        residual_norm=res_norm,
        Vg=Vg,
        gamma_n=gamma_n,
        m_eff_n=m_eff_scalar,
    )


def _mos1d_setup(
    Vg: float,
    t_ox_nm: float = 3.0,
    Na: float = 1.0e17,
    t_si_nm: float = 120.0,
    phi_m_eV: float = 4.10,
    T: float = 300.0,
    t_qm_nm: float = 40.0,
):
    si = silicon_material(T=T)
    ox = sio2_material(T=T)
    vt = K_B * T / Q_E
    y, i_int = build_mos1d_grid(t_ox_nm=t_ox_nm, t_si_nm=t_si_nm)
    N = y.size
    t_ox = y[i_int]
    eps_edge = np.where(np.arange(N - 1) < i_int, ox.eps_rel * EPS_0, si.eps_rel * EPS_0)
    is_semi = np.arange(N) >= i_int
    eval_mask = (y >= t_ox - 1e-15) & (y <= t_ox + t_qm_nm * 1e-7 + 1e-15)
    chi_node = np.where(is_semi, si.chi, ox.chi)
    Eg_node = np.where(is_semi, si.Eg, ox.Eg)
    Nc_node = np.where(is_semi, si.Nc, 1.0)
    Nv_node = np.where(is_semi, si.Nv, 1.0)
    doping_net = np.where(is_semi, -Na, 0.0)
    psi_bot = -si.chi - si.Eg - vt * math.log(Na / si.Nv)
    psi_top = Vg - phi_m_eV
    s_zero = np.zeros(N, dtype=bool)
    s_zero[i_int] = True
    return dict(
        y=y, eps_edge=eps_edge, chi_node=chi_node, Eg_node=Eg_node,
        Nc_node=Nc_node, Nv_node=Nv_node, is_semi=is_semi, doping_net=doping_net,
        psi_top=psi_top, psi_bot=psi_bot, s_dirichlet_zero=s_zero,
        y_ref_cm=t_ox, eval_mask=eval_mask,
    )


def solve_classical_mos1d(
    Vg: float,
    t_ox_nm: float = 3.0,
    Na: float = 1.0e17,
    t_si_nm: float = 120.0,
    phi_m_eV: float = 4.10,
    T: float = 300.0,
    statistics: str = "fermi",
) -> DG1DResult:
    """Solve 1D classical MOS capacitor on the exact same grid as SP and DG."""
    kw = _mos1d_setup(Vg=Vg, t_ox_nm=t_ox_nm, Na=Na, t_si_nm=t_si_nm, phi_m_eV=phi_m_eV, T=T)
    kw.pop("s_dirichlet_zero")
    return solve_classical_1d(**kw, T=T, statistics=statistics, Vg=Vg)


def solve_dg_mos1d(
    Vg: float,
    t_ox_nm: float = 3.0,
    Na: float = 1.0e17,
    t_si_nm: float = 120.0,
    phi_m_eV: float = 4.10,
    T: float = 300.0,
    gamma_n: float = 1.0,
    m_eff_n: float = 0.19,
    statistics: str = "fermi",
    psi_init: np.ndarray | None = None,
    n_init: np.ndarray | None = None,
) -> DG1DResult:
    """Solve 1D Density-Gradient MOS capacitor on the exact same grid as SP."""
    kw = _mos1d_setup(Vg=Vg, t_ox_nm=t_ox_nm, Na=Na, t_si_nm=t_si_nm, phi_m_eV=phi_m_eV, T=T)
    return solve_dg_1d(
        **kw, m_eff_edge=m_eff_n, gamma_n=gamma_n, T=T, statistics=statistics,
        Vg=Vg, psi_init=psi_init, n_init=n_init,
    )


def _gan1d_setup(
    Vg: float = 0.0,
    al_fraction: float = 0.25,
    t_bar_nm: float = 22.0,
    gate_workfunction_eV: float = 5.15,
    Nd_bar: float = 1.0e15,
    Na_buf: float = 1.0e15,
    T: float = 300.0,
    t_qm_gan_nm: float = 60.0,
):
    algan = algan_material(al_fraction, T=T)
    gan = gan_material(T=T)
    vt = K_B * T / Q_E
    y, i_int = build_gan1d_grid(t_bar_nm=t_bar_nm, t_ch_nm=t_qm_gan_nm)
    N = y.size
    t_bar = y[i_int]
    eps_edge = np.where(np.arange(N - 1) < i_int, algan.eps_rel * EPS_0, gan.eps_rel * EPS_0)
    is_semi = np.ones(N, dtype=bool)
    eval_mask = y <= t_bar + t_qm_gan_nm * 1e-7 + 1e-15
    is_bar_node = np.arange(N) < i_int
    chi_node = np.where(is_bar_node, algan.chi, gan.chi)
    Eg_node = np.where(is_bar_node, algan.Eg, gan.Eg)
    Nc_node = np.where(is_bar_node, algan.Nc, gan.Nc)
    Nv_node = np.where(is_bar_node, algan.Nv, gan.Nv)
    doping_net = np.where(is_bar_node, Nd_bar, -Na_buf)
    m_edge = np.where(np.arange(N - 1) < i_int, algan.m_e, gan.m_e)
    sigma_pol = interface_polarization_charge(algan, gan)
    psi_top = Vg - gate_workfunction_eV
    psi_bot = -gan.chi - gan.Eg - vt * math.log(max(Na_buf, 1e10) / gan.Nv)
    s_zero = np.zeros(N, dtype=bool)
    s_zero[0] = True
    return dict(
        y=y, eps_edge=eps_edge, chi_node=chi_node, Eg_node=Eg_node,
        Nc_node=Nc_node, Nv_node=Nv_node, is_semi=is_semi, doping_net=doping_net,
        psi_top=psi_top, psi_bot=psi_bot, m_eff_edge=m_edge,
        s_dirichlet_zero=s_zero, sheet_charges=[(i_int, sigma_pol)],
        y_ref_cm=t_bar, eval_mask=eval_mask,
    )


def solve_classical_gan1d(
    Vg: float = 0.0,
    al_fraction: float = 0.25,
    t_bar_nm: float = 22.0,
    gate_workfunction_eV: float = 5.15,
    Nd_bar: float = 1.0e15,
    Na_buf: float = 1.0e15,
    T: float = 300.0,
    statistics: str = "fermi",
) -> DG1DResult:
    """Solve 1D classical AlGaN/GaN capacitor on the exact same grid as SP and DG."""
    kw = _gan1d_setup(
        Vg=Vg, al_fraction=al_fraction, t_bar_nm=t_bar_nm,
        gate_workfunction_eV=gate_workfunction_eV, Nd_bar=Nd_bar, Na_buf=Na_buf, T=T,
    )
    kw.pop("m_eff_edge")
    kw.pop("s_dirichlet_zero")
    return solve_classical_1d(**kw, T=T, statistics=statistics, Vg=Vg)


def solve_dg_gan1d(
    Vg: float = 0.0,
    al_fraction: float = 0.25,
    t_bar_nm: float = 22.0,
    gate_workfunction_eV: float = 5.15,
    Nd_bar: float = 1.0e15,
    Na_buf: float = 1.0e15,
    T: float = 300.0,
    gamma_n: float = 1.0,
    m_eff_override: float | None = None,
    statistics: str = "fermi",
    psi_init: np.ndarray | None = None,
    n_init: np.ndarray | None = None,
) -> DG1DResult:
    """Solve 1D Density-Gradient AlGaN/GaN capacitor on the exact same grid as SP."""
    kw = _gan1d_setup(
        Vg=Vg, al_fraction=al_fraction, t_bar_nm=t_bar_nm,
        gate_workfunction_eV=gate_workfunction_eV, Nd_bar=Nd_bar, Na_buf=Na_buf, T=T,
    )
    if m_eff_override is not None:
        kw["m_eff_edge"] = m_eff_override
    return solve_dg_1d(
        **kw, gamma_n=gamma_n, T=T, statistics=statistics,
        Vg=Vg, psi_init=psi_init, n_init=n_init,
    )


def compute_cv_and_vth_1d(
    vg_grid: np.ndarray,
    ns_vals: np.ndarray,
    t_ox_nm: float,
    ns_vth: float = 1.0e11,
) -> dict[str, float | np.ndarray]:
    """Extract low-frequency inversion C-V, EOT, and constant-charge Vth from ns(Vg).

    C_inv(Vg) = q * d(ns) / d(Vg)  [F/cm^2]
    EOT(Vg)   = eps_ox / C_inv(Vg) [cm]
    """
    ox = sio2_material()
    eps_ox = ox.eps_rel * EPS_0
    c_ox = eps_ox / (t_ox_nm * 1e-7)
    c_inv = Q_E * np.gradient(ns_vals, vg_grid)
    # Effective oxide thickness at strongest inversion (last point)
    c_max = float(c_inv[-1])
    eot_nm = (eps_ox / c_max) * 1e7 if c_max > 0 else float("nan")
    delta_eot_nm = eot_nm - t_ox_nm

    # Constant-charge Vth (log-linear interpolation of ns(Vg) = ns_vth)
    log_ns = np.log10(np.maximum(ns_vals, 1e-10))
    target = math.log10(ns_vth)
    vth = float("nan")
    for i in range(len(vg_grid) - 1):
        if log_ns[i] <= target <= log_ns[i + 1] and log_ns[i + 1] > log_ns[i]:
            frac = (target - log_ns[i]) / (log_ns[i + 1] - log_ns[i])
            vth = float(vg_grid[i] + frac * (vg_grid[i + 1] - vg_grid[i]))
            break

    return {
        "C_inv": c_inv,
        "C_ox": c_ox,
        "C_max": c_max,
        "EOT_nm": eot_nm,
        "delta_EOT_nm": delta_eot_nm,
        "Vth_V": vth,
    }
