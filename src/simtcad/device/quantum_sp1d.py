"""1D self-consistent Schrodinger-Poisson solver for MOS and heterostructure quantum wells.

Clean-room implementation based on primary peer-reviewed literature:
  - F. Stern, "Self-Consistent Results for n-Type Si Inversion Layers,"
    Phys. Rev. B 5, 4891-4899 (1972).
  - T. Ando, A. B. Fowler, and F. Stern, "Electronic properties of two-dimensional systems,"
    Rev. Mod. Phys. 54, 437-672 (1982).
  - I.-H. Tan, G. L. Snider, L. D. Chang, and E. L. Hu, "A self-consistent solution of
    Schrodinger-Poisson equations using a nonuniform mesh," J. Appl. Phys. 68, 4071-4076 (1990).
  - A. Trellakis et al., "Iteration scheme for the solution of the two-dimensional
    Schrodinger-Poisson equations in quantum structures," J. Appl. Phys. 81, 7880-7884 (1997).

Units: CGS-cm-V-s (cm, V, C, s, K, eV, cm^-3, cm^-2).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import numpy as np
from scipy import linalg, sparse
from scipy.sparse.linalg import spsolve

from simtcad.constants import EPS_0, K_B, Q_E
from simtcad.device.statistics import fermi_half, fermi_mhalf
from simtcad.materials import (
    H_PLANCK,
    M_0,
    algan_material,
    gan_material,
    interface_polarization_charge,
    silicon_material,
    sio2_material,
)

HBAR: float = H_PLANCK / (2.0 * math.pi)
# hbar^2 / (2 * m_0) in [eV * cm^2]
HBAR2_OVER_2M0_EV_CM2: float = (HBAR * HBAR / (2.0 * M_0 * Q_E)) * 1.0e4
# m_0 / (pi * hbar^2) in [eV^-1 * cm^-2] (includes spin degeneracy factor of 2)
DOS_2D_PREFACTOR: float = (M_0 * Q_E / (math.pi * HBAR * HBAR)) * 1.0e-4


@dataclass(frozen=True)
class ValleySpec:
    """Effective-mass valley specification for 1D confinement along y."""

    name: str
    g_v: float        # Valley degeneracy (excluding spin; spin=2 is in DOS_2D_PREFACTOR)
    m_z: float        # Confinement effective mass along y [m_0] (scalar; or overridden by array)
    m_d2d: float      # 2D density-of-states effective mass parallel to interface [m_0]


# Standard Si (100) conduction-band valleys (Stern 1972; Ando, Fowler & Stern 1982)
SI_100_VALLEYS: tuple[ValleySpec, ...] = (
    ValleySpec(name="Delta2", g_v=2.0, m_z=0.916, m_d2d=0.190),
    ValleySpec(name="Delta4", g_v=4.0, m_z=0.190, m_d2d=math.sqrt(0.916 * 0.190)),
)

# Wurtzite GaN Gamma valley (Vurgaftman & Meyer 2003)
GAN_GAMMA_VALLEYS: tuple[ValleySpec, ...] = (
    ValleySpec(name="Gamma", g_v=1.0, m_z=0.20, m_d2d=0.20),
)


@dataclass
class SubbandData:
    """Eigenvalues, normalized wavefunctions, and sheet populations for one valley."""

    valley: ValleySpec
    energies_eV: np.ndarray        # shape (n_eig,)
    wavefunctions: np.ndarray      # shape (n_qm, n_eig), normalized: sum_k h_k |psi_k|^2 = 1
    sheet_densities: np.ndarray    # shape (n_eig,) [cm^-2]


@dataclass
class SP1DResult:
    """Self-consistent 1D Schrodinger-Poisson solution."""

    y: np.ndarray                  # Full 1D grid [cm], shape (N,)
    psi: np.ndarray                # Electrostatic potential [V], shape (N,)
    Ec: np.ndarray                 # Conduction band edge [eV], shape (N,)
    Ev: np.ndarray                 # Valence band edge [eV], shape (N,)
    n: np.ndarray                  # Electron density [cm^-3], shape (N,)
    p: np.ndarray                  # Hole density [cm^-3], shape (N,)
    qm_indices: np.ndarray         # Indices into y where Schrodinger eq. is solved
    subbands: list[SubbandData]
    ns: float                      # Integrated sheet electron density [cm^-2]
    centroid_cm: float             # Charge centroid relative to y_ref_cm [cm]
    peak_y_cm: float               # Peak electron density position relative to y_ref_cm [cm]
    y_ref_cm: float                # Reference interface position [cm]
    converged: bool
    iterations: int
    max_dpsi: float
    Vg: float = 0.0
    Ef_eV: float = 0.0


def _control_volumes_1d(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return cell edge lengths dy (N-1,) and nodal control volumes h (N,)."""
    dy = np.diff(y)
    h = np.empty_like(y)
    h[0] = 0.5 * dy[0]
    h[-1] = 0.5 * dy[-1]
    h[1:-1] = 0.5 * (dy[:-1] + dy[1:])
    return dy, h


def solve_schrodinger_1d(
    y: np.ndarray,
    V_eV: np.ndarray,
    m_z: np.ndarray | float,
    n_eig: int = 12,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve 1D variable-mass Schrodinger equation with Dirichlet BC psi=0 at endpoints.

    Uses the symmetrized nonuniform-mesh FVM formulation of Tan, Snider, Chang & Hu
    (J. Appl. Phys. 68, 4071, 1990):
        -(hbar^2 / 2 h_k) [ (1/m_{k+1/2})(psi_{k+1}-psi_k)/dy_{k+1/2}
                          - (1/m_{k-1/2})(psi_k-psi_{k-1})/dy_{k-1/2} ] + V_k psi_k = E psi_k

    Interior nodes k = 1 .. N-2 are unknowns; psi[0] = psi[-1] = 0.
    Returns (energies_eV, wavefunctions) where wavefunctions has shape (N, n_eig) and
    satisfies sum_k h_k * |psi_k|^2 = 1.
    """
    N = y.size
    if N < 4:
        raise ValueError("1D Schrodinger grid requires at least 4 nodes.")
    n_int = N - 2
    n_keep = min(n_eig, n_int)

    dy, h = _control_volumes_1d(y)
    if np.ndim(m_z) == 0:
        m_edge = np.full(N - 1, float(m_z), dtype=np.float64)
    else:
        m_arr = np.asarray(m_z, dtype=np.float64)
        if m_arr.size == N - 1:
            m_edge = m_arr
        elif m_arr.size == N:
            # Harmonic average of mass on edges (arithmetic average of 1/m)
            m_edge = 2.0 / (1.0 / m_arr[:-1] + 1.0 / m_arr[1:])
        else:
            raise ValueError(f"m_z size {m_arr.size} incompatible with grid size {N}.")

    # Conductance-like kinetic coefficients on edges: t_{j+1/2} = (hbar^2 / 2 m_0) / (m_{j+1/2} * dy_{j+1/2})
    t_edge = HBAR2_OVER_2M0_EV_CM2 / (m_edge * dy)

    h_int = h[1:-1]
    sqrt_h = np.sqrt(h_int)

    # Diagonal of symmetric tridiagonal H_sym on interior nodes (1..N-2)
    diag = (t_edge[:-1] + t_edge[1:]) / h_int + V_eV[1:-1]
    # Off-diagonal between interior nodes j and j+1 (corresponding to edge j+1 in full grid)
    off = -t_edge[1:-1] / (sqrt_h[:-1] * sqrt_h[1:])

    evals, evecs = linalg.eigh_tridiagonal(
        diag, off, select="i", select_range=(0, n_keep - 1)
    )

    psi = np.zeros((N, n_keep), dtype=np.float64)
    psi[1:-1, :] = evecs / sqrt_h[:, None]
    return evals, psi


def _log1pexp(x: np.ndarray) -> np.ndarray:
    """Numerically stable log(1 + exp(x))."""
    return np.where(x > 35.0, x, np.log1p(np.exp(np.clip(x, -700.0, 35.0))))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable 1 / (1 + exp(-x))."""
    xc = np.clip(x, -700.0, 700.0)
    return 1.0 / (1.0 + np.exp(-xc))


def compute_quantum_electron_density(
    y_qm: np.ndarray,
    Ec_qm: np.ndarray,
    valleys: tuple[ValleySpec, ...],
    Ef_eV: float = 0.0,
    T: float = 300.0,
    m_z_arrays: list[np.ndarray | float] | None = None,
    m_d2d_arrays: list[np.ndarray | float] | None = None,
    n_eig: int = 15,
) -> tuple[np.ndarray, np.ndarray, list[SubbandData]]:
    """Solve Schrodinger for each valley and return (n_qm, dn_dpsi_qm, subbands).

    dn_dpsi_qm [cm^-3 / V] is the positive diagonal local quantum-capacitance derivative
    used for damped Newton-Poisson predictor-corrector acceleration (Trellakis et al. 1997).
    """
    vt = K_B * T / Q_E
    n_qm = np.zeros_like(y_qm)
    dn_dpsi = np.zeros_like(y_qm)
    subbands: list[SubbandData] = []
    _, h_qm = _control_volumes_1d(y_qm)

    for idx, val in enumerate(valleys):
        mz = val.m_z if m_z_arrays is None else m_z_arrays[idx]
        evals, wfs = solve_schrodinger_1d(y_qm, Ec_qm, mz, n_eig=n_eig)

        # Effective 2D DOS mass for each eigenstate (weighted by |psi|^2 if spatially varying)
        if m_d2d_arrays is None or np.ndim(m_d2d_arrays[idx]) == 0:
            md_eff = np.full(evals.size, val.m_d2d if m_d2d_arrays is None else float(m_d2d_arrays[idx]))
        else:
            md_arr = np.asarray(m_d2d_arrays[idx], dtype=np.float64)
            prob_w = (wfs * wfs) * h_qm[:, None]
            md_eff = np.sum(prob_w * md_arr[:, None], axis=0)

        arg = (Ef_eV - evals) / vt
        pref = val.g_v * md_eff * DOS_2D_PREFACTOR * vt  # [cm^-2]
        N_i = pref * _log1pexp(arg)
        # dN_i / d(-E_i) = pref * sigmoid(arg) / vt  [cm^-2 / eV]
        dN_dpsi = (pref / vt) * _sigmoid(arg)

        prob = wfs * wfs  # [cm^-1]
        n_qm += prob @ N_i
        dn_dpsi += prob @ dN_dpsi

        subbands.append(
            SubbandData(
                valley=val,
                energies_eV=evals,
                wavefunctions=wfs,
                sheet_densities=N_i,
            )
        )

    return n_qm, dn_dpsi, subbands


def _assemble_poisson_1d(
    y: np.ndarray,
    eps_edge: np.ndarray,
) -> sparse.csc_matrix:
    """Assemble 1D FVM Laplacian matrix A for -d/dy(eps dpsi/dy) = rho * h.

    (A @ psi)_k = -eps_{k+1/2} (psi_{k+1}-psi_k)/dy_{k+1/2}
                  +eps_{k-1/2} (psi_k-psi_{k-1})/dy_{k-1/2}
    """
    N = y.size
    dy = np.diff(y)
    g = eps_edge / dy
    diag = np.zeros(N, dtype=np.float64)
    diag[:-1] += g
    diag[1:] += g
    off = -g
    return sparse.diags([off, diag, off], offsets=[-1, 0, 1], format="csc")


def solve_sp_1d(
    y: np.ndarray,
    eps_edge: np.ndarray,
    chi_node: np.ndarray,
    Eg_node: np.ndarray,
    Nc_node: np.ndarray,
    Nv_node: np.ndarray,
    is_semi: np.ndarray,
    qm_mask: np.ndarray,
    doping_net: np.ndarray,
    valleys: tuple[ValleySpec, ...],
    psi_top: float,
    psi_bot: float,
    sheet_charges: list[tuple[int, float]] | None = None,
    m_z_arrays: list[np.ndarray | float] | None = None,
    m_d2d_arrays: list[np.ndarray | float] | None = None,
    T: float = 300.0,
    n_eig: int = 15,
    max_iter: int = 80,
    psi_tol: float = 1e-6,
    y_ref_cm: float = 0.0,
    Vg: float = 0.0,
    psi_init: np.ndarray | None = None,
    include_holes: bool = True,
    semi_classical_outside_qm: bool = True,
) -> SP1DResult:
    """General 1D self-consistent Schrodinger-Poisson solver.

    Uses predictor-corrector damped Newton-Raphson with local quantum capacitance
    (Trellakis et al. 1997) for fast, monotonic convergence.
    """
    N = y.size
    vt = K_B * T / Q_E
    _, h = _control_volumes_1d(y)
    A_pois = _assemble_poisson_1d(y, eps_edge)

    sigma_vec = np.zeros(N, dtype=np.float64)
    if sheet_charges:
        for idx_s, sig_c_cm2 in sheet_charges:
            sigma_vec[idx_s] += sig_c_cm2

    qm_indices = np.where(qm_mask)[0]
    y_qm = y[qm_indices]
    semi_no_qm = is_semi & (~qm_mask)

    # Reference potential convention: E_F = 0 eV, E_c(y) = -q*psi(y) - chi(y) + E_ref?
    # To match SimTCAD DeviceSolver2D:
    #   Ec(y) = -psi(y) - chi(y) + chi_ref   (or directly psi referenced so Ec = -psi - chi)
    # Here we use the cleanest convention: E_F = 0 eV and Ec(y) = -psi(y) - chi(y),
    # Ev(y) = Ec(y) - Eg(y). Then psi_top and psi_bot are simply set by caller consistently!
    if psi_init is not None:
        psi = psi_init.astype(np.float64).copy()
    else:
        psi = np.linspace(psi_top, psi_bot, N, dtype=np.float64)
    psi[0] = psi_top
    psi[-1] = psi_bot

    # Pre-solve classical equilibrium (or use as initial guess) if no psi_init given
    if psi_init is None:
        for _ in range(40):
            Ec = -psi - chi_node
            Ev = Ec - Eg_node
            n_cl = np.zeros(N)
            p_cl = np.zeros(N)
            dn_cl = np.zeros(N)
            dp_cl = np.zeros(N)
            eta_n = np.clip(-Ec[is_semi] / vt, -60.0, 45.0)
            n_cl[is_semi] = Nc_node[is_semi] * fermi_half(eta_n)
            dn_cl[is_semi] = (Nc_node[is_semi] / vt) * fermi_mhalf(eta_n)
            if include_holes:
                eta_p = np.clip(Ev[is_semi] / vt, -60.0, 45.0)
                p_cl[is_semi] = Nv_node[is_semi] * fermi_half(eta_p)
                dp_cl[is_semi] = -(Nv_node[is_semi] / vt) * fermi_mhalf(eta_p)
            rhs = A_pois @ psi - Q_E * h * (p_cl - n_cl + doping_net) - sigma_vec
            rhs[0] = 0.0
            rhs[-1] = 0.0
            jac = A_pois + sparse.diags(Q_E * h * (dn_cl - dp_cl), format="csc")
            jac = jac.tolil()
            jac[0, :] = 0.0
            jac[0, 0] = 1.0
            jac[-1, :] = 0.0
            jac[-1, -1] = 1.0
            dpsi = spsolve(jac.tocsc(), -rhs)
            max_step = float(np.max(np.abs(dpsi)))
            if max_step > 4.0 * vt:
                dpsi *= (4.0 * vt) / max_step
            psi += dpsi
            psi[0] = psi_top
            psi[-1] = psi_bot
            if max_step < 1e-7:
                break

    converged = False
    max_dpsi = 1.0
    subbands: list[SubbandData] = []
    n = np.zeros(N)
    p = np.zeros(N)
    Ec = -psi - chi_node
    Ev = Ec - Eg_node

    for it in range(1, max_iter + 1):
        Ec = -psi - chi_node
        Ev = Ec - Eg_node

        n_qm, dn_qm, subbands = compute_quantum_electron_density(
            y_qm=y_qm,
            Ec_qm=Ec[qm_indices],
            valleys=valleys,
            Ef_eV=0.0,
            T=T,
            m_z_arrays=m_z_arrays,
            m_d2d_arrays=m_d2d_arrays,
            n_eig=n_eig,
        )

        n = np.zeros(N)
        dn = np.zeros(N)
        n[qm_indices] = n_qm
        dn[qm_indices] = dn_qm

        if semi_classical_outside_qm and np.any(semi_no_qm):
            eta_n = np.clip(-Ec[semi_no_qm] / vt, -60.0, 45.0)
            n[semi_no_qm] = Nc_node[semi_no_qm] * fermi_half(eta_n)
            dn[semi_no_qm] = (Nc_node[semi_no_qm] / vt) * fermi_mhalf(eta_n)

        p = np.zeros(N)
        dp = np.zeros(N)
        if include_holes:
            eta_p = np.clip(Ev[is_semi] / vt, -60.0, 45.0)
            p[is_semi] = Nv_node[is_semi] * fermi_half(eta_p)
            dp[is_semi] = -(Nv_node[is_semi] / vt) * fermi_mhalf(eta_p)

        res = A_pois @ psi - Q_E * h * (p - n + doping_net) - sigma_vec
        res[0] = 0.0
        res[-1] = 0.0

        jac = A_pois + sparse.diags(Q_E * h * (dn - dp), format="csc")
        jac = jac.tolil()
        jac[0, :] = 0.0
        jac[0, 0] = 1.0
        jac[-1, :] = 0.0
        jac[-1, -1] = 1.0
        dpsi = spsolve(jac.tocsc(), -res)

        max_dpsi = float(np.max(np.abs(dpsi)))
        # Damping for stability in strong confinement
        step_cap = 2.0 * vt if it < 15 else 1.0 * vt
        if max_dpsi > step_cap:
            dpsi *= step_cap / max_dpsi
        omega = 0.7 if it > 10 else 0.85
        psi = psi + omega * dpsi
        psi[0] = psi_top
        psi[-1] = psi_bot

        if max_dpsi < psi_tol:
            converged = True
            # Final consistent evaluation
            Ec = -psi - chi_node
            Ev = Ec - Eg_node
            n_qm, _, subbands = compute_quantum_electron_density(
                y_qm=y_qm, Ec_qm=Ec[qm_indices], valleys=valleys,
                Ef_eV=0.0, T=T, m_z_arrays=m_z_arrays, m_d2d_arrays=m_d2d_arrays, n_eig=n_eig,
            )
            n = np.zeros(N)
            n[qm_indices] = n_qm
            if semi_classical_outside_qm and np.any(semi_no_qm):
                eta_n = np.clip(-Ec[semi_no_qm] / vt, -60.0, 45.0)
                n[semi_no_qm] = Nc_node[semi_no_qm] * fermi_half(eta_n)
            if include_holes:
                eta_p = np.clip(Ev[is_semi] / vt, -60.0, 45.0)
                p[is_semi] = Nv_node[is_semi] * fermi_half(eta_p)
            break

    # Sheet electron density, centroid, and peak position in the QM region
    ns = float(np.sum(h[qm_indices] * n[qm_indices]))
    if ns > 1e-10:
        centroid_cm = float(np.sum(h[qm_indices] * n[qm_indices] * (y[qm_indices] - y_ref_cm)) / ns)
        peak_idx = qm_indices[int(np.argmax(n[qm_indices]))]
        peak_y_cm = float(y[peak_idx] - y_ref_cm)
    else:
        centroid_cm = 0.0
        peak_y_cm = 0.0

    return SP1DResult(
        y=y,
        psi=psi,
        Ec=Ec,
        Ev=Ev,
        n=n,
        p=p,
        qm_indices=qm_indices,
        subbands=subbands,
        ns=ns,
        centroid_cm=centroid_cm,
        peak_y_cm=peak_y_cm,
        y_ref_cm=y_ref_cm,
        converged=converged,
        iterations=it,
        max_dpsi=max_dpsi,
        Vg=Vg,
        Ef_eV=0.0,
    )


def build_mos1d_grid(
    t_ox_nm: float = 3.0,
    t_si_nm: float = 100.0,
    n_ox: int = 15,
    n_si_fine: int = 120,
    t_fine_nm: float = 20.0,
    n_si_bulk: int = 40,
) -> tuple[np.ndarray, int]:
    """Build 1D MOS grid y [cm] with y=0 at gate, y=t_ox at SiO2/Si interface."""
    t_ox = t_ox_nm * 1e-7
    t_fine = t_fine_nm * 1e-7
    t_si = t_si_nm * 1e-7
    y_ox = np.linspace(0.0, t_ox, n_ox + 1)
    # Fine uniform spacing near the Si/SiO2 interface for accurate wavefunctions
    y_fine = np.linspace(t_ox, t_ox + t_fine, n_si_fine + 1)[1:]
    # Graded spacing in the bulk
    s = np.linspace(0.0, 1.0, n_si_bulk + 1)[1:]
    y_bulk = t_ox + t_fine + (t_si - t_fine) * (s ** 1.6)
    y = np.concatenate([y_ox, y_fine, y_bulk])
    return y, n_ox


def solve_sp_mos1d(
    Vg: float,
    t_ox_nm: float = 3.0,
    Na: float = 1.0e17,
    t_si_nm: float = 120.0,
    phi_m_eV: float = 4.10,
    T: float = 300.0,
    n_eig: int = 16,
    t_qm_nm: float = 40.0,
    psi_init: np.ndarray | None = None,
) -> SP1DResult:
    """Solve 1D self-consistent Schrodinger-Poisson for a Si(100) n-channel MOS capacitor."""
    si = silicon_material(T=T)
    ox = sio2_material(T=T)
    vt = K_B * T / Q_E

    y, i_int = build_mos1d_grid(t_ox_nm=t_ox_nm, t_si_nm=t_si_nm)
    N = y.size
    t_ox = y[i_int]

    eps_edge = np.where(np.arange(N - 1) < i_int, ox.eps_rel * EPS_0, si.eps_rel * EPS_0)
    is_semi = np.arange(N) >= i_int
    qm_mask = (y >= t_ox - 1e-15) & (y <= t_ox + t_qm_nm * 1e-7 + 1e-15)

    chi_node = np.where(is_semi, si.chi, ox.chi)
    Eg_node = np.where(is_semi, si.Eg, ox.Eg)
    Nc_node = np.where(is_semi, si.Nc, 1.0)
    Nv_node = np.where(is_semi, si.Nv, 1.0)
    doping_net = np.where(is_semi, -Na, 0.0)
    # Interface node belongs to half-oxide, half-Si; give it half doping or keep Si doping on semiconductor side
    # In FVM with hard wall at i_int, n[i_int]=0; keeping standard bulk Na on is_semi nodes is clean.

    # Substrate Fermi level E_F = 0:
    # In p-type bulk: p = Na = Nv * exp(Ev_bulk / vt) => Ev_bulk = vt * ln(Na / Nv) (Wait: Ev < 0, Na < Nv)
    # Since Ev = -psi - chi - Eg => psi_bot = -chi - Eg - vt * ln(Na / Nv)
    # Check: Ev_bulk = -psi_bot - chi - Eg = vt * ln(Na / Nv) < 0, so p = Nv * exp(Ev/vt) = Na!
    psi_bot = -si.chi - si.Eg - vt * math.log(Na / si.Nv)
    # Gate vacuum level: E_vac(gate) = -q*psi_top, metal Fermi level E_Fm = E_vac - phi_m = -q*Vg
    # => -psi_top - phi_m = -Vg => psi_top = Vg - phi_m
    psi_top = Vg - phi_m_eV

    return solve_sp_1d(
        y=y,
        eps_edge=eps_edge,
        chi_node=chi_node,
        Eg_node=Eg_node,
        Nc_node=Nc_node,
        Nv_node=Nv_node,
        is_semi=is_semi,
        qm_mask=qm_mask,
        doping_net=doping_net,
        valleys=SI_100_VALLEYS,
        psi_top=psi_top,
        psi_bot=psi_bot,
        T=T,
        n_eig=n_eig,
        y_ref_cm=t_ox,
        Vg=Vg,
        psi_init=psi_init,
    )


def build_gan1d_grid(
    t_bar_nm: float = 22.0,
    t_ch_nm: float = 60.0,
    t_buf_nm: float = 120.0,
    n_bar: int = 60,
    n_ch_fine: int = 120,
    t_ch_fine_nm: float = 12.0,
    n_ch_coarse: int = 60,
    n_buf: int = 40,
) -> tuple[np.ndarray, int]:
    """Build 1D AlGaN/GaN capacitor grid y [cm] with y=0 at gate, y=t_bar at AlGaN/GaN.

    Uses 0.1 nm resolution across the first 12 nm of the GaN channel and refined
    spacing near the AlGaN side of the heterojunction to resolve the 2DEG peak.
    """
    t_bar = t_bar_nm * 1e-7
    t_fine = min(t_ch_fine_nm, t_ch_nm) * 1e-7
    t_ch = t_ch_nm * 1e-7
    t_buf = t_buf_nm * 1e-7
    # Refine barrier toward the AlGaN/GaN interface
    s_b = np.linspace(0.0, 1.0, n_bar + 1)
    y_bar = t_bar * (1.0 - (1.0 - s_b) ** 1.5)
    # 0.1 nm uniform grid in the 2DEG core
    y_ch_f = np.linspace(t_bar, t_bar + t_fine, n_ch_fine + 1)[1:]
    y_ch_c = np.linspace(t_bar + t_fine, t_bar + t_ch, n_ch_coarse + 1)[1:]
    s = np.linspace(0.0, 1.0, n_buf + 1)[1:]
    y_buf = t_bar + t_ch + t_buf * (s ** 1.6)
    y = np.concatenate([y_bar, y_ch_f, y_ch_c, y_buf])
    return y, n_bar


def solve_sp_gan1d(
    Vg: float = 0.0,
    al_fraction: float = 0.25,
    t_bar_nm: float = 22.0,
    gate_workfunction_eV: float = 5.15,
    Nd_bar: float = 1.0e15,
    Na_buf: float = 1.0e15,
    T: float = 300.0,
    n_eig: int = 15,
    t_qm_gan_nm: float = 60.0,
    psi_init: np.ndarray | None = None,
) -> SP1DResult:
    """Solve 1D self-consistent Schrodinger-Poisson for an AlGaN/GaN 2DEG capacitor.

    Uses the exact same material and polarization parameters as simtcad.materials.
    Wavefunction penetrates into the AlGaN barrier (y=0 to y=t_bar+t_qm_gan).
    """
    algan = algan_material(al_fraction, T=T)
    gan = gan_material(T=T)
    vt = K_B * T / Q_E

    y, i_int = build_gan1d_grid(t_bar_nm=t_bar_nm, t_ch_nm=t_qm_gan_nm)
    N = y.size
    t_bar = y[i_int]

    eps_edge = np.where(np.arange(N - 1) < i_int, algan.eps_rel * EPS_0, gan.eps_rel * EPS_0)
    is_semi = np.ones(N, dtype=bool)
    qm_mask = y <= t_bar + t_qm_gan_nm * 1e-7 + 1e-15

    # Node i_int is the AlGaN/GaN interface; assign GaN band edge at i_int (channel side)
    is_bar_node = np.arange(N) < i_int
    chi_node = np.where(is_bar_node, algan.chi, gan.chi)
    Eg_node = np.where(is_bar_node, algan.Eg, gan.Eg)
    Nc_node = np.where(is_bar_node, algan.Nc, gan.Nc)
    Nv_node = np.where(is_bar_node, algan.Nv, gan.Nv)
    doping_net = np.where(is_bar_node, Nd_bar, -Na_buf)

    # Spatially varying effective mass on edges of the QM region
    qm_idx = np.where(qm_mask)[0]
    m_edge_qm = np.where(qm_idx[:-1] < i_int, algan.m_e, gan.m_e)
    m_node_qm = np.where(qm_idx < i_int, algan.m_e, gan.m_e)

    # Polarization sheet charge at AlGaN/GaN interface [C/cm^2]
    sigma_pol = interface_polarization_charge(algan, gan)

    # Top Schottky gate: E_c(0) = phi_B - q*Vg => -psi_top - chi_algan = (phi_m - chi_algan) - Vg
    # => psi_top = Vg - gate_workfunction_eV
    psi_top = Vg - gate_workfunction_eV
    # Bottom lightly p-type GaN buffer
    psi_bot = -gan.chi - gan.Eg - vt * math.log(max(Na_buf, 1e10) / gan.Nv)

    return solve_sp_1d(
        y=y,
        eps_edge=eps_edge,
        chi_node=chi_node,
        Eg_node=Eg_node,
        Nc_node=Nc_node,
        Nv_node=Nv_node,
        is_semi=is_semi,
        qm_mask=qm_mask,
        doping_net=doping_net,
        valleys=GAN_GAMMA_VALLEYS,
        psi_top=psi_top,
        psi_bot=psi_bot,
        sheet_charges=[(i_int, sigma_pol)],
        m_z_arrays=[m_edge_qm],
        m_d2d_arrays=[m_node_qm],
        T=T,
        n_eig=n_eig,
        y_ref_cm=t_bar,
        Vg=Vg,
        psi_init=psi_init,
    )
