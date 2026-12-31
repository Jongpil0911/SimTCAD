"""Semiconductor Device Reliability Models: NBTI, HCI, and TDDB.

Clean-room implementation from primary peer-reviewed literature:
- M. A. Alam and S. Mahapatra, "A comprehensive model of PMOS NBTI degradation,"
  Microelectronics Reliability, vol. 45, no. 1, pp. 71-81, 2005 (Reaction-Diffusion).
- C. Hu, S. C. Tam, F.-C. Hsu, P.-K. Ko, T.-Y. Chan, and K. W. Terrill,
  "Hot-electron-induced MOSFET degradation - model, monitor, and improvement,"
  IEEE Trans. Electron Devices, vol. 32, no. 2, pp. 375-385, 1985 (Lucky-Electron).
- J. W. McPherson and H. C. Mogul, "Underlying physics of the thermochemical E
  model in describing low-field time-dependent dielectric breakdown in SiO2 thin
  films," J. Appl. Phys., vol. 84, no. 3, pp. 1513-1523, 1998 (E-model TDDB).
- I.-C. Chen, S. E. Holland, and C. Hu, "Electrical breakdown in thin gate and
  tunneling oxides," IEEE Trans. Electron Devices, vol. 32, no. 2, pp. 413-422,
  1985 (1/E-model TDDB).
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve

from simtcad.constants import EPS_0, K_B, Q_E

K_B_EV = K_B / Q_E  # [eV/K]
EPS_OX = 3.9 * EPS_0  # [F/cm]


# --------------------------------------------------------------------------- #
# 1. NBTI: Reaction-Diffusion Model (Alam & Mahapatra 2005)
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class NBTIParams:
    """Parameters for the Alam-Mahapatra (2005) NBTI R-D power-law model."""

    A_prefactor: float = 2.5e-3  # Scale [V / (s^n * (MV/cm)^gamma)]
    Ea_eV: float = 0.12  # Effective activation energy [eV]
    gamma_E: float = 2.5  # Oxide field exponent
    species: str = "H2"  # "H2" (n = 1/6) or "H" (n = 1/4)
    recovery_B: float = 0.5  # Fractional recovery constant

    @property
    def time_exponent(self) -> float:
        return 1.0 / 6.0 if self.species.upper() == "H2" else 0.25


def nbti_delta_vth(
    t_s: np.ndarray | float,
    E_ox_MV_cm: float,
    T_K: float = 398.15,
    params: NBTIParams | None = None,
) -> np.ndarray:
    """Compute NBTI threshold-voltage shift Delta V_th(t) [V] under DC stress."""
    p = params or NBTIParams()
    t = np.maximum(np.asarray(t_s, dtype=float), 0.0)
    n = p.time_exponent
    return p.A_prefactor * np.exp(-p.Ea_eV / (K_B_EV * T_K)) * (abs(E_ox_MV_cm) ** p.gamma_E) * (t ** n)


def nbti_lifetime(
    delta_vth_crit_V: float,
    E_ox_MV_cm: float,
    T_K: float = 398.15,
    params: NBTIParams | None = None,
) -> float:
    """Compute time [s] to reach critical Delta V_th [V]."""
    p = params or NBTIParams()
    n = p.time_exponent
    pref = p.A_prefactor * np.exp(-p.Ea_eV / (K_B_EV * T_K)) * (abs(E_ox_MV_cm) ** p.gamma_E)
    return float((delta_vth_crit_V / pref) ** (1.0 / n))


def nbti_recovery(
    dvth_stress_V: float,
    t_stress_s: float,
    t_relax_s: np.ndarray | float,
    params: NBTIParams | None = None,
) -> np.ndarray:
    """Fractional NBTI recovery after stress removal (Alam & Mahapatra 2005)."""
    p = params or NBTIParams()
    tr = np.maximum(np.asarray(t_relax_s, dtype=float), 0.0)
    frac = 1.0 / (1.0 + p.recovery_B * np.sqrt(tr / max(t_stress_s, 1e-12)))
    return dvth_stress_V * frac


def nbti_rd_pde_1d(
    t_s: np.ndarray,
    kf_N0: float = 1.0e12,
    kr: float = 1.0e-12,
    D_H: float = 1.0e-12,
    L_ox_cm: float = 2.0e-5,
    n_x: int = 80,
) -> np.ndarray:
    """1D Reaction-Diffusion PDE solver for atomic H diffusion (verifies t^(1/4) law).

    Solves dN_H/dt = D_H d^2 N_H/dx^2 in oxide x in [0, L_ox] coupled to the
    interface balance:
        dN_it/dt = kf*N0 - kr*N_it*N_H(0) = -D_H * dN_H/dx|_{x=0}.
    In the diffusion-limited quasi-equilibrium regime (kr*N_it*N_H(0) ~ kf*N0),
    N_it(t) ~ (kf*N0 / kr)^(1/2) * (D_H * t)^(1/4) ~ t^(1/4).
    """
    t_arr = np.asarray(t_s, dtype=float)
    x = np.linspace(0.0, L_ox_cm, n_x)
    dx = x[1] - x[0]
    NH = np.zeros(n_x, dtype=float)
    Nit = 0.0
    Nit_out = np.zeros_like(t_arr)

    # Implicit BDF1 stepping across log-spaced or arbitrary t_arr
    t_prev = 0.0
    for k, t_cur in enumerate(t_arr):
        dt = float(t_cur - t_prev)
        if dt <= 0.0:
            Nit_out[k] = Nit
            continue
        # Sub-step if dt is large compared to diffusion time
        n_sub = max(int(np.ceil(np.log10(max(t_cur / max(t_prev, 1e-6), 1.0)) * 20)), 1)
        sub_dt = dt / n_sub
        for _ in range(n_sub):
            # Quasi-equilibrium flux at x=0: N_it = int_0^L N_H dx
            # Solve implicit diffusion with linearized Robin BC at x=0
            r = D_H * sub_dt / (dx * dx)
            main = np.full(n_x, 1.0 + 2.0 * r)
            off = np.full(n_x - 1, -r)
            # Zero-flux far boundary at x = L_ox
            main[-1] = 1.0 + r
            # Interface cell (half-volume dx/2):
            # (dx/2)*(NH[0] - NH_old[0])/dt = (kf_N0 - kr*Nit*NH[0]) + D_H*(NH[1] - NH[0])/dx
            alpha0 = (2.0 * sub_dt / dx) * kr * max(Nit, 1.0)
            main[0] = 1.0 + 2.0 * r + alpha0
            off_up = off.copy()
            off_up[0] = -2.0 * r
            rhs = NH.copy()
            rhs[0] += (2.0 * sub_dt / dx) * kf_N0
            A = diags([off, main, off_up], offsets=[-1, 0, 1], format="csc")
            NH = np.maximum(spsolve(A, rhs), 0.0)
            Nit = float(np.trapezoid(NH, x))
        Nit_out[k] = Nit
        t_prev = float(t_cur)
    return Nit_out


# --------------------------------------------------------------------------- #
# 2. HCI: Lucky-Electron Model (Hu et al., IEEE TED 1985)
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class HCIParams:
    """Parameters for the Hu et al. (1985) Lucky-Electron HCI model in Si NMOS."""

    phi_i_eV: float = 1.3  # Impact ionization threshold [eV]
    phi_it_eV: float = 3.7  # Interface trap generation barrier [eV]
    phi_b_eV: float = 3.2  # Si/SiO2 electron barrier [eV]
    lambda_cm: float = 9.2e-7  # Hot-electron mean free path (9.2 nm) [cm]
    C1_sub: float = 1.2  # Substrate current prefactor
    H_const: float = 1.0e-3  # Lifetime constant [A*s/cm]

    @property
    def m_exponent(self) -> float:
        return self.phi_it_eV / self.phi_i_eV


def hci_substrate_current(
    Id_A: np.ndarray | float,
    Em_V_cm: np.ndarray | float,
    params: HCIParams | None = None,
) -> np.ndarray:
    """Lucky-electron substrate current I_sub [A] (Hu et al. 1985)."""
    p = params or HCIParams()
    Em = np.maximum(np.asarray(Em_V_cm, dtype=float), 1.0)
    Id = np.asarray(Id_A, dtype=float)
    return p.C1_sub * Id * np.exp(-p.phi_i_eV / (p.lambda_cm * Em))


def hci_gate_current(
    Id_A: np.ndarray | float,
    Em_V_cm: np.ndarray | float,
    P_ox: float = 1.0e-3,
    params: HCIParams | None = None,
) -> np.ndarray:
    """Lucky-electron gate injection current I_g [A] (Hu et al. 1985)."""
    p = params or HCIParams()
    Em = np.maximum(np.asarray(Em_V_cm, dtype=float), 1.0)
    Id = np.asarray(Id_A, dtype=float)
    return P_ox * Id * np.exp(-p.phi_b_eV / (p.lambda_cm * Em))


def hci_lifetime(
    Id_A: np.ndarray | float,
    Isub_A: np.ndarray | float,
    W_cm: float = 1.0e-4,
    params: HCIParams | None = None,
) -> np.ndarray:
    """HCI device lifetime tau [s]: tau * (Id / W) = H * (Isub / Id)^(-m) (Hu et al. 1985)."""
    p = params or HCIParams()
    Id = np.maximum(np.asarray(Id_A, dtype=float), 1e-30)
    Isub = np.maximum(np.asarray(Isub_A, dtype=float), 1e-30)
    m = p.m_exponent
    return p.H_const * (W_cm / Id) * ((Isub / Id) ** (-m))


# --------------------------------------------------------------------------- #
# 3. TDDB: E-model (McPherson & Mogul 1998), 1/E-model (Chen et al. 1985), Weibull
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class TDDBParams:
    """Parameters for SiO2 TDDB E-model, 1/E-model, and Weibull area scaling."""

    # E-model (McPherson & Mogul 1998)
    t0_E_s: float = 1.0e-11
    gamma_cm_MV: float = 4.5  # Field acceleration parameter [cm/MV]
    Ea_eV: float = 0.70  # Activation energy [eV]
    # 1/E-model (Chen, Holland & Hu 1985)
    tau0_invE_s: float = 1.0e-11
    G_MV_cm: float = 350.0  # Anode hole injection slope [MV/cm]
    # Weibull
    beta: float = 1.5  # Weibull shape slope
    A_ref_cm2: float = 1.0e-4  # Reference gate oxide area [cm^2]


def tddb_lifetime_e_model(
    E_ox_MV_cm: np.ndarray | float,
    T_K: float = 300.0,
    params: TDDBParams | None = None,
) -> np.ndarray:
    """Thermochemical E-model t_63 [s] (McPherson & Mogul 1998)."""
    p = params or TDDBParams()
    E = np.asarray(E_ox_MV_cm, dtype=float)
    return p.t0_E_s * np.exp(-p.gamma_cm_MV * np.abs(E) + p.Ea_eV / (K_B_EV * T_K))


def tddb_lifetime_inv_e_model(
    E_ox_MV_cm: np.ndarray | float,
    params: TDDBParams | None = None,
) -> np.ndarray:
    """Anode-hole-injection 1/E-model t_63 [s] (Chen, Holland & Hu 1985)."""
    p = params or TDDBParams()
    E = np.maximum(np.abs(np.asarray(E_ox_MV_cm, dtype=float)), 1e-6)
    return p.tau0_invE_s * np.exp(p.G_MV_cm / E)


def tddb_weibull_cdf(
    t_s: np.ndarray | float,
    t63_ref_s: float,
    area_cm2: float,
    params: TDDBParams | None = None,
) -> np.ndarray:
    """Weibull cumulative failure probability F(t) with area scaling."""
    p = params or TDDBParams()
    t = np.maximum(np.asarray(t_s, dtype=float), 0.0)
    t63_scaled = t63_ref_s * ((p.A_ref_cm2 / max(area_cm2, 1e-30)) ** (1.0 / p.beta))
    return 1.0 - np.exp(-((t / max(t63_scaled, 1e-30)) ** p.beta))
