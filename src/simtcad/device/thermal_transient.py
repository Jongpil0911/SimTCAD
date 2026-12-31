"""1D Transient Lattice Thermal FVM Solver and Foster Package RC Network.

Clean-room implementation from primary literature:
- H. S. Carslaw and J. C. Jaeger, Conduction of Heat in Solids, 2nd ed.,
  Oxford University Press, 1959.
- G. K. Wachutka, "Rigorous thermodynamic treatment of heat generation and
  conduction in semiconductor device modeling," IEEE Trans. CAD, vol. 9,
  no. 11, pp. 1141-1149, 1990.

Solves:
    rho * c_p * dT/dt = d/dx ( kappa(T) * dT/dx ) + H(x, t)
using implicit Crank-Nicolson or BDF1 finite volumes, supporting surface heat
flux (Neumann), fixed heatsink (Dirichlet), and package thermal resistance
(Robin BC), plus multi-stage Foster RC transient thermal impedance Z_th(t).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence
import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
from scipy.special import erfc


@dataclass(frozen=True)
class ThermalMaterial:
    """Lattice thermal properties (default: Silicon at 300 K, CGS-cm-W-s-K)."""

    kappa_W_cmK: float = 1.48         # Thermal conductivity [W/(cm*K)]
    rho_cp_J_cm3K: float = 1.63       # Volumetric heat capacity rho*c_p [J/(cm^3*K)]
    kappa_temp_exp: float = 0.0       # kappa(T) = kappa0 * (T/300)^(-exp); 0 = constant

    @property
    def diffusivity_cm2_s(self) -> float:
        return self.kappa_W_cmK / self.rho_cp_J_cm3K


@dataclass
class TransientThermalResult:
    t_s: np.ndarray
    x_cm: np.ndarray
    T_K: np.ndarray                   # shape (n_t, n_x)
    T_surface_K: np.ndarray           # shape (n_t,)
    Z_th_cm2K_W: np.ndarray | None    # Transient thermal impedance if q0 > 0


def semi_infinite_const_flux_analytic(
    x_cm: np.ndarray | float,
    t_s: np.ndarray | float,
    q0_W_cm2: float,
    mat: ThermalMaterial | None = None,
) -> np.ndarray:
    """Exact Carslaw & Jaeger (1959, Sec. 2.9) Delta T(x, t) for semi-infinite solid under constant surface flux q0."""
    m = mat or ThermalMaterial()
    x = np.asarray(x_cm, dtype=float)
    t = np.maximum(np.asarray(t_s, dtype=float), 1e-30)
    alpha = m.diffusivity_cm2_s
    s = np.sqrt(alpha * t)
    u = x / (2.0 * s)
    dT = (2.0 * q0_W_cm2 / m.kappa_W_cmK) * (s / np.sqrt(np.pi) * np.exp(-u * u) - 0.5 * x * erfc(u))
    return np.where(np.asarray(t_s, dtype=float) <= 0.0, 0.0, dT)


def finite_slab_step_flux_analytic(
    x_cm: np.ndarray | float,
    t_s: float,
    L_cm: float,
    q0_W_cm2: float,
    mat: ThermalMaterial | None = None,
    n_terms: int = 80,
) -> np.ndarray:
    """Exact Fourier-series Delta T(x, t) for slab [0, L] with flux q0 at x=0 and fixed T=T0 at x=L (Carslaw & Jaeger 1959)."""
    m = mat or ThermalMaterial()
    x = np.asarray(x_cm, dtype=float)
    alpha = m.diffusivity_cm2_s
    steady = q0_W_cm2 * (L_cm - x) / m.kappa_W_cmK
    if t_s <= 0.0:
        return np.zeros_like(steady)
    series = np.zeros_like(steady, dtype=float)
    for k in range(n_terms):
        odd = 2 * k + 1
        lam = odd * np.pi / (2.0 * L_cm)
        series += (np.cos(lam * x) / (odd * odd)) * np.exp(-alpha * lam * lam * t_s)
    return steady - (8.0 * q0_W_cm2 * L_cm / (np.pi ** 2 * m.kappa_W_cmK)) * series


class TransientThermalSolver1D:
    """1D implicit FVM transient lattice heat solver on x in [0, L]."""

    def __init__(
        self,
        x_cm: np.ndarray,
        material: ThermalMaterial | None = None,
        T_amb: float = 300.0,
        R_th_pkg_cm2K_W: float = 0.0,
    ) -> None:
        self.x = np.asarray(x_cm, dtype=float)
        self.mat = material or ThermalMaterial()
        self.T_amb = float(T_amb)
        self.R_th_pkg = float(R_th_pkg_cm2K_W)
        self.N = len(self.x)
        self.dx = np.diff(self.x)
        self.vol = np.zeros(self.N, dtype=float)
        self.vol[0] = 0.5 * self.dx[0]
        self.vol[-1] = 0.5 * self.dx[-1]
        self.vol[1:-1] = 0.5 * (self.dx[:-1] + self.dx[1:])

    def _kappa(self, T: np.ndarray) -> np.ndarray:
        if self.mat.kappa_temp_exp == 0.0:
            return np.full_like(T, self.mat.kappa_W_cmK)
        return self.mat.kappa_W_cmK * (np.maximum(T, 50.0) / 300.0) ** (-self.mat.kappa_temp_exp)

    def solve(
        self,
        t_grid_s: np.ndarray,
        q0_W_cm2: float | Callable[[float], float] = 0.0,
        heat_source_W_cm3: Callable[[np.ndarray, float], np.ndarray] | None = None,
        method: str = "crank_nicolson",
    ) -> TransientThermalResult:
        """Integrate 1D heat equation over t_grid_s starting from uniform T = T_amb.

        Top boundary x=0: imposed heat flux q0(t) [W/cm^2].
        Bottom boundary x=L: Dirichlet T = T_amb if R_th_pkg == 0, else Robin BC
        with package thermal resistance R_th_pkg [cm^2*K/W].
        """
        t_arr = np.asarray(t_grid_s, dtype=float)
        theta = 0.5 if method == "crank_nicolson" else 1.0
        N = self.N
        T = np.full(N, self.T_amb, dtype=float)
        T_hist = np.empty((len(t_arr), N), dtype=float)
        T_hist[0] = T

        q_fn: Callable[[float], float] = q0_W_cm2 if callable(q0_W_cm2) else (lambda _t: float(q0_W_cm2))

        for k in range(1, len(t_arr)):
            dt = float(t_arr[k] - t_arr[k - 1])
            if dt <= 0.0:
                T_hist[k] = T
                continue
            t_prev, t_cur = float(t_arr[k - 1]), float(t_arr[k])
            kap = self._kappa(T)
            kap_edge = 0.5 * (kap[:-1] + kap[1:])
            g = kap_edge / self.dx  # conductance per unit area [W/(cm^2*K)]

            # Diffusion operator K such that (K @ T)_i = sum_j g_ij (T_i - T_j)
            diag_K = np.zeros(N, dtype=float)
            diag_K[:-1] += g
            diag_K[1:] += g
            off_K = -g

            # Mass matrix M = rho*cp*vol
            M_diag = self.mat.rho_cp_J_cm3K * self.vol

            # Source vector b(t)
            def _src(t_val: float) -> np.ndarray:
                b = np.zeros(N, dtype=float)
                b[0] += q_fn(t_val)
                if heat_source_W_cm3 is not None:
                    b += heat_source_W_cm3(self.x, t_val) * self.vol
                if self.R_th_pkg > 0.0:
                    b[-1] += self.T_amb / self.R_th_pkg
                return b

            if self.R_th_pkg > 0.0:
                diag_K[-1] += 1.0 / self.R_th_pkg

            # (M/dt + theta*K) T^{n+1} = (M/dt - (1-theta)*K) T^n + theta*b^{n+1} + (1-theta)*b^n
            main_lhs = M_diag / dt + theta * diag_K
            off_lhs = theta * off_K

            # Compute rhs = (M/dt - (1-theta)*K) @ T + b_eff
            KT = diag_K * T
            KT[:-1] += off_K * T[1:]
            KT[1:] += off_K * T[:-1]
            rhs = (M_diag / dt) * T - (1.0 - theta) * KT + theta * _src(t_cur) + (1.0 - theta) * _src(t_prev)

            if self.R_th_pkg == 0.0:
                # Enforce exact Dirichlet T[-1] = T_amb
                main_lhs[-1] = 1.0
                off_lhs_lo = off_lhs.copy()
                off_lhs_lo[-1] = 0.0
                rhs[-1] = self.T_amb
                A = diags([off_lhs_lo, main_lhs, off_lhs], offsets=[-1, 0, 1], format="csc")
            else:
                A = diags([off_lhs, main_lhs, off_lhs], offsets=[-1, 0, 1], format="csc")

            T = spsolve(A, rhs)
            T_hist[k] = T

        T_surf = T_hist[:, 0]
        q_ref = q_fn(float(t_arr[-1]))
        Z_th = (T_surf - self.T_amb) / q_ref if abs(q_ref) > 0.0 else None
        return TransientThermalResult(
            t_s=t_arr,
            x_cm=self.x.copy(),
            T_K=T_hist,
            T_surface_K=T_surf,
            Z_th_cm2K_W=Z_th,
        )


@dataclass(frozen=True)
class FosterThermalNetwork:
    """Multi-stage Foster RC thermal network for die + package transient impedance."""

    R_K_W: tuple[float, ...]
    tau_s: tuple[float, ...]

    def z_th(self, t_s: np.ndarray | float) -> np.ndarray:
        """Step thermal impedance Z_th(t) = sum_k R_k (1 - exp(-t / tau_k)) [K/W]."""
        t = np.maximum(np.asarray(t_s, dtype=float), 0.0)
        z = np.zeros_like(t, dtype=float)
        for Rk, tk in zip(self.R_K_W, self.tau_s):
            z = z + Rk * (1.0 - np.exp(-t / tk))
        return z

    @property
    def R_th_total(self) -> float:
        return float(sum(self.R_K_W))
