"""Hydrodynamic (Energy-Balance) Semiconductor Transport Solver (1D and 2D).

Clean-room implementation from primary peer-reviewed literature:
- K. Blotekjaer, "Transport equations for electrons in two-valley semiconductors,"
  IEEE Trans. Electron Devices, vol. 17, no. 1, pp. 38-47, 1970.
- R. Stratton, "Diffusion of hot and cold electrons in semiconductor barriers,"
  Phys. Rev., vol. 126, no. 6, pp. 2002-2014, 1962.
- G. Baccarani and M. R. Wordeman, "An investigation of steady-state velocity
  overshoot in silicon," Solid-State Electron., vol. 28, no. 4, pp. 407-416, 1985.
- W. Hansch and M. Miura-Mattausch, "The hot-electron problem in small semiconductor
  devices," J. Appl. Phys., vol. 60, no. 2, pp. 650-656, 1986.

Solves coupled Poisson, electron continuity (generalized Scharfetter-Gummel with
thermal diffusion), and electron energy-balance PDEs to capture non-local carrier
heating T_n(x) and velocity overshoot v_n(x) > v_sat in submicron structures.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve

from simtcad.constants import EPS_0 as EPS0, K_B as KB, Q_E as Q

EPS_SI = 11.7 * EPS0  # [F/cm]


@dataclass
class HydroConfig:
    """Parameters for the Baccarani-Wordeman (1985) electron energy-balance model."""

    T_lattice: float = 300.0  # Lattice temperature [K]
    mu_n0: float = 1400.0  # Low-field electron mobility [cm^2/(V*s)]
    v_sat: float = 1.07e7  # Saturation velocity [cm/s]
    tau_w: float = 0.3e-12  # Energy relaxation time [s] (0.3-0.4 ps in Si)
    wiedemann_franz_c: float = -0.5  # Thermal conductivity factor (5/2 + c)
    use_doping_mobility: bool = True  # Caughey-Thomas low-field mobility
    max_outer_iter: int = 300
    tol_psi: float = 1e-4
    tol_T: float = 1e-2  # [K]
    damping_T: float = 0.55


@dataclass
class HydroResult1D:
    """Result of a 1D hydrodynamic (or drift-diffusion) simulation."""

    x_cm: np.ndarray
    x_um: np.ndarray
    Nd_cm3: np.ndarray
    psi_V: np.ndarray
    E_V_cm: np.ndarray
    n_cm3: np.ndarray
    Tn_K: np.ndarray
    Jn_A_cm2: float
    vn_cm_s: np.ndarray
    converged: bool
    iterations: int
    v_peak_cm_s: float
    T_peak_K: float
    overshoot_ratio: float  # v_peak / v_sat


def _bernoulli(x: np.ndarray) -> np.ndarray:
    """Numerically stable Bernoulli function B(x) = x / (exp(x) - 1)."""
    x = np.asarray(x, dtype=float)
    out = np.empty_like(x)
    small = np.abs(x) < 1e-4
    xs = x[small]
    out[small] = 1.0 - 0.5 * xs + (xs * xs) / 12.0 - (xs ** 4) / 720.0
    big_pos = x > 50.0
    out[big_pos] = 0.0
    big_neg = x < -50.0
    out[big_neg] = -x[big_neg]
    mid = ~(small | big_pos | big_neg)
    xm = x[mid]
    out[mid] = xm / np.expm1(xm)
    return out


def caughey_thomas_mu_n0(N_tot: np.ndarray, T_L: float = 300.0) -> np.ndarray:
    """Low-field Caughey-Thomas (1967) electron mobility in Si [cm^2/(V*s)]."""
    tr = T_L / 300.0
    mu_min = 65.0 * (tr ** -0.57)
    mu_delta = 1265.0 * (tr ** -2.33)
    N_ref = 8.5e16 * (tr ** 2.4)
    alpha = 0.72 * (tr ** -0.146)
    return mu_min + mu_delta / (1.0 + (np.maximum(N_tot, 1.0) / N_ref) ** alpha)


def energy_mobility(mu_n0: np.ndarray | float, Tn_K: np.ndarray | float, cfg: HydroConfig) -> np.ndarray:
    """Baccarani-Wordeman (1985) energy-dependent mobility mu_n(T_n)."""
    mu0 = np.asarray(mu_n0, dtype=float)
    Tn = np.maximum(np.asarray(Tn_K, dtype=float), cfg.T_lattice)
    alpha_n = (1.5 * KB * mu0) / (Q * cfg.tau_w * cfg.v_sat ** 2)
    return mu0 / (1.0 + alpha_n * (Tn - cfg.T_lattice))


def homogeneous_analytic(
    E_V_cm: np.ndarray | float,
    cfg: HydroConfig | None = None,
    mu_n0: float | None = None,
) -> dict[str, np.ndarray | str]:
    """Exact analytic homogeneous steady-state solution for T_n(E), mu_n(E), v_n(E).

    In uniform bulk silicon (grad n = 0, grad T_n = 0), steady-state energy balance
        (3/2) k_B (T_n - T_L) / tau_w = q mu_n(T_n) E^2
    with Baccarani-Wordeman mobility mu_n(T_n) = mu_n0 / (1 + alpha_n (T_n - T_L))
    has the exact closed-form solution:
        Delta T = (-1 + sqrt(1 + 4 (mu_n0 |E| / v_sat)^2)) / (2 alpha_n)
        v_n(E)  = 2 mu_n0 |E| / (1 + sqrt(1 + 4 (mu_n0 |E| / v_sat)^2)) -> v_sat.
    """
    c = cfg or HydroConfig()
    mu0 = c.mu_n0 if mu_n0 is None else float(mu_n0)
    E = np.abs(np.asarray(E_V_cm, dtype=float))
    alpha_n = (1.5 * KB * mu0) / (Q * c.tau_w * c.v_sat ** 2)
    disc = np.sqrt(1.0 + 4.0 * (mu0 * E / c.v_sat) ** 2)
    dT = (-1.0 + disc) / (2.0 * alpha_n)
    Tn = c.T_lattice + dT
    mu = mu0 / (1.0 + alpha_n * dT)
    vn = mu * E
    return {
        "E_V_cm": E,
        "Tn_K": Tn,
        "mu_n_cm2_Vs": mu,
        "vn_cm_s": vn,
        "tag": "analytic",
    }


def build_nplus_n_nplus_1d(
    L_nplus_um: float = 0.1,
    L_channel_um: float = 0.4,
    Nd_plus: float = 5.0e17,
    Nd_channel: float = 2.0e15,
    n_pts: int = 161,
    junction_sigma_um: float = 0.012,
) -> tuple[np.ndarray, np.ndarray]:
    """Build the classic Baccarani-Wordeman (1985) 1D n+-n-n+ submicron Si diode.

    Returns (x_cm, Nd_cm3) with smooth Gaussian-erf transitions at both junctions.
    """
    from scipy.special import erf

    L_tot_um = 2.0 * L_nplus_um + L_channel_um
    x_um = np.linspace(0.0, L_tot_um, n_pts)
    x1 = L_nplus_um
    x2 = L_nplus_um + L_channel_um
    s_left = 0.5 * (1.0 - erf((x_um - x1) / (np.sqrt(2.0) * junction_sigma_um)))
    s_right = 0.5 * (1.0 + erf((x_um - x2) / (np.sqrt(2.0) * junction_sigma_um)))
    Nd = Nd_channel + (Nd_plus - Nd_channel) * np.clip(s_left + s_right, 0.0, 1.0)
    return x_um * 1e-4, Nd


class HydrodynamicSolver1D:
    """1D Finite-Volume coupled Poisson + Electron Continuity + Energy-Balance solver."""

    def __init__(self, x_cm: np.ndarray, Nd_cm3: np.ndarray, config: HydroConfig | None = None) -> None:
        self.x = np.asarray(x_cm, dtype=float)
        self.Nd = np.asarray(Nd_cm3, dtype=float)
        self.cfg = config or HydroConfig()
        self.N = len(self.x)
        if self.N < 5:
            raise ValueError("Need at least 5 grid points for 1D hydrodynamic solver.")
        self.dx = np.diff(self.x)
        self.vol = np.zeros(self.N)
        self.vol[0] = 0.5 * self.dx[0]
        self.vol[-1] = 0.5 * self.dx[-1]
        self.vol[1:-1] = 0.5 * (self.dx[:-1] + self.dx[1:])
        if self.cfg.use_doping_mobility:
            self.mu0 = caughey_thomas_mu_n0(self.Nd, self.cfg.T_lattice)
        else:
            self.mu0 = np.full(self.N, self.cfg.mu_n0, dtype=float)

    def _solve_poisson_nonlinear(self, psi_init: np.ndarray, psi_left: float, psi_right: float) -> tuple[np.ndarray, np.ndarray]:
        """Equilibrium damped Newton Poisson solve."""
        psi = psi_init.copy()
        Vt0 = KB * self.cfg.T_lattice / Q
        n_ref = self.Nd[0]
        for _ in range(30):
            arg = np.clip((psi - psi_left) / Vt0, -40.0, 40.0)
            n = n_ref * np.exp(arg)
            dn_dpsi = n / Vt0
            N = self.N
            A = lil_matrix((N, N), dtype=float)
            res = np.zeros(N, dtype=float)
            A[0, 0] = 1.0
            res[0] = psi[0] - psi_left
            A[N - 1, N - 1] = 1.0
            res[N - 1] = psi[N - 1] - psi_right
            for i in range(1, N - 1):
                g_l = EPS_SI / self.dx[i - 1]
                g_r = EPS_SI / self.dx[i]
                flux = g_l * (psi[i] - psi[i - 1]) + g_r * (psi[i] - psi[i + 1])
                res[i] = flux - Q * (self.Nd[i] - n[i]) * self.vol[i]
                A[i, i - 1] = -g_l
                A[i, i] = g_l + g_r + Q * dn_dpsi[i] * self.vol[i]
                A[i, i + 1] = -g_r
            dpsi = spsolve(A.tocsr(), -res)
            max_step = float(np.max(np.abs(dpsi)))
            if max_step > 0.1:
                dpsi *= 0.1 / max_step
            psi += dpsi
            if max_step < 1e-9:
                break
        n = n_ref * np.exp(np.clip((psi - psi_left) / Vt0, -40.0, 40.0))
        return psi, n

    def _edge_flux_coeffs(self, psi: np.ndarray, Tn: np.ndarray, mu: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Generalized Scharfetter-Gummel coefficients for J_{i+1/2} = c_r * n_{i+1} - c_l * n_i."""
        T_mid = 0.5 * (Tn[:-1] + Tn[1:])
        mu_mid = 0.5 * (mu[:-1] + mu[1:])
        Vt_mid = KB * T_mid / Q
        u = (psi[1:] - psi[:-1]) / Vt_mid - (Tn[1:] - Tn[:-1]) / T_mid
        pref = Q * mu_mid * Vt_mid / self.dx
        c_r = pref * _bernoulli(u)
        c_l = pref * _bernoulli(-u)
        return c_l, c_r

    def _solve_continuity(self, psi: np.ndarray, Tn: np.ndarray, mu: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Solve dJ_n/dx = 0 with Dirichlet n(0)=Nd[0], n(L)=Nd[-1]. Returns (n, J_edge)."""
        N = self.N
        c_l, c_r = self._edge_flux_coeffs(psi, Tn, mu)
        A = lil_matrix((N, N), dtype=float)
        b = np.zeros(N, dtype=float)
        A[0, 0] = 1.0
        b[0] = self.Nd[0]
        A[N - 1, N - 1] = 1.0
        b[N - 1] = self.Nd[-1]
        for i in range(1, N - 1):
            A[i, i - 1] = c_l[i - 1]
            A[i, i] = -(c_l[i] + c_r[i - 1])
            A[i, i + 1] = c_r[i]
            b[i] = 0.0
        n = spsolve(A.tocsr(), b)
        n = np.maximum(n, 1.0)
        J_edge = c_r * n[1:] - c_l * n[:-1]
        return n, J_edge

    def _solve_energy_balance(
        self,
        psi: np.ndarray,
        n: np.ndarray,
        Tn_old: np.ndarray,
        mu: np.ndarray,
        J_edge: np.ndarray,
    ) -> np.ndarray:
        """Solve steady-state electron energy balance with upwind convective energy flux."""
        N = self.N
        c_wf = 2.5 + self.cfg.wiedemann_franz_c
        n_mid = np.sqrt(np.maximum(n[:-1] * n[1:], 1.0))
        mu_mid = 0.5 * (mu[:-1] + mu[1:])
        T_mid = 0.5 * (Tn_old[:-1] + Tn_old[1:])
        kappa_edge = c_wf * ((KB / Q) ** 2) * Q * mu_mid * n_mid * T_mid

        a_edge = -2.5 * (KB / Q) * J_edge

        A = lil_matrix((N, N), dtype=float)
        b = np.zeros(N, dtype=float)
        A[0, 0] = 1.0
        b[0] = self.cfg.T_lattice
        A[N - 1, N - 1] = 1.0
        b[N - 1] = self.cfg.T_lattice

        E_edge = -(psi[1:] - psi[:-1]) / self.dx

        for i in range(1, N - 1):
            kd_r = kappa_edge[i] / self.dx[i]
            kd_l = kappa_edge[i - 1] / self.dx[i - 1]
            a_r = a_edge[i]
            a_l = a_edge[i - 1]

            coeff_im1 = -kd_l - max(a_l, 0.0)
            coeff_ip1 = -kd_r + min(a_r, 0.0)
            coeff_i = kd_r + kd_l + max(a_r, 0.0) - min(a_l, 0.0)

            relax = 1.5 * n[i] * KB / self.cfg.tau_w * self.vol[i]
            coeff_i += relax

            joule = 0.5 * (J_edge[i - 1] * E_edge[i - 1] * self.dx[i - 1] + J_edge[i] * E_edge[i] * self.dx[i])
            joule = max(joule, 0.0)

            A[i, i - 1] = coeff_im1
            A[i, i] = coeff_i
            A[i, i + 1] = coeff_ip1
            b[i] = relax * self.cfg.T_lattice + joule

        Tn_new = spsolve(A.tocsr(), b)
        return np.maximum(Tn_new, self.cfg.T_lattice)

    def solve(self, V_bias: float, mode: str = "hydrodynamic") -> HydroResult1D:
        """Solve 1D device at applied voltage V_bias [V] on right contact (left grounded).

        mode: "hydrodynamic" (full energy balance) or "drift_diffusion" (local field mobility).
        """
        Vt0 = KB * self.cfg.T_lattice / Q
        psi_left = 0.0
        psi_right_eq = Vt0 * float(np.log(max(self.Nd[-1], 1.0) / max(self.Nd[0], 1.0)))

        psi_init = np.linspace(psi_left, psi_right_eq, self.N)
        Tn = np.full(self.N, self.cfg.T_lattice, dtype=float)
        psi, n = self._solve_poisson_nonlinear(psi_init, psi_left, psi_right_eq)

        n_ramp = max(int(np.ceil(abs(V_bias) / 0.25)), 1)
        biases = np.linspace(0.0, V_bias, n_ramp + 1)[1:]
        converged = False
        total_iters = 0
        J_edge = np.zeros(self.N - 1)

        for vb in biases:
            psi_r = psi_right_eq + float(vb)
            psi = psi + (psi_r - psi[-1]) * (self.x - self.x[0]) / (self.x[-1] - self.x[0])
            converged = False
            for _ in range(1, self.cfg.max_outer_iter + 1):
                total_iters += 1
                E_node = -np.gradient(psi, self.x)
                if mode == "hydrodynamic":
                    mu = energy_mobility(self.mu0, Tn, self.cfg)
                else:
                    disc = np.sqrt(1.0 + 4.0 * (self.mu0 * np.abs(E_node) / self.cfg.v_sat) ** 2)
                    mu = 2.0 * self.mu0 / (1.0 + disc)

                n_new, J_edge = self._solve_continuity(
                    psi,
                    Tn if mode == "hydrodynamic" else np.full(self.N, self.cfg.T_lattice),
                    mu,
                )
                psi_new = self._damped_poisson_step(psi, n_new, psi_left, psi_r)
                dpsi = float(np.max(np.abs(psi_new - psi)))
                psi = psi_new
                n = n_new

                if mode == "hydrodynamic":
                    Tn_calc = self._solve_energy_balance(psi, n, Tn, mu, J_edge)
                    Tn_next = (1.0 - self.cfg.damping_T) * Tn + self.cfg.damping_T * Tn_calc
                    dT = float(np.max(np.abs(Tn_next - Tn)))
                    Tn = Tn_next
                else:
                    dT = 0.0

                if dpsi < self.cfg.tol_psi and dT < self.cfg.tol_T:
                    converged = True
                    break

        E_node = -np.gradient(psi, self.x)
        Jn_avg = float(np.mean(J_edge))
        vn = np.abs(Jn_avg) / (Q * np.maximum(n, 1.0))
        v_peak = float(np.max(vn))
        T_peak = float(np.max(Tn))
        return HydroResult1D(
            x_cm=self.x.copy(),
            x_um=self.x * 1e4,
            Nd_cm3=self.Nd.copy(),
            psi_V=psi,
            E_V_cm=E_node,
            n_cm3=n,
            Tn_K=Tn,
            Jn_A_cm2=Jn_avg,
            vn_cm_s=vn,
            converged=converged,
            iterations=total_iters,
            v_peak_cm_s=v_peak,
            T_peak_K=T_peak,
            overshoot_ratio=v_peak / self.cfg.v_sat,
        )

    def _damped_poisson_step(self, psi: np.ndarray, n: np.ndarray, psi_left: float, psi_right: float) -> np.ndarray:
        """One stabilized Newton-Poisson update holding quasi-Fermi level fixed locally."""
        N = self.N
        Vt = KB * self.cfg.T_lattice / Q
        A = lil_matrix((N, N), dtype=float)
        res = np.zeros(N, dtype=float)
        A[0, 0] = 1.0
        res[0] = psi[0] - psi_left
        A[N - 1, N - 1] = 1.0
        res[N - 1] = psi[N - 1] - psi_right
        for i in range(1, N - 1):
            g_l = EPS_SI / self.dx[i - 1]
            g_r = EPS_SI / self.dx[i]
            flux = g_l * (psi[i] - psi[i - 1]) + g_r * (psi[i] - psi[i + 1])
            res[i] = flux - Q * (self.Nd[i] - n[i]) * self.vol[i]
            A[i, i - 1] = -g_l
            A[i, i] = g_l + g_r + Q * (n[i] / Vt) * self.vol[i]
            A[i, i + 1] = -g_r
        dpsi = spsolve(A.tocsr(), -res)
        max_step = float(np.max(np.abs(dpsi)))
        if max_step > 0.1:
            dpsi *= 0.1 / max_step
        return psi + dpsi


def solve_energy_balance_2d(
    x_cm: np.ndarray,
    y_cm: np.ndarray,
    psi_2d: np.ndarray,
    n_2d: np.ndarray,
    Jn_x_2d: np.ndarray,
    Jn_y_2d: np.ndarray,
    mu_n0_2d: np.ndarray | float = 1400.0,
    config: HydroConfig | None = None,
) -> np.ndarray:
    """Solve 2D steady-state electron energy-balance PDE on a tensor-product grid."""
    cfg = config or HydroConfig()
    ny, nx = psi_2d.shape
    mu0 = np.broadcast_to(np.asarray(mu_n0_2d, dtype=float), (ny, nx))
    Ey, Ex = np.gradient(-psi_2d, y_cm, x_cm)
    joule_2d = np.maximum(Jn_x_2d * Ex + Jn_y_2d * Ey, 0.0)

    dx = np.diff(x_cm)
    dy = np.diff(y_cm)
    vx = np.zeros(nx)
    vx[0], vx[-1] = 0.5 * dx[0], 0.5 * dx[-1]
    vx[1:-1] = 0.5 * (dx[:-1] + dx[1:])
    vy = np.zeros(ny)
    vy[0], vy[-1] = 0.5 * dy[0], 0.5 * dy[-1]
    vy[1:-1] = 0.5 * (dy[:-1] + dy[1:])

    Tn = np.full((ny, nx), cfg.T_lattice, dtype=float)
    c_wf = 2.5 + cfg.wiedemann_franz_c
    n_safe = np.maximum(n_2d, 1.0)

    for _ in range(15):
        mu = energy_mobility(mu0, Tn, cfg)
        kappa = c_wf * ((KB / Q) ** 2) * Q * mu * n_safe * Tn
        Ntot = ny * nx
        A = lil_matrix((Ntot, Ntot), dtype=float)
        b = np.zeros(Ntot, dtype=float)

        for j in range(ny):
            for i in range(nx):
                idx = j * nx + i
                if i == 0 or i == nx - 1 or j == 0 or j == ny - 1:
                    A[idx, idx] = 1.0
                    b[idx] = cfg.T_lattice
                    continue
                vol = vx[i] * vy[j]
                k_r = 0.5 * (kappa[j, i] + kappa[j, i + 1]) * vy[j] / dx[i]
                k_l = 0.5 * (kappa[j, i - 1] + kappa[j, i]) * vy[j] / dx[i - 1]
                k_u = 0.5 * (kappa[j, i] + kappa[j + 1, i]) * vx[i] / dy[j]
                k_d = 0.5 * (kappa[j - 1, i] + kappa[j, i]) * vx[i] / dy[j - 1]

                relax = 1.5 * n_safe[j, i] * KB / cfg.tau_w * vol
                A[idx, idx] = k_r + k_l + k_u + k_d + relax
                A[idx, idx + 1] = -k_r
                A[idx, idx - 1] = -k_l
                A[idx, idx + nx] = -k_u
                A[idx, idx - nx] = -k_d
                b[idx] = relax * cfg.T_lattice + joule_2d[j, i] * vol

        Tn_new = np.maximum(spsolve(A.tocsr(), b).reshape((ny, nx)), cfg.T_lattice)
        diff = float(np.max(np.abs(Tn_new - Tn)))
        Tn = 0.5 * Tn + 0.5 * Tn_new
        if diff < 1e-2:
            break
    return Tn
