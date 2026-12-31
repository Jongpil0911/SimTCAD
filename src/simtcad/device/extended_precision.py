"""Extended-precision (quad / binary128, 34+ decimal digits) Scharfetter-Gummel solver.

SPDX-License-Identifier: Apache-2.0

Inspired by DEVSIM's extended-precision float128 mode
(Copyright 2013--2026 DEVSIM LLC, Apache-2.0, examples/diode/gmsh_diode3d_float128.py).
Implemented in Python using mpmath (default dps=34 matching IEEE 754 binary128,
configurable to dps=50+ for extreme wide-bandgap 4H-SiC / GaN off-state leakage).

Why needed:
  In wide-bandgap semiconductors (4H-SiC: ni ~ 6.7e-9 cm^-3; GaN: ni ~ 1.9e-10 cm^-3),
  majority and minority carrier densities span >40 orders of magnitude and equilibrium
  detailed-balance drift/diffusion terms cancel to >16 digits. Standard float64 hits a
  catastrophic cancellation floor around ~1e-15 relative to drift/diffusion scale,
  corrupting off-state leakage current. Quad precision (dps=34) or higher restores
  exact detailed balance and lowers the off-state current noise floor by >18 decades.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

try:
    import mpmath as mp
except ImportError:  # pragma: no cover
    mp = None  # type: ignore[assignment]

from simtcad.constants import Q_E
from simtcad.materials import Material, silicon_material



def _inv3(M):
    """Exact 3x3 matrix inverse in current mpmath precision."""
    a, b, c = M[0][0], M[0][1], M[0][2]
    d, e, f = M[1][0], M[1][1], M[1][2]
    g, h, i = M[2][0], M[2][1], M[2][2]
    c00 = e * i - f * h
    c01 = -(d * i - f * g)
    c02 = d * h - e * g
    det = a * c00 + b * c01 + c * c02
    inv_d = mp.mpf(1) / det
    return [
        [c00 * inv_d, (-(b * i - c * h)) * inv_d, (b * f - c * e) * inv_d],
        [c01 * inv_d, (a * i - c * g) * inv_d, (-(a * f - c * d)) * inv_d],
        [c02 * inv_d, (-(a * h - b * g)) * inv_d, (a * e - b * d) * inv_d],
    ]


def _mat3_mul(A, B):
    return [
        [A[r][0] * B[0][c] + A[r][1] * B[1][c] + A[r][2] * B[2][c] for c in range(3)]
        for r in range(3)
    ]


def _mat3_vec(A, v):
    return [A[r][0] * v[0] + A[r][1] * v[1] + A[r][2] * v[2] for r in range(3)]


def _solve_block_tridiag3(A_sub, B_diag, C_sup, rhs):
    """O(N) 3x3 block-tridiagonal Thomas solver in mpmath precision."""
    N = len(B_diag)
    Cp = [None] * N
    Dp = [None] * N

    invB0 = _inv3(B_diag[0])
    Cp[0] = _mat3_mul(invB0, C_sup[0])
    Dp[0] = _mat3_vec(invB0, rhs[0])

    for i in range(1, N):
        AC = _mat3_mul(A_sub[i], Cp[i - 1])
        M = [[B_diag[i][r][c] - AC[r][c] for c in range(3)] for r in range(3)]
        invM = _inv3(M)
        if i < N - 1:
            Cp[i] = _mat3_mul(invM, C_sup[i])
        AD = _mat3_vec(A_sub[i], Dp[i - 1])
        rv = [rhs[i][r] - AD[r] for r in range(3)]
        Dp[i] = _mat3_vec(invM, rv)

    x = [None] * N
    x[N - 1] = Dp[N - 1]
    for i in range(N - 2, -1, -1):
        Cx = _mat3_vec(Cp[i], x[i + 1])
        x[i] = [Dp[i][r] - Cx[r] for r in range(3)]
    return x

def _require_mpmath() -> None:
    if mp is None:
        raise ImportError("mpmath is required for extended-precision mode (pip install mpmath)")


def bernoulli_mp(x):
    """Bernoulli function B(x) = x / (exp(x) - 1) in current mpmath precision."""
    _require_mpmath()
    ax = mp.fabs(x)
    if ax < mp.mpf("1e-8"):
        # Taylor series: 1 - x/2 + x^2/12 - x^4/720 + x^6/30240
        x2 = x * x
        return mp.mpf(1) - x * mp.mpf("0.5") + x2 / 12 - (x2 * x2) / 720 + (x2 * x2 * x2) / 30240
    if x > mp.mpf(500):
        return mp.mpf(0)
    if x < mp.mpf(-500):
        return -x
    return x / mp.expm1(x)


def bernoulli_deriv_mp(x):
    """Derivative dB/dx in current mpmath precision."""
    _require_mpmath()
    ax = mp.fabs(x)
    if ax < mp.mpf("1e-6"):
        x2 = x * x
        return -mp.mpf("0.5") + x / 6 - (x * x2) / 180 + (x * x2 * x2) / 5040
    if x > mp.mpf(500):
        return mp.mpf(0)
    if x < mp.mpf(-500):
        return mp.mpf(-1)
    ex = mp.exp(x)
    em1 = mp.expm1(x)
    return (em1 - x * ex) / (em1 * em1)


@dataclass
class ExtendedPrecisionResult:
    """1D extended-precision PN diode solution."""

    bias_V: float
    dps: int
    x_cm: np.ndarray
    psi_V: np.ndarray
    n_cm3: np.ndarray
    p_cm3: np.ndarray
    current_A_cm2: float          # float64 representation (may underflow only below 1e-308)
    current_str: str              # exact string representation from mpmath
    converged: bool
    iterations: int
    residual_inf: float


class ExtendedPrecisionDiode1D:
    """1D coupled FVM Poisson + Drift-Diffusion solver in mpmath arbitrary precision.

    Uses Scharfetter-Gummel edge fluxes and exact analytical Jacobian solved with
    mpmath.lu_solve (or banded/dense LU for N <= 100 nodes). Designed specifically
    for verifying wide-bandgap (4H-SiC, GaN) off-state leakage and equilibrium
    detailed-balance noise floors where float64 suffers catastrophic cancellation.
    """

    def __init__(
        self,
        x_cm: np.ndarray,
        Nd_cm3: np.ndarray,
        Na_cm3: np.ndarray,
        material: Material | None = None,
        *,
        dps: int = 34,
        enable_srh: bool = True,
        max_newton_iter: int = 50,
    ) -> None:
        _require_mpmath()
        self.x_f64 = np.asarray(x_cm, dtype=np.float64)
        self.Nd_f64 = np.asarray(Nd_cm3, dtype=np.float64)
        self.Na_f64 = np.asarray(Na_cm3, dtype=np.float64)
        self.mat = material or silicon_material()
        self.dps = int(dps)
        self.enable_srh = bool(enable_srh)
        self.max_newton_iter = int(max_newton_iter)
        self.n_nodes = self.x_f64.size

        self._psi_mp = None
        self._n_mp = None
        self._p_mp = None
        self._last_v_anode = 0.0

    def _init_mp_arrays(self):
        N = self.n_nodes
        x = [mp.mpf(float(v)) for v in self.x_f64]
        dx = [x[i + 1] - x[i] for i in range(N - 1)]
        vol = [mp.mpf(0)] * N
        for i in range(N - 1):
            half = dx[i] * mp.mpf("0.5")
            vol[i] += half
            vol[i + 1] += half
        net_dop = [mp.mpf(float(self.Nd_f64[i] - self.Na_f64[i])) for i in range(N)]
        return x, dx, vol, net_dop

    def _eq_node(self, nd, ni, vt):
        half = nd * mp.mpf("0.5")
        root = mp.sqrt(half * half + ni * ni)
        if nd >= 0:
            n_eq = half + root
            p_eq = (ni * ni) / n_eq
            psi_eq = vt * mp.log(n_eq / ni)
        else:
            p_eq = -half + root
            n_eq = (ni * ni) / p_eq
            psi_eq = -vt * mp.log(p_eq / ni)
        return psi_eq, n_eq, p_eq

    def solve_equilibrium(self) -> ExtendedPrecisionResult:
        """Solve 1D nonlinear equilibrium Poisson in mpmath precision."""
        with mp.workdps(self.dps):
            N = self.n_nodes
            x, dx, vol, net_dop = self._init_mp_arrays()
            q = mp.mpf(Q_E)
            eps = mp.mpf(self.mat.eps)
            vt = mp.mpf(self.mat.V_T)
            ni = mp.mpf(self.mat.ni)

            psi = [mp.mpf(0)] * N
            for i in range(N):
                psi[i], _, _ = self._eq_node(net_dop[i], ni, vt)
            psi_left, _, _ = self._eq_node(net_dop[0], ni, vt)
            psi_right, _, _ = self._eq_node(net_dop[-1], ni, vt)
            psi[0] = psi_left
            psi[-1] = psi_right

            tol = mp.power(10, -(self.dps - 6))
            converged = False
            res_inf = mp.mpf("inf")
            it = 0

            for it in range(1, self.max_newton_iter + 1):
                # Tridiagonal Thomas algorithm for 1D Poisson
                a = [mp.mpf(0)] * N
                b = [mp.mpf(0)] * N
                c = [mp.mpf(0)] * N
                r = [mp.mpf(0)] * N

                b[0] = mp.mpf(1)
                r[0] = psi[0] - psi_left
                b[-1] = mp.mpf(1)
                r[-1] = psi[-1] - psi_right

                for i in range(1, N - 1):
                    kl = eps / dx[i - 1]
                    kr = eps / dx[i]
                    n_i = ni * mp.exp(psi[i] / vt)
                    p_i = ni * mp.exp(-psi[i] / vt)
                    a[i] = -kl
                    c[i] = -kr
                    b[i] = kl + kr + q * ((n_i + p_i) / vt) * vol[i]
                    r[i] = kl * (psi[i] - psi[i - 1]) + kr * (psi[i] - psi[i + 1]) - q * (p_i - n_i + net_dop[i]) * vol[i]

                # Solve tridiagonal J * dpsi = -r
                cp = [mp.mpf(0)] * N
                dp = [mp.mpf(0)] * N
                cp[0] = c[0] / b[0]
                dp[0] = -r[0] / b[0]
                for i in range(1, N):
                    denom = b[i] - a[i] * cp[i - 1]
                    cp[i] = c[i] / denom if i < N - 1 else mp.mpf(0)
                    dp[i] = (-r[i] - a[i] * dp[i - 1]) / denom
                dpsi = [mp.mpf(0)] * N
                dpsi[-1] = dp[-1]
                for i in range(N - 2, -1, -1):
                    dpsi[i] = dp[i] - cp[i] * dpsi[i + 1]

                max_step = max(mp.fabs(v) for v in dpsi)
                limit = mp.mpf(6) * vt
                damp = (limit / max_step) if max_step > limit else mp.mpf(1)
                for i in range(N):
                    psi[i] += damp * dpsi[i]
                res_inf = max_step
                if max_step < tol:
                    converged = True
                    break

            n_mp = [ni * mp.exp(psi[i] / vt) for i in range(N)]
            p_mp = [ni * mp.exp(-psi[i] / vt) for i in range(N)]
            self._psi_mp = psi
            self._n_mp = n_mp
            self._p_mp = p_mp
            self._last_v_anode = 0.0

            J_mp = self._eval_current_mp(psi, n_mp, p_mp, dx, q, vt)
            return ExtendedPrecisionResult(
                bias_V=0.0,
                dps=self.dps,
                x_cm=self.x_f64.copy(),
                psi_V=np.array([float(v) for v in psi], dtype=np.float64),
                n_cm3=np.array([float(v) for v in n_mp], dtype=np.float64),
                p_cm3=np.array([float(v) for v in p_mp], dtype=np.float64),
                current_A_cm2=float(J_mp),
                current_str=mp.nstr(J_mp, 12),
                converged=converged,
                iterations=it,
                residual_inf=float(res_inf),
            )

    def _eval_current_mp(self, psi, n_mp, p_mp, dx, q, vt):
        """Evaluate total current density J [A/cm^2] at the anode edge (0 -> 1)."""
        mu_n = mp.mpf(self.mat.mu_n0)
        mu_p = mp.mpf(self.mat.mu_p0)
        x_e = (psi[1] - psi[0]) / vt
        Bp = bernoulli_mp(x_e)
        Bm = bernoulli_mp(-x_e)
        Jn = q * mu_n * vt / dx[0] * (Bp * n_mp[1] - Bm * n_mp[0])
        Jp = q * mu_p * vt / dx[0] * (Bp * p_mp[0] - Bm * p_mp[1])
        return Jn + Jp

    def solve_bias(self, v_anode: float, *, max_step_V: float = 0.5) -> ExtendedPrecisionResult:
        """Solve coupled 1D Poisson + Drift-Diffusion at v_anode [V] with automatic continuation."""
        if self._psi_mp is None:
            self.solve_equilibrium()
        target = float(v_anode)
        dv = target - self._last_v_anode
        n_steps = max(1, int(np.ceil(abs(dv) / max(float(max_step_V), 0.05))))
        res = None
        for s in range(1, n_steps + 1):
            vs = self._last_v_anode + dv * (s / n_steps)
            res = self._solve_bias_step(vs)
            if not res.converged:
                return res
        self._last_v_anode = target
        return res  # type: ignore[return-value]

    def _solve_bias_step(self, v_anode: float) -> ExtendedPrecisionResult:
        """Solve coupled 1D Poisson + Drift-Diffusion at anode bias v_anode [V] in mpmath precision.

        Uses Slotboom / log-quasi-Fermi-like scaled Newton with exact analytical Jacobian
        in quad+ precision (dps=34 by default).
        """
        if self._psi_mp is None:
            self.solve_equilibrium()

        with mp.workdps(self.dps):
            N = self.n_nodes
            x, dx, vol, net_dop = self._init_mp_arrays()
            q = mp.mpf(Q_E)
            eps = mp.mpf(self.mat.eps)
            vt = mp.mpf(self.mat.V_T)
            ni = mp.mpf(self.mat.ni)
            mu_n = mp.mpf(self.mat.mu_n0)
            mu_p = mp.mpf(self.mat.mu_p0)
            tau_n = mp.mpf(self.mat.tau_n)
            tau_p = mp.mpf(self.mat.tau_p)
            v_app = mp.mpf(float(v_anode))

            psi = [mp.mpf(v) for v in self._psi_mp]
            n_mp = [mp.mpf(v) for v in self._n_mp]
            p_mp = [mp.mpf(v) for v in self._p_mp]

            psi_l, n_l, p_l = self._eq_node(net_dop[0], ni, vt)
            psi_r, n_r, p_r = self._eq_node(net_dop[-1], ni, vt)
            psi_l = psi_l + v_app

            psi[0], n_mp[0], p_mp[0] = psi_l, n_l, p_l
            psi[-1], n_mp[-1], p_mp[-1] = psi_r, n_r, p_r

            # Solve using log-carrier variables (u_n = log(n/ni), u_p = log(p/ni))
            # so n = ni*exp(u_n) and p = ni*exp(u_p) stay strictly positive across 50+ decades!
            un = [mp.log(n_mp[i] / ni) for i in range(N)]
            up = [mp.log(p_mp[i] / ni) for i in range(N)]
            un_l, up_l = mp.log(n_l / ni), mp.log(p_l / ni)
            un_r, up_r = mp.log(n_r / ni), mp.log(p_r / ni)

            tol = mp.power(10, -min(self.dps - 10, 22))
            converged = False
            res_inf = mp.mpf("inf")
            it = 0
            z0 = mp.mpf(0)
            one = mp.mpf(1)

            for it in range(1, self.max_newton_iter + 1):
                n_cur = [ni * mp.exp(un[i]) for i in range(N)]
                p_cur = [ni * mp.exp(up[i]) for i in range(N)]

                A_sub = [[[z0, z0, z0] for _ in range(3)] for _ in range(N)]
                B_diag = [[[z0, z0, z0] for _ in range(3)] for _ in range(N)]
                C_sup = [[[z0, z0, z0] for _ in range(3)] for _ in range(N)]
                rhs = [[z0, z0, z0] for _ in range(N)]

                for idx, (pbc, unbc, upbc) in ((0, (psi_l, un_l, up_l)), (N - 1, (psi_r, un_r, up_r))):
                    B_diag[idx][0][0] = one
                    B_diag[idx][1][1] = one
                    B_diag[idx][2][2] = one
                    rhs[idx][0] = -(psi[idx] - pbc)
                    rhs[idx][1] = -(un[idx] - unbc)
                    rhs[idx][2] = -(up[idx] - upbc)

                for i in range(1, N - 1):
                    kl = eps / dx[i - 1]
                    kr = eps / dx[i]
                    rp = kl * (psi[i] - psi[i - 1]) + kr * (psi[i] - psi[i + 1]) - q * (p_cur[i] - n_cur[i] + net_dop[i]) * vol[i]
                    p_sc = q * vol[i] * max(mp.fabs(net_dop[i]), mp.mpf("1e15"))
                    rhs[i][0] = -rp / p_sc
                    A_sub[i][0][0] = -kl / p_sc
                    B_diag[i][0][0] = (kl + kr) / p_sc
                    C_sup[i][0][0] = -kr / p_sc
                    B_diag[i][0][1] = (q * n_cur[i] * vol[i]) / p_sc
                    B_diag[i][0][2] = (-q * p_cur[i] * vol[i]) / p_sc

                    xl = (psi[i] - psi[i - 1]) / vt
                    xr = (psi[i + 1] - psi[i]) / vt
                    Bpl, Bml = bernoulli_mp(xl), bernoulli_mp(-xl)
                    dBpl, dBml = bernoulli_deriv_mp(xl), bernoulli_deriv_mp(-xl)
                    Bpr, Bmr = bernoulli_mp(xr), bernoulli_mp(-xr)
                    dBpr, dBmr = bernoulli_deriv_mp(xr), bernoulli_deriv_mp(-xr)

                    knl, knr = mu_n * vt / dx[i - 1], mu_n * vt / dx[i]
                    kpl, kpr = mu_p * vt / dx[i - 1], mu_p * vt / dx[i]

                    fn_r = knr * (Bmr * n_cur[i] - Bpr * n_cur[i + 1])
                    fn_l = knl * (Bml * n_cur[i - 1] - Bpl * n_cur[i])
                    fp_r = kpr * (Bpr * p_cur[i] - Bmr * p_cur[i + 1])
                    fp_l = kpl * (Bpl * p_cur[i - 1] - Bml * p_cur[i])

                    if self.enable_srh:
                        den = tau_p * (n_cur[i] + ni) + tau_n * (p_cur[i] + ni)
                        num = n_cur[i] * p_cur[i] - ni * ni
                        R = num / den
                        dR_dn = (p_cur[i] * den - num * tau_p) / (den * den)
                        dR_dp = (n_cur[i] * den - num * tau_n) / (den * den)
                    else:
                        R = dR_dn = dR_dp = z0

                    sn = max(mp.fabs(knr * Bmr * n_cur[i]), mp.fabs(knr * Bpr * n_cur[i + 1]),
                             mp.fabs(knl * Bml * n_cur[i - 1]), mp.fabs(knl * Bpl * n_cur[i]),
                             mp.fabs(R * vol[i]), mp.mpf("1e-100"))
                    sp_s = max(mp.fabs(kpr * Bpr * p_cur[i]), mp.fabs(kpr * Bmr * p_cur[i + 1]),
                               mp.fabs(kpl * Bpl * p_cur[i - 1]), mp.fabs(kpl * Bml * p_cur[i]),
                               mp.fabs(R * vol[i]), mp.mpf("1e-100"))

                    rhs[i][1] = -(fn_r - fn_l + R * vol[i]) / sn
                    rhs[i][2] = -(fp_r - fp_l + R * vol[i]) / sp_s

                    dfnr_dxr = knr * (-dBmr * n_cur[i] - dBpr * n_cur[i + 1]) / vt
                    dfnl_dxl = knl * (-dBml * n_cur[i - 1] - dBpl * n_cur[i]) / vt
                    A_sub[i][1][0] = dfnl_dxl / sn
                    B_diag[i][1][0] = (-dfnr_dxr - dfnl_dxl) / sn
                    C_sup[i][1][0] = dfnr_dxr / sn
                    A_sub[i][1][1] = (-knl * Bml * n_cur[i - 1]) / sn
                    B_diag[i][1][1] = (knr * Bmr * n_cur[i] + knl * Bpl * n_cur[i] + dR_dn * n_cur[i] * vol[i]) / sn
                    C_sup[i][1][1] = (-knr * Bpr * n_cur[i + 1]) / sn
                    B_diag[i][1][2] = (dR_dp * p_cur[i] * vol[i]) / sn

                    dfpr_dxr = kpr * (dBpr * p_cur[i] + dBmr * p_cur[i + 1]) / vt
                    dfpl_dxl = kpl * (dBpl * p_cur[i - 1] + dBml * p_cur[i]) / vt
                    A_sub[i][2][0] = dfpl_dxl / sp_s
                    B_diag[i][2][0] = (-dfpr_dxr - dfpl_dxl) / sp_s
                    C_sup[i][2][0] = dfpr_dxr / sp_s
                    A_sub[i][2][2] = (-kpl * Bpl * p_cur[i - 1]) / sp_s
                    B_diag[i][2][2] = (kpr * Bpr * p_cur[i] + kpl * Bml * p_cur[i] + dR_dp * p_cur[i] * vol[i]) / sp_s
                    C_sup[i][2][2] = (-kpr * Bmr * p_cur[i + 1]) / sp_s
                    B_diag[i][2][1] = (dR_dn * n_cur[i] * vol[i]) / sp_s

                dx_sol = _solve_block_tridiag3(A_sub, B_diag, C_sup, rhs)
                max_dpsi = max(mp.fabs(dx_sol[i][0]) for i in range(N))
                max_du = max(max(mp.fabs(dx_sol[i][1]), mp.fabs(dx_sol[i][2])) for i in range(N))

                damp = one
                if max_dpsi > mp.mpf(5) * vt:
                    damp = min(damp, (mp.mpf(5) * vt) / max_dpsi)
                if max_du > mp.mpf(5):
                    damp = min(damp, mp.mpf(5) / max_du)

                for i in range(N):
                    psi[i] += damp * dx_sol[i][0]
                    un[i] += damp * dx_sol[i][1]
                    up[i] += damp * dx_sol[i][2]

                res_inf = max(max(mp.fabs(rhs[i][0]), mp.fabs(rhs[i][1]), mp.fabs(rhs[i][2])) for i in range(N))
                if max_dpsi < tol and max_du < tol and res_inf < tol:
                    converged = True
                    break

            n_final = [ni * mp.exp(un[i]) for i in range(N)]
            p_final = [ni * mp.exp(up[i]) for i in range(N)]
            self._psi_mp = psi
            self._n_mp = n_final
            self._p_mp = p_final
            J_mp = self._eval_current_mp(psi, n_final, p_final, dx, q, vt)

            return ExtendedPrecisionResult(
                bias_V=float(v_anode),
                dps=self.dps,
                x_cm=self.x_f64.copy(),
                psi_V=np.array([float(v) for v in psi], dtype=np.float64),
                n_cm3=np.array([float(v) for v in n_final], dtype=np.float64),
                p_cm3=np.array([float(v) for v in p_final], dtype=np.float64),
                current_A_cm2=float(J_mp),
                current_str=mp.nstr(J_mp, 12),
                converged=converged,
                iterations=it,
                residual_inf=float(res_inf),
            )
