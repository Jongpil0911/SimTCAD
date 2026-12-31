"""Semiconductor device physics models: Scharfetter-Gummel Bernoulli, SRH/Auger, Mobility."""

from __future__ import annotations

import numpy as np
from simtcad.constants import MaterialParams


def bernoulli(x: np.ndarray | float) -> np.ndarray:
    """Numerically stable Bernoulli function B(x) = x / (exp(x) - 1)."""
    xa = np.asarray(x, dtype=np.float64)
    out = np.empty_like(xa)

    small = np.abs(xa) < 1e-4
    pos_large = xa > 50.0
    neg_large = xa < -50.0
    mid = ~(small | pos_large | neg_large)

    if np.any(small):
        xs = xa[small]
        out[small] = 1.0 - 0.5 * xs + (xs * xs) / 12.0 - (xs**4) / 720.0
    if np.any(pos_large):
        out[pos_large] = xa[pos_large] * np.exp(-xa[pos_large])
    if np.any(neg_large):
        out[neg_large] = -xa[neg_large]
    if np.any(mid):
        xm = xa[mid]
        out[mid] = xm / np.expm1(xm)
    return out


def bernoulli_deriv(x: np.ndarray | float) -> np.ndarray:
    """Derivative dB(x)/dx = (exp(x) - 1 - x*exp(x)) / (exp(x) - 1)^2."""
    xa = np.asarray(x, dtype=np.float64)
    out = np.empty_like(xa)

    small = np.abs(xa) < 1e-3
    pos_large = xa > 50.0
    neg_large = xa < -50.0
    mid = ~(small | pos_large | neg_large)

    if np.any(small):
        xs = xa[small]
        out[small] = -0.5 + xs / 6.0 - (xs**3) / 180.0
    if np.any(pos_large):
        xp = xa[pos_large]
        out[pos_large] = (1.0 - xp) * np.exp(-xp)
    if np.any(neg_large):
        out[neg_large] = -1.0
    if np.any(mid):
        xm = xa[mid]
        em1 = np.expm1(xm)
        ex = em1 + 1.0
        out[mid] = (em1 - xm * ex) / (em1 * em1)
    return out


def srh_recombination(
    n: np.ndarray, p: np.ndarray, mat: MaterialParams
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Shockley-Read-Hall recombination rate R_SRH [cm^-3 s^-1] and derivatives (dR/dn, dR/dp)."""
    ni = mat.ni
    tn = mat.tau_n
    tp = mat.tau_p
    denom = tp * (n + ni) + tn * (p + ni)
    num = n * p - ni * ni
    R = num / denom
    dR_dn = (p * denom - num * tp) / (denom * denom)
    dR_dp = (n * denom - num * tn) / (denom * denom)
    return R, dR_dn, dR_dp


def auger_recombination(
    n: np.ndarray, p: np.ndarray, mat: MaterialParams
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Auger recombination rate R_Auger = (C_n n + C_p p)(np - ni^2) and derivatives."""
    ni2 = mat.ni * mat.ni
    cn = mat.C_n
    cp = mat.C_p
    diff = n * p - ni2
    factor = cn * n + cp * p
    R = factor * diff
    dR_dn = cn * diff + factor * p
    dR_dp = cp * diff + factor * n
    return R, dR_dn, dR_dp


def caughey_thomas_mobility(
    total_doping: np.ndarray, mat: MaterialParams
) -> tuple[np.ndarray, np.ndarray]:
    """Doping-dependent low-field electron and hole mobilities [cm^2/(V*s)]."""
    N = np.maximum(np.asarray(total_doping, dtype=np.float64), 1.0e10)
    mu_n = mat.mu_n_min + (mat.mu_n_max - mat.mu_n_min) / (1.0 + (N / mat.Nref_n) ** mat.alpha_n)
    mu_p = mat.mu_p_min + (mat.mu_p_max - mat.mu_p_min) / (1.0 + (N / mat.Nref_p) ** mat.alpha_p)
    return mu_n, mu_p


def canali_mobility(
    mu_low_n: np.ndarray,
    mu_low_p: np.ndarray,
    E_mag: np.ndarray,
    mat: MaterialParams,
) -> tuple[np.ndarray, np.ndarray]:
    """Canali high-field velocity saturation mobility model [cm^2/(V*s)]."""
    E = np.abs(E_mag)
    mu_n = mu_low_n / (1.0 + (mu_low_n * E / mat.vsat_n) ** mat.beta_n) ** (1.0 / mat.beta_n)
    mu_p = mu_low_p / (1.0 + (mu_low_p * E / mat.vsat_p) ** mat.beta_p) ** (1.0 / mat.beta_p)
    return mu_n, mu_p


def srh_recombination_arrays(
    n: np.ndarray,
    p: np.ndarray,
    ni: np.ndarray,
    tau_n: np.ndarray,
    tau_p: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-node SRH recombination rate R [cm^-3/s] and derivatives dR/dn, dR/dp for heterojunctions."""
    ni2 = ni * ni
    denom = tau_p * (n + ni) + tau_n * (p + ni)
    # Guard against 0/0 in ultra-wide-bandgap depleted regions where n, p, ni ~ 0
    denom_safe = np.maximum(denom, 1.0e-30)
    num = n * p - ni2
    R = num / denom_safe
    dR_dn = (p * denom_safe - num * tau_p) / (denom_safe * denom_safe)
    dR_dp = (n * denom_safe - num * tau_n) / (denom_safe * denom_safe)
    return R, dR_dn, dR_dp


def auger_recombination_arrays(
    n: np.ndarray,
    p: np.ndarray,
    ni: np.ndarray,
    C_n: np.ndarray,
    C_p: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-node Auger recombination rate R [cm^-3/s] and derivatives dR/dn, dR/dp."""
    ni2 = ni * ni
    factor = C_n * n + C_p * p
    diff = n * p - ni2
    R = factor * diff
    dR_dn = C_n * diff + factor * p
    dR_dp = C_p * diff + factor * n
    return R, dR_dn, dR_dp


def incomplete_ionization(
    Nd: np.ndarray,
    Na: np.ndarray,
    n: np.ndarray,
    p: np.ndarray,
    Nc: np.ndarray,
    Nv: np.ndarray,
    E_D: np.ndarray,
    E_A: np.ndarray,
    g_D: np.ndarray,
    g_A: np.ndarray,
    vt: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Incomplete dopant ionization (Mg acceptor ~0.17 eV, Si donor ~0.015 eV in GaN).

    N_D^+ = N_D / (1 + n / n_1),  n_1 = (N_c / g_D) * exp(-E_D / V_T)
    N_A^- = N_A / (1 + p / p_1),  p_1 = (N_v / g_A) * exp(-E_A / V_T)

    Where E_D <= 0 (or E_A <= 0), full ionization is used (N_D^+ = N_D, d/dn = 0).
    Returns (Nd_plus, Na_minus, dNd_dn, dNa_dp).
    """
    active_d = (E_D > 0.0) & (Nd > 0.0)
    active_a = (E_A > 0.0) & (Na > 0.0)

    Nd_plus = Nd.copy()
    dNd_dn = np.zeros_like(Nd, dtype=np.float64)
    if np.any(active_d):
        n1 = (Nc[active_d] / g_D[active_d]) * np.exp(-E_D[active_d] / vt)
        n1 = np.maximum(n1, 1.0e-30)
        denom_d = 1.0 + n[active_d] / n1
        Nd_plus[active_d] = Nd[active_d] / denom_d
        dNd_dn[active_d] = -Nd[active_d] / (n1 * denom_d * denom_d)

    Na_minus = Na.copy()
    dNa_dp = np.zeros_like(Na, dtype=np.float64)
    if np.any(active_a):
        p1 = (Nv[active_a] / g_A[active_a]) * np.exp(-E_A[active_a] / vt)
        p1 = np.maximum(p1, 1.0e-30)
        denom_a = 1.0 + p[active_a] / p1
        Na_minus[active_a] = Na[active_a] / denom_a
        dNa_dp[active_a] = -Na[active_a] / (p1 * denom_a * denom_a)

    return Nd_plus, Na_minus, dNd_dn, dNa_dp


def srh_trap_charge(
    n: np.ndarray,
    p: np.ndarray,
    Nc: np.ndarray,
    Nv: np.ndarray,
    Eg: np.ndarray,
    E_t_below_Ec: np.ndarray | float,
    Nt: np.ndarray | float,
    sigma_n: float,
    sigma_p: float,
    vt: float,
    kind: str = "acceptor",
    v_th: float = 1.0e7,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Steady-state SRH trap charge density (rho_trap / q) and derivatives w.r.t. n and p.

    For an acceptor-like trap (0 / -1): rho_trap / q = -N_t * f_t
    For a donor-like trap (+1 / 0):     rho_trap / q = +N_t * (1 - f_t)

    where f_t = (c_n * n + c_p * p_1t) / (c_n * (n + n_1t) + c_p * (p + p_1t)),
      n_1t = N_c * exp(-(E_c - E_t) / V_T),
      p_1t = N_v * exp(-(E_t - E_v) / V_T).
    """
    cn = sigma_n * v_th
    cp = sigma_p * v_th
    et_ec = np.asarray(E_t_below_Ec, dtype=np.float64)
    et_ev = np.maximum(Eg - et_ec, 0.0)
    n1t = Nc * np.exp(-np.clip(et_ec / vt, -50.0, 200.0))
    p1t = Nv * np.exp(-np.clip(et_ev / vt, -50.0, 200.0))

    num = cn * n + cp * p1t
    den = cn * (n + n1t) + cp * (p + p1t)
    den_safe = np.maximum(den, 1.0e-300)
    ft = np.clip(num / den_safe, 0.0, 1.0)
    dft_dn = cn * (den_safe - num) / (den_safe * den_safe)
    dft_dp = -cp * num / (den_safe * den_safe)

    Nt_arr = np.asarray(Nt, dtype=np.float64)
    if kind == "acceptor":
        return -Nt_arr * ft, -Nt_arr * dft_dn, -Nt_arr * dft_dp
    if kind == "donor":
        return Nt_arr * (1.0 - ft), -Nt_arr * dft_dn, -Nt_arr * dft_dp
    raise ValueError(f"Trap kind must be 'acceptor' or 'donor', got {kind!r}")


def caughey_thomas_arrays(
    N_tot: np.ndarray,
    mu_n_min: np.ndarray,
    mu_n_max: np.ndarray,
    Nref_n: np.ndarray,
    alpha_n: np.ndarray,
    mu_p_min: np.ndarray,
    mu_p_max: np.ndarray,
    Nref_p: np.ndarray,
    alpha_p: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-edge Caughey-Thomas / Farahmand low-field doping-dependent mobility [cm^2/(V*s)]."""
    N = np.maximum(np.asarray(N_tot, dtype=np.float64), 0.0)
    mu_n = mu_n_min + (mu_n_max - mu_n_min) / (1.0 + (N / Nref_n) ** alpha_n)
    mu_p = mu_p_min + (mu_p_max - mu_p_min) / (1.0 + (N / Nref_p) ** alpha_p)
    return mu_n, mu_p


def canali_arrays(
    mu_n_low: np.ndarray,
    mu_p_low: np.ndarray,
    E_mag: np.ndarray,
    vsat_n: np.ndarray,
    vsat_p: np.ndarray,
    beta_n: np.ndarray,
    beta_p: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-edge Canali high-field velocity-saturation mobility [cm^2/(V*s)]."""
    E = np.maximum(np.asarray(E_mag, dtype=np.float64), 0.0)
    mu_n = mu_n_low / (1.0 + (mu_n_low * E / vsat_n) ** beta_n) ** (1.0 / beta_n)
    mu_p = mu_p_low / (1.0 + (mu_p_low * E / vsat_p) ** beta_p) ** (1.0 / beta_p)
    return mu_n, mu_p


def farahmand_gan_electron_mobility(
    mu_n_low: np.ndarray,
    E_mag: np.ndarray,
    Ec: np.ndarray | float = 2.2089e5,
    vsat: np.ndarray | float = 1.9064e7,
    a: np.ndarray | float = 6.1973,
    n1: np.ndarray | float = 7.2044,
    n2: np.ndarray | float = 0.7857,
) -> np.ndarray:
    """Farahmand et al. (IEEE TED 2001) high-field GaN electron mobility with NDM [cm^2/(V*s)].

    mu_n(E) = (mu_0 + v_sat * (E^(n1 - 1) / E_c^n1)) / (1 + a * (E / E_c)^n2 + (E / E_c)^n1)
    """
    E = np.maximum(np.asarray(E_mag, dtype=np.float64), 1.0e-3)
    r = np.minimum(E / Ec, 100.0)
    r_n1 = r ** n1
    r_n2 = r ** n2
    num = mu_n_low + (vsat / E) * r_n1
    den = 1.0 + a * r_n2 + r_n1
    return num / den
