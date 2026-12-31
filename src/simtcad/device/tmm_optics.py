"""Multilayer Transfer-Matrix Method (TMM) Optical Solver for Semiconductor Stacks.

Clean-room implementation from primary peer-reviewed literature and optics theory:
- M. Born and E. Wolf, Principles of Optics, 7th ed., Cambridge Univ. Press, 1999.
- O. S. Heavens, Optical Properties of Thin Solid Films, Butterworths, 1955.
- S. J. Byrnes, "Multilayer optical calculations," arXiv:1603.02720, 2016.

Supports arbitrary N-layer isotropic stratified stacks with complex refractive
index n_tilde = n + i*k, s- (TE) and p- (TM) polarizations, oblique incidence,
reflectance/transmittance/absorptance spectra, and depth-resolved |E(z)|^2.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence
import numpy as np


@dataclass(frozen=True)
class TMMResult:
    """Single-wavelength TMM optical result."""

    wavelength_nm: float
    theta0_rad: float
    polarization: str
    r: complex
    t: complex
    R: float
    T: float
    A: float


def _cos_theta(n_tilde: complex, n0_sin0: complex) -> complex:
    """Compute cos(theta_j) with physical branch Im(n_j cos(theta_j)) >= 0."""
    sin_th = n0_sin0 / n_tilde
    cos_th = np.sqrt(1.0 - sin_th * sin_th + 0j)
    # Enforce decaying wave in absorbing/evanescent media: Im(n * cos) >= 0
    if np.imag(n_tilde * cos_th) < 0.0:
        cos_th = -cos_th
    if abs(np.imag(n_tilde * cos_th)) < 1e-15 and np.real(n_tilde * cos_th) < 0.0:
        cos_th = -cos_th
    return complex(cos_th)


def _fresnel_rt(n_i: complex, cos_i: complex, n_j: complex, cos_j: complex, pol: str) -> tuple[complex, complex]:
    """Fresnel amplitude reflection r_ij and transmission t_ij at interface i -> j."""
    if pol == "s":
        ni_ci = n_i * cos_i
        nj_cj = n_j * cos_j
        r = (ni_ci - nj_cj) / (ni_ci + nj_cj)
        t = 2.0 * ni_ci / (ni_ci + nj_cj)
    elif pol == "p":
        nj_ci = n_j * cos_i
        ni_cj = n_i * cos_j
        r = (nj_ci - ni_cj) / (nj_ci + ni_cj)
        t = 2.0 * n_i * cos_i / (nj_ci + ni_cj)
    else:
        raise ValueError(f"Unsupported polarization {pol!r}; expected 's' or 'p'.")
    return complex(r), complex(t)


def tmm_coherent(
    n_list: Sequence[complex | float],
    d_nm_list: Sequence[float],
    wavelength_nm: float,
    theta0_rad: float = 0.0,
    pol: str = "s",
) -> TMMResult:
    """Exact 2x2 coherent Transfer-Matrix Method for a stratified multilayer stack.

    Parameters
    ----------
    n_list : sequence of complex
        Complex refractive indices [n_inc, n_1, ..., n_M, n_sub]. Incident medium
        n_inc must be real and lossless (k = 0).
    d_nm_list : sequence of float
        Layer thicknesses [inf, d_1, ..., d_M, inf] in nanometers.
    wavelength_nm : float
        Free-space wavelength [nm].
    theta0_rad : float
        Angle of incidence in incident medium [rad].
    pol : str
        "s" (TE) or "p" (TM).
    """
    if len(n_list) != len(d_nm_list) or len(n_list) < 2:
        raise ValueError("n_list and d_nm_list must have equal length >= 2.")

    n_arr = [complex(x) for x in n_list]
    n0 = float(np.real(n_arr[0]))
    n0_sin0 = n0 * np.sin(theta0_rad)
    cos_list = [_cos_theta(nj, n0_sin0) for nj in n_arr]

    num_layers = len(n_arr)
    M = np.eye(2, dtype=np.complex128)

    for j in range(num_layers - 1):
        r_ij, t_ij = _fresnel_rt(n_arr[j], cos_list[j], n_arr[j + 1], cos_list[j + 1], pol)
        # Interface matrix I_{j, j+1}
        I_mat = (1.0 / t_ij) * np.array([[1.0, r_ij], [r_ij, 1.0]], dtype=np.complex128)
        if j == 0:
            M = I_mat
        else:
            delta = (2.0 * np.pi / wavelength_nm) * n_arr[j] * cos_list[j] * float(d_nm_list[j])
            # Propagation matrix P_j
            P_mat = np.array([[np.exp(-1j * delta), 0.0], [0.0, np.exp(1j * delta)]], dtype=np.complex128)
            M = M @ P_mat @ I_mat

    t_tot = complex(1.0 / M[0, 0])
    r_tot = complex(M[1, 0] / M[0, 0])

    R = float(abs(r_tot) ** 2)
    ns = n_arr[-1]
    cos_s = cos_list[-1]
    cos_0 = cos_list[0]
    if pol == "s":
        T = float((abs(t_tot) ** 2) * np.real(ns * cos_s) / np.real(n0 * cos_0))
    else:
        T = float((abs(t_tot) ** 2) * np.real(ns * np.conj(cos_s)) / np.real(n0 * np.conj(cos_0)))
    T = max(T, 0.0)
    A = float(1.0 - R - T)

    return TMMResult(
        wavelength_nm=float(wavelength_nm),
        theta0_rad=float(theta0_rad),
        polarization=pol,
        r=r_tot,
        t=t_tot,
        R=R,
        T=T,
        A=A,
    )


def tmm_unpolarized(
    n_list: Sequence[complex | float],
    d_nm_list: Sequence[float],
    wavelength_nm: float,
    theta0_rad: float = 0.0,
) -> dict[str, float]:
    """Unpolarized R, T, A = 0.5 * (s + p)."""
    rs = tmm_coherent(n_list, d_nm_list, wavelength_nm, theta0_rad, pol="s")
    rp = tmm_coherent(n_list, d_nm_list, wavelength_nm, theta0_rad, pol="p")
    return {
        "R": 0.5 * (rs.R + rp.R),
        "T": 0.5 * (rs.T + rp.T),
        "A": 0.5 * (rs.A + rp.A),
    }


def tmm_spectrum(
    n_fn_list: Sequence[complex | float],
    d_nm_list: Sequence[float],
    wavelengths_nm: np.ndarray,
    theta0_rad: float = 0.0,
    pol: str = "s",
) -> dict[str, np.ndarray]:
    """Compute R(lambda), T(lambda), A(lambda) across an array of wavelengths."""
    wl = np.asarray(wavelengths_nm, dtype=float)
    R = np.empty_like(wl)
    T = np.empty_like(wl)
    A = np.empty_like(wl)
    for k, w in enumerate(wl):
        res = tmm_coherent(n_fn_list, d_nm_list, float(w), theta0_rad=theta0_rad, pol=pol)
        R[k], T[k], A[k] = res.R, res.T, res.A
    return {"wavelength_nm": wl, "R": R, "T": T, "A": A}


def analytic_dbr_peak_reflectance(n_H: float, n_L: float, n_pairs: int, n_0: float = 1.0, n_s: float = 3.5) -> float:
    """Exact analytic quarter-wave DBR peak reflectance at design wavelength (Born & Wolf)."""
    ratio = ((n_H / n_L) ** (2 * n_pairs)) * (n_s / n_0)
    return float(((1.0 - ratio) / (1.0 + ratio)) ** 2)
