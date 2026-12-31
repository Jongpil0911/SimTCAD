"""Band-to-band tunneling, trap-assisted tunneling and gate-oxide tunneling models.

Clean-room implementation from the original papers and open literature:

* E. O. Kane, "Theory of tunneling", J. Appl. Phys. 32, 83 (1961):
  local generation rate G = A E^P exp(-B/E); P = 2 (direct) or 2.5
  (indirect, phonon-assisted).
* G. A. M. Hurkx, D. B. M. Klaassen, M. P. G. Knuvers, "A new recombination
  model for device simulation including tunneling", IEEE Trans. Electron
  Devices 39, 331 (1992): recombination form R = G0(E) * D with the
  statistical factor D = (n p - ni^2)/((n+ni)(p+ni)), and the
  trap-assisted-tunneling field-enhancement factor Gamma(E).
* K. H. Kao et al., IEEE Trans. Electron Devices 59, 292 (2012), Table
  (as reproduced by Jiao et al., J. Semicond. 34, 092002 (2013), Table 1):
  Kane parameters for Si calculated from Kane's theory, [100]:
  direct A = 1.35e20 cm^-3 s^-1, B = 1.01e8 V/cm, P = 2;
  indirect A = 3.29e15 cm^-3 s^-1, B = 2.38e7 V/cm, P = 2.5.
* A. Schenk, "Rigorous theory and simplified model of the band-to-band
  tunneling in silicon", Solid-State Electron. 36, 19 (1993), in the form
  quoted by A. Heigl, A. Schenk, G. Wachutka, IWCE 2009:
  R = A F^2 D [f_B H(x-) + (f_B + 1) H(x+)], x = (3 Fc / 2F)^(2/3),
  Fc ~ 2.5e7 V/cm.
* M. Lenzlinger and E. H. Snow, "Fowler-Nordheim tunneling into thermally
  grown SiO2", J. Appl. Phys. 40, 278 (1969): J = A E^2 exp(-B/E).

Units: electric field in V/cm, rates in cm^-3 s^-1, currents in A/cm^2.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math

import numpy as np
from scipy import special

K_B_EV = 8.617333262e-5  # eV/K
HBAR_JS = 1.054571817e-34
Q_E = 1.602176634e-19
M0 = 9.1093837e-31
H_JS = 2.0 * math.pi * HBAR_JS


# ---------------------------------------------------------------------------
# Kane / Hurkx local BTBT
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class KaneParams:
    """G0(E) = A E^P exp(-B/E), E in V/cm."""

    A: float
    B: float
    P: float
    label: str = "kane"
    citation: str = ""


KANE_SI_INDIRECT = KaneParams(
    A=3.29e15, B=2.38e7, P=2.5, label="kane_indirect",
    citation="Kane 1961; parameters Kao et al., IEEE TED 59, 292 (2012)",
)
KANE_SI_DIRECT = KaneParams(
    A=1.35e20, B=1.01e8, P=2.0, label="kane_direct",
    citation="Kane 1961; parameters Kao et al., IEEE TED 59, 292 (2012)",
)


def kane_rate(E: np.ndarray, prm: KaneParams) -> tuple[np.ndarray, np.ndarray]:
    """Return G0(E) and dG0/dE."""
    E = np.asarray(E, dtype=float)
    Es = np.maximum(E, 1.0)  # guard; rate is ~0 there anyway
    g = prm.A * Es ** prm.P * np.exp(-prm.B / Es)
    g = np.where(E > 1.0, g, 0.0)
    dg = g * (prm.P / Es + prm.B / Es ** 2)
    dg = np.where(E > 1.0, dg, 0.0)
    return g, dg


def statistical_factor(n, p, ni):
    """Hurkx D = (n p - ni^2)/((n + ni)(p + ni)) and derivatives.

    D -> -1 in a depleted reverse-biased junction (generation), D = 0 in
    equilibrium, D > 0 under forward injection (recombination).
    """
    n = np.asarray(n, dtype=float)
    p = np.asarray(p, dtype=float)
    ni = np.asarray(ni, dtype=float)
    den = (n + ni) * (p + ni)
    num = n * p - ni * ni
    D = num / den
    dD_dn = (p * den - num * (p + ni)) / den ** 2
    dD_dp = (n * den - num * (n + ni)) / den ** 2
    return D, dD_dn, dD_dp


# ---------------------------------------------------------------------------
# Schenk phonon-assisted BTBT
# ---------------------------------------------------------------------------
HW_TA_SI_EV = 0.0186  # TA phonon energy in Si (Schenk 1993)


def schenk_H(x: np.ndarray) -> np.ndarray:
    """H(x) = 2 int_x^inf Ai(y)/y^3 dy  (Heigl, Schenk & Wachutka, IWCE 2009, Eq. 11)."""
    from scipy.integrate import quad

    x = np.atleast_1d(np.asarray(x, dtype=float))
    out = np.empty_like(x)
    for i, xv in np.ndenumerate(x):
        out[i] = 2.0 * quad(lambda y: special.airy(y)[0] / y ** 3, xv, np.inf, limit=500)[0]
    return out


_SCHENK_GRID = None


def _schenk_H_interp(x: np.ndarray) -> np.ndarray:
    global _SCHENK_GRID
    if _SCHENK_GRID is None:
        xs = np.concatenate([np.linspace(0.05, 4.0, 160), np.geomspace(4.0, 90.0, 200)])
        _SCHENK_GRID = (xs, schenk_H(xs))
    xs, hs = _SCHENK_GRID
    x = np.asarray(x, dtype=float)
    xc = np.clip(x, xs[0], xs[-1])
    # log-log interpolation (H > 0 for x > 0)
    return np.exp(np.interp(np.log(xc), np.log(xs), np.log(hs)))


@dataclass(frozen=True)
class SchenkParams:
    A: float = 6.33e22      # cm^-3 s^-1 (V/cm)^-2; normalised to Kane indirect Si at 1 MV/cm, 300 K
    Fc_minus: float = 2.5e7  # V/cm, phonon absorption branch
    Fc_plus: float = 2.5e7   # V/cm, phonon emission branch
    hw_eV: float = HW_TA_SI_EV
    label: str = "schenk"
    citation: str = "Schenk, Solid-State Electron. 36, 19 (1993); Heigl et al., IWCE 2009"


def schenk_rate(E: np.ndarray, prm: SchenkParams, T: float = 300.0) -> tuple[np.ndarray, np.ndarray]:
    """Schenk phonon-assisted BTBT prefactor S(E) = A F^2 [fB H(x-) + (fB+1) H(x+)] and derivative."""
    E = np.asarray(E, dtype=float)
    Es = np.maximum(E, 1.0e3)
    fB = 1.0 / math.expm1(prm.hw_eV / (K_B_EV * T))
    out = np.zeros_like(Es)
    dout = np.zeros_like(Es)
    h = 1.0e-3
    for sgn, (Fc, w) in zip((0, 1), ((prm.Fc_minus, fB), (prm.Fc_plus, fB + 1.0))):
        def term(F):
            x = (1.5 * Fc / F) ** (2.0 / 3.0)
            return w * _schenk_H_interp(x)
        out += term(Es)
        # numerical derivative in log-field (smooth function)
        dout += (term(Es * (1 + h)) - term(Es * (1 - h))) / (2 * h * Es)
    S = prm.A * Es ** 2 * out
    dS = prm.A * (2 * Es * out + Es ** 2 * dout)
    S = np.where(E > 1.0e3, S, 0.0)
    dS = np.where(E > 1.0e3, dS, 0.0)
    return S, dS


# ---------------------------------------------------------------------------
# Hurkx trap-assisted tunneling (field-enhanced SRH)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class HurkxTATParams:
    m_tunnel: float = 0.25     # tunneling mass in units of m0
    Et_eV: float | None = None  # trap energy measured from the nearest band; None -> Eg/2
    Eg_eV: float = 1.12
    n_quad: int = 48
    label: str = "hurkx_tat"


def hurkx_gamma(E: np.ndarray, prm: HurkxTATParams, T: float = 300.0) -> tuple[np.ndarray, np.ndarray]:
    """Hurkx field-enhancement factor Gamma and dGamma/dE.

    Gamma = (dEt/kT) int_0^1 exp[(dEt/kT) u - K u^(3/2)] du,
    K = 4 sqrt(2 m_t) (dEt)^(3/2) / (3 q hbar E).
    Gamma -> 0 as E -> 0, so (1+Gamma) R_SRH reduces to SRH.
    """
    E = np.asarray(E, dtype=float)
    kT = K_B_EV * T
    dEt = prm.Et_eV if prm.Et_eV is not None else 0.5 * prm.Eg_eV
    a = dEt / kT
    # K * E = 4 sqrt(2 m) dEt^1.5 / (3 q hbar)  (SI, E in V/m)
    KE = 4.0 * math.sqrt(2.0 * prm.m_tunnel * M0) * (dEt * Q_E) ** 1.5 / (3.0 * Q_E * HBAR_JS) / 100.0
    xg, wg = np.polynomial.legendre.leggauss(prm.n_quad)
    u = 0.5 * (xg + 1.0)
    w = 0.5 * wg
    Es = np.maximum(E, 1.0)
    expo = a * u[None, :] - (KE / Es)[:, None] * u[None, :] ** 1.5
    integ = np.exp(expo)
    G = a * integ @ w
    dG = a * (integ * (KE / Es ** 2)[:, None] * u[None, :] ** 1.5) @ w
    G = np.where(E > 1.0, G, 0.0)
    dG = np.where(E > 1.0, dG, 0.0)
    return G, dG


# ---------------------------------------------------------------------------
# Fowler-Nordheim and direct oxide tunneling (post-processing)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class FNParams:
    barrier_eV: float = 3.15   # Si/SiO2 conduction-band offset (Lenzlinger & Snow 1969)
    m_ox: float = 0.42         # oxide electron mass / m0 (Lenzlinger & Snow 1969)
    barrier_h_eV: float = 4.7  # valence-band offset for hole tunneling
    m_ox_h: float = 0.42


def fn_constants(barrier_eV: float, m_ratio: float) -> tuple[float, float]:
    """FN prefactor A [A/V^2] and exponent B [V/cm].

    A = q^3 m0 / (8 pi h m_ox Phi),  B = 4 sqrt(2 m_ox) Phi^(3/2) / (3 q hbar).
    """
    m = m_ratio * M0
    phi = barrier_eV * Q_E
    A = Q_E ** 3 * M0 / (8.0 * math.pi * H_JS * m * phi)  # A/V^2; identical numerically for J in A/cm^2 with E in V/cm
    B = 4.0 * math.sqrt(2.0 * m) * phi ** 1.5 / (3.0 * Q_E * HBAR_JS) / 100.0
    return A, B


def fowler_nordheim_current(E_ox: np.ndarray, prm: FNParams = FNParams(), carrier: str = "electron") -> np.ndarray:
    """FN current density [A/cm^2] for oxide field E_ox [V/cm] (triangular barrier)."""
    if carrier == "electron":
        A, B = fn_constants(prm.barrier_eV, prm.m_ox)
    else:
        A, B = fn_constants(prm.barrier_h_eV, prm.m_ox_h)
    E = np.abs(np.asarray(E_ox, dtype=float))
    Es = np.maximum(E, 1.0)
    return A * Es ** 2 * np.exp(-B / Es)


def oxide_tunnel_current(
    E_ox: np.ndarray,
    t_ox_cm: float,
    prm: FNParams = FNParams(),
    carrier: str = "electron",
) -> np.ndarray:
    """FN current with the trapezoidal-barrier (direct tunneling) correction.

    For V_ox = E_ox t_ox < Phi the barrier is trapezoidal and the WKB exponent
    changes from B/E to B [Phi^1.5 - (Phi - V_ox)^1.5] / (Phi^1.5 E) * E...:
    the WKB exponent B/E is replaced by (B/E) [1 - (1 - V_ox/Phi)^1.5]
    for V_ox < Phi, and the
    triangular-barrier FN formula otherwise (Lenzlinger & Snow 1969; direct
    tunneling limit as in Schuegraf & Hu, IEEE TED 41, 761 (1994)).
    """
    if carrier == "electron":
        A, B = fn_constants(prm.barrier_eV, prm.m_ox)
        phi = prm.barrier_eV
    else:
        A, B = fn_constants(prm.barrier_h_eV, prm.m_ox_h)
        phi = prm.barrier_h_eV
    E = np.abs(np.asarray(E_ox, dtype=float))
    Es = np.maximum(E, 1.0)
    Vox = Es * t_ox_cm
    tri = A * Es ** 2 * np.exp(-B / Es)
    frac = np.clip(1.0 - Vox / phi, 0.0, 1.0)
    trap = A * Es ** 2 * np.exp(-(B / Es) * (1.0 - frac ** 1.5))
    return np.where(Vox >= phi, tri, trap)
