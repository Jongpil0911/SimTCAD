"""4H-SiC material parameters, incomplete ionization, anisotropy, and unipolar limits.

Clean-room parameter set assembled from original papers and open-access reviews:
  - Burin et al., "TCAD Parameters for 4H-SiC: A Review" (arXiv:2410.06798v8).
  - T. Kimoto, Jpn. J. Appl. Phys. 58, 018002 (2019) (CC-BY open access).
Units: CGS-cm-V-s.

Sources (see docs/refs/sic.bib):
  - Band gap 3.26 eV at 300 K: Choyke (1964) exciton gap 3.265 eV.
  - Static permittivity: Patrick & Choyke; review mean eps_s = 9.96, eps_par ~ 10.03,
    eps_perp ~ 9.7.
  - DOS: Nc = 2 Mc (2 pi m_de kT / h^2)^3/2 with Mc = 3 and single-valley
    m_de ~ 0.37 m0 (Son 1995, Persson 1997); Nv from m_dh ~ 1.0 m0.
  - Nitrogen donors: hexagonal 61 meV (g=2), cubic 126 meV (g=6) (Kimoto 2019);
    Pearson-Bardeen doping dependence alpha_N = 1.9e-8 eV*cm (Burin 2024 Table XXV).
  - Aluminium acceptor: 200 meV (g=4), alpha_Al = 3.0e-8 eV*cm (Burin 2024 Table XXIV).
  - Mobility: Roschke & Schwierz, IEEE TED 48, 1442 (2001) electrons (perp. c);
    Kimoto 2019 Eq. (4) electrons (|| c); Schaffer et al. (1994) holes.
  - SRH lifetime: lightly doped n-type epilayers ~1 us (review Table XV).
"""

from __future__ import annotations

from dataclasses import replace
import math

import numpy as np

from simtcad.constants import EPS_0, K_B, Q_E
from simtcad.materials import Material, dos_from_mass

SIC_EG_300K: float = 3.26
SIC_EPS_REL: float = 9.7
SIC_EPS_PAR: float = 10.03
SIC_CHI: float = 3.24
SIC_M_DE: float = 0.37      # single-valley electron DOS mass
SIC_MC: int = 3             # conduction-band minima in 4H-SiC
SIC_M_DH: float = 1.0       # hole DOS mass

# Nitrogen donor levels [eV] and site degeneracies (review: g_hex = 2, g_cub = 6)
N_DONOR_HEX_EV: float = 0.061
N_DONOR_CUB_EV: float = 0.126
N_DONOR_HEX_G: float = 2.0
N_DONOR_CUB_G: float = 6.0
AL_ACCEPTOR_EV: float = 0.20

# Pearson-Bardeen doping-dependent ionization energy coefficients [eV * cm]
# dE(N) = max(0, dE0 - alpha * N^(1/3)) (Burin 2024 Tables XXIV & XXV)
N_PEARSON_ALPHA_EV_CM: float = 1.9e-8
AL_PEARSON_ALPHA_EV_CM: float = 3.0e-8

# Roschke & Schwierz (2001) electron Caughey-Thomas parameters (perpendicular to c)
RS_MU_N_MIN, RS_MU_N_MAX, RS_NREF_N, RS_ALPHA_N = 40.0, 950.0, 2.0e17, 0.76
# Schaffer et al. (1994) hole parameters
SCH_MU_P_MIN, SCH_MU_P_MAX, SCH_NREF_P, SCH_ALPHA_P = 15.9, 124.0, 1.76e19, 0.34
# mobility anisotropy mu_par / mu_perp ~ 1.16 (Kimoto 2019, Hall)
SIC_MOBILITY_ANISOTROPY: float = 1.16

# Richardson constant for 4H-SiC electrons [A / (cm^2 K^2)] (Vivona 2025 / Roccaforte)
SIC_RICHARDSON_A_STAR: float = 146.0


def sic_bandgap(T: float = 300.0) -> float:
    """4H-SiC band gap [eV]; anchored at 3.26 eV (300 K), linear -3.3e-4 eV/K (Choyke)."""
    return SIC_EG_300K - 3.3e-4 * (T - 300.0)


def sic4h_material(T: float = 300.0, donor_level: str = "effective") -> Material:
    """4H-SiC material.

    donor_level: "effective" (single level 0.065 eV, ~ the low-doping average of the
    two nitrogen sites), "hex" (0.061 eV) or "cubic" (0.126 eV).  The exact two-site
    neutrality is provided by nitrogen_ionized_fraction.
    """
    Eg = sic_bandgap(T)
    Nc = SIC_MC * dos_from_mass(SIC_M_DE, T)
    Nv = dos_from_mass(SIC_M_DH, T)
    vt = K_B * T / Q_E
    ni = math.sqrt(Nc * Nv) * math.exp(-Eg / (2.0 * vt))
    ed = {"effective": 0.065, "hex": N_DONOR_HEX_EV, "cubic": N_DONOR_CUB_EV}[donor_level]
    return Material(
        name="4H-SiC",
        is_semiconductor=True,
        T=T,
        eps_rel=SIC_EPS_REL,
        Eg=Eg,
        chi=SIC_CHI,
        m_e=SIC_M_DE * SIC_MC ** (2.0 / 3.0),
        m_h=SIC_M_DH,
        Nc=Nc,
        Nv=Nv,
        ni=ni,
        mu_n0=900.0,
        mu_p0=115.0,
        mu_n_min=RS_MU_N_MIN,
        mu_n_max=RS_MU_N_MAX,
        Nref_n=RS_NREF_N,
        alpha_n=RS_ALPHA_N,
        mu_p_min=SCH_MU_P_MIN,
        mu_p_max=SCH_MU_P_MAX,
        Nref_p=SCH_NREF_P,
        alpha_p=SCH_ALPHA_P,
        vsat_n=2.0e7,
        vsat_p=2.0e7,
        beta_n=2.0,
        beta_p=1.0,
        tau_n=1.0e-6,
        tau_p=1.0e-6,
        C_n=5.0e-31,
        C_p=2.0e-31,
        E_D=ed,
        g_D=2.0,
        E_A=AL_ACCEPTOR_EV,
        g_A=4.0,
    )


def sic4h_parallel(T: float = 300.0) -> Material:
    """4H-SiC with c-axis (parallel) permittivity and mobility (anisotropy option)."""
    m = sic4h_material(T)
    return replace(
        m,
        name="4H-SiC",
        eps_rel=SIC_EPS_PAR,
        mu_n_min=m.mu_n_min * SIC_MOBILITY_ANISOTROPY,
        mu_n_max=m.mu_n_max * SIC_MOBILITY_ANISOTROPY,
        mu_n0=m.mu_n0 * SIC_MOBILITY_ANISOTROPY,
    )


def caughey_thomas_sic(
    N: np.ndarray, carrier: str = "n", T: float = 300.0, direction: str = "perp"
) -> np.ndarray:
    """Low-field mobility [cm^2/Vs] vs total doping N [cm^-3] (Roschke-Schwierz / Schaffer).

    direction: "perp" (basal plane, default) or "par" (along c-axis <0001>, +16% for electrons).
    """
    N = np.asarray(N, dtype=np.float64)
    if carrier == "n":
        lo, hi, nr, al = RS_MU_N_MIN, RS_MU_N_MAX, RS_NREF_N, RS_ALPHA_N
        g_lo, g_hi = -0.5, -2.4
    else:
        lo, hi, nr, al = SCH_MU_P_MIN, SCH_MU_P_MAX, SCH_NREF_P, SCH_ALPHA_P
        g_lo, g_hi = 0.0, 0.0
    tr = T / 300.0
    lo, hi = lo * tr**g_lo, hi * tr**g_hi
    mu = lo + (hi - lo) / (1.0 + (N / nr) ** al)
    if carrier == "n" and direction in ("par", "parallel", "c"):
        mu = mu * SIC_MOBILITY_ANISOTROPY
    return mu


def kimoto_mobility_parallel(Nd: np.ndarray | float, T: float = 300.0) -> np.ndarray:
    """4H-SiC electron mobility along <0001> [cm^2/Vs], Kimoto (2019) JJAP 58, 018002 Eq. (4).

        mu_par(Nd) = 1180 / (1 + (Nd / 1.8e17)^0.6) * (T / 300)^(-2.4)
    """
    N = np.asarray(Nd, dtype=np.float64)
    return 1180.0 * (T / 300.0) ** (-2.4) / (1.0 + (N / 1.8e17) ** 0.6)


def nitrogen_ionization_energies(Nd: float, doping_dependent: bool = True) -> tuple[float, float]:
    """Hexagonal and cubic N donor ionization energies [eV] (Pearson-Bardeen screening)."""
    if not doping_dependent or Nd <= 0.0:
        return N_DONOR_HEX_EV, N_DONOR_CUB_EV
    shift = N_PEARSON_ALPHA_EV_CM * (Nd ** (1.0 / 3.0))
    return max(0.0, N_DONOR_HEX_EV - shift), max(0.0, N_DONOR_CUB_EV - shift)


def aluminium_ionization_energy(Na: float, doping_dependent: bool = True) -> float:
    """Al acceptor ionization energy [eV] (Pearson-Bardeen screening)."""
    if not doping_dependent or Na <= 0.0:
        return AL_ACCEPTOR_EV
    return max(0.0, AL_ACCEPTOR_EV - AL_PEARSON_ALPHA_EV_CM * (Na ** (1.0 / 3.0)))


def nitrogen_ionized_fraction(
    Nd: float, Na_comp: float = 0.0, T: float = 300.0, mat: Material | None = None,
    two_site: bool = True, doping_dependent: bool = False,
) -> tuple[float, float]:
    """Neutral n-type 4H-SiC: return (n, ionized donor fraction Nd+/Nd).

    Two-site nitrogen (half hexagonal, half cubic) charge neutrality, Boltzmann:
        n + Na = Nd/2 / (1 + g_h n/Nc exp(Eh/kT)) + Nd/2 / (1 + g_c n/Nc exp(Ec/kT))
    Single effective level otherwise (E_D of mat).
    When doping_dependent=True, applies Pearson-Bardeen screening to Eh, Ec, or E_D.
    """
    from scipy.optimize import brentq

    m = mat or sic4h_material(T)
    vt = K_B * T / Q_E
    Nc = m.Nc
    Eh, Ec = nitrogen_ionization_energies(Nd, doping_dependent=doping_dependent)
    Ed_eff = max(0.0, m.E_D - N_PEARSON_ALPHA_EV_CM * (Nd ** (1.0 / 3.0))) if doping_dependent else m.E_D

    def ionized(n: float) -> float:
        if two_site:
            fh = 1.0 / (1.0 + N_DONOR_HEX_G * n / Nc * math.exp(Eh / vt))
            fc = 1.0 / (1.0 + N_DONOR_CUB_G * n / Nc * math.exp(Ec / vt))
            return 0.5 * Nd * (fh + fc)
        return Nd / (1.0 + m.g_D * n / Nc * math.exp(Ed_eff / vt))

    ni2 = m.ni * m.ni
    f = lambda n: n - ni2 / n - ionized(n) + Na_comp
    n = float(brentq(f, 1e-30 * max(Nd, 1.0) + 1e-40, max(Nd, 1.0) * 1.0001 + 1.0, xtol=1e-300, rtol=1e-14))
    return n, ionized(n) / Nd


def aluminium_ionized_fraction(
    Na: float, Nd_comp: float = 0.0, T: float = 300.0,
    mat: Material | None = None, doping_dependent: bool = False,
) -> tuple[float, float]:
    """Neutral p-type 4H-SiC with Al acceptors: return (p, Na-/Na)."""
    from scipy.optimize import brentq

    m = mat or sic4h_material(T)
    vt = K_B * T / Q_E
    Ea = aluminium_ionization_energy(Na, doping_dependent=doping_dependent) if doping_dependent else m.E_A
    ion = lambda p: Na / (1.0 + m.g_A * p / m.Nv * math.exp(Ea / vt))
    ni2 = m.ni * m.ni
    p = float(brentq(lambda p: p - ni2 / p - ion(p) + Nd_comp, 1e-60, max(Na, 1.0) * 1.0001 + 1.0,
                     xtol=1e-300, rtol=1e-14))
    return p, ion(p) / Na


def schottky_barrier_lowering_ev(E_surf_V_cm: float | np.ndarray, eps_rel: float = SIC_EPS_REL) -> np.ndarray | float:
    """Image-force (Schottky) barrier lowering dPhi_B = sqrt(q E / (4 pi eps_s)) [eV]."""
    eps = eps_rel * EPS_0
    E = np.maximum(np.abs(np.asarray(E_surf_V_cm, dtype=np.float64)), 0.0)
    dphi = np.sqrt(Q_E * E / (4.0 * math.pi * eps))
    return float(dphi) if np.ndim(E_surf_V_cm) == 0 else dphi


def kimoto_sic_limit_ron_sp(bv_v: float | np.ndarray) -> float | np.ndarray:
    """Updated 4H-SiC{0001} unipolar limit (optimal PT) [Ohm*cm^2], Kimoto (2019) Eq. (5).

        Ron_sp = 2.95e-11 * VB^2.28  [Ohm*cm^2]
    """
    vb = np.asarray(bv_v, dtype=np.float64)
    val = 2.95e-11 * (vb ** 2.28)
    return float(val) if np.ndim(bv_v) == 0 else val


def baliga_sic_ron_sp(
    bv_v: float | np.ndarray,
    ec_V_cm: float = 2.5e6,
    mu_cm2_Vs: float = 1000.0,
    eps_rel: float = SIC_EPS_PAR,
) -> float | np.ndarray:
    """Classic Baliga 1D NPT unipolar limit [Ohm*cm^2]: Ron_sp = 4 VB^2 / (eps * mu * Ec^3)."""
    vb = np.asarray(bv_v, dtype=np.float64)
    val = 4.0 * (vb ** 2) / (eps_rel * EPS_0 * mu_cm2_Vs * (ec_V_cm ** 3))
    return float(val) if np.ndim(bv_v) == 0 else val
