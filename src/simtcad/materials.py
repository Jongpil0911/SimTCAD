"""Semiconductor and insulator material database including wurtzite GaN/AlN/Al_xGa_{1-x}N.

Units: CGS-cm-V-s (cm, V, C, s, K, eV, cm^-3, cm^2/(V*s)).

Primary literature references:
  - Band parameters & bowing:
      I. Vurgaftman and J. R. Meyer, "Band parameters for nitrogen-containing semiconductors,"
      J. Appl. Phys. 94, 3675-3696 (2003).
  - Spontaneous & piezoelectric polarization, 2DEG charge-control model:
      O. Ambacher et al., "Two-dimensional electron gases induced by spontaneous and piezoelectric
      polarization charges in N- and Ga-face AlGaN/GaN heterostructures,"
      J. Appl. Phys. 85, 3222-3233 (1999); J. Appl. Phys. 87, 334-344 (2000).
  - GaN low-field and high-field electron mobility:
      M. Farahmand et al., "Monte Carlo simulation of electron transport in the III-nitride
      wurtzite phase materials system: binaries and ternaries,"
      IEEE Trans. Electron Devices 48, 535-542 (2001).
      J. D. Albrecht et al., "Electron transport characteristics of GaN for high temperature
      device modeling," J. Appl. Phys. 83, 4777-4781 (1998).
  - Surface donor model for AlGaN/GaN 2DEG:
      J. P. Ibbetson et al., "Polarization effects, surface states, and the source of electrons
      in AlGaN/GaN heterostructure field effect transistors,"
      Appl. Phys. Lett. 77, 250-252 (2000).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re

from simtcad.constants import EPS_0, K_B, Q_E, MaterialParams

H_PLANCK: float = 6.62607015e-34   # Planck constant [J*s]
M_0: float = 9.1093837015e-31      # Free electron mass [kg]


def dos_from_mass(m_eff: float, T: float = 300.0) -> float:
    """Effective 3D density of states N_c or N_v [cm^-3] from effective mass ratio m*/m_0."""
    # 2 * (2 * pi * m* * k_B * T / h^2)^(3/2) converted from m^-3 to cm^-3 (1e-6)
    return float(2.0 * ((2.0 * math.pi * m_eff * M_0 * K_B * T) / (H_PLANCK ** 2)) ** 1.5 * 1.0e-6)


@dataclass(frozen=True)
class Material:
    """Per-region semiconductor or insulator physical parameters at temperature T."""

    name: str
    is_semiconductor: bool = True
    T: float = 300.0
    eps_rel: float = 11.7
    Eg: float = 1.12            # Bandgap [eV]
    chi: float = 4.05           # Electron affinity [eV]
    m_e: float = 1.08           # Electron DOS effective mass ratio
    m_h: float = 0.81           # Hole DOS effective mass ratio
    Nc: float = 2.86e19         # Conduction band effective DOS [cm^-3]
    Nv: float = 3.10e19         # Valence band effective DOS [cm^-3]
    ni: float = 1.0e10          # Intrinsic carrier concentration [cm^-3]

    # Wurtzite [0001] Ga-face polarization (along +y upward growth axis, in C/cm^2)
    P_sp: float = 0.0           # Spontaneous polarization [C/cm^2]
    P_pz: float = 0.0           # Piezoelectric polarization [C/cm^2] (strained on relaxed substrate)
    a0: float = 0.0             # Unstrained in-plane lattice constant [Angstrom]
    e31: float = 0.0            # Piezoelectric constant e_31 [C/m^2]
    e33: float = 0.0            # Piezoelectric constant e_33 [C/m^2]
    C13: float = 0.0            # Elastic stiffness C_13 [GPa]
    C33: float = 0.0            # Elastic stiffness C_33 [GPa]
    al_fraction: float = 0.0    # Al mole fraction x for Al_xGa_{1-x}N

    # Mobility parameters
    mu_n0: float = 1000.0       # Constant / baseline electron mobility [cm^2/(V*s)]
    mu_p0: float = 400.0        # Constant / baseline hole mobility [cm^2/(V*s)]
    mu_2deg: float = 1500.0     # 2DEG channel electron mobility [cm^2/(V*s)]
    mu_n_min: float = 55.24
    mu_n_max: float = 1429.23
    Nref_n: float = 1.072e17
    alpha_n: float = 0.733
    mu_p_min: float = 49.7
    mu_p_max: float = 479.37
    Nref_p: float = 1.606e17
    alpha_p: float = 0.70
    vsat_n: float = 1.07e7      # Electron saturation velocity [cm/s]
    vsat_p: float = 8.37e6      # Hole saturation velocity [cm/s]
    beta_n: float = 1.109
    beta_p: float = 1.213
    # Farahmand (2001) high-field NDM parameters for GaN electrons
    farahmand_Ec: float = 2.2089e5   # Critical field [V/cm]
    farahmand_vsat: float = 1.9064e7 # High-field saturation velocity [cm/s]
    farahmand_a: float = 6.1973
    farahmand_n1: float = 7.2044
    farahmand_n2: float = 0.7857

    # Recombination
    tau_n: float = 1.0e-7       # SRH electron lifetime [s]
    tau_p: float = 1.0e-7       # SRH hole lifetime [s]
    C_n: float = 2.8e-31        # Auger electron coefficient [cm^6/s]
    C_p: float = 9.9e-32        # Auger hole coefficient [cm^6/s]

    # Incomplete ionization parameters (eV from respective band edge)
    E_D: float = 0.0            # Donor activation energy below E_c [eV] (0 => full ionization)
    g_D: float = 2.0            # Donor degeneracy factor
    E_A: float = 0.0            # Acceptor activation energy above E_v [eV] (0 => full ionization)
    g_A: float = 4.0            # Acceptor degeneracy factor

    @property
    def V_T(self) -> float:
        return K_B * self.T / Q_E

    @property
    def eps(self) -> float:
        """Permittivity [F/cm]."""
        return self.eps_rel * EPS_0

    @property
    def P_total(self) -> float:
        """Total polarization along +y (Ga-face [0001] growth axis) [C/cm^2]."""
        return self.P_sp + self.P_pz


def silicon_material(T: float = 300.0, params: MaterialParams | None = None) -> Material:
    """Silicon material compatible with legacy MaterialParams."""
    p = params or MaterialParams(T=T)
    vt = p.V_T
    # Keep Nc = Nv = ni * exp(Eg/(2*V_T)) so V_n = V_p = 0 identically for legacy Si decks
    n_dos = p.ni * math.exp(p.Eg / (2.0 * vt))
    return Material(
        name="Silicon",
        is_semiconductor=True,
        T=p.T,
        eps_rel=p.eps_si_rel,
        Eg=p.Eg,
        chi=p.chi_si,
        Nc=n_dos,
        Nv=n_dos,
        ni=p.ni,
        mu_n0=p.mu_n0,
        mu_p0=p.mu_p0,
        mu_n_min=p.mu_n_min,
        mu_n_max=p.mu_n_max,
        Nref_n=p.Nref_n,
        alpha_n=p.alpha_n,
        mu_p_min=p.mu_p_min,
        mu_p_max=p.mu_p_max,
        Nref_p=p.Nref_p,
        alpha_p=p.alpha_p,
        vsat_n=p.vsat_n,
        vsat_p=p.vsat_p,
        beta_n=p.beta_n,
        beta_p=p.beta_p,
        tau_n=p.tau_n,
        tau_p=p.tau_p,
        C_n=p.C_n,
        C_p=p.C_p,
    )


def sio2_material(T: float = 300.0, params: MaterialParams | None = None) -> Material:
    """Silicon dioxide (SiO2) gate/passivation insulator."""
    eps_rel = params.eps_ox_rel if params is not None else 3.9
    return Material(
        name="SiO2",
        is_semiconductor=False,
        T=T,
        eps_rel=eps_rel,
        Eg=9.0,
        chi=0.9,
        Nc=1.0,
        Nv=1.0,
        ni=0.0,
    )


def sin_material(T: float = 300.0) -> Material:
    """Silicon nitride (Si3N4 / SiN) passivation dielectric for GaN HEMTs."""
    return Material(
        name="SiN",
        is_semiconductor=False,
        T=T,
        eps_rel=7.5,
        Eg=5.1,
        chi=2.1,
        Nc=1.0,
        Nv=1.0,
        ni=0.0,
    )


def gan_material(
    T: float = 300.0,
    mu_2deg: float = 1500.0,
    E_D: float = 0.015,
    E_A: float = 0.17,
) -> Material:
    """Wurtzite GaN (Ga-face [0001]) at temperature T.

    Parameters from Vurgaftman & Meyer (JAP 2003), Ambacher et al. (JAP 1999/2000),
    and Farahmand et al. (IEEE TED 2001).
    """
    # Varshni bandgap temperature dependence (Vurgaftman & Meyer 2003): Eg(300 K) ~ 3.42 eV
    Eg_0 = 3.507
    alpha_v = 0.909e-3
    beta_v = 830.0
    Eg = Eg_0 - (alpha_v * T * T) / (T + beta_v)
    # Standard 300 K reference value is 3.42 eV (Varshni above gives 3.434 eV; anchor at 3.42 for 300 K)
    Eg = 3.42 - ((alpha_v * T * T) / (T + beta_v) - (alpha_v * 300.0 * 300.0) / (300.0 + beta_v))

    m_e = 0.20
    m_h = 1.40
    Nc = dos_from_mass(m_e, T)
    Nv = dos_from_mass(m_h, T)
    vt = K_B * T / Q_E
    ni = math.sqrt(Nc * Nv) * math.exp(-Eg / (2.0 * vt))

    return Material(
        name="GaN",
        is_semiconductor=True,
        T=T,
        eps_rel=8.9,
        Eg=Eg,
        chi=4.10,
        m_e=m_e,
        m_h=m_h,
        Nc=Nc,
        Nv=Nv,
        ni=ni,
        # Ambacher et al. (1999/2000): P_sp = -0.029 C/m^2 = -2.9e-6 C/cm^2
        P_sp=-0.029e-4,
        P_pz=0.0,
        a0=3.189,
        e31=-0.49,
        e33=0.73,
        C13=103.0,
        C33=405.0,
        al_fraction=0.0,
        # Farahmand et al. (2001) GaN mobility at 300 K
        mu_n0=1200.0,
        mu_p0=30.0,
        mu_2deg=mu_2deg,
        mu_n_min=295.0,
        mu_n_max=1460.0,
        Nref_n=1.0e17,
        alpha_n=0.66,
        mu_p_min=3.0,
        mu_p_max=170.0,
        Nref_p=3.0e17,
        alpha_p=2.0,
        vsat_n=1.5e7,
        vsat_p=1.0e7,
        beta_n=2.0,
        beta_p=1.5,
        tau_n=1.0e-9,
        tau_p=1.0e-9,
        C_n=1.0e-31,
        C_p=1.0e-31,
        E_D=E_D,   # Si donor in GaN (~15 meV)
        g_D=2.0,
        E_A=E_A,   # Mg acceptor in GaN (~170 meV)
        g_A=4.0,
    )


def aln_material(T: float = 300.0, strained_on: str | None = "GaN") -> Material:
    """Wurtzite AlN (Ga-face [0001]), optionally pseudomorphically strained on relaxed GaN."""
    return algan_material(1.0, T=T, strained_on=strained_on)


def algan_material(
    x: float,
    T: float = 300.0,
    strained_on: str | None = "GaN",
    bowing_eg: float = 0.7,
    dEc_ratio: float = 0.70,
    mu_2deg: float = 1500.0,
) -> Material:
    """Wurtzite Al_xGa_{1-x}N alloy via Vegard's law + bowing (Vurgaftman 2003; Ambacher 1999/2000).

    Args:
        x: Al mole fraction in [0, 1].
        T: Lattice temperature [K].
        strained_on: Substrate for pseudomorphic strain ("GaN" or None for relaxed).
        bowing_eg: Bandgap bowing parameter b [eV] (0.7 eV per Vurgaftman & Meyer 2003;
            Ambacher 2000 used 1.0 eV).
        dEc_ratio: Conduction-band offset fraction Delta E_c / Delta E_g (typically 0.70).
        mu_2deg: 2DEG mobility passed through if x == 0.
    """
    x = float(x)
    if not (0.0 <= x <= 1.0):
        raise ValueError(f"Al fraction x must be in [0, 1], got {x}")
    if x == 0.0:
        return gan_material(T=T, mu_2deg=mu_2deg)

    gan = gan_material(T=T, mu_2deg=mu_2deg)

    # AlN 300 K parameters (Vurgaftman & Meyer 2003; Ambacher et al. 1999/2000)
    Eg_aln = 6.13
    eps_aln = 8.5
    m_e_aln = 0.32
    m_h_aln = 3.53
    P_sp_aln = -0.081e-4  # [C/cm^2]
    a0_aln = 3.112        # [Angstrom]
    e31_aln = -0.60       # [C/m^2]
    e33_aln = 1.46        # [C/m^2]
    C13_aln = 108.0       # [GPa]
    C33_aln = 373.0       # [GPa]

    lerp = lambda g, a: (1.0 - x) * g + x * a

    Eg = lerp(gan.Eg, Eg_aln) - bowing_eg * x * (1.0 - x)
    dEg = Eg - gan.Eg
    chi = gan.chi - dEc_ratio * dEg
    eps_rel = lerp(gan.eps_rel, eps_aln)
    m_e = lerp(gan.m_e, m_e_aln)
    m_h = lerp(gan.m_h, m_h_aln)
    Nc = dos_from_mass(m_e, T)
    Nv = dos_from_mass(m_h, T)
    vt = K_B * T / Q_E
    ni = math.sqrt(Nc * Nv) * math.exp(-Eg / (2.0 * vt))

    a0 = lerp(gan.a0, a0_aln)
    e31 = lerp(gan.e31, e31_aln)
    e33 = lerp(gan.e33, e33_aln)
    C13 = lerp(gan.C13, C13_aln)
    C33 = lerp(gan.C33, C33_aln)
    P_sp = lerp(gan.P_sp, P_sp_aln)

    # Pseudomorphic biaxial strain on relaxed GaN: eps_xx = (a_sub - a0) / a0
    # P_pz [C/m^2] = 2 * ((a_sub - a0) / a0) * (e31 - e33 * C13 / C33), converted to C/cm^2 (* 1e-4)
    if strained_on is not None and strained_on.lower() == "gan":
        strain = (gan.a0 - a0) / a0
        P_pz = 2.0 * strain * (e31 - e33 * (C13 / C33)) * 1.0e-4
    else:
        P_pz = 0.0

    # Alloy-scattering-reduced mobility in AlGaN barrier (Farahmand 2001)
    mu_n_max = lerp(1460.0, 300.0) / (1.0 + 4.0 * x * (1.0 - x))
    mu_n_min = lerp(295.0, 80.0) / (1.0 + 2.0 * x * (1.0 - x))

    name = "AlN" if x == 1.0 else f"Al{x:.2f}Ga{1.0 - x:.2f}N"
    return Material(
        name=name,
        is_semiconductor=True,
        T=T,
        eps_rel=eps_rel,
        Eg=Eg,
        chi=chi,
        m_e=m_e,
        m_h=m_h,
        Nc=Nc,
        Nv=Nv,
        ni=ni,
        P_sp=P_sp,
        P_pz=P_pz,
        a0=a0,
        e31=e31,
        e33=e33,
        C13=C13,
        C33=C33,
        al_fraction=x,
        mu_n0=mu_n_max,
        mu_p0=15.0,
        mu_2deg=mu_2deg,
        mu_n_min=mu_n_min,
        mu_n_max=mu_n_max,
        Nref_n=1.0e17,
        alpha_n=0.66,
        mu_p_min=2.0,
        mu_p_max=30.0,
        Nref_p=3.0e17,
        alpha_p=2.0,
        vsat_n=lerp(1.5e7, 1.2e7),
        vsat_p=0.8e7,
        beta_n=2.0,
        beta_p=1.5,
        tau_n=1.0e-9,
        tau_p=1.0e-9,
        C_n=1.0e-31,
        C_p=1.0e-31,
        E_D=0.015 + 0.05 * x,
        g_D=2.0,
        E_A=0.17 + 0.30 * x,
        g_A=4.0,
    )


def interface_polarization_charge(
    mat_upper: Material,
    mat_lower: Material,
    scale: float = 1.0,
) -> float:
    """Bound polarization sheet charge density sigma_pol [C/cm^2] at a horizontal interface.

    Coordinate convention: +y points upward (substrate -> top surface, Ga-face [0001]).
    Since rho_pol = -div(P) = -dP_y/dy, integrating across the interface from lower (y-) to upper (y+):
        sigma_pol = -(P_upper - P_lower) = P_lower - P_upper.

    For Ga-face AlGaN (upper) on GaN (lower): P_upper < P_lower < 0 => sigma_pol > 0 (+2DEG).
    For Ga-face p-GaN (upper) on AlGaN (lower): P_lower < P_upper < 0 => sigma_pol < 0 (depletes 2DEG).
    """
    return float(scale * (mat_lower.P_total - mat_upper.P_total))


def ambacher_2deg_ns(
    x: float,
    d_barrier_cm: float,
    phi_B_eV: float,
    polarization_scale: float = 1.0,
    E_F_eV: float = 0.0,
    T: float = 300.0,
    bowing_eg: float = 0.7,
) -> float:
    """Analytical Ambacher (1999/2000) 1D charge-control 2DEG sheet density n_s [cm^-2] at Vg=0.

    Formula:
        n_s(x) = sigma_pol(x) / q - (eps(x) / (q^2 * d)) * (q * phi_B + E_F - Delta E_c)

    Note: E_F is the Fermi level above the GaN conduction band edge at the interface [eV].
    In the classical high-density limit with Fermi-Dirac statistics, E_F ~ 0.1-0.2 eV;
    with E_F = 0 it gives the classical flat-channel-bottom bound.
    """
    gan = gan_material(T=T)
    algan = algan_material(x, T=T, strained_on="GaN", bowing_eg=bowing_eg)
    sigma_pol = interface_polarization_charge(algan, gan, scale=polarization_scale)
    dEc = gan.chi - algan.chi  # [eV]
    # eps [F/cm] / (q [C] * d [cm]) * (V [eV]) -> [cm^-2]
    ns = sigma_pol / Q_E - (algan.eps / (Q_E * d_barrier_cm)) * (phi_B_eV + E_F_eV - dEc)
    return float(max(ns, 0.0))


_ALGAN_RE = re.compile(r"^al([0-9]*.?[0-9]+)ga(?:[0-9]*.?[0-9]+)?n$", re.IGNORECASE)


def get_material(
    name: str,
    al_fraction: float | None = None,
    T: float = 300.0,
    strained_on: str | None = "GaN",
) -> Material:
    """Resolve a material name (e.g. 'GaN', 'AlN', 'AlGaN', 'Al0.25Ga0.75N', 'Silicon', 'SiO2', 'SiN')."""
    key = name.strip().lower()
    if key in ("si", "silicon"):
        return silicon_material(T=T)
    if key in ("sio2", "oxide"):
        return sio2_material(T=T)
    if key in ("sin", "si3n4", "nitride"):
        return sin_material(T=T)
    if key in ("sic", "4h-sic", "4hsic", "silicon carbide"):
        from simtcad.materials_sic import sic4h_material
        return sic4h_material(T=T)
    if key in ("gan", "p-gan", "pgan", "n-gan"):
        return gan_material(T=T)
    if key == "aln":
        return aln_material(T=T, strained_on=strained_on)
    if key == "algan":
        x = 0.25 if al_fraction is None else float(al_fraction)
        return algan_material(x, T=T, strained_on=strained_on)
    m = _ALGAN_RE.match(key)
    if m:
        x = float(m.group(1)) if al_fraction is None else float(al_fraction)
        return algan_material(x, T=T, strained_on=strained_on)
    raise ValueError(f"Unknown material name: {name!r}")
