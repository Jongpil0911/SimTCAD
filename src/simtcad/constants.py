"""Physical constants and Silicon / SiO2 material parameters (CGS-cm-V-s units)."""

from __future__ import annotations

from dataclasses import dataclass

# Fundamental constants (cm, V, C, s, K)
Q_E: float = 1.602176634e-19       # Elementary charge [C]
K_B: float = 1.380649e-23          # Boltzmann constant [J/K]
EPS_0: float = 8.8541878128e-14    # Vacuum permittivity [F/cm]


@dataclass(frozen=True)
class MaterialParams:
    """Semiconductor and insulator material parameters at temperature T."""

    T: float = 300.0               # Lattice temperature [K]
    eps_si_rel: float = 11.7       # Relative permittivity of Si
    eps_ox_rel: float = 3.9        # Relative permittivity of SiO2
    ni: float = 1.0e10             # Intrinsic carrier concentration [cm^-3] (300 K)
    Eg: float = 1.12               # Silicon bandgap [eV]
    chi_si: float = 4.05           # Silicon electron affinity [eV]
    # Constant baseline mobilities (used when mobility_model="constant")
    mu_n0: float = 1000.0          # Electron mobility [cm^2/(V*s)]
    mu_p0: float = 400.0           # Hole mobility [cm^2/(V*s)]
    # Caughey-Thomas doping-dependent mobility parameters (Si, 300 K)
    mu_n_min: float = 55.24
    mu_n_max: float = 1429.23
    Nref_n: float = 1.072e17
    alpha_n: float = 0.733
    mu_p_min: float = 49.7
    mu_p_max: float = 479.37
    Nref_p: float = 1.606e17
    alpha_p: float = 0.70
    # Canali high-field velocity saturation parameters (Si, 300 K)
    vsat_n: float = 1.07e7         # [cm/s]
    vsat_p: float = 8.37e6         # [cm/s]
    beta_n: float = 1.109
    beta_p: float = 1.213
    # SRH recombination lifetimes [s]
    tau_n: float = 1.0e-7
    tau_p: float = 1.0e-7
    # Auger recombination coefficients [cm^6/s]
    C_n: float = 2.8e-31
    C_p: float = 9.9e-32

    @property
    def V_T(self) -> float:
        """Thermal voltage k_B * T / q [V]."""
        return K_B * self.T / Q_E

    @property
    def eps_si(self) -> float:
        """Silicon permittivity [F/cm]."""
        return self.eps_si_rel * EPS_0

    @property
    def eps_ox(self) -> float:
        """SiO2 permittivity [F/cm]."""
        return self.eps_ox_rel * EPS_0
