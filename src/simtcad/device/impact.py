"""Impact-ionization (avalanche) coefficients and generation terms.

Clean-room implementation from the original papers:

* A. G. Chynoweth, "Ionization rates for electrons and holes in silicon",
  Phys. Rev. 109, 1537 (1958): alpha = a exp(-b/E).
* R. Van Overstraeten and H. De Man, Solid-State Electron. 13, 583 (1970):
  Chynoweth form with separate low/high-field hole parameters and the
  optical-phonon temperature factor gamma.
* Y. Okuto and C. R. Crowell, Solid-State Electron. 18, 161 (1975):
  alpha = a [1 + c (T-300)] E exp{ -[b (1 + d (T-300)) / E]^2 }.
* L. Cao et al., IEEE Trans. Electron Devices 68, 1228 (2021): GaN electron
  and hole coefficients (Chynoweth form, linear temperature dependence of a, b).

Units: electric field E in V/cm, coefficients alpha in 1/cm, T in K.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import numpy as np

K_B_EV: float = 8.617333262e-5  # Boltzmann constant [eV/K]


@dataclass(frozen=True)
class ChynowethParams:
    """alpha = gamma * a * exp(-gamma * b / E), with optional field ranges.

    ``ranges`` is a tuple of (E_low, E_high, a, b); the last range whose E_low
    is below E is used (Van Overstraeten-de Man holes switch at 4e5 V/cm).
    ``hw_opt_eV`` > 0 enables the Crowell-Sze phonon temperature factor.
    """

    a: float
    b: float
    ranges: tuple[tuple[float, float, float, float], ...] = ()
    hw_opt_eV: float = 0.0
    # linear temperature dependence a(T) = a (1 + c (T - T0)), b(T) = b (1 + d (T - T0))
    c_T: float = 0.0
    d_T: float = 0.0
    T0: float = 300.0


@dataclass(frozen=True)
class OkutoCrowellParams:
    """alpha = a (1 + c (T-T0)) E^gamma exp{ -[b (1 + d (T-T0)) / E]^delta }."""

    a: float
    b: float
    c: float = 0.0
    d: float = 0.0
    gamma: float = 1.0
    delta: float = 2.0
    T0: float = 300.0


# --- Silicon parameter sets -------------------------------------------------
# Van Overstraeten & de Man (1970), abstract (p. 583), checked against the paper:
# electrons 7.03e5 / 1.231e6 over 1.75e5..6e5 V/cm; holes 1.582e6 / 2.036e6 for
# 1.75e5..4e5 and 6.71e5 / 1.693e6 for 4e5..6e5 V/cm.  Outside the fitted window the
# nearest range is extrapolated (low-field side: VO electrons exceed Okuto-Crowell).
SI_VO_ELECTRON = ChynowethParams(a=7.03e5, b=1.231e6, hw_opt_eV=0.063)
SI_VO_HOLE = ChynowethParams(
    a=1.582e6,
    b=2.036e6,
    ranges=((0.0, 4.0e5, 1.582e6, 2.036e6), (4.0e5, np.inf, 6.71e5, 1.693e6)),
    hw_opt_eV=0.063,
)
# Plain Chynoweth form for Si: same 300 K coefficients as Van Overstraeten-de Man,
# without the phonon temperature factor.
SI_CHYN_ELECTRON = ChynowethParams(a=7.03e5, b=1.231e6)
SI_CHYN_HOLE = ChynowethParams(
    a=1.582e6,
    b=2.036e6,
    ranges=((0.0, 4.0e5, 1.582e6, 2.036e6), (4.0e5, np.inf, 6.71e5, 1.693e6)),
)
# Okuto & Crowell (1975), Si, 300 K: alpha = a E exp[-(b/E)^2].  Values as commonly
# tabulated from that work (e.g. J. Phys. Conf. Ser. 1391, 012017 (2019), Table 1;
# that table prints c_n = 3.05e-5, possibly a misprint; c_n = 3.05e-4 is used here).
# Temperature coefficients do not enter the 300 K validation.
SI_OC_ELECTRON = OkutoCrowellParams(a=0.426, b=4.81e5, c=3.05e-4, d=6.86e-4)
SI_OC_HOLE = OkutoCrowellParams(a=0.243, b=6.53e5, c=5.35e-4, d=5.67e-4)

# --- GaN parameter sets -----------------------------------------------------
# Cao et al., IEEE TED 68, 1228 (2021), Eqs. (3) and (6), T0 = 298 K.
GAN_CAO_ELECTRON = ChynowethParams(a=2.77e8, b=3.20e7, c_T=3.09e-3, d_T=5.03e-4, T0=298.0)
GAN_CAO_HOLE = ChynowethParams(a=8.53e6, b=1.48e7, c_T=3.23e-3, d_T=7.02e-4, T0=298.0)
# Ji, Ercan & Chowdhury, Appl. Phys. Lett. 115, 073503 (2019): room-temperature Chynoweth fits.
# electrons alpha = 2.11e9 exp(-3.689e7/E); holes beta = 4.39e6 exp(-1.80e7/E).
GAN_JI_ELECTRON = ChynowethParams(a=2.11e9, b=3.689e7)
GAN_JI_HOLE = ChynowethParams(a=4.39e6, b=1.80e7)
# Ozbek & Baliga (2011) / Shi et al., Micromachines 13(5), 702 (2022) GaN Chynoweth model:
# alpha_0 = 2.9e8 cm^-1, E_c = 3.4e7 V/cm.
GAN_OZBEK_ELECTRON = ChynowethParams(a=2.9e8, b=3.4e7)
GAN_OZBEK_HOLE = ChynowethParams(a=2.9e8, b=3.4e7)


# --- 4H-SiC parameter sets --------------------------------------------------
# T. Hatakeyama et al., "Impact ionization coefficients of 4H silicon carbide",
# Appl. Phys. Lett. 85, 1380 (2004): Chynoweth form, parallel (|| c) and
# perpendicular to the c-axis.  Values as tabulated in Burin et al.,
# "TCAD Parameters for 4H-SiC: A Review", arXiv:2410.06798, Table XIII.
SIC_HATAKEYAMA_ELECTRON = ChynowethParams(a=1.76e8, b=3.3e7)
SIC_HATAKEYAMA_HOLE = ChynowethParams(a=3.41e8, b=2.5e7)
SIC_HATAKEYAMA_ELECTRON_PERP = ChynowethParams(a=2.1e7, b=1.7e7)
SIC_HATAKEYAMA_HOLE_PERP = ChynowethParams(a=2.96e7, b=1.6e7)
# Niwa, Suda & Kimoto, Appl. Phys. Express (2015), as used by T. Kimoto,
# Jpn. J. Appl. Phys. 58, 018002 (2019), Eqs. (2)-(3) (CC-BY):
#   alpha = 1.43e5 exp[-(4.93e6/E)^2.37],  beta = 3.12e6 exp[-(1.18e7/E)^1.02]
SIC_NIWA_ELECTRON = OkutoCrowellParams(a=1.43e5, b=4.93e6, gamma=0.0, delta=2.37)
SIC_NIWA_HOLE = OkutoCrowellParams(a=3.12e6, b=1.18e7, gamma=0.0, delta=1.02)


def _phonon_gamma(hw_eV: float, T: float, T0: float = 300.0) -> float:
    """Crowell-Sze (1966) temperature factor tanh(hw/2kT0) / tanh(hw/2kT)."""
    if hw_eV <= 0.0:
        return 1.0
    return float(np.tanh(hw_eV / (2.0 * K_B_EV * T0)) / np.tanh(hw_eV / (2.0 * K_B_EV * T)))


def chynoweth(
    E: np.ndarray, prm: ChynowethParams, T: float = 300.0
) -> tuple[np.ndarray, np.ndarray]:
    """Return (alpha, d alpha / dE) for the Chynoweth-type law."""
    Ea = np.abs(np.asarray(E, dtype=np.float64))
    a = np.full_like(Ea, prm.a)
    b = np.full_like(Ea, prm.b)
    if prm.ranges:
        for lo, _hi, ai, bi in prm.ranges:
            m = Ea >= lo
            a[m] = ai
            b[m] = bi
    ft_a = 1.0 + prm.c_T * (T - prm.T0)
    ft_b = 1.0 + prm.d_T * (T - prm.T0)
    g = _phonon_gamma(prm.hw_opt_eV, T)
    a = a * ft_a * g
    b = b * ft_b * g
    safe = Ea > 1.0e3
    Es = np.where(safe, Ea, 1.0)
    alpha = np.where(safe, a * np.exp(-b / Es), 0.0)
    dalpha = np.where(safe, alpha * b / (Es * Es), 0.0)
    return alpha, dalpha


def okuto_crowell(
    E: np.ndarray, prm: OkutoCrowellParams, T: float = 300.0
) -> tuple[np.ndarray, np.ndarray]:
    """Return (alpha, d alpha / dE) for the Okuto-Crowell law."""
    Ea = np.abs(np.asarray(E, dtype=np.float64))
    A = prm.a * (1.0 + prm.c * (T - prm.T0))
    B = prm.b * (1.0 + prm.d * (T - prm.T0))
    safe = Ea > 1.0e3
    Es = np.where(safe, Ea, 1.0)
    expo = np.exp(-((B / Es) ** prm.delta))
    alpha = np.where(safe, A * Es**prm.gamma * expo, 0.0)
    # d/dE [E^g exp(-(B/E)^d)] = alpha * (g/E + d B^d / E^(d+1))
    dalpha = np.where(
        safe, alpha * (prm.gamma / Es + prm.delta * B**prm.delta / Es ** (prm.delta + 1.0)), 0.0
    )
    return alpha, dalpha


@dataclass
class ImpactIonizationModel:
    """Electron/hole ionization-coefficient model.

    name: "van_overstraeten" | "okuto_crowell" | "chynoweth"
    material: "Si" | "GaN"
    driving_force: "electric_field" (edge field along the current direction) or
        "grad_quasi_fermi" (|grad phi_n| for electrons, |grad phi_p| for holes).
    """

    name: str = "van_overstraeten"
    material: str = "Si"
    T: float = 300.0
    driving_force: str = "grad_quasi_fermi"
    scale: float = 1.0      # continuation factor in [0, 1] on the generation term
    electron: object = None
    hole: object = None
    label: str = field(default="", compare=False)

    def __post_init__(self) -> None:
        name = self.name.lower().replace("-", "_")
        mat = self.material.lower()
        if mat in ("sic", "4h-sic", "4hsic"):
            if name in ("hatakeyama_perp", "hatakeyama_perpendicular"):
                self.electron = self.electron or SIC_HATAKEYAMA_ELECTRON_PERP
                self.hole = self.hole or SIC_HATAKEYAMA_HOLE_PERP
                self.label = self.label or "4H-SiC (Hatakeyama et al. 2004, perp. c)"
            elif name in ("niwa", "niwa2015", "kimoto", "kimoto2019"):
                self.electron = self.electron or SIC_NIWA_ELECTRON
                self.hole = self.hole or SIC_NIWA_HOLE
                self.label = self.label or "4H-SiC (Niwa et al. 2015 / Kimoto 2019)"
            else:
                self.electron = self.electron or SIC_HATAKEYAMA_ELECTRON
                self.hole = self.hole or SIC_HATAKEYAMA_HOLE
                self.label = self.label or "4H-SiC (Hatakeyama et al. 2004, || c)"
            return
        if mat in ("gan", "aln", "algan"):
            if name in ("ji", "ji2019", "ji_2019"):
                self.electron = self.electron or GAN_JI_ELECTRON
                self.hole = self.hole or GAN_JI_HOLE
                self.label = self.label or "GaN (Ji et al. 2019)"
            elif name in ("ozbek", "ozbek2011", "baliga", "shi2022"):
                self.electron = self.electron or GAN_OZBEK_ELECTRON
                self.hole = self.hole or GAN_OZBEK_HOLE
                self.label = self.label or "GaN (Ozbek & Baliga 2011)"
            else:
                self.electron = self.electron or GAN_CAO_ELECTRON
                self.hole = self.hole or GAN_CAO_HOLE
                self.label = self.label or "GaN (Cao et al. 2021)"
            return
        if name in ("van_overstraeten", "vanoverstraeten", "overstraeten"):
            self.electron = self.electron or SI_VO_ELECTRON
            self.hole = self.hole or SI_VO_HOLE
        elif name in ("okuto_crowell", "okutocrowell", "okuto"):
            self.electron = self.electron or SI_OC_ELECTRON
            self.hole = self.hole or SI_OC_HOLE
        elif name == "chynoweth":
            self.electron = self.electron or SI_CHYN_ELECTRON
            self.hole = self.hole or SI_CHYN_HOLE
        else:
            raise ValueError(f"Unknown impact-ionization model {self.name!r}")
        self.label = self.label or f"Si ({self.name})"

    def coefficients(
        self, E_n: np.ndarray, E_p: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return alpha_n, alpha_p, d alpha_n/dE_n, d alpha_p/dE_p."""
        if E_p is None:
            E_p = E_n
        def one(E, prm):
            if isinstance(prm, OkutoCrowellParams):
                return okuto_crowell(E, prm, self.T)
            return chynoweth(E, prm, self.T)

        an, dan = one(E_n, self.electron)
        ap, dap = one(E_p, self.hole)
        return an, ap, dan, dap

    def with_scale(self, s: float) -> "ImpactIonizationModel":
        return replace(self, scale=float(s))


def model_from_name(
    name: str, material: str = "Si", T: float = 300.0, driving_force: str = "grad_quasi_fermi"
) -> ImpactIonizationModel:
    return ImpactIonizationModel(name=name, material=material, T=T, driving_force=driving_force)
