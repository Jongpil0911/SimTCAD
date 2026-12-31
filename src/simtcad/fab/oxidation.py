"""Thermal oxidation physical models: Deal-Grove (1965) + Massoud (1985) thin-oxide correction.

Implements dry and wet O2 thermal SiO2 growth on Si <100> and <111>, silicon consumption
(alpha = 0.44), and 1D moving-boundary coordinate tracking.

References
----------
- B. E. Deal and A. S. Grove, *J. Appl. Phys.* 36, 3770 (1965).
- H. Z. Massoud, J. D. Plummer, and E. A. Irene, *J. Electrochem. Soc.* 132, 2685 (1985).
- J. D. Plummer, M. D. Deal, and P. B. Griffin, *Silicon VLSI Technology*, Prentice Hall (2000), Ch. 6.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

KB_EV = 8.617333262e-5
SI_CONSUMPTION_RATIO = 0.44  # N_SiO2 / N_Si = 2.2e22 / 5.0e22


@dataclass(frozen=True)
class OxidationResult:
    """Output metrics from a 1D thermal oxidation step."""

    oxide_thickness_nm: float
    delta_oxide_nm: float
    si_consumed_nm: float
    B_um2_hr: float
    B_over_A_um_hr: float
    A_um: float
    time_min: float
    ambient: str
    orientation: str
    used_massoud: bool


def deal_grove_coefficients(
    temperature_c: float,
    ambient: str = "dry",
    orientation: str = "100",
    pressure_atm: float = 1.0,
) -> tuple[float, float, float]:
    """Return (B [um^2/hr], B_over_A [um/hr], A [um]) at given T, ambient, orientation.

    Arrhenius parameters from Deal & Grove (1965) and Plummer, Deal & Griffin (2000) Table 6.2.
    """
    T_K = temperature_c + 273.15
    amb = ambient.strip().lower()
    if amb == "wet":
        B = 386.0 * np.exp(-0.78 / (KB_EV * T_K))
        B_over_A = 9.7e7 * np.exp(-2.05 / (KB_EV * T_K))
    elif amb == "dry":
        B = 772.0 * np.exp(-1.23 / (KB_EV * T_K))
        B_over_A = 3.71e6 * np.exp(-2.00 / (KB_EV * T_K))
    else:
        raise ValueError(f"Unsupported oxidation ambient {ambient!r}. Use 'dry' or 'wet'.")

    # Crystal orientation factor on linear rate constant B/A (<111> has 1.68x higher surface bond density)
    ori = orientation.strip().replace("<", "").replace(">", "")
    if ori == "111":
        B_over_A *= 1.68
    elif ori != "100":
        raise ValueError(f"Unsupported Si orientation {orientation!r}. Use '100' or '111'.")

    # Linear pressure scaling (1 atm nominal)
    B *= pressure_atm
    B_over_A *= pressure_atm
    A = B / B_over_A
    return float(B), float(B_over_A), float(A)


def massoud_thin_oxide_rate_um_hr(
    x_ox_um: float,
    temperature_c: float,
    orientation: str = "100",
) -> float:
    """Massoud et al. (1985) thin-oxide enhancement term C2 * exp(-x / L2) [um/hr] for dry O2.

    Parameters (Massoud, Plummer & Irene, J. Electrochem. Soc. 132, 2685, 1985; Plummer 2000):
      <100>: C2_0 = 4.49e6 um/min = 2.694e8 um/hr, Ea2 = 2.35 eV, L2 = 0.007 um (7.0 nm)
      <111>: C2_0 = 6.96e6 um/min = 4.176e8 um/hr, Ea2 = 2.35 eV, L2 = 0.007 um (7.0 nm)
    """
    T_K = temperature_c + 273.15
    ori = orientation.strip().replace("<", "").replace(">", "")
    C2_0_um_hr = (6.96e6 if ori == "111" else 4.49e6) * 60.0
    C2 = C2_0_um_hr * np.exp(-2.35 / (KB_EV * T_K))
    L2_um = 0.007
    return float(C2 * np.exp(-max(x_ox_um, 0.0) / L2_um))


def oxide_growth_rate_um_hr(
    x_ox_um: float,
    temperature_c: float,
    ambient: str = "dry",
    orientation: str = "100",
    use_massoud: bool = True,
    pressure_atm: float = 1.0,
) -> float:
    """Instantaneous oxidation rate dx_ox/dt [um/hr]."""
    B, _, A = deal_grove_coefficients(temperature_c, ambient, orientation, pressure_atm)
    rate = B / (2.0 * max(x_ox_um, 0.0) + A)
    if use_massoud and ambient.strip().lower() == "dry":
        rate += pressure_atm * massoud_thin_oxide_rate_um_hr(x_ox_um, temperature_c, orientation)
    return float(rate)


def grow_oxide_1d(
    initial_oxide_nm: float,
    temperature_c: float,
    time_min: float,
    ambient: str = "dry",
    orientation: str = "100",
    use_massoud: bool = True,
    pressure_atm: float = 1.0,
    n_steps: int = 400,
) -> OxidationResult:
    """Integrate 1D thermal oxidation and return new oxide thickness and Si consumption."""
    if time_min < 0.0:
        raise ValueError(f"Oxidation time must be non-negative, got {time_min} min")
    B, B_over_A, A = deal_grove_coefficients(temperature_c, ambient, orientation, pressure_atm)
    x_i_um = max(float(initial_oxide_nm), 0.0) * 1e-3
    t_hr = time_min / 60.0

    apply_massoud = bool(use_massoud and ambient.strip().lower() == "dry")
    if time_min == 0.0:
        x_new_um = x_i_um
    elif not apply_massoud:
        # Exact closed-form Deal-Grove solution
        tau = (x_i_um * x_i_um + A * x_i_um) / B
        x_new_um = 0.5 * (-A + np.sqrt(A * A + 4.0 * B * (t_hr + tau)))
    else:
        # RK4 integration of Deal-Grove + Massoud ODE
        x = x_i_um
        dt = t_hr / max(int(n_steps), 10)
        for _ in range(max(int(n_steps), 10)):
            k1 = oxide_growth_rate_um_hr(x, temperature_c, ambient, orientation, True, pressure_atm)
            k2 = oxide_growth_rate_um_hr(x + 0.5 * dt * k1, temperature_c, ambient, orientation, True, pressure_atm)
            k3 = oxide_growth_rate_um_hr(x + 0.5 * dt * k2, temperature_c, ambient, orientation, True, pressure_atm)
            k4 = oxide_growth_rate_um_hr(x + dt * k3, temperature_c, ambient, orientation, True, pressure_atm)
            x += (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        x_new_um = x

    x_new_nm = float(x_new_um * 1e3)
    delta_nm = max(0.0, x_new_nm - float(initial_oxide_nm))
    si_consumed_nm = SI_CONSUMPTION_RATIO * delta_nm
    return OxidationResult(
        oxide_thickness_nm=x_new_nm,
        delta_oxide_nm=delta_nm,
        si_consumed_nm=si_consumed_nm,
        B_um2_hr=B,
        B_over_A_um_hr=B_over_A,
        A_um=A,
        time_min=float(time_min),
        ambient=ambient.strip().lower(),
        orientation=orientation,
        used_massoud=apply_massoud,
    )
