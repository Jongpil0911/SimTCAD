"""Electrical activation, junction depth, and sheet resistance extraction.

References
----------
- G. Masetti, M. Severi, and S. Solmi, *IEEE Trans. Electron Devices* 30, 764 (1983)
  (concentration-dependent electron and hole mobility in Silicon at 300 K).
- F. A. Trumbore, *Bell Syst. Tech. J.* 39, 205 (1960); S. Solmi, *Encyclopedia of
  Materials: Science and Technology* (2001) (dopant solid solubility in Silicon).
"""

from __future__ import annotations

import numpy as np

Q_E = 1.602176634e-19  # Elementary charge [C]
KB_EV = 8.617333262e-5


def solid_solubility_cm3(species: str, temperature_c: float) -> float:
    """Approximate electrical solid solubility C_sol(T) [cm^-3] in Silicon.

    Based on Trumbore (1960) and Solmi (2001) Arrhenius fits over 800-1200 C.
    """
    T_K = temperature_c + 273.15
    sp = species.strip().lower()
    if sp in ("b", "boron", "bf2"):
        # ~1.5e20 at 1000 C, ~3e20 at 1100 C
        return float(min(9.25e22 * np.exp(-0.73 / (KB_EV * T_K)), 6.0e20))
    if sp in ("p", "phosphorus", "phos"):
        # ~3.5e20 at 1000 C, ~5e20 at 1100 C
        return float(min(2.45e23 * np.exp(-0.72 / (KB_EV * T_K)), 1.0e21))
    if sp in ("as", "arsenic"):
        # ~2.5e20 at 1000 C, ~3.5e20 at 1100 C
        return float(min(1.30e23 * np.exp(-0.69 / (KB_EV * T_K)), 5.0e20))
    return 1.0e21


def masetti_mobility_cm2_vs(N_tot_cm3: np.ndarray, carrier: str = "electron") -> np.ndarray:
    """Masetti, Severi & Solmi (1983) room-temperature (300 K) Silicon mobility [cm^2/(V*s)]."""
    N = np.maximum(np.asarray(N_tot_cm3, dtype=np.float64), 1.0e12)
    if carrier.strip().lower() in ("electron", "n", "e"):
        # Phosphorus-doped Si parameters (Masetti et al. 1983, Table I)
        mu0 = 68.5
        mu_max = 1414.0
        Cr = 9.20e16
        alpha = 0.711
        mu1 = 56.1
        Cs = 3.41e20
        beta = 1.98
        return mu0 + (mu_max - mu0) / (1.0 + (N / Cr) ** alpha) - mu1 / (1.0 + (Cs / N) ** beta)
    else:
        # Boron-doped Si parameters (Masetti et al. 1983, Table I)
        mu0 = 44.9
        mu_max = 470.5
        Cr = 2.23e17
        alpha = 0.719
        mu1 = 29.0
        Cs = 6.10e20
        beta = 2.00
        pc = 9.23e16
        return mu0 * np.exp(-pc / N) + mu_max / (1.0 + (N / Cr) ** alpha) - mu1 / (1.0 + (Cs / N) ** beta)


def extract_junction_depths(z_um: np.ndarray, net_doping_cm3: np.ndarray) -> list[float]:
    """Return all metallurgical junction depths x_j [um] where net_doping crosses zero."""
    z = np.asarray(z_um, dtype=np.float64)
    c = np.asarray(net_doping_cm3, dtype=np.float64)
    junctions: list[float] = []
    for i in range(c.size - 1):
        c0, c1 = c[i], c[i + 1]
        if c0 == 0.0:
            junctions.append(float(z[i]))
        elif (c0 > 0.0 and c1 < 0.0) or (c0 < 0.0 and c1 > 0.0):
            # Linear interpolation of zero crossing
            frac = abs(c0) / (abs(c0) + abs(c1))
            junctions.append(float(z[i] + frac * (z[i + 1] - z[i])))
    return junctions


def extract_sheet_resistance(
    z_um: np.ndarray,
    net_doping_cm3: np.ndarray,
    total_doping_cm3: np.ndarray | None = None,
    z_max_um: float | None = None,
) -> float:
    """Compute sheet resistance R_s [Ohm/sq] of the top doped layer up to x_j (or z_max_um).

    R_s = 1 / integral_0^{z_end} q * mu(N_tot(z)) * |N_net(z)| dz
    """
    z = np.asarray(z_um, dtype=np.float64)
    net = np.asarray(net_doping_cm3, dtype=np.float64)
    tot = np.abs(net) if total_doping_cm3 is None else np.asarray(total_doping_cm3, dtype=np.float64)

    if z_max_um is None:
        juncs = extract_junction_depths(z, net)
        z_end = juncs[0] if juncs else float(z[-1])
    else:
        z_end = float(z_max_um)

    if z_end <= z[0]:
        return float("inf")

    mask = z <= z_end
    z_sub = z[mask]
    net_sub = net[mask]
    tot_sub = tot[mask]
    if z_sub.size < 2 or z_sub[-1] < z_end:
        # Append exact endpoint at z_end
        z_sub = np.append(z_sub, z_end)
        net_sub = np.append(net_sub, float(np.interp(z_end, z, net)))
        tot_sub = np.append(tot_sub, float(np.interp(z_end, z, tot)))

    # Majority carrier type determined by sign of net doping at surface
    carrier = "electron" if net_sub[0] >= 0.0 else "hole"
    mu = masetti_mobility_cm2_vs(tot_sub, carrier=carrier)
    sigma = Q_E * mu * np.abs(net_sub)  # [S/cm]
    conductance_sq = float(np.trapezoid(sigma, z_sub * 1e-4))  # [S]
    if conductance_sq <= 0.0:
        return float("inf")
    return 1.0 / conductance_sq
