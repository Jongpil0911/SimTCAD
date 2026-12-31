"""Ion implantation physical models (Gaussian and Pearson IV, 1D and 2D masked).

Implements published LSS / SIMS-calibrated projected range moments for B, P, As, and BF2
in crystalline/amorphized Silicon, tilt-angle projection, screen-oxide stopping, and
2D lateral Gaussian straggle under rectangular masks.

References
----------
- J. F. Gibbons, W. S. Johnson, and S. W. Mylroie, *Projected Range Statistics:
  Semiconductors and Related Materials*, 2nd ed., Dowden, Hutchinson & Ross (1975).
- W. K. Hofker, *Implantation of Boron in Silicon*, Philips Res. Rep. Suppl. 8 (1975).
- S. Selberherr, *Analysis and Simulation of Semiconductor Devices*, Springer (1984), Ch. 2.2.
- D. G. Ashworth, R. Oven, and M. C. Page, *J. Phys. D: Appl. Phys.* 23, 870 (1990).
- J. D. Plummer, M. D. Deal, and P. B. Griffin, *Silicon VLSI Technology*, Prentice Hall (2000), Ch. 8.
- S. Furukawa, H. Matsumura, and H. Ishiwara, *Jpn. J. Appl. Phys.* 11, 134 (1972).
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.special import erf


@dataclass(frozen=True)
class ImplantMoments:
    """First four vertical moments + lateral straggle for ion implantation in Silicon."""

    species: str
    energy_kev: float
    rp_um: float
    drp_um: float
    gamma1: float   # skewness
    beta2: float    # kurtosis
    drp_lat_um: float  # lateral straggle


# Canonical species name normalization
SPECIES_ALIASES: dict[str, str] = {
    "b": "Boron",
    "boron": "Boron",
    "acceptor": "Boron",
    "p": "Phosphorus",
    "phosphorus": "Phosphorus",
    "phos": "Phosphorus",
    "donor": "Phosphorus",
    "as": "Arsenic",
    "arsenic": "Arsenic",
    "bf2": "BF2",
}

# Charge sign: +1 for donors (P, As), -1 for acceptors (B, BF2)
SPECIES_SIGN: dict[str, float] = {
    "Boron": -1.0,
    "BF2": -1.0,
    "Phosphorus": +1.0,
    "Arsenic": +1.0,
}

# Screen-oxide stopping power ratio: Rp(Si) / Rp(SiO2)
# Published range ratios in Si vs thermal SiO2 (Gibbons et al. 1975; Plummer et al. 2000)
OXIDE_STOPPING_RATIO: dict[str, float] = {
    "Boron": 1.07,
    "BF2": 1.07,
    "Phosphorus": 1.15,
    "Arsenic": 1.12,
}

# Moment tables: energy [keV] -> (Rp [um], dRp [um], gamma1, beta2, dR_lat [um])
# Compiled from Gibbons, Johnson & Mylroie (1975), Selberherr (1984), Ashworth et al. (1990),
# and Plummer, Deal & Griffin (2000) Ch. 8.
# Note: BF2 (mass 49) dissociates at the surface so B receives ~11/49 of incident energy.
IMPLANT_TABLES: dict[str, np.ndarray] = {
    "Boron": np.array([
        # E_keV,   Rp_um,  dRp_um,  gamma1, beta2, dR_lat_um
        [5.0,    0.0180, 0.0098,  0.15,   3.10,  0.0115],
        [10.0,   0.0333, 0.0171,  0.02,   3.05,  0.0205],
        [20.0,   0.0662, 0.0283, -0.22,   3.20,  0.0355],
        [30.0,   0.0987, 0.0371, -0.42,   3.45,  0.0485],
        [50.0,   0.1608, 0.0504, -0.70,   3.95,  0.0700],
        [80.0,   0.2465, 0.0641, -0.95,   4.60,  0.0940],
        [100.0,  0.2994, 0.0710, -1.08,   5.00,  0.1070],
        [150.0,  0.4200, 0.0835, -1.30,   5.90,  0.1320],
        [200.0,  0.5297, 0.0921, -1.45,   6.65,  0.1510],
    ], dtype=np.float64),
    "Phosphorus": np.array([
        # E_keV,   Rp_um,  dRp_um,  gamma1, beta2, dR_lat_um
        [5.0,    0.0085, 0.0044,  0.55,   3.60,  0.0052],
        [10.0,   0.0139, 0.0069,  0.48,   3.50,  0.0082],
        [20.0,   0.0253, 0.0119,  0.38,   3.35,  0.0142],
        [30.0,   0.0372, 0.0167,  0.28,   3.25,  0.0200],
        [50.0,   0.0617, 0.0256,  0.12,   3.15,  0.0315],
        [80.0,   0.0992, 0.0377, -0.08,   3.15,  0.0470],
        [100.0,  0.1243, 0.0450, -0.18,   3.20,  0.0565],
        [150.0,  0.1872, 0.0608, -0.38,   3.45,  0.0780],
        [200.0,  0.2539, 0.0775, -0.54,   3.75,  0.0980],
    ], dtype=np.float64),
    "Arsenic": np.array([
        # E_keV,   Rp_um,  dRp_um,  gamma1, beta2, dR_lat_um
        [5.0,    0.0062, 0.0026,  0.70,   3.95,  0.0029],
        [10.0,   0.0097, 0.0038,  0.66,   3.85,  0.0042],
        [20.0,   0.0159, 0.0061,  0.60,   3.70,  0.0068],
        [30.0,   0.0217, 0.0082,  0.55,   3.60,  0.0092],
        [50.0,   0.0329, 0.0121,  0.48,   3.45,  0.0138],
        [80.0,   0.0493, 0.0176,  0.39,   3.35,  0.0205],
        [100.0,  0.0601, 0.0211,  0.33,   3.30,  0.0248],
        [150.0,  0.0870, 0.0294,  0.22,   3.20,  0.0355],
        [200.0,  0.1140, 0.0372,  0.14,   3.15,  0.0460],
    ], dtype=np.float64),
    "BF2": np.array([
        # E_keV (molecular BF2+ energy; B receives ~11/49 E), Rp_um, dRp_um, gamma1, beta2, dR_lat_um
        [10.0,   0.0095, 0.0052,  0.22,   3.15,  0.0062],
        [20.0,   0.0165, 0.0090,  0.16,   3.12,  0.0106],
        [30.0,   0.0235, 0.0125,  0.10,   3.10,  0.0148],
        [45.0,   0.0338, 0.0172,  0.02,   3.08,  0.0206],
        [60.0,   0.0445, 0.0215, -0.06,   3.10,  0.0260],
        [80.0,   0.0595, 0.0265, -0.17,   3.18,  0.0330],
        [100.0,  0.0745, 0.0310, -0.27,   3.28,  0.0395],
        [150.0,  0.1100, 0.0400, -0.48,   3.55,  0.0525],
        [200.0,  0.1450, 0.0475, -0.64,   3.85,  0.0645],
    ], dtype=np.float64),
}


def normalize_species(species: str) -> str:
    """Normalize species name to canonical key ('Boron', 'Phosphorus', 'Arsenic', 'BF2')."""
    key = species.strip().lower()
    if key not in SPECIES_ALIASES:
        raise ValueError(f"Unsupported implant species {species!r}. Supported: {sorted(IMPLANT_TABLES.keys())}")
    return SPECIES_ALIASES[key]


def lookup_implant_moments(species: str, energy_kev: float) -> ImplantMoments:
    """Interpolate (Rp, dRp, gamma1, beta2, dR_lat) from published Si implant tables.

    Uses log-log interpolation for range/straggle and linear-in-log(E) interpolation
    for dimensionless moments (gamma1, beta2). Energies outside table bounds are
    extrapolated smoothly in log-log space for lengths and clamped for skewness/kurtosis.
    """
    if energy_kev <= 0.0:
        raise ValueError(f"Implant energy must be positive, got {energy_kev} keV")
    sp = normalize_species(species)
    tab = IMPLANT_TABLES[sp]
    E = tab[:, 0]
    logE = np.log(E)
    le = float(np.log(energy_kev))

    def _interp_loglog(vals: np.ndarray) -> float:
        lv = np.log(vals)
        if le <= logE[0]:
            slope = (lv[1] - lv[0]) / (logE[1] - logE[0])
            return float(np.exp(lv[0] + slope * (le - logE[0])))
        if le >= logE[-1]:
            slope = (lv[-1] - lv[-2]) / (logE[-1] - logE[-2])
            return float(np.exp(lv[-1] + slope * (le - logE[-1])))
        return float(np.exp(np.interp(le, logE, lv)))

    rp = _interp_loglog(tab[:, 1])
    drp = _interp_loglog(tab[:, 2])
    drp_lat = _interp_loglog(tab[:, 5])
    gamma1 = float(np.interp(le, logE, tab[:, 3]))
    beta2 = float(np.interp(le, logE, tab[:, 4]))
    return ImplantMoments(
        species=sp,
        energy_kev=float(energy_kev),
        rp_um=rp,
        drp_um=drp,
        gamma1=gamma1,
        beta2=beta2,
        drp_lat_um=drp_lat,
    )


def gaussian_profile_1d(
    z_um: np.ndarray,
    dose_cm2: float,
    rp_um: float,
    drp_um: float,
) -> np.ndarray:
    """1D Gaussian ion implantation profile C(z) [cm^-3].

    C(z) = (Q / (sqrt(2*pi) * dRp)) * exp(-0.5 * ((z - Rp) / dRp)^2)
    where dRp is converted from um to cm (1 um = 1e-4 cm).
    """
    if drp_um <= 0.0:
        raise ValueError(f"Straggle drp_um must be positive, got {drp_um}")
    drp_cm = drp_um * 1e-4
    peak = dose_cm2 / (np.sqrt(2.0 * np.pi) * drp_cm)
    return peak * np.exp(-0.5 * ((z_um - rp_um) / drp_um) ** 2)


def pearson4_min_beta2(gamma1: float) -> float:
    """Minimum kurtosis beta2 required for Pearson Type IV (0 < kappa < 1).

    From Hofker (1975) / Selberherr (1984):
      beta2 > (39*g1^2 + 48 + 6*(g1^2 + 4)^(3/2)) / 32
    """
    g2 = gamma1 * gamma1
    return float((39.0 * g2 + 48.0 + 6.0 * (g2 + 4.0) ** 1.5) / 32.0)


def pearson4_profile_1d(
    z_um: np.ndarray,
    dose_cm2: float,
    rp_um: float,
    drp_um: float,
    gamma1: float,
    beta2: float,
) -> np.ndarray:
    """1D Pearson Type IV ion implantation profile C(z) [cm^-3].

    Solves the Pearson differential equation (Hofker 1975; Selberherr 1984 eq. 2.2-15):
      dh/du = (u - a) * h / (b0 + b1*u + b2*u^2),  u = z - Rp
    with closed-form log-density and numerical normalization over an extended
    support so total dose integral int_{-inf}^{+inf} C(z) dz = Q [cm^-2].
    """
    if drp_um <= 0.0:
        raise ValueError(f"Straggle drp_um must be positive, got {drp_um}")
    if abs(gamma1) < 1e-3 and abs(beta2 - 3.0) < 1e-3:
        return gaussian_profile_1d(z_um, dose_cm2, rp_um, drp_um)

    # Enforce strict Pearson IV domain (Selberherr 1984 / Plummer 2000)
    b2_min = pearson4_min_beta2(gamma1)
    b2_eff = max(float(beta2), b2_min + 0.05)

    g1 = float(gamma1)
    sig = float(drp_um)
    A_p = 10.0 * b2_eff - 12.0 * g1 * g1 - 18.0
    b1 = -g1 * sig * (b2_eff + 3.0) / A_p
    b2_c = -(2.0 * b2_eff - 3.0 * g1 * g1 - 6.0) / A_p
    b0 = -(sig * sig) * (4.0 * b2_eff - 3.0 * g1 * g1) / A_p
    a_p = b1

    # Positive-definite quadratic Q(u) = c0 + c1*u + c2*u^2 = -(b0 + b1*u + b2_c*u^2)
    c0, c1, c2 = -b0, -b1, -b2_c
    disc = 4.0 * c0 * c2 - c1 * c1
    if disc <= 0.0 or c2 <= 0.0:
        return gaussian_profile_1d(z_um, dose_cm2, rp_um, drp_um)

    sdisc = np.sqrt(disc)

    def _ln_h(u: np.ndarray) -> np.ndarray:
        quad = c0 + c1 * u + c2 * u * u
        return (
            -(0.5 / c2) * np.log(quad)
            + (a_p + c1 / (2.0 * c2)) * (2.0 / sdisc) * np.arctan((2.0 * c2 * u + c1) / sdisc)
        )

    # Normalize on a wide support [-15*sig, +15*sig] in um so dose is conserved accurately
    u_norm = np.linspace(-15.0 * sig, 15.0 * sig, 4001)
    ln_norm = _ln_h(u_norm)
    shift = float(np.max(ln_norm))
    h_norm = np.exp(ln_norm - shift)
    area_um = float(np.trapezoid(h_norm, u_norm))
    area_cm = area_um * 1e-4

    u_eval = z_um - rp_um
    ln_eval = _ln_h(u_eval) - shift
    # Clamp exponent to avoid underflow warnings
    h_eval = np.exp(np.clip(ln_eval, -700.0, 0.0))
    return (dose_cm2 / area_cm) * h_eval


def lateral_mask_factor(
    x_um: np.ndarray,
    openings_um: list[tuple[float, float]] | None,
    drp_lat_um: float,
) -> np.ndarray:
    """2D lateral mask transmission factor in [0, 1] via Furukawa et al. (1972).

    Parameters
    ----------
    x_um : array of lateral positions [um]
    openings_um : list of (x_left, x_right) open mask windows [um].
        Use -np.inf / +np.inf for half-infinite openings. If None, blanket implant (returns 1).
    drp_lat_um : lateral straggle [um]
    """
    if openings_um is None:
        return np.ones_like(x_um, dtype=np.float64)
    if drp_lat_um <= 0.0:
        out = np.zeros_like(x_um, dtype=np.float64)
        for xl, xr in openings_um:
            out += ((x_um >= xl) & (x_um <= xr)).astype(np.float64)
        return np.clip(out, 0.0, 1.0)

    inv_s = 1.0 / (np.sqrt(2.0) * drp_lat_um)
    factor = np.zeros_like(x_um, dtype=np.float64)
    for xl, xr in openings_um:
        t_l = np.ones_like(x_um) if np.isneginf(xl) else erf((x_um - xl) * inv_s)
        t_r = -np.ones_like(x_um) if np.isposinf(xr) else erf((x_um - xr) * inv_s)
        factor += 0.5 * (t_l - t_r)
    return np.clip(factor, 0.0, 1.0)


def compute_implant_1d(
    z_um: np.ndarray,
    species: str,
    dose_cm2: float,
    energy_kev: float | None = None,
    model: str = "pearson4",
    tilt_deg: float = 0.0,
    screen_oxide_nm: float = 0.0,
    rp_um: float | None = None,
    drp_um: float | None = None,
    gamma1: float | None = None,
    beta2: float | None = None,
    drp_lat_um: float | None = None,
) -> tuple[np.ndarray, ImplantMoments]:
    """Compute 1D vertical implant concentration C(z) [cm^-3] in Silicon.

    Handles energy table lookup (or explicit moment overrides), tilt angle projection,
    and screen-oxide stopping shift z_eff = z + t_ox * (Rp_Si / Rp_SiO2).
    """
    sp = normalize_species(species)
    if energy_kev is not None:
        m = lookup_implant_moments(sp, energy_kev)
        rp = m.rp_um if rp_um is None else rp_um
        drp = m.drp_um if drp_um is None else drp_um
        g1 = m.gamma1 if gamma1 is None else gamma1
        b2 = m.beta2 if beta2 is None else beta2
        dlat = m.drp_lat_um if drp_lat_um is None else drp_lat_um
    else:
        if rp_um is None or drp_um is None:
            raise ValueError("Provide either energy_kev or explicit (rp_um, drp_um)")
        rp = float(rp_um)
        drp = float(drp_um)
        g1 = 0.0 if gamma1 is None else float(gamma1)
        b2 = 3.0 if beta2 is None else float(beta2)
        dlat = 0.8 * drp if drp_lat_um is None else float(drp_lat_um)

    # Tilt-angle projection (Plummer, Deal & Griffin 2000)
    theta = np.deg2rad(tilt_deg)
    cos_t, sin_t = float(np.cos(theta)), float(np.sin(theta))
    rp_eff = rp * cos_t
    drp_eff = float(np.sqrt((drp * cos_t) ** 2 + (dlat * sin_t) ** 2))
    dlat_eff = float(np.sqrt((dlat * cos_t) ** 2 + (drp * sin_t) ** 2))

    # Screen-oxide stopping shift: equivalent Si thickness consumed by oxide
    z_ox_um = (screen_oxide_nm * 1e-3) * OXIDE_STOPPING_RATIO[sp]
    z_eval = z_um + z_ox_um

    mdl = model.strip().lower()
    if mdl == "gaussian":
        prof = gaussian_profile_1d(z_eval, dose_cm2, rp_eff, drp_eff)
    elif mdl in ("pearson4", "pearson", "pearson_iv"):
        prof = pearson4_profile_1d(z_eval, dose_cm2, rp_eff, drp_eff, g1, b2)
    else:
        raise ValueError(f"Unknown implant model {model!r}. Use 'gaussian' or 'pearson4'.")

    eff_moments = ImplantMoments(
        species=sp,
        energy_kev=0.0 if energy_kev is None else float(energy_kev),
        rp_um=rp_eff,
        drp_um=drp_eff,
        gamma1=g1,
        beta2=b2,
        drp_lat_um=dlat_eff,
    )
    return prof, eff_moments


def compute_implant_2d(
    x_um: np.ndarray,
    z_um: np.ndarray,
    species: str,
    dose_cm2: float,
    energy_kev: float | None = None,
    model: str = "pearson4",
    tilt_deg: float = 0.0,
    screen_oxide_nm: float | np.ndarray = 0.0,
    openings_um: list[tuple[float, float]] | None = None,
    **kwargs,
) -> tuple[np.ndarray, ImplantMoments]:
    """Compute 2D implant concentration C(z, x) [cm^-3] with shape (nz, nx).

    Supports both uniform scalar screen_oxide_nm and laterally varying screen_oxide_nm(x).
    """
    if np.ndim(screen_oxide_nm) == 0:
        c1d, eff = compute_implant_1d(
            z_um,
            species=species,
            dose_cm2=dose_cm2,
            energy_kev=energy_kev,
            model=model,
            tilt_deg=tilt_deg,
            screen_oxide_nm=float(screen_oxide_nm),
            **kwargs,
        )
        lat = lateral_mask_factor(x_um, openings_um, eff.drp_lat_um)
        return np.outer(c1d, lat), eff

    ox_arr = np.asarray(screen_oxide_nm, dtype=np.float64)
    if ox_arr.shape != x_um.shape:
        raise ValueError(f"screen_oxide_nm shape {ox_arr.shape} != x_um shape {x_um.shape}")
    out = np.zeros((z_um.size, x_um.size), dtype=np.float64)
    eff = None
    for ix in range(x_um.size):
        c1d, eff = compute_implant_1d(
            z_um,
            species=species,
            dose_cm2=dose_cm2,
            energy_kev=energy_kev,
            model=model,
            tilt_deg=tilt_deg,
            screen_oxide_nm=float(ox_arr[ix]),
            **kwargs,
        )
        out[:, ix] = c1d
    assert eff is not None
    lat = lateral_mask_factor(x_um, openings_um, eff.drp_lat_um)
    return out * lat[None, :], eff
