"""Optical generation for solar cells and photodetectors.

Contents
--------
* Wavelength-dependent complex refractive index n + i k of Si (Green 2008) and
  GaAs (Aspnes et al. 1986), from the refractiveindex.info database (CC0 1.0).
  Absorption coefficient alpha = 4 pi k / lambda.
* AM1.5G reference spectrum, ASTM G173-03 (global tilt), as redistributed by
  pvlib-python (BSD-3-Clause).
* Beer-Lambert generation profile with optional rear reflector (double pass).
* 1D transfer-matrix method (TMM) at normal incidence for coherent thin-film
  stacks (ARC coatings) on a semi-infinite substrate.

References
----------
* M. A. Green, Sol. Energy Mater. Sol. Cells 92, 1305-1310 (2008), doi:10.1016/j.solmat.2008.06.009.
* D. E. Aspnes, S. M. Kelso, R. A. Logan, R. Bhat, J. Appl. Phys. 60, 754 (1986), doi:10.1063/1.337426.
* ASTM G173-03, Standard Tables for Reference Solar Spectral Irradiances, SMARTS v2.9.2 (NREL).
* H. A. Macleod, Thin-Film Optical Filters, 4th ed. (CRC Press, 2010), ch. 2.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from importlib import resources

import numpy as np

HC_EV_NM = 1239.841984  # h c [eV nm]
Q_E = 1.602176634e-19

OPTICAL_SOURCES = {
    "Si": {
        "file": "nk_Si_Green2008.yml",
        "citation": "M. A. Green, Sol. Energy Mater. Sol. Cells 92, 1305-1310 (2008)",
        "doi": "10.1016/j.solmat.2008.06.009",
        "database": "refractiveindex.info database (CC0 1.0)",
        "tag": "measured",
    },
    "GaAs": {
        "file": "nk_GaAs_Aspnes1986.yml",
        "citation": "D. E. Aspnes, S. M. Kelso, R. A. Logan, R. Bhat, J. Appl. Phys. 60, 754-767 (1986)",
        "doi": "10.1063/1.337426",
        "database": "refractiveindex.info database (CC0 1.0)",
        "tag": "measured",
    },
}

SPECTRUM_SOURCE = {
    "name": "ASTM G173-03 AM1.5 global tilt",
    "citation": "ASTM G173-03 Reference Spectra Derived from SMARTS v2.9.2 (NREL)",
    "redistribution": "pvlib-python pvlib/data/ASTMG173.csv (BSD-3-Clause)",
    "tag": "standard reference spectrum (SMARTS model)",
}


def _data_text(name: str) -> str:
    return resources.files("simtcad").joinpath("data", name).read_text()


@lru_cache(maxsize=None)
def load_nk(material: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (wavelength_nm, n, k) tabulated for 'Si' or 'GaAs'."""
    rows = []
    in_data = False
    for line in _data_text(OPTICAL_SOURCES[material]["file"]).splitlines():
        s = line.strip()
        if s.startswith("data:"):
            in_data = True
            continue
        if in_data:
            parts = s.split()
            if len(parts) == 3:
                try:
                    rows.append([float(p) for p in parts])
                except ValueError:
                    break
            elif rows:
                break
    arr = np.array(rows)
    return arr[:, 0] * 1000.0, arr[:, 1], arr[:, 2]


def refractive_index(material: str, wavelength_nm):
    """Complex refractive index n + i k (linear interpolation in wavelength)."""
    wl, n, k = load_nk(material)
    w = np.asarray(wavelength_nm, dtype=float)
    return np.interp(w, wl, n) + 1j * np.interp(w, wl, k)


def absorption_coefficient(material: str, wavelength_nm):
    """Band-to-band absorption coefficient alpha [cm^-1] = 4 pi k / lambda."""
    w = np.asarray(wavelength_nm, dtype=float)
    k = refractive_index(material, w).imag
    return 4.0 * np.pi * k / (w * 1.0e-7)


@lru_cache(maxsize=None)
def load_am15g() -> tuple[np.ndarray, np.ndarray]:
    """ASTM G173-03 AM1.5G: (wavelength_nm, global tilt irradiance [W m^-2 nm^-1])."""
    rows = []
    for line in _data_text("astmg173.csv").splitlines()[2:]:
        p = line.split(",")
        if len(p) >= 3:
            rows.append((float(p[0]), float(p[2])))
    arr = np.array(rows)
    return arr[:, 0], arr[:, 1]


def spectrum_power_density(wl_min: float = 280.0, wl_max: float = 4000.0) -> float:
    """Integrated AM1.5G irradiance [W/m^2] (about 1000 W/m^2)."""
    wl, irr = load_am15g()
    m = (wl >= wl_min) & (wl <= wl_max)
    return float(np.trapezoid(irr[m], wl[m]))


def photon_flux_density(wavelength_nm, irradiance):
    """Spectral photon flux [cm^-2 s^-1 nm^-1] from irradiance [W m^-2 nm^-1]."""
    e_photon_j = HC_EV_NM / np.asarray(wavelength_nm) * Q_E
    return np.asarray(irradiance) / e_photon_j * 1.0e-4


def tmm_normal(wavelength_nm: float, layers, n_incident=1.0, n_substrate=1.0):
    """Normal-incidence (R, T, A) of a coherent stack on a semi-infinite substrate.

    ``layers``: list of (complex index, thickness_nm) from the incident side.
    Characteristic matrix per layer:
      M = [[cos d, i sin d / n], [i n sin d, cos d]],  d = 2 pi n t / lambda.
    """
    M = np.eye(2, dtype=complex)
    for n_l, t_l in layers:
        n_l = complex(n_l)
        delta = 2.0 * np.pi * n_l * t_l / wavelength_nm
        c, s = np.cos(delta), np.sin(delta)
        M = M @ np.array([[c, 1j * s / n_l], [1j * n_l * s, c]], dtype=complex)
    n0 = complex(n_incident)
    ns = complex(n_substrate)
    B = M[0, 0] + M[0, 1] * ns
    C = M[1, 0] + M[1, 1] * ns
    denom = n0 * B + C
    r = (n0 * B - C) / denom
    t = 2.0 * n0 / denom
    R = float(abs(r) ** 2)
    T = float((ns.real / n0.real) * abs(t) ** 2) if ns.real > 0 else 0.0
    return R, T, 1.0 - R - T


def quarter_wave_arc_reflectance(n_arc: float, n_substrate: float, n_incident: float = 1.0) -> float:
    """Analytic quarter-wave single-layer ARC reflectance ((n0 ns - n1^2)/(n0 ns + n1^2))^2."""
    num = n_incident * n_substrate - n_arc**2
    den = n_incident * n_substrate + n_arc**2
    return float((num / den) ** 2)


def bare_reflectance(n_substrate) -> float:
    n = complex(n_substrate)
    return float(abs((1.0 - n) / (1.0 + n)) ** 2)


@dataclass
class GenerationProfile:
    x_cm: np.ndarray
    generation: np.ndarray            # [cm^-3 s^-1]
    wavelengths_nm: np.ndarray
    absorbed_photon_flux: np.ndarray  # per wavelength [cm^-2 s^-1 nm^-1]
    incident_photon_flux: np.ndarray  # per wavelength, before reflection
    reflectance: np.ndarray


def beer_lambert_generation(
    x_cm,
    material: str = "Si",
    wavelengths_nm=None,
    reflectance=None,
    arc_layers=None,
    rear_reflectance: float = 0.0,
    thickness_cm: float | None = None,
    intensity_suns: float = 1.0,
    bandgap_eV: float | None = None,
) -> GenerationProfile:
    """Photogeneration G(x) [cm^-3 s^-1] under AM1.5G (Beer-Lambert).

    G(x) = int Phi(lam) (1 - R(lam)) alpha [ exp(-alpha x)
             + R_rear exp(-alpha W) exp(-alpha (W - x)) ] dlam
    ``reflectance`` overrides the front reflectance; otherwise it comes from TMM
    for ``arc_layers`` on the material (bare surface if None).
    """
    x = np.asarray(x_cm, dtype=float)
    W = float(thickness_cm if thickness_cm is not None else x.max())
    wl_s, irr = load_am15g()
    if wavelengths_nm is None:
        m = (wl_s >= 300.0) & (wl_s <= 1300.0)
        wl = wl_s[m]
        ir = irr[m]
    else:
        wl = np.asarray(wavelengths_nm, dtype=float)
        ir = np.interp(wl, wl_s, irr)
    phi = photon_flux_density(wl, ir) * intensity_suns
    alpha = np.asarray(absorption_coefficient(material, wl), dtype=float)
    if bandgap_eV is not None:
        alpha = np.where(HC_EV_NM / wl >= bandgap_eV, alpha, 0.0)
    if reflectance is None:
        R = np.array([tmm_normal(w, arc_layers or [], 1.0, refractive_index(material, w))[0] for w in wl])
    else:
        R = np.broadcast_to(np.asarray(reflectance, dtype=float), wl.shape).astype(float)
    flux_in = phi * (1.0 - R)
    dw = np.zeros_like(wl)
    if wl.size > 1:
        dw[0] = 0.5 * (wl[1] - wl[0])
        dw[-1] = 0.5 * (wl[-1] - wl[-2])
        dw[1:-1] = 0.5 * (wl[2:] - wl[:-2])
    prof = alpha[:, None] * np.exp(-np.outer(alpha, x))
    if rear_reflectance > 0.0:
        prof = prof + alpha[:, None] * rear_reflectance * np.exp(-alpha * W)[:, None] * np.exp(
            -np.outer(alpha, W - x))
    G = np.einsum("l,lx,l->x", flux_in, prof, dw)
    absorbed = flux_in * (1.0 - np.exp(-alpha * W)) * (1.0 + rear_reflectance * np.exp(-alpha * W))
    return GenerationProfile(x, G, wl, absorbed, phi, R)


def photocurrent_density_max(profile: GenerationProfile) -> float:
    """Upper bound on Jsc [A/cm^2]: q times absorbed photon flux (IQE = 1)."""
    dw = np.gradient(profile.wavelengths_nm)
    return float(Q_E * np.sum(profile.absorbed_photon_flux * dw))
