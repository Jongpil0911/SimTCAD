"""Strained Si_{1-x}Ge_x (pseudomorphic on Si(001)) material parameters for SiGe HBTs.

Units: CGS-cm-V-s, energies in eV, consistent with simtcad.materials.

Literature sources (parameter values only; no vendor model files):
  - R. People, "Indirect band gap of coherently strained Ge_xSi_{1-x} bulk alloys on
    <001> silicon substrates," Phys. Rev. B 32, 1405 (1985). doi:10.1103/PhysRevB.32.1405
  - D. V. Lang, R. People, J. C. Bean, A. M. Sergent, "Measurement of the band gap of
    Ge_xSi_{1-x}/Si strained-layer heterostructures," Appl. Phys. Lett. 47, 1333 (1985).
    doi:10.1063/1.96331
  - C. G. Van de Walle, R. M. Martin, "Theoretical calculations of heterojunction
    discontinuities in the Si/Ge system," Phys. Rev. B 34, 5621 (1986).
    doi:10.1103/PhysRevB.34.5621
  - L. Yang, J. R. Watling, R. C. W. Wilkins, M. Borici, J. R. Barker, A. Asenov,
    S. Roy, "Si/SiGe heterostructure parameters for device simulations,"
    Semicond. Sci. Technol. 19, 1174 (2004). doi:10.1088/0268-1242/19/10/002
    Eq. (4): Eg(x, 4.2 K) = 1.17 - 0.896x + 0.396x^2 (x < 0.4), Robbins PL fit;
    Eq. (16): Delta E_v = 0.71x (linear, good for x < 0.3).
  - H. Kroemer, "Heterostructure bipolar transistors and integrated circuits,"
    Proc. IEEE 70, 13 (1982). doi:10.1109/PROC.1982.12226
  - D. L. Harame et al., "Si/SiGe epitaxial-base transistors," IEEE Trans. Electron
    Devices 42, 455-482 (1995). doi:10.1109/16.368040
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from simtcad.materials import Material, silicon_material

_DEV_SLOPE = 0.71  # eV per unit Ge fraction, Yang et al. 2004 Eq. (16)


def sige_bandgap_reduction(x, strained: bool = True):
    """Bandgap reduction Delta Eg(x) = Eg(Si) - Eg(Si_{1-x}Ge_x) [eV].

    strained=True: pseudomorphic on Si(001), Robbins fit Eg = 1.17 - 0.896x + 0.396x^2
    (4.2 K; a Si-like temperature shift is assumed, so the difference to Si is
    temperature independent to first order).
    strained=False: relaxed bulk alloy, Eg = 1.12 - 0.41x + 0.008x^2 (300 K, x < 0.85).
    """
    x = np.asarray(x, dtype=float)
    if strained:
        d = 0.896 * x - 0.396 * x * x
    else:
        d = 0.41 * x - 0.008 * x * x
    return d if d.ndim else float(d)


def sige_valence_band_offset(x, strained: bool = True):
    """Valence-band offset Delta E_v [eV] (SiGe valence band edge above Si).

    strained on Si: Delta E_v = 0.71 x (Yang et al. 2004 Eq. 16; Van de Walle & Martin
    1986 give about 0.74x extrapolated to pure Ge on Si). Relaxed: approximate
    Delta E_v = 0.75 * Delta Eg_relaxed.
    """
    x = np.asarray(x, dtype=float)
    d = _DEV_SLOPE * x if strained else 0.75 * sige_bandgap_reduction(x, strained=False)
    return d if d.ndim else float(d)


def sige_conduction_band_offset(x, strained: bool = True):
    """Delta E_c = Eg(SiGe) + Delta E_v - Eg(Si) [eV]; negative means SiGe Ec below Si."""
    return sige_valence_band_offset(x, strained) - sige_bandgap_reduction(x, strained)


def sige_dos_factors(x, strained: bool = True) -> tuple[float, float]:
    """UNVALIDATED. Ratios Nc(SiGe)/Nc(Si) and Nv(SiGe)/Nv(Si).

    Strained SiGe on Si: compressive strain splits the valence band and lowers the hole
    DOS; the Si-like X-valley conduction band (x < 0.85) is weakly affected. We use
    Nc ratio = 1 and Nv/Nv_Si = 1 - 0.6x, a coarse interpolation of the strain-split
    valence-band DOS (Yang et al. 2004 Sec. 6.2). Approximate (+-20 %).
    """
    x = float(x)
    if strained:
        return 1.0, max(1.0 - 0.6 * x, 0.2)
    return 1.0, 1.0


def sige_mobility_factors(x) -> tuple[float, float]:
    """UNVALIDATED. Low-field mobility ratios mu(SiGe)/mu(Si) from alloy scattering (engineering approximation).

    mu_n ratio = 1/(1 + 1.5x), mu_p ratio = 1/(1 + x): about 23 % electron-mobility
    reduction at x = 0.2. Not a fitted literature model.
    """
    x = float(x)
    return 1.0 / (1.0 + 1.5 * x), 1.0 / (1.0 + 1.0 * x)


def sige_material(x: float, T: float = 300.0, strained: bool = True, mobility_alloy: bool = True) -> Material:
    """Strained (default) or relaxed Si_{1-x}Ge_x material.

    Band alignment via electron affinity: chi_SiGe = chi_Si - Delta E_c, so
    Ec(SiGe) - Ec(Si) = Delta E_c and Ev(SiGe) - Ev(Si) = Delta E_v.
    """
    if not (0.0 <= x <= 0.6):
        raise ValueError(f"Ge fraction x={x} outside supported range [0, 0.6]")
    si = silicon_material(T=T)
    dEg = float(sige_bandgap_reduction(x, strained))
    dEc = float(sige_conduction_band_offset(x, strained))
    fn, fp = sige_dos_factors(x, strained)
    mn, mp = sige_mobility_factors(x) if mobility_alloy else (1.0, 1.0)
    Nc = si.Nc * fn
    Nv = si.Nv * fp
    Eg = si.Eg - dEg
    ni = float(np.sqrt(Nc * Nv) * np.exp(-Eg / (2.0 * si.V_T)))
    return replace(
        si,
        name=f"SiGe_x{x:.4f}" + ("" if strained else "_relaxed"),
        Eg=Eg,
        chi=si.chi - dEc,
        Nc=Nc,
        Nv=Nv,
        ni=ni,
        eps_rel=11.7 + 4.5 * float(x),
        mu_n0=si.mu_n0 * mn,
        mu_p0=si.mu_p0 * mp,
        mu_n_min=si.mu_n_min * mn,
        mu_n_max=si.mu_n_max * mn,
        mu_p_min=si.mu_p_min * mp,
        mu_p_max=si.mu_p_max * mp,
    )
