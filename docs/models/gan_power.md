# GaN Power HEMT Design: Field Plates, p-GaN Gate, and Dynamic Ron

This page documents the power-GaN design features added on top of the AlGaN/GaN HEMT model
([gan_hemt.md](gan_hemt.md)). Validation uses published open-access literature only. No physics
parameter (including `polarization_scale = 1.0`) is tuned to force agreement. Comparisons that do
not meet the acceptance criteria of [gan_hemt.md](gan_hemt.md) are kept out of this page and stored
locally under `results/unvalidated/` (git-ignored).

## 1. Features

| Feature | Where | Notes |
|---|---|---|
| Stacked passivation (e.g. SiO2 + Si3N4) | `geom/fieldplate.py`: `PassivationSpec.y_bottom_nm` | Each dielectric layer can start above the surface |
| Gate, source and composite gate+source field plates | `geom/fieldplate.py`, `device/gan_power.py` | Plate metal is tied to its terminal |
| Off-state breakdown sweep | `device/gan_power.py`: `sweep_gan_hemt_breakdown` | 2D nonlinear Poisson with a split electron quasi-Fermi level, GaN Chynoweth ionization integral (Cao et al. 2021 or Ji et al. 2019), low-Vd Ron, specific Ron and Baliga FOM |
| C, Fe and composite C/Fe buffer acceptor traps | `geom/mesh2d.py`: `buffer_doping_kind` | C_N at Ev + 0.90 eV, Fe_Ga at Ec - 0.60 eV |
| Dynamic Ron pulse | `device/gan_power.py`: `run_dynamic_ron_pulse` | Quiescent off-state stress, SRH trap capture/emission, frozen trapped buffer charge at turn-on |
| Schottky p-GaN gate current | `device/solver2d.py`: `schottky_model = "thermionic_tunneling"` | Thermionic emission + WKB triangular-barrier tunneling + image-force lowering, as a Robin boundary condition; couples the p-GaN hole quasi-Fermi level to the gate |
| Mg activation and vertical Mg profile | `geom/mesh2d.py`: `mg_activation_fraction`, `mg_profile="table"`, `mg_outdiffusion_decay_nm` | Log-linear interpolation of a SIMS-like Mg depth table, including out-diffusion below the p-GaN |
| Design presets | `design_presets.py`: `gan_power_fp_hemt`, `gan_power_pgan_hemt` | Return `(mesh, info)` |
| Optimization | `ai/design_agent.py`: prompt mentioning GaN field plate / breakdown | GP-BO over gate field-plate length, passivation thickness and L_gd, with a Ron limit |

## 2. Usage

```python
from simtcad.design_presets import gan_power_fp_hemt
from simtcad.device.gan_power import GaNPowerSpec, sweep_gan_hemt_breakdown

mesh, info = gan_power_fp_hemt(L_gd_um=8.0, L_gfp_um=2.0, t_pass_nm=150.0)
```

```bash
PYTHONPATH=src python examples/design_gan_power_fp.py
PYTHONPATH=src python scripts/run_gan_power_validation.py   # writes design-study plots to results/unvalidated/gan_power/
```

## 3. Literature Used

| Reference | Data type | Used for |
|---|---|---|
| Optimization of AlGaN/GaN HEMT with Field Plate Structures, *Micromachines* **13**(5), 702 (2022), [doi:10.3390/mi13050702](https://doi.org/10.3390/mi13050702) | measured, Table 2 (BV and Ron,sp of no-FP, G-FP, S-FP, SG-FP) | Field-plate BV and Ron,sp |
| C. Chen et al., *Coatings* **16**(4), 476 (2026), [doi:10.3390/coatings16040476](https://doi.org/10.3390/coatings16040476) | measured, SIMS Table 2 and Vth Table 3 | Schottky p-GaN gate Vth vs Mg profile |
| *Electronics* **15**(12), 2560 (2026), [doi:10.3390/electronics15122560](https://doi.org/10.3390/electronics15122560) | measured, Fig. 5(a) (Vth ~1.6-1.7 V, Pd ohmic and Ni Schottky gate) | p-GaN gate Vth |
| P.-H. Chang et al., *Micromachines* **16**(9), 1034 (2025), [doi:10.3390/mi16091034](https://doi.org/10.3390/mi16091034) | measured, Fig. 4 (dynamic Ron ratio 1.27 C buffer, 1.44 C/Fe buffer at VDSQ = 6 V) | Dynamic Ron |

## 4. Validation Status

No new quantitative match with the measured power-device data above was obtained in this step, so no
comparison figure is published here. Status of each item:

- **Field-plate breakdown (Shi et al., Micromachines 2022, measured):** unvalidated. With the passivated-surface assumption the
  no-FP device breaks down below the measured value, while every field-plate device stays below the
  ionization-integral criterion up to the sweep limit, so the measured ordering cannot be confirmed.
  The gate of the fabricated devices is formed after a gate-trench etch of unreported depth, and the
  measured Vth (-3.9 V) is much less negative than the simulated one for the nominal 25 nm Al0.20Ga0.80N
  barrier, which points to a recessed gate that is not described in the paper.
- **Schottky p-GaN gate (Chen 2026, Electronics 2026):** unvalidated. The ideal Schottky-Mott Ni/p-GaN
  contact gives a large hole barrier; real contacts are affected by interface states and Fermi-level
  pinning, which are not modeled. The Schottky transfer curves also show non-converged points and
  unphysical currents at negative gate bias.
- **Ohmic p-GaN gate (Electronics 2026):** unvalidated. The simulated Vth is well below the measured
  1.6-1.7 V; the active Mg concentration is not reported, and the ohmic gate injects a large gate current
  that makes the drain current negative at high gate bias.
- **Dynamic Ron (Chang 2025):** unvalidated. The DC Ron is of the same order as the measured values, but
  the simulated dynamic/DC ratio stays close to 1, far below the measured 1.27-1.44. The present model
  misses hot-electron injection into the buffer and surface/virtual-gate trapping, and the Al fraction of
  the barrier is not reported.

Additional follow-up checks (a floating buffer bottom for the field-plate sweep, an open-access analytic
field-plate model, and the sweep-history dependence of the Schottky p-GaN transfer curves) also gave no
quantitative match. Their numbers and causes are stored locally under results/unvalidated/gan_power/.

A later rerun of the field-plate breakdown with the Ozbek & Baliga (2011) GaN ionization coefficients and one
substrate boundary condition for all four structures still did not reproduce the measured values and ordering
consistently, so the field-plate breakdown remains unvalidated. The p-GaN gate threshold voltage and the
dynamic on-resistance also remain unvalidated. No GaN power comparison figure or cross-section plot is published.

## 5. Paywalled References Worth Obtaining

- S. Karmalkar and U. K. Mishra, "Enhancement of breakdown voltage in AlGaN/GaN HEMTs using a field plate", *IEEE Trans. Electron Devices* **48**, 1515 (2001), [doi:10.1109/16.936500](https://doi.org/10.1109/16.936500)
- S. Karmalkar and U. K. Mishra, "Very high voltage AlGaN/GaN HEMTs using a field plate deposited on a stepped insulator", *Solid-State Electron.* **45**, 1645 (2001), [doi:10.1016/S0038-1101(01)00158-7](https://doi.org/10.1016/S0038-1101(01)00158-7)
- Y. Uemoto et al., "Gate Injection Transistor (GIT)", *IEEE Trans. Electron Devices* **54**, 3393 (2007), [doi:10.1109/TED.2007.908601](https://doi.org/10.1109/TED.2007.908601)
