# 4H-SiC Power Devices: Material Set, Structures, and Design Optimization

SimTCAD supports an end-to-end **structure -> simulate -> optimize** workflow for 4H-SiC power devices
(`simtcad.materials_sic`, `simtcad.device.sic`, `simtcad.device.sic_power`, `simtcad.design_presets`,
and `simtcad.ai.design_agent`). All material parameters and validation benchmarks come strictly from
published literature and analytic theory (see `docs/refs/sic.bib`).

## 1. 4H-SiC Material & Physics Set

- **Anisotropic mobility**: basal-plane Roschke–Schwierz (2001) and Schaffer et al. (1994), plus c-axis
  `<0001>` electron mobility from Kimoto (2019) Eq. (4) (`kimoto_mobility_parallel`, +16% anisotropy).
  At $N_D = 2.4\times 10^{16}\text{ cm}^{-3}$, `kimoto_mobility_parallel` gives **908.7 cm$^2$/Vs** vs
  Kimoto (2019) `[measured]` Hall mobility **912 cm$^2$/Vs** (−0.36%).
- **Incomplete ionization**: two-site nitrogen donors (hexagonal 61 meV, $g=2$; cubic 126 meV, $g=6$),
  aluminium acceptors (200 meV, $g=4$), and optional Pearson–Bardeen doping-dependent screening
  ($\alpha_N = 1.9\times 10^{-8}$, $\alpha_{Al} = 3.0\times 10^{-8}\text{ eV}\cdot\text{cm}$, Burin et al. 2024).
- **Impact ionization**: Hatakeyama et al. (2004) (`hatakeyama` $\parallel c$, `hatakeyama_perp` $\perp c$)
  and Niwa et al. (2015) / Kimoto (2019) (`niwa`, generalized Okuto–Crowell form).
- **SiC/SiO$_2$ interface & Schottky contacts**: acceptor/donor interface traps (`SurfaceTrap`, $D_{it}$),
  fixed oxide charge (`SheetCharge`, $Q_f$), non-blocking thermionic Schottky contacts with terminal
  current conservation. The image-force lowering formula (`schottky_barrier_lowering_ev`) is available
  as a helper but is **not** applied inside the contact boundary condition.

## 2. Validated Literature Benchmarks

Only benchmarks that satisfy their stated quantitative pass criteria are published here.

### 2.1 4H-SiC{0001} Unipolar $R_{on,sp}$–$V_B$ Trade-off (Kimoto 2019)

Source: T. Kimoto, *Jpn. J. Appl. Phys.* **58**, 018002 (2019), Eq. (5) & Fig. 4 `[analytic]` (CC-BY open access).
Criterion: optimal punch-through (PT) $R_{on,sp}$ within ±10% of Kimoto Eq. (5) across 1–10 kV.

| Target $V_B$ (V) | SimTCAD Optimal PT $R_{on,sp}$ (m$\Omega\cdot$cm$^2$) | Kimoto Eq. (5) (m$\Omega\cdot$cm$^2$) | Error | Optimal $N_D$ (cm$^{-3}$) | $W_{\text{drift}}$ ($\mu$m) | $x = E_{\text{edge}}/E_{\text{max}}$ |
|---:|---:|---:|---:|---:|---:|---:|
| 1000 | 0.2085 | 0.2041 | +2.1% | $1.88\times 10^{16}$ | 5.76 | 0.280 |
| 3000 | 2.6049 | 2.4984 | +4.3% | $4.60\times 10^{15}$ | 20.27 | 0.276 |
| 10000 | 42.269 | 38.889 | +8.7% | $1.03\times 10^{15}$ | 78.55 | 0.272 |

![4H-SiC unipolar trade-off](../figures/sic_unipolar_tradeoff.png)

### 2.2 Ti/4H-SiC SBD Forward Resistance and Turn-on Shift

Source: structure and barrier heights from M. Vivona et al., *Materials* **18**(7), 1447 (2025) (CC-BY open access;
9.5 $\mu$m epilayer, $N_D = 8\times 10^{15}\text{ cm}^{-3}$, Ti annealed at 475 $^\circ$C with $\Phi_B = 1.19$ eV
and 700 $^\circ$C with $\Phi_B = 1.00$ eV). The comparison itself is against the `[analytic]` drift resistance
and the barrier difference, **not** against a digitized measured $J$–$V$ curve (Fig. 2a was not digitized).
Criterion: $R_{on,sp}$ within ±5% of analytic drift resistance; turn-on shift $\Delta V_{\text{on}}$ within ±0.02 V of $\Delta\Phi_B = 0.19$ V.

- **1D SBD (475 $^\circ$C, $\Phi_B = 1.19$ eV)**: $V_{\text{on}}(1\text{ A/cm}^2) = 0.718$ V, $R_{on,sp} = 0.874$ vs analytic $0.850\text{ m}\Omega\cdot\text{cm}^2$ (**+2.9%**).
- **1D SBD (700 $^\circ$C, $\Phi_B = 1.00$ eV)**: $V_{\text{on}}(1\text{ A/cm}^2) = 0.530$ V, $R_{on,sp} = 0.870\text{ m}\Omega\cdot\text{cm}^2$ (**+2.4%**).
- **Turn-on shift**: $\Delta V_{\text{on}} = 0.1884$ V vs $\Delta\Phi_B = 0.1900$ V (**0.0016 V** error).
- The full forward $J$–$V$ is not published: below turn-on the simulated current is about 5–8 times the ideal
  thermionic-emission model (ideality $\approx 1.02$). Image-force lowering would explain a factor of about 3,
  and it is not in the contact boundary condition; the rest is unexplained. See `results/unvalidated/sic/`.

![4H-SiC SBD forward resistance and turn-on shift](../figures/sic_sbd_forward_validation.png)

### 2.3 GP-BO Design Optimization (Target $V_B$, Minimal $R_{on,sp}$) — Internal Check, Unvalidated

**Internal check (unvalidated):** This is an internal optimizer check against our own optimal-PT calculation, not a separate literature or independent analytic validation.

Using `DesignAgent` (`device_type='sic_power'`) with Gaussian Process Bayesian Optimization (`GaussianProcessSurrogate`)
and 28 evaluations per target:

| Target $V_B$ (V) | Achieved $V_B$ (V) | GP-BO $R_{on,sp}$ (m$\Omega\cdot$cm$^2$) | Exact PT Optimum (m$\Omega\cdot$cm$^2$) | Gap | Optimal $N_D$ (cm$^{-3}$) | $W_{\text{drift}}$ ($\mu$m) |
|---:|---:|---:|---:|---:|---:|---:|
| 1200 | 1220.7 | 0.3301 | 0.3161 | +4.4% | $1.39\times 10^{16}$ | 7.03 |
| 1700 | 1694.2 | 0.7170 | 0.7027 | +2.0% | $8.49\times 10^{15}$ | 9.82 |

The agent accepts a design as feasible when $V_B \ge 0.99\,V_{\text{target}}$. The 1700 V result, 1694.2 V, is 0.34% below the nominal target and inside that 1% tolerance.

## 3. Implemented Structures & Unvalidated Items

The following 2D structures are implemented and tested (`build_sic_dmosfet_2d`, `build_sic_umosfet_2d`,
`build_sic_jte_diode_2d`, plus Design API presets `design_sic_sbd`, `design_sic_jbs`, `design_sic_dmosfet`),
but their quantitative literature benchmarks are **not yet published** (stored in gitignored `results/unvalidated/sic/`):

- **650 V Planar DMOSFET vs Zhu et al. (Materials 2022, Table 1 `[measured]`)**: 2D off-state BV matches within
  7.2% (823–834 V vs measured 772–788 V) and $R_{on,sp}$ for $W_{\text{JFET}}/2 = 0.5\text{--}0.75\,\mu$m is within
  +4.6% to −21.8% with the correct monotonic trend and Wafer-2 improvement. However, the uniform box p-well pinches
  off at $W_{\text{JFET}}/2 = 0.4\,\mu$m and overestimates $V_{th}$ (~5–6 V vs measured 2.8–3.4 V) because the
  retrograde p-well doping profile and fixed oxide charge $Q_f$ are not reported in the paper.
- **2D JTE edge termination**: qualitatively reproduces the bell-shaped BV-vs-dose curve (294 V unterminated ->
  796 V at $Q = 8\times 10^{12}\text{ cm}^{-2}$ -> 526 V over-doped), but the orthogonal 90$^\circ$ box corner
  caps termination efficiency at 46% compared with rounded ion-implanted junctions (~85–95%).
- **2D JBS reverse shielding**: the Schottky surface field falls from 2.42 to 1.09 MV/cm (55%), which is a
  qualitative internal check with no published curve to compare against.
- **Xu et al. (Electronics 2023) 1200 V DMOSFET**: measured BV is 1706–1777 V. The parallel-plane PT breakdown
  for the stated drift (8e15 cm$^{-3}$, 12 $\mu$m) is 1915 V with the Niwa coefficients, so the measured values are
  7–11% lower, as expected for termination below 100%, but the paper does not give the termination efficiency.
  $R_{on}$ is reported in ohms without the active area, and oxide thickness, channel length and pitch were not
  found, so $R_{on,sp}$ cannot be compared.
- **Kim et al. (Coatings 2022) JBS**: epi 1.0e16 cm$^{-3}$, 5.5 $\mu$m, but the cell geometry needed for $R_{on,sp}$ is incomplete.
- **Nitrogen ionization**: the two-site model, even with Pearson–Bardeen screening, gives 76% ionized at
  3e16 cm$^{-3}$, while the single effective 65 meV level used by the solver gives 96%. Neither is published as a match
  to a stated “>98% below 3e16” claim.
- **2D Trench UMOSFET**: forward transfer converges cleanly and eliminates JFET resistance ($R_{on,sp} = 0.89$ vs
  planar $1.10\text{ m}\Omega\cdot\text{cm}^2$), and off-state blocking captures unshielded trench-corner crowding
  (347 V, 4.9 MV/cm), awaiting a p+ trench-bottom shield and measured trench benchmark.
