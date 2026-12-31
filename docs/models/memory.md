# Non-Volatile Memory Cell Design & Literature Validation

Module: `src/simtcad/device/memory.py`  
Design presets: `src/simtcad/design_presets.py` (`design_fg_nand_cell`, `design_sonos_cell`)  
Design optimizer: `src/simtcad/ai/design_agent.py` (`fg_memory`, `sonos_memory`)  
Validation script: `scripts/validate_memory.py`  
End-to-end example: `examples/design_memory_cell.py`

All physics equations and benchmark datasets come exclusively from published literature and analytic theory. Every benchmark is tagged `measured`, `simulated(tool+model)`, or `analytic`. Only results matching literature or analytic theory are published in `results/memory/`; unmatched predictions are written only with `--unvalidated` to the gitignored folder `results/unvalidated/memory/`.

## 1. Supported Cell Families & Design Flow

1. **Floating-Gate NAND / NOR Cell (`FloatingGateCell`, `preset_fg_nand_cell`, `preset_fg_nor_cell`):**
   - Capacitive gate/drain coupling (Kolodny et al. 1986), Fowler–Nordheim (FN) and trapezoidal direct tunneling, BDF transient integration, closed-form analytic write/erase, ISPP, program/erase $V_{th}$ window and read margin, 2D MOSFET readout coupling (`mosfet_readout`).
   - NOR Channel Hot-Electron (CHE) programming via the velocity-saturated lucky-electron model (Tam, Ko, Hu 1984), producing self-limiting S-curves.
   - 10-year retention via self-field direct/FN tunnel-out at $V_g = 0$ plus optional thermally activated leakage.
2. **Charge-Trap Cell — SONOS / TANOS / HKMG-SONOS (`SonosCell`, `preset_sonos_cell`, `preset_tanos_cell`):**
   - Multi-layer dielectric stack (tunnel oxide / charge-trapping nitride / blocking oxide + optional high-$k$ layer) with centroid electrostatics, trap capture/saturation, hole injection, and reverse electron back-tunneling.
   - Retention via distributed trap-energy thermionic emission (with Poole–Frenkel lowering) in parallel with WKB trap-to-band tunneling through both the nitride centroid distance and tunnel oxide (`DistributedTrapRetention`), plus Arrhenius (`RetentionModel`) and temperature-dependent T-model (`TModelRetention`, De Salvo et al.; Yu et al. 2026) lifetime extrapolation.
3. **Ferroelectric FET — HfO$_2$ Preisach (`FeFETCell`, `preset_fefet_cell`):**
   - Tanh-Preisach major hysteresis loop coupled in series with an interfacial SiO$_2$ layer, computing $V_{th,L}$, $V_{th,H}$, and memory window $\text{MW} = V_{th,H} - V_{th,L}$.
4. **Closed-Loop Cell Optimization (`DesignAgent`):**
   - Optimizes tunnel-oxide thickness ($t_{tun}$) and programming voltage ($V_{pgm}$) with Gaussian-process Bayesian optimization to jointly meet a target programming time (e.g., 1 ms) and 10-year 85 °C data retention, outputting a verified TOML deck.

## 2. Literature Validation Summary (Published Only)

| Benchmark | SimTCAD Result | Literature / Analytic Reference | Source & Figure | Tag |
|---|---|---|---|---|
| FN current formula | Max rel. err. $0$ | $J = A E^2 \exp(-B/E)$ | Analytic FN (3.15 eV, 0.42 $m_0$; Lenzlinger & Snow 1969 attribution unverified) | `analytic` |
| FG write transient | RMS 0.008–0.22 V (5–25 V) | Kolodny et al. 1986, Fig. 4 | DOI `10.1109/T-ED.1986.22576` | `simulated(analytic+numeric)` |
| FG closed-form write / erase | Max diff $4\times 10^{-7}$ / $3\times 10^{-7}$ V | Kolodny Eqs. (11)–(12) with $1/X_{tun}$ fix | DOI `10.1109/T-ED.1986.22576` | `analytic` |
| FG program slope (slope-only) | 1.36 V/dec | 1.48 V/dec | Kolodny 1986, Fig. 6(a) solid | `measured` |
| FG ISPP | $\Delta V_T = 0.500$ V/pulse | 0.500 V/pulse (slope 1) | Analytic ISPP expectation | `analytic` |
| 2D MOSFET readout | +5.588 V / −2.731 V | +5.588 V / −2.730 V | $\Delta V_T = -q\sigma/C_{ox}$ | `analytic` |
| 28 nm HKMG SONOS T-model ($T_0$) | 19.05, 17.38, 15.91, 14.62 K (−0.1% to +1.1%) | 19.07, 17.32, 15.79, 14.46 K (33–73% CL) | Yu et al., *Processes* 2026, Table 1 & Fig. 3(b), DOI `10.3390/pr14040721` (OA) | `measured` |
| 28 nm HKMG SONOS 85 °C lifetime (−400 mV) | T-model 13.8 yr; Arrhenius 471.5 yr ($E_a = 1.281$ eV) | T-model 14.2 yr; Arrhenius 402.7 yr ($E_a = 1.273$ eV) | Yu et al. 2026, Fig. 5 (OA) | `measured` |
| 28 nm HKMG SONOS bake curves (200–275 °C) | Mean RMS 4.69 mV (3.0–6.2 mV out of 750 mV) | Measured $V_{SP}(t)$ curves (declared 3-param trap-band fit: $E_t \in [1.13, 1.77]$ eV, $\nu_{th} = 10^{8.01}$ Hz) | Yu et al. 2026, Fig. 3(a) (OA) | `measured` |
| HfO$_2$ FeFET memory window vs $t_{FE}$ | 0.895 / 1.790 / 2.685 V (5 / 10 / 15 nm) | ~0.85 / 1.65 / 2.45 V (max diff 9.6%, zero fit); ideal $2 E_c t_{FE}$ = 1.0 / 2.0 / 3.0 V | Li et al., *Electronics* 2026, Fig. 7(b), DOI `10.3390/electronics15061274` (OA) | `simulated(Preisach-MVS)` + `analytic` |

### Validation figures

![FN analytic comparison](../figures/memory/fig1_fn_current.png)

*FN current compared with the analytic Fowler–Nordheim formula. Maximum relative error: 0.*

![Floating-gate write transient](../figures/memory/fig2_fg_write_kolodny_fig4.png)

*Floating-gate write transients at 5–25 V (lines) compared with Kolodny et al. 1986, Fig. 4 (circles). RMS error: 0.008–0.22 V.*

![Floating-gate programming slope](../figures/memory/fig3_fg_program_measured_fig6a.png)

*Slope-only comparison with the measured programming curve of Kolodny et al. 1986, Fig. 6(a): 1.36 V/dec versus 1.48 V/dec (relative error 8.1%). Absolute threshold voltages are not compared.*

![ISPP threshold steps](../figures/memory/fig4_fg_ispp.png)

*ISPP threshold-voltage steps compared with the analytic expectation of 0.500 V per pulse. Final-step error: at most 0.000014 V for pulse widths of 0.1 and 1 ms.*

![SONOS retention](../figures/memory/fig5_sonos_retention_yu2026.png)

*SONOS retention compared with Yu et al. 2026. Left: fitted bake curves against measured data, mean RMS error 4.69 mV. Right: T-model lifetime at 85 °C is 13.8 years versus 14.2 years (error −3.2%); the Arrhenius extrapolation gives 471.5 years versus 402.7 years (+17.1%).*

![FeFET memory window](../figures/memory/fig6_fefet_preisach_li2026.png)

*FeFET Preisach hysteresis and memory window compared with Li et al. 2026, Fig. 7(b), and the ideal analytic window. Maximum difference from Li et al. without fitting: 9.6%.*

![2D MOSFET readout](../figures/memory/fig8_readout_mosfet.png)

*2D MOSFET readout threshold shifts compared with the analytic relation between interface charge and threshold voltage. Maximum absolute error: 1.63 mV.*

## 3. Unvalidated Items & Causes (Excluded from Published Outputs)

Written only with `--unvalidated` to `results/unvalidated/memory/`:

- **TAHOS / HfSiO$_x$ charge-trap P/E transients (Lin & Yang, *Materials* 2015, Fig. 4a–b, DOI `10.3390/ma8085112`, OA):** Untuned Si$_3$N$_4$ FN parameters predict +6.87 V at 1 s (+16 V) vs measured +2.80 V, and −0.14 V at 1 s (−15 V) vs measured −2.20 V. Cause: the HfSiO$_x$ trapping layer has lower saturation trap density, a different erase barrier, and blocking-oxide leakage not yet calibrated in `SonosCell`.
- **Classic SiO$_2$/Si$_3$N$_4$/SiO$_2$ SONOS multi-$V_{pgm}$ P/E speed curves:** Model sweeps are available (`SonosCell.program_speed_vs_vpgm`), but an open-access measured multi-$V_{pgm}$ planar Si$_3$N$_4$ SONOS dataset with full ONO thicknesses was not available; see paywalled references below.
- **Floating-gate NOR CHE quantitative magnitude:** Self-limiting S-curve shape and drain-bias acceleration match the Tam–Ko–Hu / Hasler et al. (2016) physical behavior, but absolute $\eta_{CHE}$ and $l_{pinch}$ require process-specific calibration against measured NOR flash devices.

## 4. Paywalled Must-Have References (Not Downloaded)

- M. Lenzlinger & E. H. Snow, *J. Appl. Phys.* 40, 278 (1969), DOI `10.1063/1.1657043` — original FN barrier/effective-mass attribution check.
- A. Kolodny et al., *IEEE Trans. Electron Devices* 33, 835 (1986), DOI `10.1109/T-ED.1986.22576` — FLOTOX deep-depletion erase details.
- S. Tam, P.-K. Ko, C. Hu, *IEEE Trans. Electron Devices* 31, 1116 (1984), DOI `10.1109/T-ED.1984.21674` — lucky-electron CHE calibration data.
- M. H. White, D. A. Adams, J. Bu, *IEEE Circuits Devices Mag.* 16(4), 22 (2000), DOI `10.1109/101.857747` — canonical SONOS P/E and retention benchmark.
- H. Bachhofer et al., *J. Appl. Phys.* 89, 2791 (2001), DOI `10.1063/1.1343892` — SONOS multi-$V_{pgm}$ transient programming/erasing curves.
- Y. Wang & M. H. White, *Solid-State Electron.* 49, 97 (2005), DOI `10.1016/j.sse.2004.06.009` — analytical SONOS retention model with trap-to-band tunneling.
- B. De Salvo et al., *IEEE Trans. Device Mater. Reliab.* 4(3), 377 (2004) — original T-model retention formulation.

## 5. Future Work: Array-Level Effects via DTCO Flow

This module covers **single-cell** structure, program/erase/read/retention physics, and cell-level optimization. Array-level phenomena—including floating-gate cell-to-cell parasitic coupling interference, 3D NAND lateral intra-nitride charge spreading, bitline/wordline RC delay, and sense-amplifier read margin—are planned as future work through the **SimTCAD DTCO flow** (compact-model extraction into ngspice/Xyce array circuits).
