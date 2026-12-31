# DTCO Flow: Device TCAD to BSIM4 and ngspice Circuits

SimTCAD provides a first-stage Design-Technology Co-Optimization (DTCO) pipeline that links 2D drift-diffusion device simulation directly to SPICE circuit simulation:

1. **2D Device TCAD** (`simtcad.dtco.tcad_extract`): simulates planar bulk Si NMOS and PMOS devices ($I_D$–$V_G$ at low and high $V_D$, $I_D$–$V_D$ output families, and 1 MHz AC gate $C$–$V$).
2. **BSIM4 Compact-Model Fitting** (`simtcad.dtco.bsim4`): fits an ngspice built-in BSIM4 (`level=54`, version 4.8.2) model card to the 2D TCAD curves using `scipy.optimize.least_squares`.
3. **CMOS Circuit Verification** (`simtcad.dtco.circuits`): simulates a CMOS inverter (DC voltage transfer characteristic and loaded transient delay) and an $N$-stage ring oscillator in batch-mode `ngspice`.

## Explicit Per-Width Scaling

Because 2D TCAD solves per unit gate width, all extracted currents are stored in **A/cm** and capacitances in **F/cm**. When mapping to a SPICE transistor of physical width $W$ (in meters), SimTCAD applies the explicit conversion:

```math
I_D\,[\text{A}] = I_{D,\text{2D}}\,[\text{A/cm}] \times (100\,W), \qquad C_{gg}\,[\text{F}] = C_{gg,\text{2D}}\,[\text{F/cm}] \times (100\,W)
```

During fitting, ngspice evaluates a reference width ($W = 10\,\mu\text{m}$) and divides back by $100\,W$ so residuals are compared directly in A/cm and F/cm.

## Command-Line Interface

```bash
# 1. Simulate the built-in 1 um CMOS preset and fit BSIM4 model cards
simtcad dtco fit preset -o results/dtco

# Or fit from an existing directory containing dataset_nmos.json / dataset_pmos.json
simtcad dtco fit results/dtco -o results/dtco

# 2. Run CMOS inverter VTC, transient delay, and an N-stage ring oscillator
simtcad dtco ring --stages 5 --models-dir results/dtco --vdd 1.8 --wn-um 2.0 --wp-um 4.0 --l-um 1.0 --cload-ff 10.0
```

(`simtcad dtco ...` is an equivalent alias.)

## Reference 1 um Planar Bulk CMOS Results

### Device Setup (SimTCAD 2D)

- Gate length $L_g = 1.0\,\mu\text{m}$, gate oxide $t_{ox} = 15\text{ nm}$ ($\varepsilon_{ox} = 3.9$), junction depth $x_j = 0.15\,\mu\text{m}$, $T = 300\text{ K}$.
- Channel doping $N_{\text{sub}} = 10^{17}\text{ cm}^{-3}$, S/D doping $N_{\text{SD}} = 10^{19}\text{ cm}^{-3}$, Canali field-dependent mobility with SRH recombination.
- Dual-polysilicon gates: $n^+$ poly for NMOS (`workfunction_shift = -0.56 V`, extracted $V_{th} = +0.621\text{ V}$, $SS = 90.0\text{ mV/dec}$); $p^+$ poly for PMOS (`workfunction_shift = +0.56 V`, extracted $V_{th} = -0.628\text{ V}$, $SS = 90.0\text{ mV/dec}$).

**Internal check (unvalidated):** The BSIM4 parameters below are fitted to SimTCAD's own 2D curves. The fitting errors measure consistency between these two models; the fitted compact model has not been validated against published literature or measurements.

### Fitted BSIM4 Parameters (`level=54`, `version=4.8.2`)

`TOXE = 1.5e-8 m` and `NDEP = 1.0e17 cm^-3` are fixed directly from the TCAD structure; the remaining 9 parameters are fitted against the 2D $I_D$–$V_G$ ($|V_D| = 0.05\text{ V}, 1.8\text{ V}$) and $I_D$–$V_D$ ($|V_G| = 0.8\text{--}1.8\text{ V}$) curves:

| Parameter | Units | Role | NMOS | PMOS |
|---|---|---|---|---|
| `TOXE` (fixed) | m | Electrical oxide thickness | `1.50e-8` | `1.50e-8` |
| `NDEP` (fixed) | cm⁻³ | Channel doping | `1.00e17` | `1.00e17` |
| `VTH0` | V | Long-channel threshold voltage | `+0.4425` | `-0.4577` |
| `K1` | V¹/² | Body-effect coefficient | `1.131` | `0.9351` |
| `U0` | m²/(V·s) | Low-field mobility | `0.07546` | `0.02769` |
| `UA` | m/V | Vertical-field mobility degradation | `9.88e-10` | `7.61e-11` |
| `VSAT` | m/s | Saturation velocity | `1.207e5` | `1.456e5` |
| `RDSW` | Ω·µm | Parasitic S/D resistance per width | `0.050` | `0.0009` |
| `NFACTOR` | — | Subthreshold swing factor | `1.042` | `1.013` |
| `ETA0` | — | DIBL coefficient | `8.27e-7` | `3.18e-5` |
| `PCLM` | — | Channel-length modulation | `0.200` | `0.340` |

### Fit Quality vs. 2D SimTCAD — Internal Check, Unvalidated

| Device | RMS $\log_{10}|I_D|$ (all) | RMS $\log_{10}|I_D|$ (low / high $V_D$) | RMS linear $I_D$ | $I_D$–$V_D$ RMS (% of $I_{\max}$) | Gate C–V RMS (unfitted, `CAPMOD=2`) |
|---|---|---|---|---|---|
| NMOS | 0.108 dec | 0.062 / 0.139 dec | 2.35e-3 A/cm (0.37%) | 0.41% | 4.39% |
| PMOS | 0.155 dec | 0.059 / 0.212 dec | 1.43e-3 A/cm (0.45%) | 0.50% | 4.48% |

### CMOS Inverter and Ring Oscillator Verification

Using the fitted BSIM4 models in `ngspice-44.2` with $V_{DD} = 1.8\text{ V}$, $W_n = 2\,\mu\text{m}$, $W_p = 4\,\mu\text{m}$, $L = 1\,\mu\text{m}$, and per-stage load $C_{\text{load}} = 10\text{ fF}$:

1. **Inverter Switching Threshold ($V_M$) vs. Analytic Expressions**:
   - Simulated $V_M = 0.926\text{ V}$ ($V_{IL} = 0.87\text{ V}$, $V_{IH} = 0.97\text{ V}$, $NML = 0.87\text{ V}$, $NMH = 0.83\text{ V}$, peak DC gain $= 67.2$).
   - Classical textbook long-channel square-law estimate (balancing saturation currents with $r = \sqrt{k_n/k_p}$, as in Sedra & Smith / Rabaey et al.): $V_{M,\text{sq}} = 0.876\text{ V}$ (difference $+49.5\text{ mV}$, **2.75% of $V_{DD}$**).
   - Velocity-saturated textbook estimate (Rabaey et al., Ch. 5): $V_{M,\text{vsat}} = 0.945\text{ V}$ (difference $-19.0\text{ mV}$, **1.06% of $V_{DD}$**). The simulated $V_M$ lies cleanly between the pure square-law and velocity-saturated limits.

2. **Ring Oscillator Frequency vs. $f = 1 / (2 N t_{pd})$**:
   - Measured FO1 + $C_{\text{load}}$ inverter propagation delay (stage 3 of a 4-stage chain): $t_{pHL} = 446.4\text{ ps}$, $t_{pLH} = 427.4\text{ ps}$, $t_{pd} = 436.9\text{ ps}$.
   - **5-stage RO**: simulated $f_{\text{osc}} = 228.34\text{ MHz}$ ($t_{pd,\text{RO}} = 437.9\text{ ps}$) vs. analytic $1/(2 \cdot 5 \cdot t_{pd}) = 228.87\text{ MHz}$ (**0.23% error**).
   - **11-stage RO**: simulated $f_{\text{osc}} = 103.76\text{ MHz}$ ($t_{pd,\text{RO}} = 438.1\text{ ps}$) vs. analytic $1/(2 \cdot 11 \cdot t_{pd}) = 104.03\text{ MHz}$ (**0.26% error**).

![CMOS Inverter and Ring Oscillator](../figures/dtco/cmos_inverter_ro.png)

## Scope and Future Work

- The current extraction fits $V_{BS} = 0$ room-temperature ($300\text{ K}$) characteristics; body-bias and multi-temperature fitting are planned next.
- Compact models beyond ngspice's built-in BSIM4—such as **BSIM-CMG** (for FinFET/GAA) and **ASM-HEMT** (for GaN HEMT) compiled via **OpenVAF**—are future work. Users will obtain Compact Model Coalition (CMC) Verilog-A source files directly under their respective license terms.


## Parasitics: Overlap, Junction, Contact Resistance and Wire RC

The baseline cards leave `RDSW` near zero because the TCAD source/drain contacts are ideal, set `CGSO = CGDO = CGBO = 0`, and do not specify junction capacitance. The parasitic step extracts these terms from TCAD C–V and from an analytic contact model, then reruns the inverter and ring oscillator.

```bash
# Extract overlap, junction and series resistance; write <pol>_bsim4_parasitics.json
simtcad dtco parasitics --models-dir results/dtco --overlap-um 0.10 --rho-c 1e-7

# Inverter and ring oscillator with device parasitics and a 20 um wire pi-model
simtcad dtco ring --stages 5 --models-dir results/dtco --parasitics --wire-length-um 20
simtcad dtco ring --stages 11 --models-dir results/dtco --parasitics --wire-length-um 0
```

`--parasitics` loads the parasitic cards, emits `AS/AD/PS/PD` from the S/D extension length (`--sd-length-um`, default 0.5 um), and inserts a wire pi-model when `--wire-length-um` is positive. `--wire-r-ohm-um` and `--wire-c-ff-um` override the wire defaults.

### Overlap and fringing capacitance

The preset box source/drain edges coincide with the gate edges, so the baseline device has only fringing capacitance. A gate-to-S/D overlap of $L_{ov} = 0.10\,\mu\text{m}$ is added by extending the box source/drain under the gate. $C_{gs} = -C(\text{gate},\text{source})$ is taken in accumulation ($V_D = V_S = V_B = 0$).

| Quantity | Value | Reference | Error |
|---|---|---|---|
| Plate overlap $\varepsilon_{ox} L_{ov}/t_{ox}$ | 2302 fF/cm | analytic | — |
| TCAD increment at $\|V_G\| = 3$ V | 2024 fF/cm | vs plate | −12.1% |
| TCAD increment at $\|V_G\| = 2$ V | 2197 fF/cm | vs plate | −4.6% |
| No-overlap fringing at $\|V_G\| = 3$ V | 634 fF/cm | BSIM4 outer fringe 730 fF/cm | −13.2% |
| No-overlap fringing at $\|V_G\| = 2$ V | 756 fF/cm | BSIM4 outer fringe 730 fF/cm | +3.6% |
| `CGSO = CGDO` at $\|V_G\| = 2$ V | $2.223\times10^{-10}$ F/m | vs plate $2.302\times10^{-10}$ F/m | −3.4% |

`CGSO` is chosen at $\|V_G\| = 2$ V so that the BSIM4 accumulation $C_{gs}$ equals the TCAD value (2953.0 fF/cm for both). `CGBO = 0` because the 2D cross-section has no width-edge capacitance. `CGSL/CGDL` are not fitted: $C_{gs}$ keeps rising toward $V_G = 0$ as the surface leaves strong accumulation, which a bias-independent overlap term does not represent. NMOS and PMOS give the same overlap capacitance.

### Junction capacitance

The source/drain-to-body capacitance $C_{sb} = -C(\text{source},\text{bulk})$ is swept in reverse bias for $L_{sd} = 0.5, 1.0, 2.0\,\mu\text{m}$. A linear fit $C(L_{sd}) = C_j L_{sd} + C_{jsw,\text{eff}}$ separates the area and sidewall parts.

| Parameter | Extracted | Analytic check |
|---|---|---|
| `CJ` | $9.272\times10^{-4}$ F/m² | $C_{j0} = \sqrt{q\varepsilon N/(2V_{bi})} = 9.288\times10^{-4}$ F/m² |
| TCAD area capacitance at $V_r = 0$ | $8.854\times10^{-8}$ F/cm² | −4.68% vs analytic $C_{j0}$ |
| `PB` | 0.967 V | $V_{bi} = 0.952$ V |
| `MJ` | 0.494 | abrupt junction 0.5 |
| `CJSW` | $2.736\times10^{-10}$ F/m | 2D gate-facing sidewall only |
| `PBSW` | 0.764 V | — |
| `MJSW` | 0.604 | — |

Area fit RMS is 5.0% and sidewall fit RMS is 3.4%. ngspice BSIM4 uses the source/drain-specific names `cjs/cjd`, `mjs/mjd`, `pbs/pbd`, `cjsws/cjswd`, `mjsws/mjswd` and `pbsws/pbswd`; the unsuffixed names are ignored. The netlist instances carry `AS = AD = W L_{sd}` and `PS = PD = W`. `PS` counts only the gate-facing sidewall of the 2D cross-section.

The baseline card is not free of junction capacitance: ngspice BSIM4 supplies nonzero default junction capacitances when these parameters are omitted. The parasitic card replaces those defaults with the extracted values.

### Contact and series resistance

The contact is described by the transmission-line model, tagged analytic:

```math
L_T = \sqrt{\rho_c/R_{sh}}, \qquad R_c = \frac{\sqrt{\rho_c R_{sh}}}{W}\coth\!\left(\frac{L_c}{L_T}\right)
```

with silicide specific contact resistivity $\rho_c = 1\times10^{-7}\,\Omega\,\text{cm}^2$, contact length $L_c = 0.30\,\mu\text{m}$, and the sheet resistance of the $x_j = 0.15\,\mu\text{m}$, $10^{19}\,\text{cm}^{-3}$ diffusion from the Caughey–Thomas mobility. The diffusion between the contact edge and the gate edge is added, and `RDSW` $= (R_s + R_d) W$ with $W$ in µm.

| Device | $R_{sh}$ (Ω/sq) | $L_T$ (µm) | $R_c$ (Ω·µm) | $R_{ext}$ (Ω·µm) | Analytic `RDSW` (Ω·µm) |
|---|---|---|---|---|---|
| NMOS | 404.1 | 0.157 | 66.4 | 80.8 | 294.5 |
| PMOS | 575.7 | 0.132 | 77.5 | 115.1 | 385.3 |

The parasitic cards use these analytic `RDSW` values. A refit of `RDSW` alone to the TCAD I–V with lumped $R_s = R_d$ is weakly constrained and is stored under `results/unvalidated/dtco_parasitics/`.

### Wire RC

Each stage can be followed by a pi-model: series $R_w = r' L$ and $C_w/2$ at each end. Defaults are $L = 20\,\mu\text{m}$, $r' = 0.10\,\Omega/\mu\text{m}$ and $c' = 0.20\,\text{fF}/\mu\text{m}$, so $R_w = 2\,\Omega$ and $C_w = 4\,\text{fF}$. The capacitance 0.2 fF/µm is the rule-of-thumb value for minimum-pitch wires in Rabaey, Chandrakasan and Nikolić, *Digital Integrated Circuits: A Design Perspective*, 2nd ed., 2003, Ch. 4. The resistance 0.10 Ω/µm corresponds to a local Cu line of about $0.4\times0.5\,\mu\text{m}$ with an effective resistivity near $2.0\times10^{-8}\,\Omega\,\text{m}$.

### Inverter and ring oscillator

$V_{DD} = 1.8$ V, $W_n = 2\,\mu\text{m}$, $W_p = 4\,\mu\text{m}$, $L = 1\,\mu\text{m}$, $C_{load} = 10$ fF.

| Case | $V_M$ (V) | $t_{pd}$ (ps) | 5-stage RO (MHz) | vs $1/(2Nt_{pd})$ | 11-stage RO (MHz) | vs $1/(2Nt_{pd})$ |
|---|---|---|---|---|---|---|
| No parasitics | 0.9256 | 437.0 | 228.30 | 0.23% | 103.61 | 0.39% |
| Device parasitics | 0.9257 | 497.9 | 200.10 | 0.37% | 90.81 | 0.53% |
| Device + 20 µm wire | 0.9257 | 559.2 | 178.35 | 0.27% | 80.94 | 0.43% |

Device parasitics lower the 5-stage frequency by 12.3% and the 11-stage frequency by 12.4%. Adding the 20 µm wire lowers them by 21.9% relative to the case without parasitics. $V_M$ is unchanged.

Elmore comparison uses the average small-signal load $C_{out} + C_{in} + C_{load}$ (+ wire capacitance). Relative to no parasitics, the capacitance ratio is 1.101 for device parasitics and 1.242 with the wire, while the $t_{pd}$ ratios are 1.139 and 1.280 (about 3.4% and 3.0% higher than the capacitance ratios). From device parasitics to device plus wire, the capacitance ratio is 1.127 and the delay ratio is 1.123 (−0.4%). The series wire resistance is only 2 Ω, negligible beside the inverter on-resistance of order 20 kΩ, so the wire acts mainly as added capacitance.

![Overlap and junction C-V](../figures/dtco/parasitics_cv.png)

![Parasitic inverter and ring oscillator](../figures/dtco/parasitics_circuits.png)
