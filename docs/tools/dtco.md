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
