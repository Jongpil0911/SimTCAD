# Superjunction (SJ) Power Devices and Field-Stop IGBT in SimTCAD

All models, device structures, and validation benchmarks in this module are implemented clean-room from original peer-reviewed literature (see `docs/refs/igbt_sj.bib`). No commercial TCAD manuals, decks, or benchmark outputs are used.

## 1. Superjunction (SJ) Power Diode / Unipolar Cell (`simtcad.device.superjunction`)

### 1.1 Structure and Charge-Imbalance Formulation
- **Periodic half-cell**: `build_superjunction_diode_2d` models a vertical alternating $n$/$p$-pillar drift region of thickness $L_d$ between a bottom $n^+$ substrate and top $p^+$ anode, using mirror symmetry (zero-flux Neumann boundaries) at the centers of adjacent $p$- and $n$-pillars ($x=0$ and $x=W_p$, full pitch $= 2 W_p$).
- **Charge imbalance parameter**:
```math
\delta = \frac{Q_n - Q_p}{Q_0}, \qquad N_n = N_0\left(1 + \frac{\delta}{2}\right), \quad N_p = N_0\left(1 - \frac{\delta}{2}\right)
```
- **2D Breakdown Extraction**:
  - Reverse-bias electrostatics are solved on `DeviceSolver2D`'s exact FVM mesh via a convex-energy 2D nonlinear Poisson solver (`solve_reverse_poisson_2d`, flat quasi-Fermi levels $\phi_p = V_{\text{anode}}, \phi_n = V_{\text{cathode}}$), verified against full 2D drift-diffusion to $< 3.2\times 10^{-8}$ relative potential error at $V_R = 25\text{ V}$.
  - Breakdown voltage $BV$ is extracted where the maximum Van Overstraeten--de Man (1970) ionization integral along traced **2D electric field lines** reaches $I = 1$. Tracing true 2D field lines is essential: integrating $|\mathbf{E}|$ vertically along the $p$/$n$ pillar boundary falsely integrates the lateral depletion field over the full drift length.
- **2D Unipolar Specific On-Resistance**:
  - `build_superjunction_unipolar_cell_2d` and `extract_sj_ron_sp` solve 2D forward electron conduction through the $n$-pillar with Caughey--Thomas mobility and self-consistent zero-bias $p$/$n$ lateral depletion pinching.

### 1.2 Literature Validation Summary
1. **$BV(\delta)$ Charge-Imbalance Bell Curve** ($L_d = 40\;\mu\text{m}$; Fig. 1):
   - For $N_0 = 5\times 10^{15}\text{ cm}^{-3}, W_p = 5\;\mu\text{m}$ ($Q_{\text{lat}} = 1.25\times 10^{12}\text{ cm}^{-2}$), $BV$ peaks at $711.5\text{ V}$ at $\delta = 0$ (within $3.9\%$ of the 1D uniform-field analytic value $740.6\text{ V}$) and drops to $237.5\text{ V}$ ($\delta=-30\%$) and $223.8\text{ V}$ ($\delta=+30\%$), reproducing the Shenoy et al. (1999) / Fujihira (1997) bell curve.
   - Increasing doping to $N_0 = 1\times 10^{16}\text{ cm}^{-3}$ while halving pillar width to $W_p = 2.5\;\mu\text{m}$ maintains peak $BV = 715.1\text{ V}$ at $\delta=0$ while narrowing the charge-balance tolerance window by $\approx 2\times$ ($324.7\text{ V}$ at $\delta=+10\%$).
   - Violating Fujihira's lateral charge limit ($N_0 = 1\times 10^{16}\text{ cm}^{-3}, W_p = 5\;\mu\text{m} \implies Q_{\text{lat}} = 2.5\times 10^{12}\text{ cm}^{-2}$) causes premature lateral breakdown at $BV = 78.8\text{ V}$.
2. **$R_{\text{on,sp}}$ vs. $BV$ Trade-off** (Fig. 2):
   - At $L_d = 40\;\mu\text{m}$: $W_p = 5\;\mu\text{m}$ achieves $BV = 711.5\text{ V}, R_{\text{on,sp}} = 8.72\text{ m}\Omega\cdot\text{cm}^2$ (**$9.3\times$** below the 1D Si Baliga limit of $81.33\text{ m}\Omega\cdot\text{cm}^2$, vs. Fujihira 1997 limit $8.14\text{ m}\Omega\cdot\text{cm}^2$); $W_p = 2.5\;\mu\text{m}$ achieves $BV = 715.1\text{ V}, R_{\text{on,sp}} = 4.94\text{ m}\Omega\cdot\text{cm}^2$ (**$16.7\times$** below 1D Si).
   - At $L_d = 55\;\mu\text{m}, W_p = 2.5\;\mu\text{m}$: $BV = 880.1\text{ V}, R_{\text{on,sp}} = 6.79\text{ m}\Omega\cdot\text{cm}^2$ (**$20.4\times$** below 1D Si).

![Superjunction on-resistance and breakdown trade-off](figures/igbt_sj/fig2_sj_ron_bv_tradeoff.png)

*Superjunction specific on-resistance versus breakdown voltage compared with published silicon limits. At Ld = 40 µm and Wp = 5 µm, the simulated 8.72 mΩ·cm² is 7.1% above the Fujihira (1997) limit of 8.14 mΩ·cm².*

## 2. 2D Field-Stop IGBT (`simtcad.device.igbt`)

### 2.1 Structure and First-Principles Ambipolar Physics
- `build_igbt_2d` constructs a 600 V-class 2D planar Field-Stop (FS) IGBT half-cell ($W_{\text{drift}} = 60\;\mu\text{m}, N_D = 10^{14}\text{ cm}^{-3}$; $4\;\mu\text{m}$ $n$-FS buffer at $10^{16}\text{ cm}^{-3}$; transparent $p^+$ collector at $5\times 10^{17}\text{ cm}^{-3}$; top MOS gate with $t_{\text{ox}} = 60\text{ nm}$, $L_{\text{ch}} = 1.5\;\mu\text{m}$, $n^+$ emitter, and deep $p^+$ anti-latchup well shorted to the emitter contact).
- Under high-level injection ($n \approx p \gg N_D$), the steady-state ambipolar diffusion equation $D_a \frac{d^2 p}{dy^2} = \frac{p}{\tau_{HL}}$ with $D_a = \frac{2 D_n D_p}{D_n + D_p}$, $\tau_{HL} = \tau_n + \tau_p$, and $L_a = \sqrt{D_a \tau_{HL}}$ yields the catenary carrier profile (Hall 1952; Herlet 1968; Hefner & Blackburn 1988):
```math
p(y) = p_0 \frac{\sinh\!\left(\frac{W_B - y}{L_a}\right)}{\sinh\!\left(\frac{W_B}{L_a}\right)} + p_W \frac{\sinh\!\left(\frac{y}{L_a}\right)}{\sinh\!\left(\frac{W_B}{L_a}\right)}
```

### 2.2 Literature Validation Summary
1. **Forward $J_C$--$V_{CE}$ and $V_{CE(\text{sat})}$ Literature Comparison** (Fig. 3a):
   - At $J_C = 100\text{ A/cm}^2$, $V_{GE} = 15\text{ V}$ and $\tau_n=\tau_p=0.1\;\mu\text{s}$ ($\tau_{HL}=0.2\;\mu\text{s}$), $V_{CE(\text{sat})} = 1.655\text{ V}$, which lies within the 600 V FS-IGBT range reported by Laska et al. (ISPSD 2000): $1.3$--$1.7\text{ V}$. This is the only point shown for this comparison.
2. **Conductivity Modulation & Catenary Fit** (Fig. 3b):
   - Drift carrier density reaches $2.6$--$4.5\times 10^{16}\text{ cm}^{-3}$ ($258$--$453\times$ background $N_D = 10^{14}\text{ cm}^{-3}$) and matches the analytic ambipolar catenary profile to **$3.4\%$--$3.7\%$ relative RMSE**.

![FS-IGBT forward characteristics and catenary comparison](figures/igbt_sj/fig3_igbt_forward_and_catenary.png)

*FS-IGBT at 100 A/cm²: VCE(sat) = 1.655 V, within the 1.3–1.7 V range of Laska et al. (2000). The drift-carrier profiles differ from the analytic ambipolar catenary profile by 3.4%–3.7% relative RMSE.*

## 3. Known Limitations & Next Steps
- **SJ MOSFET full channel overhead**: `extract_sj_ron_sp` isolates the 2D SJ drift + lateral-pinching resistance; adding a full planar/trench MOS channel, JFET neck, and substrate resistance will bridge directly to chip-level CoolMOS/MDmesh data (Deboy 1998; Saggio 2000).
- **IGBT turn-off (experimental, unvalidated)**: `simulate_igbt_turnoff` implements a constant-voltage clamped turn-off. Its extracted tail-current decay time does not follow the change in high-injection lifetime, and it has only been exercised at a low collector bias ($V_{CE}=1.5\text{ V}$). It is therefore excluded from the published results and is not run by the default benchmark script; `--experimental-turnoff` writes it only to a separate experimental output directory. High-voltage inductive clamped switching is deferred to Phase 2.
- **Carrier-carrier scattering (CCS)**: At $p \sim 3\times 10^{16}\text{ cm}^{-3}$, electron-hole scattering (Conwell--Weisskopf / Klaassen) slightly lowers ambipolar mobility and raises $V_{CE(\text{sat})}$ by $\sim 0.1$--$0.2\text{ V}$ relative to Caughey--Thomas alone.
