# SimTCAD FinFET and Gate-All-Around (GAA) Devices

SimTCAD provides clean-room 3D structure generators, primary-literature electrostatic scaling
models, and 2D cross-section quantum confinement solvers (Schrödinger–Poisson and Density-Gradient)
for **Tri-Gate FinFET** and **Gate-All-Around (GAA) nanosheet / cylindrical nanowire** MOSFETs.
All equations and benchmarks are drawn strictly from peer-reviewed primary literature
(`docs/refs/finfet.bib`).

## 1. Structure Generators (`simtcad.geom.finfet`)

- **`build_finfet_3d(...)`**: SOI Tri-Gate n-FinFET on a 3D non-uniform tensor-product `Mesh3D`.
  - Silicon fin ($W_{\mathrm{fin}} \times H_{\mathrm{fin}}$) on buried oxide ($t_{\mathrm{box}}$),
    wrapped on top and both sidewalls by gate oxide (EOT = $t_{\mathrm{ox}}$) and a 3-sided gate
    electrode over $x \in [L_{\mathrm{sd}}, L_{\mathrm{sd}} + L_g]$.
  - Undoped / lightly p-doped channel ($N_a = 10^{15}\,\mathrm{cm}^{-3}$) and heavily doped
    $n^+$ source/drain ($N_d = 10^{20}\,\mathrm{cm}^{-3}$), mid-gap metal gate default ($\Phi_{ms} = 0$).
- **`build_gaa_3d(...)`**: Gate-All-Around n-MOSFET supporting:
  - `shape="nanosheet"` / `"rectangular"`: $W_{\mathrm{ch}} \times H_{\mathrm{ch}}$ silicon
    channel wrapped on all 4 sides by gate oxide and gate electrode.
  - `shape="cylindrical"`: circular nanowire of diameter $D = W_{\mathrm{ch}}$ with circular
    silicon core ($r \le R$) and concentric outer gate shell ($r \ge R + t_{\mathrm{ox}}$).
- **`build_xsec_2d(...)`**: Transverse 2D $(z, y)$ cross-section `Mesh2D` for FinFET,
  rectangular GAA, and cylindrical GAA quantum confinement analysis.

## 2. Analytic Electrostatic Scaling (`simtcad.device.finfet_analytic`)

Natural (scale) lengths implemented from primary literature:
- **Double-Gate** (Yan, Ourmazd & Lee, *IEEE TED* 1992; Suzuki et al., *IEEE TED* 1993):
  $$\lambda_{\mathrm{DG,Yan}} = \sqrt{\frac{\varepsilon_{\mathrm{Si}}}{2\varepsilon_{\mathrm{ox}}} t_{\mathrm{Si}} t_{\mathrm{ox}}}, \qquad
    \lambda_{\mathrm{DG,Suzuki}} = \sqrt{\frac{\varepsilon_{\mathrm{Si}}}{2\varepsilon_{\mathrm{ox}}} t_{\mathrm{Si}} t_{\mathrm{ox}} \left(1 + \frac{\varepsilon_{\mathrm{ox}} t_{\mathrm{Si}}}{4\varepsilon_{\mathrm{Si}} t_{\mathrm{ox}}}\right)}$$
- **Cylindrical GAA** (Auth & Plummer, *IEEE EDL* 1997, Eq. 5):
```math
\lambda_{\mathrm{GAA,cyl}} = \sqrt{\frac{2\varepsilon_{\mathrm{Si}} D^2 \ln(1 + 2 t_{\mathrm{ox}}/D) + \varepsilon_{\mathrm{ox}} D^2}{16\varepsilon_{\mathrm{ox}}}}
```
- **Tri-Gate FinFET & Rectangular GAA** (Lee, Yun, Yu, Park & Colinge, *Solid-State Electron.* 2007):
  $$\frac{1}{\lambda_{\mathrm{TG}}^2} = \frac{1}{\lambda_{\mathrm{DG}}(W_{\mathrm{fin}})^2} + \frac{1}{\lambda_{\mathrm{SG}}(H_{\mathrm{fin}})^2}, \qquad
    \frac{1}{\lambda_{\mathrm{GAA,rect}}^2} = \frac{1}{\lambda_{\mathrm{DG}}(W)^2} + \frac{1}{\lambda_{\mathrm{DG}}(H)^2}$$

For $W = 10\,\mathrm{nm},\; t_{\mathrm{ox}} = 1.5\,\mathrm{nm}$ ($H_{\mathrm{fin}} = 20\,\mathrm{nm}$ for FinFET):
$\lambda_{\mathrm{GAA,cyl}} = 4.01\,\mathrm{nm} < \lambda_{\mathrm{GAA,rect}} = 4.18\,\mathrm{nm} < \lambda_{\mathrm{TG}} = 5.02\,\mathrm{nm} < \lambda_{\mathrm{DG,Suzuki}} = 5.92\,\mathrm{nm}$.

## 3. 3D Electrostatic Validation (SS & DIBL vs. $L_g / \lambda$)

Simulated with `DeviceSolver3D` (Caughey–Thomas mobility, $V_d = 0.05\,\mathrm{V}$ and $0.8\,\mathrm{V}$, $T = 300\,\mathrm{K}$, current conservation error $< 10^{-14}$):

| Device | $L_g$ (nm) | $\lambda$ (nm) | $L_g / \lambda$ | SS (mV/dec) | DIBL (mV/V) |
|---|---:|---:|---:|---:|---:|
| Tri-Gate FinFET ($10\times 20$ nm) | 10 | 5.02 | 1.99 | 156.4 | 338.1 |
| Tri-Gate FinFET ($10\times 20$ nm) | 15 | 5.02 | 2.99 | 96.9 | 259.0 |
| Tri-Gate FinFET ($10\times 20$ nm) | 20 | 5.02 | 3.98 | 78.8 | 140.5 |
| Tri-Gate FinFET ($10\times 20$ nm) | 30 | 5.02 | 5.98 | 67.6 | 57.4 |
| Tri-Gate FinFET ($10\times 20$ nm) | 45 | 5.02 | 8.96 | 62.4 | 24.4 |
| GAA Nanosheet ($10\times 10$ nm) | 10 | 4.18 | 2.39 | 92.5 | 265.8 |
| GAA Nanosheet ($10\times 10$ nm) | 15 | 4.18 | 3.59 | 74.4 | 119.9 |
| GAA Nanosheet ($10\times 10$ nm) | 20 | 4.18 | 4.78 | 68.0 | 66.7 |
| GAA Nanosheet ($10\times 10$ nm) | 30 | 4.18 | 7.17 | 63.0 | 27.3 |
| GAA Nanosheet ($10\times 10$ nm) | 40 | 4.18 | 9.56 | 61.2 | 17.4 |
| GAA Cylindrical ($D=10$ nm) | 10 | 4.01 | 2.49 | 84.3 | 205.1 |
| GAA Cylindrical ($D=10$ nm) | 15 | 4.01 | 3.74 | 70.3 | 93.3 |
| GAA Cylindrical ($D=10$ nm) | 20 | 4.01 | 4.99 | 65.5 | 50.6 |
| GAA Cylindrical ($D=10$ nm) | 30 | 4.01 | 7.48 | 62.1 | 22.5 |

All three architectures collapse onto a universal $L_g / \lambda$ trend: for $L_g / \lambda \ge 5\text{–}6$
(the Colinge / Lee et al. 2007 design guideline), SS drops below $68\,\mathrm{mV/dec}$ and DIBL below
$60\,\mathrm{mV/V}$; at $L_g / \lambda \approx 9\text{–}10$, SS approaches the $300\,\mathrm{K}$
Boltzmann limit ($59.6\,\mathrm{mV/dec}$), reaching $61.2\text{–}62.4\,\mathrm{mV/dec}$.

## 4. 2D Cross-Section Quantum Confinement (`simtcad.device.quantum_xsec2d`)

Implemented both **2D Multi-Valley Self-Consistent Schrödinger–Poisson** (3 Si $\langle 100\rangle$
valley pairs with 1D subband DOS via $\mathcal{F}_{-1/2}$, Stern 1972) and **Coupled 2D Density-Gradient**
(Ancona & Iafrate 1989, $m^* = 0.19\,m_0$, $\gamma_n = 1.0$) on the transverse cross-section ($t_{\mathrm{ox}} = 1.5\,\mathrm{nm}$):

| Architecture | $W$ (nm) | $\Delta V_{\mathrm{th}}$ 2D SP (mV) | $\Delta V_{\mathrm{th}}$ 2D DG (mV) | Analytic $\Delta E_0/q$ Si $\Delta$ (mV) | $n_{\mathrm{center}}/n_{\max}$ CL $\to$ SP |
|---|---:|---:|---:|---:|---:|
| Tri-Gate FinFET ($H=20$ nm) | 5.0 | 65.9 | 62.7 | 16.4 | 0.11 $\to$ 0.70 |
| Tri-Gate FinFET ($H=20$ nm) | 6.0 | 56.5 | 54.7 | 11.4 | 0.09 $\to$ 0.65 |
| Tri-Gate FinFET ($H=20$ nm) | 8.0 | 47.2 | 46.8 | 6.4 | 0.06 $\to$ 0.57 |
| Tri-Gate FinFET ($H=20$ nm) | 10.0 | 43.5 | 43.2 | 4.1 | 0.04 $\to$ 0.48 |
| Tri-Gate FinFET ($H=20$ nm) | 20.0 | 40.2 | 38.2 | 1.0 | 0.02 $\to$ 0.13 |
| GAA Square ($W\times W$) | 5.0 | 108.7 | 92.6 | 95.6 | 0.16 $\to$ 1.00 |
| GAA Square ($W\times W$) | 6.0 | 89.0 | 82.4 | 66.4 | 0.12 $\to$ 1.00 |
| GAA Square ($W\times W$) | 8.0 | 72.0 | 68.9 | 37.3 | 0.08 $\to$ 0.99 |
| GAA Square ($W\times W$) | 10.0 | 62.6 | 60.8 | 23.9 | 0.06 $\to$ 0.78 |
| GAA Square ($W\times W$) | 20.0 | 47.0 | 44.9 | 6.0 | 0.02 $\to$ 0.12 |

Key physical findings:
- **Volume inversion** (Balestra et al. 1987): at $W = 5\text{–}8\,\mathrm{nm}$ in GAA nanowires,
  classical FD piles electrons into the 4 corners ($n_{\mathrm{center}}/n_{\max} = 0.08\text{–}0.16$),
  whereas both 2D SP and 2D DG merge the inversion layer into a single center peak ($n_{\mathrm{center}}/n_{\max} = 0.99\text{–}1.00$).
- **Width-dependent $\Delta V_{\mathrm{th}}$** (Trivedi & Fossum 2005): for wide bodies ($W = 20\,\mathrm{nm}$),
  surface-field triangular-well confinement produces a baseline $+38\text{–}47\,\mathrm{mV}$ shift;
  as $W$ shrinks to $5\,\mathrm{nm}$, structural confinement ($\propto 1/W^2$) raises $\Delta V_{\mathrm{th}}$
  to $+65.9\,\mathrm{mV}$ (FinFET) and $+108.7\,\mathrm{mV}$ (GAA nanowire). 2D DG matches 2D SP
  within $0.7\%\text{–}5\%$ across FinFETs and $2.9\%\text{–}15\%$ across 2D-confined GAA nanowires.

## 5. Figures (`results/finfet/`, IEEE 300 DPI)

![FinFET and GAA scaling](figures/finfet/fig2_scaling_ss_dibl_vs_lg_lambda.png)

*SS and DIBL scaling compared with the Colinge / Lee et al. 2007 design guideline and the 59.6 mV/dec Boltzmann limit. At Lg/λ of about 9–10, SS is 61.2–62.4 mV/dec, 1.6–2.8 mV/dec above that limit.*

![GAA quantum volume inversion](figures/finfet/fig3_quantum_volume_inversion.png)

*GAA volume inversion compared with the behaviour described by Balestra et al. 1987. For 5–8 nm GAA, 2D DG and 2D SP threshold shifts differ by 2.9%–15%.*

- `fig1_transfer_finfet_gaa.png`: 3D $I_d\text{–}V_g$ transfer curves at $L_g = 20\,\mathrm{nm}$ (FinFET vs. GAA Nanosheet vs. GAA Cylindrical).
- `fig2_scaling_ss_dibl_vs_lg_lambda.png`: Universal SS and DIBL scaling vs. $L_g / \lambda$.
- `fig3_quantum_volume_inversion.png`: 2D electron density maps and mid-height cut at $W = 5\,\mathrm{nm}$ showing volume inversion.
- `fig4_quantum_dvth_vs_width.png`: Quantum $\Delta V_{\mathrm{th}}$ vs. fin/wire width $W$ (2D SP vs. 2D DG vs. analytic $\Delta E_0/q$).

## 6. Known Gaps / Phase 2 Roadmap

- **Full 3D Density-Gradient coupling** inside `DeviceSolver3D` (Phase 1 applies DG/SP on the 2D transverse cross-section to keep 3D solver core diffs at zero).
- **Quasi-ballistic / ballistic transport** (Natori / Lundstrom) for sub-15 nm $L_g$ where drift-diffusion overestimates on-current.
- **High-$\kappa$ / metal-gate stacks** (physical $\mathrm{HfO}_2 + \mathrm{SiO}_2$ interfacial layer rather than equivalent SiO$_2$ EOT) and **parasitic S/D spacer & contact resistance**.
- **Hole quantum confinement** ($p$-FinFET / $p$-GAA) and **orientation-dependent / strained-Si mobility** on $(110)$ fin sidewalls.
- **Self-heating** in thermally isolated SOI fins and stacked nanosheets.
