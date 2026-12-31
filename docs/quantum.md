# SimTCAD Quantum Confinement Correction Models

SimTCAD provides a clean-room implementation of 1D self-consistent Schrödinger–Poisson (SP)
and 1D/2D Density-Gradient (DG) quantum confinement models, built exclusively from primary
peer-reviewed literature (see `docs/refs/quantum.bib`).

## 1. Physical Formulation

### 1.1 1D Self-Consistent Schrödinger–Poisson (`simtcad.device.quantum_sp1d`)
- **Hamiltonian**: Symmetrized nonuniform-mesh finite-volume discretization of the variable-mass
  effective-mass Schrödinger equation (Tan, Snider, Chang & Hu, *J. Appl. Phys.* 68, 4071, 1990):
```math
-\frac{\hbar^2}{2 h_k}\left[\frac{1}{m_{k+1/2}}\frac{\psi_{k+1}-\psi_k}{\Delta y_{k+1/2}} - \frac{1}{m_{k-1/2}}\frac{\psi_k-\psi_{k-1}}{\Delta y_{k-1/2}}\right] + E_c(y_k)\psi_k = E_i\psi_k
```
  transformed via $\tilde{\psi}_k = \sqrt{h_k}\psi_k$ into a real symmetric tridiagonal eigenproblem.
- **Multi-valley subband occupancy** (Stern, *Phys. Rev. B* 5, 4891, 1972; Ando, Fowler & Stern, *Rev. Mod. Phys.* 54, 437, 1982):
  - **Si (100)**: $\Delta_2$ ($g_v=2, m_z=0.916\,m_0, m_{d,2\mathrm{D}}=0.190\,m_0$) and $\Delta_4$ ($g_v=4, m_z=0.190\,m_0, m_{d,2\mathrm{D}}=\sqrt{m_l m_t}=0.4172\,m_0$).
  - **Wurtzite GaN/AlGaN**: $\Gamma$ valley ($g_v=1$, spatially varying $m_e(y)$ from Vurgaftman & Meyer 2003).
  - Exact Fermi–Dirac 2D subband population: $N_i = g_v\frac{m_{d,2\mathrm{D}} k_B T}{\pi\hbar^2}\ln(1 + e^{(E_F-E_i)/k_B T})$.
- **Self-consistency**: Damped Newton–Poisson predictor–corrector with local quantum capacitance (Trellakis et al., *J. Appl. Phys.* 81, 7880, 1997).

### 1.2 Density-Gradient Model (`quantum_dg.py`, `quantum_dg2d.py`)
- **Quantum potential** (Ancona & Iafrate, *Phys. Rev. B* 39, 9536, 1989; Wettstein, Schenk & Fichtner, *IEEE TED* 48, 279, 2001):
```math
\Lambda_n = +2 b_n \frac{\nabla^2 \sqrt{n}}{\sqrt{n}} \; [\mathrm{V}], \qquad b_n = \frac{\gamma_n \hbar^2}{12 q m_n^*}
```
  Near a repulsive boundary ($\sqrt{n}\to 0$), $\Lambda_n < 0$, which lowers the effective electron potential $\psi_{\mathrm{eff}} = \psi + \Lambda_n$ (equivalently raises $E_{c,\mathrm{eff}} = E_c - q\Lambda_n$) and pushes the carrier peak into the semiconductor.
- **Carrier density**:
```math
n = N_c \mathcal{F}_{1/2}\!\left(\frac{\psi + \chi + \Lambda_n - \phi_n}{V_T}\right)
```
- **Discretization**: Coupled FVM Newton in $(\psi, s = \sqrt{n/n_{\mathrm{ref}}})$ in 1D, and self-consistent outer Gummel coupling into `DeviceSolver2D` via `E_c0 = E_c0_base - Lambda_n`, `V_n = V_n_base + Lambda_n` in 2D (`SolverConfig(quantum_model="density_gradient")`, default `"none"`).

## 2. Validation Summary (Classical vs 1D SP vs 1D/2D DG)

| Benchmark | Classical (FD) | 1D SP (exact) | 1D DG ($\gamma_n=1.0$) | 2D DG ($\gamma_n=1.0$) |
|---|---:|---:|---:|---:|
| Infinite square well ($n=1,2,3$) | — | rel. err $2.1\times 10^{-5}$–$1.9\times 10^{-4}$ | — | — |
| Triangular well $E_0$ (Airy $a_1$) | — | 0.059675 eV (0.024% err) | — | — |
| Si(100) MOS $n_s$ ($t_{\mathrm{ox}}=3\,$nm, $V_g=1.5\,$V) | $8.733\times 10^{12}\,\mathrm{cm}^{-2}$ | $7.749\times 10^{12}$ | $7.668\times 10^{12}$ (−1.04%) | — |
| Si(100) MOS centroid / peak | 0.718 nm / 0.00 nm | 1.819 nm / 1.00 nm | 1.958 nm / 1.17 nm | — |
| Si(100) MOS $\Delta V_{\mathrm{th}}$ / $\Delta\mathrm{EOT}$ ($t_{\mathrm{ox}}=2\,$nm) | 0 mV / 0 nm | +32.1 mV / +0.213 nm | +33.3 mV / +0.234 nm | — |
| Si(100) MOS $\Delta V_{\mathrm{th}}$ / $\Delta\mathrm{EOT}$ ($t_{\mathrm{ox}}=3\,$nm) | 0 mV / 0 nm | +32.6 mV / +0.246 nm | +33.8 mV / +0.274 nm | +34.0 mV |
| Al$_{0.25}$Ga$_{0.75}$N/GaN 2DEG $n_s$ ($V_g=0\,$V) | $9.893\times 10^{12}\,\mathrm{cm}^{-2}$ | $9.878\times 10^{12}$ | $9.850\times 10^{12}$ (−0.28%) | — |
| Al$_{0.25}$Ga$_{0.75}$N/GaN centroid / peak | 1.270 nm / 0.00 nm | 1.329 nm / 0.70 nm | 1.394 nm / 0.50 nm | — |
| p-GaN HEMT $V_{\mathrm{th}}$ ($V_d=0.05\,$V) | 1.059 V (1D) / 1.072 V (2D) | 1.083 V (+24.7 mV) | 1.080 V (+21.0 mV) | 1.092 V (+20.7 mV) |

## 3. p-GaN HEMT $V_{\mathrm{th}}$ Analysis
On the p-GaN HEMT deck ($x_{\mathrm{Al}}=0.16, t_{\mathrm{bar}}=14\,$nm, $V_d=0.05\,$V), quantum confinement raises $V_{\mathrm{th}}$ by **+20.7 mV** in 2D DG (from 1.072 V to 1.092 V), closely matching the 1D DG (+21.0 mV) and 1D SP (+24.7 mV) continuum limits.

## 4. Figures (`results/quantum/`)

![Quantum Si inversion profile](figures/quantum/fig1_si_mos_profile.png)

*Si(100) inversion profile from Schrödinger–Poisson and density-gradient models. The 1D density-gradient sheet density differs from Schrödinger–Poisson by −1.04% at 3 nm oxide.*

![Quantum Si C-V and threshold shifts](figures/quantum/fig2_si_mos_cv_vth.png)

*Si MOS C–V and threshold shifts. At 3 nm oxide, the threshold shift is +32.6 mV (1D Schrödinger–Poisson), +33.8 mV (1D density gradient), and +34.0 mV (2D density gradient), a maximum difference of 1.4 mV.*

![Quantum GaN 2DEG profile](figures/quantum/fig3_gan_2deg_profile.png)

*AlGaN/GaN 2DEG profile. The 1D density-gradient sheet density differs from Schrödinger–Poisson by −0.28%.*

- `fig1_si_mos_profile.png`: Si(100) inversion profile, centroid shift, and SP/DG band edges.
- `fig2_si_mos_cv_vth.png`: Si(100) C–V, EOT increase, and $V_{\mathrm{th}}$ shift ($t_{\mathrm{ox}}=2, 3\,$nm).
- `fig3_gan_2deg_profile.png`: AlGaN/GaN 2DEG profile, peak shift, and $\Gamma$-valley subbands.
- `fig4_pgan_hemt_vth.png`: p-GaN HEMT 1D vertical cut and 2D transfer curve comparing classical, Schrödinger–Poisson, and density-gradient models.

## 5. Known Gaps / Phase 2 Roadmap
- Hole density-gradient ($\Lambda_p$) for p-MOS and p-GaN gate hole confinement.
- Fully coupled 2D Newton Jacobian for $(\psi, n, p, \Lambda_n)$ (current 2D integration uses outer Gummel iteration, which slows down under strong forward gate injection $V_g \ge 1.8\,$V in p-GaN HEMTs).
- Finite oxide barrier penetration (Robin BC) and 3D / Rust engine support.
- Deck syntax parsing for `eQuantumPotential` / `DensityGradient` keywords in triage/converter.
