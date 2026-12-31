# SimTCAD Fermi–Dirac Carrier Statistics Model (`statistics = "fermi"`)

**English** | [한국어](fermi_dirac_ko.md)


This document summarises the physical model, numerical methods, validation results, usage and limitations of SimTCAD's clean-room Fermi–Dirac (FD) carrier statistics implementation. All equations and coefficients are based only on published original papers and semiconductor physics textbooks; no commercial TCAD manual or code was consulted.

---

## 1. Physical background and governing equations

### 1.1 Fermi–Dirac integrals and carrier densities

Assuming parabolic energy bands, the electron and hole densities in thermal and quasi-equilibrium are given by the complete Fermi–Dirac integral of order $j = 1/2$ (Blakemore 1982):

```math
n = N_c F_{1/2}(\eta_n), \qquad p = N_v F_{1/2}(\eta_p)
```

```math
F_j(\eta) = \frac{1}{\Gamma(j+1)} \int_0^\infty \frac{x^j}{1 + \exp(x - \eta)} \, dx, \qquad \frac{dF_{1/2}(\eta)}{d\eta} = F_{-1/2}(\eta)
```

where the reduced quasi-Fermi levels are $\eta_n = (E_{Fn} - E_c)/(k_B T) = (\psi - E_{c0} - \phi_n)/V_T$ and $\eta_p = (E_v - E_{Fp})/(k_B T) = (E_{v0} - \psi + \phi_p)/V_T$. In the non-degenerate limit ($\eta \ll -1$), $F_{1/2}(\eta) \to e^\eta$, which recovers Maxwell–Boltzmann statistics exactly. Conversely, at high doping ($N_D \gtrsim N_c$) or in an AlGaN/GaN 2DEG channel ($N_c \approx 2.24\times 10^{18}\,\mathrm{cm}^{-3}$), the strongly degenerate regime $\eta > 0$ is reached, where the Pauli exclusion principle gives $F_{1/2}(\eta) \ll e^\eta$.

### 1.2 Generalised Einstein relation

Expanding the drift-diffusion current density from the quasi-Fermi level gradient gives (Landsberg 1952; Kroemer 1978):

```math
\mathbf{J}_n = -q \mu_n n \nabla \phi_n = q \mu_n n \nabla(\psi - E_{c0}) - q D_n \nabla n
```

```math
\frac{D_n}{\mu_n V_T} = g_n(\eta_n) \equiv \frac{F_{1/2}(\eta_n)}{F_{-1/2}(\eta_n)} \ge 1
```

In the non-degenerate regime $g_n \to 1$, whereas in the strongly degenerate regime $g_n(\eta_n) \approx \frac{2}{3}\eta_n$, so the diffusion coefficient increases substantially.

### 1.3 $\gamma$-factor modified Scharfetter–Gummel discretisation

To satisfy exact equilibrium preservation and the generalised-Einstein diffusion limit simultaneously, also in degenerate regions and at heterojunctions ($\Delta E_c \ne 0$, $N_{c,u} \ne N_{c,v}$), a degeneracy (activity) factor $\gamma$ is introduced (Lundstrom & Schuelke 1983; Bessemoulin-Chatard 2012; Koprucki & Gärtner 2013):

```math
\gamma_n(\eta_n) = \frac{F_{1/2}(\eta_n)}{e^{\eta_n}} \in (0, 1], \qquad \ln \gamma_n(n) = \ln\!\left(\frac{n}{N_c}\right) - F_{1/2}^{-1}\!\left(\frac{n}{N_c}\right)
```

```math
\frac{d(\ln\gamma_n)}{dn} = \frac{1 - g_n(\eta_n)}{n} \le 0
```

On an arbitrary semiconductor edge $(u, v)$, the modified Scharfetter–Gummel arguments $\delta_n^{\mathrm{FD}}, \delta_p^{\mathrm{FD}}$ are:

```math
\delta_n^{\mathrm{FD}} = \frac{\psi_v - \psi_u + \Delta V_{n,e}}{V_T} + \ln\gamma_n(n_v) - \ln\gamma_n(n_u)
```

```math
\delta_p^{\mathrm{FD}} = \frac{\psi_v - \psi_u + \Delta V_{p,e}}{V_T} - \bigl(\ln\gamma_p(p_v) - \ln\gamma_p(p_u)\bigr)
```

```math
I_{n,uv} = \frac{w_e q \mu_{n,e} V_T}{d_e}\Bigl[B(\delta_n^{\mathrm{FD}})\,n_v - B(-\delta_n^{\mathrm{FD}})\,n_u\Bigr], \qquad I_{p,uv} = \frac{w_e q \mu_{p,e} V_T}{d_e}\Bigl[B(\delta_p^{\mathrm{FD}})\,p_u - B(-\delta_p^{\mathrm{FD}})\,p_v\Bigr]
```

- **Equilibrium preservation:** in equilibrium $\delta_n^{\mathrm{FD}} = \ln(n_v/n_u)$ holds identically, so $I_{n,uv} = 0$ is preserved exactly even for strongly degenerate heterojunctions.
- **Continuum limit:** expanding for $d_e \to 0$, the term $\nabla(\ln\gamma_n) = (1 - g_n)\nabla n / n$ reproduces $D_n = \mu_n V_T g_n(\eta_n)$ exactly.
- **Jacobian consistency:** all analytic partial derivatives such as $\partial I_{n,uv}/\partial n_v = k_n B(\delta_n^{\mathrm{FD}}) + (\partial I_{n,uv}/\partial \delta_n)(d\ln\gamma_n/dn_v)$ are included in the Newton Jacobian; for $u = n/N_c < 10^{-6}$, a Joyce–Dixon series avoids cancellation in $1 - g_n$.

### 1.4 Contact boundary conditions, incomplete ionisation and mass-action consistency

- **Ohmic contact boundary conditions:** at each semiconductor node, $N_v F_{1/2}(\eta_p) - N_c F_{1/2}(\eta_n) + N_D^+(\eta_n) - N_A^-(\eta_p) = 0$ is solved by a scalar Newton iteration to obtain the exact charge-neutral state $(\psi_{\mathrm{eq}}, n_{\mathrm{eq}}, p_{\mathrm{eq}})$.
- **Incomplete ionisation (Blakemore 1962):** the donor/acceptor occupancies are coupled directly to $\eta_n = F_{1/2}^{-1}(n/N_c)$ and evaluated in an overflow-free sigmoid form:
  ```math
  N_D^+ = \frac{N_D}{1 + g_D \exp(\eta_n + E_D / V_T)}, \qquad N_A^- = \frac{N_A}{1 + g_A \exp(\eta_p + E_A / V_T)}
  ```
- **SRH and Auger recombination:** the degenerate mass-action law $n_0 p_0 = \gamma_n \gamma_p n_i^2$ is included by implementing $R_{\mathrm{SRH}} \propto (np - \gamma_n \gamma_p n_i^2)$, so that $R = 0$ holds exactly in thermal equilibrium even in strongly degenerate regions.

---

## 2. Numerical accuracy (`device/statistics.py`)

$\ln F_{1/2}(\eta)$ and $\ln F_{-1/2}(\eta)$ are evaluated in vectorised form over the whole range $(-\infty, +\infty)$ as follows:

- $\eta < -20$: convergent alternating series $\ln F_{1/2}(\eta) = \eta + \ln(1 - 2^{-3/2}e^\eta + 3^{-3/2}e^{2\eta})$
- $-20 \le \eta \le 50$: 16th-order piecewise Chebyshev polynomials on 7 intervals, fitted to adaptive numerical quadrature (`scipy.integrate.quad`) (Clenshaw recurrence)
- $\eta > 50$: four-term Sommerfeld asymptotic expansion (Blakemore 1982)
- Inverse $F_{1/2}^{-1}(u)$: four Newton iterations on $\ln F_{1/2}(\eta) = \ln u$ starting from the Nilsson (1978) / Sommerfeld initial guess

| Function / approximation | Validation range | Maximum relative error (vs quadrature) | Notes |
|---|---|---:|---|
| SimTCAD `fermi_half` ($F_{1/2}$) | $\eta \in [-30, 60]$ | **$5.40\times 10^{-12}$** | More than $10^5$ times more accurate than the target $< 10^{-6}$ |
| SimTCAD `fermi_mhalf` ($F_{-1/2}$) | $\eta \in [-30, 60]$ | **$2.36\times 10^{-11}$** | Used for the Jacobian and generalised Einstein relation |
| SimTCAD `inv_fermi_half` ($F_{1/2}^{-1}$) | $\eta \in [-30, 60]$ | **$6.27\times 10^{-12}$** | Converges in 4 Newton iterations |
| Aymerich-Humet (1981) / Blakemore (1982) | $\eta \in [-30, 60]$ | $4.70\times 10^{-3}$ | Provided for reference |
| Nilsson (1978) | $\eta \in [-30, 60]$ | $1.06\times 10^{-2}$ | Initial guess for the inverse |

![Accuracy of the Fermi–Dirac integrals against numerical quadrature](../figures/fermi_dirac/fig1_fermi_integral_accuracy.png)

---

## 3. Validation results

All figures generated by the validation script `scripts/run_fermi_validation.py` are written to `results/fermi_validation/` in 300 DPI IEEE style (not included in the repository).

### 3.1 Non-degenerate limit and backward compatibility

| Device / metric | Boltzmann (default) | Fermi–Dirac | Difference |
|---|---:|---:|---:|
| Si p–n diode ($10^{16}\,\mathrm{cm}^{-3}$) ideality factor $n$ | **1.0531** (1.053092) | 1.0531 (1.053097) | $+5\times 10^{-6}$ |
| Si p–n diode $I(0.6\,\mathrm{V})$ [A/cm] | **$3.63933\times 10^{-4}$** | $3.63886\times 10^{-4}$ | $-0.013\%$ |
| Si NMOS ($L_g=1\,\mu\mathrm{m}$) $V_{\mathrm{th}}$ [V] | **0.6450** | 0.6446 | $-0.37\,\mathrm{mV}$ |
| Si NMOS SS [mV/dec] | **89.93** | 89.93 | $-0.0001\,\mathrm{mV/dec}$ |

![Non-degenerate Fermi–Dirac comparison](../figures/fermi_dirac/fig3_nondegenerate_diode_mosfet.png)

*Fermi–Dirac and Boltzmann statistics in the non-degenerate limit. The diode current at 0.6 V differs by −0.013%, and the MOSFET threshold voltage by −0.37 mV.*

### 3.2 Equilibrium Fermi level of heavily doped degenerate $n^+$ ($N_D = 10^{17}\text{–}10^{21}\,\mathrm{cm}^{-3}$)

- $(E_F - E_c)$ of the SimTCAD 2D FD equilibrium solution agrees over the whole range with the analytic inverse $V_T F_{1/2}^{-1}(N_D/N_c)$ to a maximum error of **$2.78\times 10^{-16}\,\mathrm{eV}$** (machine precision).
- At $N_D = 10^{20}\,\mathrm{cm}^{-3}$, Si gives $+0.068\,\mathrm{eV}$ (FD) vs $+0.035\,\mathrm{eV}$ (Boltzmann), and GaN, whose effective density of states is smaller ($N_c \approx 2.24\times 10^{18}\,\mathrm{cm}^{-3}$), gives $+0.391\,\mathrm{eV}$ (FD) vs $+0.098\,\mathrm{eV}$ (Boltzmann), a large difference.

![Equilibrium Fermi level of heavily doped degenerate n+ semiconductors compared with the analytic solution](../figures/fermi_dirac/fig2_degenerate_nplus_fermi_level.png)

### 3.3 GaN 1D 2DEG sheet density $n_s$ (vs Ambacher 1999/2000)

| Al composition $x$ | Boltzmann $n_s$ ($10^{12}\,\mathrm{cm}^{-2}$) | FD $n_s$ ($10^{12}\,\mathrm{cm}^{-2}$) | $E_F - E_c$ (Boltz $\to$ FD) [eV] | FD vs Ambacher($E_F$) error |
|---:|---:|---:|---:|---:|
| 0.15 | 5.662 | **5.461** | $0.101 \to 0.192$ | $+1.19\%$ |
| 0.20 | 8.449 | **8.118** | $0.120 \to 0.270$ | $+0.80\%$ |
| 0.25 | 11.303 | **10.838** | $0.133 \to 0.343$ | $+0.59\%$ |
| 0.30 | 14.219 | **13.619** | $0.142 \to 0.414$ | $+0.47\%$ |
| 0.35 | 17.195 | **16.461** | $0.150 \to 0.483$ | $+0.39\%$ |

With Fermi–Dirac statistics, the unphysical electron-density peak ($>2\times 10^{20}\,\mathrm{cm}^{-3}$) produced by Boltzmann statistics at the AlGaN/GaN interface is reduced by the Pauli exclusion principle to about $8\times 10^{19}\,\mathrm{cm}^{-3}$ and spreads naturally into the well; $E_F - E_c$ rises to the actual 2DEG level ($\sim 0.34\,\mathrm{eV}$ at $x=0.25$), and the sheet density $n_s$ decreases by about $4\%$.

![Fermi–Dirac GaN 2DEG comparison](../figures/fermi_dirac/fig4_gan_2deg_1d.png)

*Fermi–Dirac 2DEG sheet density in 1D AlGaN/GaN compared with the Ambacher expression. Error for Al compositions of 0.15–0.35: +0.39% to +1.19%.*

### 3.4 2D p-GaN gate HEMT
Fermi–Dirac statistics for the 2D p-GaN gate HEMT are **unvalidated** against published literature or analytic references.


---

## 4. Usage

- **Python API:** `SolverConfig(statistics="fermi")` or `SolverConfig3D(statistics="fermi")` (default `"boltzmann"`).
- **TOML deck:** set `statistics = "fermi"` in the `[physics]` section.
- **Native `.otd` deck:** set `Models { statistics = "fermi" }`.
- **Existing TCAD deck converter / triage:** if an input deck contains the `Fermi` keyword, `statistics.fermi` is classified as `SUPPORTED` and `statistics = "fermi"` is set automatically in the converted SimTCAD deck.

---

## 5. Limitations and future work

1. **Not ported to the Rust kernel:** `statistics="fermi"` currently works in the Python reference solvers (2D/3D/transient) and automatically falls back to the Python engine when `engine="rust"` is requested. The same Chebyshev $F_{1/2}$ and $\gamma$-factor SG flux are planned to be ported to the `simtcad-core` Rust crate.
2. **Parabolic-band assumption:** non-parabolic bands (Kane model) and subband energy shifts due to 2D quantum confinement (Schrödinger–Poisson, density gradient) are handled in a separate quantum-correction stage.
3. **High-$V_d$ p-GaN convergence:** improving convergence at some high-voltage bias points of the p-GaN HEMT is addressed in separate GaN convergence work (current boundary conditions, arc-length continuation).

---

## 6. References

1. J. S. Blakemore, *Semiconductor Statistics*, Pergamon Press, 1962.
2. J. S. Blakemore, "Approximations for Fermi–Dirac integrals, especially the function $F_{1/2}(\eta)$ used to describe electron density in a semiconductor," *Solid-State Electronics*, vol. 25, no. 11, pp. 1067–1076, 1982.
3. X. Aymerich-Humet, F. Serra-Mestres, and J. Millán, "An analytical approximation for the Fermi–Dirac integral $F_{3/2}(\eta)$," *Solid-State Electronics*, vol. 24, no. 10, pp. 981–982, 1981.
4. W. B. Joyce and R. W. Dixon, "Analytic approximations for the Fermi energy of an ideal Fermi gas," *Applied Physics Letters*, vol. 31, no. 5, pp. 354–356, 1977.
5. N. G. Nilsson, "Empirical approximations for the Fermi energy of a semiconductor with parabolic bands," *Applied Physics Letters*, vol. 33, no. 7, pp. 653–654, 1978.
6. P. T. Landsberg, "On the diffusion theory of rectification," *Proc. R. Soc. Lond. A*, vol. 213, pp. 226–237, 1952.
7. H. Kroemer, "The Einstein relation for degenerate carrier concentrations," *IEEE Trans. Electron Devices*, vol. 25, no. 7, p. 850, 1978.
8. M. S. Lundstrom and R. J. Schuelke, "Numerical analysis of heterostructure semiconductor devices," *IEEE Trans. Electron Devices*, vol. 30, no. 9, pp. 1151–1159, 1983.
9. M. Bessemoulin-Chatard, "A finite volume scheme for convection–diffusion equations with nonlinear diffusion derived from the Scharfetter–Gummel scheme," *Numerische Mathematik*, vol. 121, pp. 637–663, 2012.
10. T. Koprucki and K. Gärtner, "Discretization scheme for drift–diffusion equations with strong Fermi–Dirac statistics," *Optical and Quantum Electronics*, vol. 45, pp. 791–796, 2013.
11. O. Ambacher et al., "Two-dimensional electron gases induced by spontaneous and piezoelectric polarization charges in N- and Ga-face AlGaN/GaN heterostructures," *Journal of Applied Physics*, vol. 85, no. 6, pp. 3222–3233, 1999; vol. 87, no. 1, pp. 334–344, 2000.
