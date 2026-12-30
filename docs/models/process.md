# SimTCAD Process Simulation Module (`simtcad.fab`)

**English** | [한국어](process_ko.md)


The SimTCAD process simulation module is an Apache-2.0 clean-room implementation that computes 1D/2D silicon semiconductor processes with physics-based models without a commercial TCAD process-simulator licence, and passes the final doping and oxide structure directly to the SimTCAD 2D device simulator (`DeviceSolver2D`).

---

## 1. Implemented physical models and governing equations

### 1.1 Ion implantation (`simtcad.fab.implant`)

#### (1) Gaussian and Pearson Type IV vertical profiles

- **Gaussian model**:
  ```math
  C(z) = \frac{Q}{\sqrt{2\pi}\,\Delta R_p}\exp\!\left[-\frac{(z - R_p)^2}{2\Delta R_p^2}\right]
  ```
- **Pearson Type IV model** (Hofker 1975; Selberherr 1984, Eq. 2.2-15):
  The skewness $\gamma_1$ and kurtosis $\beta_2$ are included by numerically normalising the analytic log-density of the following differential equation so that the dose $Q = \int C(z)\,dz$ is conserved.
  ```math
  \frac{dh}{du} = \frac{(u - a)\,h}{b_0 + b_1 u + b_2 u^2}, \qquad u = z - R_p
  ```
  ```math
  A = 10\beta_2 - 12\gamma_1^2 - 18, \quad a = b_1 = -\frac{\gamma_1 \sigma (\beta_2 + 3)}{A}, \quad b_2 = -\frac{2\beta_2 - 3\gamma_1^2 - 6}{A}, \quad b_0 = -\frac{\sigma^2 (4\beta_2 - 3\gamma_1^2)}{A}
  ```
  The Pearson IV existence region ($0 < \kappa < 1$) is guaranteed by the condition $\beta_2 > \frac{39\gamma_1^2 + 48 + 6(\gamma_1^2+4)^{3/2}}{32}$.

#### (2) Supported impurity moment tables (5–200 keV, Si)

- Tables of $R_p, \Delta R_p, \gamma_1, \beta_2, \Delta R_\perp$ are provided for **boron (B)**, **phosphorus (P)**, **arsenic (As)** and **$\text{BF}_2^+$** (after dissociation at the surface, B receives $11/49\,E$ of the energy).
- Length quantities ($R_p, \Delta R_p, \Delta R_\perp$) use log-log interpolation; dimensionless moments ($\gamma_1, \beta_2$) use linear interpolation in $\ln E$.
- **References**: Gibbons, Johnson & Mylroie (1975); Hofker (1975); Selberherr (1984); Ashworth, Oven & Page (1990); Plummer, Deal & Griffin (2000), Ch. 8.

#### (3) Tilt angle, screen-oxide stopping and 2D lateral mask straggle

- **Tilt angle $\theta$**:
  ```math
  R_{p,\mathrm{eff}} = R_p \cos\theta, \qquad \Delta R_{p,\mathrm{eff}} = \sqrt{(\Delta R_p \cos\theta)^2 + (\Delta R_\perp \sin\theta)^2}
  ```
- **Screen-oxide stopping**: for an oxide thickness $t_{\mathrm{ox}}$, the profile is shifted by the equivalent silicon thickness $z_{\mathrm{ox,eff}} = t_{\mathrm{ox}} \cdot (R_p^{\mathrm{Si}} / R_p^{\mathrm{SiO}_2})$ to account for ions stopped in the oxide (B/BF2: 1.07, P: 1.15, As: 1.12).
- **2D lateral mask straggle** (Furukawa, Matsumura & Ishiwara 1972):
  for an opening $[x_L, x_R]$,
  ```math
  C(x,z) = C_{\mathrm{1D}}(z)\cdot\frac{1}{2}\left[\operatorname{erf}\!\left(\frac{x - x_L}{\sqrt{2}\Delta R_\perp}\right) - \operatorname{erf}\!\left(\frac{x - x_R}{\sqrt{2}\Delta R_\perp}\right)\right]
  ```

---

### 1.2 Diffusion and annealing (`simtcad.fab.diffusion`)

#### (1) Governing equation and implicit time integration

```math
\frac{\partial C}{\partial t} = \nabla \cdot \big(D(C, T)\,\nabla C\big)
```

- **1D**: finite-volume (FVM) discretisation + **Crank–Nicolson ($\theta=0.5$)** or **BDF1 ($\theta=1.0$)**, tridiagonal direct solve with `scipy.linalg.solve_banded` ($O(N)$).
- **2D**: structured rectangular-grid FVM + sparse implicit solve (`scipy.sparse.linalg.spsolve`).

#### (2) Fair's vacancy charge-state diffusivity model (Fair 1981; Plummer 2000, Table 7.1)

Intrinsic carrier concentration at process temperature (Morin & Maita 1954):

```math
n_i(T) = 3.87 \times 10^{16}\,T^{3/2}\exp\!\left(-\frac{0.605\,\mathrm{eV}}{k_B T}\right)\;[\mathrm{cm}^{-3}]
```

The local charge-neutrality condition $n = \frac{1}{2}\left[(N_D - N_A) + \sqrt{(N_D - N_A)^2 + 4n_i^2}\right]$, $p = n_i^2 / n$ and the built-in field enhancement factor $h = 1 + \frac{|C|}{\sqrt{C^2 + 4n_i^2}}$ are included.

| Impurity | Model expression | $D_0$ ($\mathrm{cm}^2/\mathrm{s}$) | $E_a$ (eV) |
|---|---|---|---|
| **Boron** | $D_B^0 + D_B^+(p/n_i)$ | $D^0: 0.037$, $D^+: 0.72$ | $3.46$, $3.46$ |
| **Phosphorus** | $D_P^0 + D_P^-(n/n_i) + D_P^{2-}(n/n_i)^2$ | $D^0: 3.85$, $D^-: 4.44$, $D^{2-}: 44.2$ | $3.66$, $4.00$, $4.37$ |
| **Arsenic** | $D_{As}^0 + D_{As}^-(n/n_i)$ | $D^0: 0.066$, $D^-: 12.0$ | $3.44$, $4.05$ |

#### (3) $\mathrm{Si}/\mathrm{SiO}_2$ interface segregation, oxidising ambient (OED), approximate TED

- **Segregation coefficient** $m = C_{\mathrm{Si}}/C_{\mathrm{SiO}_2}$ (Grove, Leistiko & Sah 1964): boron $m = 0.30$ (depletion at the silicon surface), phosphorus/arsenic $m = 10.0$ (pile-up at the silicon surface).
- **Oxidising ambient (`ambient="dry"` or `"wet"`)**: Deal–Grove/Massoud oxide growth is coupled at every time step; the moving silicon boundary is updated by $0.44\,\Delta x_{\mathrm{ox}}$, and the interface segregation flux $J_{\mathrm{out}} = v_{\mathrm{ox}}(1/m - 0.44)C_{\mathrm{Si}}$ and an oxidation-enhanced diffusion (OED) multiplier are applied.
- **Approximate TED (`ted_factor`)**: transient enhanced diffusion caused by implant damage is optionally provided as a simple multiplier `ted_factor`; when used, the result metadata is explicitly marked `approximate_ted=True`.

---

### 1.3 Thermal oxidation (`simtcad.fab.oxidation`)

The **Deal–Grove (1965)** model is combined with the thin-oxide correction for dry oxidation of **Massoud, Plummer & Irene (1985)**.

```math
\frac{dx_{\mathrm{ox}}}{dt} = \frac{B}{2x_{\mathrm{ox}} + A} + C_2 \exp\!\left(-\frac{x_{\mathrm{ox}}}{L_2}\right)
```

- **Dry $\mathrm{O}_2$ ($\langle 100 \rangle$)**: $B = 772\exp(-1.23/k_B T)\;\mu\mathrm{m}^2/\mathrm{hr}$, $B/A = 3.71\times 10^6\exp(-2.00/k_B T)\;\mu\mathrm{m}/\mathrm{hr}$, Massoud $C_2 = 2.694\times 10^8\exp(-2.35/k_B T)\;\mu\mathrm{m}/\mathrm{hr}$, $L_2 = 7.0\;\mathrm{nm}$.
- **Wet $\mathrm{O}_2$ ($\langle 100 \rangle$)**: $B = 386\exp(-0.78/k_B T)\;\mu\mathrm{m}^2/\mathrm{hr}$, $B/A = 9.7\times 10^7\exp(-2.05/k_B T)\;\mu\mathrm{m}/\mathrm{hr}$.
- **$\langle 111 \rangle$ orientation**: a $1.68\times$ correction is applied to the linear rate constant $B/A$.
- **Silicon consumption**: $\Delta x_{\mathrm{Si}} = 0.44\,\Delta x_{\mathrm{ox}}$ ($N_{\mathrm{SiO}_2}/N_{\mathrm{Si}} = 2.2\times 10^{22}/5.0\times 10^{22}$); the 1D/2D doping grids are re-interpolated onto the moving boundary.

---

### 1.4 Deposition/etch and electrical parameter extraction (`process.py`, `electrical.py`)

- **Deposit / etch**: addition/removal of 1D stack layers and 2D rectangular layers, with `anisotropic` (vertical etch) and `isotropic` (lateral undercut $\Delta x = d_{\mathrm{etch}}$) modes.
- **Electrical activation**: clipping at the solid-solubility limit $C_{\mathrm{sol}}(T)$ of Trumbore (1960) / Solmi (2001).
- **Junction depth $x_j$**: zero crossing of the net doping $N_D(z) - N_A(z) = 0$ found by linear interpolation.
- **Sheet resistance $R_s$ [$\Omega/\mathrm{square}$]**: integration using the 300 K silicon mobility $\mu(N_{\mathrm{tot}})$ of Masetti, Severi & Solmi (1983):
  ```math
  R_s = \left[\int_0^{x_j} q\,\mu(N_{\mathrm{tot}}(z))\,|N_{\mathrm{active}}(z)|\,dz\right]^{-1}
  ```

---

## 2. SimTCAD process deck syntax (`.otp`) and process-deck subset execution

As in the example `decks/nmos_process.otp`, process decks use the same sequential command style and `@param@` substitution as the existing `.ots` structure decks:

```text
grid dim=2 width_um=2.0 depth_um=0.8 nx=81 nz=71
init species="Boron" conc=1.0e17
implant species="Boron" dose=2.0e12 energy_kev=30 model="pearson4"
oxidize temp_c=900 time_min=45 ambient="dry" massoud=true
deposit material="PolySi" thickness_nm=200
etch material="PolySi" depth_nm=200 mode="anisotropic" keep=(0.5, 1.5)
implant species="Arsenic" dose=3.0e15 energy_kev=40 model="pearson4" tilt_deg=7
diffuse temp_c=1000 time_s=20 model="fair" ambient="inert"
extract "channel" x_um=1.0
extract "source_drain" x_um=0.2
export_device gate=(0.5, 1.5) workfunction_shift=-0.35
```

In addition, `run_process_subset_deck()` can directly execute standard process decks composed of `line`, `region`, `init`, `deposit`, `etch`, `implant`, `diffuse` and `struct` commands (for example the synthetic triage fixture `nmos_process/nmos_fps.cmd`) without a commercial licence.

---

## 3. Summary of validation results

Results of `scripts/run_process_validation.py` (`results/process_validation/`, not included in the repository):

| Item | SimTCAD result | Analytic / literature reference | Source |
|---|---|---|---|
| 1D diffusion `erfc` (Dirichlet, CN) | $L_2$ relative error **0.0028%** | Analytic $C_s\operatorname{erfc}(z/2\sqrt{Dt})$ | Crank (1975) |
| 1D Gaussian spreading (Neumann, CN) | $L_2$ relative error **0.0055%** | Analytic (method of images, $\sigma_t=\sqrt{\sigma_0^2+2Dt}$) | Crank (1975) |
| Pearson IV moment recovery (B/P/As/BF2) | $R_p, \Delta R_p$ < 0.2%, $|\Delta\gamma_1|$ < 0.02 | Exact agreement with the input moments | Hofker (1975); Selberherr (1984) |
| Dry $\mathrm{O}_2$ 1000 °C 1 hr (pure DG) | **38.53 nm** | ~38.5–40 nm ($\langle 100\rangle$) | Deal & Grove (1965) |
| Dry $\mathrm{O}_2$ 1000 °C 1 hr (Massoud) | **46.66 nm** | ~47–49 nm ($\langle 100\rangle$) | Massoud et al. (1985); Plummer (2000) |
| Dry $\mathrm{O}_2$ 900 °C 1 hr (Massoud) | **16.09 nm** | ~16–17 nm ($\langle 100\rangle$) | Massoud et al. (1985) |
| Dry $\mathrm{O}_2$ 1100 °C 1 hr (Massoud) | **104.69 nm** | ~105 nm ($\langle 100\rangle$) | Plummer et al. (2000) |
| Wet $\mathrm{O}_2$ 1000 °C 1 hr (DG) | **388.42 nm** | ~385–395 nm ($\langle 100\rangle$) | Plummer et al. (2000), Table 6.2 |
| Segregation during oxidation (1000 °C 30 min dry) | B surface ratio 0.51 (depletion), P surface ratio 1.13 (pile-up) | B $m=0.3$ depletion / P $m=10$ pile-up | Grove, Leistiko & Sah (1964) |

The coupled 2D NMOS process-to-device flow is **unvalidated** against published references.

---

![Implant profiles](../figures/process/fig1_implant_profiles.png)

![Diffusion validation against analytic solutions](../figures/process/fig2_diffusion_validation.png)

![Thermal oxidation compared with published values](../figures/process/fig3_oxidation_deal_grove.png)

## 4. Current limitations and future work

1. **No coupled point-defect PDEs**: the interstitial ($I$) and vacancy ($V$) continuity equations are not solved directly, so TED (transient enhanced diffusion) is available only as a simple multiplier (`ted_factor`, marked with an approximation flag), and OED is also a constant-multiplier approximation.
2. **No channelling**: only a single Pearson IV is supported; dual-Pearson or Monte Carlo (BCA) implantation that accurately reproduces crystal-axis channelling tails is future work.
3. **Non-planar 2D/3D geometries**: 2D processing is based on structured rectangular grids and vertical/isotropic undercut, so the LOCOS bird's beak, 3D anisotropic etch/deposition of FinFETs and stress-dependent oxidation are not implemented (planned extension through the level-set `ViennaPSBridge`).
4. **Mechanical stress and silicides**: mobility changes due to thermal/STI stress and NiSi/CoSi2 silicide formation are not supported.

---

## 5. References

- B. E. Deal and A. S. Grove, *J. Appl. Phys.* **36**, 3770 (1965).
- H. Z. Massoud, J. D. Plummer, and E. A. Irene, *J. Electrochem. Soc.* **132**, 2685 (1985).
- J. F. Gibbons, W. S. Johnson, and S. W. Mylroie, *Projected Range Statistics*, 2nd ed. (1975).
- W. K. Hofker, *Philips Res. Rep. Suppl.* **8** (1975).
- S. Selberherr, *Analysis and Simulation of Semiconductor Devices*, Springer (1984).
- D. G. Ashworth, R. Oven, and M. C. Page, *J. Phys. D: Appl. Phys.* **23**, 870 (1990).
- S. Furukawa, H. Matsumura, and H. Ishiwara, *Jpn. J. Appl. Phys.* **11**, 134 (1972).
- R. B. Fair, in *Impurity Doping Processes in Silicon*, ed. F. F. Y. Wang, North-Holland (1981).
- F. J. Morin and J. P. Maita, *Phys. Rev.* **96**, 28 (1954).
- A. S. Grove, O. Leistiko, and C. T. Sah, *J. Appl. Phys.* **35**, 2695 (1964).
- G. Masetti, M. Severi, and S. Solmi, *IEEE Trans. Electron Devices* **30**, 764 (1983).
- J. D. Plummer, M. D. Deal, and P. B. Griffin, *Silicon VLSI Technology*, Prentice Hall (2000).
