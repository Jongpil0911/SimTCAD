# SimTCAD Transient Analysis, Trap Dynamics and AC Small-Signal Analysis

**English** | [한국어](transient_ko.md)


This document summarises the governing equations, numerical discretisation, validation results and limitations of SimTCAD's 2D finite-volume (FVM) transient drift-diffusion, dynamic SRH trap occupancy (trap dynamics) and frequency-domain small-signal AC admittance analysis modules (`simtcad.device.transient`, `simtcad.device.ac`). All implementations are clean-room implementations based on published papers and textbooks (Apache-2.0).

---

## 1. Governing equations and discretisation

### 1.1 Transient Poisson–drift-diffusion–SRH trap DAE system

In each silicon control volume $\Omega_i$, the state variables $(\psi_i, n_i, p_i, \lbrace f_{t,m,i}\rbrace )$ satisfy the following differential-algebraic equations (DAEs) [1, 2]:

1. **Poisson equation (algebraic constraint):**
   ```math
   \sum_{j \sim i} \frac{\varepsilon_{ij} w_{ij}}{d_{ij}} (\psi_i - \psi_j) - q \Omega_i \left( p_i - n_i + N_{\mathrm{net}, i} + \sum_m \frac{\rho_{t,m}(f_{t,m,i})}{q} \right) = 0
   ```
   For acceptor-type traps ($0/-1$), $\rho_{t,m}/q = -N_{t,m} f_{t,m}$; for donor-type traps ($+1/0$), $\rho_{t,m}/q = +N_{t,m}(1 - f_{t,m})$.

2. **Electron and hole continuity equations (Scharfetter–Gummel fluxes + time derivatives):**
   ```math
   \sum_{j \sim i} I_{n, i \to j} - q \Omega_i \left( R_{\mathrm{band}, i} + \sum_m U_{n,m,i} \right) - q \Omega_i \frac{dn_i}{dt} = 0
   ```
   ```math
   \sum_{j \sim i} I_{p, i \to j} + q \Omega_i \left( R_{\mathrm{band}, i} + \sum_m U_{p,m,i} \right) + q \Omega_i \frac{dp_i}{dt} = 0
   ```

3. **Dynamic SRH trap-occupancy rate equation [3]:**
   ```math
   \frac{df_{t,m,i}}{dt} = c_{n,m} n_i (1 - f_{t,m,i}) - e_{n,m} f_{t,m,i} - c_{p,m} p_i f_{t,m,i} + e_{p,m} (1 - f_{t,m,i})
   ```
   where $c_{n,m} = \sigma_{n,m} v_{\mathrm{th}}$, $c_{p,m} = \sigma_{p,m} v_{\mathrm{th}}$, $e_{n,m} = c_{n,m} n_{1t,m}$ and $e_{p,m} = c_{p,m} p_{1t,m}$; $N_c$ and $N_v$ are matched so that detailed balance in thermal equilibrium ($n_{1t} p_{1t} = n_i^2$) is satisfied exactly. The net capture rates of each trap are
   ```math
   U_{n,m} = N_{t,m}\big[c_{n,m} n (1 - f_{t,m}) - e_{n,m} f_{t,m}\big], \qquad U_{p,m} = N_{t,m}\big[c_{p,m} p f_{t,m} - e_{p,m}(1 - f_{t,m})\big]
   ```
   and $N_{t,m}\frac{df_{t,m}}{dt} = U_{n,m} - U_{p,m} = -\frac{1}{q}\frac{\partial \rho_{t,m}}{\partial t}$ holds.

### 1.2 Implicit trap treatment by local Schur complement (static condensation)

At each node, the trap-occupancy equation is **linear** in $f_{t,m,i}$ for given $(n_i, p_i)$ and is not coupled to neighbouring nodes. For a generalised implicit time discretisation $c_t f_t^{k+1} - r_{\mathrm{hist}} = A(n,p) - B(n,p) f_t^{k+1}$ ($A = c_n n + e_p$, $B = c_n n + e_n + c_p p + e_p$):

```math
f_t^{k+1} = \frac{r_{\mathrm{hist}} + A}{c_t + B}, \qquad \frac{\partial f_t^{k+1}}{\partial n} = \frac{c_n (1 - f_t^{k+1})}{c_t + B}, \qquad \frac{\partial f_t^{k+1}}{\partial p} = \frac{-c_p f_t^{k+1}}{c_t + B}
```

This local elimination (i) does not increase the size of the sparse Jacobian ($N_{\mathrm{nodes}} + 2 N_{\mathrm{Si}}$), (ii) is algebraically equivalent to the fully coupled system, and (iii) for BDF1 guarantees boundedness $f_t \in [0, 1]$ for all $\Delta t > 0$ and the steady-state limit $f_t \to A/B$ as $\Delta t \to \infty$.

### 1.3 Time integrators: BDF1 and TR-BDF2 (Bank et al. 1985)

* **BDF1 (backward Euler, first-order L-stable):** $c_t = 1/h$, $r_{\mathrm{hist}} = y_k / h$.
* **TR-BDF2 (second-order L-stable, Bank et al. [1]):** with $\gamma = 2 - \sqrt{2} \approx 0.5858$:
  1. **Stage 1 (trapezoidal, $t_k \to t_k + \gamma h$):** $\frac{2}{\gamma h}(y_{k+\gamma} - y_k) - y'_k = y'_{k+\gamma}$
  2. **Stage 2 (BDF2, $(t_k, t_{k+\gamma}) \to t_k + h$):** $\frac{2-\gamma}{(1-\gamma)h} y_{k+1} - \frac{1}{\gamma(1-\gamma)h} y_{k+\gamma} + \frac{1-\gamma}{\gamma h} y_k = y'_{k+1}$

  At $\gamma = 2 - \sqrt{2}$, the Jacobian time coefficients of the two stages coincide, $\frac{2}{\gamma h} = \frac{2-\gamma}{(1-\gamma)h}$. The local truncation error (LTE) is computed with the three-point derivative estimator of Bank et al. (1985), Eq. (28):
  ```math
  \mathrm{LTE}_{k+1} = \frac{3\gamma^2 - 4\gamma + 2}{6(2-\gamma)} h \left(\frac{1}{\gamma} y'_k - \frac{1}{\gamma(1-\gamma)} y'_{k+\gamma} + \frac{1}{1-\gamma} y'_{k+1}\right)
  ```
  The time step $h$ is adapted according to the normalised RMS error $e$ ($h_{\mathrm{next}} = h \cdot 0.9\, e^{-1/(p+1)}$) and aligned exactly with waveform breakpoints.

### 1.4 Displacement current and discrete KCL conservation

The discrete Gauss-law charge of each electrode $c$ is $Q_c(t) = W \sum_{u \in c} \sum_{v \sim u} \frac{\varepsilon_{uv} w_{uv}}{d_{uv}} (\psi_u - \psi_v)$. If the displacement current $I_{\mathrm{disp}, c}$ is evaluated with the same difference operator as the time integrator (BDF1 or BDF2), then at every time step

```math
\sum_{c} \left( I_{\mathrm{cond}, c}(t_k) + I_{\mathrm{disp}, c}(t_k) \right) = 0
```

holds exactly to machine precision ($\sim 10^{-12}$ A).

---

## 2. AC small-signal admittance analysis (Laux 1985)

A sinusoidal perturbation $\tilde{x} e^{j\omega t}$ is linearised about a converged DC operating point $(\psi_0, n_0, p_0)$, and the complex linear system

```math
(J_{\mathrm{DC}} + j \omega M)\,\delta x = b_{\mathrm{port}}
```

is solved [4]. To avoid the condition-number degradation beyond $10^{17}$ that occurs in the strong-inversion, very-low-frequency regime of MOS capacitors, **quasi-Fermi potential perturbation variables** $(\delta\psi, \delta\phi_n, \delta\phi_p)$ are used ($\delta n = \frac{n_0}{V_T}(\delta\psi - \delta\phi_n)$, $\delta p = \frac{p_0}{V_T}(\delta\phi_p - \delta\psi)$), which cancel the thermal-equilibrium Scharfetter–Gummel drift-diffusion terms analytically.

Applying a unit excitation $\delta V_k = 1\text{ V}$ to each port $k$ yields the complex admittance matrix

```math
Y_{ik}(\omega) = \frac{\tilde{I}_{\mathrm{cond}, i} + j\omega \tilde{Q}_i}{\tilde{V}_k} = G_{ik}(\omega) + j\omega C_{ik}(\omega)
```

from which the low-frequency (LF) and high-frequency (HF) $C$–$V$ curves of MOS capacitors [5, 6], and the MOSFET short-circuit current gain $|h_{21}(f)| = |Y_{dg}(f)/Y_{gg}(f)|$ and cut-off frequency $f_T$, are extracted directly.

---

## 3. Deck syntax and execution

Transient and AC analyses are supported in the `Terminal`, `Traps` and `Sequence` blocks of `.otd` device decks (examples: `decks/mos_transient.otd`, `decks/diode_recovery.otd`, `decks/mos_ac_cv.otd`):

```text
Terminal {
    source { bias = 0.0 }
    drain  { bias = 0.05 }
    gate   { bias = 0.0, waveform = "ramp", v_start = 0.0, v_end = 1.2, t_start = 0.0, t_end = 1.0e-9 }
    bulk   { bias = 0.0 }
}

Traps {
    e_trap { kind = "acceptor", conc = 1.0e15, energy_eV = 0.35, ref = "Ec", sigma_n = 1.0e-15, sigma_p = 1.0e-18 }
}

Sequence {
    Equilibrium { Poisson }
    Bias(terminal="drain", value=0.05)
    Transient(method="tr_bdf2", t_start=0.0, t_end=1.0e-6, dt_init=1.0e-12, dt_max=5.0e-8) {
        Coupled { Poisson Electron Hole }
    }
}
```

The transient analysis of the planar n-MOSFET in the synthetic triage fixture `mos_transient/Tr_des.cmd` ($V_d = 0.05\text{ V}$, $t \in [0, 1\,\mu\mathrm{s}]$, Canali + SRH + Auger) converges through `decks/mos_transient.otd` in about 1.4 s.

---

## 4. Summary of validation results

Reproduction script: `uv run --extra dev python scripts/run_transient_validation.py`  
Output directory: `results/transient_validation/` (SciencePlots `['science', 'ieee']`, 300 DPI; not included in the repository)

| Validation case | SimTCAD result | Analytic reference / literature | Error / remarks | Figure |
| :--- | :--- | :--- | :--- | :--- |
| n-MOSFET gate ramp ($0 \to 1.2\text{ V}$, $V_d = 0.05\text{ V}$) | $\max\|\sum I_c\| = 1.14 \times 10^{-12}\text{ A}$<br>$\int I_{\mathrm{disp},g}\,dt = 19.119\text{ pC/cm}$<br>$I_d(t_{\mathrm{end}}) = 42.0506\text{ mA/cm}$ | KCL $= 0$<br>$\Delta Q_g = 19.125\text{ pC/cm}$<br>$I_{d,\mathrm{DC}} = 42.0506\text{ mA/cm}$ | Discrete KCL at machine precision<br>Charge-conservation error **0.030%**<br>Steady-state agreement **0.0000%** | `fig2_mosfet_gate_step.png` |
| SRH electron-trap thermal emission ($E_c - 0.35\text{ eV}$) | TR-BDF2: $\tau = 3.0850\,\mu\mathrm{s}$<br>BDF1: $\tau = 3.1532\,\mu\mathrm{s}$ | Analytic $\tau = 1/e_n = 3.0878\,\mu\mathrm{s}$ [3] | TR-BDF2 error **0.092%** ($\max\|\Delta f_t\| = 2.8\times 10^{-4}$)<br>BDF1 error 2.12% | `fig3_trap_emission_transient.png` |
| 2D MOS capacitor LF/HF $C$–$V$ ($t_{\mathrm{ox}}=15\text{ nm}$, $N_A=10^{17}$) | LF ($10^{-4}\text{ Hz}$), HF ($1\text{ MHz}$) | Poisson–Boltzmann / depletion analytic solution [5, 6] | LF maximum error **1.71%**<br>HF maximum error **0.66%** | `fig4_mosc_cv.png` |

![MOSFET gate ramp and charge conservation](../figures/transient/fig2_mosfet_gate_step.png)

![SRH trap emission compared with the analytic solution](../figures/transient/fig3_trap_emission_transient.png)

![Low- and high-frequency C–V characteristics of a 2D MOS capacitor compared with analytic solutions](../figures/transient/fig4_mosc_cv.png)

---

## 5. Current limitations and future work

1. **External circuit coupling (mixed mode):** currently only ideal voltage-source waveforms (constant/ramp/pulse/PWL) are supported; SPICE mixed-mode circuits with external series resistance and inductance ($R_{\mathrm{ext}}, L_{\mathrm{ext}}$) are planned.
2. **Extended trap physics:** bulk SRH capture/emission (`TrapSpec`) is implemented. Heterojunction (AlGaN/GaN) and interface/surface traps (`SurfaceTrap`), Poole–Frenkel field-enhanced emission and trap-assisted tunnelling (TAT) keep the same interface (`kind`, `conc`, `energy_eV`, `ref`, `sigma_n`, `sigma_p`) so that they can be connected after merging.
3. **Fast / large meshes:** AC analysis currently uses `scipy.sparse.linalg.splu` (SuperLU) and can later be extended to the Rust core and GPU sparse solvers.

---

## References

1. R. E. Bank, W. M. Coughran, W. Fichtner, E. H. Grosse, D. J. Rose, and R. K. Smith, *"Transient Simulation of Silicon Devices and Circuits,"* IEEE Trans. Electron Devices, vol. ED-32, no. 10, pp. 1992–2007, Oct. 1985.
2. S. Selberherr, *"Analysis and Simulation of Semiconductor Devices,"* Springer-Verlag, Wien, 1984.
3. W. Shockley and W. T. Read, *"Statistics of the Recombinations of Holes and Electrons,"* Phys. Rev., vol. 87, no. 5, pp. 835–842, Sept. 1952.
4. S. E. Laux, *"Techniques for Small-Signal Analysis of Semiconductor Devices,"* IEEE Trans. Electron Devices, vol. ED-32, no. 10, pp. 2028–2037, Oct. 1985.
5. S. M. Sze and K. K. Ng, *"Physics of Semiconductor Devices,"* 3rd ed., Wiley, 2007, Ch. 4.
6. E. H. Nicollian and J. R. Brews, *"MOS (Metal Oxide Semiconductor) Physics and Technology,"* Wiley, 1982.
7. R. H. Kingston, *"Switching Time in Junction Diodes and Junction Transistors,"* Proc. IRE, vol. 42, no. 5, pp. 829–834, May 1954.
