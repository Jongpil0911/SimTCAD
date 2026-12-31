# Hydrodynamic (Energy-Balance) Transport Model

SimTCAD implements a clean-room 1D coupled Poisson + Electron Continuity + Electron Energy-Balance finite-volume solver (`simtcad.device.hydrodynamic.HydrodynamicSolver1D`) and a 2D steady-state electron energy-balance solver (`solve_energy_balance_2d`) based on primary peer-reviewed literature:

- K. Bløtekjær, *IEEE Trans. Electron Devices* **17**(1), 38–47 (1970).
- R. Stratton, *Phys. Rev.* **126**(6), 2002–2014 (1962).
- G. Baccarani and M. R. Wordeman, *Solid-State Electron.* **28**(4), 407–416 (1985).
- W. Hänsch and M. Miura-Mattausch, *J. Appl. Phys.* **60**(2), 650–656 (1986).

## Governing Equations

- **Energy-dependent mobility** (Baccarani & Wordeman 1985):
```math
\mu_n(T_n) = \frac{\mu_{n0}}{1 + \alpha_n (T_n - T_L)}, \qquad \alpha_n = \frac{3 k_B \mu_{n0}}{2 q \tau_w v_{\text{sat}}^2}
```
- **Generalized Scharfetter–Gummel electron current** with thermal diffusion $\nabla(n T_n)$.
- **Steady-state electron energy balance**:
```math
\nabla \cdot \left(-\kappa_n \nabla T_n - \frac{5}{2} \frac{k_B}{q} \mathbf{J}_n T_n\right) + \frac{3}{2} n k_B \frac{T_n - T_L}{\tau_w} = \mathbf{J}_n \cdot \mathbf{E}
```
  with Wiedemann–Franz thermal conductivity $\kappa_n = (\frac{5}{2} + c)(k_B / q)^2 q \mu_n n T_n$.

## Literature & Analytic Validation

![Hydrodynamic transport validation](../figures/hydrodynamic_overshoot.png)

| Benchmark | Reference Type | Reference Value | SimTCAD FVM | Error / Ratio |
|---|---|---:|---:|---:|
| Bulk Si $T_n$ at $2.5\,\text{kV/cm}$ | `analytic` (Baccarani–Wordeman 1985) | 316.22 K | 316.25 K | 0.010% |
| Bulk Si $T_n$ at $5.0\,\text{kV/cm}$ | `analytic` (Baccarani–Wordeman 1985) | 355.64 K | 356.09 K | 0.125% |
| Bulk Si $T_n$ at $10.0\,\text{kV/cm}$ | `analytic` (Baccarani–Wordeman 1985) | 461.18 K | 464.79 K | 0.783% |
| 1D $n^+$-$n$-$n^+$ ($0.3\,\mu\text{m}$, $1.5\,\text{V}$) peak velocity | `analytic` ($v_{\text{sat}} = 1.07\times 10^7\,\text{cm/s}$) | DD: $1.021\times 10^7\,\text{cm/s}$ | HD: $1.425\times 10^7\,\text{cm/s}$ | **1.33× $v_{\text{sat}}$** overshoot ($T_{\text{peak}} = 2265\,\text{K}$) |
