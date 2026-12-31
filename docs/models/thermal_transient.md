# Transient Lattice Thermal Solver & Package RC Network

`simtcad.device.thermal_transient` solves the 1D transient lattice heat equation (Crank–Nicolson / BDF1 FVM) with surface heat flux, fixed heatsink, and package thermal resistance ($R_{\text{th,pkg}}$) Robin boundary conditions, alongside a multi-stage Foster RC thermal impedance network (`FosterThermalNetwork`).

## Analytic Validation

![Transient thermal validation](../figures/thermal_transient_validation.png)

| Benchmark | Reference Type | Max Relative Error |
|---|---|---:|
| Semi-infinite Si constant flux $\Delta T(0, t) \propto \sqrt{t}$ | `analytic` (Carslaw & Jaeger 1959) | $< 0.5\%$ |
| 100-$\mu$m Si slab step heating $\Delta T(x, 500\,\mu\text{s})$ | `analytic` (Fourier cosine series) | $< 0.5\%$ |
| Finite slab + package $R_{\text{th,pkg}}$ steady state | `analytic` ($q_0(L/\kappa + R_{\text{th,pkg}})$) | $< 1.0\%$ |
| 3-stage Foster RC $Z_{\text{th}}(t)$ | `analytic` | $< 10^{-9}$ |
