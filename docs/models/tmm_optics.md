# Multilayer Transfer-Matrix Method (TMM) Optics

`simtcad.device.tmm_optics` implements the exact $2\times 2$ complex Transfer-Matrix Method (Born & Wolf 1999; Heavens 1955; Byrnes 2016) for stratified semiconductor and dielectric stacks.

## Analytic Validation

![TMM multilayer optics validation](../figures/tmm_optics_validation.png)

| Benchmark | Reference Type | Error |
|---|---|---|
| Single-interface Fresnel $R_s, R_p$ & Brewster angle ($R_p(\theta_B)=0$) | `analytic` | $< 10^{-12}$ |
| Ideal quarter-wave anti-reflection coating ($R(\lambda_0)=0$) | `analytic` | $< 10^{-12}$ |
| Fabry–Pérot lossless slab vs Airy formula | `analytic` | $< 10^{-12}$ |
| 8-pair quarter-wave DBR peak reflectance | `analytic` (Born & Wolf) | $< 10^{-10}$ |
| Absorbing ARC/Si stack energy conservation ($R+T+A=1$) | `analytic` | $< 10^{-12}$ |
