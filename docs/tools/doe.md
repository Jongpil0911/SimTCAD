# Design of Experiments (DOE), RSM, Global Sensitivity & Pareto Optimization

`simtcad.doe` provides workbench-grade statistical experiment planning and multi-objective analysis for TCAD parameter studies:

- **Samplers**: `full_factorial`, `latin_hypercube` (McKay et al. 1979 with maximin spacing), `central_composite` (Box–Wilson CCD), and `sobol_samples` (quasi-random Sobol sequence), with linear or log-scale `ParamSpec`.
- **Response Surface Modeling**: `QuadraticRSM` fits second-order polynomials in coded coordinates $z \in [-1, 1]^d$ with $R^2$, RMSE, and coded main-effect extraction.
- **Global Sensitivity**: `sobol_sensitivity` computes first-order ($S_1$) and total-effect ($S_T$) Sobol indices using the Saltelli (2010) / Jansen estimator.
- **Multi-Objective Optimization**: `pareto_front` extracts exact non-dominated Pareto fronts for competing TCAD objectives (e.g. $R_{\text{on,sp}}$ vs $BV$, $I_{\text{on}}$ vs $I_{\text{off}}$).

## Analytic Validation

| Check | Reference Type | Result |
|---|---|---|
| LHS 1D stratification ($N=20$) | `analytic` | Exact 1 sample per $1/N$ stratum |
| CCD + `QuadraticRSM` on 3D quadratic | `analytic` | $R^2 = 1.000000$, RMSE $< 10^{-11}$ |
| Ishigami Sobol indices ($N_{\text{base}}=2048$) | `analytic` ($S_1 \approx 0.3139, S_2 \approx 0.4424, S_{T3} \approx 0.2437$) | All indices within $\pm 0.03$ |
| Power-device $(R_{\text{on,sp}}, BV)$ Pareto filter | `analytic` | Exact non-dominated set |
