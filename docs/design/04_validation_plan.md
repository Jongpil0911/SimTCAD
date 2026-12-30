# 04. Validation Plan

**English** | [한국어](04_validation_plan_ko.md)


The reliability of a TCAD simulator is assured through four levels: **conservation of physical laws + agreement with analytic solutions + planned cross-validation against an independent reference solver (DEVSIM) + solver re-verification of AI proposals**.

---

## 1. Four-level verification and validation hierarchy

1. **Level 1 — verification of mathematical and physical invariants (unit verification)**:
   - Bernoulli-function limits and identities ($B(-x)-B(x)=x$)
   - Vanishing recombination in thermal equilibrium ($np=n_i^2 \Rightarrow R_{\text{SRH}}=R_{\text{Auger}}=0$)
   - Consistency of the total control volume and terminal-current conservation ($\sum_c I_c = 0$, target $< 10^{-12}\,\text{A/cm}$)
2. **Level 2 — comparison with analytic theory (analytic benchmarks)**:
   - **PN diode**: Shockley equation corrected for finite neutral regions, low-injection ideality factor ($n \approx 1.0\text{--}1.1$)
   - **Long-channel MOSFET**: 1D depletion-approximation threshold voltage $V_{th} = V_{FB} + 2\phi_F + Q_{\text{dep}}/C_{ox}$, Shichman–Hodges saturation/linear characteristics, subthreshold swing $SS \ge 60\,\text{mV/dec}$
3. **Level 3 — planned cross-validation against an independent open-source TCAD code (cross-code benchmark with DEVSIM)**:
   - Cross-tool comparison is planned: identical 2D grid coordinates, doping profiles, material parameters and boundary conditions will be given to SimTCAD and DEVSIM.
4. **Level 4 — AI design agent verification gate**:
   - Every final design proposed by an LLM or the GP-BO surrogate is accepted only after an independent re-solve with `DeviceSolver2D` (`verified_by_physics_solver == True`).


---

## 2. MVP v0.1 device validation status

The MVP v0.1 2D PN diode and long-channel n-MOSFET simulations are **unvalidated** against quantitative matches with published literature or analytic theory. Cross-tool comparison with DEVSIM is a planned activity.
