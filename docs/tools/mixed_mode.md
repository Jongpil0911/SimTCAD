# Mixed-Mode Device-Circuit Simulation

SimTCAD can place drift-diffusion devices directly inside a SPICE-like circuit and solve the circuit and the device equations together. The feature lives in `simtcad.mixedmode`.

## Coupling method

The coupling is a **two-level Newton** method, not one monolithic Newton system over circuit and device unknowns.

1. The outer loop is modified nodal analysis (MNA). Node voltages and voltage-source/inductor branch currents are the outer unknowns.
2. At every outer iteration, each TCAD device is solved internally at the terminal voltages proposed by the circuit. The internal solve uses the existing 2D finite-volume drift-diffusion Newton solver (`TransientSolver2D` implicit stage).
3. From the converged device state the element returns the terminal currents and the terminal conductance matrix `dI/dV`. That matrix is the Schur complement of the device Jacobian with respect to the contact voltages: the device Jacobian is factorized once, and one linear solve per contact gives the sensitivity of the internal state to that contact voltage. The terminal-current derivatives are then evaluated along those sensitivities.
4. The outer MNA Newton step uses these currents and conductances exactly as a compact model would.

Why this choice: the device solver, its contact boundary conditions and its sparse Jacobian stay unchanged, and several devices can be evaluated independently. A fully coupled Newton system would require exposing the internal residual and adding circuit-to-contact coupling rows, which is more invasive. At convergence both formulations satisfy the same equations; the two-level method pays one device factorization plus one solve per contact at each outer iteration.

### Displacement current

For transient analysis the device terminal current is the conduction current plus the displacement current. The displacement current is the time derivative of the contact charge obtained from the discrete Gauss law, discretized with the same time integrator as the circuit capacitors and inductors:

- backward Euler (BDF1)
- BDF2, with a BDF1 step at the start and immediately after a waveform breakpoint
- trapezoidal, with a BDF1 step at the start and immediately after a breakpoint

The first step after a breakpoint uses BDF1 so that a discontinuous derivative does not pollute the second-order formula. The displacement term is included in both the current and the Schur-complement conductance.

## Circuit elements

| Element | Notes |
| --- | --- |
| R, C, L | Linear. Inductors may have series resistance. |
| V, I sources | DC, `PULSE`, `PWL`, `SIN` |
| Shockley diode | Analytic diode with optional junction capacitance |
| Compact MOSFET | Uses parameters from a fitted BSIM4 card, but evaluates a simplified velocity-saturated square-law model. It is **not** a BSIM4 evaluator, and it has no capacitances. |
| TCAD device | 2D drift-diffusion device; each contact is mapped to a circuit node. 2D currents are per unit width and can be scaled with `width_um`. |

Analyses: DC operating point, DC sweep, transient.

## Python API

```python
import simtcad as ot
from simtcad.mixedmode import PulseWaveform

ckt = (
    ot.circuit("diode_load")
    .add_vsource("V1", "in", "0", 1.0)
    .add_resistor("R1", "in", "n1", 500.0)
    .add_device("D1", ot.pn_diode(), {"anode": "n1", "cathode": "0"})
)
dc = ckt.solve_dc()
print(dc.v("n1"), dc.device_currents["D1"]["anode"])
```

## Command line

```bash
simtcad mixed examples/mixedmode/diode_load.cir -o results/mixedmode
```

Example netlist:

```
Resistor-loaded TCAD diode
V1 in 0 1.0
R1 in n1 500
XD1 anode=n1 cathode=0 type=pn_diode
.op
.end
```

TCAD instances use an `X` card with `contact=node` pairs and `type=pn_diode|nmos|pmos`. Directives: `.op`, `.dc`, `.tran dt t_end [method=bdf1|bdf2|trapezoidal]`, `.ic`.

## Validation

Only comparisons against the standalone device solution or analytic circuit laws are shown here.

### Resistor-loaded TCAD diode

DC operating point of a voltage source, a resistor and a 2D PN diode, compared with the load-line intersection of the standalone diode I-V and with a standalone solve at the coupled diode voltage.

| Supply (V) | R (ohm) | Mixed-mode Vd (V) | Load-line Vd (V) | dV (mV) | Current error vs standalone solve |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.8 | 2000 | 0.56557 | 0.56515 | 0.42 | 1.5e-11 % |
| 1.0 | 500 | 0.61580 | 0.61540 | 0.40 | 0 |
| 1.5 | 100 | 0.68768 | 0.68750 | 0.18 | 8.5e-14 % |

The load-line voltage difference comes from linear interpolation of the 10 mV standalone grid. At the coupled bias the device current matches the standalone solve to roundoff.

![Resistor-loaded diode operating points](../figures/mixedmode/diode_loadline.png)

### Resistor-loaded NMOS inverter

A 2D NMOS (L = 1 um, tox = 15 nm, W = 2 um) with a 10 kohm load and VDD = 1.8 V. The mixed-mode DC sweep was compared with standalone NMOS solves at the same gate and drain voltages.

- Maximum KCL residual: 2.0e-12 A
- Maximum drain-current difference versus the standalone device: 1.4e-8 %
- Equivalent output-voltage difference: 2e-5 mV

![Resistor-loaded NMOS inverter](../figures/mixedmode/nmos_resistor_inverter.png)

The square markers are the standalone drain current at the mixed-mode bias, converted back to an output voltage through the load line. They coincide with the mixed-mode VTC.

### CMOS inverter DC transfer curve

A 2D NMOS (W = 2 um) and a 2D PMOS (W = 4 um) form a CMOS inverter. At every mixed-mode bias the NMOS and PMOS terminal currents agree with standalone solves of the same devices: maximum relative current difference 5.4e-11, and the NMOS/PMOS current balance holds to 1.9e-7 relative. The switching threshold is Vm = 0.859 V.

![CMOS inverter DC transfer curve](../figures/mixedmode/cmos_inverter_vtc.png)

## Not validated

These results are stored under `results/unvalidated/mixedmode/` and are not shown as validated figures.

- **Diode reverse recovery versus the stored-charge formula** `t_s = tau * ln(1 + I_F / I_R)`. The simulated storage time is 53-73 % shorter than this lumped formula. The lumped formula assumes the stored charge decays as Q/tau with a uniform distribution. For the long-base diode used here, the diffusion solution of Kingston (1954), `erf(sqrt(t_s/tau)) = I_F/(I_F+I_R)`, is the appropriate reference: with a current-source drive the simulated storage time was within 5.8 % of Kingston at I_F/I_R = 1 and 16 % at I_F/I_R = 0.5. Voltage-driven RL circuits did not show a flat reverse-current plateau, so their storage time depends strongly on the chosen end-of-storage criterion. The current-source run also drives the blocking diode to a very large reverse voltage after recovery, which makes the step size collapse.
- **CMOS inverter transient versus the BSIM4/ngspice result.** With the same devices, mixed-mode t_pd = 140.9 ps and BSIM4/ngspice t_pd = 207.7 ps (-32 %). The DC switching thresholds also differ: 0.859 V versus 0.945 V (86 mV). The mixed-mode DC currents agree with the standalone TCAD devices, so the difference comes from the compact model: the fitted card has zero overlap capacitances and was fitted to I-V only, and BSIM4 capacitances were not fitted to the TCAD displacement charge. This is a compact-model comparison, not a literature or analytic check.
- **Three-stage TCAD ring oscillator.** Not completed. A run with six live 2D MOSFETs did not finish within the available time.

## Limitations

- Two-level Newton only; no monolithic coupling.
- No AC small-signal mixed-mode analysis.
- The internal compact MOSFET is a simplified model, as noted above.
- Transient step control is based on Newton iteration counts, not on a local truncation error estimate.
