# Impact Ionisation and Breakdown Voltage

**English** | [한국어](breakdown_ko.md)


Based on published original papers, SimTCAD couples impact ionisation to the two-dimensional drift-diffusion (DD) solver. The breakdown voltage is obtained in two ways: a post-processing method that evaluates the ionisation integral from the electric field, and a self-consistent method that inserts the generation term into the continuity equations and solves for the current as well.

| File | Role |
|---|---|
| `src/simtcad/device/impact.py` | Ionisation-coefficient models and coefficient tables |
| `src/simtcad/device/impact_solver.py` | Couples the generation term and its analytic Jacobian to the 2D Newton solver |
| `src/simtcad/device/ionization_integral.py` | Ionisation integrals along grid lines and electric field lines |
| `src/simtcad/device/breakdown.py` | Voltage sweeps, series resistor, analytic calculation for abrupt junctions |
| `src/simtcad/device/breakdown_deck.py` | Runs breakdown-specific decks |

Units: driving force `F` and field `E` in V/cm, ionisation coefficient `α` in cm⁻¹, temperature `T` in K. Two-dimensional currents are per cm of depth (A/cm).

## 1. Generation rate and continuity equations

Each impact-ionisation event creates one electron-hole pair. The local generation rate is

```math
G_{ii}=s\,\frac{\alpha_n(F_n)\,|\mathbf J_n|+\alpha_p(F_p)\,|\mathbf J_p|}{q},\qquad s\in[0,1]
```

where `s` is a continuation factor (`scale`, default 1) that scales the generation term. The steady-state continuity equations are

```math
\nabla\cdot\mathbf J_n=-q\,(G_{ii}-R),\qquad \nabla\cdot\mathbf J_p=+q\,(G_{ii}-R)
```

where `R` is SRH and Auger recombination. Electrons and holes are generated in equal numbers, so the total charge is conserved.

In the discretisation, the generation is computed from the Scharfetter–Gummel currents `I_{n,e}` and `I_{p,e}` of each semiconductor edge `e=(u,v)`. The current implementation integrates the generation per edge as `(α_n |I_{n,e}| + α_p |I_{p,e}|) d_e s/q`, where `d_e` is the edge length. This value is split equally between the two end nodes, excluding Dirichlet ohmic-contact nodes. Each edge is responsible for an area given by its width times its length, and only the current component along the edge is used. For currents flowing diagonally, the sum of the absolute axial components is therefore used instead of the vector magnitude. Analytic derivatives with respect to the currents and driving forces are added to the Newton Jacobian, but derivatives through the field dependence of the mobility are not included.

Because of the hole switching point of the van Overstraeten–de Man model and the absolute value of the driving force, the derivatives of the coefficients and generation rate are discontinuous at some points. In all models, `α=0` is set for driving forces of 1000 V/cm or less for numerical stability.

## 2. Ionisation-coefficient models

### 2.1 Chynoweth form [1]

```math
\alpha_{n,p}(F)=a_{n,p}\exp\left(-\frac{b_{n,p}}{F}\right)
```

This empirical expression describes, with an exponential function, the probability that a high-energy carrier gains the ionisation threshold energy. `1/a` corresponds to the mean distance between ionising collisions at high field, and `b` to a characteristic field given by the threshold energy divided by the carrier mean free path. The SimTCAD `chynoweth` model uses the 300 K coefficients of van Overstraeten–de Man below without temperature correction. It does not use separate coefficient values from the original Chynoweth 1958 paper.

### 2.2 van Overstraeten–de Man (1970) [2]

A phonon temperature factor is applied to piecewise Chynoweth expressions.

```math
\alpha(F,T)=\gamma(T)\,a(F)\,\exp\left(-\frac{\gamma(T)\,b(F)}{F}\right),
\qquad
\gamma(T)=\frac{\tanh\!\left(\hbar\omega_{op}/2k_BT_0\right)}{\tanh\!\left(\hbar\omega_{op}/2k_BT\right)}
```

`ℏω_op = 0.063 eV`, `T₀ = 300 K`. As the temperature rises, the optical-phonon occupation increases, the carrier mean free path decreases and `γ > 1`, so the ionisation coefficient decreases in the high-field region [4]. For holes, the low-field coefficients (`F < E₀`) and high-field coefficients (`F ≥ E₀`) switch at the transition field `E₀ = 4×10⁵ V/cm`. At the switching point the two hole coefficients differ by less than 2%, but the slope is discontinuous. The switch is decided by `F` itself, not by `γF`.

| Carrier | Applied driving force (V/cm) | Measured range in the original paper (V/cm) | a (cm⁻¹) | b (V/cm) |
|---|---|---|---|---|
| Si electrons | all | 1.75×10⁵ – 6×10⁵ | 7.03×10⁵ | 1.231×10⁶ |
| Si holes | F < 4×10⁵ | 1.75×10⁵ – 4×10⁵ | 1.582×10⁶ | 2.036×10⁶ |
| Si holes | F ≥ 4×10⁵ | 4×10⁵ – 6×10⁵ | 6.71×10⁵ | 1.693×10⁶ |

Outside the measured range, the expression of the nearest interval is extrapolated unchanged.

### 2.3 Okuto–Crowell (1975) [3]

The implemented general form is

```math
\alpha(F,T)=a\,[1+c(T-T_0)]\,F^{\gamma}\exp\left\{-\left[\frac{b\,[1+d(T-T_0)]}{F}\right]^{\delta}\right\},\qquad T_0=300\ \text{K}
```

The Si defaults are `γ = 1` and `δ = 2` for both electrons and holes. At higher temperature, the increase of `b` outweighs the increase of `a`, so the ionisation rate near breakdown decreases.

| Carrier | a (V⁻¹) | b (V/cm) | c (K⁻¹) | d (K⁻¹) | γ | δ |
|---|---|---|---|---|---|---|
| Si electrons | 0.426 | 4.81×10⁵ | 3.05×10⁻⁴ | 6.86×10⁻⁴ | 1 | 2 |
| Si holes | 0.243 | 6.53×10⁵ | 5.35×10⁻⁴ | 5.67×10⁻⁴ | 1 | 2 |

These values were checked against a table reproduced in the published literature (J. Phys. Conf. Ser. 1391, 012017 (2019), Table 1). That table prints `c_n` as 3.05×10⁻⁵, which is regarded as a misprint; SimTCAD uses 3.05×10⁻⁴. This temperature coefficient does not affect the 300 K validation.

### 2.4 GaN: Cao et al. (2021) [5]

This is the default GaN model. It uses the Chynoweth-form coefficients corresponding to Eqs. (3) and (6) of the original paper.

```math
\alpha(F,T)=a\,[1+c_T(T-T_0)]\,\exp\left\{-\frac{b\,[1+d_T(T-T_0)]}{F}\right\},\qquad T_0=298\ \text{K}
```

| Carrier | a (cm⁻¹) | b (V/cm) | c_T (K⁻¹) | d_T (K⁻¹) |
|---|---|---|---|---|
| GaN electrons | 2.77×10⁸ | 3.20×10⁷ | 3.09×10⁻³ | 5.03×10⁻⁴ |
| GaN holes | 8.53×10⁶ | 1.48×10⁷ | 3.23×10⁻³ | 7.02×10⁻⁴ |

Unlike Si, the exponential coefficient of holes in GaN is smaller, so hole ionisation is relatively strong.

### 2.5 GaN: Ji et al. (2019) [6]

These are room-temperature coefficients measured on GaN homojunctions, without temperature dependence.

| Carrier | a (cm⁻¹) | b (V/cm) |
|---|---|---|
| GaN electrons | 2.11×10⁹ | 3.689×10⁷ |
| GaN holes | 4.39×10⁶ | 1.80×10⁷ |

If `material` is `GaN`, Ji 2019 is selected when `name="ji"`, and Cao 2021 for any other name. If AlGaN or AlN is specified, the GaN coefficients are currently used unchanged. Each coefficient can be changed by passing it directly to `electron` and `hole` of `ImpactIonizationModel`.

## 3. Choice of driving force

| Deck value | Electron driving force | Hole driving force |
|---|---|---|
| `grad_quasi_fermi` (default) | `\|∇φ_n\|` | `\|∇φ_p\|` |
| `electric_field` | `\|E_{n,∥}\|` | `\|E_{p,∥}\|` |

With Boltzmann statistics, `J_n = -q μ_n n ∇φ_n` and `J_p = -q μ_p p ∇φ_p`. The quasi-Fermi gradient is directly linked to the carrier transport flux, so in thermal equilibrium, where diffusion and drift cancel, the driving force is zero even if the electric field is large. On a grid edge it is computed as

```math
F_n=\frac{1}{d}\left|\Delta\psi+\Delta V_n-V_T\ln\frac{n_v}{n_u}\right|,\qquad
F_p=\frac{1}{d}\left|\Delta\psi+\Delta V_p+V_T\ln\frac{p_v}{p_u}\right|
```

`ΔV_n` and `ΔV_p` correspond to band-edge changes at heterojunctions. `electric_field` is `|Δψ+ΔV_{n,p}|/d`, i.e. the same expression without the logarithmic terms. In both cases the component parallel to the edge is used.

At a MOS surface, even if there is a strong vertical field towards the gate, carriers flow along the surface and are nearly in equilibrium in the vertical direction. Using the full electric-field magnitude therefore overestimates ionisation at the gate edges. In the depletion layer of a reverse-biased diode, the two driving forces are similar. In minority-carrier regions with extremely small carrier densities, numerical density errors can affect `grad_quasi_fermi` through the logarithmic terms.

The general post-processing functions for ionisation integrals (`ionization_integral_solver`, `ionization_integrals`) use the electrostatic-field magnitude regardless of the driving-force setting. Only the MOSFET validation script computes the integrals of both driving forces separately along the surface line.

## 4. Ionisation-integral criterion

If electrons enter at `x=0` and holes at `x=W`, the electron and hole ionisation integrals are [7]

```math
I_n=\int_0^W \alpha_n(x)\exp\left[-\int_0^x(\alpha_n-\alpha_p)\,dx'\right]dx,
```

```math
I_p=\int_0^W \alpha_p(x)\exp\left[-\int_x^W(\alpha_p-\alpha_n)\,dx'\right]dx.
```

From the steady-state current relations, `1-I_p = (1-I_n)\exp[\int_0^W(\alpha_n-\alpha_p)dx]`, so both integrals reach 1 simultaneously. If `α_n=α_p=α`, they reduce to `I=\int α\,dx`. The criterion and the multiplication factor are

```math
I=\max(I_n,|I_p|)=1\quad(\text{breakdown}),\qquad M_n=\frac{1}{1-I_n}\quad(I_n<1)
```

The cumulative and outer integrals use the trapezoidal rule, and the exponents are clamped at ±700. The two values may differ slightly because of numerical error.

In two dimensions, either axis-parallel grid lines are used, or field lines are traced in both directions with a second-order Runge–Kutta method starting from the nodes with the largest field (9 by default), and the maximum is taken. Grid-line and field-line integrals do not automatically remove insulator segments, so it must be checked that the path does not leave the semiconductor.

`ionization_integral_bv` raises the voltage without impact-ionisation feedback, computes `I(V)` and linearly interpolates between the two points that bracket 1. An exception is raised for non-converged bias points, because they can produce spurious fields.

In the depletion approximation of an abrupt p⁺/n junction,

```math
E_m=\sqrt{\frac{2qN_{eff}(V+V_{bi})}{\varepsilon}},\qquad
W=\frac{2(V+V_{bi})}{E_m},\qquad
E(x)=E_m\left(1-\frac{x}{W}\right)
```

and `I(V)=1` is solved with Brent's method for this triangular field. `N_{eff}=N_DN_A/(N_D+N_A)`, or `N_{eff}=N_D` for a one-sided junction. This calculation does not depend on the device mesh and is used to separate differences between coefficient models from discretisation errors.

The multiplication factor can also be fitted to Miller's empirical expression `M=1/[1-(V/BV)^n]` (`miller_fit`).

## 5. Breakdown sweeps

### 5.1 Voltage sweep and current compliance (`method="voltage"`)

The voltage of the specified terminal is changed adaptively from `start` to `stop`. If a step does not converge, the solver returns to the previous state and halves the step. If the Newton iteration takes 8 iterations or fewer, the step is increased by a factor of 1.5 (up to the maximum step); if it takes more than 30, the step is halved. The breakdown voltage is extracted in the following order.

1. Stop when `|I|` reaches `compliance` or more. `ln|I|` is linearly interpolated against voltage between the previous and current points.
2. If the sweep stops before the compliance and the last current is at least 100 times the median leakage current, report the last converged voltage.
3. Otherwise, if the current reached 10⁴ times the leakage current, report that voltage; if not, report the last converged voltage.

The BV from the compliance criterion depends on the chosen `compliance`. The second and third criteria are auxiliary estimates, so `bv_criterion` and `stopped_by` in the output should be checked as well. The default compliance in decks is 10⁻⁴ A/cm and can be disabled with `compliance="none"`.

### 5.2 Series resistor (`method="resistor"`)

The sweep follows the load line of an external series resistor `R`.

```math
V_a=V+\operatorname{sgn}(V_{a,stop})\,R\,|I(V)|
```

At each external voltage `V_a`, the terminal voltage `V` is found by the secant method with at most 40 iterations. In two dimensions, the unit of `R` is Ω·cm. Even when the current rises sharply, the voltage drop is taken by the resistor, so the nearly vertical breakdown knee can be passed. Because this is an outer iteration rather than a single coupled system of device, solver and resistor, the iteration can fail for large resistances or abrupt current changes.

### 5.3 Post-breakdown curves

`method="curve"` increases the voltage beyond the knee and searches for high-current solutions. `arclength_sweep` only re-parameterises the points obtained this way by `s=\int\sqrt{dV^2+d(\log_{10}|I|)^2}` and interpolates them at equal spacing; it is not a true arc-length continuation that couples an arc-length constraint to the Newton equations. `current_boundary_sweep`, which prescribes the current and finds the voltage, also assumes that the current increases monotonically with voltage.

## 6. Usage

```bash
python -m simtcad.device.breakdown_deck decks/pn_bv_abrupt.otd -o results
python -m simtcad.device.breakdown_deck decks/mosfet_bv.otd -o results
```

```text
Models {
    T = 300.0
    avalanche_model = "van_overstraeten"          # van_overstraeten | okuto_crowell | chynoweth | none
    avalanche_material = "Si"                     # Si | GaN
    avalanche_driving_force = "grad_quasi_fermi"  # grad_quasi_fermi | electric_field
}
Sequence {
    Equilibrium { Poisson }
    Breakdown(terminal="drain", start=0.0, stop=60.0, compliance=1.0e-4, method="voltage") {
        Coupled { Poisson Electron Hole }
    }
}
```

`method` is one of `voltage`, `resistor` (additionally `resistance=...`), `ionization_integral` and `curve`. The voltage direction is chosen according to the physical structure. For example, a p⁺/n diode with the anode on the left is given a negative anode voltage.

GaN abrupt junctions are computed from Python.

```python
from simtcad.device.breakdown import gan_abrupt_bv
print(gan_abrupt_bv(Nd=1e16, T=298.0, model="cao"))
print(gan_abrupt_bv(Nd=1e16, model="ji"))
```

Reproducing the validation:

```bash
python scripts/validate_breakdown.py --only abrupt
python scripts/validate_gan_breakdown.py
python scripts/validate_mosfet_breakdown.py
python -m pytest -q tests/test_breakdown.py
```

The main runner (simtcad.flow.run_deck_file) also handles the Breakdown step above. Breakdown sweeps of GaN HEMT structures can also be requested through the main runner; if the material is omitted, the Cao 2021 coefficients are selected automatically. In TOML decks, set mode = "breakdown" in [solve].

Triage sends 2D Si MOSFETs and pn diodes that contain Avalanche or ComputeIonizationIntegrals to this breakdown analysis. MOSFETs use a compliance of 10⁻⁴ A/cm and diodes 10⁻⁵ A/cm. 3D, transient/AC analyses and coupled impact ionisation in GaN are not converted automatically by triage.

## 7. Validation results

### 7.1 Si abrupt p⁺/n junctions (300 K)

Si abrupt-junction breakdown voltages are **unvalidated**: with the default literature coefficients they deviate substantially from the Sze–Gibbons empirical expression over much of the doping range, so the values are not reported here.

### 7.2 GaN non-punch-through abrupt junctions

The ionisation integral was computed for a one-sided junction with a triangular field, `ε_r=8.9` and `V_bi=3.2 V`. The reference temperature is 298 K, and the results are compared with Eq. (9) of Cao 2021.

```math
BV_{Cao}(298\ \text{K})=1.477\times10^{15}\,N_D^{-0.746}\ \text{V}
```

| N_D (cm⁻³) | Cao integral (V) | Maximum field (MV/cm) | Cao Eq. (9) (V) | Cao error | Ji integral (V) | Ji error | Cao 398 K (V) | Temperature coefficient (%/K) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1e15 | 10274.6 | 2.044 | 9536.3 | +7.7% | 14188.3 | +48.8% | 10907.3 | 0.0616 |
| 2e15 | 5877.9 | 2.187 | 5686.1 | +3.4% | 7982.0 | +40.4% | 6217.6 | 0.0578 |
| 3e15 | 4250.8 | 2.278 | 4201.9 | +1.2% | 5710.1 | +35.9% | 4486.7 | 0.0555 |
| 5e15 | 2833.8 | 2.402 | 2870.4 | -1.3% | 3750.4 | +30.7% | 2982.6 | 0.0525 |
| 1e16 | 1643.1 | 2.587 | 1711.5 | -4.0% | 2126.6 | +24.3% | 1722.3 | 0.0482 |
| 2e16 | 958.4 | 2.796 | 1020.5 | -6.1% | 1210.3 | +18.6% | 1000.3 | 0.0437 |
| 3e16 | 701.2 | 2.931 | 754.1 | -7.0% | 871.9 | +15.6% | 730.0 | 0.0410 |
| 5e16 | 474.4 | 3.116 | 515.2 | -7.9% | 577.8 | +12.2% | 492.2 | 0.0375 |
| 1e17 | 280.6 | 3.397 | 307.2 | -8.7% | 331.7 | +8.0% | 289.7 | 0.0325 |

The temperature coefficient is `[BV(398 K)/BV(298 K)-1]/100 K`. A positive temperature coefficient appears at all doping levels, which is characteristic of avalanche breakdown. The integrals with the Cao coefficients agree with Eq. (9) to within −8.7% to +7.7% for 1×10¹⁵–1×10¹⁷ cm⁻³. The Ji coefficients give values 8.0–48.8% higher than the same Cao expression, because the coefficients measured in the two papers differ. The values of order 10 kV in the lightly doped range are calculations for an ideal infinite planar junction and would realistically require a thick drift layer.

![GaN breakdown voltage versus doping](../figures/breakdown/gan_bv_vs_doping.png)

### 7.3 MOSFET off-state drain breakdown

MOSFET drain breakdown is **unvalidated**: it has not been checked against experiments or published references.

## 8. Limitations

- **The Sze–Gibbons expression is itself empirical.** It fits abrupt-junction data of several semiconductors with a single power law, so it is not an exact answer. The deviations below are differences from this empirical expression and are not equivalent to measurement errors.
- Si abrupt-junction breakdown is **unvalidated** against the Sze–Gibbons empirical expression; accurate predictions require calibration with data in the doping range of interest.
- In heavily doped junctions above about 1×10¹⁷ cm⁻³, the depletion layer becomes thin and band-to-band tunnelling (Zener breakdown) can dominate. Band-to-band and trap-assisted tunnelling can be enabled optionally ([tunneling.md](tunneling.md)). If they are disabled, the breakdown voltage in this range can be computed higher than in reality, and even when enabled, coefficient calibration is needed in the heavily doped range. When tunnelling dominates, the temperature coefficient of the breakdown voltage also becomes negative.
- The GaN Cao integrals differ from Cao Eq. (9) by −9…+8% for 1×10¹⁵–1×10¹⁷ cm⁻³. GaN coefficients vary considerably between publications (compare Ji 2019), and the GaN validation is limited to parallel-plane junctions in the depletion approximation. There are no coefficients specific to AlGaN/AlN and none for SiC.
- There is no true arc-length continuation, and snapback is not supported as a validated feature. Convergence of the series-resistor and current-controlled methods is also not guaranteed.
- Because the models are local-field models, the distance over which carriers gain energy (dead space) and nonlocal transport are neglected. In short channels or for abrupt field variations, the generation rate can be overestimated [9].
- The temperature is an input that is uniform over the whole device. It is not coupled to self-heating, and there are no dedicated models for dielectric breakdown or curved junction terminations. Coupled DD impact ionisation is implemented for the two-dimensional steady-state solver and is not separately coupled to 3D, transient analysis or the Rust engine.
- The generation term is inserted by wrapping the NumPy/SciPy functions referenced by the `solver2d` module at run time. The coupling can therefore break if the solver implementation changes. Exceptions during the generation calculation are recorded in `_impact_error`.
- Both the depletion approximation, including `gan_abrupt_bv`, and the numerical solutions use default coefficients that are not calibrated to experimental data.

## 9. References

1. A. G. Chynoweth, "Ionization Rates for Electrons and Holes in Silicon," Phys. Rev. **109**, 1537–1540 (1958). [doi:10.1103/physrev.109.1537](https://doi.org/10.1103/physrev.109.1537)
2. R. Van Overstraeten and H. De Man, "Measurement of the ionization rates in diffused silicon p-n junctions," Solid-State Electron. **13**, 583–608 (1970). [doi:10.1016/0038-1101(70)90139-5](https://doi.org/10.1016/0038-1101(70)90139-5)
3. Y. Okuto and C. R. Crowell, "Threshold energy effect on avalanche breakdown voltage in semiconductor junctions," Solid-State Electron. **18**, 161–168 (1975). [doi:10.1016/0038-1101(75)90099-4](https://doi.org/10.1016/0038-1101(75)90099-4)
4. C. R. Crowell and S. M. Sze, "Temperature dependence of avalanche multiplication in semiconductors," Appl. Phys. Lett. **9**, 242–244 (1966). [doi:10.1063/1.1754731](https://doi.org/10.1063/1.1754731)
5. L. Cao et al., "Temperature Dependence of Electron and Hole Impact Ionization Coefficients in GaN," IEEE Trans. Electron Devices **68**, 1228–1234 (2021). [doi:10.1109/TED.2021.3054355](https://doi.org/10.1109/TED.2021.3054355)
6. D. Ji, B. Ercan and S. Chowdhury, "Experimental determination of impact ionization coefficients of electrons and holes in gallium nitride using homojunction structures," Appl. Phys. Lett. **115**, 073503 (2019). [doi:10.1063/1.5099245](https://doi.org/10.1063/1.5099245)
7. S. M. Sze and K. K. Ng, *Physics of Semiconductor Devices*, 3rd ed., Wiley (2007), ch. 2. [doi:10.1002/0470068329](https://doi.org/10.1002/0470068329)
8. S. M. Sze and G. Gibbons, "Avalanche breakdown voltages of abrupt and linearly graded p-n junctions in Ge, Si, GaAs, and GaP," Appl. Phys. Lett. **8**, 111–113 (1966).
9. G. Hong, J. Fossum, "Implementation of nonlocal model for impact-ionization current in bipolar circuit simulation and application to SiGe HBT design optimization", IEEE Transactions on Electron Devices 42, 1166-1173 (1995). [doi:10.1109/16.387252](https://doi.org/10.1109/16.387252)

## Coupling to GaN devices

Python APIs such as `breakdown_sweep`, `resistor_sweep` and `ionization_integral_bv` inspect the device regions with the default `material="auto"`. If GaN, AlGaN or AlN regions are present, the Cao 2021 coefficients are used; otherwise the Si coefficients are used. To use the Ji 2019 coefficients, set the model name to `ji`. The GaN coefficients are also applied approximately to AlGaN and AlN.

Coupled impact-ionisation analysis of GaN HEMTs is not yet stable. Convergence has been confirmed only when the quasi-Fermi driving force is applied at low bias to a converged DC solution of a depletion-mode HEMT; starting directly from equilibrium or raising the drain voltage can fail to converge. The `electric_field` driving force includes heterojunction band offsets in the edge field and is therefore not suitable for GaN HEMTs. For this reason, the GaN breakdown validation is limited to ionisation-integral results. If impact ionisation is enabled in the Rust engine, it raises an error instead of silently ignoring the generation term.
