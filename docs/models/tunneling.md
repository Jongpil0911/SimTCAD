# Band-to-Band Tunnelling, Trap-Assisted Tunnelling and Gate Tunnelling

**English** | [한국어](tunneling_ko.md)


The models were implemented with equations and coefficients from published papers. Fields are in V/cm, generation rates in cm⁻³ s⁻¹ and current densities in A/cm².

## Models and inputs

- **Local Kane BTBT [1, 3]:** `G0 = A E^P exp(−B/E)`. For the Si indirect transition, `A = 3.29e15`, `B = 2.38e7 V/cm`, `P = 2.5`; for the direct transition, `A = 1.35e20`, `B = 1.01e8 V/cm`, `P = 2`. The unit of `A` is cm⁻³ s⁻¹ (cm/V)^P. Only one of the two transitions is selected; they are not summed automatically.
- **Hurkx statistical factor [2]:** `R_BTBT = G0 D`, `D = (np − ni²)/[(n + ni)(p + ni)]`. It is zero in thermal equilibrium and approaches −1 in a reverse-biased depletion layer where the minority-carrier density is far below ni.
- **Simplified Schenk model [4]:** includes phonon-absorption and phonon-emission branches and is matched to the indirect Kane generation rate at 1 MV/cm.
- **Hurkx TAT [2]:** multiplies the SRH recombination rate by `1 + Γ(E)`. The default tunnelling mass is 0.25 m0 and the trap is at mid-gap.
- **Gate tunnelling [5, 6]:** for a Si/SiO₂ barrier of 3.15 eV and an oxide mass of 0.42 m0, `J = A E² exp(−B/E)`, `A = 1.165e-6 A/V²`, `B = 2.475e8 V/cm`. When the oxide voltage is smaller than the barrier, the WKB exponent of a trapezoidal barrier is used.

BTBT and TAT are coupled to the two-dimensional Python Newton solver with analytic Jacobians. The gate current is computed in post-processing.

```text
Models {
    band2band = "kane_indirect"   # none | kane_indirect | kane_direct | schenk
    band2band_field = "grad_psi"  # grad_psi | path
    tat = false
    tat_mt = 0.25
    gate_tunneling = "fn"         # none | fn
}
```

In Python, use `enable_tunneling(solver, btbt="kane_indirect", tat=False)`. An example is `decks/zener_btbt.otd`.

## Breakdown voltage of heavily doped Si junctions

Breakdown voltages of heavily doped Si junctions with band-to-band tunnelling are **unvalidated**: the computed values do not agree quantitatively with the literature, so they are not reported here.

## Kane generation rate and reverse current

Between 0.3 and 3 MV/cm, the local indirect Kane generation rate agrees with an independent evaluation of the same formula to a relative error of about 1e-14. This checks the implementation of the formula; it is not an experimental validation. 
![Kane generation rate](../figures/tunneling/kane_rate_vs_field.png)

## Fowler–Nordheim gate current

Results for MOSFETs with oxide thicknesses of 5, 7 and 10 nm were compared with an independent SI-unit FN formula and a numerically integrated WKB barrier exponent. For all 42 FN points and 15 direct-tunnelling points, the absolute relative error is below 2×10⁻⁶%. For a 7 nm oxide at V_G = 6 V, E_ox = 8.511 MV/cm and J = 1.9828×10⁻⁵ A/cm².

![FN current](../figures/tunneling/fn_gate_leakage.png)

Fields above about 10 MV/cm (to the right of the dotted line) are extrapolations used to check the formula.

## TAT

Trap-assisted tunnelling is **unvalidated** against measurements or published references.

## Reproduction

```bash
uv run python scripts/validate_tunneling.py bv --junction 'p+n' --workers 6
uv run python scripts/validate_tunneling.py bv --junction 'p+n+' --workers 6
uv run python scripts/validate_tunneling.py kane
uv run python scripts/validate_tunneling.py mesh
uv run python scripts/validate_tunneling.py fn
uv run python scripts/validate_tunneling.py tat
uv run pytest tests/test_tunneling.py
```

The BV calculation saves each sweep, so it can be resumed after an interruption. Add `--refresh` to recompute. All figures use SciencePlots `['science', 'ieee']` at 300 DPI.

## Remaining limitations

- Heavily doped breakdown and TAT are unvalidated (see above); the Si coefficients were not calibrated. This validation uses Boltzmann statistics and a fixed band gap.
- Only local BTBT is supported. Nonlocal tunnelling paths and forward Esaki characteristics were not validated.
- The simplified Schenk model was matched to Kane only at 1 MV/cm. At 3 MV/cm it is about 16 times larger than indirect Kane.
- Many avalanche sweeps stop at the knee, so the † values are approximate estimates.
- BTBT/TAT coupling is limited to the two-dimensional Python steady-state solver. Gate tunnelling is not coupled self-consistently.
- The validation scope is limited to Si.

## References

1. E. O. Kane, "Theory of Tunneling," J. Appl. Phys. **32**, 83 (1961).
2. G. A. M. Hurkx, D. B. M. Klaassen, M. P. G. Knuvers, "A new recombination model for device simulation including tunneling," IEEE Trans. Electron Devices **39**, 331 (1992).
3. K.-H. Kao et al., "Direct and Indirect Band-to-Band Tunneling in Germanium-Based TFETs," IEEE Trans. Electron Devices **59**, 292 (2012).
4. A. Schenk, "Rigorous theory and simplified model of the band-to-band tunneling in silicon," Solid-State Electron. **36**, 19 (1993).
5. M. Lenzlinger, E. H. Snow, "Fowler-Nordheim Tunneling into Thermally Grown SiO2," J. Appl. Phys. **40**, 278 (1969).
6. K. F. Schuegraf, C. Hu, IEEE Trans. Electron Devices **41**, 761 (1994).
7. S. M. Sze, G. Gibbons, "Avalanche breakdown voltages of abrupt and linearly graded p-n junctions in Ge, Si, GaAs, and GaP," Appl. Phys. Lett. **8**, 111 (1966).
8. S. M. Sze, K. K. Ng, *Physics of Semiconductor Devices*, 3rd ed., Wiley (2007).
