# AlGaN/GaN HEMT Physics Models (SimTCAD)

**English** | [한국어](gan_hemt_ko.md)


This document summarises the GaN-based heterojunction models added to SimTCAD and their validation results. The implementation uses only equations and parameters from the published literature; no commercial TCAD code, manual text or UI was used.

## 1. Scope

- Materials: wurtzite GaN, AlN, AlGaN, p-GaN (Mg), SiN passivation.
- Structure generation: quasi-1D Schottky capacitor `build_gan_1d_cap`, depletion-mode (D-mode) HEMT `build_gan_hemt_dmode_2d`, p-GaN gate enhancement-mode (E-mode) HEMT `build_gan_hemt_pgate_2d`.
- Decks: `decks/gan_hemt_dmode.otd` (+`.ots`), `decks/gan_hemt_pgate.otd` (+`.ots`).
- Physics: heterojunction Scharfetter–Gummel fluxes, spontaneous and piezoelectric polarisation interface charges, surface polarisation charge and surface donor traps, incomplete Mg ionisation, buffer acceptor traps, Schottky gate, 2DEG mobility and lateral-field velocity saturation.
- Reports: for GaN runs, `simtcad report` plots Id–Vg, the vertical band diagram under the gate, electron-density cross-sections and ns(Vg).
- AI design: `simtcad design "HEMT Vth = -3 V" --provider offline` tunes the barrier thickness and Al composition to match the Vth (1 mA/mm constant-current method) of a D-mode HEMT.

## 2. Material parameters

| Quantity | GaN | AlN | Alloy |
|---|---:|---:|---|
| Eg (300 K) [eV] | 3.42 | 6.13 | Eg(x) = (1−x)·3.42 + x·6.13 − b·x(1−x), default b = 0.7 eV |
| Electron affinity χ [eV] | 4.10 | — | χ(x) = 4.10 − 0.70·[Eg(x) − 3.42] |
| εr | 8.9 | 8.5 | Linear interpolation |
| Psp [C/m²] | −0.029 | −0.081 | Linear interpolation |
| a0 [Å] | 3.189 | 3.112 | Linear interpolation |
| e31, e33 [C/m²] | −0.49, 0.73 | −0.60, 1.46 | Linear interpolation |
| C13, C33 [GPa] | 103, 405 | 108, 373 | Linear interpolation |

The default band-gap bowing is the recommended value b = 0.7 eV of Vurgaftman & Meyer (2003). An earlier reference calculation used the Ambacher-type value b = 1.0 eV and εr(GaN) = 9.5, so `bowing_eg=1.0` was specified explicitly in the reference comparison. The conduction-band offset ratio is ΔEc/ΔEg = 0.70.

### Polarisation

Growth is Ga-face [0001], and +y points towards the surface. The in-plane strain and piezoelectric polarisation of a layer grown pseudomorphically on relaxed GaN are

```
eps_xx = (a_GaN − a(x)) / a(x)
P_pz   = 2 · eps_xx · (e31 − e33 · C13/C33)
```

The bound interface charge is obtained by integrating ρ_P = −∇·P across the interface:

```
sigma_P = P_lower − P_upper
```

At the AlGaN (top)/GaN (bottom) interface, sigma_P > 0, which attracts the 2DEG electrons. At the p-GaN/AlGaN interface, sigma_P < 0, which depletes the 2DEG and produces enhancement-mode operation. On the surface of the ungated access regions, sigma_top = P_top (negative) is placed as a fixed sheet charge and compensated by Ibbetson surface donors. `polarization_scale` is a diagnostic knob that multiplies all polarisation charges together; its default is 1.0. It was not adjusted to fit results during validation.

## 3. Heterojunction drift-diffusion

The conduction- and valence-band reference positions at each node, relative to the reference material (the narrowest band gap), are

```
Ec0 = chi_ref − chi + Eg_ref/2
Ev0 = Ec0 − Eg
```

and with the electrostatic potential ψ, Ec = Ec0 − ψ and Ev = Ev0 − ψ. With Boltzmann statistics,

```
n = Nc · exp((ψ − Ec0 − φn)/VT)
p = Nv · exp((Ev0 − ψ + φp)/VT)
```

Defining the band-parameter potentials

```
Vn = −Ec0 + VT · ln(Nc/ni_ref)
Vp = −Ev0 − VT · ln(Nv/ni_ref)
```

gives n = ni_ref · exp((ψ + Vn − φn)/VT), so the generalised Scharfetter–Gummel expressions can be used unchanged on edges where the material changes.

```
Jn = q · (Dn/d) · [ n_v · B(δn) − n_u · B(−δn) ],   δn = (ψ_v − ψ_u + Vn_v − Vn_u)/VT
Jp = q · (Dp/d) · [ p_u · B(δp) − p_v · B(−δp) ],   δp = (ψ_v − ψ_u + Vp_v − Vp_u)/VT
B(x) = x/(exp(x) − 1)
```

In equilibrium the quasi-Fermi levels are flat, so the flux across a heterojunction vanishes. The control volume of an interface node accounts for the change in density of states caused by the band offsets of the adjacent cells through an exp(ΔVn/VT) weight.

For heterojunction problems, the unknowns are taken as (ψ/VT, ln n, ln p) and row equilibration is applied, in order to reduce the magnitude difference between rows with p ~ 1e−40 cm⁻³ in wide-band-gap regions and rows with n ~ 1e20 cm⁻³ in the 2DEG. The polarisation charge is ramped from 0 to 1 in the equilibrium Poisson solve.

### Schottky gate

```
ψ_s = Ec0 − φB + Vg,    φB = ΦM − χ
```

φB can also be given directly. The default gate-metal work function is 5.15 eV. The gate is an ideal blocking boundary; the gate current is not computed.

## 4. Incomplete ionisation and traps

```
ND+ = ND / (1 + n/n1),   n1 = (Nc/gD) · exp(−ED/VT)
NA− = NA / (1 + p/p1),   p1 = (Nv/gA) · exp(−EA/VT)
```

For Si donors in GaN, ED ≈ 15 meV; for Mg acceptors in p-GaN, EA = 0.17 eV and gA = 4. At Mg = 1.5e19 cm⁻³, the room-temperature ionised fraction is only a few percent.

The steady-state SRH trap occupancy is

```
ft = (cn·n + cp·p1t) / [ cn·(n + n1t) + cp·(p + p1t) ]
```

The charge of an acceptor-type trap is −q·Nt·ft, and that of a donor-type trap is +q·Nt·(1 − ft). Carbon acceptor traps in the buffer, at Ev + 0.9 eV with a default of 1e17 cm⁻³, make the buffer semi-insulating. Surface donors in the access regions have a default density of 5e13 cm⁻², at Ec − 1.4 eV for the D-mode device and Ec − 1.2 eV for the p-GaN structure. Only steady-state trap occupancy is treated; there is no transient emission.

## 5. Mobility

- Low field: Caughey–Thomas doping-dependent mobility. In the 2DEG channel region (15 nm below the channel/barrier interface, between source and drain), the `gan_2deg` model uses a fixed 2DEG mobility µ2DEG (default 1500 cm²/Vs).
- High field: Canali form µ(E) = µ0 / [1 + (µ0·E/vsat)^β]^(1/β). `gan_2deg` uses only the lateral (horizontal-edge) field for velocity saturation, so that the confining field perpendicular to the 2DEG is not mistakenly counted as a scattering field. ∂µ/∂ψ is included analytically in the Jacobian.
- `gan_farahmand` uses the electron mobility expression of Farahmand et al. (2001), including negative differential mobility.

## 6. Threshold-voltage extraction

- Maximum-gm linear extrapolation: the Vg where the tangent at the point of maximum gm intersects Id = 0. For Vd ≤ 0.2 V, Vd/2 is subtracted.
- Constant-current method: the Vg at which |Id| = 1 mA/mm, found by linear interpolation of log Id.

Currents are computed for a grid width of 1 cm (= 10 mm), so A/mm = I[A] × 0.1. Bias points that did not converge are excluded from Vth extraction, and the excluded points are recorded.

## 7. Validation

Reproduction: `.venv/bin/python scripts/run_gan_validation.py` (latest run 412.6 s). Results are written to `results/gan_validation/` (not included in the repository).

### 7.1 1D AlGaN/GaN capacitor ns vs the Ambacher charge-control expression

Schottky gate, 22 nm barrier, 300 K. Ambacher(EF) is the expression including the interface Fermi level EF; Ambacher(EF=0) is the EF = 0 approximation.

| x (Al) | d [nm] | ns simulated [cm⁻²] | Ambacher(EF) [cm⁻²] | Error vs EF | Error vs EF=0 |
|---:|---:|---:|---:|---:|---:|
| 0.15 | 22 | 5.662e12 | 5.598e12 | +1.14% | −2.76% |
| 0.20 | 22 | 8.449e12 | 8.385e12 | +0.76% | −2.33% |
| 0.25 | 22 | 1.130e13 | 1.124e13 | +0.57% | −1.99% |
| 0.30 | 22 | 1.422e13 | 1.416e13 | +0.45% | −1.73% |
| 0.35 | 22 | 1.719e13 | 1.713e13 | +0.37% | −1.52% |
| 0.25 | 14 | 9.830e12 | 9.767e12 | +0.65% | — |
| 0.25 | 18 | 1.073e13 | 1.066e13 | +0.60% | — |
| 0.25 | 26 | 1.170e13 | 1.164e13 | +0.55% | — |
| 0.25 | 30 | 1.200e13 | 1.193e13 | +0.53% | — |

All points converged. Because Boltzmann statistics are used, EF of the degenerate 2DEG is not reproduced exactly, but the results agree with the Ambacher expression including EF to within 1.2%.

### 7.2 2D GaN HEMT devices

The depletion-mode and p-GaN-gate enhancement-mode HEMT decks are **unvalidated** against published literature or analytic references; their results are therefore not reported here.

## 8. Figures

![1D AlGaN/GaN 2DEG sheet density compared with the Ambacher charge-control expression](../figures/gan_hemt/fig1_gan_ambacher_1d.png)

## 9. Limitations

- No quantum corrections (density gradient, Schrödinger–Poisson). The 2DEG is represented as an accumulation of classical Boltzmann electrons; subbands of the triangular well and wave-function penetration are not included.
- The 1D validation above uses Boltzmann statistics. For the degenerate 2DEG and heavily doped p-GaN, results differ from Fermi–Dirac statistics (see [fermi_dirac.md](fermi_dirac.md)).
- No self-heating. High-power saturation current and negative output conductance are not reproduced.
- Traps are treated with steady-state occupancy only. Current collapse, gate lag and frequency dispersion are not computed.
- No gate leakage, tunnelling, impact ionisation or breakdown. The Schottky gate is an ideal blocking boundary.
- In the p-GaN structure, some gate biases do not converge at high Vd, and the solution can depend on the sweep path.
- The Vg = −4 V output curve of the D-mode standard deck has an unphysical current step.

## 10. References

1. O. Ambacher et al., "Two-dimensional electron gases induced by spontaneous and piezoelectric polarization charges in N- and Ga-face AlGaN/GaN heterostructures," *J. Appl. Phys.* 85, 3222 (1999).
2. O. Ambacher et al., "Two dimensional electron gases induced by spontaneous and piezoelectric polarization in undoped and doped AlGaN/GaN heterostructures," *J. Appl. Phys.* 87, 334 (2000).
3. I. Vurgaftman and J. R. Meyer, "Band parameters for nitrogen-containing semiconductors," *J. Appl. Phys.* 94, 3675 (2003).
4. M. Farahmand et al., "Monte Carlo simulation of electron transport in the III-nitride wurtzite phase materials system," *IEEE Trans. Electron Devices* 48, 535 (2001).
5. J. P. Ibbetson et al., "Polarization effects, surface states, and the source of electrons in AlGaN/GaN heterostructure field effect transistors," *Appl. Phys. Lett.* 77, 250 (2000).
