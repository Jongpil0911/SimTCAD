# SiGe HBT (phase 1)

Modules: `src/simtcad/materials_sige.py`, `src/simtcad/device/hbt.py`, benchmark `scripts/hbt_benchmark.py`, tests `tests/test_hbt.py`, references `docs/refs/hbt.bib`.

## Material inputs

The bandgap and valence-band offset expressions below are input data taken from the literature; they are not results computed by the solver.

Pseudomorphic Si$_{1-x}$Ge$_x$ on Si(001):

- Bandgap reduction: $\Delta E_g = 0.896x - 0.396x^2$ eV (Robbins PL fit, quoted as Eq. (4) of Yang et al. 2004; consistent with People 1985 and Lang/People/Bean 1985).
- Valence-band offset $\Delta E_v = 0.71x$ (Yang et al. 2004 Eq. (16); Van de Walle & Martin 1986). $\Delta E_c = \Delta E_v - \Delta E_g$ is small (about -0.02 eV at x = 0.2): the offset is valence-band dominated.
- DOS (unvalidated): $N_c$ unchanged, $N_v/N_v(\mathrm{Si}) = 1 - 0.6x$ (coarse approximation).
- Alloy mobility (unvalidated): $\mu_n$ ratio $1/(1+1.5x)$, $\mu_p$ ratio $1/(1+x)$ (engineering approximation, not fitted).

| x | dEg (eV) | dEv (eV) | dEc (eV) |
|---|---|---|---|
| 0.1 | 0.0856 | 0.071 | -0.0146 |
| 0.2 | 0.1634 | 0.142 | -0.0214 |
| 0.3 | 0.2332 | 0.213 | -0.0202 |

## Structure

Planar npn cross-section: n+ subcollector, n collector (2e17, 0.3 um), p base (5e18, 60 nm), n emitter stripe (1e20) with p extrinsic-base wings carrying the base contacts on the top surface. Side contacts directly on the intrinsic base are not used because an ohmic contact pins minority electrons.

Ge profiles: box (x = 0.2), graded 0 -> 0.2 and 0.1 -> 0.2 (x increases from emitter side to collector side). Graded bases are split into 12 layers.

## Analytic collector-current ratio (Kroemer / Moll-Ross), in own words

In a thin base the electron quasi-Fermi level is flat and the hole quasi-Fermi level is fixed by the base bias, so

```math
J_C = \frac{q\,(e^{V_{BE}/V_T}-1)}{\int_{base} p\,dy/(q D_n n_{ie}^2)} .
```

With $n_{ie}^2 = n_{i,Si}^2\,\gamma\,e^{\Delta E_g(y)/kT}$ and equal base doping, the ratio to a Si base is $W_B / \int e^{-\Delta E_g/kT}/(\gamma D_{n,r})\,dy$.

- Box: $\gamma D_{n,r}\, e^{\Delta E_g(0)/kT}$.
- Linear grade from $\Delta E_g(0)$ to $\Delta E_g(0)+\Delta E_{g,g}$:
  $\gamma D_{n,r}\, e^{\Delta E_g(0)/kT}\,\dfrac{\Delta E_{g,g}/kT}{1-e^{-\Delta E_{g,g}/kT}}$.

Because the fitted $\Delta E_g(x)$ is slightly quadratic, the code integrates the actual profile numerically.

## Result (V_BE = 0.6 V, V_CB = 0)

| Device | Ic ratio vs Si | analytic |
|---|---|---|
| graded 0->0.2, base 120 nm (24 layers), alloy mobility off | 6.63 | 6.63 |

Figures: `results/hbt/sige_bands_vs_x.png` (material inputs) and `results/hbt/ic_ratio_vs_analytic.png`.
Reproduce with `PYTHONPATH=src python scripts/hbt_benchmark.py`.

![SiGe HBT analytic current ratio](figures/hbt/ic_ratio_vs_analytic.png)

*SiGe HBT collector-current ratio relative to Si compared with the analytic Kroemer / Moll–Ross expression. The numerical ratio is 6.627 and the analytic ratio is 6.635 (relative error −0.12%).*

## Literature inputs and tags

| Quantity | Reference value | Tag | Source |
|---|---|---|---|
| strained SiGe bandgap vs x | Robbins PL fit, 1.17 - 0.896x + 0.396x^2 (4.2 K) | measured (PL) | Yang 2004 citing Robbins; doi:10.1088/0268-1242/19/10/002 |
| strain-reduced gap | calculated strained gap | analytic/theoretical | People 1985, doi:10.1103/PhysRevB.32.1405 |
| strained gap | absorption measurement | measured | Lang, People, Bean 1985, doi:10.1063/1.96331 |
| valence offset | ~0.74x extrapolated; 0.71x | analytic/theoretical | Van de Walle & Martin 1986, doi:10.1103/PhysRevB.34.5621 |
| Ic enhancement | Kroemer/Moll-Ross expression | analytic | Kroemer 1982, doi:10.1109/PROC.1982.12226 |

## Unvalidated

The following remain in the code but are unvalidated: Ic and gain ratios of the box Ge profile, of the thin graded base, and of the graded base with nonzero Ge at the emitter side; absolute current gain and Gummel plots; fT; and the DOS and alloy-mobility factors.
`scripts/hbt_benchmark.py --unvalidated` writes these results to `results/unvalidated/hbt/`, which is git-ignored.
No comparison with measured Gummel curves of a published device has been made.
