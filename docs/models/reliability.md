# Device Reliability Models (NBTI, HCI, TDDB)

`simtcad.device.reliability` implements three canonical peer-reviewed semiconductor reliability models:

- **NBTI** (Alam & Mahapatra, *Microelectronics Reliability* 45, 71–81, 2005): Reaction–Diffusion power-law $\Delta V_{\text{th}}(t)$ ($n = 1/6$ for $H_2$, $n = 1/4$ for $H$), fractional recovery, and a 1D coupled Reaction–Diffusion PDE solver (`nbti_rd_pde_1d`).
- **HCI** (Hu et al., *IEEE TED* 32(2), 375–385, 1985): Lucky-Electron Model substrate current $I_{\text{sub}}$, gate current $I_g$, and lifetime law $\tau (I_d / W) = H (I_{\text{sub}}/I_d)^{-m}$ ($m = \phi_{it}/\phi_i \approx 2.85$).
- **TDDB** (McPherson & Mogul, *J. Appl. Phys.* 84, 1513, 1998; Chen, Holland & Hu, *IEEE TED* 32, 413, 1985): Thermochemical $E$-model, Anode-Hole-Injection $1/E$-model, and Weibull CDF with oxide-area scaling.

## Analytic Validation

![Device reliability models validation](../figures/reliability_models.png)

| Model | Check | Reference Type | Result |
|---|---|---|---|
| NBTI 1D R-D PDE | Diffusion-limited log–log slope | `analytic` ($n = 0.25$) | Matches $0.25 \pm 0.03$ |
| HCI LEM | $\log(\tau I_d/W)$ vs $\log(I_{\text{sub}}/I_d)$ slope | `analytic` ($-m = -2.846$) | Exact match |
| TDDB Weibull | $10\times$ area scaling $t_{63}$ shift | `analytic` ($F(t_{63}) = 1 - e^{-1}$) | Exact match |
