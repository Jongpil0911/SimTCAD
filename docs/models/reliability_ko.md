# 소자 신뢰성 모델 (NBTI, HCI, TDDB)

`simtcad.device.reliability`는 동료심사 원문 논문에 기반한 세 가지 대표 신뢰성 모델을 제공해요.

- **NBTI** (Alam & Mahapatra, *Microelectronics Reliability* 45, 71–81, 2005): 반응-확산(R-D) 거듭제곱 법칙 $\Delta V_{\text{th}}(t)$ ($H_2$: $n = 1/6$, $H$: $n = 1/4$), 회복 모델, 그리고 1D 결합 반응-확산 PDE 솔버(`nbti_rd_pde_1d`).
- **HCI** (Hu 등, *IEEE TED* 32(2), 375–385, 1985): Lucky-Electron 모델 기판 전류 $I_{\text{sub}}$, 게이트 전류 $I_g$, 수명 법칙 $\tau (I_d / W) = H (I_{\text{sub}}/I_d)^{-m}$ ($m = \phi_{it}/\phi_i \approx 2.85$).
- **TDDB** (McPherson & Mogul 1998; Chen, Holland & Hu 1985): 열화학 $E$-모델, 양극 정공 주입 $1/E$-모델, 산화막 면적 스케일링 포함 Weibull 누적 분포.

## 해석 검증

![소자 신뢰성 모델 검증](../figures/reliability_models.png)

| 모델 | 검증 항목 | 기준 유형 | 결과 |
|---|---|---|---|
| NBTI 1D R-D PDE | 확산 지배 구간 로그-로그 기울기 | `analytic` ($n = 0.25$) | $0.25 \pm 0.03$ 일치 |
| HCI LEM | $\log(\tau I_d/W)$ vs $\log(I_{\text{sub}}/I_d)$ 기울기 | `analytic` ($-m = -2.846$) | 정확히 일치 |
| TDDB Weibull | $10\times$ 면적 스케일링 $t_{63}$ 이동 | `analytic` ($F(t_{63}) = 1 - e^{-1}$) | 정확히 일치 |
