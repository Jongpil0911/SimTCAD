# 다층 전달행렬(TMM) 광학 솔버

`simtcad.device.tmm_optics`는 다층 반도체·유전체 적층 구조에 대한 정확한 $2\times 2$ 복소 전달행렬법(Born & Wolf 1999; Heavens 1955; Byrnes 2016)을 구현해요.

## 해석 검증

![다층 TMM 광학 검증](../figures/tmm_optics_validation.png)

| 벤치마크 | 기준 유형 | 오차 |
|---|---|---|
| 단일 계면 Fresnel 반사율 및 Brewster 각 ($R_p(\theta_B)=0$) | `analytic` | $< 10^{-12}$ |
| 이상적 $\lambda/4$ 반사방지막 ($R(\lambda_0)=0$) | `analytic` | $< 10^{-12}$ |
| Fabry–Pérot 슬랩 vs Airy 공식 | `analytic` | $< 10^{-12}$ |
| 8쌍 $\lambda/4$ DBR 거울 최대 반사율 | `analytic` (Born & Wolf) | $< 10^{-10}$ |
| 흡수 Si/ARC 적층 에너지 보존 ($R+T+A=1$) | `analytic` | $< 10^{-12}$ |
