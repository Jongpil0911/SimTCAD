# 실험계획법(DOE), 반응표면(RSM), 전역 민감도 및 파레토 최적화

`simtcad.doe`는 TCAD 파라미터 연구를 위한 실험계획·반응표면·전역 민감도·다목적 파레토 분석 도구예요.

- **샘플러**: `full_factorial`, `latin_hypercube`(McKay 등 1979, maximin 선택), `central_composite`(Box–Wilson CCD), `sobol_samples`(준난수 Sobol 수열). 선형·로그 스케일 `ParamSpec`을 지원해요.
- **반응표면 모델링**: `QuadraticRSM`이 정규화 좌표 $z \in [-1, 1]^d$에서 2차 다항식을 피팅하고 $R^2$, RMSE, 주효과 계수를 계산해요.
- **전역 민감도**: `sobol_sensitivity`가 Saltelli(2010)/Jansen 추정기로 1차($S_1$)와 총효과($S_T$) Sobol 지수를 구해요.
- **다목적 최적화**: `pareto_front`가 상충하는 TCAD 목표($R_{\text{on,sp}}$ vs $BV$, $I_{\text{on}}$ vs $I_{\text{off}}$ 등)의 비지배 파레토 프런트를 추출해요.

## 해석 검증

| 항목 | 기준 유형 | 결과 |
|---|---|---|
| LHS 1D 층화($N=20$) | `analytic` | 구간당 정확히 1개 샘플 |
| CCD + `QuadraticRSM` (3D 2차 함수) | `analytic` | $R^2 = 1.000000$, RMSE $< 10^{-11}$ |
| Ishigami Sobol 지수 ($N_{\text{base}}=2048$) | `analytic` ($S_1 \approx 0.3139, S_2 \approx 0.4424, S_{T3} \approx 0.2437$) | 모든 지수 오차 $\pm 0.03$ 이내 |
| 전력소자 $(R_{\text{on,sp}}, BV)$ 파레토 필터 | `analytic` | 정확한 비지배 해 집합 추출 |
