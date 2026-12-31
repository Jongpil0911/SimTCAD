# 과도 격자 열해석 솔버 및 패키지 RC 네트워크

`simtcad.device.thermal_transient`는 표면 열유속, 고정 방열판, 패키지 열저항($R_{\text{th,pkg}}$) 경계조건을 지원하는 1D 과도 격자 열방정식 솔버(Crank–Nicolson / BDF1 FVM)와 다단 Foster RC 과도 열임피던스 네트워크(`FosterThermalNetwork`)를 제공해요.

## 해석 검증

![과도 열해석 검증](../figures/thermal_transient_validation.png)

| 벤치마크 | 기준 유형 | 최대 상대 오차 |
|---|---|---:|
| 반무한 Si 일정 열유속 $\Delta T(0, t) \propto \sqrt{t}$ | `analytic` (Carslaw & Jaeger 1959) | $< 0.5\%$ |
| 100-$\mu$m Si 슬랩 계단 가열 $\Delta T(x, 500\,\mu\text{s})$ | `analytic` (Fourier 코사인 급수) | $< 0.5\%$ |
| 유한 슬랩 + 패키지 $R_{\text{th,pkg}}$ 정상상태 | `analytic` ($q_0(L/\kappa + R_{\text{th,pkg}})$) | $< 1.0\%$ |
| 3단 Foster RC $Z_{\text{th}}(t)$ | `analytic` | $< 10^{-9}$ |
