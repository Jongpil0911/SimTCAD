# Hydrodynamic (에너지 균형) 수송 모델

SimTCAD는 동료심사 원문 논문에 기반한 clean-room 1D 결합 Poisson + 전자 연속 + 전자 에너지 균형 유한체적 솔버(`simtcad.device.hydrodynamic.HydrodynamicSolver1D`)와 2D 정상상태 전자 에너지 균형 솔버(`solve_energy_balance_2d`)를 제공해요.

- K. Bløtekjær, *IEEE Trans. Electron Devices* **17**(1), 38–47 (1970).
- R. Stratton, *Phys. Rev.* **126**(6), 2002–2014 (1962).
- G. Baccarani and M. R. Wordeman, *Solid-State Electron.* **28**(4), 407–416 (1985).
- W. Hänsch and M. Miura-Mattausch, *J. Appl. Phys.* **60**(2), 650–656 (1986).

## 문헌 및 해석 검증 결과

![Hydrodynamic 수송 검증](../figures/hydrodynamic_overshoot.png)

| 벤치마크 | 기준 유형 | 기준값 | SimTCAD FVM | 오차 / 비율 |
|---|---|---:|---:|---:|
| 균일 Si $T_n$ ($2.5\,\text{kV/cm}$) | `analytic` (Baccarani–Wordeman 1985) | 316.22 K | 316.25 K | 0.010% |
| 균일 Si $T_n$ ($5.0\,\text{kV/cm}$) | `analytic` (Baccarani–Wordeman 1985) | 355.64 K | 356.09 K | 0.125% |
| 균일 Si $T_n$ ($10.0\,\text{kV/cm}$) | `analytic` (Baccarani–Wordeman 1985) | 461.18 K | 464.79 K | 0.783% |
| 1D $n^+$-$n$-$n^+$ ($0.3\,\mu\text{m}$, $1.5\,\text{V}$) 최대 속도 | `analytic` ($v_{\text{sat}} = 1.07\times 10^7\,\text{cm/s}$) | DD: $1.021\times 10^7\,\text{cm/s}$ | HD: $1.425\times 10^7\,\text{cm/s}$ | **1.33× $v_{\text{sat}}$** 오버슈트 ($T_{\text{peak}} = 2265\,\text{K}$) |
