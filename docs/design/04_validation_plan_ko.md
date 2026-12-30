# 04. 검증 계획 (Validation Plan)

[English](04_validation_plan.md) | **한국어**

TCAD 시뮬레이터의 신뢰성은 **"물리 법칙 보존 + 해석해 일치 + 독립 참조 솔버(DEVSIM) 교차 검증(예정) + AI 제안안의 솔버 재검증"**의 4단계 계층으로 보증합니다.

---

## 1. 4단계 검증 체계 (Verification & Validation Hierarchy)

1. **Level 1 — 수학적·물리적 불변량 검증 (Unit Verification)**:
   - Bernoulli 함수 극한/항등식($B(-x)-B(x)=x$)
   - 열평형 재결합 소거($np=n_i^2 \Rightarrow R_{\text{SRH}}=R_{\text{Auger}}=0$)
   - 전체 제어체적 합 일치 및 단자 전류 보존 법칙($\sum_c I_c = 0$, 목표 $< 10^{-12}\,\text{A/cm}$)
2. **Level 2 — 해석해 비교 (Analytic Theory Benchmarks)**:
   - **PN 다이오드**: 유한 중성영역 보정 Shockley 방정식, 저주입 이상 계수($n \approx 1.0\text{--}1.1$)
   - **장채널 MOSFET**: 1D 공핍 근사 문턱전압 $V_{th} = V_{FB} + 2\phi_F + Q_{\text{dep}}/C_{ox}$, Shichman–Hodges 포화/선형 특성, 문턱하 스윙 $SS \ge 60\,\text{mV/dec}$
3. **Level 3 — 독립 오픈소스 TCAD 교차 검증 계획 (Cross-Code Benchmark with DEVSIM)**:
   - 다른 해석 도구와의 교차 비교는 향후 계획으로, SimTCAD와 DEVSIM에 동일한 2D 격자 좌표, 도핑 프로파일, 물성치, 경계조건을 입력하여 수행할 예정입니다.
4. **Level 4 — AI Design Agent 검증 가드레일 (AI Verification Gate)**:
   - LLM 또는 GP-BO 대리모델이 제안한 모든 최종 설계안은 반드시 `DeviceSolver2D`로 독립 재해석(`verified_by_physics_solver == True`)을 통과해야만 승인됩니다.

---

## 2. MVP v0.1 소자 검증 현황

MVP v0.1의 2D PN 다이오드 및 장채널 n-MOSFET 시뮬레이션은 공개 문헌이나 해석 이론과의 정량적 일치가 확인되지 않은 **미검증(unvalidated)** 상태입니다. DEVSIM과의 교차 비교는 향후 수행할 계획입니다.
