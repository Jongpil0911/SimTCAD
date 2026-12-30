# 06. AI Design Agent 및 ML 대리모델 연구 전략 (AI & ML Surrogate)

[English](06_ai_ml_surrogate.md) | **한국어**

SimTCAD는 단순한 수치 해석기를 넘어, **AI가 시뮬레이션 설계 루프를 직접 구동하고(LLM + MCP), 머신러닝 대리모델이 탐색을 가속하며(GP-BO / Neural Operator), 물리 솔버가 최종 진실(Ground Truth)을 보증하는 AI-Assisted TCAD**를 핵심 연구 축으로 삼습니다.

특히 개발자(Jongpil Jeong)의 전문 연구 분야인 **딥러닝·영상처리·컴퓨터비전(2D/3D 공간 필드 복원, 다중 스케일 특징 추출)**은 반도체 소자 내부의 2D/3D 정전위 $\psi(x,y)$ 및 캐리어 밀도 $n(x,y), p(x,y)$ 필드를 **"물리 영상(Physics Field Image)"**으로 취급하는 Neural Operator 연구와 직결됩니다.

---

## 1. AI Design Agent 아키텍처 (`simtcad.ai`)

### 1.1 프로바이더 독립 LLM 어댑터 (`LLMAdapter`)
특정 상용 LLM 벤더에 종속되지 않도록 `complete_json(system_prompt, user_prompt)` 단일 인터페이스를 정의했습니다.
- **지원 백엔드**: OpenAI (`OPENAI_API_KEY`), Anthropic (`ANTHROPIC_API_KEY`), xAI (`XAI_API_KEY`), 로컬 Ollama/vLLM (`SIMTCAD_LLM_BASE_URL`), 그리고 오프라인 결정론적 폴백(`OfflineHeuristicAdapter`).
- **보안 원칙**: API 키는 환경변수에서만 읽으며, 저장소·덱·로그에 일절 커밋하지 않습니다.

### 1.2 MCP 기반 폐루프 오케스트레이션 (`simtcad.mcp_server`)
`simtcad.mcp_server`는 다음 4개 도구를 MCP 표준으로 노출합니다.
- `run_deck(deck_path, output_root)`: `.toml` 또는 `.otd` 덱 실행 및 스윕 수행
- `list_results(results_root)`: 완료된 시뮬레이션 매니페스트 및 지표 조회
- `get_iv(csv_path)`: 바이어스–전류 시계열 배열 반환
- `design_device(goal_prompt, max_evals, provider)`:

  ![AI 소자 설계 흐름](../diagrams/design_device_pipeline_ko.svg)


### 1.3 물리 솔버 Ground Truth 가드레일 (Hallucination Prevention)
LLM이나 ML 대리모델이 예측한 수치($V_{th}$, $I_{\text{on}}$, $BV$ 등)는 **절대 단독으로 최종 결과로 채택하지 않습니다.**
1. 탐색 단계: LLM/GP-BO가 다음 후보 파라미터(예: $N_A, t_{ox}, L_g$)를 제안
2. 평가 단계: 모든 후보는 실제 `DeviceSolver2D`로 수치 해석
3. 검증 단계: 최종 우승 설계안은 독립된 물리 솔버 재실행(`verified_by_physics_solver == True`)과 수렴 확인(`converged == True`)을 통과해야만 리포트 및 TOML 덱으로 확정

---

## 2. 2단계 ML 대리모델 로드맵

### Stage A (현재 MVP 구현): Gaussian Process + Bayesian Optimization (`GaussianProcessSurrogate`)
- **대상**: 소수(2~10개)의 설계 변수($N_A, N_D, t_{ox}, L_g, x_j, \tau_{\text{SRH}}$) → 스칼라 성능 지표($V_{th}, SS, I_{\text{on}}/I_{\text{off}}, n$) 매핑.
- **기법**: 등방성 RBF 커널 Cholesky GP + Expected Improvement(EI) 획득 함수.
- **장점**: 5~15회 이내의 소수 물리 시뮬레이션만으로 목표 $V_{th}$에 수렴(offline 테스트에서 5회 평가 내 목표 $V_{th}=0.70\,\text{V}$ 근접 및 물리 검증 통과).

### Stage B (Phase 2–3 연구 주제): 2D/3D 필드 예측 Neural Operator (FNO / U-Net / DeepONet)
개발자의 영상처리·컴퓨터비전 역량을 극대화할 수 있는 **독립 논문 주제**입니다.

1. **문제 정식화 (Image-to-Image / Operator Learning)**:
   - **입력 텐서** $\mathcal{I}(x,y) \in \mathbb{R}^{C_{\text{in}} \times H \times W}$: 도핑 맵 $\text{arcsinh}(C/2n_i)$, 유전율 마스크 $\varepsilon(x,y)$, 전극 경계 조건 맵(Source/Drain/Gate/Bulk 전압 채널)
   - **출력 텐서** $\mathcal{O}(x,y) \in \mathbb{R}^{3 \times H \times W}$: 정전위 $\psi(x,y)$, $\log_{10} n(x,y)$, $\log_{10} p(x,y)$
2. **모델 아키텍처**:
   - **Fourier Neural Operator (FNO-2D)** 또는 **Physics-Informed U-Net**: 전역 푸아송 장거리 상호작용(주파수 공간 전역 커널)과 접합부 급격한 경계(공간 컨볼루션)를 동시에 포착.
3. **물리 손실(Physics-Informed Loss) + 하이브리드 뉴턴 초기값(ML-Warmstart)**:
   - 순수 데이터 손실 $\mathcal{L}_{\text{data}}$에 이산 유한체적 푸아송/연속방정식 잔차 $\mathcal{L}_{\text{PDE}} = \|F_{\text{FVM}}(\hat{\psi}, \hat{n}, \hat{p})\|_2^2$를 결합.
   - **실전 가속 전략(ML-Warmstart Newton)**: 대리모델이 예측한 $(\hat{\psi}, \hat{n}, \hat{p})$를 `DeviceSolver2D` 뉴턴 솔버의 **초기 추정값(initial guess)**으로 씁니다. 최종 해는 여전히 물리 솔버가 구하므로 정확도는 솔버의 수렴 허용오차로 정해집니다. 추론 시간을 포함해 뉴턴 반복을 얼마나 줄이는지는 아직 측정하지 않았으며, 측정한 뒤에만 보고합니다. 관련 선행 연구로 TCAD 초기값을 CNN으로 예측한 연구(Han 외, IEEE TED 2021)와 FNO 기반 초기값 연구(SISPAD 2024)가 있습니다.
4. **Active Learning + 워크스테이션 학습 자동화**:
   - GP 불확실성 또는 PDE 잔차 $\|F_{\text{FVM}}\|$가 큰 설계점을 자동으로 선별하여 Linux 워크스테이션에서 `DeviceSolver2D`로 정답 데이터를 추가 생성하고 모델을 점진 재학습합니다.
