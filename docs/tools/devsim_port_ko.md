# DEVSIM 핵심 기능 선별 이식 (SimTCAD)

SimTCAD는 오픈소스 TCAD인 [DEVSIM](https://github.com/devsim/devsim)(Copyright 2013–2026 DEVSIM LLC, Apache License 2.0)에서 SimTCAD에 없으면서 현재 문제를 직접 해결하는 4가지 기능만 선별해 이식했습니다. 이미 구현되어 있거나 별도로 진행 중인 기능은 제외했습니다.

## 1. 선별 기준 (이식 vs. 제외)

| DEVSIM 기능 | 결정 | SimTCAD 모듈 | 사유 |
|---|---|---|---|
| Gmsh `.msh`(v2/v4) 2D 비정형 삼각 메시 + Voronoi 외심 제어체적 (`GmshLoader`, `TriangleEdgeCouple`, `TriangleNodeVolume`) | **이식** | `simtcad.geom.gmsh_mesh2d`, `simtcad.device.unstructured_solver2d` | 트렌치·곡면·필드 플레이트 모서리 세분화 등 정형 격자의 한계를 해소. |
| 기호 수식 평가 및 자동 미분 (`AutoEquation` / `MathEval`) | **이식 (SymPy)** | `simtcad.device.symbolic_model` | 솔버 내부 수정 없이 사용자 정의 재결합·트랩·계면 전하 모델을 뉴턴 야코비안에 직접 결합. |
| 확장 정밀도 (`float128`) 모드 | **이식 (`mpmath` quad, 34자리)** | `simtcad.device.extended_precision` | 4H-SiC / GaN 오프상태 누설전류에서 `float64` 자릿수 소거 잡음을 제거. |
| 선택형 DEVSIM 교차 검증 백엔드 | **이식 (선택형)** | `simtcad.device.devsim_backend` | `devsim` 패키지 설치 시에만 지연 임포트해 솔버 간 교차 검증 수행(문헌 검증 아님). |
| 혼합 모드 회로 소자 | **제외** | — | 별도 혼합 모드 작업에서 진행 중. |
| 소신호 AC / 잡음 해석 | **제외** | `simtcad.device.ac` | SimTCAD에 이미 구현됨. |
| 재료 물성 데이터베이스 | **제외** | `simtcad.materials*` | SimTCAD에 Si, SiO2, SiN, GaN, AlGaN, AlN, 4H-SiC, SiGe가 이미 구현됨. |
| 희소 선형 솔버 | **제외** | `simtcad.device.linsolve` | SuperLU, UMFPACK, Pardiso, AMG, cuDSS가 이미 구현됨. |
| 3D 비정형 사면체 메시 | **보류** | — | 당면한 2D 전력·MOS 소자 병목을 먼저 해결하고 추후 확장. |

## 2. 검증 결과 (해석식 및 정형 메시 기준)

### 2.1 Gmsh 2D 비정형 삼각 메시 및 Voronoi FVM 솔버

DEVSIM의 `TriangleEdgeCouple`과 `TriangleNodeVolume` 정의($V_{t,e} = \frac{1}{4} w_{t,e} L_e$)를 따라 외심 기반 Voronoi 이중 에지 폭과 노드 제어체적을 계산합니다. DEVSIM 기본 예제 `gmsh_diode2d.msh`(노드 501개, 삼각형 922개)에서 Voronoi 제어체적 총합은 기하학적 삼각형 면적 합과 상대오차 `0.00e+00`으로 일치했습니다.

- **Si PN 다이오드 ($N_a=10^{17}$, $N_d=10^{16}\text{ cm}^{-3}$, $L=2\ \mu\text{m}$):**
  - 내장 전위 $V_{bi}$: 해석식 `0.77384 V`, 정형 `0.77384 V`, Gmsh 비정형 `0.77384 V`, 15% 교란 Delaunay `0.77384 V`.
  - 순방향 I-V ($0.1\text{–}0.6\text{ V}$): 정형 vs. Gmsh 비정형 최대 상대오차 `0.012%`, 정형 vs. 15% 교란 Delaunay 최대 상대오차 `3.20%`(`0.6 V`에서 `0.057%`).
- **Si MOS 커패시터 ($t_{\text{ox}}=10\text{ nm}$, $N_a=10^{17}\text{ cm}^{-3}$, $V_g \in [-1.5, +1.5]\text{ V}$):**
  - 표면 전위 $\psi_s$가 정형 메시와 Gmsh 비정형 메시 간 최대 `6.11e-16 V` 이내로 일치했습니다.

![Gmsh 비정형 메시 검증](../figures/devsim_unstructured_validation.png)

### 2.2 SymPy 기호 수식 API 및 확장 정밀도 오프상태 누설전류

- **기호 SRH 모델 일치성:** `SymbolicNodeModel`로 SRH 재결합 식을 정의하고 `sympy.diff` 자동 야코비안으로 2D PN 다이오드를 풀었을 때, 내장 SRH와 전류 상대오차 `0.0`(`0.6 V`에서 둘 다 `2.7084462053 A/cm^2`)으로 완전히 일치했습니다.
- **4H-SiC 오프상태 누설전류 (`float64` vs. Quad 정밀도 `dps=34`):**
  - 역바이어스 $V = -1.0\text{ V}$($n_i = 8.54\times 10^{-9}\text{ cm}^{-3}$, $V_{bi} = 2.925\text{ V}$)에서 `float64`는 자릿수 소거 잡음 바닥(`+3.62e-14 A/cm^2`, 부호 오류)에 걸립니다.
  - Quad 정밀도(`dps=34`, IEEE binary128 상당)는 실제 음의 SRH 생성 누설전류 `-6.84e-27 A/cm^2`를 정확히 계산해 잡음 바닥을 **12.7자릿수** 낮췄고, `-0.5 V`에서 `-5.0 V`까지 해석적 상한 아래에서 단조롭게 증가합니다.

![확장 정밀도 및 기호 수식 검증](../figures/devsim_precision_and_symbolic.png)

## 3. 미검증 / 비문헌 결과 분리

문헌·해석식 검증에 해당하지 않는 결과는 `docs/figures/`에서 제외하고 `results/unvalidated/devsim_port/`에 분리 보관했습니다.
- 선택형 DEVSIM 솔버 간 다이오드 I-V 교차 검증(`0.4–0.6 V` 구간 차이 `0.06%–1.36%`, 솔버 비교이므로 문헌 검증 아님).
- GaN 필드 플레이트 2D 정전기 비정형 메시 수렴 확인($V_d=300\text{ V}$, 대상 논문의 게이트 리세스 깊이 및 Si 기판 모델 부재로 미검증 유지).

## 4. 라이선스 및 출처 표기

DEVSIM(Apache-2.0, `Copyright 2013–2026 DEVSIM LLC`)에서 파생된 알고리즘과 파일 목록은 `NOTICE`, `THIRD_PARTY.md` 및 각 소스 파일 헤더에 명시했습니다.
