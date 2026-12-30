# 02. 시스템 아키텍처 (Architecture)

[English](02_architecture.md) | **한국어**

## 1. 계층형 아키텍처 개요

SimTCAD는 **AI Design Agent 계층 → 워크플로/덱 계층 → 기하·공정·소자 물리 커널 계층 → 시각화·GUI 모델러 계층**의 4계층 구조로 설계됩니다.

```text
+--------------------------------------------------------------------------+
|  Layer 4: User & AI Interaction                                          |
|  - CLI (simtcad run / design / mcp)                                     |
|  - AI Design Agent (simtcad.ai: LLM Adapter + GP-BO + Neural Surrogate) |
|  - MCP Server (run_deck, list_results, get_iv, design_device)            |
|  - [Planned] Web GUI Modeler (TS + Three.js/vtk.js, browser client)     |
+--------------------------------------------------------------------------+
                                    |
                                    v
+--------------------------------------------------------------------------+
|  Layer 3: Experiment Workbench & Command Front-End                       |
|  - simtcad.flow: DAG Node Runner, Cartesian Sweep, JSON/CSV Store       |
|  - simtcad.deck: Native .otd/.ots Parser + @param@ Substitution + TOML  |
+--------------------------------------------------------------------------+
                                    |
         +--------------------------+--------------------------+
         v                                                     v
+-------------------------------+       +----------------------------------+
|  Layer 2A: Geometry & Process |       |  Layer 2B: Device Physics Solver |
|  - simtcad.geom (Mesh2D FVM) |------>|  - simtcad.device (Solver2D)    |
|  - simtcad.fab (Deal-Grove,  |       |    * Box-Integration FVM         |
|    Implant, Anneal, ViennaPS) |       |    * Scharfetter-Gummel Flux     |
|  - [Planned] C++ Kernel via   |       |    * Exact Sparse Analytical Jac |
|    pybind11 (OCCT/Gmsh/CGAL)  |       |    * Bank-Rose Damped Newton     |
+-------------------------------+       +----------------------------------+
                                    |
                                    v
+--------------------------------------------------------------------------+
|  Layer 1: Visualization & Verification                                   |
|  - simtcad.viz: SciencePlots ['science','ieee'] 300 DPI                 |
|  - Planned cross-validation vs DEVSIM & Analytic Theory                  |
+--------------------------------------------------------------------------+
```

---

## 2. 소자 물리 솔버 수식 및 이산화 (`simtcad.device`)

### 2.1 지배 방정식 (Drift-Diffusion System)
반도체 영역 $\Omega_{\text{Si}}$에서 정전위 $\psi$, 전자 농도 $n$, 정공 농도 $p$는 다음 결합 비선형 PDE 시스템을 만족합니다.

$$-\nabla \cdot (\varepsilon_{\text{Si}} \nabla \psi) = q (p - n + N_D - N_A)$$
$$\nabla \cdot \mathbf{J}_n = q R(n, p), \qquad \mathbf{J}_n = -q \mu_n n \nabla \psi + q D_n \nabla n$$
$$\nabla \cdot \mathbf{J}_p = -q R(n, p), \qquad \mathbf{J}_p = -q \mu_p p \nabla \psi - q D_p \nabla p$$

절연체 영역 $\Omega_{\text{ox}}$($\text{SiO}_2$)에서는 자유 캐리어가 없으므로 순수 라플라스/푸아송 방정식 $-\nabla \cdot (\varepsilon_{\text{ox}} \nabla \psi) = 0$만 해석하며, $\text{Si}/\text{SiO}_2$ 경계 노드에서는 Voronoi 제어체적을 하부 $\text{Si}$ 셀과 상부 $\text{SiO}_2$ 셀로 분할 적분하여 법선 전기변위 연속 조건($\varepsilon_{\text{Si}} E_{\perp,\text{Si}} = \varepsilon_{\text{ox}} E_{\perp,\text{ox}}$)을 별도 근사 없이 정확히 만족시킵니다.

### 2.2 Scharfetter–Gummel 유한체적 이산화 (Box-Integration)
인접 노드 $i, j$ 간 엣지 길이 $d_{ij}$, 실리콘 내 Voronoi 이중 엣지 폭 $w_{ij}^{\text{Si}}$, 정규화 전위차 $\Delta \tilde{\psi}_{ij} = (\psi_j - \psi_i)/V_T$에 대해 Bernoulli 함수 $B(x) = x/(e^x - 1)$를 적용하면:

$$I_{n, i\to j} = w_{ij}^{\text{Si}} \frac{q D_{n,ij}}{d_{ij}} \big[ B(\Delta \tilde{\psi}_{ij}) n_j - B(-\Delta \tilde{\psi}_{ij}) n_i \big]$$
$$I_{p, i\to j} = w_{ij}^{\text{Si}} \frac{q D_{p,ij}}{d_{ij}} \big[ B(\Delta \tilde{\psi}_{ij}) p_i - B(-\Delta \tilde{\psi}_{ij}) p_j \big]$$

이 이산화는 급격한 공핍층 전위 구배에서도 수치 진동(oscillation)을 방지하며, 모든 접촉(contact)에서의 유입 전류 합 $\sum_c I_c = 0$을 부동소수점 정밀도($\sim 10^{-15}\,\text{A/cm}$)로 보존합니다.

### 2.3 물리 모델 및 수치 기법
- **재결합**: Shockley–Read–Hall(SRH) + Auger 재결합과 정확한 해석적 야코비안 편미분($\partial R/\partial n, \partial R/\partial p$)
- **이동도**: Constant, Caughey–Thomas(불순물 산란), Canali(고전계 속도 포화)
- **비선형 솔버**: 변수 스케일링($\tilde{\psi}=\psi/V_T, \tilde{n}=n/N_{\text{scale}}, \tilde{p}=p/N_{\text{scale}}$) + 희소 해석적 야코비안(CSC 포맷, SuperLU 직접 솔버) + Bank–Rose 로그 감쇠 뉴턴(damped Newton-Raphson) + 양수 보존 캐리어 업데이트

---

## 3. AI Design Agent 계층 (`simtcad.ai` + `simtcad.mcp_server`)

- **프로바이더 독립 LLM 어댑터 (`LLMAdapter`)**: `OpenAIAdapter`, `AnthropicAdapter`, `XAIAdapter`, `OllamaLocalAdapter`, 그리고 API 키 없이도 완전 동작하는 `OfflineHeuristicAdapter`를 동일 인터페이스로 제공합니다. 모든 API 키는 환경변수(`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `XAI_API_KEY`)에서만 읽으며 코드나 덱에 저장하지 않습니다.
- **폐루프 최적화 (`DesignAgent`)**: 자연어 목표 파싱 → 초기 샘플링 → `DeviceSolver2D` 물리 해석 → `GaussianProcessSurrogate`(RBF 커널 + Expected Improvement) 기반 다음 실험 제안 → 최종 우승 설계안의 독립 물리 솔버 재검증 → 재현 가능한 TOML 덱 출력.
- **MCP 서버 (`simtcad.mcp_server`)**: `run_deck`, `list_results`, `get_iv`, `design_device`를 노출하여 외부 코딩/설계 에이전트가 SimTCAD를 직접 호출합니다.

---

## 4. 인터랙티브 GUI 모델러 아키텍처 (Planned: Phase 2–3)

향후 상용 구조 편집기 수준의 인터랙티브 **GUI 모델러(Structure & Mesh Modeler)**를 다음 구조로 구축합니다.

1. **C++ 기하·격자 커널 + `pybind11` Python API**:
   - CAD B-Rep 기하 커널로 **OpenCASCADE(OCCT)**, 비정형 2D/3D 삼각·사면체 격자 생성기로 **Gmsh** 및 **TetGen/CGAL**을 평가·통합합니다.
   - 모든 기하 연산(Boolean, Fillet, Extrude, Doping Window, Adaptive Refinement)을 **`pybind11` Python API**로 노출하여 **GUI 모델러, Python 스크립트, AI Design Agent가 100% 동일한 커널 API를 공유**하도록 설계합니다.
2. **웹 기반 UI (주 인터페이스 — 워크스테이션에서 서비스, 태블릿 브라우저 호환)**:
   - **TypeScript + Three.js / vtk.js** 기반 WebGL/WebGPU 뷰어와 FastAPI/WebSocket 백엔드를 Linux 워크스테이션에서 구동합니다.
   - 사용자가 **태블릿 브라우저(로컬 네트워크)**에서 별도 RDP 오버헤드 없이 3D 소자 구조 편집, 메쉬 검사, 2D/3D 필드 컨투어 슬라이싱을 수행할 수 있습니다.
3. **네이티브 데스크톱 대안 (Secondary)**:
   - 초고밀도 3D 메쉬($>10^6$ 노드) 로컬 렌더링이 필요한 경우 **Qt6 + VTK** 기반 데스크톱 클라이언트를 동일 C++ 커널 위에 올리는 옵션도 열어 둡니다.
