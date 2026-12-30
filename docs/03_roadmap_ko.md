# 03. 3~5년 개발 로드맵 (3–5 Year Roadmap)

[English](03_roadmap.md) | **한국어**

SimTCAD는 MVP(v0.1)에서 출발해 3~5년에 걸쳐 상용 TCAD 스위트(commercial TCAD/commercial TCAD)의 핵심 기능을 커버하는 **AI-Native 오픈소스 TCAD**로 진화합니다.

---

## Phase 1 (Year 0–1): 2D 핵심 물리·워크플로·AI 기반 확립 (MVP v0.1 → v0.5)
- **[완료 v0.1]** 2D FVM Poisson + Drift-Diffusion(SG, Newton), SRH/Auger, Caughey–Thomas/Canali 이동도.
- **[완료 v0.1]** TOML 스윕 워크벤치(`simtcad.flow`), 네이티브 커맨드 덱 파서(`.otd`/`.ots`, `@param@`), MCP 서버, AI Design Agent(`LLMAdapter` + GP-BO + 물리 검증).
- **[v0.2–v0.5]**
  - 소신호 AC 해석($Y/C$ 행렬, $C\text{--}V$ 곡선) 및 과도 해석(Transient, BDF1/TR-BDF2) 추가
  - 2D 비정형 삼각 메쉬(Delaunay/Voronoi, Gmsh 연동) 지원으로 비평면(Trench, LDMOS, Fin 단면) 구조 확장
  - 충격 이온화(Impact Ionization: Chynoweth / Okuto–Crowell) 및 밴드간 터널링(BTBT, Kane/Hurkx) 추가로 항복전압($BV$)·TFET 해석 지원
  - **상용 TCAD 덱 변환기(Commercial-Style Deck Converter v0.1)**: 기존 commercial TCAD/commercial TCAD 스타일 입력 덱의 구조·바이어스·물리 블록을 SimTCAD `.otd`/`.ots`로 반자동 변환하는 CLI 마이그레이션 도구 개발

## Phase 2 (Year 1–2): 고성능 코어, 공정 통합, 웹 GUI 모델러 (v0.6 → v1.0)
- **고성능 기하·격자·어셈블리 커널**: 현재 Rust 코어(`simtcad-core`, PyO3 Python 바인딩 및 C ABI)를 확장하고, OpenCASCADE(기하) + Gmsh/TetGen/CGAL(적응형 메쉬) + 희소 선형 솔버 연동을 추진합니다.
- **공정-소자 결합(`simtcad.fab` ↔ `simtcad.device`)**: TU Wien **ViennaPS / ViennaLS** 레벨셋 토포그래피 공정과 2D Fickian/Pair-Diffusion 열공정 솔버를 연동해 공정 결과 격자를 그대로 소자 솔버로 전달.
- **웹 GUI 모델러 v1.0**: 워크스테이션 백엔드와 **TypeScript + Three.js / vtk.js** 프론트엔드 구현(태블릿의 터치 및 브라우저 환경에 최적화).
- **AI Design Agent v1.0**: 다목적 베이지안 최적화(Pareto Front: $I_{\text{on}}$ vs $I_{\text{off}}$ vs $BV$), LLM 기반 자동 메쉬 리파인먼트·수렴 실패 복구(자동 바이어스 스텝 축소 및 초기값 보간).

## Phase 3 (Year 2–3): 3D 소자, 양자 보정, 에너지 수송 및 Neural Operator (v1.5 → v2.0)
- **3D FVM + MPI/GPU 병렬 솔버**: FinFET, GAA(Gate-All-Around) Nanosheet 등 3D 나노소자 해석을 위해 PETSc/Trilinos(MPI) 및 CUDA/cuDSS 기반 GPU 가속 도입.
- **양자·고차 수송 모델**: Density-Gradient 양자 보정, 1D/2D 자기일관 Schrödinger–Poisson, Hydrodynamic(에너지 밸런스) 및 자기발열(Electro-Thermal Lattice Heating) 결합 해석.
- **혼합모드 회로(Mixed-Mode TCAD + SPICE)**: 소자 PDE와 외부 R/L/C/전압원 KCL 회로를 단일 야코비안으로 결합(인버터 과도 응답, ESD/Latch-up).
- **ML 대리모델(FNO / DeepONet)**: 2D/3D 정전위·캐리어 분포 필드를 밀리초 단위로 예측하는 Physics-Informed Neural Operator 학습 및 워크스테이션 GPU를 활용하는 Active Learning 파이프라인 및 자동화.

## Phase 4 (Year 3–5): 광대역갭(SiC/GaN), 컴팩트 모델 추출, 커뮤니티 생태계 (v2.5 → v3.0)
- **SiC / GaN / III-V 이종접합**: 이방성 이동도, 불완전 이온화, 자발·압전 분극 전하, 계면 트랩 동역학.
- **자동 BSIM/SPICE 컴팩트 모델 추출**: AI Design Agent가 TCAD $I\text{--}V$/$C\text{--}V$ 데이터를 생성하고 자동으로 컴팩트 모델 파라미터를 피팅.
- **오픈 벤치마크 스위트 & 논문 출판**: IEEE TED / Journal of Open Source Software(JOSS) 논문 투고 및 재현 가능한 오픈 TCAD 벤치마크 저장소 공개.

## GPU 가속 후속 작업

현재 선택 기능으로 CuPy 및 cuDSS 기반 GPU 선형 솔버를 제공합니다. 잔차와 Jacobian 조립은 아직 CPU에서 수행합니다. 다음 단계는 GPU에서의 Jacobian 조립과 호스트·GPU 간 데이터 전송 최소화이며, 실제 NVIDIA GPU에서 정확도와 성능을 검증해야 합니다.
