# 05. TCAD 도구 기능 비교 매트릭스 (Feature Matrix)

[English](05_feature_matrix.md) | **한국어**

아래 비교표는 각 도구의 공식 문서·저장소에서 **직접 검증 가능한 사실**만 수록했으며, 모든 항목의 출처를 하단에 명시했습니다.

---

## 1. 주요 TCAD 플랫폼 정량·정성 비교

| 항목 | **SimTCAD** (v0.1 → 목표) | **DEVSIM** [1] | **Sandia Charon** [2] | **ViennaPS / ViennaLS** [3] |
|---|---|---|---|---|
| **라이선스** | **Apache-2.0** (오픈소스) | **Apache-2.0** (오픈소스) | 오픈소스 (Sandia/BSD-style, C++ + Trilinos) | **GPL-3.0** (오픈소스, TU Wien; 외부 프로세스 전용) |
| **주 구현 언어** | Python, 선택적 Rust 커널 및 C ABI | C++ 코어 + Python API | C++ + Trilinos + MPI | C++ (헤더/라이브러리) + Python 바인딩 |
| **워크벤치 / 스윕** | `simtcad.flow` (TOML + `@param@`, DAG) | 없음 (Python 스크립트로 직접 구성) | 없음 (XML/YAML + 외부 스크립트) | 없음 (Python/C++ API 호출) |
| **구조 편집 / 메쉬** | `simtcad.geom` (2D FVM; Phase 2: OCCT+Gmsh+Web UI) | 내장 1D/2D 구조화 메쉬 + Gmsh/Genius 임포트 | Exodus II (Cubit/Trelis 외부 메쉬) | Sparse Level-Set (ViennaLS) 토포그래피 메쉬 |
| **공정 시뮬레이션** | `simtcad.fab` (1D Deal–Grove/Implant/Anneal + ViennaPS 브리지) | 미제공 (소자 전용) | 미제공 (소자 전용) | **전문화**: 식각·증착·플라즈마·레벨셋 토포그래피 (2D/3D) |
| **소자 수송 물리** | 2D FVM Poisson+DD(SG, Newton), SRH/Auger, CT/Canali (향후 AC/Tr/3D/Quantum) | 사용자 정의 PDE 기반 FVM (DC, 소신호 AC, 과도, 임피던스 필드) | FEM/FVM DD, MPI 대규모 병렬, 방사선(SEE) 효과, Xyce 회로 연계 | 미제공 (공정 전용) |
| **시각화** | `simtcad.viz` (SciencePlots IEEE 300 DPI; 향후 Three.js/vtk.js) | 외부(Tecplot, VTK/ParaView, Matplotlib) | ParaView / VisIt (Exodus II) | VTK / ParaView 출력 |
| **네이티브 커맨드 덱** | **지원** (`.otd`/`.ots` + TOML + `@param@`) | Python 스크립트 전용 | Trilinos XML / YAML 입력 | C++ / Python 스크립트 |
| **AI Design Agent / MCP** | **일급 내장** (`simtcad.ai` LLM Adapter + GP-BO + MCP 서버) | 미제공 | 미제공 | 미제공 |
| **대규모 병렬(MPI/GPU)** | Phase 3 계획 (PETSc/CUDA) | 멀티스레드/직접 솔버(UMFPACK/SuperLU/MKL) | **대규모 MPI 클러스터 지원** (Trilinos 기반) | OpenMP 멀티스레드 |

---

## 2. SimTCAD의 전략적 포지셔닝

1. **DEVSIM·ViennaPS와의 관계**: 경쟁이 아닌 **상호보완 및 검증 파트너**입니다. DEVSIM은 향후 SimTCAD 소자 솔버의 독립 교차 검증(Cross-Verification) 벤치마크로 활용할 계획이며, ViennaPS/ViennaLS(GPL-3.0)는 GPL 코드가 SimTCAD(Apache-2.0)에 링크되지 않도록 파일 교환만 하는 외부 프로세스 브리지로 연동합니다([브리지](../tools/viennaps_bridge_ko.md)).
2. **상용 스위트 대비 차별화**: 상용 TCAD와 유사한 워크벤치·블록형 커맨드 덱(`.otd`/`.ots`)의 직관적 사용성을 유지하면서도, **Apache-2.0 완전 개방 + 프로바이더 독립 LLM/MCP 에이전트 + GPU Neural Operator 대리모델 + 태블릿 호환 웹 GUI 모델러**라는 현대적 아키텍처를 처음부터 내장합니다.

---

## 3. 검증 출처 (References)
1. DEVSIM TCAD Device Simulator (GitHub & JOSS DOI: 10.21105/joss.03898): <https://github.com/devsim/devsim> , <https://devsim.org>
2. Sandia National Laboratories Charon TCAD: <https://charon.sandia.gov/> , <https://github.com/tcadsoftware/charon>
3. TU Wien ViennaPS & ViennaLS (GitHub): <https://github.com/ViennaTools/ViennaPS> , <https://github.com/ViennaTools/ViennaLS>
