# 01. SimTCAD 프로젝트 개요 (Overview)

[English](01_overview.md) | **한국어**

**작성자**: Jongpil Jeong ([ORCID: 0009-0003-5434-1601](https://orcid.org/0009-0003-5434-1601))  
**소속**: Independent Researcher, Daegu, Republic of Korea (개인 오픈소스 연구 프로젝트; 기업 소속·업무와 무관)  
**라이선스**: Apache License 2.0  

---

## 1. 배경 및 문제 정의

반도체 공정·소자 개발에서 **TCAD(Technology Computer-Aided Design)**는 실제 웨이퍼 제작 전에 공정 물리(식각, 증착, 이온주입, 열확산, 산화)와 소자 수송 물리(Poisson, Drift-Diffusion, Hydrodynamic, Quantum Correction)를 편미분방정식(PDE)으로 해석해 $I\text{--}V$, $C\text{--}V$, 전계 분포, 에너지 밴드, 파괴전압을 예측하는 핵심 인프라입니다.

그러나 현재 TCAD 생태계에는 세 가지 구조적 병목이 존재합니다.

1. **상용 스위트(commercial TCAD, commercial TCAD)의 접근성 한계**: 고가의 상용 라이선스, 폐쇄형 바이너리, 레거시 스크립트(Tcl/DeckBuild) 중심 워크플로로 인해 독립 연구자나 소규모 연구실의 접근과 확장(커스텀 물리 모델, AI/ML 통합)이 어렵습니다.
2. **기존 오픈소스 TCAD의 단편화**: DEVSIM(소자), Sandia Charon(병렬 소자), ViennaPS/ViennaLS(토포그래피 공정) 등 우수한 개별 도구가 존재하지만, 상용 스위트처럼 **워크벤치 → 구조 편집기 → 공정 → 소자 → 시각화**를 하나의 일관된 파이프라인으로 묶어 주는 오픈소스 통합 플랫폼이 부재합니다.
3. **수동 반복 설계 루프의 비효율**: 기존 TCAD는 엔지니어가 도핑·산화막 두께·격자·바이어스 램프를 수작업으로 수정하며 수십~수백 회 스윕을 돌리는 방식입니다. 최신 LLM 에이전트, 베이지안 최적화(BO), 그리고 물리 기반 신경망 대리모델(Neural Operator)을 TCAD의 **일급(First-Class) 계층**으로 결합하면 설계 탐색 주기를 수 배~수십 배 단축할 수 있습니다.

---

## 2. SimTCAD의 비전과 2대 핵심 축

SimTCAD는 장기적으로 상용 TCAD 스위트(commercial TCAD / commercial TCAD)의 End-to-End 워크플로에 필적하는 **오픈소스 AI-Assisted 반도체 TCAD 플랫폼**을 구축하는 것을 목표로 합니다. 상용 코드·매뉴얼 문구·UI는 일절 복제하지 않으며, 모든 모듈·문법·커널을 독자적으로 설계·구현합니다.

### 축 1: 완전 물리 기반 End-to-End TCAD 파이프라인
상용 TCAD의 기능 분리를 참조하되 독자적 모듈 명명과 현대적 Python/Rust 아키텍처로 재설계합니다.

| 기능 영역 | SimTCAD 모듈 | 핵심 역할 |
|---|---|---|
| 워크벤치 / 실험 관리 | `simtcad.flow` | 프로젝트 트리, 파라미터 스윕(`@param@`), DAG 노드 실행, 결과 인덱싱 |
| 네이티브 커맨드 덱 | `simtcad.deck` | 상용 TCAD 감각의 블록형 소자 덱(`.otd`) 및 순차형 구조 덱(`.ots`) 파서 |
| 구조 편집 / 격자 생성 | `simtcad.geom` | 2D/3D 비균일 유한체적(FVM) 격자, 다중 영역(Si/SiO2), 도핑 프로파일, 전극 정의 |
| 공정 시뮬레이션 | `simtcad.fab` | 산화(Deal–Grove), 이온주입, 열확산, 증착/식각 + ViennaPS/ViennaLS 연동 브리지 |
| 소자 시뮬레이션 | `simtcad.device` | 결합 2D/3D FVM Poisson + Drift-Diffusion(Scharfetter–Gummel, Newton), SRH/Auger, 이동도 모델, 향후 AC/Transient/Mixed-Mode |
| 시각화 | `simtcad.viz` | SciencePlots `['science','ieee']` 300 DPI 플롯, 2D 필드 맵, 1D 에너지 밴드 다이어그램, $I\text{--}V$ 곡선 |
| **AI 설계 에이전트** | `simtcad.ai` + `simtcad.mcp_server` | **프로바이더 독립 LLM 어댑터 + MCP 오케스트레이션 + GP 베이지안 최적화 + 물리 솔버 검증 가드레일** |

### 축 2: AI-Assisted TCAD (First-Class Pillar)
SimTCAD에서 AI는 사후 보조 스크립트가 아니라 **핵심 설계 레이어**입니다.
- **자연어 → 시뮬레이션 덱 변환**: LLM 어댑터(OpenAI / Anthropic / xAI / 로컬 Ollama·vLLM)가 설계 의도(예: "목표 $V_{th}=0.70,\text{V}$ n-MOSFET 설계")를 구조화된 덱과 스윕 계획으로 변환합니다.
- **MCP 기반 폐루프 오케스트레이션**: `simtcad.mcp_server`가 `run_deck`, `list_results`, `get_iv`, `design_device`를 MCP 도구로 노출하여 Claude Code·Codex 등 외부 에이전트가 직접 실험을 설계·실행·해석합니다.
- **ML 대리모델 + 물리 솔버 Ground Truth 원칙**: Gaussian Process(GP) 베이지안 최적화와 향후 Neural Operator(FNO/DeepONet) 대리모델이 광대한 파라미터 공간을 고속 스크리닝하되, **최종 및 모든 핵심 후보 결과는 반드시 SimTCAD 물리 솔버로 재검증**하여 비물리적 환각(hallucination)을 원천 차단합니다.
