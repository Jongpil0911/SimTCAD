# SimTCAD

[English](README.md) | **한국어**

> **소스 공개.** 이 저장소에는 SimTCAD 소스 코드, 문서, 예제가 들어 있습니다. 공개된 검증 결과는 문헌 또는 해석 이론과 일치하는 비교만 포함합니다.

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0003--5434--1601-A6CE39?logo=orcid&logoColor=white)](https://orcid.org/0009-0003-5434-1601)

**SimTCAD**는 **AI-Assisted 반도체 TCAD(공정 + 소자 시뮬레이션)** 오픈소스 플랫폼입니다.  
장기적으로 상용 TCAD 스위트의 End-to-End 워크플로에 필적하는 개방형 물리 엔진과, LLM·MCP·ML 대리모델(GP-BO / Neural Operator)을 일급 계층으로 결합한 고속 반도체 설계 자동화를 목표로 합니다.

> **Author**: Jongpil Jeong ([ORCID: 0009-0003-5434-1601](https://orcid.org/0009-0003-5434-1601))  
> **Affiliation**: Independent Researcher, Daegu, Republic of Korea (Personal open-source research project; independent of any employer. No commercial code, manual text, or UI is copied.)

*English summary*: SimTCAD is an open-source, AI-assisted semiconductor TCAD suite featuring a 2D/3D finite-volume Poisson + Drift-Diffusion solver (Scharfetter–Gummel, damped Newton, SRH/Auger, Caughey–Thomas/Canali mobility), a native TCAD command-deck parser (`.otd`/`.ots` with `@param@`) alongside TOML sweeps, an MCP server, and a provider-agnostic AI Design Agent backed by GP Bayesian Optimization and physics-solver verification.

---

## 주요 모듈 구조

| 모듈 | 역할 |
|---|---|
| `simtcad.geom` | 2D·3D 비균일 유한체적(FVM) 격자, 다중 영역(Si / SiO₂), 도핑 프로파일, 전극 정의 |
| `simtcad.device` | 결합 2D/3D FVM Poisson + Drift-Diffusion(Scharfetter–Gummel, 정확 희소 야코비안, Bank–Rose Newton), SRH/Auger, Caughey–Thomas/Canali 이동도, Boltzmann 또는 Fermi–Dirac 통계([문서](docs/models/fermi_dirac_ko.md)), 3D 솔버([문서](docs/models/solver3d_ko.md)) |
| `simtcad.fab` | 1D/2D 공정 시뮬레이션: 이온주입, 확산, Deal–Grove 산화, 표준 공정 덱 일부. 결과를 소자 솔버에 바로 넘김([문서](docs/models/process_ko.md)) |
| `simtcad.deck` | 네이티브 TCAD 커맨드 덱 파서(`.otd` 소자 덱, `.ots` 구조 덱, `@param@` 치환) |
| `simtcad.flow` | 워크벤치-라이트 실험 실행기(TOML 파라미터 스윕, DAG 노드 실행, JSON/CSV 저장) |
| `simtcad.viz` | SciencePlots `['science', 'ieee']` 300 DPI 출판급 플롯($I\text{--}V$, 2D 필드 맵, 1D 에너지 밴드) |
| `simtcad.ai` | 프로바이더 독립 `LLMAdapter`(OpenAI/Anthropic/xAI/Local/Offline) + GP-BO 대리모델 + 물리 검증 폐루프 `DesignAgent` |
| `simtcad.mcp_server` | MCP 서버 (`run_deck`, `list_results`, `get_iv`, `design_device`) |
| `simtcad.materials` | GaN/AlN/AlGaN 물성, 자발·압전 분극, Ambacher 2DEG 전하 제어식 |
| GaN HEMT | 이종접합 Scharfetter–Gummel, 분극 계면 전하, Mg 불완전 이온화, 버퍼·표면 트랩, 쇼트키 게이트. 공핍형 및 p-GaN 게이트 증가형 덱(`decks/gan_hemt_*.otd`)과 검증 스크립트 `scripts/run_gan_validation.py` ([문서](docs/models/gan_hemt_ko.md)) |
| 과도·AC 해석 | 트랩 동역학을 포함한 과도 해석, AC 소신호 해석([문서](docs/models/transient_ko.md)) |
| 항복·터널링 | 충돌 이온화, 밴드간·트랩 보조·게이트 터널링([항복](docs/models/breakdown_ko.md), [터널링](docs/models/tunneling_ko.md)) |
| `simtcad.triage` | 기존 TCAD 프로젝트를 읽어 SimTCAD로 돌릴 수 있는 시뮬레이션은 모두 실행하고, 나머지는 이유와 함께 목록으로 정리([문서](docs/tools/triage_ko.md)) |

---

## 개발 현황

| | 기능 |
|---|---|
| **구현됨** | 2D/3D 드리프트-확산, Boltzmann/Fermi–Dirac 통계, GaN HEMT, 과도·AC 해석, 충돌 이온화와 터널링, 1D/2D 공정 시뮬레이션, 네이티브 덱, AI 설계 에이전트, MCP 서버, DTCO 흐름(소자 시뮬레이션, BSIM4 피팅, ngspice 인버터·링 오실레이터 확인), 비휘발성 메모리(SONOS/FeFET), SiC 전력 소자, GaN 전력 소자(필드 플레이트, 버퍼 트랩, 동적 온저항; 필드 플레이트 항복, p-GaN 게이트 Vth, 동적 Ron은 미검증), Python 설계 API, DTCO 기생성분 추출, DEVSIM 기능의 선택적 이식, 혼합모드 소자-회로 시뮬레이션, 입력 덱 문법 호환(행 기반 소자·공정 덱, 2D 공정 덱, 단독 구조 스크립트), Hydrodynamic(에너지 균형) 수송, DOE·반응표면·Sobol 민감도·파레토 최적화, 신뢰성 모델(NBTI, HCI, TDDB), ViennaPS/ViennaLS 외부 프로세스 브리지, 3D 비정렬 사면체 메쉬와 솔버, 다층 전달행렬(TMM) 광학, 과도 열해석, 브라우저 2D 구조 편집기(`simtcad editor`), ParaView용 VTK(.vtu/.vts) 내보내기(`simtcad export-vtk`) |
| **개발 중** | 자기발열(전기-열 결합), 태양전지·LED 광생성, FinFET, IGBT/초접합, SiGe HBT, 측정 데이터 비교·보정, 실시간 설계 뷰어 |
| **계획** | 양자 보정 |

문헌이나 해석 이론과 일치하는 기능만 검증된 것으로 표시합니다.

---

## 검증 (Validation)

공개된 검증 결과는 문헌 또는 해석 이론과 일치하는 결과만을 포함합니다. 자세한 내용은 [검증 계획](docs/design/04_validation_plan_ko.md)과 각 물리 모델 문서를 참조하십시오. DEVSIM 등 다른 해석 도구와의 교차 비교는 향후 수행할 계획입니다.

---

## 빠른 시작 (Quick Start)

```bash
# 1. 설치 (editable)
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# 2. 테스트 실행
pytest -v

# 3. 덱 실행 (TOML 스윕 또는 네이티브 .otd 덱)
simtcad run decks/pn_diode_2d.toml -o results
simtcad run decks/mosfet_2d.otd -o results

# 4. AI-Assisted 소자 설계 (오프라인 GP-BO 폴백 지원)
simtcad design "Design an n-MOSFET with target Vth = 0.70 V" --max-evals 6 --provider offline

# 5. MCP 서버 실행 (Claude Code / Codex 연동)
simtcad mcp
```

---

## 문서 ([`docs/`](docs/README.ko.md))
[문서 목차](docs/README.ko.md)는 세 부분으로 나뉩니다.
- **design/**: 프로젝트 설계와 계획 문서 01~08(개요, 아키텍처, 로드맵, 검증 계획, 기능 비교, AI 전략, 덱 형식, 언어 아키텍처)
- **models/**: 물리 모델별 검증, 사용법, 한계(GaN HEMT, Fermi–Dirac, 과도·AC, 항복, 터널링, 공정, 3D)
- **tools/**: 작업 도구(덱 트리아지)

다이어그램은 [docs/diagrams/](docs/diagrams)의 `.excalidraw` 파일을 [excalidraw.com](https://excalidraw.com)에서 열어 편집할 수 있습니다.

## 선택 기능: GPU 선형 솔버와 보고서

- CPU `superlu`가 기본 선형 솔버입니다. 선택 GPU 백엔드는 `uv pip install -e ".[gpu,cudss]"`로 설치합니다.
- 보고서는 `uv pip install -e ".[report]"` 설치 후 `simtcad report <결과 디렉터리>`로 생성합니다. `--lang en`은 영어 보고서, `--format all`은 Markdown·Plotly HTML·PDF를 생성합니다.

---

## 다중 언어 아키텍처 (Rust · C ABI · Python · TypeScript)

SimTCAD는 4개 언어 계층으로 구성되어 있습니다(상세 설계: [docs/design/08_language_architecture_ko.md](docs/design/08_language_architecture_ko.md)):

| 계층 | 경로 | 역할 |
|---|---|---|
| **Rust 커널** | `crates/simtcad-core` | 2D FVM 메시, Scharfetter–Gummel 플럭스, `rayon` 병렬 평가, 사전 계산 CSC 야코비안, `faer` 희소 LU(심볼릭 캐싱), GaN/이종접합 확장 트레이트 |
| **C ABI** | `crates/simtcad-capi`, `include/simtcad.h` | `cbindgen` 자동 생성 안정 C99 인터페이스(`libsimtcad`), 외부 C 선형 솔버 콜백, 예제 `examples/c/diode.c` |
| **Python API** | `crates/simtcad-py`, `src/simtcad/` | PyO3(`simtcad._core`), `SolverConfig(engine="python"\|"rust")`, 덱 파서, AI 설계, 보고서, FastAPI 서버(`simtcad serve`) |
| **TypeScript 웹 UI** | `web/` | Vite + React + strict TypeScript 한국어 웹 워크벤치 (덱 편집기, 실시간 WebSocket 실행, Plotly I–V/밴드/2D 필드 뷰어, 결과 분류 대시보드) |

### 빠른 빌드 및 실행

```bash
bash scripts/build_all.sh          # Rust + C 헤더/예제 + PyO3 + TypeScript UI + 전체 테스트
.venv/bin/simtcad serve           # http://127.0.0.1:8000 웹 워크벤치 실행
```
