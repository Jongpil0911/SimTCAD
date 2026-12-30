# SimTCAD

[English](README.md) | **한국어**

> 🚧 **Work in progress.** Source code, documentation and examples are being prepared for the first public release. 소스 코드와 문서는 첫 공개 릴리스를 위해 준비 중입니다.

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0003--5434--1601-A6CE39?logo=orcid&logoColor=white)](https://orcid.org/0009-0003-5434-1601)

**SimTCAD**는 **AI-Assisted 반도체 TCAD(공정 + 소자 시뮬레이션)** 오픈소스 플랫폼입니다.  
장기적으로 상용 TCAD 스위트의 End-to-End 워크플로에 필적하는 개방형 물리 엔진과, LLM·MCP·ML 대리모델(GP-BO / Neural Operator)을 일급 계층으로 결합한 고속 반도체 설계 자동화를 목표로 합니다.

> **Author**: Jongpil Jeong ([ORCID: 0009-0003-5434-1601](https://orcid.org/0009-0003-5434-1601))  
> **Affiliation**: Independent Researcher, Daegu, Republic of Korea (Personal open-source research project; independent of any employer. No commercial code, manual text, or UI is copied.)

*English summary*: SimTCAD is an open-source, AI-assisted semiconductor TCAD suite featuring a 2D finite-volume Poisson + Drift-Diffusion solver (Scharfetter–Gummel, damped Newton, SRH/Auger, Caughey–Thomas/Canali mobility) cross-validated to $<0.01\%$ against DEVSIM 2.13.1, a native TCAD command-deck parser (`.otd`/`.ots` with `@param@`) alongside TOML sweeps, an MCP server, and a provider-agnostic AI Design Agent backed by GP Bayesian Optimization and physics-solver verification.

---

## 주요 모듈 구조

| 모듈 | 역할 |
|---|---|
| `simtcad.geom` | 2D 비균일 유한체적(FVM) 격자, 다중 영역(Si / SiO₂), 도핑 프로파일, 전극 정의 |
| `simtcad.device` | 결합 2D FVM Poisson + Drift-Diffusion(Scharfetter–Gummel, 정확 희소 야코비안, Bank–Rose Newton), SRH/Auger, Caughey–Thomas/Canali 이동도, 해석해 모델 |
| `simtcad.fab` | 공정 추상화(Deal–Grove 산화, Gaussian 이온주입, Fickian 어닐링, 증착/식각) + ViennaPS/ViennaLS 연동 브리지 |
| `simtcad.deck` | 네이티브 TCAD 커맨드 덱 파서(`.otd` 소자 덱, `.ots` 구조 덱, `@param@` 치환) |
| `simtcad.flow` | 워크벤치-라이트 실험 실행기(TOML 파라미터 스윕, DAG 노드 실행, JSON/CSV 저장) |
| `simtcad.viz` | SciencePlots `['science', 'ieee']` 300 DPI 출판급 플롯($I\text{--}V$, 2D 필드 맵, 1D 에너지 밴드) |
| `simtcad.ai` | 프로바이더 독립 `LLMAdapter`(OpenAI/Anthropic/xAI/Local/Offline) + GP-BO 대리모델 + 물리 검증 폐루프 `DesignAgent` |
| `simtcad.mcp_server` | MCP 서버 (`run_deck`, `list_results`, `get_iv`, `design_device`) |
| `simtcad.materials` | GaN/AlN/AlGaN 물성, 자발·압전 분극, Ambacher 2DEG 전하 제어식 |
| GaN HEMT | 이종접합 Scharfetter–Gummel, 분극 계면 전하, Mg 불완전 이온화, 버퍼·표면 트랩, 쇼트키 게이트. 공핍형 및 p-GaN 게이트 증가형 덱(`decks/gan_hemt_*.otd`)과 검증 스크립트 `scripts/run_gan_validation.py` ([문서](docs/gan_hemt.md)) |

---

## MVP v0.1 정량 검증 요약 (vs DEVSIM 2.13.1)

동일한 2D 격자·도핑·물성 조건에서 **DEVSIM 2.13.1** 및 해석해와 교차 검증했습니다(`scripts/run_validation.py`):

| 벤치마크 | 지표 | SimTCAD 2D | DEVSIM 2.13.1 | 오차 |
|---|---|---:|---:|---:|
| **2D PN 다이오드** ($V_a \in [-0.5, 0.7]\,\text{V}$) | 이상 계수 $n$ / $I_a(0.6\,\text{V})$ | 1.0531 / 3.6393e-4 A/cm | 1.0531 / 3.6393e-4 A/cm | 평균 **0.0002%** (최대 0.0023%) |
| **2D 장채널 n-MOSFET** ($L_g=1\,\mu\text{m}, t_{ox}=15\,\text{nm}$) | $V_{th}$ / $SS$ | 0.6450 V / 89.93 mV/dec | 0.6450 V / 89.93 mV/dec | **0.00 mV** / **0.00 mV/dec** |
| **2D n-MOSFET** $I_d\text{--}V_g$ & $I_d\text{--}V_d$ | On-state 점별 상대 오차 | — | 기준 | 평균 **0.0000%** (최대 0.0000%) |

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

## 설계 문서 (`docs/`)
- [01. 프로젝트 개요](docs/01_overview.md)
- [02. 시스템 아키텍처 (GUI 모델러 계획 포함)](docs/02_architecture.md)
- [03. 3~5년 로드맵](docs/03_roadmap.md)
- [04. 검증 계획 및 정량 결과](docs/04_validation_plan.md)
- [05. TCAD 기능 비교 매트릭스](docs/05_feature_matrix.md)
- [06. AI Design Agent 및 ML 대리모델 전략](docs/06_ai_ml_surrogate.md)
- [07. 네이티브 커맨드 덱 문법 (.otd / .ots)](docs/07_command_deck_format.md)
- [GaN HEMT 물리 모델과 검증](docs/gan_hemt.md)

## 선택 기능: GPU 선형 솔버와 보고서

- CPU `superlu`가 기본 선형 솔버입니다. 선택 GPU 백엔드는 `uv pip install -e ".[gpu,cudss]"`로 설치합니다.
- 보고서는 `uv pip install -e ".[report]"` 설치 후 `simtcad report <결과 디렉터리>`로 생성합니다. `--lang en`은 영어 보고서, `--format all`은 Markdown·Plotly HTML·PDF를 생성합니다.

---

## 다중 언어 아키텍처 (Rust · C ABI · Python · TypeScript)

SimTCAD는 4개 언어 계층으로 구성되어 있습니다(상세 설계: [docs/architecture.md](docs/architecture.md)):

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
