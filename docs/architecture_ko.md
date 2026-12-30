# SimTCAD 다중 언어 아키텍처 (Rust · C ABI · Python · TypeScript)

[English](architecture.md) | **한국어**

SimTCAD는 **물리 계산의 중복 구현을 피하면서도** 고성능 수치 커널, 범용 네이티브 상호운용성, 풍부한 과학·AI 생태계, 그리고 원격 태블릿(RDP)에서도 가볍게 동작하는 웹 UI를 모두 확보하기 위해 4계층 구조로 설계되었습니다.

---

## 1. 계층 구조 (Layer Diagram)

```mermaid
graph TD
    subgraph UI["TypeScript Web UI (web/)"]
        A1["덱 편집기 (.otd/.ots/.toml 구문 강조)"]
        A2["실행기 & 실시간 WebSocket 로그"]
        A3["Plotly 뷰어 (I-V / 밴드 / 2D 필드)"]
        A4["라이선스 분류 대시보드 (Triage)"]
    end

    subgraph PY["Python 오케스트레이션 계층 (src/simtcad/)"]
        B1["FastAPI 서버 (simtcad serve)<br/>REST + WebSocket"]
        B2["CLI · FlowRunner · 덱 파서 · AI 설계 · 보고서 · MCP"]
        B3["DeviceSolver2D (engine='python' | 'rust')<br/>Python 참조 오라클 유지"]
    end

    subgraph FFI["바인딩 / 상호운용 계층"]
        C1["simtcad-py (PyO3 + maturin)<br/>모듈: simtcad._core"]
        C2["simtcad-capi (cdylib / staticlib)<br/>헤더: include/simtcad.h (cbindgen)"]
    end

    subgraph CORE["Rust 물리 커널 (crates/simtcad-core)"]
        D1["2D FVM 메시 · Voronoi 제어체적 · 엣지 결합"]
        D2["Scharfetter-Gummel 플럭스 · 수치 안정 Bernoulli"]
        D3["물리 트레이트: MobilityModel · RecombinationModel<br/>확장 훅: BandEdgeModel · PolarizationModel · DynamicChargeModel"]
        D4["rayon 병렬 평가 + 결정론적 CSC 야코비안 조립"]
        D5["LinearSolver 트레이트<br/>FaerLuSolver (심볼릭 LU 캐싱) / CallbackLinearSolver (C FFI)"]
    end

    subgraph EXT["외부 네이티브 생태계"]
        E1["C / C++ / Fortran / MATLAB 호출자<br/>(examples/c/diode.c)"]
        E2["외부 C 선형 솔버 콜백<br/>(UMFPACK / MKL PARDISO / cuDSS)"]
    end

    UI <-->|HTTP REST & WebSocket| B1
    B1 --> B2
    B2 --> B3
    B3 -->|engine='rust'| C1
    C1 --> CORE
    E1 --> C2
    C2 --> CORE
    D5 -.->|CallbackLinearSolver| E2
```

---

## 2. 데이터 흐름 (Data Flow)

1. **덱 입력**: 사용자가 CLI(`simtcad run`), Python API, 또는 TypeScript 웹 UI에서 `.toml` / `.otd` / `.ots` 덱을 실행합니다.
2. **메시 및 모델 구성**: Python 계층이 `Mesh2D` 배열(`x`, `y`, `cell_region`, `net_doping`, `total_doping`, `contacts`)과 `MaterialParams`, `SolverConfig`를 준비합니다.
3. **엔진 분기**:
   - `engine="python"`: 기존 NumPy/SciPy 참조 솔버로 실행(정답 비교 오라클).
   - `engine="rust"`: PyO3(`simtcad._core.RustSolver2D`)가 NumPy 배열을 Rust 커널로 전달하고 GIL을 해제(`py.allow_threads`)한 뒤 `simtcad-core`에서 전체 Newton 루프와 바이어스 스윕을 실행합니다.
4. **Rust 커널 내부 실행**:
   - 초기화 시 고정된 CSC 희소 패턴(`CscPattern`)과 각 엣지/노드의 값 슬롯 인덱스를 1회 사전 계산합니다.
   - 각 Newton 반복마다 `rayon`으로 Scharfetter–Gummel 플럭스·미분과 재결합 항을 병렬 평가한 뒤, 결정론적 순서로 잔차 벡터 $F$와 CSC 값 배열을 채웁니다.
   - `FaerLuSolver`가 패턴 ID별로 심볼릭 LU 분해(`SymbolicLu`)를 캐싱하여 반복마다 재사용합니다.
5. **결과 반환 및 시각화**: 수렴된 $(\psi, n, p)$ 2D 필드와 단자 전류, 타이밍 통계(`assembly_time_s`, `linear_solve_time_s`)가 `SolverResult`로 반환되고, FastAPI가 WebSocket 진행률 및 JSON/NPZ 결과를 TypeScript Plotly 뷰어로 전달합니다.

---

## 3. 플랫폼별 빌드 방법

### 공통 사전 요구사항
- **Rust**: `rustup` (stable 1.80+) 및 `cbindgen` (`cargo install cbindgen --locked`)
- **Python**: 3.11+ (`uv` 또는 `venv`), `maturin`
- **C 컴파일러**: Linux `gcc`/`clang`, macOS Xcode CLT (`clang`), Windows MSVC Build Tools
- **Node.js**: LTS (v20+) 및 `npm`

### Linux (Ubuntu / Debian / Arch)
```bash
# 1. Python 가상환경 및 의존성 설치
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -e ".[dev,report,serve]" maturin

# 2. 전체 빌드 및 검증 (Rust + C 헤더/예제 + PyO3 + TypeScript UI + 테스트)
bash scripts/build_all.sh

# 3. 웹 워크벤치 실행
.venv/bin/simtcad serve --host 0.0.0.0 --port 8000
```

### macOS (Apple Silicon / Intel)
```bash
brew install rustup node uv
rustup-init -y && cargo install cbindgen --locked
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -e ".[dev,report,serve]" maturin
bash scripts/build_all.sh
# 참고: macOS에서는 examples/c/Makefile이 libsimtcad.dylib와 @rpath를 사용합니다.
```

### Windows (PowerShell + MSVC)
```powershell
# rustup (x86_64-pc-windows-msvc), Visual Studio C++ Build Tools, Node LTS, uv 설치 후:
uv venv .venv --python 3.12
uv pip install --python .venv\Scripts\python.exe -e ".[dev,report,serve]" maturin
cargo build -p simtcad-core -p simtcad-capi --release
cbindgen --config crates/simtcad-capi/cbindgen.toml --crate simtcad-capi --output include/simtcad.h
.venv\Scripts\maturin.exe develop --release
cd web; npm install; npm run build; cd ..
.venv\Scripts\python.exe -m pytest -q
```

---

## 4. C ABI 안정성 정책 (`include/simtcad.h`)

- **불투명 핸들(Opaque Handles)**: `SimTcadMesh`, `SimTcadSolver`, `SimTcadResult`는 포인터로만 노출되어 내부 Rust 구조체 레이아웃 변경이 바이너리 호환성을 깨뜨리지 않습니다.
- **오류 처리**: 모든 fallible 함수는 `SimTcadStatus` enum을 반환하고, 상세 원인은 스레드 로컬 `simtcad_last_error()`로 조회합니다. Rust 패닉은 FFI 경계에서 차단됩니다.
- **물리 비복제 원칙**: C 계층(`crates/simtcad-capi`)은 순수 ABI 래퍼이며 물리식을 중복 구현하지 않습니다. 외부 C 선형 솔버(UMFPACK, MKL PARDISO, cuDSS)는 `simtcad_solver_new_with_linsolver`의 `SimTcadLinearSolveCb` 콜백으로 연결합니다.
- **버전 규칙**: `0.x`에서는 마이너 버전 업그레이드 시 구조체 필드 추가가 있을 수 있으며, `1.0` 이후에는 구조체 크기 필드(`struct_size`)와 심볼 버저닝으로 하위 호환을 보장합니다.

---

## 5. GaN 물리 모델 Rust 이식 가이드

현재 `main` 브랜치에 반영 중인 GaN HEMT(공핍형 및 p-GaN 게이트) 물리 모델은 `crates/simtcad-core/src/hetero.rs`에 미리 정의된 트레이트 훅을 구현하는 것만으로 FVM 조립기·선형 솔버를 재설계하지 않고 이식할 수 있습니다.

| 단계 | 이식 대상 (Python `main` 기준) | Rust 커널 구현 위치 | 검증 기준 |
|---|---|---|---|
| **1. 다중 재료 DB** | `materials.py` (GaN, AlN, AlGaN($x$), SiN, p-GaN) | `RegionType` 확장(ID $\ge 3$) + `MaterialTable` 구조체 | 파라미터 단위 테스트 |
| **2. 이종접합 밴드 오프셋** | $\psi_n = \psi + \theta_n$, $\psi_p = \psi - \theta_p$ | `BandEdgeModel` 구현 (`sg_edge_flux`는 이미 `delta_n`, `delta_p` 분리 완료) | 1D AlGaN/GaN 2DEG 농도 Ambacher 해석식 대비 $<1\%$ |
| **3. 분극 시트 전하** | 자발 + 압전 분극 $\sigma_{\text{pol}}$ | `PolarizationModel::node_fixed_charge_c_per_cm` 구현 | 1D/2D 계면 전하 보존 검증 |
| **4. 버퍼/표면 트랩 & Mg 불완전 이온화** | C/Fe 억셉터 트랩, 표면 도너 트랩, p-GaN Mg ($E_A \approx 0.17\,\text{eV}$) | `DynamicChargeModel::extra_charge_and_derivs` 구현 (야코비안 `dq_dn`, `dq_dp` 이미 조립 루프에 연결됨) | Python GaN 솔버 대비 전류 상대오차 $\le 10^{-6}$ |
| **5. 쇼트키 게이트 접촉** | 열전자 방출 경계조건($\Phi_B$, $v_{\text{th}}$) | `ContactKind::Schottky` 추가 및 `solver.rs` 경계 조건 확장 | 공핍형 HEMT $V_{\text{th}} \approx -5\,\text{V}$, p-GaN HEMT $V_{\text{th}} \approx 1.26\text{--}1.48\,\text{V}$ 일치 |
| **6. C ABI & PyO3 확장** | 이종접합 메시/재료 전달 | `simtcad-capi` 및 `simtcad-py`에 `region_materials`, `polarization`, `traps` API 추가 | `cargo test` & `pytest` 전체 통과 |

---

## 6. 고속 외부 선형 솔버 연동 계획

벤치마크 결과 20k~80k 노드에서 Rust 조립은 Python 대비 **8×~13.3×** 빠르며 전체 시간의 $<1\%$로 축소되었습니다. 나머지 95%+를 차지하는 희소 LU 분해에 대해, MKL PARDISO를 사용할 수 있는 멀티스레드 워크스테이션에서는 `CallbackLinearSolver`를 통해 MKL PARDISO를 연결하면 Rust 병렬 조립 + 멀티스레드 PARDISO 조합으로 대형 메시(100k+ 노드)의 총 계산 시간을 추가 단축할 수 있습니다.
