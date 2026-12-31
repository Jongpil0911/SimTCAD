# 기존 TCAD 덱 호환 실행·대화형 셸·출력 형식 가이드

이 문서는 기존 TCAD 덱을 별도 수동 변환 없이 바로 실행하고, GNU Octave 스타일로 대화형 조작하며, 기존 후처리 스크립트 및 오픈소스 시각화 도구(ParaView, VisIt, PyVista, Python/Octave)와 호환되는 형식으로 결과를 내보내는 방법을 설명합니다.

## 1. 기존 TCAD 덱 직접 실행 (`simtcad run`)

`.toml`, `.otd`, `.otp` 네이티브 덱뿐만 아니라 기존 TCAD 명령어 덱(`.cmd`: 소자 덱 및 공정 덱)을 그대로 전달할 수 있습니다.

```bash
# 기존 소자 덱 직접 실행 (인접 gtree.dat 기본 파라미터와 *_dvs.cmd 구조 파일 자동 탐색)
simtcad run tests/fixtures/triage/si_diode/Diode_des.cmd -o results

# 파라미터를 CLI에서 직접 덮어쓰기 + .plt 및 .vtu 동시 출력
simtcad run tests/fixtures/triage/si_mosfet/IdVg_des.cmd -p Vg=1.8 -p Lg=0.5 --export-plt --export-vtk

# 기존 공정 덱 및 네이티브 .otp 공정 덱 직접 실행
simtcad run tests/fixtures/triage/nmos_process/nmos_fps.cmd
simtcad run decks/nmos_process.otp
```

## 2. 대화형 셸 (`simtcad shell`) 및 Jupyter 세션 API

### 2.1 CLI 대화형 REPL

```bash
simtcad shell tests/fixtures/triage/si_diode/Diode_des.cmd
```

```text
simtcad> info
simtcad> set Va 0.75
simtcad> solve
simtcad> sweep anode 0.0 0.8 17
simtcad> plot iv --logy --out diode_iv.png
simtcad> plot iv --html --out diode_iv.html
simtcad> plot field:psi --out diode_psi.png
simtcad> export diode.plt
simtcad> export diode.vtu
simtcad> quit
```

비대화형 스크립트 실행(`-c` 또는 파이프)도 지원합니다.

```bash
simtcad shell -c "load tests/fixtures/triage/si_diode/Diode_des.cmd; set Va 0.7; solve; export out.plt"
```

### 2.2 Jupyter / Python API (`simtcad.compat.Session`)

```python
from simtcad.compat import Session

s = Session(output_root="results/interactive")
s.load("tests/fixtures/triage/si_mosfet/IdVg_des.cmd")
s.set("Vg", 1.5)
s.set("device.Na_sub", 2e17)
s.solve()
path_png, fig = s.plot("iv", logy=True)
s.export("mos_idvg.plt")
s.export("mos_fields.vtu")
```

## 3. 호환 출력 형식 (`simtcad export` 및 `simtcad.compat.exporters`)

| 형식 | 확장자 | 대상 데이터 | 용도 및 호환 도구 |
|---|---|---|---|
| 표준 CSV | `.csv` | I-V, 항복, 과도, 공정 프로필 | Python(pandas/numpy), GNU Octave, Excel |
| 텍스트 곡선 형식 (`DF-ISE text`) | `.plt` | 단자별 `OuterVoltage`, `TotalCurrent`, `time` | 기존 TCAD 후처리 스크립트, `read_plt()`로 왕복 읽기 지원 |
| VTK XML 비정렬 격자 | `.vtu` | 2D 사각형(`VTK_QUAD`) / 3D 육면체(`VTK_HEXAHEDRON`) 필드 | ParaView, VisIt, PyVista |
| VTK 레거시 ASCII 직교 격자 | `.vtk` | 2D/3D 직교 격자 스칼라 필드 | ParaView, 경량 텍스트 파서 |

### 단독 변환 CLI

```bash
simtcad export results/si_diode_n0/node_000_iv.csv results/diode.plt
simtcad export results/si_diode_n0/node_000_fields.npz results/diode.vtu
simtcad export results/si_diode_n0/node_000_fields.npz results/diode.vtk
```


## 4. 추가 호환 형식 (.in 소자·공정 덱, 2D 외부 공정, 단독 구조 스크립트)

- **행 기반 소자 덱 (`.in`, `atlas_in`)**: `go <소자 시뮬레이터>`, `set`/`$var`, `x.mesh`/`y.mesh`, `region`, `electrode`, `doping`, `models`, `contact`, `solve` 구문을 SimTCAD TOML로 변환해 바로 실행해요.
- **행 기반 공정 덱 (`.in`, `athena_in`)**: `go <공정 시뮬레이터>`, `line x/y`, `init`, `deposit`, `etch`, `implant`, `diffus`, `extract` 구문을 1D 또는 2D(`ProcessState2D`)로 직접 실행해요.
- **2D 외부 공정 덱 (`*_fps.cmd`)**: `line x`와 `line y`가 함께 있으면 `ProcessState2D`로 실행하고 `mask`/`photo` 마스킹을 반영해요.
- **단독 구조 스크립트 (`*_dvs.cmd`)**: `(define ...)`, `(geo:create-rectangle ...)`, `(geo:define-contact-set ...)`, `(dr:define-constant-profile ...)` 형식의 구문을 `Structure2D`와 `Mesh2D`로 변환하고 재현 가능한 Python 스크립트와 VTK(`.vtu`) 격자를 내보내요.
