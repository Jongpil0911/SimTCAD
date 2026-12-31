# Python 스크립팅 API 가이드 / Python Scripting API Guide

본 패키지는 기존 TCAD 덱을 불러와 실행하는 것뿐만 아니라, 일반 Python 스크립트나 Jupyter 노트북에서 소자 구조·물리 모델·바이어스 스윕·시각화·출력을 코드로 직접 제어할 수 있는 공개 API를 제공합니다. 대화형 셸(`shell`) 역시 동일한 `Device` / `SweepResult` 객체를 얇게 감싼 래퍼입니다.

This package provides a clean public Python API for writing TCAD simulations as plain Python scripts or Jupyter notebooks—building structures, configuring physical models, solving single bias points or sweeps, plotting, and exporting open formats. The interactive CLI shell is a thin wrapper over the exact same `Device` and `SweepResult` objects.

---

## 1. 빠른 시작 / Quick Start

```python
import numpy as np
import simtcad as ot  # 패키지 이름은 배포 시 변경될 수 있습니다 / import alias recommended

# (A) Python으로 직접 MOSFET 생성 및 Id-Vg 스윕 / Pure-Python MOSFET Id-Vg sweep
dev = ot.mosfet(L_gate_um=1.0, t_ox_nm=15.0, Na_sub=1e17, Nd_sd=1e19)
dev.set_models(mobility="caughey_thomas", srh=True, statistics="fermi")
sweep = dev.sweep("gate", np.linspace(0.0, 2.0, 21), fixed={"drain": 0.05})
sweep.plot("mosfet_idvg.png", logy=True)
sweep.to_csv("mosfet_idvg.csv")
sweep.to_plt("mosfet_idvg.plt")
sweep.to_vtk("mosfet_fields.vtu")
```

```python
# (B) 기존 TCAD 덱 로드 후 파라미터 수정 / Load existing TCAD deck & override parameters
dev = ot.load("tests/fixtures/triage/si_diode/Diode_des.cmd")
dev.set("Va", 0.75)
dev.set("device.Na", 2e16)
sweep = dev.solve()
sweep.plot("diode_iv.html", logy=True)  # Plotly 대화형 HTML / interactive Plotly HTML
```

---

## 2. 소자 생성 / Creating a `Device`

| 방법 / Method | 설명 (KO) | Description (EN) |
|---|---|---|
| `ot.load(path, params=None)` | `.toml`, `.otd`, `.otp`, 기존 `.cmd` 덱 로드 (인접 `gtree.dat`·`*_dvs.cmd` 자동 탐색) | Load `.toml`, `.otd`, `.otp`, or existing `.cmd` deck (auto-discovers sibling `gtree.dat` & `*_dvs.cmd`) |
| `ot.Device.from_structure(structure)` | `ot.Structure`로 직접 정의한 2D 메쉬·영역·재료·도핑·접점으로부터 생성 | Build from a declarative 2D `ot.Structure` (mesh, regions, materials, doping, contacts) |
| `ot.pn_diode(...)` | 2D 급준 Si PN 다이오드 빌더 | 2D abrupt Si PN junction diode builder |
| `ot.mosfet(...)` | 2D 평면형 Si n-MOSFET 빌더 | 2D planar Si n-MOSFET builder |
| `ot.gan_hemt(mode="dmode"\|"pgate", ...)` | 2D AlGaN/GaN HEMT 빌더 | 2D AlGaN/GaN HEMT builder |

### 커스텀 2D 구조 빌더 / Custom 2D Structure Builder (`ot.Structure`)

```python
st = ot.Structure(x_um=np.linspace(0.0, 2.0, 41), y_um=np.linspace(0.0, 0.5, 5))
st.add_region("si", x=(0.0, 2.0), y=(0.0, 0.5), material="Silicon")
st.add_doping(x=(0.0, 1.0), y=(0.0, 0.5), Na=1e16)
st.add_doping(x=(1.0, 2.0), y=(0.0, 0.5), Nd=1e16)
st.add_contact("anode", side="left")
st.add_contact("cathode", side="right")
dev = ot.Device.from_structure(st, device_type="pn_diode")
```

---

## 3. 물리 모델 설정 및 해석 / Models & Solving

### `dev.set_models(...)`
- `mobility`: `"constant"`, `"caughey_thomas"`, `"canali"`, `"masetti"`, `"klaassen"`, `"lombardi"`, `"gan_2deg"`, `"gan_farahmand"`
- `srh` (`bool`), `auger` (`bool`), `traps` (`bool`), `incomplete_ionization` (`bool`)
- `statistics`: `"boltzmann"` | `"fermi"` (Fermi-Dirac)
- `bgn`: `"none"` | `"slotboom"` | `"klaassen"`
- `T`: 격자 온도 [K] / lattice temperature [K]
- `linear_solver`, `max_iter`

### `dev.set(key, value)`
- 워크벤치 `@param@` 치환 변수(예: `"Va"`, `"Vg"`) 또는 점 표기 오버라이드(예: `"device.Na"`, `"solve.stop"`)를 설정합니다.
- Sets a workbench `@param@` variable or a dotted configuration override.

### `dev.solve(bias=None)` / `dev.sweep(terminal, values, fixed=None)`
- `res = dev.solve(bias={"anode": 0.6})`: 단일 바이어스 점 해석 (`SolveResult` 반환: `res.psi`, `res.n`, `res.p`, `res.currents`, `res.plot()`, `res.to_vtk()`).
- `sw = dev.sweep("gate", np.linspace(0, 2.0, 21), fixed={"drain": 0.05})`: 준정상 DC 스윕 (`SweepResult` 반환: `sw.voltages`, `sw.currents`, `sw.metrics`, `sw.plot()`, `sw.plot_field()`, `sw.to_csv()`, `sw.to_plt()`, `sw.to_vtk()`).

---

## 4. 예제 스크립트 / Example Scripts (`examples/python/`)

1. `examples/python/pn_diode_iv.py`: `Structure`로 2D PN 다이오드를 직접 구성하고 순방향 I-V 스윕·플롯·CSV/PLT/VTU 내보내기.
2. `examples/python/mosfet_idvg.py`: `mosfet()` 빌더와 Fermi-Dirac 통계로 2D n-MOSFET Id-Vg 스윕 수행.
3. `examples/python/modify_existing_deck.py`: 기존 `.cmd` 덱을 `load()`로 불러온 뒤 파라미터(`Va`, `device.Na`)와 통계 모델을 수정해 실행.

---

## 5. 측정 데이터와 시뮬레이션 비교 / Comparing Simulations with Reference Data

### 한국어

CSV, TSV, Excel(.xlsx) 파일을 불러올 수 있어요. Excel은 openpyxl이 설치되어 있으면 이를 사용하고, 없으면 내장된 간단한 XLSX 읽기 기능을 사용해요. 내부 비교 단위는 전압 V, 전류 A/cm예요. 절대 전류(A)는 소자 폭 'W'가 있어야 변환할 수 있어요. 폭은 W="100um"처럼 단위를 포함하거나 units={"W": "um"}로 지정해요.

~~~python
import numpy as np
import simtcad as ot

meas = ot.load_measurement(
    "measurements/idvg.csv", x="Vg", y="Id",
    units={"Vg": "V", "Id": "A", "W": "um"},
    meta={"device": "nMOS", "W": 100, "T": 300, "tag": "measured"},
)

dev = ot.mosfet()
sw = dev.sweep("gate", np.linspace(0, 1.8, 13), fixed={"drain": 0.05})
cmp = ot.compare(sw, meas, unit="A/mm")
print(cmp.metrics)       # 서브스레숄드 RMS log10 오차, 온 영역 상대 오차
print(cmp.extracted)     # Vth, SS, Ion, Ioff, BV와 차이 (시뮬레이션 - 기준 데이터)
cmp.plot("comparison.png")                 # 선형·로그 축 겹침 그래프
files = cmp.export("results/comparison")   # CSV + JSON + PNG + HTML
~~~

- **여러 곡선**: y=["Vd=0.05", "Vd=1.0"] 또는 y="*"로 열마다 다른 곡선을 읽어요. ot.compare(sw, meas)는 시뮬레이션의 드레인 전압에 맞는 곡선을 고르고, ot.compare([sw1, sw2], meas)나 ot.compare({"Vd=0.05": sw1}, meas)로 여러 곡선을 비교해요. 긴 형식의 표는 group_by="Vd"를 사용해요.
- **데이터 구분**: meta["tag"]는 measured, simulated-literature, analytic 중 하나예요. simulated-literature에는 tool과 model이 필요해요.
- **출처**: source={"doi": "...", "figure": "Fig. 3", "curve": "..."} 또는 meta["source"]에 기록해요.
- **지표 추출**: 전류의 절댓값을 사용해요. Vth는 기본값 1e-6 A/cm의 정전류 기준이고(vth_current로 변경), SS는 Vth 이하 구간의 선형 피팅이에요. Ion과 Ioff는 겹치는 전압 구간의 양 끝값이에요. BV는 항복 해석이거나 bv_current를 지정했을 때 그 전류에 도달하는 전압으로 구해요. 해당하지 않거나 범위 밖이라 추출할 수 없는 값은 비워 둬요.

**프로젝트 폴더 규칙**: 측정 파일은 프로젝트의 measurements/에 둬요. 같은 폴더에 idvg.csv.json처럼 파일명 뒤에 .json을 붙인 파일에 x, y, units, meta, source를 저장하면 불러올 때 자동으로 사용해요.

~~~text
simtcad> meas
simtcad> meas load idvg.csv
simtcad> meas load idvg.csv x=Vg y=Id xunit=V yunit=A W=100um T=300 tag=measured
simtcad> compare unit=A/mm out=results/comparison
simtcad> calibrate device.Na_sub=5e16:2e17
~~~

**선택적 보정(calibration)**: 사용자가 명시적으로 고른 파라미터만, 지정한 범위 안에서 맞춰요.

~~~python
fit = ot.calibrate(dev, meas, {"workfunction_shift": (-0.2, 0.2)})
print(fit.record)   # status = "calibrated", 초기값, 보정값, 범위, 기준 데이터
fit.save("results/calibration.json")
~~~

보정 후에는 장치 정보, 이후 계산 결과, 그래프 제목, 비교 보고서, 내보낸 결과 옆에 저장되는 .calibration.json에 calibrated라고 기록돼요. 보정에 사용한 데이터와 잘 맞는다는 것은 독립적인 검증을 뜻하지 않아요.

### English

Load CSV, TSV, or Excel (.xlsx) reference curves with load_measurement. Current units may be A, A/mm, A/cm, or A/um; prefixes such as mA are also accepted. Absolute currents require a device width with units. Values are normalized internally to A/cm.

Use y="*" or a list of columns for files with one curve per column. Reference tags are measured, simulated-literature (requires tool and model), and analytic; source stores the DOI, figure, and curve.

compare(sweep, meas) returns the RMS log10 error in the subthreshold region and the RMS relative error in the on region, together with Vth, SS, Ion, Ioff, and BV extracted from both curves. Comparison.plot() creates linear and logarithmic overlays, and Comparison.export() writes CSV, JSON, PNG, and HTML files.

The interactive shell discovers data in the project's measurements/ folder. meas list, meas load, compare, and calibrate operate on the same public API.

calibrate(device, meas, parameters) is optional and fits only the named parameters within the supplied bounds. Supported parameters are deck device.*/physics.* keys or @param@ names, builder arguments of devices created with pn_diode, mosfet, and gan_hemt, the temperature T, and contact work functions such as contacts.gate.workfunction_shift. Every calibrated result is labeled calibrated.
