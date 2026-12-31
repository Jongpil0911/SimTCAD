# 구조 설계 Python API (`simtcad.design`) / Structure design Python API

## 한국어

블렌더의 `bpy`처럼, 소자 구조를 파이썬 코드만으로 설계하기 위한 API입니다.
모든 연산은 메서드 호출 하나이고, 호출할 때마다 같은 동작을 다시 만드는 파이썬 문장이
`s.history`에 기록됩니다. 나중에 만들 뷰어(2단계)는 화면에서 한 조작을 바로 이 호출로 기록하게 됩니다.

### 짧은 예

```python
import simtcad as ot

s = ot.Structure2D("nmos", units="um")
sub = s.rect("substrate", (0, 0), (2.0, 0.8), material="Si")
ox = s.rect("gate_oxide", (0, 0.8), (2.0, 0.815), material="SiO2")
s.dope(sub, "boron", 1e17)
s.dope((0, 0.65, 0.5, 0.8), "arsenic", 1e19)
s.dope((1.5, 0.65, 2.0, 0.8), "arsenic", 1e19)
s.contact("source", at=(0, 0.8, 0.3, 0.8))
s.contact("drain", at=(1.7, 0.8, 2.0, 0.8))
s.contact("gate", at=(0.5, 0.815, 1.5, 0.815), kind="gate")
s.contact("bulk", side="bottom")
s.refine((0, 0.65, 2.0, 0.815), 0.005)
s.mesh(max_size=0.05)

s.plot("materials", "nmos_materials.png")   # "doping" (net/abs), "mesh"
dev = s.to_device(models={"mobility": "caughey_thomas", "statistics": "fermi"})
sw = dev.sweep("gate", [0.0, 0.5, 1.0, 1.5], fixed={"drain": 0.05})

s.to_script("nmos.py")   # 구조를 다시 만드는 스크립트
s.save("nmos.ots")       # 연산 기록(JSON)
s2 = ot.Structure2D.load("nmos.ots")
```

### 기능

| 분류 | 호출 |
|---|---|
| 도형 | `rect(name, p0, p1, material, priority, helper)`, `polygon(name, points, ...)`, `circle(name, center, radius, segments=64, ...)` |
| 불리언 | `union(name, a, b, ...)`, `intersect(name, a, b, ...)`, `subtract(name, base, *tools)` (피연산자는 기본적으로 결과로 대체됨, `consume=False`면 유지) |
| 우선순위 | `priority=` 또는 `set_priority(region, p)` (겹친 곳에서 큰 값이 이김) |
| 도핑 | `dope(region 또는 (x0,y0,x1,y1), species, conc, profile='uniform'|'gaussian'|'erf', ...)` |
| 전극 | `contact(name, side=..., span=...)`, `contact(name, at=(x0,y0,x1,y1))`, `contact(name, on=region)` |
| 메쉬 | `mesh(max_size, max_size_x, max_size_y, x_lines, y_lines, x, y)`, `refine(box, max_size)` |
| 물리 부가 | `bulk_trap`, `surface_trap`, `sheet_charge`, `polarization`, `channel_2deg`, `region_id` |
| 출력 | `build()` → 2D 메쉬, `to_device(models)` → `Device`, `plot(what)` |
| 기록 | `history`, `operations`, `to_script(path)`, `save(path)`, `Structure2D.load(path)`, `Structure2D.from_script(path)` |

- 재료는 기존 재료 DB(`Si`, `SiO2`, `SiN`, `GaN`, `AlN`, `AlGaN`, `Al0.25Ga0.75N` 등)를 그대로 씁니다. `material_kwargs`로 `al_fraction` 등을 넘길 수 있습니다.
- 도핑 단위는 cm⁻³입니다. 도펀트 이름으로 donor/acceptor가 정해지며, 모르는 이름이면 `type=`을 지정해야 합니다.
  - gaussian: `peak·exp(-½((x-cx)/sx)² - ½((y-cy)/sy)²)`, `sigma=(None, sy)`이면 1차원.
  - erf: `½·peak·(1 ± erf((좌표-position)/(√2·sigma)))`, `side='-'`이면 position 아래/왼쪽이 높은 쪽.
  - 도핑은 기본적으로 더해집니다. `combine='replace'`는 대상 노드의 기존 도핑을 지우고 넣습니다.
  - 박스 도핑은 경계 노드를 포함합니다. `closed={'x1': False}`로 특정 면의 노드를 뺄 수 있습니다(급격한 접합).
- 그림: 재료, 도핑(net은 부호 있는 로그 색상, abs는 로그 색상), 메쉬. SciencePlots IEEE 스타일, 300 DPI.

### 검사되는 오류

- 영역끼리 겹치는데 서로 다른 우선순위가 없으면 `GeometryError`.
- 경계 상자 안에 어느 영역에도 속하지 않는 빈 곳이 있으면 `GeometryError` (`background=`를 주면 그 재료로 채움).
- 오믹 전극이 반도체에 닿지 않으면 `DesignError`. 전극이 계면이나 바깥 경계 위의 노드를 하나도 고르지 못해도 오류.
- 이름이 중복되거나, 불리언으로 이미 대체된 영역을 다시 쓰면 오류.

### 기록과 재현

`to_script`가 만든 스크립트를 실행하면 변수 `s`에 같은 구조가 생깁니다. `.ots` 파일은 같은 연산 기록을 JSON으로 저장한 것입니다.
둘 다 다시 불러오면 연산 기록과 만들어진 메쉬가 원본과 같습니다(테스트로 확인).

### 기존 프리셋과의 비교

`simtcad.design_presets`에 프리셋(PN 다이오드, n-MOSFET, AlGaN/GaN HEMT)을 설계 API로 다시 만든 함수가 있습니다.
프리셋의 격자선을 그대로 주면(`grid=(mesh.x, mesh.y)`, `units='cm'`) 메쉬의 모든 필드가 프리셋과 같고, I-V도 비트 단위로 같습니다.
`units='um'`에서는 cm 변환 때 생기는 1e-15 수준의 반올림 차이 때문에 오프 상태처럼 작은 전류가 몇 % 달라질 수 있습니다.
이 비교는 설계 API가 같은 구조를 만드는지 확인하는 소프트웨어 테스트이며, 물리적 정확도를 문헌과 비교한 결과가 아닙니다.
자동 메쉬는 격자 자체가 달라서 결과가 달라집니다(아래 표). 이는 API 오류가 아니라 격자 의존성입니다.
n-MOSFET 자동 메쉬(101×48, 표면 근처 5 nm 균일)는 프리셋 격자(51×29, 표면 쪽으로 몰린 격자)와 달리 반전층을 성기게 잡습니다.
문턱 아래 구간에서 전류 상대 차이는 최대 39%지만, 같은 전류에서의 게이트 전압 차이로 보면 8~13 mV입니다.
켜진 상태(Vg 1.8 V)의 전류 차이는 1.8%입니다.

| 소자 | 같은 격자: 최대 상대 오차 | 자동 메쉬: 최대 상대 오차 |
|---|---|---|
| PN 다이오드 | 0 (비트 단위 일치) | 0.065% |
| n-MOSFET | 0 (비트 단위 일치) | 39% (문턱 아래 구간, 격자 차이) |
| AlGaN/GaN HEMT | 0 (비트 단위 일치) | 28% (격자 차이) |

상대 오차는 최대 전류의 1e-6보다 큰 점에서만 계산했습니다.

### 한계

- 솔버가 정렬 격자(텐서곱)를 쓰므로 비스듬한 변이나 원은 계단 모양으로 근사됩니다. 격자선은 꼭짓점 좌표에만 놓입니다.
- 불리언 연산은 CSG 트리로 저장하고 셀 중심 포함 여부로 판정합니다. 결과 다각형을 따로 계산하지는 않습니다.
- 맞닿은 두 영역을 각각 도핑하면 경계 노드에는 두 도핑이 더해집니다. 프리셋처럼 한 번만 넣으려면 박스 하나로 도핑하세요.
- `Device.sweep`은 HEMT에서 기존 오류(`HEMTMetrics`)로 실패합니다. 설계 API 문제가 아니며, HEMT 비교는 솔버를 직접 호출했습니다.
- 뷰어, 내장 콘솔, 화면 조작 기록(2단계)은 아직 없습니다.

예제: `examples/python/design_mosfet.py`, `design_boolean.py`, `design_presets.py`. 테스트: `tests/test_design.py`.

## English

`simtcad.design` lets you design a 2D device structure entirely in Python, in the spirit of Blender's
`bpy`: every modelling step is one method call, and every call appends the equivalent Python statement
to `s.history`. The planned viewer (phase B) will record GUI actions as these same calls.

```python
import simtcad as ot

s = ot.Structure2D("pn", units="um")
s.rect("silicon", (0, 0), (2, 0.5), material="Si")
s.dope((0, 0, 1, 0.5), "boron", 1e16, closed={"x1": False})
s.dope((1, 0, 2, 0.5), "phosphorus", 1e16, closed={"x0": False})
s.contact("anode", side="left")
s.contact("cathode", side="right")
s.mesh(max_size=0.05)
dev = s.to_device()
```

**Shapes.** `rect`, `polygon`, `circle` return a `Region` handle; `helper=True` makes a shape that is
only used as a boolean operand. **Booleans.** `union`, `intersect`, `subtract` store CSG trees and
consume their operands unless `consume=False`. **Doping.** `dope` targets a region or a box
`(x0, y0, x1, y1)`; profiles are uniform, gaussian and erf; `combine='replace'` overwrites earlier doping.
**Contacts.** `side=` (outer boundary, optional `span`), `at=` (box; nodes on an interface or boundary),
or `on=` (exposed surface of a region). **Mesh.** `mesh` sets the maximum cell size, forced lines or an
explicit grid; `refine` limits the cell size in a box. **Output.** `build()` returns the solver mesh,
`to_device(models)` a `Device`, and `plot('materials'|'doping'|'mesh')` a 300 DPI figure.

**Validation.** Overlapping regions without distinct explicit priorities, uncovered parts of the bounding box,
and ohmic contacts that do not touch a semiconductor raise errors.

**Recording.** `to_script` writes a script that rebuilds the structure; `save`/`Structure2D.load` store the
same operation log as JSON (`.ots`). Both round trips reproduce the history and the mesh exactly.

**Preset equivalence.** With the preset grid lines and `units='cm'`, the design-API rebuilds of the PN diode,
n-MOSFET and AlGaN/GaN HEMT presets produce identical meshes and bit-identical I-V curves. In micrometre units the
cm conversion introduces ~1e-15 relative round-off, which can move tiny off-state currents by a few percent.
These comparisons are software tests that the design API builds the same structure; they are not
literature validation of physical accuracy. With the automatic mesh the grid differs, so results differ (diode 0.065%,
MOSFET up to 39% in subthreshold, HEMT up to 28%); this is mesh dependence, not an API error. For the MOSFET the
subthreshold difference corresponds to a gate-voltage shift of 8-13 mV at the same current, and the on-state
current at Vg = 1.8 V differs by 1.8%.

**Limits.** The solver uses a structured tensor-product grid, so slanted edges and circles are staircased.
Booleans are evaluated by cell-centre inclusion rather than by computing result polygons. Doping two touching
regions separately adds both dopings on shared boundary nodes. `Device.sweep` fails for HEMTs because of a
pre-existing metrics bug. Viewer, embedded console and GUI recording are phase B.

## 설계 뷰어 (2단계 첫 버전) / Design viewer (phase B, first slice)

### 한국어

`python -m simtcad.design_viewer [script.py] --port 8765` 로 실행하고 브라우저에서
`http://127.0.0.1:8765/` 를 엽니다. 서버는 localhost에만 열립니다.

- 화면: 재료, 도핑(net/abs, 로그 색상), 메쉬, 전극을 캔버스에 그립니다. 모델이 바뀌면 서버가 보낸 이벤트(SSE)로 다시 그립니다.
- Python 콘솔: 입력한 코드가 화면의 구조 `s`에 대해 실행됩니다. 콘솔에서 한 연산도 `s.history`에 기록됩니다.
- GUI 동작: 사각형 추가, 도핑, 전극 버튼이 같은 `Structure2D` 호출로 실행되고, 그 호출이 동작 기록에 Python 문장으로 남습니다.
- 스크립트: `/api/script` 또는 "스크립트 보기"로 세션 전체를 다시 실행할 수 있는 스크립트를 받습니다.

아직 없는 것: 마우스로 도형 그리기, 불리언·다각형 버튼, 기존 TypeScript 웹 UI와의 통합.

### English

Run `python -m simtcad.design_viewer [script.py] --port 8765` and open `http://127.0.0.1:8765/`
(localhost only). The canvas shows materials, doping (net/abs) and the mesh and refreshes through
server-sent events when the model changes. The console executes Python against the live structure `s`.
GUI buttons (add rectangle, dope, contact) run the same `Structure2D` calls and are recorded as Python
statements; `/api/script` returns a replayable script of the session. Mouse drawing, boolean/polygon
buttons and integration with the existing TypeScript web UI are not included yet.
