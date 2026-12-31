# SimTCAD 결과 3D 시각화 (VTK / ParaView)

SimTCAD는 계산된 소자 필드(field)를 VTK XML 파일로 저장할 수 있어요. 이 파일은
오픈소스 프로그램인 [ParaView](https://www.paraview.org/)나 다른 VTK 리더에서 바로 열 수 있어요.

## 내보내기

Python API:

```python
import simtcad as ot

dev = ot.mosfet()
res = dev.solve(bias={"gate": 1.5, "drain": 0.05})
res.to_vtk("mosfet.vtu")          # UnstructuredGrid
res.to_vtk("mosfet.vts")          # StructuredGrid (텐서곱 격자)
res.to_vtk("mosfet_3d.vts", extrude_um=1.0, extrude_layers=4)   # 2D 결과를 z 방향으로 압출

# 하위 솔버 결과(2D, 3D, 비정렬 2D)에도 같은 메서드가 있어요:
#   solver_result_3d.to_vtk("device3d.vtu")
from simtcad.io import export_vtk
export_vtk(res, "mosfet_nm.vtu", length_unit="nm")
```

명령줄:

```bash
simtcad export-vtk fields.npz -o fields.vtu          # NPZ 파일에서 (x, y, [z], psi, n, p, net_doping)
simtcad export-vtk --case all -o results/viz3d       # 내장 검증 케이스
simtcad export-vtk --case mosfet2d --format vts
```

내장 케이스: `diode3d` (3D PN 다이오드, Va = 0.6 V), `mosfet3d` (압출한 3D
MOSFET, Vg = 2 V, Vd = 0.05 V), `mosfet3d_narrow` (리세스 STI가 있는 좁은 폭 3D
MOSFET, W = 0.4 um, Vg = 1.6 V), `mosfet2d` (2D MOSFET 필드 케이스, Vg = 2 V,
Vd = 1.5 V; 1 um로 압출한 `mosfet2d_extruded`도 함께 저장).

## 파일에 들어가는 데이터

좌표는 기본적으로 마이크로미터 단위예요 (`length_unit`: `um`, `nm`, `cm`).

| 배열 | 위치 | 의미 |
|---|---|---|
| `psi` | 절점 | 정전위 [V] |
| `n`, `p` | 절점 | 전자 / 정공 농도 [cm^-3] |
| `log10_n`, `log10_p` | 절점 | 캐리어 농도의 log10 |
| `E` | 절점 | 전계 벡터 -grad(psi) [V/cm], 3성분 |
| `E_mag` | 절점 | \|E\| [V/cm] |
| `net_doping` | 절점 | N_D - N_A [cm^-3] |
| `log_signed_doping` | 절점 | sign(N) log10(1 + \|N\|) |
| `region_id` | 절점, 셀 | 재료 영역 번호 (1 실리콘, 2 산화막, ...) |
| `contact_id` | 절점 | 내부는 0, 접촉은 접촉 번호 (루트의 `contacts` 속성에 이름 기록) |
| `phin`, `phip` | 절점 | 준 페르미 준위 [V], 볼츠만 관계식; 절연체에서는 NaN |

바이어스 조건은 루트 요소의 `bias` 속성에 저장돼요.

## ParaView에서 보기

1. **File > Open**에서 `.vtu` 또는 `.vts` 파일을 고르고 **Apply**를 눌러요.
2. 툴바의 드롭다운에서 색으로 표시할 배열을 골라요 (예: `psi`, `log10_n`,
   `E_mag`, `log_signed_doping`). `region_id`를 고르면 소자 구조가 보이고,
   범주형 색상표를 쓰면 좋아요.
3. **Clip**(툴바의 가위 아이콘)은 평면으로 소자를 잘라요. Properties 패널에서
   평면의 원점과 법선을 옮기면 내부를 볼 수 있어요.
4. **Slice**는 평면 단면을, **Contour**는 선택한 스칼라의 등위면을 보여 줘요.
5. `region_id`에 **Threshold**를 적용하면 특정 재료만 보이거나 숨길 수 있어요.
   예를 들어 실리콘만 보이거나 산화막을 투명하게 할 수 있어요.
6. 벡터 `E`는 **Glyph** 필터에서 Vectors를 `E`로 지정하면 화살표로 볼 수 있어요.
7. 왼쪽 마우스 버튼으로 회전, 가운데 버튼으로 이동, 휠로 확대/축소해요.
   **File > Save Screenshot**으로 이미지를 저장해요.

2D 결과는 z = 0 평면에 놓여 있으니, 3D로 보려면 압출한 파일을 사용하면 돼요.

## 참고

* 저장 기능은 NumPy와 표준 라이브러리만 사용해서 추가 의존성이 필요 없어요.
* 준 페르미 준위는 볼츠만 관계식 phin = psi - V_T ln(n / n_i),
  phip = psi + V_T ln(p / n_i)로 계산해요.
