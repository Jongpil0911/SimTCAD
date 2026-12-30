# 07. SimTCAD 네이티브 커맨드 덱 문법 (Command Deck Format)

[English](07_command_deck_format.md) | **한국어**

SimTCAD는 현대적 TOML 덱(`.toml`)과 더불어, 기존 상용 TCAD 워크플로에 익숙한 엔지니어가 자연스럽게 사용할 수 있는 **자체 네이티브 커맨드 덱 문법**을 제공합니다.
- **소자 시뮬레이션 덱 (`.otd`)**: 블록 섹션 기반 (`Workspace`, `Terminal`, `Models`, `Numerics`, `Output`, `Sequence`)
- **구조 정의 덱 (`.ots`)**: 순차 커맨드 기반 (`region`, `contact`, `profile`, `refine`, `build_mesh`)
- **워크벤치 파라미터 치환**: `@param_name@` 치환 문법 지원 (미정의 파라미터 및 문법 오류 시 정확한 `Line, Col` 진단 메시지 출력)

> 모든 키워드와 문법은 SimTCAD가 독자적으로 설계·구현한 재귀 하강 파서(`simtcad.deck.parser`)이며, 상용 툴의 문법이나 매뉴얼을 복제하지 않습니다.

---

## 1. 구조 덱 (`.ots`) 문법 예시

`decks/pn_diode_2d.ots`:
```text
# 2D Planar Silicon PN Junction Diode Structure Deck
region "silicon" material="Silicon" box=(0.0, 0.0, 2.0, 0.5)
contact "anode" kind="ohmic" edge="left"
contact "cathode" kind="ohmic" edge="right"
profile "p_well" species="Acceptor" conc=1.0e16 box=(0.0, 0.0, 1.0, 0.5)
profile "n_well" species="Donor" conc=1.0e16 box=(1.0, 0.0, 2.0, 0.5)
refine "junction_win" x=(0.8, 1.2) spacing=0.015
build_mesh nx_half=30 ny=5
```

| 명령어 | 주요 인자 | 설명 |
|---|---|---|
| `region` | `material`, `box=(x0,y0,x1,y1)`, `thickness_nm`, `L_gate_um` | 반도체(`Silicon`)·절연체(`SiO2`) 영역 정의 |
| `contact` | `kind="ohmic"\|"gate"`, `edge` | 전극 경계 조건 위치 및 유형 정의 |
| `profile` | `species="Acceptor"\|"Donor"`, `conc`, `box`/`depth` | 균일 또는 해석적 도핑 프로파일 추가 |
| `refine` | `x=(a,b)` / `y=(a,b)`, `spacing` | 접합부·채널 표면 격자 세밀화 윈도우 |
| `build_mesh` | `nx_half`, `ny`, `nx_ch`, `ny_si_surf` | 2D 유한체적 격자 생성 지시 |

---

## 2. 소자 덱 (`.otd`) 문법 예시

`decks/mosfet_2d.otd`:
```text
Workspace {
    name = "mosfet_native"
    device_type = "mosfet"
    structure = "mosfet_2d.ots"
    workfunction_shift = -0.56
}

Terminal {
    source { bias = 0.0 }
    drain  { bias = 0.05 }
    gate   { bias = 0.0 }
    bulk   { bias = 0.0 }
}

Models {
    T = 300.0
    mobility_model = "caughey_thomas"
    enable_srh = true
}

Numerics {
    max_newton_iter = 60
    psi_tol = 1.0e-8
}

Output {
    Potential, ElectronDensity, HoleDensity
}

Sequence {
    Equilibrium { Poisson }
    Bias(terminal="drain", value=0.05)
    Ramp(terminal="gate", start=0.0, stop=2.0, steps=21) {
        Coupled { Poisson Electron Hole }
    }
}
```

---

## 3. 워크벤치 `@param@` 파라미터 치환 및 실행

```python
from simtcad.flow import run_deck_file

# @NA@, @TOX@ 등의 플레이스홀더를 실행 시점에 치환
res = run_deck_file("decks/pn_diode_2d.otd", output_root="results", params={"NA": 2.0e16})
```

또는 CLI로 직접 실행:
```bash
simtcad run decks/pn_diode_2d.otd -o results
simtcad run decks/mosfet_2d.toml -o results
```

---

## 4. 향후 계획: 상용 스타일 덱 변환기 (Commercial-Style Deck Converter)
로드맵 Phase 1–2에서 기존 상용 TCAD 스타일의 구조/소자 커맨드 파일을 파싱해 SimTCAD `.ots`/`.otd` 및 `.toml` 형식으로 자동 매핑하는 CLI 변환기(`simtcad import-deck`)를 추가할 예정입니다.
