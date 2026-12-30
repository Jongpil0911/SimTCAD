# 밴드 간 터널링, 트랩 보조 터널링과 게이트 터널링

[English](tunneling.md) | **한국어**

공개 논문의 식과 계수로 구현했다. 전계는 V/cm, 생성률은 cm⁻³ s⁻¹, 전류밀도는 A/cm² 단위이다.

## 모델과 입력

- **국소 Kane BTBT [1, 3]:** `G0 = A E^P exp(−B/E)`. Si 간접 전이는 `A = 3.29e15`, `B = 2.38e7 V/cm`, `P = 2.5`, 직접 전이는 `A = 1.35e20`, `B = 1.01e8 V/cm`, `P = 2`이다. `A`의 단위는 cm⁻³ s⁻¹ (cm/V)^P이다. 두 전이 중 하나만 선택하며 자동으로 합산하지 않는다.
- **Hurkx 통계 인자 [2]:** `R_BTBT = G0 D`, `D = (np − ni²)/[(n + ni)(p + ni)]`. 열평형에서 0이고, 소수 캐리어가 ni보다 훨씬 적은 역방향 공핍층에서 −1에 접근한다.
- **간략화한 Schenk 모델 [4]:** 포논 흡수·방출 분기를 포함하며, 1 MV/cm에서 간접 Kane 생성률에 맞췄다.
- **Hurkx TAT [2]:** SRH 재결합률을 `1 + Γ(E)`배로 만든다. 기본 터널링 질량은 0.25 m0이고 트랩은 중간 밴드갭이다.
- **게이트 터널링 [5, 6]:** Si/SiO₂ 장벽 3.15 eV, 산화막 질량 0.42 m0에서 `J = A E² exp(−B/E)`, `A = 1.165e-6 A/V²`, `B = 2.475e8 V/cm`. 산화막 전압이 장벽보다 작으면 사다리꼴 장벽의 WKB 지수를 쓴다.

BTBT와 TAT는 해석적 야코비안과 함께 2차원 Python Newton 해석기에 결합된다. 게이트 전류는 후처리로 계산한다.

```text
Models {
    band2band = "kane_indirect"   # none | kane_indirect | kane_direct | schenk
    band2band_field = "grad_psi"  # grad_psi | path
    tat = false
    tat_mt = 0.25
    gate_tunneling = "fn"         # none | fn
}
```

Python에서는 `enable_tunneling(solver, btbt="kane_indirect", tat=False)`를 사용한다. 예제는 `decks/zener_btbt.otd`이다.

## 고도핑 Si 접합의 항복전압

밴드 간 터널링을 포함한 고도핑 Si 접합의 항복전압은 문헌과 정량적으로 일치하지 않아 **미검증(unvalidated)** 상태이며, 결과를 여기에 싣지 않는다.

## Kane 생성률과 역방향 전류

0.3–3 MV/cm에서 국소 간접 Kane 생성률은 독립적으로 계산한 같은 식과 상대오차 1e-14 수준으로 일치한다. 이는 수식 구현의 확인이며 실험 검증은 아니다. 
![Kane 생성률](../figures/tunneling/kane_rate_vs_field.png)

## Fowler–Nordheim 게이트 전류

산화막 두께 5, 7, 10 nm MOSFET의 결과를 독립적인 SI 단위 FN 식 및 수치적분한 WKB 장벽 지수와 비교했다. FN 42점과 직접 터널링 15점 모두 절대 상대오차가 2×10⁻⁶% 미만이다. 7 nm 산화막, V_G = 6 V에서 E_ox = 8.511 MV/cm이고 J = 1.9828×10⁻⁵ A/cm²이다.

![FN 전류](../figures/tunneling/fn_gate_leakage.png)

약 10 MV/cm를 넘는 전계(점선 오른쪽)는 수식 확인용 외삽이다.

## TAT

트랩 보조 터널링은 측정값이나 공개 기준과 대조한 검증이 아직 없다(**미검증, unvalidated**).

## 재현

```bash
uv run python scripts/validate_tunneling.py bv --junction 'p+n' --workers 6
uv run python scripts/validate_tunneling.py bv --junction 'p+n+' --workers 6
uv run python scripts/validate_tunneling.py kane
uv run python scripts/validate_tunneling.py mesh
uv run python scripts/validate_tunneling.py fn
uv run python scripts/validate_tunneling.py tat
uv run pytest tests/test_tunneling.py
```

BV 계산은 각 스윕을 저장하므로 중단 후 이어서 실행할 수 있다. 다시 계산하려면 `--refresh`를 붙인다. 모든 그림은 SciencePlots `['science', 'ieee']`와 300 DPI를 사용한다.

## 남은 한계

- 고도핑 항복과 TAT는 미검증(unvalidated) 상태이며(위 참조), Si 계수를 보정하지 않았다. 이 검증은 Boltzmann 통계와 고정 밴드갭을 사용한다.
- 국소 BTBT만 지원한다. 비국소 터널링 경로와 순방향 Esaki 특성은 검증하지 않았다.
- 간략화한 Schenk 모델은 1 MV/cm에서만 Kane에 맞췄다. 3 MV/cm에서는 간접 Kane보다 약 16배 크다.
- 많은 애벌런치 스윕이 무릎에서 멈추므로 † 값은 근사 추정이다.
- BTBT/TAT 결합은 2차원 Python 정상상태 해석기에 한정된다. 게이트 터널링은 자체 일관적으로 결합되지 않았다.
- 이 검증 범위는 Si에 한정된다.

## 참고문헌

1. E. O. Kane, "Theory of Tunneling," J. Appl. Phys. **32**, 83 (1961).
2. G. A. M. Hurkx, D. B. M. Klaassen, M. P. G. Knuvers, "A new recombination model for device simulation including tunneling," IEEE Trans. Electron Devices **39**, 331 (1992).
3. K.-H. Kao 외, "Direct and Indirect Band-to-Band Tunneling in Germanium-Based TFETs," IEEE Trans. Electron Devices **59**, 292 (2012).
4. A. Schenk, "Rigorous theory and simplified model of the band-to-band tunneling in silicon," Solid-State Electron. **36**, 19 (1993).
5. M. Lenzlinger, E. H. Snow, "Fowler-Nordheim Tunneling into Thermally Grown SiO2," J. Appl. Phys. **40**, 278 (1969).
6. K. F. Schuegraf, C. Hu, IEEE Trans. Electron Devices **41**, 761 (1994).
7. S. M. Sze, G. Gibbons, "Avalanche breakdown voltages of abrupt and linearly graded p-n junctions in Ge, Si, GaAs, and GaP," Appl. Phys. Lett. **8**, 111 (1966).
8. S. M. Sze, K. K. Ng, *Physics of Semiconductor Devices*, 3rd ed., Wiley (2007).
