# 태양전지 / LED 모델 (solar_led)

## 구성

| 모듈 | 내용 |
|---|---|
| `simtcad.device.optics` | Si(Green 2008), GaAs(Aspnes 1986) 복소 굴절률 n+ik와 흡수계수 α=4πk/λ, ASTM G173-03 AM1.5G 스펙트럼, Beer-Lambert 생성률 G(x) (후면 반사 옵션), 수직입사 1D 전달행렬법(TMM) |
| `simtcad.device.solver2d` | `optical_generation` (노드별 G [cm⁻³s⁻¹]) 및 `radiative_B` (B(np−ni²)) 속성 추가. 기본값 None이면 기존 동작과 동일 |
| `simtcad.device.solar` | 1D 적층 태양전지를 얇은 2D 스트립으로 기존 드리프트-확산 솔버에 매핑. 조명 IV 스윕, Jsc/Voc/FF/효율 추출, 파장별 EQE/IQE, 암포화전류 J0, 이상 다이오드 Voc, SQ 최대 Jsc |
| `simtcad.device.led` | 복사 재결합 B(np−ni²), ABC 모델 IQE와 droop, 방출 광출력, DD 순방향 LED 스윕 (미검증 예시) |

입력 데이터 그림 results/solar_led/fig1_optics_input.png 는 Si(M. A. Green, 2008, doi:10.1016/j.solmat.2008.06.009)와 GaAs(D. E. Aspnes et al., 1986, doi:10.1063/1.337426)의 실측 n, k, 그리고 ASTM G173-03 AM1.5G 스펙트럼을 보여 줍니다.

데이터 출처와 라이선스: 광학 상수는 refractiveindex.info 데이터베이스(CC0 1.0), AM1.5G는 ASTM G173-03(SMARTS v2.9.2)이며 pvlib-python(BSD-3-Clause) 배포본을 사용했습니다. 파일은 `src/simtcad/data/`에 있습니다.

## 물리

- 생성률: G(x) = ∫ Φ(λ)(1−R(λ)) α [e^(−αx) + R_rear e^(−αW) e^(−α(W−x))] dλ. R(λ)는 TMM으로 ARC 적층을 포함해 계산합니다.
- 재결합: 기존 SRH, Auger에 복사 재결합 B(np−ni²)를 선택적으로 더합니다. 광자 재활용(photon recycling)은 범위 밖입니다.
- 전류 부호: 발전기 규약(셀이 전력을 낼 때 J>0). 전면이 n+이면 애노드(전면) 전압의 극성을 자동으로 뒤집습니다.
- LED: IQE = ∫R_rad / ∫(R_SRH + R_Auger + R_rad), 방출 광출력 = η_ext·hν·∫R_rad dx. ABC 모델 IQE = Bn²/(An + Bn² + Cn³), 최대점은 n = √(A/C).

## 검증 결과 (`results/solar_led/summary.json`)

| 항목 | 계산값 | 기준값 | 태그 |
|---|---|---|---|
| AM1.5G 적분 조사량 | 1000.37 W/m² | 1000 W/m² | 표준 스펙트럼 |
| 1/4파장 단층 ARC 반사율 (ns=3.5, 4.0) | TMM과 해석식 차이 < 1e−31 | ((ns−n1²)/(ns+n1²))² = 0 | analytic |
| ABC IQE 최대점 | n = 5.744e17 cm⁻³, IQE 0.74271 | √(A/C) = 5.774e17, IQE 0.74272 | analytic |
| 조명 IV Voc | 0.5293 V | 이상 다이오드 VT·ln(Jsc/J0+1) = 0.5295 V | analytic |
| SQ 최대 Jsc (Eg 1.12 eV) | 43.8 mA/cm² | 모든 Eg 이상 광자 수집 | analytic |

ABC 모델 파라미터는 예시용(illustrative)이며 특정 소자에 맞춘 값이 아닙니다.
조명 IV 결과는 Voc만 공개합니다. 문헌과 대조하지 않은 기능의 코드는 미검증 상태로 남아 있으며, 계산 결과는 --unvalidated 옵션으로 results/solar_led_unvalidated/ 에만 저장됩니다.

![반사방지막 반사율 비교](figures/solar_led/fig2_tmm_arc.png)

*1/4파장 단층 반사방지막의 TMM 반사율과 해석식 비교. 차이는 1×10⁻³¹ 미만입니다.*

![태양전지 개방 전압 비교](figures/solar_led/fig3_voc.png)

*조명 시 개방 전압 0.5293 V와 이상 다이오드 해석값 0.5295 V의 비교. 차이는 −0.0002 V입니다.*

![LED ABC 내부 양자 효율 비교](figures/solar_led/fig5_abc_iqe_droop.png)

*예시용 ABC 모델 IQE의 수치 계산과 해석해 비교. 최대 IQE는 각각 0.74271과 0.74272로, 차이는 0.00001입니다.*

## 한계 / 남은 일

- 유한 표면 재결합 속도(패시베이션)와 국부 접촉 경계조건이 없습니다.
- 텍스처/광 포획(light trapping), 코히런트 박막 간섭을 고려한 생성률은 없습니다(TMM은 반사율 계산에만 사용).
- 텍스처와 표면 패시베이션을 갖춘 고효율 태양전지 구조는 향후 과제입니다.
- DD 순방향 LED 스윕은 문헌 기준이 없는 미검증(unvalidated) 예시입니다.
- 독립 1D Gummel 솔버 시도는 수렴하지 않아 폐기했고, 검증된 2D 솔버를 사용합니다.

## English summary

Solar-cell and LED capability: wavelength-dependent Beer-Lambert photogeneration (Si Green 2008, GaAs Aspnes 1986; ASTM G173-03 AM1.5G), normal-incidence TMM for ARC stacks, radiative recombination B added to the existing SRH/Auger models, illuminated IV sweep with Jsc/Voc/FF/efficiency, spectral EQE/IQE, and LED IQE / emitted power / ABC droop. Validation: TMM equals the analytic quarter-wave ARC reflectance; ABC peak equals sqrt(A/C); simulated Voc 0.5293 V vs ideal-diode 0.5295 V (analytic); AM1.5G integral 1000.37 W/m2 vs 1000 W/m2; SQ maximum Jsc for Si. ABC parameters are illustrative. The drift-diffusion LED sweep is an unvalidated example. Run: `python scripts/run_solar_led_benchmarks.py`; tests: `pytest tests/test_solar_led.py`.
