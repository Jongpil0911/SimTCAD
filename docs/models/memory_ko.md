# 비휘발성 메모리 셀 설계 및 문헌 검증

모듈: `src/simtcad/device/memory.py`  
구조 프리셋: `src/simtcad/design_presets.py` (`design_fg_nand_cell`, `design_sonos_cell`)  
자동 설계 최적화: `src/simtcad/ai/design_agent.py` (`fg_memory`, `sonos_memory`)  
검증 스크립트: `scripts/validate_memory.py`  
설계 예제: `examples/design_memory_cell.py`

공개 논문과 해석 이론만으로 구현하고 검증했습니다. 모든 기준값에는 `measured` / `simulated(tool+model)` / `analytic` 태그와 출처를 붙였으며, **문헌 또는 해석식과 일치하는 결과만** `results/memory/`에 공개합니다. 일치하지 않는 항목은 `--unvalidated` 옵션을 줄 때만 git 제외 폴더(`results/unvalidated/memory/`)에 저장합니다.

## 1. 지원하는 메모리 셀과 설계 흐름

1. **플로팅 게이트 NAND / NOR 셀 (`FloatingGateCell`, `preset_fg_nand_cell`, `preset_fg_nor_cell`):**
   - 게이트·드레인 용량 결합으로 터널 산화막 전압을 계산하고, FN 및 얇은 산화막 직접 터널링으로 쓰기·지우기 과도 응답, ISPP, 문턱전압 창($V_{th}$ window), 2차원 MOSFET 읽기 전류(`mosfet_readout`)를 구합니다.
   - NOR 플래시용 열전자 주입(CHE) 모델을 추가해 드레인 전압에 따라 스스로 포화하는 S자 쓰기 곡선을 재현합니다.
   - $V_g = 0$에서 저장 전하 자체 전계로 빠져나가는 터널링 손실을 적분해 10년 데이터 보존 특성을 계산합니다.
2. **전하 트랩 셀 — SONOS / TANOS / HKMG-SONOS (`SonosCell`, `preset_sonos_cell`, `preset_tanos_cell`):**
   - 터널 산화막 / 질화막 / 차단 산화막(및 선택적 고유전율 막) 적층에서 트랩 포획·포화, 정공 주입, 역터널링을 계산합니다.
   - **보존 특성:** 단일 에너지 준위가 아닌 **분포된 트랩 에너지**의 열방출과 터널 산화막·질화막 WKB 터널링 탈출을 함께 계산해 실제 소자에서 나타나는 $\ln(t)$ 전하 손실을 재현합니다(`DistributedTrapRetention`). 고온 가속 수명 외삽은 Arrhenius(`RetentionModel`)와 온도 의존 T-모델(`TModelRetention`, Yu 등 2026)을 모두 지원합니다.
3. **강유전체 FET — HfO$_2$ Preisach (`FeFETCell`, `preset_fefet_cell`):**
   - HfO$_2$ 강유전체 이력 곡선(Preisach 모델)과 계면 산화막을 직렬 결합해 $V_{th,L}$, $V_{th,H}$, 메모리 창(MW)을 계산합니다.
4. **자동 셀 설계 최적화 (`DesignAgent`):**
   - 목표 쓰기 시간(예: 1 ms)과 85 °C 10년 보존 조건을 동시에 만족하는 **터널 산화막 두께($t_{tun}$)와 프로그램 전압($V_{pgm}$)**을 가우시안 프로세스 베이지안 최적화로 찾고, 물리 검증이 끝난 TOML 덱을 생성합니다.

## 2. 문헌 검증 결과 (공개 항목)

| 항목 | SimTCAD 결과 | 문헌 / 해석 기준 | 출처 및 그림 | 태그 |
|---|---|---|---|---|
| FN 터널링 전류 | 해석식과 오차 0 | 표준 FN 식 (3.15 eV, 0.42 $m_0$; Lenzlinger & Snow 1969 원논문 대조 미확인) | 해석식 | `analytic` |
| FG 쓰기 곡선 (5–25 V) | RMS 0.008–0.22 V | Kolodny 등 1986, Fig. 4 | DOI `10.1109/T-ED.1986.22576` | `simulated(analytic+numeric)` |
| FG 닫힌 해 쓰기 / 지우기 | 최대 차 $4\times 10^{-7}$ / $3\times 10^{-7}$ V | Kolodny 식 (11)–(12) ($1/X_{tun}$ 보정) | DOI `10.1109/T-ED.1986.22576` | `analytic` |
| FG 측정 프로그램 기울기 | 1.36 V/dec | 1.48 V/dec (기울기만 비교) | Kolodny 1986, Fig. 6(a) 실선 | `measured` |
| FG ISPP | 0.500 V/pulse | 0.500 V/pulse (기울기 1) | 해석 기대값 | `analytic` |
| 2D MOSFET 읽기 | +5.588 V / −2.731 V | +5.588 V / −2.730 V | 등가 계면 전하 관계식 | `analytic` |
| 28 nm HKMG SONOS T-모델 ($T_0$) | 19.05, 17.38, 15.91, 14.62 K (−0.1% ~ +1.1%) | 19.07, 17.32, 15.79, 14.46 K (전하 손실 33–73%) | Yu 등, *Processes* 2026, Table 1·Fig. 3(b), DOI `10.3390/pr14040721` (OA) | `measured` |
| 28 nm HKMG SONOS 85 °C 수명 (−400 mV) | T-모델 13.8년 / Arrhenius 471.5년 ($E_a$ 1.281 eV) | T-모델 14.2년 / Arrhenius 402.7년 ($E_a$ 1.273 eV) | Yu 등 2026, Fig. 5 (OA) | `measured` |
| 28 nm HKMG SONOS 고온 베이킹 (200–275 °C) | 평균 RMS 4.69 mV (초기 750 mV 대비 0.6%) | 측정 $V_{SP}(t)$ 곡선 (명시적 3변수 트랩 대역 피팅: 1.13–1.77 eV, $\nu_{th}=10^{8.01}$ Hz) | Yu 등 2026, Fig. 3(a) (OA) | `measured` |
| HfO$_2$ FeFET 메모리 창 vs $t_{FE}$ | 0.895 / 1.790 / 2.685 V (5 / 10 / 15 nm) | 약 0.85 / 1.65 / 2.45 V (무보정 최대 차 9.6%); 이상식 $2 E_c t_{FE}$ = 1.0 / 2.0 / 3.0 V | Li 등, *Electronics* 2026, Fig. 7(b), DOI `10.3390/electronics15061274` (OA) | `simulated(Preisach-MVS)` + `analytic` |

### 검증 그림

![FN 해석식 비교](../figures/memory/fig1_fn_current.png)

*FN 전류와 Fowler–Nordheim 해석식의 비교. 최대 상대 오차는 0입니다.*

![플로팅 게이트 쓰기 과도 특성](../figures/memory/fig2_fg_write_kolodny_fig4.png)

*5–25 V에서 플로팅 게이트 쓰기 과도 특성(선)과 Kolodny 등 1986, Fig. 4(원)의 비교. RMS 오차는 0.008–0.22 V입니다.*

![플로팅 게이트 프로그램 기울기](../figures/memory/fig3_fg_program_measured_fig6a.png)

*Kolodny 등 1986, Fig. 6(a)의 측정 프로그램 곡선과 기울기만 비교한 결과: 1.36 V/dec 대 1.48 V/dec(상대 오차 8.1%). 절대 문턱 전압은 비교하지 않았습니다.*

![ISPP 문턱 전압](../figures/memory/fig4_fg_ispp.png)

*ISPP 문턱 전압 증가량과 해석적 예측값인 펄스당 0.500 V의 비교. 펄스 폭 0.1 ms와 1 ms에서 마지막 펄스의 오차는 최대 0.000014 V입니다.*

![SONOS 보존 특성](../figures/memory/fig5_sonos_retention_yu2026.png)

*Yu 등 2026과 SONOS 보존 특성 비교. 왼쪽: 측정 데이터에 맞춘 고온 베이킹 곡선으로 평균 RMS 오차는 4.69 mV입니다. 오른쪽: 85 °C T-모델 수명은 13.8년으로 문헌값 14.2년과 −3.2% 차이이며, Arrhenius 외삽값은 471.5년으로 문헌값 402.7년과 +17.1% 차이입니다.*

![FeFET 메모리 창](../figures/memory/fig6_fefet_preisach_li2026.png)

*FeFET Preisach 이력 곡선과 메모리 창을 Li 등 2026, Fig. 7(b) 및 이상적인 해석식과 비교한 결과. 보정 없이 계산한 Li 등 대비 최대 차이는 9.6%입니다.*

![2D MOSFET 읽기](../figures/memory/fig8_readout_mosfet.png)

*2D MOSFET 읽기 문턱 전압 이동과 계면 전하에 따른 문턱 전압의 해석식 비교. 최대 절대 오차는 1.63 mV입니다.*

## 3. 미검증 항목과 원인 (공개 출력 제외)

`--unvalidated` 옵션 시에만 `results/unvalidated/memory/`에 저장됩니다.

- **TAHOS (HfSiO$_x$) 전하 트랩 P/E 곡선 (Lin & Yang, *Materials* 2015, Fig. 4, OA):** 기본 Si$_3$N$_4$ FN 계수로 계산하면 +16 V 1초에서 +6.87 V(측정 +2.80 V), −15 V 1초에서 −0.14 V(측정 −2.20 V)로 차이가 큽니다. HfSiO$_x$ 트랩층의 낮은 포화 트랩 밀도와 다른 소거 장벽, 차단 산화막 누설이 아직 보정되지 않았기 때문입니다.
- **표준 SiO$_2$/Si$_3$N$_4$/SiO$_2$ SONOS 다중 $V_{pgm}$ P/E 곡선:** 코드는 구현되어 있으나, 전체 ONO 두께와 다중 전압 P/E 측정 곡선이 함께 공개된 오픈액세스 논문이 부족해 아래 유료 핵심 문헌 확보 후 검증할 예정입니다.
- **FG NOR CHE 정량 크기:** 스스로 포화하는 S자 곡선과 드레인 전압 가속 경향은 이론과 맞지만, 주입 효율($\eta_{CHE}$)과 핀치오프 길이($l_{pinch}$)는 공정별 측정 데이터 보정이 필요합니다.

## 4. 확보가 필요한 유료 핵심 문헌 (미다운로드)

- M. Lenzlinger & E. H. Snow, *J. Appl. Phys.* 40, 278 (1969), DOI `10.1063/1.1657043`
- A. Kolodny et al., *IEEE Trans. Electron Devices* 33, 835 (1986), DOI `10.1109/T-ED.1986.22576`
- S. Tam, P.-K. Ko, C. Hu, *IEEE Trans. Electron Devices* 31, 1116 (1984), DOI `10.1109/T-ED.1984.21674`
- M. H. White, D. A. Adams, J. Bu, *IEEE Circuits Devices Mag.* 16(4), 22 (2000), DOI `10.1109/101.857747`
- H. Bachhofer et al., *J. Appl. Phys.* 89, 2791 (2001), DOI `10.1063/1.1343892`
- Y. Wang & M. H. White, *Solid-State Electron.* 49, 97 (2005), DOI `10.1016/j.sse.2004.06.009`
- B. De Salvo et al., *IEEE Trans. Device Mater. Reliab.* 4(3), 377 (2004)

## 5. 향후 과제: DTCO 흐름을 통한 셀 배열 효과

현재 모듈은 **단일 셀** 수준의 구조, 쓰기·지우기·읽기·보존 특성, 셀 파라미터 최적화를 다룹니다. 셀 간 기생 용량 간섭, 3D NAND 질화막 내 수평 전하 확산, 비트라인·워드라인 지연, 센스 앰프 읽기 마진 같은 **어레이 수준 효과**는 향후 **SimTCAD DTCO 흐름**(소자 결과 → 컴팩트 모델 → ngspice/Xyce 회로 시뮬레이션)으로 확장할 예정입니다.
