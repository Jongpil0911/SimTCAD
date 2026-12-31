# DTCO 흐름: 소자 TCAD에서 BSIM4·ngspice 회로까지

SimTCAD의 첫 번째 DTCO(Design-Technology Co-Optimization) 파이프라인은 2D 소자 시뮬레이션 결과를 컴팩트 모델로 뽑아 SPICE 회로 시뮬레이션까지 한 번에 연결해요.

1. **2D 소자 TCAD (`simtcad.dtco.tcad_extract`)**: 평면형 벌크 Si NMOS와 PMOS의 $I_D$–$V_G$(저/고 $V_D$), $I_D$–$V_D$ 출력 곡선, 그리고 1 MHz AC 게이트 C–V를 계산해요.
2. **BSIM4 컴팩트 모델 피팅 (`simtcad.dtco.bsim4`)**: ngspice에 내장된 BSIM4(`level=54`, 4.8.2) 모델 카드의 파라미터 9개를 `scipy.optimize.least_squares`로 2D TCAD 곡선에 맞춰요.
3. **CMOS 회로 검증 (`simtcad.dtco.circuits`)**: 맞춘 모델로 ngspice에서 CMOS 인버터(전압 전달 특성 VTC, 과도 지연)와 $N$단 링 오실레이터를 돌려요.

## 폭(Width) 환산 규칙

2D TCAD는 게이트 폭 1 cm당 전류(**A/cm**)와 정전용량(**F/cm**)을 내놓아요. 회로에서 실제 폭 $W$(미터)를 가진 트랜지스터로 바꿀 때는 아래처럼 명시적으로 환산해요.

- 전류: `Id [A] = Id_2D [A/cm] × (W [m] × 100)`
- 정전용량: `Cgg [F] = Cgg_2D [F/cm] × (W [m] × 100)`

피팅할 때는 ngspice에서 기준 폭($W = 10\,\mu\text{m}$)으로 계산한 뒤 다시 폭으로 나누어 2D TCAD 값과 바로 비교해요.

## 명령어 사용법

```bash
# 1. 기본 1 um CMOS 프리셋을 시뮬레이션하고 BSIM4 모델 피팅
simtcad dtco fit preset -o results/dtco

# 이미 추출한 데이터 폴더(dataset_nmos.json 등)에서 바로 피팅
simtcad dtco fit results/dtco -o results/dtco

# 2. 인버터 VTC·지연 및 N단 링 오실레이터 실행
simtcad dtco ring --stages 5 --models-dir results/dtco --vdd 1.8 --wn-um 2.0 --wp-um 4.0 --l-um 1.0 --cload-ff 10.0
```

(`simtcad dtco ...`도 똑같이 동작해요.)

## 1 µm 평면형 벌크 CMOS 검증 결과

### 소자 조건 (SimTCAD 2D)

- 게이트 길이 $L_g = 1.0\,\mu\text{m}$, 산화막 $t_{ox} = 15\text{ nm}$, 기판 도핑 $10^{17}\text{ cm}^{-3}$, 소스/드레인 도핑 $10^{19}\text{ cm}^{-3}$, Canali 이동도 + SRH 재결합, $T = 300\text{ K}$.
- 듀얼 폴리 게이트 적용: NMOS는 $V_{th} = +0.621\text{ V}$, PMOS는 $V_{th} = -0.628\text{ V}$, 두 소자 모두 문턱 아래 기울기(SS)는 $90.0\text{ mV/dec}$예요.

### BSIM4 피팅 정확도 — 내부 점검, 미검증

**내부 점검(미검증):** 아래 값은 BSIM4를 SimTCAD 자체 2D 곡선에 맞춘 결과예요. 두 모델 사이의 일관성만 나타내며, 맞춘 컴팩트 모델을 공개 문헌이나 측정값과 대조해 검증하지는 않았어요.

산화막 두께(`TOXE = 15 nm`)와 채널 도핑(`NDEP = 1e17 cm⁻³`)은 소자 구조에서 고정하고, 문턱전압·이동도·포화속도·기생저항·문턱 아래 기울기·DIBL·채널길이변조 파라미터 9개만 맞췄어요.

| 소자 | log(Id) RMS (전체) | log(Id) RMS (저/고 Vd) | 선형 Id RMS | Id–Vd RMS | 게이트 C–V RMS (별도 피팅 없음) |
|---|---|---|---|---|---|
| NMOS | 0.108 dec | 0.062 / 0.139 dec | 2.35e-3 A/cm (0.37%) | 0.41% | 4.39% |
| PMOS | 0.155 dec | 0.059 / 0.212 dec | 1.43e-3 A/cm (0.45%) | 0.50% | 4.48% |

I–V만 맞췄는데도 BSIM4의 기본 전하 모델(`CAPMOD=2`)만으로 1 MHz AC 게이트 C–V 곡선이 4.4~4.5% 오차 안에서 따라와요.

### 인버터와 링 오실레이터 해석식 대조

맞춘 BSIM4 모델을 `ngspice-44.2`에 넣고 $V_{DD} = 1.8\text{ V}$, $W_n = 2\,\mu\text{m}$, $W_p = 4\,\mu\text{m}$, $L = 1\,\mu\text{m}$, 단당 부하 용량 $10\text{ fF}$로 회로를 돌렸어요.

- **인버터 스위칭 문턱전압 ($V_M$):** 시뮬레이션 값은 **0.926 V**(최대 이득 67.2, 잡음 여유 NML 0.87 V / NMH 0.83 V)예요. 교과서(Rabaey, Sedra & Smith)의 장채널 제곱 법칙 식으로는 **0.876 V**(오차 +49.5 mV, $V_{DD}$ 대비 2.75%), 속도 포화 근사식으로는 **0.945 V**(오차 −19.0 mV, $V_{DD}$ 대비 1.06%)가 나와서, 실제 1 µm 소자의 스위칭 지점이 두 이론 경계 사이에 깔끔하게 들어와요.
- **링 오실레이터 발진 주파수:** 같은 부하 조건에서 잰 단일 인버터의 평균 전파 지연은 $t_{pd} = 436.9\text{ ps}$($t_{pHL} = 446.4\text{ ps}$, $t_{pLH} = 427.4\text{ ps}$)예요.
  - **5단 링 오실레이터:** 시뮬레이션 **228.34 MHz**(단당 지연 437.9 ps) vs 이론식 $1/(2\cdot 5\cdot t_{pd}) = 228.87\text{ MHz}$ (**오차 0.23%**).
  - **11단 링 오실레이터:** 시뮬레이션 **103.76 MHz**(단당 지연 438.1 ps) vs 이론식 $1/(2\cdot 11\cdot t_{pd}) = 104.03\text{ MHz}$ (**오차 0.26%**).

![CMOS 인버터 및 링 오실레이터 검증](../figures/dtco/cmos_inverter_ro.png)

## 현재 범위와 앞으로의 계획

- 지금은 실온(300 K), 기판 바이어스 $V_{BS} = 0$ 조건만 맞췄어요. 기판 바이어스 효과와 온도 변화 피팅은 다음 단계로 남겨 두었어요.
- ngspice 내장 BSIM4를 넘어서는 컴팩트 모델(**BSIM-CMG**, **ASM-HEMT** 등 OpenVAF 기반 Verilog-A 모델)은 향후 작업이며, CMC(Compact Model Coalition) 모델 코드는 사용자가 직접 라이선스에 따라 받아서 연결하는 방식으로 지원할 예정이에요.


## 기생 성분: 오버랩, 접합, 접촉 저항, 배선 RC

기존 카드는 TCAD 소스/드레인 접촉이 이상적이라 `RDSW`가 거의 0이고, `CGSO = CGDO = CGBO = 0`이며 접합 용량을 지정하지 않았어요. 이번에는 TCAD C–V와 해석적 접촉 모델로 이 성분들을 추출하고, 인버터와 링 오실레이터를 다시 돌렸어요.

```bash
simtcad dtco parasitics --models-dir results/dtco --overlap-um 0.10 --rho-c 1e-7
simtcad dtco ring --stages 5 --models-dir results/dtco --parasitics --wire-length-um 20
```

`--parasitics`는 기생 성분 카드를 읽고, S/D 연장 길이(`--sd-length-um`, 기본 0.5 µm)로 `AS/AD/PS/PD`를 넣으며, `--wire-length-um`가 0보다 크면 배선 π 모델을 넣어요.

### 오버랩·프린징 용량

기본 구조는 박스형 S/D 가장자리가 게이트 가장자리와 같아서 프린징만 있어요. 박스 S/D를 게이트 아래로 $L_{ov} = 0.10\,\mu\text{m}$ 늘려 오버랩을 만들었어요.

| 항목 | 값 | 기준 | 오차 |
|---|---|---|---|
| 평판 오버랩 $\varepsilon_{ox} L_{ov}/t_{ox}$ | 2302 fF/cm | 해석 | — |
| TCAD 증가분, $\|V_G\| = 3$ V | 2024 fF/cm | 평판 대비 | −12.1% |
| TCAD 증가분, $\|V_G\| = 2$ V | 2197 fF/cm | 평판 대비 | −4.6% |
| 오버랩 없는 프린징, $\|V_G\| = 3$ V | 634 fF/cm | BSIM4 외곽 프린징 730 fF/cm | −13.2% |
| 오버랩 없는 프린징, $\|V_G\| = 2$ V | 756 fF/cm | BSIM4 외곽 프린징 730 fF/cm | +3.6% |
| $\|V_G\| = 2$ V의 `CGSO = CGDO` | $2.223\times10^{-10}$ F/m | 평판 $2.302\times10^{-10}$ F/m | −3.4% |

`CGBO = 0`이에요. 2D 단면에는 폭 방향 가장자리 용량이 없기 때문이에요. `CGSL/CGDL`은 맞추지 않았어요. 축적이 약해지면서 $C_{gs}$가 $V_G = 0$ 쪽으로 계속 커지는데, 바이어스와 무관한 오버랩 항으로는 이를 표현하지 못해요.

### 접합 용량

$L_{sd} = 0.5, 1.0, 2.0\,\mu\text{m}$에서 S/D–바디 용량을 역바이어스로 훑고, $C(L_{sd}) = C_j L_{sd} + C_{jsw}$로 면적 성분과 측벽 성분을 분리했어요.

| 파라미터 | 추출값 | 해석 비교 |
|---|---|---|
| `CJ` | $9.272\times10^{-4}$ F/m² | $C_{j0} = \sqrt{q\varepsilon N/(2V_{bi})} = 9.288\times10^{-4}$ F/m² |
| $V_r = 0$의 TCAD 면적 용량 | $8.854\times10^{-8}$ F/cm² | 해석 $C_{j0}$ 대비 −4.68% |
| `PB` | 0.967 V | $V_{bi} = 0.952$ V |
| `MJ` | 0.494 | 급준 접합 0.5 |
| `CJSW` | $2.736\times10^{-10}$ F/m | 2D 게이트 쪽 측벽 |
| `PBSW` | 0.764 V | — |
| `MJSW` | 0.604 | — |

ngspice BSIM4는 `cjs/cjd`, `mjs/mjd`, `pbs/pbd`, `cjsws/cjswd`, `mjsws/mjswd`, `pbsws/pbswd`처럼 소스/드레인이 구분된 이름을 써요. 접미사 없는 이름은 무시돼요. 넷리스트에는 `AS = AD = W L_{sd}`, `PS = PD = W`를 넣어요. 기존 카드도 접합 용량이 완전히 0은 아니에요. 이 파라미터를 생략하면 ngspice BSIM4가 0이 아닌 기본 접합 용량을 써요.

### 접촉·직렬 저항

접촉은 전달선 모델로 계산했고 해석값으로 표시했어요.

```math
L_T = \sqrt{\rho_c/R_{sh}}, \qquad R_c = \frac{\sqrt{\rho_c R_{sh}}}{W}\coth\!\left(\frac{L_c}{L_T}\right)
```

실리사이드 비접촉저항 $\rho_c = 1\times10^{-7}\,\Omega\,\text{cm}^2$, 접촉 길이 0.30 µm를 썼어요.

| 소자 | $R_{sh}$ (Ω/sq) | $L_T$ (µm) | $R_c$ (Ω·µm) | $R_{ext}$ (Ω·µm) | 해석 `RDSW` (Ω·µm) |
|---|---|---|---|---|---|
| NMOS | 404.1 | 0.157 | 66.4 | 80.8 | 294.5 |
| PMOS | 575.7 | 0.132 | 77.5 | 115.1 | 385.3 |

기생 카드에는 이 해석 `RDSW`를 넣었어요. `RDSW`만 다시 맞춘 결과는 제약이 약해서 `results/unvalidated/dtco_parasitics/`에 두었어요.

### 배선 RC

각 단 뒤에 π 모델을 둬요. 기본값은 길이 20 µm, 0.10 Ω/µm, 0.20 fF/µm라서 $R_w = 2\,\Omega$, $C_w = 4$ fF예요. 0.2 fF/µm는 Rabaey, Chandrakasan, Nikolić, *Digital Integrated Circuits: A Design Perspective*, 2nd ed., 2003, 4장의 최소 피치 배선 경험값이에요. 0.10 Ω/µm는 약 $0.4\times0.5\,\mu\text{m}$ 국소 Cu 배선에 해당하고, 유효 비저항은 약 $2.0\times10^{-8}\,\Omega\,\text{m}$예요.

### 인버터와 링 오실레이터

| 경우 | $V_M$ (V) | $t_{pd}$ (ps) | 5단 RO (MHz) | $1/(2Nt_{pd})$ 대비 | 11단 RO (MHz) | $1/(2Nt_{pd})$ 대비 |
|---|---|---|---|---|---|---|
| 기생 성분 없음 | 0.9256 | 437.0 | 228.30 | 0.23% | 103.61 | 0.39% |
| 소자 기생 성분 | 0.9257 | 497.9 | 200.10 | 0.37% | 90.81 | 0.53% |
| 소자 + 20 µm 배선 | 0.9257 | 559.2 | 178.35 | 0.27% | 80.94 | 0.43% |

소자 기생 성분을 넣으면 5단 주파수가 12.3%, 11단이 12.4% 내려가요. 20 µm 배선까지 넣으면 기생 성분 없는 경우보다 21.9% 낮아져요. $V_M$은 거의 그대로예요.

Elmore 비교는 평균 소신호 부하 $C_{out} + C_{in} + C_{load}$(배선 용량 포함)를 사용했어요. 기생 성분 없는 경우 대비 용량비는 소자 기생 성분 1.101, 배선 포함 1.242이고, $t_{pd}$ 비는 1.139와 1.280이에요(용량비보다 약 3.4%, 3.0% 큼). 소자 기생 성분에서 배선 추가까지는 용량비 1.127, 지연비 1.123(−0.4%)이에요. 배선 직렬 저항은 2 Ω이라 인버터 온 저항(약 20 kΩ)에 비해 무시할 수 있고, 배선은 주로 추가 용량으로 작용해요.

![오버랩·접합 C-V](../figures/dtco/parasitics_cv.png)

![기생 성분 인버터와 링 오실레이터](../figures/dtco/parasitics_circuits.png)
