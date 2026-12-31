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
