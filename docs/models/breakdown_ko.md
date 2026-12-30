# 충돌 이온화와 항복전압

[English](breakdown.md) | **한국어**

SimTCAD는 공개된 원 논문에 근거해 충돌 이온화(impact ionization)를 2차원 드리프트-확산(DD) 해석기에 결합한다. 항복전압은 전기장으로부터 이온화 적분을 계산하는 후처리 방식과, 생성항을 연속 방정식에 넣어 전류까지 자체 일관적으로 푸는 방식 두 가지로 구한다.

| 파일 | 역할 |
|---|---|
| `src/simtcad/device/impact.py` | 이온화 계수 모델과 계수표 |
| `src/simtcad/device/impact_solver.py` | 생성항과 해석적 야코비안을 2차원 Newton 해석기에 결합 |
| `src/simtcad/device/ionization_integral.py` | 격자선과 전기력선 위의 이온화 적분 |
| `src/simtcad/device/breakdown.py` | 전압 스윕, 직렬 저항, 급격한 접합의 해석적 계산 |
| `src/simtcad/device/breakdown_deck.py` | 항복 전용 덱 실행 |

단위는 구동력 `F`, 전계 `E`가 V/cm, 이온화 계수 `α`가 cm⁻¹, 온도 `T`가 K이다. 2차원 전류는 깊이 1 cm당 전류(A/cm)이다.

## 1. 생성률과 연속 방정식

충돌 이온화 한 번으로 전자-정공 쌍이 하나 생긴다. 국소 생성률은

```math
G_{ii}=s\,\frac{\alpha_n(F_n)\,|\mathbf J_n|+\alpha_p(F_p)\,|\mathbf J_p|}{q},\qquad s\in[0,1]
```

이고, `s`는 생성항의 크기를 조절하는 연속법 계수(`scale`, 기본값 1)이다. 정상상태 연속 방정식은

```math
\nabla\cdot\mathbf J_n=-q\,(G_{ii}-R),\qquad \nabla\cdot\mathbf J_p=+q\,(G_{ii}-R)
```

이며, `R`은 SRH 및 Auger 재결합이다. 전자와 정공이 같은 양만큼 생성되므로 전체 전하는 보존된다.

이산화에서는 반도체 간선 `e=(u,v)`의 Scharfetter–Gummel 전류 `I_{n,e}`, `I_{p,e}`로 계산한다. 현재 구현의 간선별 생성률 적분은 `(\alpha_n |I_{n,e}| + \alpha_p |I_{p,e}|)\,d_e\,s/q`이며 `d_e`는 간선 길이다. 이 값을 양 끝 노드에 절반씩 나누고, Dirichlet 옴 접촉 노드는 제외한다. 각 간선은 폭과 길이를 곱한 면적을 담당하고 간선 방향 전류 성분만 쓴다. 따라서 대각선 방향 전류에서는 벡터 크기 대신 축 방향 성분 절댓값의 합이 반영된다. Newton 야코비안에는 전류와 구동력에 대한 해석적 미분을 추가하지만, 이동도의 전계 의존성을 통한 미분은 포함하지 않는다.

vOdM의 정공 전환점과 구동력의 절댓값 때문에 계수와 생성률의 미분이 불연속인 점이 있다. 모든 모델에서 구동력이 1000 V/cm 이하이면 수치 안정성을 위해 `α=0`으로 둔다.

## 2. 이온화 계수 모델

### 2.1 Chynoweth 형태 [1]

```math
\alpha_{n,p}(F)=a_{n,p}\exp\left(-\frac{b_{n,p}}{F}\right)
```

고에너지 캐리어가 이온화 문턱 에너지를 얻을 확률을 지수 함수로 나타낸 경험식이다. `1/a`는 고전계에서의 이온화 간 평균 거리에, `b`는 문턱 에너지를 캐리어 평균자유행로로 나눈 특성 전계에 대응한다. SimTCAD의 `chynoweth` 모델은 아래 vOdM의 300 K 계수를 그대로 쓰고 온도 보정을 하지 않는다. Chynoweth 1958 원 논문의 별도 계수값을 쓰지는 않는다.

### 2.2 van Overstraeten–de Man (1970) [2]

구간별 Chynoweth 식에 포논 온도 계수를 적용한다.

```math
\alpha(F,T)=\gamma(T)\,a(F)\,\exp\left(-\frac{\gamma(T)\,b(F)}{F}\right),
\qquad
\gamma(T)=\frac{\tanh\!\left(\hbar\omega_{op}/2k_BT_0\right)}{\tanh\!\left(\hbar\omega_{op}/2k_BT\right)}
```

`ℏω_op = 0.063 eV`, `T₀ = 300 K`이다. 온도가 오르면 광학 포논 점유수가 늘어 캐리어의 평균자유행로가 줄고 `γ > 1`이 되므로 고전계 영역에서 이온화 계수가 감소한다 [4]. 정공은 전환 전계 `E₀ = 4×10⁵ V/cm`에서 저전계 계수(`F < E₀`)와 고전계 계수(`F ≥ E₀`)를 바꾼다. 전환점에서 두 정공 계수의 차이는 2% 이내이지만 기울기는 불연속이다. 전환은 `γF`가 아니라 `F` 자체로 판정한다.

| 캐리어 | 적용 구동력 (V/cm) | 원 논문의 측정 범위 (V/cm) | a (cm⁻¹) | b (V/cm) |
|---|---|---|---|---|
| Si 전자 | 전체 | 1.75×10⁵ – 6×10⁵ | 7.03×10⁵ | 1.231×10⁶ |
| Si 정공 | F < 4×10⁵ | 1.75×10⁵ – 4×10⁵ | 1.582×10⁶ | 2.036×10⁶ |
| Si 정공 | F ≥ 4×10⁵ | 4×10⁵ – 6×10⁵ | 6.71×10⁵ | 1.693×10⁶ |

측정 범위를 벗어나면 가장 가까운 구간의 식을 그대로 외삽한다.

### 2.3 Okuto–Crowell (1975) [3]

구현된 일반형은

```math
\alpha(F,T)=a\,[1+c(T-T_0)]\,F^{\gamma}\exp\left\{-\left[\frac{b\,[1+d(T-T_0)]}{F}\right]^{\delta}\right\},\qquad T_0=300\ \text{K}
```

이다. Si 기본값은 전자와 정공 모두 `γ = 1`, `δ = 2`이다. 온도가 높아지면 `b`의 증가가 `a`의 증가보다 크게 작용하여 항복 부근의 이온화율이 감소한다.

| 캐리어 | a (V⁻¹) | b (V/cm) | c (K⁻¹) | d (K⁻¹) | γ | δ |
|---|---|---|---|---|---|---|
| Si 전자 | 0.426 | 4.81×10⁵ | 3.05×10⁻⁴ | 6.86×10⁻⁴ | 1 | 2 |
| Si 정공 | 0.243 | 6.53×10⁵ | 5.35×10⁻⁴ | 5.67×10⁻⁴ | 1 | 2 |

이 값은 공개 문헌의 재수록 표(J. Phys. Conf. Ser. 1391, 012017 (2019), Table 1)를 통해 확인한 것이다. 해당 표에는 `c_n`이 3.05×10⁻⁵로 인쇄되어 있으나 오기로 보고 SimTCAD는 3.05×10⁻⁴를 쓴다. 300 K 검증에는 이 온도 계수가 영향을 주지 않는다.

### 2.4 GaN: Cao 외 (2021) [5]

GaN 기본 모델이다. 원 논문의 식 (3), (6)에 해당하는 Chynoweth 형태의 계수를 쓴다.

```math
\alpha(F,T)=a\,[1+c_T(T-T_0)]\,\exp\left\{-\frac{b\,[1+d_T(T-T_0)]}{F}\right\},\qquad T_0=298\ \text{K}
```

| 캐리어 | a (cm⁻¹) | b (V/cm) | c_T (K⁻¹) | d_T (K⁻¹) |
|---|---|---|---|---|
| GaN 전자 | 2.77×10⁸ | 3.20×10⁷ | 3.09×10⁻³ | 5.03×10⁻⁴ |
| GaN 정공 | 8.53×10⁶ | 1.48×10⁷ | 3.23×10⁻³ | 7.02×10⁻⁴ |

Si와 달리 GaN에서는 정공의 지수 계수가 더 작아 정공 이온화가 상대적으로 크다.

### 2.5 GaN: Ji 외 (2019) [6]

GaN 동종접합에서 측정한 상온 계수이며 온도 의존성은 없다.

| 캐리어 | a (cm⁻¹) | b (V/cm) |
|---|---|---|
| GaN 전자 | 2.11×10⁹ | 3.689×10⁷ |
| GaN 정공 | 4.39×10⁶ | 1.80×10⁷ |

`material`이 `GaN`이면 `name="ji"`일 때 Ji 2019를, 그 밖의 이름에서는 Cao 2021을 선택한다. AlGaN 또는 AlN으로 지정해도 현재는 GaN 계수를 그대로 쓴다. 각 계수는 `ImpactIonizationModel`의 `electron`, `hole`에 직접 넣어 바꿀 수 있다.

## 3. 구동력 선택

| 덱 값 | 전자 구동력 | 정공 구동력 |
|---|---|---|
| `grad_quasi_fermi` (기본값) | `\|∇φ_n\|` | `\|∇φ_p\|` |
| `electric_field` | `\|E_{n,∥}\|` | `\|E_{p,∥}\|` |

Boltzmann 통계에서 `J_n = -q μ_n n ∇φ_n`, `J_p = -q μ_p p ∇φ_p`이다. 준페르미 기울기는 캐리어의 이동 선속과 직접 연결되므로, 확산과 드리프트가 상쇄되는 열평형에서는 전기장이 커도 구동력이 0이 된다. 격자 간선에서는 다음처럼 계산한다.

```math
F_n=\frac{1}{d}\left|\Delta\psi+\Delta V_n-V_T\ln\frac{n_v}{n_u}\right|,\qquad
F_p=\frac{1}{d}\left|\Delta\psi+\Delta V_p+V_T\ln\frac{p_v}{p_u}\right|
```

`ΔV_n`, `ΔV_p`는 이종접합의 밴드 경계 변화에 해당한다. `electric_field`는 같은 식에서 로그항을 뺀 `|Δψ+Δ V_{n,p}|/d`이다. 두 경우 모두 간선에 평행한 성분을 쓴다.

MOS 표면에서는 게이트 방향으로 강한 수직 전계가 있어도 캐리어가 표면을 따라 흐르며 수직 방향으로는 거의 평형이다. 따라서 전체 전기장 크기를 쓰면 게이트 가장자리의 이온화를 과대평가한다. 역방향으로 바이어스된 다이오드의 공핍층에서는 두 구동력이 비슷하다. 캐리어 농도가 극히 작은 소수 캐리어 영역에서는 수치적 농도 오차가 로그항을 통해 `grad_quasi_fermi`에 영향을 줄 수 있다.

이온화 적분 후처리의 일반 함수(`ionization_integral_solver`, `ionization_integrals`)는 구동력 설정과 관계없이 정전기장 크기를 쓴다. MOSFET 검증 스크립트만 표면선을 따라 두 구동력의 적분을 따로 계산한다.

## 4. 이온화 적분 판정

전자가 `x=0`에서, 정공이 `x=W`에서 들어온다고 하면 전자와 정공의 이온화 적분은 다음과 같다 [7].

```math
I_n=\int_0^W \alpha_n(x)\exp\left[-\int_0^x(\alpha_n-\alpha_p)\,dx'\right]dx,
```

```math
I_p=\int_0^W \alpha_p(x)\exp\left[-\int_x^W(\alpha_p-\alpha_n)\,dx'\right]dx.
```

정상상태 전류 관계에서 유도하면 `1-I_p = (1-I_n)\exp[\int_0^W(\alpha_n-\alpha_p)dx]`이므로, 두 적분은 동시에 1이 된다. `α_n=α_p=α`이면 `I=\int α\,dx`로 환원된다. 판정과 증배율은

```math
I=\max(I_n,|I_p|)=1\quad(\text{항복}),\qquad M_n=\frac{1}{1-I_n}\quad(I_n<1)
```

이다. 누적 적분과 바깥 적분은 사다리꼴 공식을 쓰고, 지수는 ±700에서 제한한다. 수치 오차 때문에 두 값이 약간 다를 수 있다.

2차원에서는 축에 평행한 격자선을 쓰거나, 전계가 큰 노드(기본 9개)에서 양방향으로 전기력선을 2차 Runge–Kutta법으로 추적해 최댓값을 구한다. 격자선과 전기력선 적분은 절연체 구간을 자동으로 제거하지 않으므로 경로가 반도체를 벗어나지 않는지 확인해야 한다.

`ionization_integral_bv`는 충돌 이온화 피드백 없이 전압을 올리며 `I(V)`를 계산하고, 1을 넘는 두 점 사이를 선형 보간한다. 수렴하지 않은 바이어스에서는 가짜 전계가 생길 수 있으므로 예외를 발생시킨다.

급격한 p⁺/n 접합의 공핍 근사에서는

```math
E_m=\sqrt{\frac{2qN_{eff}(V+V_{bi})}{\varepsilon}},\qquad
W=\frac{2(V+V_{bi})}{E_m},\qquad
E(x)=E_m\left(1-\frac{x}{W}\right)
```

인 삼각형 전계에 대해 `I(V)=1`을 Brent법으로 푼다. `N_{eff}=N_DN_A/(N_D+N_A)`이고, 한쪽 접합이면 `N_{eff}=N_D`이다. 이 계산은 소자 메시에 의존하지 않아 계수 모델의 차이와 이산화 오차를 구분하는 데 쓴다.

증배율은 Miller의 경험식 `M=1/[1-(V/BV)^n]`에도 맞출 수 있다(`miller_fit`).

## 5. 항복 스윕

### 5.1 전압 스윕과 전류 제한 (`method="voltage"`)

지정한 단자의 전압을 `start`에서 `stop`까지 적응적으로 바꾼다. 수렴하지 않으면 이전 상태로 되돌리고 스텝을 절반으로 줄인다. Newton 반복이 8회 이하이면 스텝을 1.5배로 늘리고(최대 스텝 제한), 30회를 넘으면 절반으로 줄인다. 항복전압 추출 기준은 다음 순서다.

1. `|I|`가 `compliance` 이상이 되면 정지한다. 직전 점과 현재 점 사이에서 `ln|I|`를 전압에 대해 선형 보간한다.
2. 전류 제한 전에 스윕이 멈추고, 마지막 전류가 누설 전류 중앙값의 100배 이상이면 마지막 수렴 전압을 보고한다.
3. 그 밖에 전류가 누설 전류의 10⁴배에 도달했으면 그 전압을, 아니면 마지막 수렴 전압을 보고한다.

전류 제한 기준의 BV는 설정한 `compliance`에 의존한다. 두 번째와 세 번째 기준은 보조 추정이므로 출력의 `bv_criterion`과 `stopped_by`를 함께 확인해야 한다. 덱의 기본 전류 제한은 10⁻⁴ A/cm이고, `compliance="none"`으로 끌 수 있다.

### 5.2 직렬 저항 (`method="resistor"`)

외부 직렬 저항 `R`을 연결한 부하선을 따른다.

```math
V_a=V+\operatorname{sgn}(V_{a,stop})\,R\,|I(V)|
```

각 외부 전압 `V_a`에서 단자 전압 `V`를 할선법으로 최대 40회 반복해 찾는다. 2차원에서 `R`의 단위는 Ω·cm이다. 전류가 급증해도 전압 강하가 저항에 걸리므로 수직에 가까운 항복 무릎을 지나 계산할 수 있다. 소자, 해석기, 저항을 하나의 연립식으로 푸는 방식이 아니라 바깥 반복이어서, 저항이 크거나 전류가 급격히 변하면 반복이 실패할 수 있다.

### 5.3 항복 이후 곡선

`method="curve"`는 무릎 이후 전압을 증가시키며 높은 전류의 해를 찾는다. `arclength_sweep`은 이렇게 얻은 점을 `s=\int\sqrt{dV^2+d(\log_{10}|I|)^2}`로 다시 매개화해 등간격으로 보간할 뿐이며, 뉴턴 방정식에 호장 제약을 결합한 진정한 호장 연속법이 아니다. 전류를 정하고 전압을 찾는 `current_boundary_sweep`도 전류가 전압에 대해 단조 증가한다는 가정을 쓴다.

## 6. 실행 방법

```bash
python -m simtcad.device.breakdown_deck decks/pn_bv_abrupt.otd -o results
python -m simtcad.device.breakdown_deck decks/mosfet_bv.otd -o results
```

```text
Models {
    T = 300.0
    avalanche_model = "van_overstraeten"          # van_overstraeten | okuto_crowell | chynoweth | none
    avalanche_material = "Si"                     # Si | GaN
    avalanche_driving_force = "grad_quasi_fermi"  # grad_quasi_fermi | electric_field
}
Sequence {
    Equilibrium { Poisson }
    Breakdown(terminal="drain", start=0.0, stop=60.0, compliance=1.0e-4, method="voltage") {
        Coupled { Poisson Electron Hole }
    }
}
```

`method`는 `voltage`, `resistor`(추가로 `resistance=...`), `ionization_integral`, `curve` 중 하나다. 전압 방향은 물리 구조에 맞게 지정한다. 예를 들어 왼쪽이 애노드인 p⁺/n 다이오드는 애노드에 음의 전압을 준다.

GaN 급격한 접합은 Python에서 계산한다.

```python
from simtcad.device.breakdown import gan_abrupt_bv
print(gan_abrupt_bv(Nd=1e16, T=298.0, model="cao"))
print(gan_abrupt_bv(Nd=1e16, model="ji"))
```

검증 재현:

```bash
python scripts/validate_breakdown.py --only abrupt
python scripts/validate_gan_breakdown.py
python scripts/validate_mosfet_breakdown.py
python -m pytest -q tests/test_breakdown.py
```

메인 실행기(simtcad.flow.run_deck_file)도 위의 Breakdown 단계를 처리한다. GaN HEMT 구조도 메인 실행기로 항복 스윕을 요청할 수 있으며, 재료를 생략하면 Cao 2021 계수를 자동 선택한다. TOML 덱에서는 [solve]의 mode = "breakdown"으로 지정한다.

triage는 Avalanche 또는 ComputeIonizationIntegrals가 있는 2D Si MOSFET과 pn 다이오드를 이 항복 해석으로 보낸다. MOSFET은 전류 제한 10⁻⁴ A/cm, 다이오드는 10⁻⁵ A/cm를 쓴다. 3D, 과도/AC 해석, GaN의 결합 충돌 이온화는 triage에서 자동 변환하지 않는다.

## 7. 검증 결과

### 7.1 Si 급격한 p⁺/n 접합 (300 K)

Si 급격한 접합의 항복전압은 기본 문헌 계수를 쓸 때 도핑 범위의 상당 부분에서 Sze–Gibbons 경험식과 크게 벗어나므로 **미검증(unvalidated)** 상태이며, 값을 여기에 싣지 않는다.

### 7.2 GaN 비관통 급격한 접합

한쪽 접합, `ε_r=8.9`, `V_bi=3.2 V`의 삼각형 전계로 이온화 적분을 계산했다. 기준 온도는 298 K이고 Cao 2021의 식 (9)와 비교한다.

```math
BV_{Cao}(298\ \text{K})=1.477\times10^{15}\,N_D^{-0.746}\ \text{V}
```

| N_D (cm⁻³) | Cao 적분 (V) | 최대 전계 (MV/cm) | Cao 식 (9) (V) | Cao 오차 | Ji 적분 (V) | Ji 오차 | Cao 398 K (V) | 온도 계수 (%/K) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1e15 | 10274.6 | 2.044 | 9536.3 | +7.7% | 14188.3 | +48.8% | 10907.3 | 0.0616 |
| 2e15 | 5877.9 | 2.187 | 5686.1 | +3.4% | 7982.0 | +40.4% | 6217.6 | 0.0578 |
| 3e15 | 4250.8 | 2.278 | 4201.9 | +1.2% | 5710.1 | +35.9% | 4486.7 | 0.0555 |
| 5e15 | 2833.8 | 2.402 | 2870.4 | -1.3% | 3750.4 | +30.7% | 2982.6 | 0.0525 |
| 1e16 | 1643.1 | 2.587 | 1711.5 | -4.0% | 2126.6 | +24.3% | 1722.3 | 0.0482 |
| 2e16 | 958.4 | 2.796 | 1020.5 | -6.1% | 1210.3 | +18.6% | 1000.3 | 0.0437 |
| 3e16 | 701.2 | 2.931 | 754.1 | -7.0% | 871.9 | +15.6% | 730.0 | 0.0410 |
| 5e16 | 474.4 | 3.116 | 515.2 | -7.9% | 577.8 | +12.2% | 492.2 | 0.0375 |
| 1e17 | 280.6 | 3.397 | 307.2 | -8.7% | 331.7 | +8.0% | 289.7 | 0.0325 |

온도 계수는 `[BV(398 K)/BV(298 K)-1]/100 K`이다. 모든 도핑에서 양의 온도 계수가 나타나며, 이는 애벌런치 항복의 특징이다. Cao 계수의 적분값은 1×10¹⁵–1×10¹⁷ cm⁻³에서 식 (9)와 −8.7%에서 +7.7% 이내로 일치한다. Ji 계수는 같은 Cao 식보다 8.0–48.8% 높은데, 두 논문에서 측정한 계수가 서로 다르기 때문이다. 저농도 영역의 10 kV 수준 값은 이상적인 무한 평면 접합의 계산이며, 이를 얻으려면 현실적으로 두꺼운 드리프트층이 필요하다.

![GaN 항복전압과 도핑](../figures/breakdown/gan_bv_vs_doping.png)

### 7.3 MOSFET 오프 상태 드레인 항복

MOSFET 드레인 항복은 실험이나 공개 기준과 대조하지 않았으므로 **미검증(unvalidated)** 상태이다.

## 8. 한계

- **Sze–Gibbons 식 자체가 경험식이다.** 여러 반도체의 급격한 접합 데이터를 하나의 거듭제곱으로 맞춘 것이므로 정확한 정답이 아니다. 아래 편차는 이 경험식과의 차이이며 측정 오차와 같은 의미가 아니다.
- Si 급격한 접합 항복은 Sze–Gibbons 경험식과 대조한 검증이 아직 없습니다(**미검증, unvalidated**). 정밀한 예측에는 관심 있는 도핑 범위의 데이터로 보정해야 합니다.
- 약 1×10¹⁷ cm⁻³ 이상의 고도핑 접합에서는 공핍층이 얇아져 밴드 간 터널링(Zener 항복)이 지배적일 수 있다. 밴드 간 터널링과 트랩 보조 터널링은 선택적으로 켤 수 있다([tunneling.md](tunneling.md)). 이를 끄면 이 영역의 항복전압은 실제보다 높게 계산될 수 있으며, 켜도 고도핑 영역에서는 계수 보정이 필요하다. 터널링이 지배하면 항복전압의 온도 계수도 음수가 된다.
- GaN Cao 적분은 1×10¹⁵–1×10¹⁷ cm⁻³에서 Cao 식 (9)와 −9…+8% 차이가 난다. GaN 계수는 문헌마다 차이가 크고(Ji 2019와 비교), GaN 검증은 공핍 근사의 평행 평면 접합에 한정된다. AlGaN/AlN 고유 계수와 SiC 계수는 없다.
- 진정한 호장(arc-length) 연속법은 없고, 스냅백(snapback)은 검증된 기능으로 지원하지 않는다. 직렬 저항과 전류 제어 방식도 수렴이 보장되지 않는다.
- 국소 전계 모델이므로 캐리어가 에너지를 얻는 거리(데드 스페이스)와 비국소 수송을 무시한다. 짧은 채널이나 급격한 전계 변화에서는 생성률이 과대평가될 수 있다 [9].
- 온도는 소자 전체에서 균일한 입력값이다. 자기발열과 결합하지 않으며, 절연막 파괴, 곡면 접합 종단 구조의 전용 모델은 없다. 결합 DD 충돌 이온화는 2차원 정상상태 해석기 기준이며 3차원, 과도 해석, Rust 엔진에는 별도 결합되어 있지 않다.
- 생성항은 실행 중에 `solver2d` 모듈이 참조하는 NumPy/SciPy 함수를 감싸 삽입한다. 따라서 해석기 구현이 바뀌면 결합이 깨질 수 있다. 생성항 계산 중 예외가 나면 `_impact_error`에 기록된다.
- `gan_abrupt_bv`를 포함한 공핍 근사와 수치 해석 모두 실험 데이터로 보정하지 않은 기본 계수를 쓴다.

## 9. 참고문헌

1. A. G. Chynoweth, "Ionization Rates for Electrons and Holes in Silicon," Phys. Rev. **109**, 1537–1540 (1958). [doi:10.1103/physrev.109.1537](https://doi.org/10.1103/physrev.109.1537)
2. R. Van Overstraeten and H. De Man, "Measurement of the ionization rates in diffused silicon p-n junctions," Solid-State Electron. **13**, 583–608 (1970). [doi:10.1016/0038-1101(70)90139-5](https://doi.org/10.1016/0038-1101(70)90139-5)
3. Y. Okuto and C. R. Crowell, "Threshold energy effect on avalanche breakdown voltage in semiconductor junctions," Solid-State Electron. **18**, 161–168 (1975). [doi:10.1016/0038-1101(75)90099-4](https://doi.org/10.1016/0038-1101(75)90099-4)
4. C. R. Crowell and S. M. Sze, "Temperature dependence of avalanche multiplication in semiconductors," Appl. Phys. Lett. **9**, 242–244 (1966). [doi:10.1063/1.1754731](https://doi.org/10.1063/1.1754731)
5. L. Cao et al., "Temperature Dependence of Electron and Hole Impact Ionization Coefficients in GaN," IEEE Trans. Electron Devices **68**, 1228–1234 (2021). [doi:10.1109/TED.2021.3054355](https://doi.org/10.1109/TED.2021.3054355)
6. D. Ji, B. Ercan and S. Chowdhury, "Experimental determination of impact ionization coefficients of electrons and holes in gallium nitride using homojunction structures," Appl. Phys. Lett. **115**, 073503 (2019). [doi:10.1063/1.5099245](https://doi.org/10.1063/1.5099245)
7. S. M. Sze and K. K. Ng, *Physics of Semiconductor Devices*, 3rd ed., Wiley (2007), ch. 2. [doi:10.1002/0470068329](https://doi.org/10.1002/0470068329)
8. S. M. Sze and G. Gibbons, "Avalanche breakdown voltages of abrupt and linearly graded p-n junctions in Ge, Si, GaAs, and GaP," Appl. Phys. Lett. **8**, 111–113 (1966).
9. G. Hong, J. Fossum, "Implementation of nonlocal model for impact-ionization current in bipolar circuit simulation and application to SiGe HBT design optimization", IEEE Transactions on Electron Devices 42, 1166-1173 (1995). [doi:10.1109/16.387252](https://doi.org/10.1109/16.387252)

## GaN 소자와의 결합

`breakdown_sweep`, `resistor_sweep`, `ionization_integral_bv` 등의 Python API는 기본값 `material="auto"`에서 소자의 영역을 확인한다. GaN, AlGaN, AlN 영역이 있으면 Cao 2021 계수를 사용하고, 그 밖에는 Si 계수를 사용한다. Ji 2019 계수를 쓰려면 모델 이름을 `ji`로 지정한다. AlGaN과 AlN에도 GaN 계수를 근사 적용한다.

결합된 GaN HEMT 충돌 이온화 해석은 아직 안정적이지 않다. 공핍형 HEMT에서 수렴한 DC 해에 낮은 바이어스로 준페르미 구동력을 적용한 경우에만 수렴을 확인했고, 평형 상태에서 바로 시작하거나 드레인 전압을 높이면 수렴에 실패할 수 있다. `electric_field` 구동력은 이종접합의 밴드 오프셋을 간선 전계에 포함하므로 GaN HEMT에 적합하지 않다. 이 때문에 GaN 항복 검증은 이온화 적분 결과로 한정한다. Rust 엔진에서 충돌 이온화를 켜면 생성항을 무시하지 않고 오류를 낸다.
