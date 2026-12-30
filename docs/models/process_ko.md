# SimTCAD 공정 시뮬레이션 모듈 (`simtcad.fab`)

[English](process.md) | **한국어**

SimTCAD 공정 시뮬레이션 모듈은 상용 TCAD 공정 시뮬레이터(commercial TCAD process deck 등) 라이선스 없이도 1D/2D 실리콘 반도체 공정을 물리 모델 기반으로 계산하고, 최종 도핑·산화막 구조를 SimTCAD 2D 소자 시뮬레이터(`DeviceSolver2D`)로 직접 연결하기 위한 Apache-2.0 클린룸 구현입니다.

---

## 1. 구현된 물리 모델 및 지배 방정식

### 1.1 이온 주입 (Ion Implantation — `simtcad.fab.implant`)

#### (1) Gaussian 및 Pearson Type IV 수직 프로파일
- **Gaussian 모델**:
  ```math
  C(z) = \frac{Q}{sqrt{2pi},Delta R_p}exp!left[-\frac{(z - R_p)^2}{2Delta R_p^2}
  ight]
  ```
- **Pearson Type IV 모델** (Hofker 1975; Selberherr 1984 Eq. 2.2-15):
  비대칭도(skewness, $gamma_1$)와 첨도(kurtosis, $\beta_2$)를 반영하여 다음 미분방정식의 해석적 로그 밀도를 수치 정규화하여 도즈 $Q = int C(z),dz$를 보존합니다.
  ```math
  \frac{dh}{du} = \frac{(u - a),h}{b_0 + b_1 u + b_2 u^2}, qquad u = z - R_p
  ```
  ```math
  A = 10\beta_2 - 12gamma_1^2 - 18, quad a = b_1 = -\frac{gamma_1 sigma (\beta_2 + 3)}{A}, quad b_2 = -\frac{2\beta_2 - 3gamma_1^2 - 6}{A}, quad b_0 = -\frac{sigma^2 (4\beta_2 - 3gamma_1^2)}{A}
  ```
  Pearson IV 존재 영역($0 < kappa < 1$)은 $\beta_2 > \frac{39gamma_1^2 + 48 + 6(gamma_1^2+4)^{3/2}}{32}$ 조건으로 보증합니다.

#### (2) 지원 불순물 모멘트 테이블 (5–200 keV, Si)
- **Boron (B)**, **Phosphorus (P)**, **Arsenic (As)**, **$\text{BF}_2^+$** (표면 해리 후 B가 $11/49,E$ 에너지를 수령)에 대해 $R_p, Delta R_p, gamma_1, \beta_2, Delta R_perp$ 테이블을 제공합니다.
- 길이량($R_p, Delta R_p, Delta R_perp$)은 log-log 보간, 무차원 모멘트($gamma_1, \beta_2$)는 $ln E$ 선형 보간을 사용합니다.
- **참고문헌**: Gibbons, Johnson & Mylroie (1975); Hofker (1975); Selberherr (1984); Ashworth, Oven & Page (1990); Plummer, Deal & Griffin (2000) Ch. 8.

#### (3) Tilt 각도, Screen Oxide Stopping, 2D 마스크 측면 Straggle
- **Tilt 각도 $\theta$**:
  ```math
  R_{p,mathrm{eff}} = R_p cos\theta, qquad Delta R_{p,mathrm{eff}} = sqrt{(Delta R_p cos\theta)^2 + (Delta R_perp sin\theta)^2}
  ```
- **Screen Oxide Stopping**: 산화막 두께 $t_{mathrm{ox}}$에 대해 등가 실리콘 두께 $z_{mathrm{ox,eff}} = t_{mathrm{ox}} cdot (R_p^{mathrm{Si}} / R_p^{mathrm{SiO}_2})$만큼 프로파일을 이동시켜 산화막 내 정지 이온을 반영합니다 (B/BF2: 1.07, P: 1.15, As: 1.12).
- **2D 마스크 측면 Straggle** (Furukawa, Matsumura & Ishiwara 1972):
  개구부 $[x_L, x_R]$에 대해
  ```math
  C(x,z) = C_{mathrm{1D}}(z)cdot\frac{1}{2}left[operatorname{erf}!left(\frac{x - x_L}{sqrt{2}Delta R_perp}
  ight) - operatorname{erf}!left(\frac{x - x_R}{sqrt{2}Delta R_perp}
  ight)
  ight]
  ```

---

### 1.2 확산 및 열처리 (Diffusion / Anneal — `simtcad.fab.diffusion`)

#### (1) 지배 방정식 및 음함수 시간 적분
```math
\frac{partial C}{partial t} =
abla cdot \big(D(C, T),
abla C\big)
```
- **1D**: 유한체적(FVM) 이산화 + **Crank–Nicolson ($\theta=0.5$)** 또는 **BDF1 ($\theta=1.0$)**, `scipy.linalg.solve_banded` 삼중대각 직접 해법 ($O(N)$).
- **2D**: 구조화 직사각 격자 FVM + 희소 행렬 음함수 해법 (`scipy.sparse.linalg.spsolve`).

#### (2) Fair의 Vacancy-Charge-State 확산 계수 모델 (Fair 1981; Plummer 2000 Table 7.1)
공정 온도에서의 진성 캐리어 농도 (Morin & Maita 1954):
```math
n_i(T) = 3.87 \times 10^{16},T^{3/2}exp!left(-\frac{0.605,mathrm{eV}}{k_B T}
ight);[mathrm{cm}^{-3}]
```
국소 전하 중성 조건 $n = \frac{1}{2}left[(N_D - N_A) + sqrt{(N_D - N_A)^2 + 4n_i^2}
ight]$, $p = n_i^2 / n$과 내장 전기장 증강 인자 $h = 1 + \frac{|C|}{sqrt{C^2 + 4n_i^2}}$을 포함합니다.

| 불순물 | 모델 식 | $D_0$ ($mathrm{cm}^2/mathrm{s}$) | $E_a$ (eV) |
|---|---|---|---|
| **Boron** | $D_B^0 + D_B^+(p/n_i)$ | $D^0: 0.037$, $D^+: 0.72$ | $3.46$, $3.46$ |
| **Phosphorus** | $D_P^0 + D_P^-(n/n_i) + D_P^{2-}(n/n_i)^2$ | $D^0: 3.85$, $D^-: 4.44$, $D^{2-}: 44.2$ | $3.66$, $4.00$, $4.37$ |
| **Arsenic** | $D_{As}^0 + D_{As}^-(n/n_i)$ | $D^0: 0.066$, $D^-: 12.0$ | $3.44$, $4.05$ |

#### (3) $mathrm{Si}/mathrm{SiO}_2$ 계면 편석, 산화 분위기(OED), 근사 TED
- **편석 계수** $m = C_{mathrm{Si}}/C_{mathrm{SiO}_2}$ (Grove, Leistiko & Sah 1964): Boron $m = 0.30$ (실리콘 표면 고갈), Phosphorus/Arsenic $m = 10.0$ (실리콘 표면 축적).
- **산화 분위기 (`ambient="dry"` 또는 `"wet"`)**: 각 시간 스텝마다 Deal–Grove/Massoud 산화막 성장을 연동하여 $0.44,Delta x_{mathrm{ox}}$만큼 실리콘 이동경계를 갱신하고, 계면 편석 플럭스 $J_{mathrm{out}} = v_{mathrm{ox}}(1/m - 0.44)C_{mathrm{Si}}$와 OED(Oxidation-Enhanced Diffusion) 배수를 적용합니다.
- **근사 TED (`ted_factor`)**: 이온주입 손상 기반 일시 증강 확산은 단순 승수 `ted_factor`로 선택 제공하며, 사용 시 결과 메타데이터에 `approximate_ted=True`로 명시 표시됩니다.

---

### 1.3 열산화 (Thermal Oxidation — `simtcad.fab.oxidation`)

**Deal–Grove (1965)** 모델에 건식 산화 박막 보정항 **Massoud, Plummer & Irene (1985)**을 결합했습니다.
```math
\frac{dx_{mathrm{ox}}}{dt} = \frac{B}{2x_{mathrm{ox}} + A} + C_2 exp!left(-\frac{x_{mathrm{ox}}}{L_2}
ight)
```
- **건식 $mathrm{O}_2$ ($langle 100 
angle$)**: $B = 772exp(-1.23/k_B T);mumathrm{m}^2/mathrm{hr}$, $B/A = 3.71\times 10^6exp(-2.00/k_B T);mumathrm{m}/mathrm{hr}$, Massoud $C_2 = 2.694\times 10^8exp(-2.35/k_B T);mumathrm{m}/mathrm{hr}$, $L_2 = 7.0;mathrm{nm}$.
- **습식 $mathrm{O}_2$ ($langle 100 
angle$)**: $B = 386exp(-0.78/k_B T);mumathrm{m}^2/mathrm{hr}$, $B/A = 9.7\times 10^7exp(-2.05/k_B T);mumathrm{m}/mathrm{hr}$.
- **$langle 111 
angle$ 결정면**: 선형 상수 $B/A$에 $1.68\times$ 보정 적용.
- **실리콘 소모율**: $Delta x_{mathrm{Si}} = 0.44,Delta x_{mathrm{ox}}$ ($N_{mathrm{SiO}_2}/N_{mathrm{Si}} = 2.2\times 10^{22}/5.0\times 10^{22}$), 1D/2D 도핑 격자를 이동경계에 맞춰 재보간합니다.

---

### 1.4 증착/식각 및 전기적 특성 추출 (`process.py`, `electrical.py`)

- **Deposit / Etch**: 1D 스택 및 2D 직사각 레이어 추가/제거, `anisotropic`(수직 식각) 및 `isotropic`(측면 언더컷 $Delta x = d_{mathrm{etch}}$) 모드 지원.
- **전기적 활성화**: Trumbore (1960) / Solmi (2001) 고용한계 $C_{mathrm{sol}}(T)$ 클리핑.
- **접합 깊이 $x_j$**: 순 도핑 $N_D(z) - N_A(z) = 0$ 선형 보간 영점 추출.
- **면저항 $R_s$ [$Omega/square$]**: Masetti, Severi & Solmi (1983) 300 K 실리콘 이동도 $mu(N_{mathrm{tot}})$를 적분:
  ```math
  R_s = left[int_0^{x_j} q,mu(N_{mathrm{tot}}(z)),|N_{mathrm{active}}(z)|,dz
  ight]^{-1}
  ```

---

## 2. SimTCAD 공정 덱 문법 (`.otp`) 및 process deck 서브셋 실행

`decks/nmos_process.otp` 예시처럼 기존 `.ots` 구조 덱과 동일한 순차 명령 스타일 및 `@param@` 치환을 지원합니다:

```text
grid dim=2 width_um=2.0 depth_um=0.8 nx=81 nz=71
init species="Boron" conc=1.0e17
implant species="Boron" dose=2.0e12 energy_kev=30 model="pearson4"
oxidize temp_c=900 time_min=45 ambient="dry" massoud=true
deposit material="PolySi" thickness_nm=200
etch material="PolySi" depth_nm=200 mode="anisotropic" keep=(0.5, 1.5)
implant species="Arsenic" dose=3.0e15 energy_kev=40 model="pearson4" tilt_deg=7
diffuse temp_c=1000 time_s=20 model="fair" ambient="inert"
extract "channel" x_um=1.0
extract "source_drain" x_um=0.2
export_device gate=(0.5, 1.5) workfunction_shift=-0.35
```

또한 `run_process_subset_deck()`를 통해 `line`, `region`, `init`, `deposit`, `etch`, `implant`, `diffuse`, `struct` 명령으로 구성된 표준 공정 덱(예: 트리아지 픽스처 `nmos_process/nmos_fps.cmd`)을 상용 라이선스 없이 직접 실행할 수 있습니다.

---

## 3. 검증 결과 요약

`scripts/run_process_validation.py` 실행 결과(`results/process_validation/`):

| 항목 | SimTCAD 계산값 | 해석해 / 문헌 기준값 | 출처 |
|---|---|---|---|
| 1D 확산 `erfc` (Dirichlet, CN) | $L_2$ 상대오차 **0.0028%** | 해석해 $C_soperatorname{erfc}(z/2sqrt{Dt})$ | Crank (1975) |
| 1D 확산 Gaussian 확장 (Neumann, CN) | $L_2$ 상대오차 **0.0055%** | 해석해 (영상법, $sigma_t=sqrt{sigma_0^2+2Dt}$) | Crank (1975) |
| Pearson IV 모멘트 복원 (B/P/As/BF2) | $R_p, Delta R_p$ < 0.2%, $|Deltagamma_1|$ < 0.02 | 입력 4차 모멘트 정확 일치 | Hofker (1975); Selberherr (1984) |
| 건식 $mathrm{O}_2$ 1000 °C 1 hr (순수 DG) | **38.53 nm** | ~38.5–40 nm ($langle 100
angle$) | Deal & Grove (1965) |
| 건식 $mathrm{O}_2$ 1000 °C 1 hr (Massoud) | **46.66 nm** | ~47–49 nm ($langle 100
angle$) | Massoud et al. (1985); Plummer (2000) |
| 건식 $mathrm{O}_2$ 900 °C 1 hr (Massoud) | **16.09 nm** | ~16–17 nm ($langle 100
angle$) | Massoud et al. (1985) |
| 건식 $mathrm{O}_2$ 1100 °C 1 hr (Massoud) | **104.69 nm** | ~105 nm ($langle 100
angle$) | Plummer et al. (2000) |
| 습식 $mathrm{O}_2$ 1000 °C 1 hr (DG) | **388.42 nm** | ~385–395 nm ($langle 100
angle$) | Plummer et al. (2000) Table 6.2 |
| 산화 중 편석 (1000 °C 30 min 건식) | B 표면비 0.51 (고갈), P 표면비 1.13 (축적) | B $m=0.3$ 고갈 / P $m=10$ 축적 | Grove, Leistiko & Sah (1964) |

2D NMOS 공정→소자 연계 흐름은 공개 기준과 대조한 검증이 아직 없습니다(**미검증, unvalidated**).

---

![이온주입 프로파일](../figures/process/fig1_implant_profiles.png)

![해석해와 비교한 확산 검증](../figures/process/fig2_diffusion_validation.png)

![문헌값과 비교한 열산화](../figures/process/fig3_oxidation_deal_grove.png)

## 4. 현재 한계 및 향후 과제

1. **점결함 연성 PDE 미포함**: Interstitial($I$)/Vacancy($V$) 연속 방정식을 직접 풀지 않으므로, TED(일시 증강 확산)는 단순 승수(`ted_factor`, 근사 플래그 표시)로만 제공되며 OED도 상수 배수 근사입니다.
2. **채널링(Channeling) 미포함**: 단일 Pearson IV만 지원하며, 결정축 채널링 꼬리를 정밀 모사하는 Dual-Pearson 또는 몬테카를로(BCA) 이온주입은 추후 과제입니다.
3. **비평면 2D/3D 형상**: 2D 공정은 구조화 직사각 격자 및 수직/등방 언더컷 기반이므로, LOCOS bird's beak, FinFET 3D 비등방 식각/증착, 응력 의존 산화는 구현되어 있지 않습니다 (향후 `ViennaPSBridge` 레벨셋 연동으로 확장 예정).
4. **기계적 응력 및 실리사이드**: 열응력/STI 응력에 따른 이동도 변화 및 NiSi/CoSi2 실리사이드 형성은 미지원입니다.

---

## 5. 참고문헌

- B. E. Deal and A. S. Grove, *J. Appl. Phys.* **36**, 3770 (1965).
- H. Z. Massoud, J. D. Plummer, and E. A. Irene, *J. Electrochem. Soc.* **132**, 2685 (1985).
- J. F. Gibbons, W. S. Johnson, and S. W. Mylroie, *Projected Range Statistics*, 2nd ed. (1975).
- W. K. Hofker, *Philips Res. Rep. Suppl.* **8** (1975).
- S. Selberherr, *Analysis and Simulation of Semiconductor Devices*, Springer (1984).
- D. G. Ashworth, R. Oven, and M. C. Page, *J. Phys. D: Appl. Phys.* **23**, 870 (1990).
- S. Furukawa, H. Matsumura, and H. Ishiwara, *Jpn. J. Appl. Phys.* **11**, 134 (1972).
- R. B. Fair, in *Impurity Doping Processes in Silicon*, ed. F. F. Y. Wang, North-Holland (1981).
- F. J. Morin and J. P. Maita, *Phys. Rev.* **96**, 28 (1954).
- A. S. Grove, O. Leistiko, and C. T. Sah, *J. Appl. Phys.* **35**, 2695 (1964).
- G. Masetti, M. Severi, and S. Solmi, *IEEE Trans. Electron Devices* **30**, 764 (1983).
- J. D. Plummer, M. D. Deal, and P. B. Griffin, *Silicon VLSI Technology*, Prentice Hall (2000).
