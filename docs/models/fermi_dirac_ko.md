# SimTCAD Fermi–Dirac 캐리어 통계 모델 (`statistics = "fermi"`)

[English](fermi_dirac.md) | **한국어**

본 문서는 SimTCAD의 클린룸 Fermi–Dirac(FD) 캐리어 통계 구현의 물리 모델, 수치 해석 방법, 검증 결과, 사용법 및 한계를 정리합니다. 모든 수식과 계수는 공개 원논문과 반도체 물리 교과서에만 근거하며, 상용 TCAD 매뉴얼이나 코드는 일절 참고하지 않았습니다.

---

## 1. 물리적 배경 및 지배 방정식

### 1.1 Fermi–Dirac 적분과 캐리어 농도

포물선형 에너지 밴드를 가정하면 열평형 및 준평형 상태에서 전자·정공 농도는 차수 $j = 1/2$ 완전 Fermi–Dirac 적분으로 주어집니다(Blakemore 1982):

```math
n = N_c F_{1/2}(\eta_n), \qquad p = N_v F_{1/2}(\eta_p)
```

```math
F_j(\eta) = \frac{1}{\Gamma(j+1)} \int_0^\infty \frac{x^j}{1 + \exp(x - \eta)} \, dx, \qquad \frac{dF_{1/2}(\eta)}{d\eta} = F_{-1/2}(\eta)
```

여기서 환산 준페르미 준위는 $\eta_n = (E_{Fn} - E_c)/(k_B T) = (\psi - E_{c0} - \phi_n)/V_T$, $\eta_p = (E_v - E_{Fp})/(k_B T) = (E_{v0} - \psi + \phi_p)/V_T$입니다. 비축퇴 극한($\eta \ll -1$)에서는 $F_{1/2}(\eta) \to e^\eta$로 Maxwell–Boltzmann 통계에 정확히 수렴합니다. 반대로 고농도 도핑($N_D \gtrsim N_c$)이나 AlGaN/GaN 2DEG 채널($N_c \approx 2.24\times 10^{18}\,\mathrm{cm}^{-3}$)에서는 $\eta > 0$인 강축퇴 영역에 도달하여 파울리 배타 원리에 의해 $F_{1/2}(\eta) \ll e^\eta$가 됩니다.

### 1.2 일반화 아인슈타인 관계 (Generalized Einstein Relation)

준페르미 준위 구배로부터 드리프트–확산 전류밀도를 전개하면(Landsberg 1952; Kroemer 1978):

```math
\mathbf{J}_n = -q \mu_n n \nabla \phi_n = q \mu_n n \nabla(\psi - E_{c0}) - q D_n \nabla n
```

```math
\frac{D_n}{\mu_n V_T} = g_n(\eta_n) \equiv \frac{F_{1/2}(\eta_n)}{F_{-1/2}(\eta_n)} \ge 1
```

비축퇴 영역에서는 $g_n \to 1$이지만, 강축퇴 영역에서는 $g_n(\eta_n) \approx \frac{2}{3}\eta_n$으로 확산계수가 크게 증가합니다.

### 1.3 $\gamma$-인자 수정 Scharfetter–Gummel 이산화

축퇴 영역 및 이종접합($\Delta E_c \ne 0$, $N_{c,u} \ne N_{c,v}$)에서도 열평형 영전류(exact equilibrium preservation)와 일반화 아인슈타인 확산 극한을 동시에 만족시키기 위해 축퇴 인자(degeneracy/activity factor) $\gamma$를 도입합니다(Lundstrom & Schuelke 1983; Bessemoulin-Chatard 2012; Koprucki & Gärtner 2013):

```math
\gamma_n(\eta_n) = \frac{F_{1/2}(\eta_n)}{e^{\eta_n}} \in (0, 1], \qquad \ln \gamma_n(n) = \ln\!\left(\frac{n}{N_c}\right) - F_{1/2}^{-1}\!\left(\frac{n}{N_c}\right)
```

```math
\frac{d(\ln\gamma_n)}{dn} = \frac{1 - g_n(\eta_n)}{n} \le 0
```

임의의 반도체 에지 $(u, v)$에서 수정 Scharfetter–Gummel 인자 $\delta_n^{\mathrm{FD}}, \delta_p^{\mathrm{FD}}$는 다음과 같습니다:

```math
\delta_n^{\mathrm{FD}} = \frac{\psi_v - \psi_u + \Delta V_{n,e}}{V_T} + \ln\gamma_n(n_v) - \ln\gamma_n(n_u)
```

```math
\delta_p^{\mathrm{FD}} = \frac{\psi_v - \psi_u + \Delta V_{p,e}}{V_T} - \bigl(\ln\gamma_p(p_v) - \ln\gamma_p(p_u)\bigr)
```

```math
I_{n,uv} = \frac{w_e q \mu_{n,e} V_T}{d_e}\Bigl[B(\delta_n^{\mathrm{FD}})\,n_v - B(-\delta_n^{\mathrm{FD}})\,n_u\Bigr], \qquad I_{p,uv} = \frac{w_e q \mu_{p,e} V_T}{d_e}\Bigl[B(\delta_p^{\mathrm{FD}})\,p_u - B(-\delta_p^{\mathrm{FD}})\,p_v\Bigr]
```

- **열평형 보존:** 평형 시 $\delta_n^{\mathrm{FD}} = \ln(n_v/n_u)$가 항등적으로 성립하므로 이종접합 강축퇴 조건에서도 $I_{n,uv} = 0$이 정확히 유지됩니다.
- **연속 극한:** $d_e \to 0$ 전개 시 $\nabla(\ln\gamma_n) = (1 - g_n)\nabla n / n$ 항이 정확히 $D_n = \mu_n V_T g_n(\eta_n)$을 재현합니다.
- **야코비안 일관성:** $\partial I_{n,uv}/\partial n_v = k_n B(\delta_n^{\mathrm{FD}}) + (\partial I_{n,uv}/\partial \delta_n)(d\ln\gamma_n/dn_v)$ 등 해석적 편미분을 Newton 야코비안에 모두 반영하였으며, $u = n/N_c < 10^{-6}$에서는 Joyce–Dixon 급수로 $1 - g_n$ 자릿수 소실(cancellation)을 방지합니다.

### 1.4 접촉 경계조건, 불완전 이온화 및 질량작용 법칙 일관성

- **오믹 접촉 경계조건:** 각 반도체 노드에서 스칼라 Newton 반복으로 $N_v F_{1/2}(\eta_p) - N_c F_{1/2}(\eta_n) + N_D^+(\eta_n) - N_A^-(\eta_p) = 0$을 풀어 정확한 전하 중성 $(\psi_{\mathrm{eq}}, n_{\mathrm{eq}}, p_{\mathrm{eq}})$을 계산합니다.
- **불완전 이온화(Blakemore 1962):** 도너/억셉터 점유율을 $\eta_n = F_{1/2}^{-1}(n/N_c)$에 직접 결합하여 오버플로 없는 시그모이드 형태로 평가합니다:
  ```math
  N_D^+ = \frac{N_D}{1 + g_D \exp(\eta_n + E_D / V_T)}, \qquad N_A^- = \frac{N_A}{1 + g_A \exp(\eta_p + E_A / V_T)}
  ```
- **SRH·Auger 재결합:** 축퇴 질량작용 법칙 $n_0 p_0 = \gamma_n \gamma_p n_i^2$를 반영하여 $R_{\mathrm{SRH}} \propto (np - \gamma_n \gamma_p n_i^2)$로 구현함으로써 강축퇴 영역의 열평형에서도 $R = 0$이 정확히 성립합니다.

---

## 2. 수치 계산 정확도 (`device/statistics.py`)

$\ln F_{1/2}(\eta)$와 $\ln F_{-1/2}(\eta)$는 다음과 같이 전 구간 $(-\infty, +\infty)$에서 벡터화 평가합니다:

- $\eta < -20$: 수렴 교대 급수 $\ln F_{1/2}(\eta) = \eta + \ln(1 - 2^{-3/2}e^\eta + 3^{-3/2}e^{2\eta})$
- $-20 \le \eta \le 50$: 적응 수치적분(`scipy.integrate.quad`)에 맞춘 7구간 16차 구간별 Chebyshev 다항식 (Clenshaw 점화식)
- $\eta > 50$: 4항 Sommerfeld 점근 전개(Blakemore 1982)
- 역함수 $F_{1/2}^{-1}(u)$: Nilsson(1978) / Sommerfeld 초기값에서 $\ln F_{1/2}(\eta) = \ln u$에 대해 4회 Newton 반복

| 함수 / 근사식 | 검증 구간 | 최대 상대오차 (vs 수치적분) | 비고 |
|---|---|---:|---|
| SimTCAD `fermi_half` ($F_{1/2}$) | $\eta \in [-30, 60]$ | **$5.40\times 10^{-12}$** | 목표 $< 10^{-6}$ 대비 $10^5$배 이상 정밀 |
| SimTCAD `fermi_mhalf` ($F_{-1/2}$) | $\eta \in [-30, 60]$ | **$2.36\times 10^{-11}$** | 야코비안·일반화 아인슈타인용 |
| SimTCAD `inv_fermi_half` ($F_{1/2}^{-1}$) | $\eta \in [-30, 60]$ | **$6.27\times 10^{-12}$** | 4회 Newton 수렴 |
| Aymerich-Humet (1981) / Blakemore (1982) | $\eta \in [-30, 60]$ | $4.70\times 10^{-3}$ | 참고용 제공 |
| Nilsson (1978) | $\eta \in [-30, 60]$ | $1.06\times 10^{-2}$ | 역함수 초기값 |

![Fermi–Dirac 적분의 수치 적분 대비 정확도](../figures/fermi_dirac/fig1_fermi_integral_accuracy.png)

---

## 3. 검증 결과

검증 스크립트 `scripts/run_fermi_validation.py`로 생성한 그림은 `results/fermi_validation/`에 300 DPI IEEE 스타일로 저장되어 있습니다.

### 3.1 비축퇴 극한 및 하위 호환성

| 소자 / 지표 | Boltzmann (기본값) | Fermi–Dirac | 차이 |
|---|---:|---:|---:|
| Si p–n 다이오드 ($10^{16}\,\mathrm{cm}^{-3}$) 이상계수 $n$ | **1.0531** (1.053092) | 1.0531 (1.053097) | $+5\times 10^{-6}$ |
| Si p–n 다이오드 $I(0.6\,\mathrm{V})$ [A/cm] | **$3.63933\times 10^{-4}$** | $3.63886\times 10^{-4}$ | $-0.013\%$ |
| Si NMOS ($L_g=1\,\mu\mathrm{m}$) $V_{\mathrm{th}}$ [V] | **0.6450** | 0.6446 | $-0.37\,\mathrm{mV}$ |
| Si NMOS SS [mV/dec] | **89.93** | 89.93 | $-0.0001\,\mathrm{mV/dec}$ |

![비축퇴 Fermi–Dirac 비교](../figures/fermi_dirac/fig3_nondegenerate_diode_mosfet.png)

*비축퇴 한계에서 Fermi–Dirac과 Boltzmann 통계의 비교. 0.6 V에서 다이오드 전류 차이는 −0.013%, MOSFET 문턱 전압 차이는 −0.37 mV입니다.*

### 3.2 고농도 축퇴 $n^+$ 평형 페르미 준위 ($N_D = 10^{17}\text{–}10^{21}\,\mathrm{cm}^{-3}$)

- SimTCAD 2D FD 평형 해의 $(E_F - E_c)$는 전 구간에서 해석 역함수 $V_T F_{1/2}^{-1}(N_D/N_c)$와 최대 오차 **$2.78\times 10^{-16}\,\mathrm{eV}$** (기계 정밀도)로 일치합니다.
- $N_D = 10^{20}\,\mathrm{cm}^{-3}$에서 Si는 $+0.068\,\mathrm{eV}$(FD) vs $+0.035\,\mathrm{eV}$(Boltzmann), 유효 상태밀도가 작은 GaN($N_c \approx 2.24\times 10^{18}\,\mathrm{cm}^{-3}$)은 $+0.391\,\mathrm{eV}$(FD) vs $+0.098\,\mathrm{eV}$(Boltzmann)로 큰 차이를 보입니다.

![해석해와 비교한 고농도 축퇴 n+ 반도체의 평형 페르미 준위](../figures/fermi_dirac/fig2_degenerate_nplus_fermi_level.png)

### 3.3 GaN 1D 2DEG 시트 농도 $n_s$ (vs Ambacher 1999/2000)

| Al 조성 $x$ | Boltzmann $n_s$ ($10^{12}\,\mathrm{cm}^{-2}$) | FD $n_s$ ($10^{12}\,\mathrm{cm}^{-2}$) | $E_F - E_c$ (Boltz $\to$ FD) [eV] | FD vs Ambacher($E_F$) 오차 |
|---:|---:|---:|---:|---:|
| 0.15 | 5.662 | **5.461** | $0.101 \to 0.192$ | $+1.19\%$ |
| 0.20 | 8.449 | **8.118** | $0.120 \to 0.270$ | $+0.80\%$ |
| 0.25 | 11.303 | **10.838** | $0.133 \to 0.343$ | $+0.59\%$ |
| 0.30 | 14.219 | **13.619** | $0.142 \to 0.414$ | $+0.47\%$ |
| 0.35 | 17.195 | **16.461** | $0.150 \to 0.483$ | $+0.39\%$ |

Fermi–Dirac 통계를 적용하면 AlGaN/GaN 계면에서 Boltzmann 통계가 만들던 비물리적 전자 농도 첨두($>2\times 10^{20}\,\mathrm{cm}^{-3}$)가 파울리 배타 원리에 의해 약 $8\times 10^{19}\,\mathrm{cm}^{-3}$ 수준으로 완화되고 우물 내부로 자연스럽게 퍼지며, $E_F - E_c$가 실제 2DEG 수준($\sim 0.34\,\mathrm{eV}$ at $x=0.25$)으로 상승하여 시트 농도 $n_s$가 약 $4\%$ 낮아집니다.

![Fermi–Dirac GaN 2DEG 비교](../figures/fermi_dirac/fig4_gan_2deg_1d.png)

*1D AlGaN/GaN의 Fermi–Dirac 2DEG 시트 농도와 Ambacher 식의 비교. Al 조성 0.15–0.35에서 오차는 +0.39% ~ +1.19%입니다.*

### 3.4 2D p-GaN 게이트 HEMT
2D p-GaN 게이트 HEMT의 Fermi–Dirac 통계는 공개 문헌이나 해석적 기준과 대조한 검증이 아직 없습니다(**미검증, unvalidated**).


---

## 4. 사용 방법

- **Python API:** `SolverConfig(statistics="fermi")` 또는 `SolverConfig3D(statistics="fermi")` (기본값 `"boltzmann"`).
- **TOML 덱:** `[physics]` 섹션에 `statistics = "fermi"` 지정.
- **네이티브 `.otd` 덱:** `Models { statistics = "fermi" }` 지정.
- **기존 TCAD 덱 변환기 / Triage:** 입력 덱에 `Fermi` 키워드가 있으면 `statistics.fermi`가 `SUPPORTED`로 분류되고 변환된 SimTCAD 덱에 `statistics = "fermi"`가 자동 설정됩니다.

---

## 5. 한계 및 향후 과제

1. **Rust 커널 미포팅:** 현재 `statistics="fermi"`는 Python 참조 솔버(2D/3D/과도)에서 동작하며 `engine="rust"` 지정 시 자동으로 Python 엔진으로 폴백합니다. 향후 `simtcad-core` Rust 크레이트에 동일 Chebyshev $F_{1/2}$와 $\gamma$-인자 SG 플럭스를 포팅할 예정입니다.
2. **포물선형 밴드 가정:** 비포물선형 밴드(Kane 모델)나 2D 양자 구속(Schrödinger–Poisson, Density-Gradient)에 따른 서브밴드 에너지 이동은 별도 양자 보정 단계에서 다룹니다.
3. **고 $V_d$ p-GaN 수렴:** p-GaN HEMT의 일부 고전압 바이어스 점에서의 수렴 개선은 별도 GaN 수렴 개선 작업(전류 경계조건·arc-length 연속법)에서 진행합니다.

---

## 6. 참고문헌

1. J. S. Blakemore, *Semiconductor Statistics*, Pergamon Press, 1962.
2. J. S. Blakemore, "Approximations for Fermi–Dirac integrals, especially the function $F_{1/2}(\eta)$ used to describe electron density in a semiconductor," *Solid-State Electronics*, vol. 25, no. 11, pp. 1067–1076, 1982.
3. X. Aymerich-Humet, F. Serra-Mestres, and J. Millán, "An analytical approximation for the Fermi–Dirac integral $F_{3/2}(\eta)$," *Solid-State Electronics*, vol. 24, no. 10, pp. 981–982, 1981.
4. W. B. Joyce and R. W. Dixon, "Analytic approximations for the Fermi energy of an ideal Fermi gas," *Applied Physics Letters*, vol. 31, no. 5, pp. 354–356, 1977.
5. N. G. Nilsson, "Empirical approximations for the Fermi energy of a semiconductor with parabolic bands," *Applied Physics Letters*, vol. 33, no. 7, pp. 653–654, 1978.
6. P. T. Landsberg, "On the diffusion theory of rectification," *Proc. R. Soc. Lond. A*, vol. 213, pp. 226–237, 1952.
7. H. Kroemer, "The Einstein relation for degenerate carrier concentrations," *IEEE Trans. Electron Devices*, vol. 25, no. 7, p. 850, 1978.
8. M. S. Lundstrom and R. J. Schuelke, "Numerical analysis of heterostructure semiconductor devices," *IEEE Trans. Electron Devices*, vol. 30, no. 9, pp. 1151–1159, 1983.
9. M. Bessemoulin-Chatard, "A finite volume scheme for convection–diffusion equations with nonlinear diffusion derived from the Scharfetter–Gummel scheme," *Numerische Mathematik*, vol. 121, pp. 637–663, 2012.
10. T. Koprucki and K. Gärtner, "Discretization scheme for drift–diffusion equations with strong Fermi–Dirac statistics," *Optical and Quantum Electronics*, vol. 45, pp. 791–796, 2013.
11. O. Ambacher et al., "Two-dimensional electron gases induced by spontaneous and piezoelectric polarization charges in N- and Ga-face AlGaN/GaN heterostructures," *Journal of Applied Physics*, vol. 85, no. 6, pp. 3222–3233, 1999; vol. 87, no. 1, pp. 334–344, 2000.
