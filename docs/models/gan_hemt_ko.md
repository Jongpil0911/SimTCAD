# AlGaN/GaN HEMT 물리 모델 (SimTCAD)

[English](gan_hemt.md) | **한국어**

이 문서는 SimTCAD에 추가된 GaN 계열 이종접합 모델과 검증 결과를 정리합니다. 구현은 공개 문헌의 식과 파라미터만 사용하며, 상용 TCAD의 코드·매뉴얼 문구·UI는 사용하지 않았습니다.

## 1. 지원 범위

- 재료: wurtzite GaN, AlN, AlGaN, p-GaN(Mg), SiN 패시베이션.
- 구조 생성: 준 1D 쇼트키 커패시터 `build_gan_1d_cap`, 공핍형(D-mode) HEMT `build_gan_hemt_dmode_2d`, p-GaN 게이트 증가형(E-mode) HEMT `build_gan_hemt_pgate_2d`.
- 덱: `decks/gan_hemt_dmode.otd`(+`.ots`), `decks/gan_hemt_pgate.otd`(+`.ots`).
- 물리: 이종접합 Scharfetter–Gummel 플럭스, 자발·압전 분극 계면 전하, 표면 분극 전하와 표면 도너 트랩, Mg 불완전 이온화, 버퍼 억셉터 트랩, 쇼트키 게이트, 2DEG 이동도와 횡방향 전계 속도 포화.
- 보고서: `simtcad report`가 GaN 실행에 대해 Id–Vg, 게이트 하부 수직 밴드 다이어그램, 전자 밀도 단면, ns(Vg)를 그립니다.
- AI 설계: `simtcad design "HEMT Vth = -3 V" --provider offline`는 장벽 두께와 Al 조성을 바꿔 D-mode HEMT의 Vth(1 mA/mm 정전류법)를 맞춥니다.

## 2. 재료 파라미터

| 양 | GaN | AlN | 합금 |
|---|---:|---:|---|
| Eg (300 K) [eV] | 3.42 | 6.13 | Eg(x) = (1−x)·3.42 + x·6.13 − b·x(1−x), 기본 b = 0.7 eV |
| 전자친화도 χ [eV] | 4.10 | — | χ(x) = 4.10 − 0.70·[Eg(x) − 3.42] |
| εr | 8.9 | 8.5 | 선형 보간 |
| Psp [C/m²] | −0.029 | −0.081 | 선형 보간 |
| a0 [Å] | 3.189 | 3.112 | 선형 보간 |
| e31, e33 [C/m²] | −0.49, 0.73 | −0.60, 1.46 | 선형 보간 |
| C13, C33 [GPa] | 103, 405 | 108, 373 | 선형 보간 |

밴드갭 보잉은 Vurgaftman & Meyer (2003)의 권장값 b = 0.7 eV를 기본으로 합니다. 이전 참조 계산은 Ambacher 계열의 b = 1.0 eV와 εr(GaN) = 9.5를 썼으므로, 참조 비교에서는 `bowing_eg=1.0`을 명시적으로 지정했습니다. 전도대 불연속 비율 ΔEc/ΔEg = 0.70입니다.

### 분극

Ga-face [0001] 성장이고 +y가 표면 방향입니다. 완화된 GaN 위에 유사격자 정합으로 성장한 층의 면내 변형과 압전 분극은

```
eps_xx = (a_GaN − a(x)) / a(x)
P_pz   = 2 · eps_xx · (e31 − e33 · C13/C33)
```

계면 속박 전하는 ρ_P = −∇·P 를 계면에 걸쳐 적분해

```
sigma_P = P_lower − P_upper
```

입니다. AlGaN(위)/GaN(아래) 계면에서는 sigma_P > 0 이고, 이것이 2DEG 전자를 끌어들입니다. p-GaN/AlGaN 계면에서는 sigma_P < 0 이라 2DEG를 공핍시켜 증가형 동작을 만듭니다. 게이트가 없는 접근 영역의 표면에서는 sigma_top = P_top(음)을 고정 면전하로 두고, Ibbetson 표면 도너로 보상합니다. `polarization_scale`은 모든 분극 전하를 함께 곱하는 진단용 손잡이이며 기본값은 1.0입니다. 검증에서 이 값을 바꿔 결과를 맞추지는 않았습니다.

## 3. 이종접합 drift-diffusion

각 노드의 전도대·가전자대 기준 위치는 기준 재료(가장 좁은 밴드갭) 대비

```
Ec0 = chi_ref − chi + Eg_ref/2
Ev0 = Ec0 − Eg
```

이고, 정전위 ψ에서 Ec = Ec0 − ψ, Ev = Ev0 − ψ 입니다. Boltzmann 통계에서

```
n = Nc · exp((ψ − Ec0 − φn)/VT)
p = Nv · exp((Ev0 − ψ + φp)/VT)
```

밴드 파라미터 전위

```
Vn = −Ec0 + VT · ln(Nc/ni_ref)
Vp = −Ev0 − VT · ln(Nv/ni_ref)
```

를 정의하면 n = ni_ref · exp((ψ + Vn − φn)/VT) 가 되어, 재료가 바뀌는 변에서도 일반화된 Scharfetter–Gummel 식을 그대로 쓸 수 있습니다.

```
Jn = q · (Dn/d) · [ n_v · B(δn) − n_u · B(−δn) ],   δn = (ψ_v − ψ_u + Vn_v − Vn_u)/VT
Jp = q · (Dp/d) · [ p_u · B(δp) − p_v · B(−δp) ],   δp = (ψ_v − ψ_u + Vp_v − Vp_u)/VT
B(x) = x/(exp(x) − 1)
```

평형에서는 준페르미 준위가 평평하므로 이종접합을 가로지르는 플럭스가 0이 됩니다. 계면 노드의 제어체적은 인접 셀의 밴드 오프셋만큼 상태밀도가 달라지는 효과를 exp(ΔVn/VT) 가중치로 반영합니다.

이종접합 문제에서는 미지수를 (ψ/VT, ln n, ln p)로 두고 행 평형화(row equilibration)를 적용합니다. 넓은 밴드갭에서 p ~ 1e−40 cm⁻³ 인 행과 2DEG의 n ~ 1e20 cm⁻³ 인 행의 크기 차이를 줄이기 위해서입니다. 분극 전하는 평형 Poisson에서 0 → 1로 단계적으로 올립니다.

### 쇼트키 게이트

```
ψ_s = Ec0 − φB + Vg,    φB = ΦM − χ
```

φB를 직접 줄 수도 있습니다. 기본 게이트 금속 일함수는 5.15 eV입니다. 게이트 전류는 계산하지 않는 이상적 차단 경계입니다.

## 4. 불완전 이온화와 트랩

```
ND+ = ND / (1 + n/n1),   n1 = (Nc/gD) · exp(−ED/VT)
NA− = NA / (1 + p/p1),   p1 = (Nv/gA) · exp(−EA/VT)
```

GaN의 Si 도너는 ED ≈ 15 meV, p-GaN의 Mg 억셉터는 EA = 0.17 eV, gA = 4 입니다. Mg 1.5e19 cm⁻³에서 실온 이온화율은 수 % 수준입니다.

정상상태 SRH 트랩 점유율은

```
ft = (cn·n + cp·p1t) / [ cn·(n + n1t) + cp·(p + p1t) ]
```

억셉터형 트랩의 전하는 −q·Nt·ft, 도너형 트랩의 전하는 +q·Nt·(1 − ft) 입니다. 버퍼의 탄소 억셉터 트랩은 Ev + 0.9 eV, 기본 1e17 cm⁻³로 버퍼를 반절연화합니다. 접근 영역 표면 도너는 기본 5e13 cm⁻², D-mode에서는 Ec − 1.4 eV, p-GaN 구조에서는 Ec − 1.2 eV입니다. 트랩은 정상상태 점유만 다루며 과도 방출은 없습니다.

## 5. 이동도

- 저전계: Caughey–Thomas 도핑 의존 이동도. 2DEG 채널 영역(채널/장벽 계면 아래 15 nm, 소스·드레인 사이)에서는 `gan_2deg` 모델이 고정 2DEG 이동도 µ2DEG(기본 1500 cm²/Vs)를 씁니다.
- 고전계: Canali 형태 µ(E) = µ0 / [1 + (µ0·E/vsat)^β]^(1/β). `gan_2deg`는 횡방향(수평 변) 전계만 속도 포화에 사용합니다. 2DEG에 수직인 구속 전계를 산란 전계로 잘못 세지 않기 위해서입니다. 야코비안에는 ∂µ/∂ψ를 해석적으로 넣습니다.
- `gan_farahmand`는 Farahmand 등(2001)의 부성 미분 이동도를 포함한 전자 이동도 식을 씁니다.

## 6. 문턱전압 추출

- 최대 gm 선형 외삽: gm이 최대인 점에서 접선을 그어 Id = 0과 만나는 Vg. Vd ≤ 0.2 V에서는 Vd/2를 뺍니다.
- 정전류법: |Id| = 1 mA/mm가 되는 Vg를 log Id 선형 보간으로 구합니다.

전류는 격자 폭 1 cm(= 10 mm) 기준으로 계산되므로 A/mm = I[A] × 0.1 로 환산합니다. 수렴하지 않은 바이어스 점은 Vth 추출에서 제외하고, 제외한 점을 기록합니다.

## 7. 검증

재현: `.venv/bin/python scripts/run_gan_validation.py` (최근 실행 412.6 s). 결과는 `results/gan_validation/`에 저장됩니다.

### 7.1 1D AlGaN/GaN 커패시터 ns vs Ambacher 전하 제어식

쇼트키 게이트, 22 nm 장벽, 300 K. Ambacher(EF)는 계면 페르미 준위 EF를 포함한 식이고, Ambacher(EF=0)는 EF = 0 근사입니다.

| x (Al) | d [nm] | ns 시뮬 [cm⁻²] | Ambacher(EF) [cm⁻²] | 오차 vs EF | 오차 vs EF=0 |
|---:|---:|---:|---:|---:|---:|
| 0.15 | 22 | 5.662e12 | 5.598e12 | +1.14% | −2.76% |
| 0.20 | 22 | 8.449e12 | 8.385e12 | +0.76% | −2.33% |
| 0.25 | 22 | 1.130e13 | 1.124e13 | +0.57% | −1.99% |
| 0.30 | 22 | 1.422e13 | 1.416e13 | +0.45% | −1.73% |
| 0.35 | 22 | 1.719e13 | 1.713e13 | +0.37% | −1.52% |
| 0.25 | 14 | 9.830e12 | 9.767e12 | +0.65% | — |
| 0.25 | 18 | 1.073e13 | 1.066e13 | +0.60% | — |
| 0.25 | 26 | 1.170e13 | 1.164e13 | +0.55% | — |
| 0.25 | 30 | 1.200e13 | 1.193e13 | +0.53% | — |

모든 점이 수렴했습니다. Boltzmann 통계를 쓰므로 축퇴된 2DEG의 EF를 정확히 재현하지는 않지만, EF를 포함한 Ambacher 식과는 1.2% 이내로 일치합니다.

### 7.2 2D GaN HEMT 소자

공핍형 및 p-GaN 게이트 증가형 HEMT 덱은 공개 문헌이나 해석적 기준과 대조한 검증이 아직 없으므로(**미검증, unvalidated**) 결과를 여기에 싣지 않습니다.

## 8. 그림

![Ambacher 전하 제어식과 비교한 1D AlGaN/GaN 2DEG 시트 농도](../figures/gan_hemt/fig1_gan_ambacher_1d.png)

## 9. 한계

- 양자 보정(밀도 기울기, Schrödinger–Poisson)이 없습니다. 2DEG는 고전적 Boltzmann 전자의 축적으로 표현되며, 삼각 우물의 부밴드와 파동함수 침투는 반영되지 않습니다.
- Boltzmann 통계만 사용합니다. 축퇴 2DEG와 고농도 p-GaN에서는 Fermi–Dirac 통계와 차이가 납니다.
- 자기 발열이 없습니다. 고전력 포화 전류와 음의 출력 컨덕턴스는 재현되지 않습니다.
- 트랩은 정상상태 점유만 다룹니다. 전류 붕괴, 게이트 지연, 주파수 분산은 계산하지 않습니다.
- 게이트 누설, 터널링, 충돌 이온화, 항복이 없습니다. 쇼트키 게이트는 이상적 차단 경계입니다.
- p-GaN 구조는 높은 Vd에서 일부 게이트 바이어스가 수렴하지 않고, 해가 스윕 경로에 의존할 수 있습니다.
- D-mode 표준 덱의 Vg = −4 V 출력 곡선에 비물리적 전류 계단이 있습니다.

## 10. 참고 문헌

1. O. Ambacher et al., "Two-dimensional electron gases induced by spontaneous and piezoelectric polarization charges in N- and Ga-face AlGaN/GaN heterostructures," *J. Appl. Phys.* 85, 3222 (1999).
2. O. Ambacher et al., "Two dimensional electron gases induced by spontaneous and piezoelectric polarization in undoped and doped AlGaN/GaN heterostructures," *J. Appl. Phys.* 87, 334 (2000).
3. I. Vurgaftman and J. R. Meyer, "Band parameters for nitrogen-containing semiconductors," *J. Appl. Phys.* 94, 3675 (2003).
4. M. Farahmand et al., "Monte Carlo simulation of electron transport in the III-nitride wurtzite phase materials system," *IEEE Trans. Electron Devices* 48, 535 (2001).
5. J. P. Ibbetson et al., "Polarization effects, surface states, and the source of electrons in AlGaN/GaN heterostructure field effect transistors," *Appl. Phys. Lett.* 77, 250 (2000).
