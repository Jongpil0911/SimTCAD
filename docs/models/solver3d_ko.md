# SimTCAD 3D 소자 솔버 (DeviceSolver3D)

[English](solver3d.md) | **한국어**

## 1. 개요

`simtcad.geom.mesh3d`와 `simtcad.device.solver3d`는 SimTCAD의 3차원 유한체적법(Box-Integration Finite Volume Method, FVM) 기반 결합 Poisson–Drift-Diffusion 소자 해석기입니다. 상용 TCAD 코드나 매뉴얼을 참조하지 않고 반도체 소자 물리 교과서 및 원논문으로부터 독립적으로(clean-room) 구현되었으며, 기존의 2D 물성 모듈(`simtcad.device.physics`)과 선형 솔버 계층(`simtcad.device.linsolve`)을 그대로 재사용합니다.

---

## 2. 지배방정식 (3D Drift-Diffusion)

정적(DC) 등온 조건($T = 300\,\mathrm{K}$)에서 3차원 영역 $\Omega = \Omega_{\mathrm{Si}} \cup \Omega_{\mathrm{Ox}} \subset \mathbb{R}^3$ 위의 지배방정식은 다음과 같습니다 [Selberherr 1984]:

1. **Poisson 방정식** ($\Omega_{\mathrm{Si}} \cup \Omega_{\mathrm{Ox}}$):
```math
-\nabla \cdot (\varepsilon \nabla \psi) = q (p - n + N_D^+ - N_A^-) \quad (\text{산화막 내 } \rho = 0)
```
2. **전자 및 정공 연속 방정식** ($\Omega_{\mathrm{Si}}$):
```math
\nabla \cdot \mathbf{J}_n = q R(n, p), \qquad \nabla \cdot \mathbf{J}_p = -q R(n, p)
```
3. **표류–확산 전류밀도**:
```math
\mathbf{J}_n = q \mu_n (-n \nabla \psi + V_T \nabla n), \qquad \mathbf{J}_p = q \mu_p (-p \nabla \psi - V_T \nabla p), \qquad V_T = \frac{k_B T}{q}
```

물성 모델은 `simtcad.device.physics`의 함수를 공유합니다:
- 저전계 도핑 의존 이동도: **Caughey–Thomas** 모델 [Caughey & Thomas 1967]
- 고전계 속도 포화 이동도: **Canali** 모델 [Canali et al. 1975]
- 재결합: **Shockley–Read–Hall (SRH)** 및 **Auger** 재결합 [Selberherr 1984]

---

## 3. 3D 텐서곱 Voronoi Box 이산화 및 Scharfetter–Gummel 플럭스

### 3.1 텐서곱 육면체 메시와 제어체적
직교 텐서곱 격자 $(x_0, \dots, x_{n_x-1}) \times (y_0, \dots, y_{n_y-1}) \times (z_0, \dots, z_{n_z-1})$에서 각 절점 $k = (i_z n_y + i_y) n_x + i_x$의 Voronoi 쌍대 제어체적 $\Omega_k$는 인접한 최대 8개 육면체 셀 $(c_z, c_y, c_x)$의 $1/8$ 체적의 합입니다:
```math
|\Omega_k^{\mathrm{Si}}| = \sum_{c \in \mathcal{C}_{\mathrm{Si}}(k)} \frac{1}{8} \Delta x_c \Delta y_c \Delta z_c
```

### 3.2 3축($x, y, z$) 에지 면적과 Scharfetter–Gummel 플럭스
인접 절점 $u, v$를 잇는 방향 에지 $e=(u,v)$의 길이를 $d_e$, 에지를 공유하는 최대 4개 인접 셀이 기여하는 수직 Voronoi 단면적을 $A_e = \sum_{c \in \mathcal{C}(e)} \frac{1}{4} A_{\perp, c}$라 하면:
- **Poisson 플럭스**:
```math
F_{\psi, uv} = \frac{\sum_{c \in \mathcal{C}(e)} \frac{1}{4} \varepsilon_c A_{\perp, c}}{d_e} (\psi_u - \psi_v)
```
실리콘/산화막 계면에서 유전율 $\varepsilon_c$가 셀 단위로 가중 합산되므로 법선 방향 전속밀도($\varepsilon \mathbf{E} \cdot \mathbf{n}$)의 연속성이 별도 계면 조건 없이 정확히 보존됩니다.

- **3D Scharfetter–Gummel 전류 플럭스** [Scharfetter & Gummel 1969]:
```math
\Delta_{uv} = \frac{\psi_v - \psi_u}{V_T}, \qquad B(x) = \frac{x}{e^x - 1}
```
```math
I_{n, uv} = \frac{A_e^{\mathrm{Si}} q D_{n, e}}{d_e} \left[ B(\Delta_{uv}) n_v - B(-\Delta_{uv}) n_u \right]
```
```math
I_{p, uv} = \frac{A_e^{\mathrm{Si}} q D_{p, e}}{d_e} \left[ B(\Delta_{uv}) p_u - B(-\Delta_{uv}) p_v \right]
```
2D 솔버와 달리 $A_e^{\mathrm{Si}}$가 실제 단면적($\mathrm{cm}^2$)이므로 $I_{n,uv}, I_{p,uv}$의 단위는 바로 암페어($\mathrm{A}$)입니다.

---

## 4. 결합 Newton–Raphson, 스케일링 및 선형 솔버

미지수 벡터 $\mathbf{x} = (\psi / V_T,\; n / N_{\mathrm{scale}},\; p / N_{\mathrm{scale}})^T$에 대해 정확한 희소 해석 야코비안 $J = \partial \mathbf{F}/\partial \mathbf{x}$를 조립합니다. 3차원 도메인 크기($W$)에 무관하게 잔차와 야코비안 조건수를 $O(1)$로 유지하기 위해 다음과 같이 무차원 스케일링을 적용합니다:
```math
s_{\mathrm{pois}} = \frac{1}{q N_{\mathrm{scale}} \Omega_{\mathrm{ref}}}, \qquad s_{\mathrm{cont}} = \frac{1}{q D_{\mathrm{ref}} N_{\mathrm{scale}} L_{\mathrm{ref}}}, \qquad L_{\mathrm{ref}} = \mathrm{median}\!\left(\frac{A_e^{\mathrm{Si}}}{d_e}\right)
```

큰 전위 갱신($|\Delta \psi|/V_T > 6$)에 대해서는 **Bank–Rose 로그 감쇠** [Bank & Rose 1981]를 적용하고, 바이어스 스텝이 수렴하지 않을 경우 재귀적 중점 분할(adaptive step-halving)로 연속해석(continuation)을 수행합니다.

선형 솔버는 `linear_solver="auto"` 기준 다음 우선순위로 동작합니다:
1. **Intel MKL PARDISO** (`pypardiso` 설치 시)
2. **SciPy SuperLU** (`scipy.sparse.linalg.spsolve`, 기본 폴백)
3. **반복 솔버 옵션**: `gmres_ilu` (행 스케일링 + `spilu` 전처리 GMRES), `bicgstab_ilu`, `umfpack` — 대규모 3D 메시에서 직접법의 $O(N^2)$ fill-in 메모리를 피할 때 사용합니다.

---

## 5. 덱 문법 (`dim 3`)

구조 덱(`.ots`) 상단에 `dim 3`을 선언하고 6-튜플 `box=(x0, y0, z0, x1, y1, z1)` 및 `nz_active` / `refine`을 지정합니다 (`decks/mosfet_3d.ots`, `decks/mosfet_3d.otd` 참고):

```text
dim 3
region "substrate" material="Silicon" L_gate_um=1.0 L_sd_um=0.5 box=(0.0, 0.0, 0.0, 2.0, 0.8, 1.0)
region "gate_oxide" material="SiO2" thickness_nm=15.0
refine "channel_surface" y=(0.72, 0.80) spacing=0.015
build_mesh nx_sd=6 nx_ch=12 ny_si_surf=10 ny_si_bulk=5 ny_ox=3 nz_active=4
```

CLI 실행:
```bash
uv run simtcad run decks/mosfet_3d.otd -o results/
```

---

## 6. 검증 결과 (`results/3d_validation/`)

`scripts/run_3d_validation.py` 실행 결과 (CPU, SciPy SuperLU 및 GMRES+ILU):

| 검증 항목 | 3D 절점 / DOF | 선형 솔버 | 검증 지표 | 실행 시간 |
|---|---:|---|---|---:|
| (c-1) 협폭 MOSFET — 평면 격리 (NWE) | 2,717 / 7,315 | SuperLU | $W: 2.0 \to 0.2\,\mu\mathrm{m}$, $V_{\mathrm{th}}: 0.6028 \to 0.6929\,\mathrm{V}$ (**$\Delta V_{\mathrm{th}} = +90.1\,\mathrm{mV}$**, $+1/W$ 비례) | ~20 s / sweep |
| (c-2) 협폭 MOSFET — 리세스 STI (INWE) | 2,717 / 7,315 | SuperLU | $W: 2.0 \to 0.2\,\mu\mathrm{m}$, $V_{\mathrm{th}}: 0.5733 \to 0.4639\,\mathrm{V}$ (**$\Delta V_{\mathrm{th}} = -109.4\,\mathrm{mV}$**, 코너 전계 집중) | ~20 s / sweep |

3D와 2D의 압출 일치 검사는 공개 기준이 없는 내부 비교이므로 여기에 싣지 않습니다.

### 협폭 효과(Narrow-Width Effect) 물리 해석
- **평면 격리 (Normal NWE)**: 게이트 가장자리 바깥쪽 p-기판으로 측면 공핍층이 확장되어 추가 공핍전하 $\Delta Q_d$가 발생하며, $W$가 줄어들수록 $\Delta V_{\mathrm{th}} \propto +1/W$로 문턱전압이 상승합니다 [Kroell & Ackermann 1976; Taur & Ning 2021].
- **리세스 STI + 게이트 오버행 (Inverse NWE, INWE)**: 리세스된 산화막 코너를 게이트가 감싸며 코너 부근 수직·수평 전계가 중첩(corner field crowding)되어 조기 반전이 일어나고, $W$가 줄어들수록 $V_{\mathrm{th}}$가 하락합니다 [Akers et al. 1982; Bryant et al. 1994].

생성된 300-DPI 그림:

![협폭 효과](../figures/solver3d/fig3_narrow_width_vth.png)

---

## 7. 현재 한계 및 향후 과제

1. **텐서곱 직교 메시 제약**: 곡면·경사 측벽(예: 테이퍼드 FinFET, 원통형 GAA 나노와이어)은 계단 근사(staircasing)가 발생하며, 비정렬 사면체/Delaunay 3D FVM은 추후 확장 대상입니다.
2. **직접법 메모리 스케일링**: 3D 희소 LU 분해(SuperLU)는 절점 수 $N > 15{,}000$ 이상에서 fill-in으로 메모리와 시간이 급증합니다. 대규모 3D 메시에는 `pypardiso`(병렬 PARDISO) 또는 `gmres_ilu` / AMG 전처리기가 권장됩니다.
3. **고급 물리 모델 미포함(3D)**: 현재 3D 솔버는 정상상태 등온 Drift-Diffusion만 지원하며, 양자 구속(밀도 구배), 터널링, 충돌 이온화, 자가발열(격자 열전도), 과도 해석은 각 전문 브랜치 병합 후 3D로 통합될 예정입니다.
4. **선택적 Plotly 3D 등위면**: `plotly` 미설치 환경에서는 `export_3d_isosurface_html`이 안전하게 `None`을 반환하고 2D 정교 단면 슬라이스 PNG만 생성합니다 (`uv pip install -e ".[report]"`로 활성화).

---

## 8. 참고문헌

- D. L. Scharfetter and H. K. Gummel, "Large-signal analysis of a silicon Read diode oscillator," *IEEE Trans. Electron Devices*, vol. 16, no. 1, pp. 64–77, Jan. 1969.
- R. E. Bank and D. J. Rose, "Global approximate Newton methods," *Numerische Mathematik*, vol. 37, pp. 279–295, 1981.
- S. Selberherr, *Analysis and Simulation of Semiconductor Devices*, Springer-Verlag, Wien, 1984.
- D. M. Caughey and R. E. Thomas, "Carrier mobilities in silicon empirically related to doping and field," *Proc. IEEE*, vol. 55, no. 12, pp. 2192–2193, Dec. 1967.
- C. Canali, G. Majni, R. Minder, and G. Ottaviani, "Electron and hole drift velocity measurements in silicon and their empirical relation to electric field and temperature," *IEEE Trans. Electron Devices*, vol. 22, no. 11, pp. 1045–1047, Nov. 1975.
- K. E. Kroell and G. K. Ackermann, "Threshold voltage of narrow channel field effect transistors," *Solid-State Electronics*, vol. 19, no. 1, pp. 77–81, Jan. 1976.
- L. A. Akers, M. M. E. Beguwala, and F. Z. Custode, "A model of a narrow-width MOSFET including tapered oxide and doping encroachment," *IEEE Trans. Electron Devices*, vol. 28, no. 12, pp. 1490–1495, Dec. 1981.
- A. Bryant, W. Haensch, and T. Mii, "Characteristics of CMOS device isolation for the ULSI age," *IEDM Tech. Dig.*, pp. 671–674, 1994.
- Y. Taur and T. H. Ning, *Fundamentals of Modern VLSI Devices*, 3rd ed., Cambridge University Press, 2021.
