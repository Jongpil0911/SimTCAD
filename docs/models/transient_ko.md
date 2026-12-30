# SimTCAD 과도 해석(Transient), 트랩 동역학 및 AC 소신호 해석

[English](transient.md) | **한국어**

본 문서는 SimTCAD의 2D 유한체적(FVM) 과도 드리프트-확산(Transient Drift-Diffusion), 동적 SRH 트랩 점유율(Trap Dynamics), 그리고 주파수 영역 소신호 AC 어드미턴스 해석 모듈(`simtcad.device.transient`, `simtcad.device.ac`)의 지배방정식, 수치 이산화, 검증 결과 및 한계를 정리합니다. 모든 구현은 공개 논문과 교과서에 기반한 clean-room 구현(Apache-2.0)입니다.

---

## 1. 지배방정식 및 이산화

### 1.1 과도 포아송–드리프트-확산–SRH 트랩 연립 DAE 시스템

각 실리콘 제어체적 $\Omega_i$에서 상태변수 $(\psi_i, n_i, p_i, \lbrace f_{t,m,i}\rbrace )$는 다음 미분-대수 방정식(DAE)을 만족합니다 [1, 2]:

1. **포아송 방정식 (대수 제약):**
   ```math
   \sum_{j \sim i} \frac{\varepsilon_{ij} w_{ij}}{d_{ij}} (\psi_i - \psi_j) - q \Omega_i \left( p_i - n_i + N_{\mathrm{net}, i} + \sum_m \frac{\rho_{t,m}(f_{t,m,i})}{q} \right) = 0
   ```
   여기서 억셉터형 트랩($0/-1$)은 $\rho_{t,m}/q = -N_{t,m} f_{t,m}$, 도너형 트랩($+1/0$)은 $\rho_{t,m}/q = +N_{t,m}(1 - f_{t,m})$입니다.

2. **전자·정공 연속 방정식 (Scharfetter–Gummel 유속 + 시간 미분항):**
   ```math
   \sum_{j \sim i} I_{n, i \to j} - q \Omega_i \left( R_{\mathrm{band}, i} + \sum_m U_{n,m,i} \right) - q \Omega_i \frac{dn_i}{dt} = 0
   ```
   ```math
   \sum_{j \sim i} I_{p, i \to j} + q \Omega_i \left( R_{\mathrm{band}, i} + \sum_m U_{p,m,i} \right) + q \Omega_i \frac{dp_i}{dt} = 0
   ```

3. **동적 SRH 트랩 점유율 속도 방정식 [3]:**
   ```math
   \frac{df_{t,m,i}}{dt} = c_{n,m} n_i (1 - f_{t,m,i}) - e_{n,m} f_{t,m,i} - c_{p,m} p_i f_{t,m,i} + e_{p,m} (1 - f_{t,m,i})
   ```
   여기서 $c_{n,m} = \sigma_{n,m} v_{\mathrm{th}}$, $c_{p,m} = \sigma_{p,m} v_{\mathrm{th}}$, $e_{n,m} = c_{n,m} n_{1t,m}$, $e_{p,m} = c_{p,m} p_{1t,m}$이며, 열평형 상세균형($n_{1t} p_{1t} = n_i^2$)을 정확히 만족하도록 $N_c, N_v$를 정합합니다. 각 트랩의 순 포획률은
   ```math
   U_{n,m} = N_{t,m}\big[c_{n,m} n (1 - f_{t,m}) - e_{n,m} f_{t,m}\big], \qquad U_{p,m} = N_{t,m}\big[c_{p,m} p f_{t,m} - e_{p,m}(1 - f_{t,m})\big]
   ```
   이며, $N_{t,m}\frac{df_{t,m}}{dt} = U_{n,m} - U_{p,m} = -\frac{1}{q}\frac{\partial \rho_{t,m}}{\partial t}$가 성립합니다.

### 1.2 국소 Schur 보수(Static Condensation)를 이용한 암시적 트랩 처리

각 노드의 트랩 점유율 방정식은 주어진 $(n_i, p_i)$에 대해 $f_{t,m,i}$에 **선형**이고 인접 노드와 결합하지 않습니다. 일반화된 암시적 시간 이산화 $c_t f_t^{k+1} - r_{\mathrm{hist}} = A(n,p) - B(n,p) f_t^{k+1}$ ($A = c_n n + e_p$, $B = c_n n + e_n + c_p p + e_p$)에서:
```math
f_t^{k+1} = \frac{r_{\mathrm{hist}} + A}{c_t + B}, \qquad \frac{\partial f_t^{k+1}}{\partial n} = \frac{c_n (1 - f_t^{k+1})}{c_t + B}, \qquad \frac{\partial f_t^{k+1}}{\partial p} = \frac{-c_p f_t^{k+1}}{c_t + B}
```
이 국소 소거는 (i) 희소 야코비안 크기($N_{\mathrm{nodes}} + 2 N_{\mathrm{Si}}$)를 증가시키지 않고, (ii) 대수적으로 완전 결합(fully coupled) 시스템과 동치이며, (iii) BDF1에서 모든 $\Delta t > 0$에 대해 $f_t \in [0, 1]$ 유계성과 $\Delta t \to \infty$ 정상상태 극한($f_t \to A/B$)을 보장합니다.

### 1.3 시간 적분기: BDF1 및 TR-BDF2 (Bank et al. 1985)

* **BDF1 (Backward Euler, 1차 L-안정):** $c_t = 1/h$, $r_{\mathrm{hist}} = y_k / h$.
* **TR-BDF2 (2차 L-안정, Bank et al. [1]):** $\gamma = 2 - \sqrt{2} \approx 0.5858$를 사용하여:
  1. **1단계 (Trapezoidal, $t_k \to t_k + \gamma h$):** $\frac{2}{\gamma h}(y_{k+\gamma} - y_k) - y'_k = y'_{k+\gamma}$
  2. **2단계 (BDF2, $(t_k, t_{k+\gamma}) \to t_k + h$):** $\frac{2-\gamma}{(1-\gamma)h} y_{k+1} - \frac{1}{\gamma(1-\gamma)h} y_{k+\gamma} + \frac{1-\gamma}{\gamma h} y_k = y'_{k+1}$

  $\gamma = 2 - \sqrt{2}$에서 두 단계의 야코비안 시간계수 $\frac{2}{\gamma h} = \frac{2-\gamma}{(1-\gamma)h}$가 일치합니다. 국소 절단 오차(LTE)는 Bank et al. (1985) 식 (28)의 3점 도함수 추정량으로 계산합니다:
  ```math
  \mathrm{LTE}_{k+1} = \frac{3\gamma^2 - 4\gamma + 2}{6(2-\gamma)} h \left(\frac{1}{\gamma} y'_k - \frac{1}{\gamma(1-\gamma)} y'_{k+\gamma} + \frac{1}{1-\gamma} y'_{k+1}\right)
  ```
  정규화 RMS 오차 $e$에 따라 시간 간격 $h$를 적응 제어($h_{\mathrm{next}} = h \cdot 0.9\, e^{-1/(p+1)}$)하고, 파형 절점(breakpoint)에 정확히 정렬합니다.

### 1.4 변위전류 및 이산 KCL 보존

각 전극 $c$의 이산 가우스 법칙 전하는 $Q_c(t) = W \sum_{u \in c} \sum_{v \sim u} \frac{\varepsilon_{uv} w_{uv}}{d_{uv}} (\psi_u - \psi_v)$이며, 변위전류 $I_{\mathrm{disp}, c}$를 시간 적분기와 동일한 차분 연산자(BDF1 또는 BDF2)로 평가하면 모든 시간 스텝에서
```math
\sum_{c} \left( I_{\mathrm{cond}, c}(t_k) + I_{\mathrm{disp}, c}(t_k) \right) = 0
```
이 기계 정밀도($\sim 10^{-12}$ A)로 정확히 성립합니다.

---

## 2. AC 소신호 어드미턴스 해석 (Laux 1985)

수렴된 DC 동작점 $(\psi_0, n_0, p_0)$ 주위에서 정현파 섭동 $\tilde{x} e^{j\omega t}$를 선형화하여 복소 연립방정식
```math
(J_{\mathrm{DC}} + j \omega M)\,\delta x = b_{\mathrm{port}}
```
을 풉니다 [4]. MOS 커패시터의 강반전·초저주파 영역에서 발생하는 $10^{17}$ 이상의 조건수 악화를 피하기 위해, **준페르미 전위 섭동 변수** $(\delta\psi, \delta\phi_n, \delta\phi_p)$ ($\delta n = \frac{n_0}{V_T}(\delta\psi - \delta\phi_n)$, $\delta p = \frac{p_0}{V_T}(\delta\phi_p - \delta\psi)$)를 채택하여 열평형 Scharfetter–Gummel 드리프트-확산 항을 해석적으로 상쇄합니다.

각 포트 $k$에 단위 여기 $\delta V_k = 1\text{ V}$를 인가하여 얻은 복소 어드미턴스 행렬은
```math
Y_{ik}(\omega) = \frac{\tilde{I}_{\mathrm{cond}, i} + j\omega \tilde{Q}_i}{\tilde{V}_k} = G_{ik}(\omega) + j\omega C_{ik}(\omega)
```
이며, 이로부터 MOS-C의 저주파(LF)/고주파(HF) $C$–$V$ 곡선 [5, 6] 및 MOSFET 단락 전류이득 $|h_{21}(f)| = |Y_{dg}(f)/Y_{gg}(f)|$과 차단주파수 $f_T$를 직접 추출합니다.

---

## 3. Deck 문법 및 실행

`.otd` 디바이스 덱의 `Terminal`, `Traps`, `Sequence` 블록에서 과도 및 AC 해석을 지원합니다 (예제: `decks/mos_transient.otd`, `decks/diode_recovery.otd`, `decks/mos_ac_cv.otd`):

```text
Terminal {
    source { bias = 0.0 }
    drain  { bias = 0.05 }
    gate   { bias = 0.0, waveform = "ramp", v_start = 0.0, v_end = 1.2, t_start = 0.0, t_end = 1.0e-9 }
    bulk   { bias = 0.0 }
}

Traps {
    e_trap { kind = "acceptor", conc = 1.0e15, energy_eV = 0.35, ref = "Ec", sigma_n = 1.0e-15, sigma_p = 1.0e-18 }
}

Sequence {
    Equilibrium { Poisson }
    Bias(terminal="drain", value=0.05)
    Transient(method="tr_bdf2", t_start=0.0, t_end=1.0e-6, dt_init=1.0e-12, dt_max=5.0e-8) {
        Coupled { Poisson Electron Hole }
    }
}
```

triage 픽스처 `mos_transient/Tr_des.cmd`의 평면 n-MOSFET 과도 해석($V_d = 0.05\text{ V}$, $t \in [0, 1\,\mu\mathrm{s}]$, Canali + SRH + Auger)은 `decks/mos_transient.otd`로 라이선스 없이 약 1.4초 내에 수렴합니다.

---

## 4. 검증 결과 요약

재현 스크립트: `uv run --extra dev python scripts/run_transient_validation.py`
출력 경로: `results/transient_validation/` (SciencePlots `['science', 'ieee']`, 300 DPI)

| 검증 항목 | SimTCAD 결과 | 해석적 기준값 / 문헌 | 오차 / 비고 | 그림 |
| :--- | :--- | :--- | :--- | :--- |
| n-MOSFET 게이트 램프 ($0 \to 1.2\text{ V}$, $V_d = 0.05\text{ V}$) | $\max|\sum I_c| = 1.14 \times 10^{-12}\text{ A}$<br>$\int I_{\mathrm{disp},g}\,dt = 19.119\text{ pC/cm}$<br>$I_d(t_{\mathrm{end}}) = 42.0506\text{ mA/cm}$ | KCL $= 0$<br>$\Delta Q_g = 19.125\text{ pC/cm}$<br>$I_{d,\mathrm{DC}} = 42.0506\text{ mA/cm}$ | 이산 KCL 기계정밀도<br>전하보존 오차 **0.030%**<br>정상상태 일치 **0.0000%** | `fig2_mosfet_gate_step.png` |
| SRH 전자 트랩 열방출 ($E_c - 0.35\text{ eV}$) | TR-BDF2: $\tau = 3.0850\,\mu\mathrm{s}$<br>BDF1: $\tau = 3.1532\,\mu\mathrm{s}$ | 해석해 $\tau = 1/e_n = 3.0878\,\mu\mathrm{s}$ [3] | TR-BDF2 오차 **0.092%** ($\max|\Delta f_t| = 2.8\times 10^{-4}$)<br>BDF1 오차 2.12% | `fig3_trap_emission_transient.png` |
| 2D MOS 커패시터 LF/HF $C$–$V$ ($t_{\mathrm{ox}}=15\text{ nm}$, $N_A=10^{17}$) | LF ($10^{-4}\text{ Hz}$), HF ($1\text{ MHz}$) | Poisson–Boltzmann / 공핍 해석해 [5, 6] | LF 최대오차 **1.71%**<br>HF 최대오차 **0.66%** | `fig4_mosc_cv.png` |

![MOSFET 게이트 램프와 전하 보존](../figures/transient/fig2_mosfet_gate_step.png)

![해석해와 비교한 SRH 트랩 방출](../figures/transient/fig3_trap_emission_transient.png)

![해석해와 비교한 2D MOS 커패시터의 저주파 및 고주파 C–V 특성](../figures/transient/fig4_mosc_cv.png)

---

## 5. 현재 한계 및 향후 과제

1. **외부 회로 결합(Mixed-Mode):** 현재는 이상적인 전압원 파형(constant/ramp/pulse/PWL) 구동만 지원하며, 외부 직렬 저항·인덕턴스($R_{\mathrm{ext}}, L_{\mathrm{ext}}$)를 포함하는 SPICE 혼합모드(mixed-mode) 회로는 추후 추가 예정입니다.
2. **트랩 물리 확장:** 현재는 벌크 SRH 포획/방출 모델(`TrapSpec`)을 구현했으며, `main` 브랜치의 이종접합(AlGaN/GaN) 및 계면/표면 트랩(`SurfaceTrap`), Poole–Frenkel 전계 증강 방출, 트랩 보조 터널링(TAT)은 `main` 병합 후 연동할 수 있도록 동일한 인터페이스(`kind`, `conc`, `energy_eV`, `ref`, `sigma_n`, `sigma_p`)를 유지했습니다.
3. **고속/대규모 메시:** 현재 AC 해석은 `scipy.sparse.linalg.splu`(SuperLU)를 사용하며, 향후 Rust 코어 및 GPU 희소 솔버 연동으로 확장 가능합니다.

---

## 참고문헌

1. R. E. Bank, W. M. Coughran, W. Fichtner, E. H. Grosse, D. J. Rose, and R. K. Smith, *"Transient Simulation of Silicon Devices and Circuits,"* IEEE Trans. Electron Devices, vol. ED-32, no. 10, pp. 1992–2007, Oct. 1985.
2. S. Selberherr, *"Analysis and Simulation of Semiconductor Devices,"* Springer-Verlag, Wien, 1984.
3. W. Shockley and W. T. Read, *"Statistics of the Recombinations of Holes and Electrons,"* Phys. Rev., vol. 87, no. 5, pp. 835–842, Sept. 1952.
4. S. E. Laux, *"Techniques for Small-Signal Analysis of Semiconductor Devices,"* IEEE Trans. Electron Devices, vol. ED-32, no. 10, pp. 2028–2037, Oct. 1985.
5. S. M. Sze and K. K. Ng, *"Physics of Semiconductor Devices,"* 3rd ed., Wiley, 2007, Ch. 4.
6. E. H. Nicollian and J. R. Brews, *"MOS (Metal Oxide Semiconductor) Physics and Technology,"* Wiley, 1982.
7. R. H. Kingston, *"Switching Time in Junction Diodes and Junction Transistors,"* Proc. IRE, vol. 42, no. 5, pp. 829–834, May 1954.
