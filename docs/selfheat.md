# 자기발열과 채널 열저항

## 1. 모델

정상 상태 격자 열전도 방정식 $-\nabla\cdot(\kappa(T)\nabla T)=H$를 유한체적법으로 푼다.
열전도도는 $\kappa(T)=\kappa_{300}(T/300)^{-\alpha}$이며, GaN/기판 계면의 열경계저항(TBR)은 계면 온도 불연속으로 표현한다.
아래쪽은 300 K, 나머지 외곽 경계는 단열 조건이다.

| 재료 | $\kappa_{300}$ (W/m·K) | $\alpha$ |
|---|---:|---:|
| GaN | 200 | 1.2 |
| AlGaN | 30 | 1.2 |
| 4H-SiC | 330 | 1.2 |
| Si | 148 | 1.3 |
| 사파이어 | 35 | 1.0 |

채널 열저항은 $R_{th}=(T_{peak}-300\,\mathrm{K})/P$이고, $P$는 게이트 폭당 전력(W/mm)이므로 단위는 K·mm/W이다.

## 2. 해석해 검증

| 검증 | 조건 | 결과 | 기준값 태그 및 출처 |
|---|---|---|---|
| 균일 발열이 있는 단일층 | GaN 10 µm, $H=10^8$ W/cm³, 상수/온도 의존 열전도도, Dirichlet 및 Robin 하부 경계 | 최대 상대오차 ≤ 2.0×10⁻¹³ | **analytic**: $\Delta T=H(Ly-y^2/2)/\kappa$ 및 Kirchhoff 변환. [`scripts/validate_selfheat.py`](../scripts/validate_selfheat.py) `slab()` |
| 다층 + TBR | GaN 2 µm / SiC 100 µm, 열유속 5×10⁴ W/cm², TBR 0 또는 3.3×10⁻⁸ m²·K/W | 최대 상대오차 ≈ 4.9×10⁻¹² | **analytic**: 층별 직렬 열저항과 계면 온도 차 $q\,TBR$. 같은 스크립트의 `multilayer()` |
| 2차원 열 확산 | SiC 폭 200 µm, 두께 100 µm, 1 µm 열원, 10 W/mm, 상수 열전도도 | 최대 온도 상승 오차 −1.1% | **analytic**: 측면 단열·하부 등온 경계의 Fourier 코사인 급수. 같은 스크립트의 `spreading()` |

![1차원 해석해](figures/selfheat/slab_1d_analytic.png)
![2차원 열 확산](figures/selfheat/spreading_2d_series.png)

## 3. 라만 열측정 문헌과의 비교

논문에 보고된 소자 치수를 사용한 3차원 열 전용 계산이다. 게이트 폭 방향의 열 확산을 포함하며, 채널 상부에 균일한 열원을 주었다. 측정 온도에 맞춰 조정한 파라미터는 없다. 상대오차 20% 이내인 최고 온도 기준 비교만 싣는다.

| 기판 | 전력 (W/mm) | 계산 $R_{th}$ (K·mm/W) | 문헌 $R_{th}$ (K·mm/W) | 상대오차 | 태그 및 출처 |
|---|---:|---:|---:|---:|---|
| 4H-SiC | 10 | 3.40 | 3.06 ± 0.07 | +11.1% | **measured**: Shoemaker et al., IEEE TED 70, 5036 (2023), [10.1109/TED.2023.3303125](https://doi.org/10.1109/TED.2023.3303125), Fig. 7(a) 및 본문, Fig. 6 |
| Si | 10.6 | 12.98 | 11.70 | +11.0% | **measured**: Mohanty et al., Sci. Rep. 9, 19691 (2019), [10.1038/s41598-019-56292-3](https://doi.org/10.1038/s41598-019-56292-3), Fig. 4(c) 및 본문 |

문헌의 $R_{th}$는 논문에 보고된 온도 상승을 전력 밀도로 나누어 구했다. SiC는 30.6 ± 0.7 K, Si는 트렌치가 없는 소자의 124 K이다.

![라만 측정과의 비교](figures/selfheat/rth_raman_comparison.png)

### 소자 조건과 차이

- **SiC (Shoemaker 2023):** 게이트가 없는 GaN/4H-SiC TLM 구조이다. 채널 길이 20 µm, 폭 100 µm, GaN 1314 nm, AlN 핵생성층 30 nm, SiC 기판 100 µm이다. 10 W/mm 측정점과 같은 전력으로 계산했다. 계산에서는 GaN과 AlN을 1.344 µm의 GaN 층으로 근사했다. TBR은 같은 논문의 FDTR로 독립적으로 구한 TBC 하한 300 MW/m²·K의 역수(3.33×10⁻⁹ m²·K/W)를 썼다. 논문에 칩의 횡방향 치수가 없어 404.4 × 500 µm로 가정했다. 표면 polyamide 층은 생략했다. 이 결과는 열원이 넓게 분포한 구조에 대한 것이며, 게이트 쪽으로 열이 집중된 SiC HEMT의 값을 직접 검증한 것은 아니다.
- **Si (Mohanty 2019):** AlGaN/GaN-on-Si HEMT로, 게이트 길이 3 µm, 게이트 폭 180 µm, 소스–게이트 5 µm, 게이트–드레인 10 µm이다. AlN/GaN 버퍼 4.5 µm, Si 기판 150 µm이고, $V_{GS}=0$ V, $V_{DS}=20$ V에서 약 10.6 W/mm를 소모했다. 계산에서는 열원을 게이트 길이 3 µm에 주고 버퍼 전체를 GaN으로, AlGaN 장벽은 생략했다. TBR은 3.3×10⁻⁸ m²·K/W이다(**measured**, Sarua et al., IEEE TED 54, 3152 (2007), [10.1109/TED.2007.908874](https://doi.org/10.1109/TED.2007.908874), Abstract). 실제 시료는 2 cm × 2 cm이며 계산 영역은 2 mm × 2 mm이다. 측정은 게이트–드레인 사이의 1.3 µm 레이저 범위에서 한 체적 평균이고, 계산값은 최고 온도이다. 논문도 실제 채널 온도가 라만 신호보다 높을 수 있다고 설명한다.
- **공통:** 두 논문은 서로 다른 소자이므로 표의 두 행을 동일 구조에서 기판만 바꾼 비교로 해석하면 안 된다. 3차원 솔버는 균일 발열 다층 구조의 해석해로 확인했지만, 이 3차원 소자의 격자 수렴성은 별도로 평가하지 않았다.

### 기판에 따른 열저항 순서

동일한 기본 AlGaN/GaN 소자에 1 µm 열원과 5 W/mm를 준 2차원 계산에서, 기판 두께 100 µm와 350 µm 모두 $R_{th}$가 **SiC < Si < 사파이어** 순이었다. Kuball et al.의 마이크로 라만 측정에서도 SiC 소자의 열저항이 사파이어 소자보다 낮았다(**measured**: Kuball et al., IEEE Electron Device Lett. 23, 7 (2002), [10.1109/55.974795](https://doi.org/10.1109/55.974795), Abstract). 이 순서는 정성적인 일치만 확인한 것이다. 위의 서로 다른 세 기판에 대한 개별 측정값도 같은 순서이며, 사파이어 값은 Kuball 측정을 수록한 Freeman and Mueller, NASA/TM-2008-215444 (2008), Sec. V, Table 2를 참조했다.

## 4. 미검증 기능

- 2차원 소자 형상에 대한 채널 열저항의 정량값과 사파이어 기판의 정량값은 현재 결과물에서 제외했다. 특히 게이트 폭이 기판 두께와 비슷한 소자는 2차원 계산이 폭 방향 열 확산을 무시한다.
- `ElectrothermalDevice`의 전기–열 연성 Id–Vd 계산은 코드로 유지하지만 문헌 대비 **미검증**이다. 연성 계산이 수렴하지 않으면 수렴 실패를 보고한다.
- 미검증 결과를 직접 생성하려면 아래의 별도 명령을 사용한다. 출력은 git에서 제외된 `results/selfheat_unvalidated/`에 저장된다.

## 5. 실행

```bash
OMP_NUM_THREADS=1 PYTHONPATH=src python scripts/validate_selfheat.py
OMP_NUM_THREADS=1 PYTHONPATH=src python scripts/selfheat_raman.py
OMP_NUM_THREADS=1 PYTHONPATH=src python -m pytest -q tests/test_thermal.py tests/test_thermal_raman.py

# 미검증: 기판별 2차원 열저항, 연성 Id–Vd
OMP_NUM_THREADS=1 PYTHONPATH=src python scripts/validate_selfheat.py rth
OMP_NUM_THREADS=1 PYTHONPATH=src python scripts/selfheat_hemt_iv.py sic
```

전체 비교 자료를 저장소 밖에 남기려면 `scripts/selfheat_raman.py --full-output /path/full.json`을 사용한다.

## English summary

The lattice heat solver agrees with analytic solutions for a uniformly heated slab (Dirichlet and Robin boundaries) and for a multilayer stack with thermal boundary resistance, with relative errors of at most about 5×10⁻¹². Two-dimensional heat spreading agrees with a Fourier series to within 1.1%. These references are tagged **analytic**.

Finite-width 3D thermal calculations, using the device geometries and power densities reported in the source papers, give peak channel thermal resistances of 3.40 K·mm/W for a GaN-on-SiC TLM structure at 10 W/mm and 12.98 K·mm/W for an AlGaN/GaN-on-Si HEMT at 10.6 W/mm. The corresponding Raman measurements (**measured**) are 3.06 ± 0.07 K·mm/W (Shoemaker et al. 2023, doi:10.1109/TED.2023.3303125, Fig. 7(a)) and 11.70 K·mm/W (Mohanty et al. 2019, doi:10.1038/s41598-019-56292-3, Fig. 4(c)), giving differences of +11.1% and +11.0%. No thermal parameter was fitted to these channel temperatures. The ordering SiC < Si < sapphire agrees qualitatively with Raman measurements (Kuball et al. 2002 and the papers above). Quantitative 2D channel thermal resistances, sapphire results, and coupled electrothermal I–V curves are not included as validated results.
