# GaN 전력 HEMT 설계: 필드 플레이트, p-GaN 게이트, 동적 Ron

AlGaN/GaN HEMT 모델([gan_hemt_ko.md](gan_hemt_ko.md)) 위에 추가한 전력 GaN 설계 기능을 정리합니다.
검증은 공개(오픈액세스) 문헌만 사용하고, `polarization_scale = 1.0`을 포함한 물리 파라미터는 맞추기 위해 조정하지 않았습니다.
기준을 만족하지 못한 비교는 이 문서에 넣지 않고 `results/unvalidated/`(git 제외)에만 보관합니다.

## 1. 기능

| 기능 | 위치 | 설명 |
|---|---|---|
| 다층 패시베이션 (예: SiO2 + Si3N4) | `geom/fieldplate.py`의 `PassivationSpec.y_bottom_nm` | 유전체 층마다 시작 높이를 지정 |
| 게이트·소스·게이트+소스 복합 필드 플레이트 | `geom/fieldplate.py`, `device/gan_power.py` | 플레이트 금속이 해당 단자와 같은 전위 |
| 오프상태 항복 스윕 | `device/gan_power.py`의 `sweep_gan_hemt_breakdown` | 전자 준페르미 준위를 나눈 2D 비선형 푸아송 + GaN 충돌이온화 적분, 저전압 Ron과 BFOM 계산 |
| C, Fe, C/Fe 버퍼 억셉터 트랩 | `geom/mesh2d.py`의 `buffer_doping_kind` | C_N: Ev + 0.90 eV, Fe_Ga: Ec - 0.60 eV |
| 동적 Ron 펄스 | `device/gan_power.py`의 `run_dynamic_ron_pulse` | 오프상태 스트레스 후 트랩에 잡힌 전하를 고정한 채 턴온 |
| 쇼트키 p-GaN 게이트 전류 | `device/solver2d.py`의 `schottky_model = "thermionic_tunneling"` | 열이온 방출 + WKB 터널링 + 이미지 힘 장벽 감소. p-GaN 홀을 게이트와 연결 |
| Mg 활성화율과 수직 Mg 분포 | `geom/mesh2d.py`의 `mg_activation_fraction`, `mg_profile="table"`, `mg_outdiffusion_decay_nm` | SIMS 형태의 Mg 깊이 표를 넣고, p-GaN 아래로의 외부확산도 표현 |
| 설계 프리셋 | `design_presets.py`의 `gan_power_fp_hemt`, `gan_power_pgan_hemt` | `(mesh, info)` 반환 |
| 최적화 | `ai/design_agent.py` | 게이트 필드 플레이트 길이, 패시베이션 두께, L_gd를 바꿔 Ron 제한 아래 항복전압을 높임 |

## 2. 사용 예

```python
from simtcad.design_presets import gan_power_fp_hemt

mesh, info = gan_power_fp_hemt(L_gd_um=8.0, L_gfp_um=2.0, t_pass_nm=150.0)
```

```bash
PYTHONPATH=src python examples/design_gan_power_fp.py
```

## 3. 검증 상태 (직관적 요약)

이번 단계에서 아래 측정 데이터와 새로 일치한 정량 결과는 없어서, 비교 그림은 공개하지 않았습니다.

- **필드 플레이트 항복 (Shi 외, Micromachines 2022, 측정):** 미검증. 필드 플레이트가 없는 소자는 측정보다 낮은 전압에서 항복하고, 필드 플레이트가 있는 소자는 스윕 상한까지 항복 조건에 도달하지 않았습니다. 논문 소자는 깊이가 적히지 않은 게이트 트렌치 식각 후 게이트를 만들었고, 측정 Vth(-3.9 V)가 공칭 구조의 계산값보다 훨씬 덜 음수라서 리세스 게이트일 가능성이 큽니다.
- **쇼트키 p-GaN 게이트 (Chen 2026, Electronics 2026, 측정):** 미검증. 이상적인 Ni/p-GaN 쇼트키 장벽은 홀 장벽이 크고, 실제 계면의 페르미 준위 피닝은 모델에 없습니다. 음의 게이트 전압에서 수렴하지 않는 점도 남아 있습니다.
- **오믹 p-GaN 게이트 (Electronics 2026, 측정):** 미검증. 계산 Vth가 측정 1.6-1.7 V보다 크게 낮고, 활성 Mg 농도가 논문에 없습니다.
- **동적 Ron (Chang 2025, 측정):** 미검증. DC Ron은 측정과 비슷한 크기지만, 동적/DC 비율이 거의 1이라 측정값 1.27-1.44에 못 미칩니다. 핫일렉트론의 버퍼 주입과 표면 트랩에 의한 가상 게이트 효과가 빠져 있습니다.

이어서 버퍼 바닥을 띄운 필드 플레이트 스윕, 공개된 해석적 필드 플레이트 모델, 쇼트키 p-GaN 전달 곡선의 이력 의존성도 확인했지만 정량적으로 일치한 결과는 없었습니다. 수치와 원인은 results/unvalidated/gan_power/에만 보관합니다.

이후 Ozbek & Baliga(2011) GaN 이온화 계수를 쓰고 네 구조의 기판 경계조건을 하나로 통일해 필드 플레이트 항복을 다시 계산했지만, 측정값과 측정된 순서를 일관되게 재현하지 못해 필드 플레이트 항복은 미검증으로 둡니다. p-GaN 게이트 문턱전압과 동적 온저항도 미검증입니다. GaN 전력 소자 비교 그림과 단면 그림은 공개하지 않습니다.

## 4. 확보하면 좋은 유료 문헌

- Karmalkar & Mishra, IEEE TED 48, 1515 (2001), doi:10.1109/16.936500 (필드 플레이트 항복)
- Karmalkar & Mishra, Solid-State Electron. 45, 1645 (2001), doi:10.1016/S0038-1101(01)00158-7 (계단형 절연막 필드 플레이트)
- Uemoto 외, IEEE TED 54, 3393 (2007), doi:10.1109/TED.2007.908601 (GIT p형 게이트)
