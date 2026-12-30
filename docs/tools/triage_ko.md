# SimTCAD 라이선스 분류(triage) 도구

[English](triage.md) | **한국어**

commercial TCAD workbench 프로젝트나 덱 폴더를 읽어서, **SimTCAD로 돌릴 수 있는 실행은 SimTCAD로 돌리고, 정말 상용(commercial TCAD) 라이선스가 필요한 실행만 이유와 함께 골라내는** 도구입니다.

> commercial TCAD 입력 파일의 블록 구조만 읽어 상호운용을 위한 분류를 합니다. 상용 코드나 매뉴얼 문구는 사용하지 않았습니다.

## 사용법

~~~bash
# 분류만 (기본, dry-run): 변환 덱까지 만들고 보고서는 쓰지만 시뮬레이션은 하지 않음
simtcad triage ./tcad_projects -o triage_out

# SimTCAD로 돌릴 수 있는 실행을 실제로 계산 (병렬 4개, 실행당 제한 600초)
simtcad triage ./tcad_projects --run --jobs 4 --timeout 600 -o triage_out
~~~

입력은 TCAD project 프로젝트 하나, 여러 프로젝트가 들어 있는 폴더(예: TCAD project database), 또는 흩어진 덱 파일/폴더가 될 수 있습니다.

## 처리 흐름

1. **스캔** (triage/deck_project.py): gtree.dat가 있으면 툴 체인과 실험 트리를 읽어 노드별 파라미터를 복원하고, 툴 템플릿(label_des.cmd, label_dvs.cmd, label_fps.cmd)에 @param@ / @<식>@ 치환을 적용합니다. 전처리된 pp<N>_*.cmd가 있으면 그것을 우선 사용합니다. gtree.dat가 없으면 폴더의 덱과 n<N>_des.log/.plt 결과를 묶습니다. 결과 파일(.plt/.tdr), 로그의 성공 여부와 wallclock 시간도 함께 읽습니다.
2. **특징 추출** (triage/deck_device.py): File/Electrode/Physics/Math/Solve/System 블록에서 방정식, 이동도·재결합 모델, 트랩, 분극, 이종계면, 불완전 이온화, 터널링, 양자 보정, 자기발열, 광학, 해석 종류(Quasistationary/Transient/ACCoupled), 접촉 종류(쇼트키 등), 혼합모드를 뽑습니다. 구조 편집 파일에서는 2D/3D 여부와 재료를 확인하고, 공정 파일에서는 공정 단계를 확인합니다.
3. **기능 지원표** (triage/capabilities.py): 특징마다 supported / approximated / unsupported를 정합니다.
4. **판정** (triage/decide.py): 아래 분류 중 하나를 붙입니다.
5. **변환·실행** (triage/convert.py, triage/runner.py): SimTCAD 대상 실행을 TOML 덱으로 바꾸고, --run이면 프로세스 풀로 돌립니다. 변환 실패, 시간 초과, 수렴 실패는 "SimTCAD 실패: …" 이유와 함께 UNSUPPORTED로 올립니다.
6. **보정 비교** (triage/calibrate.py): 같은 실행에 commercial TCAD .plt가 있으면 Vth(정전류법), SS, Ion/Ioff 비, 로그 전류 RMS 오차(decade)를 비교해 신뢰도(high/medium/low)를 기록합니다.
7. **보고서** (triage/report.py): 한국어 Markdown/HTML(Plotly 막대그래프), CSV, JSON, 라이선스 필요 목록 배치 파일.

## 분류

| 분류 | 뜻 |
|---|---|
| RUN_SIMTCAD | 모든 특징을 SimTCAD가 지원 |
| RUN_SIMTCAD_WITH_CAVEAT | 근사 모델로 실행 가능(예: Lombardi 표면 이동도 미반영, Fermi 통계 대신 Boltzmann, 구조 파라미터를 찾지 못해 기본값 사용) |
| UNSUPPORTED | 지원하지 않는 물리가 있거나 SimTCAD 실행이 실패함. 막는 특징, 필요한 라이선스 feature, 이유를 기록 |
| HAVE_RESULT | 라이선스가 필요한 조건이지만 같은 조건의 commercial TCAD 결과(.plt)가 이미 있어 다시 돌릴 필요가 없음 |
| STRUCTURE_ONLY | structure editor 구조 | 라이선스 판단에서 제외 | 버린 게 아니라, 형상만 만드는 노드라서 SimTCAD가 소자 실행의 구조 입력으로 읽음 |

중복 정리: 치환 후 덱이 완전히 같으면 대표 하나만 계산하고 나머지는 duplicate_of로 연결합니다. 숫자만 다른 덱(같은 물리, 다른 파라미터)은 physics_group으로 묶어 배치 크기를 기록합니다.

## 기능 지원표

| 기능 | 상태 | 비고 |
|---|---|---|
| Poisson + 전자/정공 연속방정식, 준정상 DC 스윕 | supported | |
| 이동도: 일정, 도핑 의존(Caughey-Thomas), 고전기장 포화(Canali) | supported | |
| 이동도: Lombardi/Enormal, IALMob, PhuMob 등 | approximated | 표면 산란 저하 미반영 |
| SRH, Auger 재결합 | supported | 도핑/온도 의존 수명은 근사 |
| 분극 전하, 이종계면 열전자 방출, 트랩(정상상태), 불완전 이온화, 쇼트키 접촉, AlGaN 몰분율 | supported | [GaN HEMT](../models/gan_hemt_ko.md) 참고 |
| Fermi-Dirac 통계, 밴드갭 축소 | approximated | Boltzmann, BGN 미반영 |
| 과도 해석, 트랩 동역학, AC 소신호 | supported | [과도 해석](../models/transient_ko.md) 참고 |
| 충돌 이온화(항복), 밴드간 터널링, 트랩 보조 터널링, 게이트 터널링 | supported | [항복](../models/breakdown_ko.md), [터널링](../models/tunneling_ko.md) 참고. 검증 상태는 모델별 문서에 있음 |
| 자기발열 / 열 전극 | 개발 중 | 격자 열방정식은 구현됨. 전기-열 결합은 아직 미검증 |
| 광생성 | 개발 중 | 태양전지·LED용 박막 광학과 광생성 |
| Hydrodynamic 수송, 양자 보정, 방사선 효과 | unsupported | 로드맵 |
| 혼합모드 회로, 전류/전하 경계 전극 | unsupported | 로드맵 (회로 결합은 DTCO 계획에 포함) |
| 3D 소자 해석 | supported | [3D 솔버](../models/solver3d_ko.md) 참고. 3D 공정 시뮬레이션은 미지원 |
| 공정 덱 공정 시뮬레이션 | 일부 지원 | 1D/2D 이온주입·확산·산화와 표준 공정 덱 일부([공정](../models/process_ko.md) 참고). 3D 공정과 식각·증착 형상은 미지원 |
| structure editor 구조 | 판단 제외 | 소자 실행의 구조 입력으로만 사용 |

GaN 판정: 분류는 GaN 기능을 supported로 봅니다. 다만 설치된 코드에 GaN 솔버가 없으면(병합 전) dry-run에서는 "변환 보류"로 표시하고, --run에서는 실행할 수 없으므로 UNSUPPORTED로 올립니다. 병합 후에는 자동으로 변환·실행됩니다.

## 라이선스 시간 추정

- 실행별 commercial TCAD 시간은 로그의 wallclock time(없으면 .sta)을 쓰고, 없으면 로그가 있는 실행들의 평균(그것도 없으면 1800초)을 씁니다.
- "SimTCAD로 대체 가능한 시간"은 RUN_SIMTCAD와 RUN_SIMTCAD_WITH_CAVEAT 실행의 시간 합입니다.
- 라이선스 필요 목록은 feature별로 seat-hours와 보유 seat 수로 나눈 대기 시간을 보여 줍니다. 기본 seat 수는 device, hetero, traps, parallel 각 1, structure 3입니다.
- 우선순위: SimTCAD가 실패한 실행 먼저, 그다음 같은 물리 배치가 큰 것, 짧은 실행 순입니다.

## 출력 파일

| 파일 | 내용 |
|---|---|
| triage_report_ko.md / .html | 한국어 보고서 |
| triage_runs.csv / .json | 실행별 분류, 이유, 변환 덱, 실행 결과, 보정 결과 |
| unsupported_queue.sh | 라이선스 필요 실행을 우선순위 순으로 적은 목록(명령은 echo로 보여 주기만 함) |
| decks/*.toml | 변환된 SimTCAD 덱 |
| runs/ | --run 실행 결과 |

## tcadctl 연동

스캐너는 tcadctl과 독립적으로 동작합니다. tcadctl의 인덱스를 쓰고 싶으면 triage.deck_project.Run 객체 목록을 만들어 run_triage(opts, runs=...)에 넘기면 됩니다(RunIndex 프로토콜).

## 한계

- 구조 변환은 템플릿 기반입니다. SimTCAD는 다이오드, 평면 MOSFET, 공핍형/p-GaN 게이트 HEMT 템플릿만 만들 수 있어서, 필드 플레이트나 리세스 같은 임의 형상은 템플릿으로 근사되거나 변환에 실패합니다.
- 구조 파라미터(tox, Lg, 도핑)는 TCAD project 파라미터 이름과 구조 편집 파일의 define에서 추정합니다. 찾지 못하면 기본값을 쓰고 주의 표시를 붙입니다. 실제 형상과 다를 수 있으므로 보정 비교 결과를 확인하세요.
- 여러 전극을 차례로 스윕하는 덱은 마지막 스윕만 재현하고 나머지는 최종 바이어스로 고정합니다.
- 덱 문법 해석은 일반적인 블록 구조 기준입니다. Tcl 변수나 조건문으로 물리가 바뀌는 덱은 완전히 해석하지 못할 수 있고, 모르는 키워드는 보수적으로 근사로 처리합니다.
- 실제 연구실 TCAD project database로 검증하기 전까지는 합성 예제로만 시험했습니다.
