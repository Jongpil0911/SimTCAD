# SimTCAD 문서

[English](README.md) | **한국어**

## design/ — 프로젝트 설계와 계획 (순서대로 읽기)
- [01. SimTCAD 프로젝트 개요 (Overview)](design/01_overview_ko.md)
- [02. 시스템 아키텍처 (Architecture)](design/02_architecture_ko.md)
- [03. 3~5년 개발 로드맵 (3–5 Year Roadmap)](design/03_roadmap_ko.md)
- [04. 검증 계획 (Validation Plan)](design/04_validation_plan_ko.md)
- [05. TCAD 도구 기능 비교 매트릭스 (Feature Matrix)](design/05_feature_matrix_ko.md)
- [06. AI Design Agent 및 ML 대리모델 연구 전략 (AI & ML Surrogate)](design/06_ai_ml_surrogate_ko.md)
- [07. SimTCAD 네이티브 커맨드 덱 문법 (Command Deck Format)](design/07_command_deck_format_ko.md)
- [08. SimTCAD 다중 언어 아키텍처 (Rust · C ABI · Python · TypeScript)](design/08_language_architecture_ko.md)

## models/ — 물리 모델: 식, 검증, 사용법, 한계
- [충돌 이온화와 항복전압](models/breakdown_ko.md)
- [SimTCAD Fermi–Dirac 캐리어 통계 모델 (`statistics = "fermi"`)](models/fermi_dirac_ko.md)
- [AlGaN/GaN HEMT 물리 모델 (SimTCAD)](models/gan_hemt_ko.md)
- [SimTCAD 공정 시뮬레이션 모듈 (`simtcad.fab`)](models/process_ko.md)
- [SimTCAD 3D 소자 솔버 (DeviceSolver3D)](models/solver3d_ko.md)
- [SimTCAD 과도 해석(Transient), 트랩 동역학 및 AC 소신호 해석](models/transient_ko.md)
- [밴드 간 터널링, 트랩 보조 터널링과 게이트 터널링](models/tunneling_ko.md)
- [비휘발성 메모리 셀 설계와 문헌 검증](models/memory_ko.md)
- [4H-SiC 전력 소자](models/sic_power_ko.md)
- [GaN 전력 HEMT 설계](models/gan_power_ko.md)
- [자기발열과 채널 열저항](selfheat.md)
- [Hydrodynamic (에너지 균형) 수송 모델](models/hydrodynamic_ko.md)
- [소자 신뢰성 모델 (NBTI, HCI, TDDB)](models/reliability_ko.md)
- [3D 비정렬 사면체 메쉬와 FVM 솔버](models/unstructured3d_ko.md)
- [다층 전달행렬법(TMM) 광학](models/tmm_optics_ko.md)
- [과도 격자 열해석 솔버와 패키지 RC 네트워크](models/thermal_transient_ko.md)

## tools/ — 작업 도구
- [SimTCAD 라이선스 분류(triage) 도구](tools/triage_ko.md)
- [DTCO 흐름: 소자 TCAD에서 BSIM4·ngspice 회로까지](tools/dtco_ko.md)
- [병렬 시뮬레이션 스윕](tools/parallel_ko.md)
- [DEVSIM 기능의 선택적 이식](tools/devsim_port_ko.md)
- [혼합모드 소자-회로 시뮬레이션](tools/mixed_mode_ko.md)
- [기존 TCAD 덱 호환 실행·대화형 셸·출력 형식 가이드](compat_ko.md)
- [실험계획법(DOE), 반응표면, 전역 민감도와 파레토 최적화](tools/doe_ko.md)
- [ViennaPS / ViennaLS 외부 프로세스 브리지](tools/viennaps_bridge_ko.md)
- [브라우저 2D 구조 편집기](tools/web_editor_ko.md)

## guides/ — 사용 가이드
- [VTK 내보내기와 ParaView를 이용한 3D 시각화](guides/visualization_ko.md)

그림은 `figures/`, 다이어그램은 `diagrams/`에 있어요. `.excalidraw` 파일은 excalidraw.com에서 열어 고칠 수 있어요.
