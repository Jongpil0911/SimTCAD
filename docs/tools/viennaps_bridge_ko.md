# ViennaPS / ViennaLS 외부 프로세스 브리지

`simtcad.fab.viennaps_bridge`는 SimTCAD의 2D/3D 공정 흐름을 TU Wien의 레벨셋 토포그래피 시뮬레이터 **ViennaPS / ViennaLS**와 격리된 외부 프로세스로 연결해요.

## 라이선스 격리 (Apache-2.0 vs GPL-3.0)

SimTCAD는 **Apache-2.0**이고 ViennaPS/ViennaLS는 **GNU GPL-3.0**이에요. 라이선스 경계를 지키기 위해 SimTCAD는 `viennaps`를 프로세스 내부에서 import하거나 라이브러리로 링크하지 않아요. 모든 연동은 `subprocess.run`과 임시 디렉터리의 JSON 레시피·표면 프로파일 파일 교환으로만 이뤄져요.

## 주요 API

- `detect_viennaps()`: 외부 Python 환경에 ViennaPS 설치 여부를 확인해요(미설치 시 `available=False`).
- `run_viennaps_subprocess(recipe, allow_skip=True)`: JSON 레시피를 외부 프로세스로 넘겨 표면 높이 프로파일(`SurfaceProfile`)을 받아와요.
- `apply_surface_to_process_2d(profile, state)`: 반환된 2D 표면 프로파일을 `ProcessState2D` 격자에 반영해요.
