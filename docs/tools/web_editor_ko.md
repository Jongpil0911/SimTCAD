# 브라우저 2D 구조 편집기

`simtcad editor`는 외부 의존성 없이 Python `http.server`로 실행되는 자체 완결형 브라우저 2D 소자 구조 편집기(`src/simtcad/web/editor/`)예요. 브라우저에서 재료 영역, 컨택, 도핑, 메쉬 세분화 박스를 직접 그리고, SimTCAD 네이티브 형식으로 내보내기/불러오기 및 로컬 2D 솔버 실행까지 바로 할 수 있어요.

## 실행 방법

```bash
simtcad editor --host 127.0.0.1 --port 8765 --open
```

## 주요 기능

- **인터랙티브 2D 캔버스**: 재료별 사각형·다각형(`Si`, `SiO2`, `SiN`, `GaN`, `AlGaN`, `SiC`, `Ge`, `GaAs`), 도핑 박스(uniform, Gaussian, erf), 컨택(ohmic, gate, Schottky), 메쉬 세분화 박스를 직접 작성·편집할 수 있어요.
- **기본 프리셋**: 2D PN 다이오드, 2D 평면 NMOS, 2D 쇼트키 다이오드.
- **네이티브 입출력**: SimTCAD `.ots` (`simtcad-structure` JSON), 재현 가능한 Python `Structure2D` 스크립트, TOML 덱, Scheme 형식 `*_dvs.cmd` 구조 스크립트와 무손실 왕복 변환을 지원해요.
- **로컬 2D 솔버 실행 및 시각화**: 로컬 `DeviceSolver2D`를 호출해 평형·바이어스·IV 스윕을 계산하고, 인라인 IV 그래프와 2D 필드 오버레이($\psi$, $\log_{10} n$, $\log_{10} p$)를 표시해요.
- **3D 시각화 연계**: 내보낸 구조와 해석 결과는 ParaView용 VTK(`.vtu`/`.vts`) 내보내기 경로와 호환되도록 설계했어요. `/api/run` 응답에는 마지막으로 푼 바이어스 점이 VTK XML 텍스트(`vtk_vtu`)로 함께 들어 있으며, `simtcad export-vtk`와 같은 내보내기 기능으로 만들어요.

## HTTP API 엔드포인트

| 메서드 | 경로 | 설명 |
|---|---|---|
| `GET` | `/` | 정적 HTML5 캔버스 구조 편집기 SPA |
| `GET` | `/api/health` | 서버 상태 및 지원 재료 목록 |
| `GET` | `/api/presets` | 기본 소자 구조 프리셋 |
| `POST` | `/api/export` | `.ots` JSON, Python 스크립트, TOML 덱 내보내기 |
| `POST` | `/api/import` | `.ots` JSON, 편집기 JSON, `*_dvs.cmd` 불러오기 |
| `POST` | `/api/mesh-preview` | 2D 구조격자 라인 및 노드 수 미리보기 |
| `POST` | `/api/run` | 로컬 `DeviceSolver2D` 평형/바이어스/IV 스윕 실행 |
