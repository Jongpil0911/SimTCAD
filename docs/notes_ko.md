# 자동 연구 노트 (Obsidian / Quartz)

실행 조건, 물리 모델, 수렴 여부, 주요 결과, 그림을 Markdown 연구 노트로 정리합니다.
**기본값은 꺼짐**이며, 사용자가 켜고 AI CLI가 연결된 경우에만 자동으로 작성됩니다.
API 키만 설정되어 있으면 자동 노트는 켜지지 않습니다.

## 빠른 시작

`~bash
simtcad notes init --vault ~/ResearchVault --mode obsidian --enable
simtcad notes status
simtcad run decks/pn_diode_2d.toml -o results
simtcad notes sync results
`~

`--enable` 없이 `init`을 실행하면 꺼진 상태의 설정 파일만 만듭니다.
기존 설정 파일은 덮어쓰지 않으므로 변경할 때는 파일을 직접 수정하세요.

## 설정

현재 디렉터리에 `simtcad-notes.toml`을 만들거나 YAML 파일을 사용할 수 있습니다.

`~toml
[notes]
enabled = true
mode = "obsidian"                 # obsidian 또는 quartz
vault_path = "~/ResearchVault"
ai_cli = "auto"
attachments_dir = "attachments"   # 볼트 기준 상대 경로

# 선택 설정
language = "ko"                   # ko 또는 en
timezone = "Asia/Seoul"           # 생략하면 로컬 시간대
timeout_s = 180
generate_figures = true           # 그림이 없으면 I-V 그림 생성
results_dir = "results"
# literature_dir = "~/.simtcad/lit/reports"
redact_terms = []                 # 추가로 가릴 문자열
`~

YAML:

`~yaml
notes:
  enabled: true
  mode: quartz
  vault_path: ~/my-site/content
  ai_cli: claude-cli
  attachments_dir: attachments
  draft: true
  quartz_build: false
  quartz_build_command: ["npx", "--no-install", "quartz", "build"]
`~

설정 파일 탐색 순서는 다음과 같습니다.

1. `--config`
2. 환경 변수 `SIMTCAD_NOTES_CONFIG`
3. 현재 디렉터리의 `simtcad-notes.toml`, `simtcad-notes.yaml`, `simtcad-notes.yml`
4. 현재 디렉터리의 `simtcad.toml`에 `[notes]`가 있는 경우
5. `$HOME/.simtcad/notes/config.toml`, `config.yaml`, `config.yml`

상대 경로인 `vault_path`, `results_dir`, `literature_dir`는 설정 파일 위치를 기준으로 해석합니다.

## AI CLI 연결

- `ai_cli = "auto"` 또는 `"claude-cli"`: 문헌 분석 기능과 같은 방식으로 `claude` 실행 파일을 찾습니다.
  문헌 분석 모듈이 설치되어 있으면 `simtcad.lit.llm.detect_backend("claude-cli")`를 호출합니다.
  설치되어 있지 않아도 같은 방식으로 PATH에서 `claude`를 찾습니다.
- 다른 CLI는 실행 파일이나 인자 목록으로 지정합니다. 기본으로 프롬프트를 표준 입력으로 전달하고,
  인자에 `{prompt}`가 있으면 그 위치에 프롬프트를 넣습니다.
  예: `ai_cli = ["my-ai", "--ask", "{prompt}"]`
- `ai_cli = "none"`이면 AI CLI를 사용하지 않습니다.

AI는 노트 하나당 한 번 호출되어 요약 문단, 관련 노트, 목차 페이지의 요약을 작성합니다.
관련 노트 후보는 볼트의 제목과 태그에서 검색하며, AI가 후보에 없는 링크를 제안하면 무시합니다.
표, 메타데이터, 그림 복사, 목차 목록은 AI 없이 정해진 규칙으로 생성합니다.
AI 호출이 실패하면 자동으로 일반 노트를 대신 쓰지 않고 오류를 알립니다. 시뮬레이션 결과는 그대로 남습니다.

AI 없이 구조화된 노트를 쓰려면 명시적으로 `--plain`을 사용합니다.
이 경우에도 `notes.enabled = true`여야 하며, 자동 실행 훅에서는 사용할 수 없습니다.

`~bash
simtcad notes sync results --plain
`~

## 저장 구조

`~text
<vault>/
  attachments/
  simtcad/
    index.md
    Simulations/
    Comparisons/
    Literature/
    Decisions/
    Daily/YYYY-MM-DD.md
    Devices/
    Topics/
`~

생성된 노트는 별도 폴더에 저장하므로 볼트의 기존 `index.md`를 덮어쓰지 않습니다.
같은 이름의 사용자 노트가 있으면 덮어쓰지 않고 오류를 냅니다.
노트 안의 `simtcad-notes:start`와 `simtcad-notes:end` 주석 바깥에 작성한 내용은 다시 동기화해도 유지됩니다.
주석 안쪽은 노트가 갱신될 때 다시 생성됩니다.

프런트매터에는 `date`, `device`, `models`, `params`, `tags`, `source_run_id`, `provenance`가 들어갑니다.
`provenance`는 `measured`, `simulated-literature`, `analytic`을 사용합니다.
출처가 지정되지 않은 현재 시뮬레이션은 `provenance: []`와 `data_origin: simulation`으로 기록합니다.
그림은 첨부 폴더에 복사하고 노트 기준 상대 경로의 Markdown 이미지로 삽입합니다.

## 명령과 Python API

`~bash
simtcad notes sync
simtcad notes sync results/comparison/comparison.json
simtcad notes sync ~/.simtcad/lit/reports/2026-W53
simtcad notes decision "검증은 문헌 데이터로 진행한다" --reason "재현성" --device mosfet --topic validation
`~

인자 없는 `sync`는 설정된 결과 폴더와 기본 주간 문헌 보고 폴더를 찾습니다.
결과 폴더에서 `manifest.json`(시뮬레이션), `comparison.json`(비교),
주간 보고 폴더의 `report_ko.md`(문헌), `*.decision.json`(결정)을 인식합니다.
동일한 내용은 건너뛰며, `--force`를 주면 다시 작성합니다.
시뮬레이션 결과가 달라지면 이전 노트를 남기고 새 노트를 만듭니다.
같은 주의 문헌 보고서는 기존 노트를 갱신합니다.

`~bash
# 앞뒤 어느 위치든 --config를 지정할 수 있습니다.
simtcad notes status --config my-notes.yaml
`~

`~python
from simtcad import notes

# 아래 비교 데이터는 입력 형식만 보여주는 예시입니다.
notes.write_comparison({
    "id": "mos-comparison-1",
    "device": "mosfet",
    "source_run_id": "<시뮬레이션 노트의 source_run_id>",
    "metrics": {"log_rms": 0.12, "relative_error": 0.03},
    "reference": {"tag": "measured", "source": {"figure": "Fig. 3", "curve": "A"}},
    "figures": ["comparison.png"],
})

notes.write_simulation("results/my_run")
notes.write_literature("/path/to/reports/2026-W53")
notes.write_decision("격자 간격을 줄인다", reason="수렴 확인", device="mosfet")
`~

`summary()` 메서드를 제공하는 비교 객체도 `write_comparison()`에 전달할 수 있습니다.
보정된 비교 결과(`status: calibrated` 또는 `calibration`)는 노트에 보정됨으로 표시합니다.

## 실행 후 자동 기록

`run_deck_file()`, `FlowRunner.run_toml()`, `FlowRunner.run_native()`가 끝나면
자동으로 노트 훅을 호출합니다. `run_deck_file()`은 입력 덱 사본을 저장한 뒤 한 번만 호출합니다.
비교와 문헌 분석은 `notes sync`로 가져오거나 `after_comparison()`, `after_literature()`를 호출해 기록할 수 있습니다.
설정에서 꺼져 있으면 시뮬레이션 중에는 아무 메시지도 출력하지 않습니다.
`simtcad notes status`를 실행하면 꺼진 이유를 확인할 수 있습니다.
설정은 켜져 있지만 AI CLI가 없으면 실행 후 경고를 출력하고 노트를 쓰지 않습니다.

## Quartz

`mode = "quartz"`에서는 `vault_path`에 Quartz의 `content/` 폴더를 지정합니다.
Quartz 설정 파일이 있는 사이트 루트를 지정하면 그 아래 `content/`를 사용합니다.
프런트매터에 `title`, `tags`, `date`, `draft`가 추가됩니다.
공개 사이트에 실수로 게시되지 않도록 Quartz 노트는 기본값이 `draft = true`입니다.
바로 게시하려면 `draft = false`로 바꾸세요.

사이트 빌드는 기본으로 실행하지 않습니다. `quartz_build = true`이면 노트가 변경된 후
Quartz 사이트 루트에서 빌드 명령을 실행합니다. 기본 명령은 `npx --no-install quartz build`이며,
`quartz_build_command`와 `quartz_build_cwd`로 바꿀 수 있습니다.
명령은 셸을 통하지 않고 실행됩니다.

## 비공개 정보 제거

AI에 데이터를 보내기 전과 노트를 저장하기 전에 비밀 키, 비밀번호, 토큰,
IPv4/IPv6 주소, 라이선스 서버, 상용 도구 이름을 가립니다.
이미지 파일의 텍스트 메타데이터는 복사할 때 제거합니다.
추가로 숨길 단어는 `redact_terms`에 넣을 수 있습니다.
이미지 픽셀 자체에 포함된 글자나 알려지지 않은 형식의 비밀 정보는 탐지하지 못할 수 있으므로,
공개하기 전에 노트를 확인하세요.

## 테스트

`~bash
OMP_NUM_THREADS=1 python -m pytest tests/test_notes.py -q
`~

## English

Research notes are **off by default**. Set `notes.enabled = true` and configure an AI CLI
(Claude Code is detected automatically by the same CLI check used for literature watch).
API keys alone do not enable this feature. The explicit `--plain` flag writes structured notes without AI.

`~bash
simtcad notes init --vault ~/ResearchVault --mode obsidian --enable
simtcad notes status
simtcad notes sync results
`~

Both TOML and YAML configuration are supported with `notes.enabled`, `notes.mode`,
`notes.vault_path`, `notes.ai_cli`, and `notes.attachments_dir`.
The notebook records simulation runs, reference comparisons, weekly literature reports, and decisions,
with copied figures, wikilinks, and automatically maintained daily, per-device, and per-topic index pages.
Use `mode = "quartz"` and point `vault_path` to a Quartz `content/` directory.
Quartz notes are drafts by default, and the optional site build runs only when `quartz_build = true`.
Secrets, IP addresses, license servers, and commercial tool names are redacted before AI calls and before saving.
