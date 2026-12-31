# 문헌 감시와 재현 / Literature watch & replication

## 한국어

AI API(ANTHROPIC_API_KEY, OPENAI_API_KEY, XAI_API_KEY) 또는 Claude Code CLI(`claude`)가 있으면 요약과 덱 추출에 사용하고, 없으면 결정론적 추출 요약과 템플릿 덱으로 동작합니다.

- 테마는 사용자가 정합니다. 기본 테마는 없고, 테마가 없으면 주간 실행은 안내만 하고 끝납니다. 예시 목록(GaN HEMT, SiC, FinFET/GAA, BTBT, 자기발열, 양자 보정, TCAD 수치해석)은 `simtcad lit theme init --example`로 가져오는 템플릿일 뿐입니다.
- 저장 위치: `~/.simtcad/lit/` (themes.toml, config.toml, cache/, weeks/YYYY-Www.jsonl, reports/YYYY-Www/). `SIMTCAD_LIT_HOME`으로 바꿀 수 있습니다.
- 수집: arXiv, OpenAlex, Semantic Scholar, Crossref. 호스트별 요청 간격 제한, 429 재시도, 캐시, DOI/arXiv id/제목 기준 중복 제거, 테마 키워드 관련성 필터.
- 재현: 오픈액세스 논문만 사용합니다(arXiv 또는 OA URL의 HTML). 유료 PDF는 내려받지 않습니다. 소자 종류가 SimTCAD에서 지원되는지, 구조 파라미터가 있는지, 비교할 보고 수치가 있는지 분류하고, 덱을 만들어 제한 시간 안에 실행한 뒤 보고값과 비교합니다(기본 상대 허용오차 20%).
- 주간 재현 편수 상한은 사용자 설정입니다. 기본값은 제한 없음(0 또는 none)입니다. 선택적으로 시간 예산(`time_budget_s`)과 비용 예산(`cost_budget_usd`, 추정 LLM 비용)을 둘 수 있고 기본은 미설정입니다.
- 스케줄: `--print`는 미리보기, `--install`은 `~/.simtcad/lit/schedule/`에 systemd user timer / launchd plist / cron 줄을 써 두기만 하고 활성화하지 않습니다(매주 월요일 07:00 기본).

```bash
simtcad lit theme init --example
simtcad lit theme add my_topic --keywords "SiC MOSFET" "4H-SiC" --categories physics.app-ph --device sic
simtcad lit theme list | edit my_topic --title "..." | remove my_topic
simtcad lit fetch --days 7
simtcad lit trends --weeks 8
simtcad lit replicate --max-replications none --time-budget 1800 --cost-budget 1.0
simtcad lit report
simtcad lit weekly                       # fetch + trends + replicate + report
simtcad lit config --max-replications 5  # 또는 none
simtcad lit schedule --print
simtcad lit schedule --install --backend launchd
```

## English

Uses an AI backend when available (ANTHROPIC_API_KEY / OPENAI_API_KEY / XAI_API_KEY, or the `claude` CLI on PATH) for summaries and deck extraction; otherwise falls back to a deterministic extractive summary and template decks.

- Themes are user-defined and stored in `~/.simtcad/lit/themes.toml`. There are no active defaults; with no themes the weekly run prints a notice and does nothing. The bundled list is only an example template imported with `simtcad lit theme init --example`.
- Sources: arXiv, OpenAlex, Semantic Scholar, Crossref, with polite per-host rate limits, retry on 429, on-disk cache, dedupe by DOI / arXiv id / normalized title, and a keyword relevance filter.
- Replication uses open-access content only (arXiv or OA HTML landing pages); paywalled PDFs are never downloaded. Each OA paper is classified (supported device type, structure parameters present, comparable reported numbers present), turned into a deck (LLM extraction when a backend exists, otherwise a device template filled with regex-extracted parameters; unspecified parameters keep defaults and are listed as assumptions), run with a timeout, and compared with reported numbers (default relative tolerance 20%).
- The weekly replication cap is a user setting (`--max-replications` or `[replication] max_replications`); default is unlimited (0 or "none"). Optional `--time-budget` (seconds) and `--cost-budget` (estimated LLM USD) are unset by default.
- Reports: Korean Markdown and Plotly HTML in `~/.simtcad/lit/reports/YYYY-Www/` with trend charts, the paper table with links, and replication results (pass/fail/errors), including how many papers were attempted.
- Scheduler: `simtcad lit schedule --print` previews; `--install` only writes files under `~/.simtcad/lit/schedule/` and prints the activation command.

Known limits: regex extraction finds parameters only when abstracts/OA HTML state them explicitly; figure digitization is a stub; SiC, FinFET/GAA and other device families are marked "not yet supported" until their solvers are merged.
