"""Weekly literature report: Korean (or English) Markdown + Plotly HTML in ~/.simtcad/lit/reports/YYYY-Www/."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

from simtcad.lit import paths

_STATUS_KO = {"pass": "통과", "fail": "불일치", "error": "실행 오류", "not_replicable": "재현 불가",
              "inconclusive": "판정 불가"}


def _esc(s: Any) -> str:
    return html.escape(str(s if s is not None else ""))


def _link(rec: dict[str, Any]) -> str:
    url = rec.get("url") or ""
    if not url and rec.get("doi"):
        url = "https://doi.org/" + rec["doi"]
    return url


def _fmt_num(v: Any) -> str:
    if v is None:
        return "-"
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    return f"{f:.4g}"


def _cap_text(rep: dict[str, Any]) -> str:
    cap = rep.get("max_replications") or 0
    return "제한 없음" if not cap else str(cap)


def render_markdown(week: str, trends: dict[str, Any], records: list[dict[str, Any]],
                    replication: dict[str, Any] | None, meta: dict[str, Any]) -> str:
    L = [f"# SimTCAD 주간 논문 동향·재현 리포트 ({week})", ""]
    L.append(f"- 수집 기간: {meta.get('start', '-')} ~ {meta.get('end', '-')}")
    L.append(f"- 수집 논문 수(중복 제거·테마 관련성 필터 후): {len(records)}")
    L.append(f"- 출처: {', '.join(meta.get('sources', [])) or '-'}")
    L.append(f"- AI 백엔드: {meta.get('backend', 'none')}")
    if meta.get("errors"):
        L.append(f"- 수집 오류 {len(meta['errors'])}건: " + "; ".join(meta["errors"][:5]))
    L += ["", "## 테마별 동향", ""]
    weeks = trends.get("weeks", [])
    L.append("| 테마 | " + " | ".join(weeks) + " |")
    L.append("|---|" + "---:|" * len(weeks))
    for name, series in trends.get("counts", {}).items():
        L.append(f"| {name} | " + " | ".join(str(series.get(w, 0)) for w in weeks) + " |")
    for name, t in trends.get("themes", {}).items():
        L += ["", f"### {t['title']} ({name}) — {t['count']}편, OA {t['oa_count']}편", "", t["summary"], ""]
        if t["rising"]:
            L.append("상승 키워드: " + ", ".join(f"{x['term']} (×{x['rise']})" for x in t["rising"][:8]))
        elif not t.get("has_baseline", True):
            L.append("상승 키워드: 비교할 이전 주 데이터가 없어 생략 (주요 용어 참고)")
        if t["top_cited"]:
            L.append("")
            L.append("많이 인용된 새 논문:")
            for r in t["top_cited"]:
                L.append(f"- [{r.get('title')}]({_link(r)}) — 인용 {r.get('cited_by', 0)}")
    L += ["", "## 논문 목록", "", "| 날짜 | 테마 | 제목 | 출처 | OA | 인용 |", "|---|---|---|---|---|---:|"]
    for r in sorted(records, key=lambda x: x.get("published", ""), reverse=True):
        L.append(f"| {r.get('published', '')} | {', '.join(r.get('themes', []))} | [{r.get('title', '')}]({_link(r)}) | "
                 f"{', '.join(r.get('sources', []))} | {'예' if r.get('is_oa') else '아니오'} | {r.get('cited_by', 0)} |")
    L += ["", "## 재현 결과", ""]
    if replication is None:
        L.append("재현 단계를 실행하지 않았습니다.")
    else:
        L.append(f"- 재현 시도(덱 생성·시뮬레이션 실행): {replication['attempted']}편 / OA 후보 검토 {replication.get('processed_oa', replication['candidates_oa'])}편 / OA 후보 {replication['candidates_oa']}편 "
                 f"(주간 상한: {_cap_text(replication)})")
        L.append(f"- 비OA(유료) 논문: {replication['not_oa']}편 — 내려받지 않고 '재현 불가'로 분류")
        tb = replication.get("time_budget_s")
        cb = replication.get("cost_budget_usd")
        L.append(f"- 시간 예산: {'미설정' if tb is None else str(tb) + ' s'}, 비용 예산: {'미설정' if cb is None else str(cb) + ' USD'}"
                 f", 추정 LLM 비용: {replication.get('estimated_llm_cost_usd', 0)} USD")
        if replication.get("stop_reason"):
            L.append(f"- 중단 사유: {replication['stop_reason']} (건너뜀 {len(replication.get('skipped', []))}편)")
        L.append("- 상태별: " + ", ".join(f"{_STATUS_KO.get(k, k)} {v}" for k, v in replication.get("counts", {}).items()))
        L += ["", "| 상태 | 제목 | 소자 | 덱 | 비교 (보고값 → 시뮬값, 오차) | 사유/가정 |", "|---|---|---|---|---|---|"]
        for r in replication.get("results", []):
            comps = "; ".join(
                f"{c['metric']}: {_fmt_num(c['reported'])} → {_fmt_num(c['simulated'])}"
                + (f" ({c['rel_error'] * 100:.1f}%)" if c.get("rel_error") is not None else "")
                for c in r.get("comparisons", []))
            note = r.get("reason", "")
            if r.get("assumptions"):
                note += (" / " if note else "") + "기본값 가정: " + ", ".join(r["assumptions"])
            L.append(f"| {_STATUS_KO.get(r['status'], r['status'])} | [{r.get('title', '')}]({_link(r)}) | "
                     f"{r.get('device_type', '') or '-'} | {r.get('deck_source', '') or '-'} | {comps or '-'} | {note or '-'} |")
    L.append("")
    return "\n".join(L)


def _plotly_divs(trends: dict[str, Any], replication: dict[str, Any] | None) -> tuple[str, str]:
    try:
        import plotly.graph_objects as go
        from plotly.offline import get_plotlyjs
    except ImportError:
        return "", "<p>Plotly가 설치되어 있지 않아 차트를 생략했습니다 (pip install 'simtcad[report]').</p>"
    weeks = trends.get("weeks", [])
    fig = go.Figure()
    for name, series in trends.get("counts", {}).items():
        fig.add_bar(name=name, x=weeks, y=[series.get(w, 0) for w in weeks])
    fig.update_layout(barmode="group", title="테마별 주간 논문 수", xaxis_title="주", yaxis_title="논문 수",
                      template="plotly_white", height=420)
    parts = [fig.to_html(full_html=False, include_plotlyjs=False)]
    rising_fig = go.Figure()
    for name, t in trends.get("themes", {}).items():
        rows = t.get("rising", [])[:8]
        if rows:
            rising_fig.add_bar(name=name, x=[x["term"] for x in rows], y=[x["rise"] for x in rows])
    rising_fig.update_layout(barmode="group", title="상승 키워드 (이전 주 대비 빈도 비)", template="plotly_white", height=420)
    parts.append(rising_fig.to_html(full_html=False, include_plotlyjs=False))
    if replication is not None:
        counts = replication.get("counts", {})
        pie = go.Figure(go.Pie(labels=[_STATUS_KO.get(k, k) for k in counts], values=list(counts.values()), hole=0.4))
        pie.update_layout(title=f"재현 결과 (시도 {replication['attempted']}편)", height=380)
        parts.append(pie.to_html(full_html=False, include_plotlyjs=False))
    return f"<script>{get_plotlyjs()}</script>", "\n".join(parts)


def render_html(week: str, trends: dict[str, Any], records: list[dict[str, Any]],
                replication: dict[str, Any] | None, meta: dict[str, Any]) -> str:
    js, charts = _plotly_divs(trends, replication)
    css = ("body{font-family:-apple-system,'Noto Sans KR',sans-serif;margin:24px;max-width:1200px}"
           "table{border-collapse:collapse;width:100%;font-size:13px;margin:8px 0 20px}"
           "th,td{border:1px solid #ccc;padding:4px 6px;text-align:left;vertical-align:top}"
           "th{background:#f2f4f7}.pass{color:#137333;font-weight:600}.fail{color:#b3261e;font-weight:600}"
           ".error{color:#b3261e}.not_replicable{color:#777}.inconclusive{color:#a06000}")
    H = [f"<!DOCTYPE html><html lang='ko'><head><meta charset='utf-8'><title>SimTCAD 주간 논문 리포트 {week}</title>",
         f"<style>{css}</style>{js}</head><body>",
         f"<h1>SimTCAD 주간 논문 동향·재현 리포트 ({_esc(week)})</h1>",
         "<ul>",
         f"<li>수집 기간: {_esc(meta.get('start', '-'))} ~ {_esc(meta.get('end', '-'))}</li>",
         f"<li>수집 논문 수(중복 제거·테마 관련성 필터 후): {len(records)}</li>",
         f"<li>출처: {_esc(', '.join(meta.get('sources', [])) or '-')}</li>",
         f"<li>AI 백엔드: {_esc(meta.get('backend', 'none'))}</li>"]
    if meta.get("errors"):
        H.append(f"<li>수집 오류 {len(meta['errors'])}건: {_esc('; '.join(meta['errors'][:5]))}</li>")
    H.append("</ul>")
    H.append("<h2>테마별 동향</h2>")
    H.append(charts)
    weeks = trends.get("weeks", [])
    H.append("<table><tr><th>테마</th>" + "".join(f"<th>{_esc(w)}</th>" for w in weeks) + "</tr>")
    for name, series in trends.get("counts", {}).items():
        H.append(f"<tr><td>{_esc(name)}</td>" + "".join(f"<td>{series.get(w, 0)}</td>" for w in weeks) + "</tr>")
    H.append("</table>")
    for name, t in trends.get("themes", {}).items():
        H.append(f"<h3>{_esc(t['title'])} ({_esc(name)}) — {t['count']}편, OA {t['oa_count']}편</h3>")
        H.append(f"<p>{_esc(t['summary'])}</p>")
        if t["rising"]:
            H.append("<p>상승 키워드: " + _esc(", ".join(f"{x['term']} (×{x['rise']})" for x in t["rising"][:8])) + "</p>")
        elif not t.get("has_baseline", True):
            H.append("<p>상승 키워드: 비교할 이전 주 데이터가 없어 생략 (주요 용어 참고)</p>")
        if t["top_cited"]:
            H.append("<p>많이 인용된 새 논문:</p><ul>")
            for r in t["top_cited"]:
                H.append(f"<li><a href='{_esc(_link(r))}'>{_esc(r.get('title'))}</a> — 인용 {r.get('cited_by', 0)}</li>")
            H.append("</ul>")
    H.append("<h2>논문 목록</h2><table><tr><th>날짜</th><th>테마</th><th>제목</th><th>출처</th><th>OA</th><th>인용</th></tr>")
    for r in sorted(records, key=lambda x: x.get("published", ""), reverse=True):
        H.append(f"<tr><td>{_esc(r.get('published', ''))}</td><td>{_esc(', '.join(r.get('themes', [])))}</td>"
                 f"<td><a href='{_esc(_link(r))}'>{_esc(r.get('title', ''))}</a></td>"
                 f"<td>{_esc(', '.join(r.get('sources', [])))}</td><td>{'예' if r.get('is_oa') else '아니오'}</td>"
                 f"<td>{r.get('cited_by', 0)}</td></tr>")
    H.append("</table><h2>재현 결과</h2>")
    if replication is None:
        H.append("<p>재현 단계를 실행하지 않았습니다.</p>")
    else:
        H.append("<ul>")
        H.append(f"<li>재현 시도(덱 생성·시뮬레이션 실행): <b>{replication['attempted']}</b>편 / OA 후보 검토 {replication.get('processed_oa', replication['candidates_oa'])}편 / OA 후보 {replication['candidates_oa']}편 "
                 f"(주간 상한: {_cap_text(replication)})</li>")
        H.append(f"<li>비OA(유료) 논문: {replication['not_oa']}편 — 내려받지 않고 '재현 불가'로 분류</li>")
        tb, cb = replication.get("time_budget_s"), replication.get("cost_budget_usd")
        H.append(f"<li>시간 예산: {'미설정' if tb is None else _esc(tb) + ' s'}, 비용 예산: "
                 f"{'미설정' if cb is None else _esc(cb) + ' USD'}, 추정 LLM 비용: {replication.get('estimated_llm_cost_usd', 0)} USD</li>")
        if replication.get("stop_reason"):
            H.append(f"<li>중단 사유: {_esc(replication['stop_reason'])} (건너뜀 {len(replication.get('skipped', []))}편)</li>")
        H.append("<li>상태별: " + _esc(", ".join(f"{_STATUS_KO.get(k, k)} {v}" for k, v in replication.get("counts", {}).items())) + "</li>")
        H.append("</ul>")
        H.append("<table><tr><th>상태</th><th>제목</th><th>소자</th><th>덱</th><th>비교 (보고값 → 시뮬값, 오차)</th><th>사유/가정</th></tr>")
        for r in replication.get("results", []):
            comps = "<br>".join(
                _esc(f"{c['metric']}: {_fmt_num(c['reported'])} → {_fmt_num(c['simulated'])}")
                + (f" ({c['rel_error'] * 100:.1f}%)" if c.get("rel_error") is not None else "")
                for c in r.get("comparisons", []))
            note = r.get("reason", "")
            if r.get("assumptions"):
                note += (" / " if note else "") + "기본값 가정: " + ", ".join(r["assumptions"])
            st = r["status"]
            H.append(f"<tr><td class='{_esc(st)}'>{_esc(_STATUS_KO.get(st, st))}</td>"
                     f"<td><a href='{_esc(_link(r))}'>{_esc(r.get('title', ''))}</a></td>"
                     f"<td>{_esc(r.get('device_type') or '-')}</td><td>{_esc(r.get('deck_source') or '-')}</td>"
                     f"<td>{comps or '-'}</td><td>{_esc(note or '-')}</td></tr>")
        H.append("</table>")
    H.append("</body></html>")
    return "\n".join(H)


def write_report(week: str, trends: dict[str, Any], records: list[dict[str, Any]],
                 replication: dict[str, Any] | None, meta: dict[str, Any]) -> dict[str, str]:
    out = paths.reports_dir() / week
    out.mkdir(parents=True, exist_ok=True)
    md = out / "report_ko.md"
    ht = out / "report_ko.html"
    md.write_text(render_markdown(week, trends, records, replication, meta), encoding="utf-8")
    ht.write_text(render_html(week, trends, records, replication, meta), encoding="utf-8")
    (out / "trends.json").write_text(json.dumps(trends, ensure_ascii=False, indent=2), encoding="utf-8")
    if replication is not None:
        (out / "replication.json").write_text(json.dumps(replication, ensure_ascii=False, indent=2, default=str),
                                              encoding="utf-8")
    return {"markdown": str(md), "html": str(ht), "dir": str(out)}
