"""Korean Markdown / HTML / CSV / JSON output for the triage result."""

from __future__ import annotations

import csv
import html
import json
from pathlib import Path
from typing import Any

from simtcad.triage import capabilities as cap
from simtcad.triage.decide import CATEGORY_KO, CAVEAT, HAVE, LICENSE, RUN, STRUCTURE

ORDER = [RUN, CAVEAT, HAVE, LICENSE, STRUCTURE]
COLORS = {RUN: "#2e7d32", CAVEAT: "#f9a825", HAVE: "#1565c0", LICENSE: "#c62828", STRUCTURE: "#757575"}
BT = chr(96)


def _priority(rec: dict[str, Any]) -> tuple:
    failed = 0 if any(str(x).startswith("SimTCAD") for x in rec["reasons"]) else 1
    wall = rec["wall_s"] if rec["wall_s"] else 1e12
    return (failed, -rec.get("batch_size", 1), wall, rec["run_id"])


def license_queue(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted([r for r in records if r["category"] == LICENSE], key=_priority)


def _gsub_line(rec: dict[str, Any]) -> str:
    if rec["node"] is not None:
        return f"gsub -p {rec['project']} -n {rec['node']}   # {rec['run_id']}"
    return f"# {rec['run_id']}: TCAD project 노드 번호 없음 - 덱 {rec['deck']} 를 직접 실행"


def write_outputs(out: Path, records: list[dict[str, Any]], summary: dict[str, Any]) -> dict[str, str]:
    out = Path(out)
    files: dict[str, str] = {}
    queue = license_queue(records)

    p = out / "triage_runs.json"
    p.write_text(json.dumps(records, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    files["runs_json"] = str(p)

    p = out / "triage_runs.csv"
    cols = ["run_id", "project", "node", "tool", "label", "category", "device_type", "dimension",
            "licenses", "blocking", "reasons", "caveats", "has_existing_result", "wall_s",
            "physics_group", "batch_size", "duplicate_of", "simtcad_deck", "simtcad_status",
            "calibration_confidence"]
    with p.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for r in records:
            ot = r["simtcad"]
            status = ""
            if ot:
                if ot.get("ran"):
                    status = "converged" if ot.get("converged") else "failed"
                elif ot.get("converted"):
                    status = "converted"
                else:
                    status = "conversion_failed"
            w.writerow([
                r["run_id"], r["project"], r["node"] if r["node"] is not None else "", r["tool"], r["label"],
                r["category"], r["device_type"], r["dimension"], ";".join(r["licenses"]), ";".join(r["blocking"]),
                " | ".join(r["reasons"]), " | ".join(r["caveats"]), r["has_existing_result"],
                r["wall_s"] if r["wall_s"] is not None else "", r["physics_group"], r["batch_size"],
                r.get("duplicate_of", ""), ot.get("deck", ""), status, r["calibration"].get("confidence", ""),
            ])
    files["runs_csv"] = str(p)

    p = out / "unsupported_runs.sh"
    lines = [
        "#!/bin/sh",
        "# SimTCAD triage: commercial TCAD 라이선스가 필요한 실행 목록 (우선순위 순)",
        "# 아래 줄은 실행할 명령을 보여 주기만 합니다. 실제 제출은 라이선스 점유 상황을 확인한 뒤 직접 하세요.",
    ]
    for i, r in enumerate(queue, 1):
        lines.append(f"# {i}. {r['run_id']} | 라이선스: {', '.join(r['licenses'])} | 사유: {' / '.join(r['reasons'])[:200]}")
        lines.append("echo " + json.dumps(_gsub_line(r), ensure_ascii=False))
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    files["license_queue"] = str(p)

    p = out / "triage_report_ko.md"
    p.write_text(_markdown(records, summary, queue), encoding="utf-8")
    files["report_md"] = str(p)

    p = out / "triage_report_ko.html"
    p.write_text(_html(records, summary, queue), encoding="utf-8")
    files["report_html"] = str(p)
    return files


def _code(s: Any) -> str:
    return BT + str(s) + BT


def _markdown(records, summary, queue) -> str:
    c = summary["counts"]
    src = summary["runtime_estimate_s"]
    L = ["# SimTCAD 라이선스 분류(triage) 보고서", ""]
    L.append(f"- 입력: {_code(summary['input'])}")
    L.append(f"- 모드: {'실행(--run)' if summary['mode'] == 'run' else '분류만(dry-run)'}")
    L.append(f"- 전체 항목: {summary['runs_total']} (device 실행 {summary['device_runs']})")
    L.append(f"- GaN HEMT 솔버 설치 여부: {'설치됨' if summary['gan_support_installed'] else '미설치(main의 GaN 작업 병합 전)'}")
    L += ["", "## 분류 결과", "", "| 분류 | 개수 |", "|---|---|"]
    for k in ORDER:
        if k in c:
            L.append(f"| {CATEGORY_KO[k]} ({_code(k)}) | {c[k]} |")
    L += ["", "## 라이선스 절감 추정", ""]
    L.append(f"- SimTCAD로 대체 가능한 실행의 commercial TCAD 점유 시간: **{summary['seat_hours_saved_by_simtcad']:.2f} h**")
    L.append(f"- 기존 결과가 있어 다시 돌릴 필요가 없는 시간: {summary['seat_hours_avoided_existing_results']:.2f} h")
    L.append(f"- 여전히 라이선스가 필요한 시간: {summary['seat_hours_still_needed']:.2f} h")
    L.append(f"- 실행 시간 추정: 로그가 없는 실행은 {src['fallback_per_run']:.0f} s/run ({'로그 평균' if src['source'] == 'logs' else '기본값'})")
    L.append(f"- 물리 설정이 같은 배치 수: {summary['physics_batches']}")
    if summary["license_queue"]:
        L += ["", "| 라이선스 feature | 필요 실행 수 | seat-hours | 보유 seat | 대기 시간 |", "|---|---|---|---|---|"]
        for lic, e in summary["license_queue"].items():
            L.append(f"| {_code(lic)} | {int(e['runs'])} | {e['seat_hours']:.2f} | {int(e['seats'])} | {e['queue_hours']:.2f} h |")
    L += ["", "## 라이선스 필요 목록 (우선순위 순)", ""]
    if queue:
        L += ["| 순위 | 실행 | 소자 | 필요 라이선스 | 사유 |", "|---|---|---|---|---|"]
        for i, r in enumerate(queue, 1):
            L.append(f"| {i} | {_code(r['run_id'])} | {r['device_type']} | {', '.join(r['licenses'])} | {' / '.join(r['reasons']).replace('|', '/')} |")
    else:
        L.append("없음")
    L += ["", "## SimTCAD 실행 가능 목록", ""]
    ok = [r for r in records if r["category"] in (RUN, CAVEAT)]
    if ok:
        L += ["| 실행 | 분류 | 소자 | 주의/비고 | SimTCAD 결과 |", "|---|---|---|---|---|"]
        for r in ok:
            ot = r["simtcad"]
            st = ""
            if ot.get("ran"):
                st = f"수렴 ({ot.get('elapsed_s')} s)" if ot.get("converged") else "실패"
            elif ot.get("converted"):
                st = "덱 변환됨"
            cal = r["calibration"].get("confidence")
            if cal:
                st += f", 보정 신뢰도 {cal}"
            L.append(f"| {_code(r['run_id'])} | {r['category']} | {r['device_type']} | {' / '.join(r['caveats'] + r['notes']).replace('|', '/') or '-'} | {st or '-'} |")
    else:
        L.append("없음")
    others = [r for r in records if r["category"] in (HAVE, STRUCTURE)]
    if others:
        L += ["", "## 기존 결과 보유 / 구조 단계", "", "| 실행 | 분류 | 사유 |", "|---|---|---|"]
        for r in others:
            L.append(f"| {_code(r['run_id'])} | {CATEGORY_KO[r['category']]} | {' / '.join(r['reasons']).replace('|', '/')} |")
    L += ["", "## 기능 지원표", "", "| 기능 | 상태 | 설명 | 관련 라이선스 |", "|---|---|---|---|"]
    for row in cap.matrix_rows():
        L.append(f"| {row['label']} ({_code(row['key'])}) | {row['status']} | {row['note'] or '-'} | {_code(row['license'])} |")
    L += ["", f"자세한 설명은 {_code('docs/triage.md')}를 보세요.", ""]
    return "\n".join(L)


def _chart(summary) -> str:
    c = summary["counts"]
    labels = [CATEGORY_KO[k] for k in ORDER if k in c]
    values = [c[k] for k in ORDER if k in c]
    colors = [COLORS[k] for k in ORDER if k in c]
    try:
        import plotly.graph_objects as go
        fig = go.Figure(go.Bar(x=labels, y=values, marker_color=colors, text=values, textposition="auto"))
        fig.update_layout(title="분류별 실행 수", template="plotly_white", height=360, margin=dict(t=50, b=40))
        return fig.to_html(full_html=False, include_plotlyjs="inline")
    except Exception:
        mx = max(values) if values else 1
        return "".join(
            f'<div style="display:flex;align-items:center;margin:4px 0"><div style="width:260px">{html.escape(l)}</div>'
            f'<div style="background:{col};height:20px;width:{int(400 * v / mx)}px"></div>&nbsp;{v}</div>'
            for l, v, col in zip(labels, values, colors))


def _html(records, summary, queue) -> str:
    c = summary["counts"]
    cards = "".join(
        f'<div class="card" style="border-top:4px solid {COLORS[k]}"><div class="n">{c.get(k, 0)}</div><div>{CATEGORY_KO[k]}</div></div>'
        for k in ORDER)
    rows = []
    for r in queue + [r for r in records if r["category"] != LICENSE]:
        ot = r["simtcad"]
        st = ""
        if ot.get("ran"):
            st = "수렴" if ot.get("converged") else "실패"
        elif ot.get("converted"):
            st = "변환됨"
        elif ot:
            st = "변환 실패"
        rows.append(
            "<tr>"
            f"<td>{html.escape(r['run_id'])}</td>"
            f"<td><span class='tag' style='background:{COLORS.get(r['category'], '#999')}'>{html.escape(CATEGORY_KO.get(r['category'], r['category']))}</span></td>"
            f"<td>{html.escape(r['device_type'])}</td>"
            f"<td>{html.escape(', '.join(r['licenses']) if r['category'] == LICENSE else '')}</td>"
            f"<td>{html.escape(' / '.join(r['reasons'] + r['caveats'] + r['notes']))}</td>"
            f"<td>{html.escape(st)}</td><td>{html.escape(r['calibration'].get('confidence', ''))}</td>"
            f"<td>{'' if r['wall_s'] is None else r['wall_s']}</td>"
            "</tr>")
    lic_rows = "".join(
        f"<tr><td><code>{html.escape(lic)}</code></td><td>{int(e['runs'])}</td><td>{e['seat_hours']:.2f}</td><td>{int(e['seats'])}</td><td>{e['queue_hours']:.2f}</td></tr>"
        for lic, e in summary["license_queue"].items())
    return f"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><title>SimTCAD 라이선스 분류 보고서</title>
<style>
body{{font-family:-apple-system,'Noto Sans KR',sans-serif;margin:24px;color:#222}}
.cards{{display:flex;gap:12px;flex-wrap:wrap}} .card{{background:#fafafa;border:1px solid #ddd;padding:10px 16px;min-width:150px}}
.n{{font-size:28px;font-weight:700}} table{{border-collapse:collapse;width:100%;font-size:13px;margin-top:8px}}
th,td{{border:1px solid #ddd;padding:5px 7px;vertical-align:top;text-align:left}} th{{background:#f0f0f0}}
.tag{{color:#fff;padding:2px 6px;border-radius:4px;white-space:nowrap}}
</style></head><body>
<h1>SimTCAD 라이선스 분류(triage) 보고서</h1>
<p>입력: <code>{html.escape(summary['input'])}</code> · 모드: {summary['mode']} · 전체 {summary['runs_total']}건 (device {summary['device_runs']}건)</p>
<div class="cards">{cards}</div>
<h2>라이선스 절감 추정</h2>
<ul>
<li>SimTCAD로 대체 가능한 실행의 commercial TCAD 점유 시간: <b>{summary['seat_hours_saved_by_simtcad']:.2f} h</b></li>
<li>기존 결과가 있어 다시 돌릴 필요가 없는 시간: {summary['seat_hours_avoided_existing_results']:.2f} h</li>
<li>여전히 라이선스가 필요한 시간: {summary['seat_hours_still_needed']:.2f} h</li>
</ul>
<table><tr><th>라이선스 feature</th><th>필요 실행 수</th><th>seat-hours</th><th>보유 seat</th><th>대기 시간(h)</th></tr>{lic_rows}</table>
{_chart(summary)}
<h2>실행별 분류 (라이선스 필요 항목이 우선순위 순으로 먼저)</h2>
<table><tr><th>실행</th><th>분류</th><th>소자</th><th>필요 라이선스</th><th>사유 / 주의</th><th>SimTCAD</th><th>보정 신뢰도</th><th>commercial TCAD 시간(s)</th></tr>
{''.join(rows)}</table>
</body></html>
"""
