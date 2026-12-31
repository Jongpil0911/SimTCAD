"""`simtcad lit` command group: weekly literature watch and replication."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from typing import Any

from simtcad.lit import fetch as F
from simtcad.lit import paths
from simtcad.lit.config import LitConfig, load_config, parse_cap, save_config
from simtcad.lit.llm import backend_name, detect_backend
from simtcad.lit.themes import Theme, add_theme, edit_theme, import_examples, load_themes, remove_theme

NO_THEMES_MSG = ("설정된 테마가 없습니다. 아무 작업도 하지 않습니다. "
                 "'simtcad lit theme add <이름> --keywords ...' 로 추가하거나 "
                 "'simtcad lit theme init --example' 로 예시 템플릿을 가져오세요.\n"
                 "No themes configured; nothing to do. Add one with 'simtcad lit theme add' "
                 "or import the example template with 'simtcad lit theme init --example'.")


def _split(values: list[str] | None) -> list[str] | None:
    if values is None:
        return None
    out: list[str] = []
    for v in values:
        out.extend(x.strip() for x in v.split(",") if x.strip())
    return out


def add_lit_parser(sub: Any) -> None:
    p = sub.add_parser("lit", help="Weekly literature watch: themes, fetch, trends, replication, report, schedule")
    ls = p.add_subparsers(dest="lit_cmd", required=True)

    th = ls.add_parser("theme", help="Manage user-defined themes (~/.simtcad/lit/themes.toml)")
    ts = th.add_subparsers(dest="theme_cmd", required=True)
    ts.add_parser("list", help="List configured themes")
    pa = ts.add_parser("add", help="Add a theme")
    pa.add_argument("name")
    pe = ts.add_parser("edit", help="Edit a theme")
    pe.add_argument("name")
    pe.add_argument("--rename", default=None)
    for q in (pa, pe):
        q.add_argument("--keywords", nargs="+", default=None, help="Keywords/phrases (comma or space separated)")
        q.add_argument("--queries", nargs="+", default=None, help="Search queries (default: keywords)")
        q.add_argument("--categories", nargs="+", default=None, help="Optional arXiv categories, e.g. cond-mat.mes-hall")
        q.add_argument("--device", default=None, help="Optional SimTCAD device-type hint for replication")
        q.add_argument("--title", default=None)
    pa.add_argument("--replace", action="store_true")
    pr = ts.add_parser("remove", help="Remove a theme")
    pr.add_argument("name")
    pi = ts.add_parser("init", help="Import the example theme template")
    pi.add_argument("--example", action="store_true", required=True, help="Import the bundled example themes")
    pi.add_argument("--force", action="store_true", help="Overwrite existing themes with the same name")
    psh = ts.add_parser("show", help="Show one theme")
    psh.add_argument("name")

    def common(q: argparse.ArgumentParser) -> None:
        q.add_argument("--theme", nargs="+", default=None, help="Restrict to these theme names")
        q.add_argument("--provider", default="auto", help="AI backend: auto|anthropic|openai|xai|claude-cli|none")

    pf = ls.add_parser("fetch", help="Fetch papers for the configured themes and store the weekly JSONL")
    common(pf)
    pf.add_argument("--days", type=int, default=7)
    pf.add_argument("--sources", default=None, help="Comma list: arxiv,openalex,semanticscholar,crossref")
    pf.add_argument("--week", default=None, help="Week label YYYY-Www (default: current ISO week)")
    pf.add_argument("--no-cache", action="store_true")
    pf.add_argument("--end", default=None, help="End date YYYY-MM-DD (default: today)")

    pt = ls.add_parser("trends", help="Trend analysis over stored weeks")
    common(pt)
    pt.add_argument("--weeks", type=int, default=8, help="Number of past weeks to include")
    pt.add_argument("--week", default=None)

    prep = ls.add_parser("replicate", help="Classify and replicate open-access papers of a stored week")
    common(prep)
    _rep_args(prep)

    prp = ls.add_parser("report", help="Write the weekly Markdown + HTML report from stored results")
    prp.add_argument("--week", default=None)

    pw = ls.add_parser("weekly", help="fetch + trends + replicate + report (for the scheduler)")
    common(pw)
    pw.add_argument("--days", type=int, default=7)
    pw.add_argument("--sources", default=None)
    pw.add_argument("--weeks", type=int, default=8)
    pw.add_argument("--no-replicate", action="store_true")
    _rep_args(pw)

    ps = ls.add_parser("schedule", help="Preview or write a weekly schedule (does not enable it)")
    g = ps.add_mutually_exclusive_group()
    g.add_argument("--print", dest="preview", action="store_true", help="Preview only (default)")
    g.add_argument("--install", action="store_true", help="Write schedule files under ~/.simtcad/lit/schedule/")
    ps.add_argument("--backend", default="auto", choices=["auto", "systemd", "launchd", "cron"])
    ps.add_argument("--day", default="monday")
    ps.add_argument("--time", default="07:00")

    pc = ls.add_parser("config", help="Show or change settings (replication cap, budgets)")
    pc.add_argument("--max-replications", default=None, help="Weekly replication cap; 0 or none = unlimited")
    pc.add_argument("--time-budget", default=None, help="Replication time budget in seconds, or none")
    pc.add_argument("--cost-budget", default=None, help="Estimated LLM cost budget in USD, or none")
    pc.add_argument("--timeout", type=float, default=None, help="Per-simulation timeout in seconds")

    ls.add_parser("status", help="Show lit home, themes, stored weeks, backend")


def _rep_args(q: argparse.ArgumentParser) -> None:
    q.add_argument("--week", default=None)
    q.add_argument("--max-replications", default=None,
                   help="Max papers to attempt this run; 0 or none = unlimited (default: config, unlimited)")
    q.add_argument("--time-budget", type=float, default=None, help="Optional replication time budget (seconds)")
    q.add_argument("--cost-budget", type=float, default=None, help="Optional estimated LLM cost budget (USD)")
    q.add_argument("--timeout", type=float, default=None, help="Per-simulation timeout (seconds)")
    q.add_argument("--no-fulltext", action="store_true", help="Use title/abstract only (no OA HTML fetch)")


def _themes_for(args: argparse.Namespace) -> list[Theme]:
    themes = load_themes()
    sel = _split(getattr(args, "theme", None))
    if sel:
        names = {t.name for t in themes}
        missing = [s for s in sel if s not in names]
        if missing:
            raise ValueError(f"unknown theme(s): {', '.join(missing)}")
        themes = [t for t in themes if t.name in sel]
    return themes


def _print(obj: Any) -> None:
    print(json.dumps(obj, ensure_ascii=False, indent=2, default=str))


def _log(msg: str) -> None:
    print(msg, file=sys.stderr)


def _week(args: argparse.Namespace) -> str:
    return getattr(args, "week", None) or F.week_label()


def _do_fetch(args: argparse.Namespace, cfg: LitConfig, themes: list[Theme]) -> dict[str, Any]:
    sources = [s.strip() for s in args.sources.split(",")] if getattr(args, "sources", None) else cfg.sources
    end = dt.date.fromisoformat(args.end) if getattr(args, "end", None) else None
    res = F.fetch_window(themes, days=args.days, sources=sources, max_results=cfg.max_results_per_query,
                         mailto=cfg.mailto, cache=not getattr(args, "no_cache", False), end=end, log=_log)
    from simtcad.lit.trends import filter_relevant
    relevant = filter_relevant(res["records"], themes)
    week = _week(args)
    meta = {"start": res["start"], "end": res["end"], "sources": sources, "themes": [t.name for t in themes],
            "raw_count": res["raw_count"], "deduped_count": len(res["records"]), "errors": res["errors"],
            "fetched_at": dt.datetime.now().isoformat(timespec="seconds")}
    path = F.save_week(week, relevant, meta)
    return {"week": week, "path": str(path), "raw": res["raw_count"], "deduped": len(res["records"]),
            "relevant": len(relevant), "errors": res["errors"],
            "per_theme": {t.name: sum(1 for r in relevant if t.name in r["themes"]) for t in themes}}


def _load_weeks(n: int, current: str) -> dict[str, list[dict[str, Any]]]:
    labels = [w for w in F.list_weeks() if w <= current]
    labels = labels[-n:] if n > 0 else labels
    if current not in labels:
        labels.append(current)
    return {w: F.load_week(w)[0] for w in sorted(labels)}


def _do_trends(args: argparse.Namespace, themes: list[Theme], week: str) -> dict[str, Any]:
    from simtcad.lit.trends import analyze
    backend = detect_backend(getattr(args, "provider", "auto"))
    weeks = _load_weeks(getattr(args, "weeks", 8), week)
    tr = analyze(weeks, week, themes, backend)
    tr["backend"] = backend_name(backend)
    out = paths.reports_dir() / week
    out.mkdir(parents=True, exist_ok=True)
    (out / "trends.json").write_text(json.dumps(tr, ensure_ascii=False, indent=2), encoding="utf-8")
    return tr


def _do_replicate(args: argparse.Namespace, cfg: LitConfig, themes: list[Theme], week: str) -> dict[str, Any]:
    from simtcad.lit.replicate import run_replication
    records, _ = F.load_week(week)
    names = {t.name for t in themes}
    records = [r for r in records if names & set(r.get("themes", []))]
    cap = cfg.max_replications if args.max_replications is None else parse_cap(args.max_replications)
    tb = args.time_budget if args.time_budget is not None else cfg.time_budget_s
    cb = args.cost_budget if args.cost_budget is not None else cfg.cost_budget_usd
    timeout = args.timeout if args.timeout is not None else cfg.timeout_s
    backend = detect_backend(getattr(args, "provider", "auto"))
    hints = {t.name: t.device_type for t in themes}
    rep = run_replication(records, week, backend, cap, tb, cb, cfg.llm_cost_per_call_usd, timeout, cfg.pass_rel_tol,
                          hints, not getattr(args, "no_fulltext", False), _log)
    out = paths.reports_dir() / week
    out.mkdir(parents=True, exist_ok=True)
    (out / "replication.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return rep


def _do_report(week: str) -> dict[str, str]:
    from simtcad.lit.report import write_report
    records, meta = F.load_week(week)
    out = paths.reports_dir() / week
    trends = json.loads((out / "trends.json").read_text(encoding="utf-8")) if (out / "trends.json").is_file() else \
        {"weeks": [week], "counts": {}, "themes": {}}
    rep = json.loads((out / "replication.json").read_text(encoding="utf-8")) if (out / "replication.json").is_file() else None
    meta = dict(meta)
    meta["backend"] = trends.get("backend", (rep or {}).get("backend", "none"))
    return write_report(week, trends, records, rep, meta)


def _none_or_float(v: str) -> float | None:
    return None if v.strip().lower() in ("none", "unset", "") else float(v)


def run_lit(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    try:
        if args.lit_cmd == "theme":
            return _theme(args)
        if args.lit_cmd == "config":
            cfg = load_config()
            if args.max_replications is not None:
                cfg.max_replications = parse_cap(args.max_replications)
            if args.time_budget is not None:
                cfg.time_budget_s = _none_or_float(args.time_budget)
            if args.cost_budget is not None:
                cfg.cost_budget_usd = _none_or_float(args.cost_budget)
            if args.timeout is not None:
                cfg.timeout_s = args.timeout
            if any(v is not None for v in (args.max_replications, args.time_budget, args.cost_budget, args.timeout)):
                save_config(cfg)
            _print(cfg.to_dict())
            return 0
        if args.lit_cmd == "schedule":
            from simtcad.lit import schedule
            if args.install:
                _print(schedule.write_schedule(args.backend, args.day, args.time))
            else:
                files = schedule.render(args.backend, args.day, args.time)
                print(f"# backend: {files['backend']}")
                for k, v in files.items():
                    if k in ("backend", "activate"):
                        continue
                    print(f"# ---- {k} ----")
                    print(v)
                print(f"# activate manually: {files['activate']}")
            return 0
        if args.lit_cmd == "status":
            _print({"lit_home": str(paths.lit_home()), "themes": [t.name for t in load_themes()],
                    "weeks": F.list_weeks(), "backend": backend_name(detect_backend()),
                    "config": load_config().to_dict()})
            return 0

        cfg = load_config()
        if args.lit_cmd == "report":
            _print(_do_report(_week(args)))
            return 0
        themes = _themes_for(args)
        if not themes:
            print(NO_THEMES_MSG)
            return 0
        week = _week(args)
        if args.lit_cmd == "fetch":
            _print(_do_fetch(args, cfg, themes))
            return 0
        if args.lit_cmd == "trends":
            tr = _do_trends(args, themes, week)
            _print({k: {"count": v["count"], "rising": [x["term"] for x in v["rising"][:5]], "summary": v["summary"]}
                    for k, v in tr["themes"].items()})
            return 0
        if args.lit_cmd == "replicate":
            rep = _do_replicate(args, cfg, themes, week)
            _print({k: rep[k] for k in ("attempted", "processed_oa", "candidates_oa", "not_oa", "counts", "stop_reason", "backend")})
            return 0
        if args.lit_cmd == "weekly":
            summary: dict[str, Any] = {"fetch": _do_fetch(args, cfg, themes)}
            week = summary["fetch"]["week"]
            _do_trends(args, themes, week)
            if not args.no_replicate:
                rep = _do_replicate(args, cfg, themes, week)
                summary["replication"] = {k: rep[k] for k in ("attempted", "processed_oa", "candidates_oa", "not_oa", "counts", "stop_reason")}
            summary["report"] = _do_report(week)
            _print(summary)
            return 0
    except (ValueError, KeyError, FileNotFoundError) as exc:
        parser.exit(2, f"simtcad lit: {exc}\n")
    return 1


def _theme(args: argparse.Namespace) -> int:
    cmd = args.theme_cmd
    if cmd == "list":
        themes = load_themes()
        if not themes:
            print(NO_THEMES_MSG)
        else:
            _print([t.to_dict() for t in themes])
        return 0
    if cmd == "show":
        for t in load_themes():
            if t.name == args.name:
                _print(t.to_dict())
                return 0
        raise KeyError(f"theme {args.name!r} not found")
    if cmd == "add":
        t = Theme(args.name, keywords=_split(args.keywords) or [], queries=_split(args.queries) or [],
                  arxiv_categories=_split(args.categories) or [], device_type=args.device or "", title=args.title or "")
        _print(add_theme(t, replace=args.replace).to_dict())
        return 0
    if cmd == "edit":
        t = edit_theme(args.name, keywords=_split(args.keywords), queries=_split(args.queries),
                       arxiv_categories=_split(args.categories), device_type=args.device, title=args.title,
                       new_name=args.rename)
        _print(t.to_dict())
        return 0
    if cmd == "remove":
        ok = remove_theme(args.name)
        _print({"removed": ok, "name": args.name})
        return 0 if ok else 1
    if cmd == "init":
        _print([t.name for t in import_examples(force=args.force)])
        return 0
    return 1
