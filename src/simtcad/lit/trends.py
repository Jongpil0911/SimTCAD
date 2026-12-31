"""Trend analysis: per-theme weekly counts, rising keywords/n-grams, top-cited new papers,
and a summary (LLM when a backend exists, otherwise deterministic extractive)."""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

from simtcad.lit.themes import Theme

_STOP = set("""
a an the and or of in on for to with by from at as is are was were be been being this that these those
we our it its their they which using used use based via into than then also can may has have had not no
such between both more most over under about after before during through within without where when while
paper study studies results result show shows shown propose proposed present presents presented demonstrate
demonstrated report reported investigate investigated method methods approach new novel high low abstract abstracts copyright reserved rights license article articles
device devices method results using study paperelsevier elsevier springer
""".split())

_TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9\-/+]*[A-Za-z0-9+]|[A-Za-z]")


def _norm_phrase(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower().replace("\u2013", "-").replace("\u2014", "-")).strip()


def matches_theme(rec: dict[str, Any], theme: Theme) -> bool:
    """Theme membership: tagged at fetch time, or any keyword/query phrase appears in title+abstract."""
    if theme.name in (rec.get("themes") or []):
        text = _norm_phrase((rec.get("title") or "") + " " + (rec.get("abstract") or ""))
        phrases = [_norm_phrase(p) for p in (theme.keywords + theme.queries) if p.strip()]
        if not phrases:
            return True
        for p in phrases:
            if p in text:
                return True
            toks = [t for t in re.split(r"[\s\-/]+", p) if len(t) > 1]
            if toks and all(re.search(r"(?<![a-z0-9])" + re.escape(t) + r"(?![a-z0-9])", text) for t in toks):
                return True
        return False
    return False


def filter_relevant(records: list[dict[str, Any]], themes: list[Theme]) -> list[dict[str, Any]]:
    """Drop records whose title/abstract do not mention any phrase of the themes they were fetched for."""
    out = []
    by_name = {t.name: t for t in themes}
    for r in records:
        keep = [tn for tn in r.get("themes", []) if tn in by_name and matches_theme(r, by_name[tn])]
        if keep:
            r = dict(r)
            r["themes"] = keep
            out.append(r)
    return out


def ngrams(text: str, ns: tuple[int, ...] = (1, 2, 3)) -> list[str]:
    toks = [t.lower() for t in _TOKEN.findall(text or "")]
    out: list[str] = []
    for n in ns:
        for i in range(len(toks) - n + 1):
            gram = toks[i:i + n]
            if gram[0] in _STOP or gram[-1] in _STOP:
                continue
            if n == 1 and (gram[0] in _STOP or len(gram[0]) < 3):
                continue
            if all(g in _STOP for g in gram):
                continue
            out.append(" ".join(gram))
    return out


def theme_counts(weeks: dict[str, list[dict[str, Any]]], themes: list[Theme]) -> dict[str, dict[str, int]]:
    res: dict[str, dict[str, int]] = {}
    for t in themes:
        res[t.name] = {w: sum(1 for r in recs if t.name in (r.get("themes") or [])) for w, recs in weeks.items()}
    return res


def rising_terms(current: list[dict[str, Any]], previous: list[dict[str, Any]], top: int = 10) -> list[dict[str, Any]]:
    """Terms whose normalized document frequency increased most vs previous weeks (smoothed ratio).

    With no previous-week data there is no baseline, so an empty list is returned (callers show top terms).
    """
    if not previous:
        return []

    def counts(recs: list[dict[str, Any]]) -> tuple[Counter, int]:
        c: Counter = Counter()
        for r in recs:
            c.update(set(ngrams((r.get("title") or "") + ". " + (r.get("abstract") or ""))))
        return c, max(1, len(recs))

    cc, nc = counts(current)
    pc, npv = counts(previous)
    rows = []
    for term, k in cc.items():
        if k < 2 and nc >= 4:
            continue
        f_now = k / nc
        f_prev = pc.get(term, 0) / npv
        score = (f_now + 1.0 / (nc + npv)) / (f_prev + 1.0 / (nc + npv))
        rows.append({"term": term, "count_now": k, "count_prev": pc.get(term, 0),
                     "freq_now": round(f_now, 4), "freq_prev": round(f_prev, 4), "rise": round(score, 3)})
    rows.sort(key=lambda x: (-x["rise"], -x["count_now"], x["term"]))
    return rows[:top]


def top_terms(recs: list[dict[str, Any]], top: int = 10) -> list[tuple[str, int]]:
    c: Counter = Counter()
    for r in recs:
        c.update(set(ngrams(r.get("title") or "")))
    return c.most_common(top)


def top_cited(recs: list[dict[str, Any]], top: int = 5) -> list[dict[str, Any]]:
    return sorted(recs, key=lambda r: (-int(r.get("cited_by") or 0), r.get("published", "")))[:top]


def _first_sentences(text: str, n: int = 2) -> str:
    parts = re.split(r"(?<=[.!?])\s+", text or "")
    return " ".join(parts[:n]).strip()


def extractive_summary(theme: Theme, recs: list[dict[str, Any]], rising: list[dict[str, Any]], lang: str = "ko") -> str:
    tops = ", ".join(f"{t}({k})" for t, k in top_terms(recs, 6)) or "-"
    rise = ", ".join(x["term"] for x in rising[:5]) or ("비교할 이전 주 데이터 없음" if lang == "ko" else "no previous weeks to compare")
    heads = "; ".join(r.get("title", "") for r in top_cited(recs, 3)) or "-"
    if lang == "ko":
        return (f"[{theme.title or theme.name}] 이번 주 관련 논문 {len(recs)}편. 주요 용어: {tops}. "
                f"상승 키워드: {rise}. 대표 논문: {heads}.")
    return (f"[{theme.title or theme.name}] {len(recs)} related papers this week. Top terms: {tops}. "
            f"Rising keywords: {rise}. Representative papers: {heads}.")


def llm_summary(backend: Any, theme: Theme, recs: list[dict[str, Any]], rising: list[dict[str, Any]]) -> str | None:
    if backend is None or not recs:
        return None
    listing = "\n".join(f"- {r.get('title', '')}: {_first_sentences(r.get('abstract', ''), 2)[:400]}" for r in recs[:25])
    system = ("You summarize weekly semiconductor/TCAD research trends for an engineer. "
              "Write 3-5 sentences in Korean. Return JSON {\"summary_ko\": \"...\"}.")
    user = (f"Theme: {theme.title or theme.name}\nRising keywords: {', '.join(x['term'] for x in rising[:8])}\n"
            f"Papers:\n{listing}")
    try:
        out = backend.complete_json(system, user)
        s = out.get("summary_ko") or out.get("summary")
        return str(s) if s else None
    except Exception:
        return None


def analyze(weeks: dict[str, list[dict[str, Any]]], current_week: str, themes: list[Theme],
            backend: Any = None, lang: str = "ko") -> dict[str, Any]:
    labels = sorted(weeks)
    cur = weeks.get(current_week, [])
    prev: list[dict[str, Any]] = []
    for w in labels:
        if w < current_week:
            prev.extend(weeks[w])
    counts = theme_counts({w: weeks[w] for w in labels}, themes)
    per_theme = {}
    for t in themes:
        cur_t = [r for r in cur if t.name in (r.get("themes") or [])]
        prev_t = [r for r in prev if t.name in (r.get("themes") or [])]
        rising = rising_terms(cur_t, prev_t)
        summary = llm_summary(backend, t, cur_t, rising)
        per_theme[t.name] = {
            "title": t.title or t.name,
            "count": len(cur_t),
            "oa_count": sum(1 for r in cur_t if r.get("is_oa")),
            "rising": rising,
            "has_baseline": bool(prev),
            "top_terms": top_terms(cur_t),
            "top_cited": [{k: r.get(k) for k in ("id", "title", "cited_by", "url", "published", "is_oa")}
                          for r in top_cited(cur_t)],
            "summary": summary or extractive_summary(t, cur_t, rising, lang),
            "summary_source": "llm" if summary else "extractive",
        }
    return {"weeks": labels, "current_week": current_week, "counts": counts, "themes": per_theme,
            "total": len(cur)}
