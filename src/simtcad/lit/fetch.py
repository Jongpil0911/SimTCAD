"""Paper fetchers for free scholarly APIs: arXiv, OpenAlex, Semantic Scholar, Crossref.

- polite rate limiting per host, retries with backoff on 429/5xx
- on-disk response cache under ~/.simtcad/lit/cache
- normalization to a common record, dedupe by DOI / arXiv id / normalized title
- weekly JSONL store under ~/.simtcad/lit/weeks/YYYY-Www.jsonl
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Callable

from simtcad.lit import paths
from simtcad.lit.themes import Theme

USER_AGENT = "SimTCAD-litwatch/0.1 (https://github.com/; mailto:{mailto})"
MIN_INTERVAL = {"arxiv": 3.0, "openalex": 0.5, "semanticscholar": 1.5, "crossref": 1.0}
_last_call: dict[str, float] = {}


class FetchError(RuntimeError):
    pass


def _http_get(url: str, timeout: float = 30.0) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT.format(mailto="simtcad@example.org"),
                                               "Accept": "*/*"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


# Injectable for tests
HTTP_GET: Callable[[str], bytes] = _http_get
SLEEP: Callable[[float], None] = time.sleep


def _throttle(source: str) -> None:
    gap = MIN_INTERVAL.get(source, 1.0)
    last = _last_call.get(source)
    if last is not None:
        wait = gap - (time.monotonic() - last)
        if wait > 0:
            SLEEP(wait)
    _last_call[source] = time.monotonic()


def cached_get(url: str, source: str, cache: bool = True, ttl_s: float = 6 * 3600, retries: int = 3) -> bytes:
    cdir = paths.cache_dir() / source
    key = hashlib.sha1(url.encode("utf-8")).hexdigest()
    cpath = cdir / f"{key}.bin"
    if cache and cpath.is_file() and (time.time() - cpath.stat().st_mtime) < ttl_s:
        return cpath.read_bytes()
    last_exc: Exception | None = None
    for attempt in range(retries):
        _throttle(source)
        try:
            body = HTTP_GET(url)
            if cache:
                cdir.mkdir(parents=True, exist_ok=True)
                cpath.write_bytes(body)
            return body
        except urllib.error.HTTPError as exc:
            last_exc = exc
            if exc.code in (429, 500, 502, 503, 504) and attempt < retries - 1:
                retry_after = 0.0
                try:
                    retry_after = float(exc.headers.get("Retry-After") or 0)
                except (TypeError, ValueError, AttributeError):
                    retry_after = 0.0
                SLEEP(min(20.0, max(retry_after, 3.0 * (2 ** attempt) * (2 if source == "semanticscholar" else 1))))
                continue
            break
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_exc = exc
            if attempt < retries - 1:
                SLEEP(2.0 * (attempt + 1))
                continue
            break
    raise FetchError(f"{source}: {last_exc}")


# ---------------------------------------------------------------- normalization helpers

def norm_doi(doi: str | None) -> str:
    if not doi:
        return ""
    d = str(doi).strip().lower()
    d = re.sub(r"^https?://(dx\.)?doi\.org/", "", d)
    d = re.sub(r"^doi:", "", d)
    return d if d.startswith("10.") else ""


def norm_arxiv(aid: str | None) -> str:
    if not aid:
        return ""
    a = str(aid).strip()
    a = re.sub(r"^https?://arxiv\.org/(abs|pdf)/", "", a, flags=re.I)
    a = re.sub(r"^arxiv:", "", a, flags=re.I)
    a = re.sub(r"v\d+$", "", a)
    a = a.replace(".pdf", "")
    return a.lower()


_ARXIV_URL_RE = re.compile(r"arxiv\.org/(?:abs|pdf|html)/([^\s?#]+)", re.I)


def arxiv_from_url(*urls: str | None) -> str:
    for u in urls:
        m = _ARXIV_URL_RE.search(str(u or ""))
        if m:
            return norm_arxiv(m.group(1))
    return ""


def _arxiv_from_doi(doi: str) -> str:
    m = re.match(r"10\.48550/arxiv\.(.+)$", doi)
    return norm_arxiv(m.group(1)) if m else ""


def norm_title(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (title or "").lower())


def _clean(text: str | None) -> str:
    if not text:
        return ""
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _record(**kw: Any) -> dict[str, Any]:
    rec = {
        "title": "", "abstract": "", "doi": "", "arxiv_id": "", "published": "", "authors": [],
        "url": "", "oa_url": "", "is_oa": False, "cited_by": 0, "venue": "", "sources": [], "themes": [],
    }
    rec.update(kw)
    return rec


# ---------------------------------------------------------------- arXiv

_ATOM = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}


def arxiv_query(theme: Theme, query: str, start: dt.date, end: dt.date, max_results: int) -> str:
    terms = " OR ".join(f'all:"{p.strip()}"' if " " in p.strip() else f"all:{p.strip()}"
                        for p in re.split(r"\s+OR\s+", query) if p.strip())
    q = f"({terms})"
    if theme.arxiv_categories:
        q += " AND (" + " OR ".join(f"cat:{c}" for c in theme.arxiv_categories) + ")"
    q += f" AND submittedDate:[{start:%Y%m%d}0000 TO {end:%Y%m%d}2359]"
    params = {"search_query": q, "start": 0, "max_results": max_results,
              "sortBy": "submittedDate", "sortOrder": "descending"}
    return "https://export.arxiv.org/api/query?" + urllib.parse.urlencode(params)


def parse_arxiv(body: bytes) -> list[dict[str, Any]]:
    root = ET.fromstring(body)
    out = []
    for e in root.findall("a:entry", _ATOM):
        eid = (e.findtext("a:id", "", _ATOM) or "").strip()
        if "/api/errors" in eid:
            continue
        aid = norm_arxiv(eid)
        doi = norm_doi(e.findtext("arxiv:doi", "", _ATOM))
        pdf = ""
        for link in e.findall("a:link", _ATOM):
            if link.get("title") == "pdf" or link.get("type") == "application/pdf":
                pdf = link.get("href", "")
        published = (e.findtext("a:published", "", _ATOM) or "")[:10]
        out.append(_record(
            title=_clean(e.findtext("a:title", "", _ATOM)),
            abstract=_clean(e.findtext("a:summary", "", _ATOM)),
            doi=doi, arxiv_id=aid, published=published,
            authors=[_clean(a.findtext("a:name", "", _ATOM)) for a in e.findall("a:author", _ATOM)],
            url=f"https://arxiv.org/abs/{aid}" if aid else eid,
            oa_url=pdf or (f"https://arxiv.org/pdf/{aid}" if aid else ""),
            is_oa=bool(aid),
            venue="arXiv",
            sources=["arxiv"],
        ))
    return out


# ---------------------------------------------------------------- OpenAlex

def openalex_abstract(inv: dict[str, list[int]] | None) -> str:
    if not inv:
        return ""
    pos: dict[int, str] = {}
    for word, idxs in inv.items():
        for i in idxs:
            pos[int(i)] = word
    return " ".join(pos[i] for i in sorted(pos))


def openalex_query(query: str, start: dt.date, end: dt.date, max_results: int, mailto: str = "") -> str:
    params = {
        "search": query,
        "filter": f"from_publication_date:{start.isoformat()},to_publication_date:{end.isoformat()}",
        "per-page": min(max_results, 200),
        "sort": "publication_date:desc",
    }
    if mailto:
        params["mailto"] = mailto
    return "https://api.openalex.org/works?" + urllib.parse.urlencode(params)


def parse_openalex(body: bytes) -> list[dict[str, Any]]:
    data = json.loads(body.decode("utf-8"))
    out = []
    for w in data.get("results", []):
        doi = norm_doi(w.get("doi"))
        ids = w.get("ids") or {}
        oa = w.get("open_access") or {}
        best0 = w.get("best_oa_location") or {}
        aid = (norm_arxiv(ids.get("arxiv")) or _arxiv_from_doi(doi)
               or arxiv_from_url(best0.get("pdf_url"), best0.get("landing_page_url"), oa.get("oa_url")))
        best = w.get("best_oa_location") or {}
        oa_url = best.get("pdf_url") or oa.get("oa_url") or best.get("landing_page_url") or ""
        if aid and not oa_url:
            oa_url = f"https://arxiv.org/pdf/{aid}"
        loc = w.get("primary_location") or {}
        src = (loc.get("source") or {}) if isinstance(loc, dict) else {}
        out.append(_record(
            title=_clean(w.get("title") or w.get("display_name")),
            abstract=_clean(openalex_abstract(w.get("abstract_inverted_index"))),
            doi=doi, arxiv_id=aid, published=(w.get("publication_date") or "")[:10],
            authors=[_clean((a.get("author") or {}).get("display_name")) for a in w.get("authorships", [])][:20],
            url=w.get("doi") or w.get("id") or "",
            oa_url=oa_url if (oa.get("is_oa") or aid) else "",
            is_oa=bool(oa.get("is_oa") or aid),
            cited_by=int(w.get("cited_by_count") or 0),
            venue=_clean(src.get("display_name")),
            sources=["openalex"],
        ))
    return out


# ---------------------------------------------------------------- Semantic Scholar

def s2_query(query: str, start: dt.date, end: dt.date, max_results: int) -> str:
    params = {
        "query": query,
        "fields": "title,abstract,externalIds,publicationDate,year,citationCount,isOpenAccess,openAccessPdf,url,venue,authors",
        "publicationDateOrYear": f"{start.isoformat()}:{end.isoformat()}",
        "limit": min(max_results, 100),
    }
    return "https://api.semanticscholar.org/graph/v1/paper/search?" + urllib.parse.urlencode(params)


def parse_s2(body: bytes) -> list[dict[str, Any]]:
    data = json.loads(body.decode("utf-8"))
    out = []
    for p in data.get("data", []) or []:
        ext = p.get("externalIds") or {}
        doi = norm_doi(ext.get("DOI"))
        oap = p.get("openAccessPdf") or {}
        aid = norm_arxiv(ext.get("ArXiv")) or _arxiv_from_doi(doi) or arxiv_from_url(oap.get("url"))
        oa_url = oap.get("url") or ""
        is_oa = bool(p.get("isOpenAccess") or aid)
        if aid and not oa_url:
            oa_url = f"https://arxiv.org/pdf/{aid}"
        out.append(_record(
            title=_clean(p.get("title")), abstract=_clean(p.get("abstract")), doi=doi, arxiv_id=aid,
            published=(p.get("publicationDate") or (str(p["year"]) if p.get("year") else ""))[:10],
            authors=[_clean(a.get("name")) for a in p.get("authors") or []][:20],
            url=p.get("url") or "", oa_url=oa_url if is_oa else "", is_oa=is_oa,
            cited_by=int(p.get("citationCount") or 0), venue=_clean(p.get("venue")), sources=["semanticscholar"],
        ))
    return out


# ---------------------------------------------------------------- Crossref

def crossref_query(query: str, start: dt.date, end: dt.date, max_results: int, mailto: str = "") -> str:
    params = {
        "query.bibliographic": query,
        "filter": f"from-pub-date:{start.isoformat()},until-pub-date:{end.isoformat()}",
        "rows": min(max_results, 100),
        "sort": "published", "order": "desc",
        "select": "DOI,title,abstract,published,author,is-referenced-by-count,container-title,URL,license,link",
    }
    if mailto:
        params["mailto"] = mailto
    return "https://api.crossref.org/works?" + urllib.parse.urlencode(params)


def _crossref_date(item: dict[str, Any]) -> str:
    for k in ("published", "published-online", "published-print", "issued", "created"):
        parts = (item.get(k) or {}).get("date-parts") or []
        if parts and parts[0]:
            p = list(parts[0]) + [1, 1]
            try:
                return dt.date(int(p[0]), int(p[1] or 1), int(p[2] or 1)).isoformat()
            except (TypeError, ValueError):
                continue
    return ""


def parse_crossref(body: bytes) -> list[dict[str, Any]]:
    data = json.loads(body.decode("utf-8"))
    out = []
    for it in (data.get("message") or {}).get("items", []):
        doi = norm_doi(it.get("DOI"))
        lic = " ".join((l.get("URL") or "") for l in it.get("license") or [])
        is_oa = "creativecommons.org" in lic
        oa_url = ""
        if is_oa:
            for l in it.get("link") or []:
                if l.get("content-type") == "application/pdf":
                    oa_url = l.get("URL", "")
                    break
        aid = _arxiv_from_doi(doi)
        out.append(_record(
            title=_clean(" ".join(it.get("title") or [])), abstract=_clean(it.get("abstract")),
            doi=doi, arxiv_id=aid, published=_crossref_date(it),
            authors=[_clean(f"{a.get('given', '')} {a.get('family', '')}") for a in it.get("author") or []][:20],
            url=it.get("URL") or (f"https://doi.org/{doi}" if doi else ""),
            oa_url=oa_url or (f"https://arxiv.org/pdf/{aid}" if aid else ""), is_oa=is_oa or bool(aid),
            cited_by=int(it.get("is-referenced-by-count") or 0),
            venue=_clean(" ".join(it.get("container-title") or [])), sources=["crossref"],
        ))
    return out


# ---------------------------------------------------------------- orchestration

def fetch_theme(theme: Theme, start: dt.date, end: dt.date, sources: list[str], max_results: int = 50,
                mailto: str = "", cache: bool = True, log: Callable[[str], None] | None = None) -> tuple[list[dict[str, Any]], list[str]]:
    records: list[dict[str, Any]] = []
    errors: list[str] = []
    for query in theme.search_queries():
        for src in sources:
            try:
                if src == "arxiv":
                    recs = parse_arxiv(cached_get(arxiv_query(theme, query, start, end, max_results), src, cache))
                elif src == "openalex":
                    recs = parse_openalex(cached_get(openalex_query(query, start, end, max_results, mailto), src, cache))
                elif src == "semanticscholar":
                    recs = parse_s2(cached_get(s2_query(query, start, end, max_results), src, cache))
                elif src == "crossref":
                    recs = parse_crossref(cached_get(crossref_query(query, start, end, max_results, mailto), src, cache))
                else:
                    errors.append(f"unknown source {src}")
                    continue
            except (FetchError, ET.ParseError, ValueError, KeyError) as exc:
                errors.append(f"{theme.name}/{src}/{query}: {exc}")
                continue
            for r in recs:
                r["themes"] = [theme.name]
            records.extend(recs)
            if log:
                log(f"{theme.name} {src} '{query}': {len(recs)}")
    return records, errors


def _keys(r: dict[str, Any]) -> list[str]:
    ks = []
    if r.get("doi") and not _arxiv_from_doi(r["doi"]):
        ks.append("doi:" + r["doi"])
    if r.get("arxiv_id"):
        ks.append("arxiv:" + r["arxiv_id"])
    if r.get("title"):
        ks.append("title:" + norm_title(r["title"]))
    return ks


def dedupe(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge records that share a DOI, an arXiv id, or a normalized title."""
    merged: list[dict[str, Any]] = []
    index: dict[str, int] = {}
    for r in records:
        ks = _keys(r)
        hit = next((index[k] for k in ks if k in index), None)
        if hit is None:
            m = dict(r)
            m["sources"] = list(r.get("sources", []))
            m["themes"] = list(r.get("themes", []))
            merged.append(m)
            hit = len(merged) - 1
        else:
            m = merged[hit]
            for k in ("doi", "arxiv_id", "published", "url", "oa_url", "venue"):
                if not m.get(k) and r.get(k):
                    m[k] = r[k]
            if len(r.get("abstract") or "") > len(m.get("abstract") or ""):
                m["abstract"] = r["abstract"]
            if not m.get("authors") and r.get("authors"):
                m["authors"] = r["authors"]
            m["cited_by"] = max(int(m.get("cited_by") or 0), int(r.get("cited_by") or 0))
            m["is_oa"] = bool(m.get("is_oa") or r.get("is_oa"))
            for s in r.get("sources", []):
                if s not in m["sources"]:
                    m["sources"].append(s)
            for t in r.get("themes", []):
                if t not in m["themes"]:
                    m["themes"].append(t)
        for k in _keys(m):
            index[k] = hit
    for m in merged:
        if m.get("arxiv_id") and not m.get("oa_url"):
            m["oa_url"] = f"https://arxiv.org/pdf/{m['arxiv_id']}"
            m["is_oa"] = True
        m["id"] = ("doi:" + m["doi"]) if m.get("doi") and not _arxiv_from_doi(m["doi"]) else (
            "arxiv:" + m["arxiv_id"] if m.get("arxiv_id") else "title:" + norm_title(m.get("title", "")))
    return merged


def week_label(d: dt.date | None = None) -> str:
    d = d or dt.date.today()
    y, w, _ = d.isocalendar()
    return f"{y}-W{w:02d}"


def week_path(week: str) -> Path:
    return paths.weeks_dir() / f"{week}.jsonl"


def save_week(week: str, records: list[dict[str, Any]], meta: dict[str, Any] | None = None) -> Path:
    p = week_path(week)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        f.write(json.dumps({"_meta": meta or {}}, ensure_ascii=False) + "\n")
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return p


def load_week(week: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    p = week_path(week)
    if not p.is_file():
        return [], {}
    recs, meta = [], {}
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        if "_meta" in obj:
            meta = obj["_meta"]
        else:
            recs.append(obj)
    return recs, meta


def list_weeks() -> list[str]:
    d = paths.weeks_dir()
    if not d.is_dir():
        return []
    return sorted(p.stem for p in d.glob("*-W*.jsonl"))


def fetch_window(themes: list[Theme], days: int = 7, sources: list[str] | None = None, max_results: int = 50,
                 mailto: str = "", cache: bool = True, end: dt.date | None = None,
                 log: Callable[[str], None] | None = None) -> dict[str, Any]:
    end = end or dt.date.today()
    start = end - dt.timedelta(days=days - 1)
    sources = sources or ["arxiv", "openalex", "semanticscholar", "crossref"]
    allrecs: list[dict[str, Any]] = []
    errors: list[str] = []
    for t in themes:
        recs, errs = fetch_theme(t, start, end, sources, max_results, mailto, cache, log)
        allrecs.extend(recs)
        errors.extend(errs)
    deduped = dedupe(allrecs)
    # keep only records dated inside the window when a date is known
    kept = [r for r in deduped if not r.get("published") or start.isoformat() <= r["published"][:10] <= (end + dt.timedelta(days=1)).isoformat()]
    return {"start": start.isoformat(), "end": end.isoformat(), "sources": sources,
            "raw_count": len(allrecs), "records": kept, "errors": errors}
