"""Tests for the literature watch & replication feature (mocked HTTP, fake LLM backend)."""

from __future__ import annotations

import datetime as dt
import json
import urllib.error
import urllib.parse
from pathlib import Path

import pytest

from simtcad.lit import fetch as F
from simtcad.lit import paths
from simtcad.lit.config import load_config, parse_cap, save_config
from simtcad.lit.llm import detect_backend
from simtcad.lit.themes import Theme, add_theme, example_themes, load_themes, remove_theme

ARXIV_XML = b"""<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
  <entry>
    <id>http://arxiv.org/abs/2612.10001v1</id>
    <published>2026-12-28T00:00:00Z</published>
    <title>Gate length scaling of silicon MOSFET threshold voltage</title>
    <summary>We study a silicon MOSFET with gate length of 100 nm and oxide thickness of 5 nm. The threshold voltage is 0.45 V and the subthreshold swing is 85 mV/dec.</summary>
    <author><name>A. Author</name></author>
    <link title="pdf" href="http://arxiv.org/pdf/2612.10001v1" type="application/pdf"/>
  </entry>
  <entry>
    <id>http://arxiv.org/abs/2612.10002v2</id>
    <published>2026-12-27T00:00:00Z</published>
    <title>AlGaN/GaN HEMT with recessed gate</title>
    <summary>An AlGaN/GaN HEMT with barrier thickness of 20 nm. The threshold voltage is -3.2 V.</summary>
    <author><name>B. Author</name></author>
  </entry>
</feed>
"""

OPENALEX_JSON = json.dumps({"results": [
    {"id": "https://openalex.org/W1", "doi": "https://doi.org/10.1000/mosfet.1",
     "title": "Gate length scaling of silicon MOSFET threshold voltage",
     "publication_date": "2026-12-28", "cited_by_count": 3,
     "abstract_inverted_index": {"A": [0], "silicon": [1], "MOSFET": [2], "study": [3]},
     "open_access": {"is_oa": True, "oa_url": "https://arxiv.org/pdf/2612.10001"},
     "ids": {}, "authorships": []},
    {"id": "https://openalex.org/W2", "doi": "https://doi.org/10.1000/closed.2",
     "title": "MOSFET reliability under bias temperature instability",
     "publication_date": "2026-12-26", "cited_by_count": 1,
     "open_access": {"is_oa": False}, "ids": {}, "authorships": []},
]}).encode()

S2_JSON = json.dumps({"data": [
    {"paperId": "x", "title": "AlGaN/GaN HEMT with recessed gate", "abstract": "AlGaN/GaN HEMT",
     "externalIds": {"ArXiv": "2612.10002"}, "publicationDate": "2026-12-27", "citationCount": 7,
     "isOpenAccess": True, "openAccessPdf": {"url": "https://arxiv.org/pdf/2612.10002"}, "authors": []},
]}).encode()

CROSSREF_JSON = json.dumps({"message": {"items": [
    {"DOI": "10.1000/closed.2", "title": ["MOSFET reliability under bias temperature instability"],
     "published": {"date-parts": [[2026, 12, 26]]}, "is-referenced-by-count": 2, "container-title": ["J. Test"]},
]}}).encode()


@pytest.fixture(autouse=True)
def lit_home(tmp_path, monkeypatch):
    monkeypatch.setenv("SIMTCAD_LIT_HOME", str(tmp_path / "lit"))
    monkeypatch.setattr(F, "SLEEP", lambda s: None)
    F._last_call.clear()
    return tmp_path / "lit"


def fake_http(url: str) -> bytes:
    if "arxiv.org/api" in url:
        return ARXIV_XML
    if "openalex" in url:
        return OPENALEX_JSON
    if "semanticscholar" in url:
        return S2_JSON
    if "crossref" in url:
        return CROSSREF_JSON
    raise AssertionError(url)


@pytest.fixture
def mocked(monkeypatch):
    calls = []

    def get(url):
        calls.append(url)
        return fake_http(url)

    monkeypatch.setattr(F, "HTTP_GET", get)
    return calls


def test_no_themes_by_default_and_weekly_noop(capsys):
    from simtcad.cli import main
    assert load_themes() == []
    assert main(["lit", "weekly"]) == 0
    out = capsys.readouterr().out
    assert "No themes configured" in out
    assert not paths.weeks_dir().exists()


def test_theme_crud_and_example_import():
    from simtcad.cli import main
    assert main(["lit", "theme", "add", "gan", "--keywords", "GaN HEMT,AlGaN/GaN", "--categories",
                 "cond-mat.mes-hall", "--device", "gan_hemt"]) == 0
    t = load_themes()[0]
    assert t.keywords == ["GaN HEMT", "AlGaN/GaN"] and t.device_type == "gan_hemt"
    assert main(["lit", "theme", "edit", "gan", "--title", "GaN"]) == 0
    assert load_themes()[0].title == "GaN"
    with pytest.raises(ValueError):
        add_theme(Theme("gan"))
    assert main(["lit", "theme", "init", "--example"]) == 0
    names = [t.name for t in load_themes()]
    assert "gan" in names and {e.name for e in example_themes()} <= set(names)
    assert main(["lit", "theme", "remove", "gan"]) == 0
    assert "gan" not in [t.name for t in load_themes()]
    assert not remove_theme("nope")


def test_replication_cap_default_unlimited_and_budgets_unset():
    cfg = load_config()
    assert cfg.max_replications == 0
    assert cfg.time_budget_s is None and cfg.cost_budget_usd is None
    assert parse_cap("none") == 0 and parse_cap("unlimited") == 0 and parse_cap("5") == 5
    cfg.max_replications = 4
    cfg.time_budget_s = 120.0
    save_config(cfg)
    again = load_config()
    assert again.max_replications == 4 and again.time_budget_s == 120.0 and again.cost_budget_usd is None


def test_fetch_dedupe_cache_and_store(mocked):
    themes = [Theme("mosfet", keywords=["MOSFET"], queries=["MOSFET"]),
              Theme("gan", keywords=["GaN HEMT", "AlGaN/GaN"], queries=["GaN HEMT"])]
    res = F.fetch_window(themes, days=7, end=dt.date(2026, 12, 30))
    recs = res["records"]
    assert res["raw_count"] == 12  # mosfet: 1 query, gan: 2 keywords as queries; x 4 sources
    mos = [r for r in recs if "Gate length" in r["title"]]
    assert len(mos) == 1 and set(mos[0]["sources"]) == {"arxiv", "openalex"} and mos[0]["cited_by"] == 3
    assert mos[0]["arxiv_id"] == "2612.10001"
    gan = [r for r in recs if "HEMT" in r["title"]]
    assert len(gan) == 1 and set(gan[0]["sources"]) == {"arxiv", "semanticscholar"} and gan[0]["cited_by"] == 7
    closed = [r for r in recs if "reliability" in r["title"]]
    assert len(closed) == 1 and not closed[0]["is_oa"]
    n_calls = len(mocked)
    F.fetch_window(themes, days=7, end=dt.date(2026, 12, 30))
    assert len(mocked) == n_calls
    p = F.save_week("2026-W53", recs, {"start": res["start"]})
    loaded, meta = F.load_week("2026-W53")
    assert p.is_file() and len(loaded) == len(recs) and meta["start"] == res["start"]
    assert paths.cache_dir().is_dir()


def test_fetch_records_http_errors(monkeypatch):
    def boom(url):
        raise urllib.error.HTTPError(url, 429, "Too Many", {}, None)

    monkeypatch.setattr(F, "HTTP_GET", boom)
    res = F.fetch_window([Theme("t", keywords=["x"])], sources=["arxiv"])
    assert res["records"] == [] and res["errors"] and "429" in res["errors"][0]


def test_arxiv_query_uses_categories_and_dates():
    url = F.arxiv_query(Theme("g", arxiv_categories=["cond-mat.mes-hall"]), "GaN HEMT",
                        dt.date(2026, 12, 24), dt.date(2026, 12, 30), 10)
    q = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)["search_query"][0]
    assert 'all:"GaN HEMT"' in q and "cat:cond-mat.mes-hall" in q and "submittedDate:[202612240000" in q


def test_trends_counts_rising_and_relevance():
    from simtcad.lit.trends import analyze, filter_relevant
    th = [Theme("mosfet", keywords=["MOSFET"])]
    prev = [{"title": "MOSFET variability", "abstract": "random dopant fluctuation", "themes": ["mosfet"]}]
    cur = [{"title": "MOSFET self-heating", "abstract": "self-heating in MOSFET", "themes": ["mosfet"]},
           {"title": "Self-heating MOSFET", "abstract": "self-heating", "themes": ["mosfet"]},
           {"title": "Unrelated chemistry", "abstract": "nothing", "themes": ["mosfet"]}]
    rel = filter_relevant(cur, th)
    assert len(rel) == 2
    tr = analyze({"2026-W52": prev, "2026-W53": rel}, "2026-W53", th, backend=None)
    assert tr["counts"]["mosfet"] == {"2026-W52": 1, "2026-W53": 2}
    assert any("self-heating" in x["term"] for x in tr["themes"]["mosfet"]["rising"])
    assert tr["themes"]["mosfet"]["summary_source"] == "extractive"
    tr1 = analyze({"2026-W53": rel}, "2026-W53", th, backend=None)
    assert tr1["themes"]["mosfet"]["rising"] == []


class FakeLLM:
    provider = "fake"

    def __init__(self, deck=None):
        self.calls = 0
        self.deck = deck

    def complete_json(self, system, user):
        self.calls += 1
        if "summary_ko" in system:
            return {"summary_ko": "fake summary"}
        return {"replicable": True, "device_type": "mosfet", "deck_toml": self.deck,
                "reported_metrics": {"vth_cc_V": 0.35}, "assumptions": ["fake"]}


def test_llm_summary_with_fake_backend():
    from simtcad.lit.trends import analyze
    th = [Theme("mosfet", keywords=["MOSFET"])]
    cur = [{"title": "MOSFET", "abstract": "MOSFET", "themes": ["mosfet"]}]
    tr = analyze({"2026-W53": cur}, "2026-W53", th, backend=FakeLLM())
    assert tr["themes"]["mosfet"]["summary"] == "fake summary"
    assert tr["themes"]["mosfet"]["summary_source"] == "llm"


def test_backend_detection(monkeypatch):
    for k in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "XAI_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    import simtcad.lit.llm as L
    monkeypatch.setattr(L.shutil, "which", lambda name: None)
    assert detect_backend("auto") is None
    monkeypatch.setattr(L.shutil, "which", lambda name: "/usr/bin/claude" if name == "claude" else None)
    b = detect_backend("auto")
    assert b is not None and b.provider == "claude-cli"
    assert detect_backend("none") is None


def test_classification_rules():
    from simtcad.lit.replicate import classify
    ok = classify({"title": "Silicon MOSFET", "arxiv_id": "1",
                   "abstract": "gate length of 100 nm, oxide thickness of 5 nm, threshold voltage of 0.45 V"})
    assert ok["replicable"] and ok["device_type"] == "mosfet"
    assert ok["params"]["L_gate_um"] == pytest.approx(0.1) and ok["params"]["t_ox_nm"] == 5.0
    assert ok["reported"]["vth_cc_V"] == 0.45
    closed = classify({"title": "Silicon MOSFET", "abstract": "gate length of 100 nm, threshold voltage of 0.4 V"})
    assert not closed["replicable"] and any("open access" in r for r in closed["reasons"])
    sic = classify({"title": "4H-SiC MOSFET", "arxiv_id": "2", "abstract": "threshold voltage of 2.5 V"})
    assert not sic["replicable"] and sic["device_type"] == "sic"
    noparams = classify({"title": "GaN HEMT review", "arxiv_id": "3", "abstract": "overview"})
    assert not noparams["replicable"]


def test_template_replication_runs_solver(tmp_path):
    from simtcad.lit.replicate import replicate_paper
    rec = {"id": "arxiv:2612.10001", "title": "Gate length scaling of silicon MOSFET threshold voltage",
           "arxiv_id": "2612.10001", "themes": ["mosfet"],
           "abstract": "A silicon MOSFET with gate length of 1000 nm and oxide thickness of 15 nm. "
                       "The threshold voltage is 0.6 V."}
    res = replicate_paper(rec, tmp_path / "p0", backend=None, timeout_s=170, fetch_fulltext=False)
    assert res["deck_source"] == "template"
    assert res["status"] in ("pass", "fail"), res
    assert res["comparisons"][0]["simulated"] is not None
    assert Path(res["deck"]).is_file()


def test_llm_deck_extraction_and_invalid_deck_fallback(tmp_path):
    from simtcad.lit.replicate import replicate_paper
    deck = Path(__file__).resolve().parents[1] / "decks" / "mosfet_2d.toml"
    text = deck.read_text().replace('name = "mosfet_2d_sweep"', 'name = "lit_fake"')
    rec = {"id": "arxiv:9", "title": "MOSFET", "arxiv_id": "9", "abstract": "MOSFET with oxide thickness of 15 nm, threshold voltage 0.35 V"}
    res = replicate_paper(rec, tmp_path / "llm", backend=FakeLLM(text), timeout_s=170, fetch_fulltext=False)
    assert res["deck_source"] == "llm" and res["status"] in ("pass", "fail")
    bad = replicate_paper(rec, tmp_path / "bad", backend=FakeLLM("[device]\ntype='warp_drive'\n"), timeout_s=170,
                          fetch_fulltext=False)
    assert bad["deck_source"] == "template" and "unsupported" in bad.get("llm_error", "")


def test_replication_cap_and_budgets(monkeypatch):
    import simtcad.lit.replicate as R
    recs = [{"id": "arxiv:%d" % i, "title": "MOSFET", "arxiv_id": str(i), "themes": ["m"],
             "published": "2026-12-2%d" % i} for i in range(5)]
    recs.append({"id": "doi:closed", "title": "closed", "themes": ["m"], "is_oa": False})

    def stub(rec, work_dir, backend=None, *a, **k):
        if backend is not None:
            backend.calls += 1
        return {"id": rec["id"], "status": "fail", "deck": "x.toml", "comparisons": []}

    monkeypatch.setattr(R, "replicate_paper", stub)
    unl = R.run_replication(recs, "2026-W53", max_replications=0, fetch_fulltext=False)
    assert unl["processed_oa"] == 5 and unl["attempted"] == 5 and unl["not_oa"] == 1 and not unl["skipped"]
    cap = R.run_replication(recs, "2026-W53", max_replications=2, fetch_fulltext=False)
    assert cap["attempted"] == 2 and len(cap["skipped"]) == 3 and "max_replications=2" in cap["stop_reason"]
    tb = R.run_replication(recs, "2026-W53", time_budget_s=0.0, fetch_fulltext=False)
    assert tb["processed_oa"] == 0 and "time budget" in tb["stop_reason"]
    cb = R.run_replication(recs, "2026-W53", backend=FakeLLM(), cost_budget_usd=0.05, llm_cost_per_call_usd=0.02,
                           fetch_fulltext=False)
    assert cb["processed_oa"] == 3 and "cost budget" in cb["stop_reason"]


def test_report_shows_attempts(mocked):
    from simtcad.cli import main
    add_theme(Theme("mosfet", keywords=["MOSFET", "silicon MOSFET"], queries=["MOSFET"]))
    assert main(["lit", "fetch", "--days", "7", "--end", "2026-12-30", "--week", "2026-W53"]) == 0
    assert main(["lit", "trends", "--week", "2026-W53", "--provider", "none"]) == 0
    assert main(["lit", "replicate", "--week", "2026-W53", "--provider", "none", "--no-fulltext",
                 "--max-replications", "1", "--timeout", "170"]) == 0
    assert main(["lit", "report", "--week", "2026-W53"]) == 0
    out = paths.reports_dir() / "2026-W53"
    md = (out / "report_ko.md").read_text(encoding="utf-8")
    ht = (out / "report_ko.html").read_text(encoding="utf-8")
    assert "재현 시도" in md and "주간 상한: 1" in md
    assert "재현 시도" in ht and "<html lang='ko'>" in ht


def test_schedule_preview_and_write():
    from simtcad.cli import main
    from simtcad.lit import schedule
    for backend, marker in (("systemd", "OnCalendar=Mon *-*-* 07:00:00"),
                            ("launchd", "<key>Weekday</key><integer>1</integer>"),
                            ("cron", "0 7 * * 1")):
        files = schedule.render(backend)
        assert any(marker in v for k, v in files.items() if k not in ("backend", "activate")), backend
    assert main(["lit", "schedule", "--print"]) == 0
    assert not (paths.lit_home() / "schedule").exists()
    assert main(["lit", "schedule", "--install", "--backend", "launchd"]) == 0
    assert (paths.lit_home() / "schedule" / "org.simtcad.litwatch.plist").is_file()


@pytest.mark.network
def test_live_arxiv_openalex_smoke():
    ok = 0
    errors = []
    end = dt.date.today()
    start = end - dt.timedelta(days=30)
    for src, url, parser in (
        ("arxiv", F.arxiv_query(Theme("g"), "GaN", start, end, 3), F.parse_arxiv),
        ("openalex", F.openalex_query("GaN HEMT", start, end, 3), F.parse_openalex),
    ):
        try:
            recs = parser(F.cached_get(url, src, cache=False, retries=2))
            assert isinstance(recs, list)
            ok += 1
        except Exception as exc:
            errors.append(src + ": " + str(exc))
    if ok == 0:
        pytest.skip("network unavailable: " + "; ".join(errors))
