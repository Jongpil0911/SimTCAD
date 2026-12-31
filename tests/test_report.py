"""Offline tests for automatic simulation reports."""

import json
from pathlib import Path

import pytest

from simtcad.cli import main as cli_main
from simtcad.flow import run_deck_file
from simtcad.report import generate_report


@pytest.fixture(autouse=True)
def offline_environment(monkeypatch):
    for key in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "XAI_API_KEY", "SIMTCAD_LLM_BASE_URL"):
        monkeypatch.delenv(key, raising=False)

    def forbidden(*args, **kwargs):
        raise AssertionError("Network access is disabled in report tests")

    monkeypatch.setattr("urllib.request.urlopen", forbidden)


@pytest.fixture
def run_dir(tmp_path):
    deck = tmp_path / "diode.toml"
    deck.write_text("""
[project]
name = "diode"
[device]
type = "pn_diode"
nx_half = 8
ny = 3
[physics]
mobility_model = "constant"
[solve]
terminal = "anode"
start = -0.1
stop = 0.4
steps = 6
""", encoding="utf-8")
    return Path(run_deck_file(deck, tmp_path / "results").output_dir)


def test_korean_report_is_deterministic_and_portable(run_dir, tmp_path):
    import shutil

    moved = tmp_path / "moved"
    shutil.move(str(run_dir), moved)
    # Neither the original output path nor the original deck is needed.
    (tmp_path / "diode.toml").unlink()
    first = generate_report(moved, formats="md", provider="offline")
    md = Path(first["markdown"]).read_text(encoding="utf-8")
    assert "SimTCAD 시뮬레이션 보고서" in md
    assert "## 입력 덱" in md
    assert "이상 계수" in md
    assert "Shockley" in md
    assert "오프라인 템플릿" in md
    assert "AI 생성 분석" not in md

    pngs = [Path(p) for p in first["figures"]]
    assert {p.stem.split("_", 1)[1] for p in pngs} >= {"iv", "band", "field"}
    from PIL import Image

    for p in pngs:
        assert f"]({p.name})" in md
        with Image.open(p) as im:
            assert round(im.info["dpi"][0]) == 300

    second = generate_report(moved, formats="md", provider="offline")
    assert Path(second["markdown"]).read_text(encoding="utf-8") == md
    # Regenerating over the same directory does not collect previously generated reports.
    assert len(second["figures"]) == len(first["figures"])


def test_cli_english_and_plotly_html(run_dir, capsys):
    pytest.importorskip("plotly")
    assert cli_main(["report", str(run_dir), "--lang", "en", "--format", "md,html"]) == 0
    result = json.loads(capsys.readouterr().out)
    md = Path(result["markdown"]).read_text(encoding="utf-8")
    assert "SimTCAD Simulation Report" in md
    html = Path(result["html"]).read_text(encoding="utf-8")
    assert 'lang="en"' in html
    assert "plotly.js" in html.lower()
    assert '<script src="https://cdn.plot.ly' not in html
    for text in ("heatmap", "contour", '"type":"log"', "Linear"):
        assert text in html

    cdn = generate_report(run_dir, output=run_dir / "custom_cdn", lang="en",
                          formats="html", plotly_js="cdn", provider="offline")
    assert "https://cdn.plot.ly/plotly-" in Path(cdn["html"]).read_text(encoding="utf-8")


def test_llm_analysis_and_grounding(run_dir, monkeypatch):
    from simtcad.ai.llm_adapter import LLMAdapter
    import simtcad.ai as ai

    captured = {}

    class FakeAdapter(LLMAdapter):
        provider = "fake"

        def complete_json(self, system_prompt, user_prompt):
            captured["system"] = system_prompt
            captured["data"] = json.loads(user_prompt)
            value = captured["data"]["simulations"][0]["metrics"]["ideality_factor"]
            if captured.get("invent"):
                value = 123456.789
            return {"interpretation": [f"Ideality factor: {value}"],
                    "next_experiments": ["Refine the mesh and repeat the simulation."]}

    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-real")
    monkeypatch.setattr(ai, "create_llm_adapter", lambda provider: FakeAdapter())
    result = generate_report(run_dir, lang="en", formats="md")
    md = Path(result["markdown"]).read_text(encoding="utf-8")
    assert result["ai_generated"]
    assert "AI-generated analysis" in md
    assert "Do not invent" in captured["system"]
    assert "test-key-not-real" not in md

    captured["invent"] = True
    rejected = generate_report(run_dir, lang="en", formats="md")
    md = Path(rejected["markdown"]).read_text(encoding="utf-8")
    assert not rejected["ai_generated"]
    assert "123456.789" not in md
    assert "offline template" in md


def test_llm_failure_falls_back(run_dir, monkeypatch):
    import simtcad.ai as ai

    def fail(provider):
        raise TimeoutError("unavailable")

    monkeypatch.setattr(ai, "create_llm_adapter", fail)
    result = generate_report(run_dir, formats="md")
    assert result["provider"] == "offline"
    assert "TimeoutError" in Path(result["markdown"]).read_text(encoding="utf-8")


@pytest.fixture
def benchmark_dir(tmp_path):
    d = tmp_path / "bench"
    d.mkdir()
    rows = []
    for nodes, time in ((500, 1.0), (1000, 2.2)):
        for code, backend in (("devsim", "devsim"), ("simtcad", "superlu")):
            rows.append({
                "device": "diode", "nodes": nodes, "target_nodes": nodes, "code": code,
                "backend": backend, "status": "ok", "wall_time_s": time,
                "peak_rss_mb": 80.0, "threads": 1,
                "max_rel_err_vs_devsim": None if code == "devsim" else 1e-6,
                "iv": {"va": [0.2, 0.3, 0.4], "i_anode": [1e-6, 4e-5, 1e-3]},
            })
    (d / "bench_test.json").write_text(json.dumps({
        "meta": {"host": "test", "threads": 1,
                 "gpu": {"available": True, "devices": [{"name": "Mock GPU"}]}},
        "rows": rows,
    }), encoding="utf-8")
    return d


def test_benchmark_validation_pdf_and_mcp(benchmark_dir, tmp_path, monkeypatch):
    validation = tmp_path / "validation"
    validation.mkdir()
    (validation / "validation_summary.json").write_text(
        json.dumps({"mosfet": {"vth_simtcad_V": 0.645, "vth_analytic_V": 0.5792}}),
        encoding="utf-8")
    # Use the portable PDF renderer to keep this test independent of external tools.
    monkeypatch.setattr("simtcad.report.generate.shutil.which", lambda name: None)

    from simtcad import mcp_server

    tool = mcp_server.generate_report
    # MCP decorators may retain the original function.
    if not callable(tool):
        tool = tool.fn
    result = tool(run_dir=str(benchmark_dir), formats="md,pdf", provider="offline",
                  validation=str(validation))
    md = Path(result["markdown"]).read_text(encoding="utf-8")
    assert "성능 벤치마크" in md and "Mock GPU" in md
    assert "0.5792" in md and "DEVSIM" in md
    assert Path(result["pdf"]).read_bytes().startswith(b"%PDF")

    from simtcad.report.collect import collect
    from simtcad.report.figures import describe

    kinds = [s["kind"] for s in describe(collect(benchmark_dir))]
    assert "time" in kinds and "memory" in kinds


def test_report_rejects_empty_directory(tmp_path):
    with pytest.raises(ValueError, match="No SimTCAD"):
        generate_report(tmp_path, formats="md")
    with pytest.raises(FileNotFoundError):
        generate_report(tmp_path / "missing", formats="md")
