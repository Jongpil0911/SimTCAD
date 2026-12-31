"""Research notes: fake AI CLI, temporary vaults, no network or real AI."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import unquote

import pytest
import yaml
from PIL import Image, PngImagePlugin

from simtcad.cli import main
from simtcad.notes import (
    Notebook, NotesDisabled, load_config, write_comparison,
    write_literature, write_simulation,
)
from simtcad.notes import hooks
from simtcad.notes.core import parse_note
from simtcad.notes.sanitize import clean, scrub

VENDOR_WORDS = ["ExampleVendorTool", "exv"]



STUB = r'''
import json, os, sys
from pathlib import Path

if len(sys.argv) >= 3 and sys.argv[1] == "-p":
    prompt = sys.argv[2]
else:
    prompt = sys.stdin.read()
log = Path(os.environ["FAKE_AI_LOG"])
with log.open("a", encoding="utf-8") as f:
    f.write(json.dumps({"prompt": prompt}, ensure_ascii=False) + "\n")
if os.environ.get("FAKE_AI_FAIL"):
    print("simulated failure", file=sys.stderr)
    sys.exit(3)
start = prompt.index('{"metadata":')
payload, _ = json.JSONDecoder().raw_decode(prompt[start:])
summary = "테스트 AI 요약입니다."
if os.environ.get("FAKE_AI_LEAK"):
    summary += " password=fake-dummy-ai-password 192.0.2.55 " + os.environ.get("FAKE_VENDOR", "")
related = [c["path"] for c in payload["candidate_notes"][:3]] + ["does/not/exist.md"]
print(json.dumps({
    "summary": summary,
    "related": related,
    "index_summaries": {k: "인덱스 요약: " + v["title"] for k, v in payload["indexes"].items()},
}, ensure_ascii=False))
'''


@pytest.fixture
def env(tmp_path, monkeypatch):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    stub = bindir / "claude"
    stub.write_text("#!" + sys.executable + "\n" + STUB, encoding="utf-8")
    stub.chmod(0o755)
    log = tmp_path / "ai.jsonl"
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("PATH", str(bindir) + os.pathsep + os.environ.get("PATH", ""))
    monkeypatch.setenv("FAKE_AI_LOG", str(log))
    monkeypatch.setenv("SIMTCAD_LIT_HOME", str(home / "lit"))
    for k in ("SIMTCAD_NOTES_CONFIG", "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "XAI_API_KEY",
              "FAKE_AI_FAIL", "FAKE_AI_LEAK", "FAKE_VENDOR"):
        monkeypatch.delenv(k, raising=False)
    redact_file = tmp_path / "redact_terms.txt"
    redact_file.write_text("\n".join(VENDOR_WORDS) + "\n", encoding="utf-8")
    monkeypatch.setenv("SIMTCAD_REDACT_TERMS_FILE", str(redact_file))
    monkeypatch.chdir(tmp_path)
    vault = tmp_path / "vault"
    config = tmp_path / "simtcad-notes.toml"

    e = SimpleNamespace(tmp=tmp_path, bin=bindir, stub=stub, log=log, vault=vault, config=config)

    def configure(**kw):
        data = dict(enabled=True, mode="obsidian", vault_path=str(vault), ai_cli="auto",
                    attachments_dir="assets")
        data.update(kw)
        lines = ["[notes]"]
        for k, v in data.items():
            lines.append(f"{k} = {json.dumps(v, ensure_ascii=False)}")
        config.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return load_config(config)

    e.configure = configure
    e.calls = lambda: [json.loads(x)["prompt"] for x in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []
    e.notes = lambda: {
        p.relative_to(vault).as_posix(): parse_note(p.read_text(encoding="utf-8"))
        for p in vault.rglob("*.md")
    } if vault.exists() else {}
    configure()
    return e


def make_run(env, name="mos1", **extra):
    d = env.tmp / "results" / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "input_deck.toml").write_text(
        '[device]\ntype = "mosfet"\n\n[physics]\nmobility_model = "lombardi"\n', encoding="utf-8")
    (d / "n000_iv.csv").write_text(
        "V_drain,I_drain\n0,1e-12\n0.5,1e-6\n1,1e-3\n", encoding="utf-8")
    m = {
        "project_name": name, "deck_path": str(d / "input_deck.toml"), "device_type": "mosfet",
        "date": "2026-12-30",
        "deck_snapshots": ["input_deck.toml"],
        "provenance": ["measured"],
        "nodes": [{
            "node_id": "n000", "params": {"L_gate_um": 0.1}, "metrics": {"Vth": 0.42, "SS": 65.0},
            "converged": True, "elapsed_s": 1.2, "csv_path": str(d / "n000_iv.csv"),
            "settings": {"device": {"t_ox_nm": 2.0},
                         "physics": {"mobility_model": "lombardi", "enable_srh": True},
                         "solve": {"terminal": "drain", "start": 0, "stop": 1}},
        }],
    }
    m.update(extra)
    (d / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
    return d


def image(path):
    info = PngImagePlugin.PngInfo()
    info.add_text("Comment", "password=fake-dummy-image-password")
    Image.new("RGB", (12, 8), "white").save(path, pnginfo=info)
    return path


pytestmark = pytest.mark.skipif(os.name == "nt", reason="The fake executable uses a POSIX shebang")


def test_default_disabled_and_status(env, capsys):
    env.config.unlink()
    assert load_config().enabled is False
    assert main(["notes", "status"]) == 0
    out = capsys.readouterr()
    assert "disabled" in out.err
    run = make_run(env)
    assert hooks.after_run(run) is None
    assert main(["notes", "sync", str(run)]) == 2
    assert not env.vault.exists()
    assert env.calls() == []

    assert main(["notes", "init", "--vault", str(env.vault)]) == 0
    assert load_config().enabled is False
    assert not env.vault.exists()


def test_missing_cli_disables_even_with_api_key(env, monkeypatch, capsys):
    env.stub.unlink()
    # Ensure a real Claude installation cannot be detected.
    monkeypatch.setenv("PATH", str(env.bin))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake-api-key-for-test")
    run = make_run(env)
    with pytest.raises(NotesDisabled, match="no AI CLI"):
        write_simulation(run)
    assert main(["notes", "init", "--plain"]) == 0
    # The explicit manual fallback is separate from automatic mode.
    assert main(["notes", "sync", str(run)]) == 2
    assert not list(env.vault.rglob("Simulations/*.md"))
    assert hooks.after_run(run)["skipped"] is True
    assert "no AI CLI" in capsys.readouterr().err

    assert main(["notes", "sync", str(run), "--plain"]) == 0
    entries = [m for m, _ in env.notes().values() if m.get("note_type") == "simulation"]
    assert len(entries) == 1 and entries[0]["written_by"] == "plain"


def test_simulation_note_figure_and_indexes(env):
    run = make_run(env)
    image(run / "curve.png")
    assert main(["notes", "init"]) == 0
    assert main(["notes", "sync", str(env.tmp / "results")]) == 0
    notes = env.notes()
    rel, (meta, body) = next((p, v) for p, v in notes.items() if v[0].get("note_type") == "simulation")
    assert meta["date"] == "2026-12-30"
    assert meta["device"] == "mosfet"
    assert "lombardi" in meta["models"] and "srh" in meta["models"]
    assert meta["params"]["L_gate_um"] == 0.1
    assert meta["source_run_id"].startswith("mos1-")
    assert meta["provenance"] == ["measured"]
    assert "테스트 AI 요약" in body
    assert "#device/mosfet" in body
    assert "Vth" in body and "mobility_model" in body
    import re
    links = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", body)
    assert len(links) == 1 and links[0].startswith("../../assets/")
    attached = (env.vault / rel).parent / unquote(links[0])
    assert attached.is_file()
    with Image.open(attached) as im:
        assert "Comment" not in im.info
    assert "simtcad/Daily/2026-12-30.md" in notes
    assert "simtcad/Devices/mosfet.md" in notes
    assert "simtcad/Topics/simulation.md" in notes
    assert rel[:-3] in notes["simtcad/Devices/mosfet.md"][1]
    assert "인덱스 요약" in notes["simtcad/Devices/mosfet.md"][1]
    assert len(env.calls()) == 1


def test_generated_figure_idempotence_and_user_edits(env):
    run = make_run(env)
    first = write_simulation(run)
    p = Path(first["path"])
    assert len(first["attachments"]) == 1
    with Image.open(first["attachments"][0]) as im:
        assert round(im.info["dpi"][0]) == 300
    with p.open("a", encoding="utf-8") as f:
        f.write("\nMy personal annotation.\n")
    second = write_simulation(run)
    assert second["skipped"] and len(env.calls()) == 1
    m = json.loads((run / "manifest.json").read_text())
    m["nodes"][0]["elapsed_s"] = 9
    (run / "manifest.json").write_text(json.dumps(m))
    assert write_simulation(run)["skipped"]
    Notebook().sync([run], force=True)
    assert "My personal annotation." in p.read_text()
    m["nodes"][0]["metrics"]["Vth"] = 0.45
    (run / "manifest.json").write_text(json.dumps(m))
    third = write_simulation(run)
    assert third["path"] != first["path"]
    assert len([1 for meta, _ in env.notes().values() if meta.get("note_type") == "simulation"]) == 2


def test_comparison_literature_decision_and_links(env):
    run = make_run(env)
    sim = write_simulation(run)
    (env.vault / "My MOSFET.md").write_text(
        "---\ntitle: My MOSFET observations\ntags: [device/mosfet]\n---\n\nUser note.\n", encoding="utf-8")
    comp = env.tmp / "results" / "comparison"
    comp.mkdir()
    (comp / "comparison.json").write_text(json.dumps({
        "device": "mosfet", "source_run_id": sim["source_run_id"],
        "status": "uncalibrated", "metrics": {"log_rms": 0.12},
        "reference": {"tag": "measured", "source": {"figure": "Fig. 3", "curve": "A"}},
    }))
    image(comp / "comparison.png")
    c = write_comparison(comp)
    cm, cb = parse_note(Path(c["path"]).read_text())
    assert cm["provenance"] == ["measured"]
    assert "Fig. 3" in cb and "log_rms" in cb
    assert Path(sim["path"]).relative_to(env.vault).as_posix()[:-3] in cb
    assert "My MOSFET" in env.calls()[-1]
    assert "does/not/exist" not in cb

    lit = env.tmp / "reports" / "2026-W53"
    lit.mkdir(parents=True)
    (lit / "report_ko.md").write_text("# Weekly report\n\nPaper A: measured current.\n", encoding="utf-8")
    (lit / "trends.json").write_text(json.dumps({
        "themes": {"gate-leakage": {"title": "Gate leakage", "count": 2, "oa_count": 1}}}))
    (lit / "replication.json").write_text(json.dumps({
        "results": [{"device_type": "mosfet", "provenance": "simulated-literature", "status": "pass"}]}))
    l = write_literature(lit)
    lm, lb = parse_note(Path(l["path"]).read_text())
    assert lm["provenance"] == ["simulated-literature"]
    assert "Paper A" in lb
    assert (env.vault / "simtcad/Topics/gate-leakage.md").exists()
    with (lit / "report_ko.md").open("a") as f:
        f.write("\nPaper B.\n")
    l2 = write_literature(lit)
    assert l2["path"] == l["path"]

    assert main(["notes", "decision", "문헌 검증만 사용한다.", "--reason", "재현성",
                 "--device", "mosfet", "--topic", "validation",
                 "--related", sim["source_run_id"]]) == 0
    dm, db = next(v for v in env.notes().values() if v[0].get("note_type") == "decision")
    assert "문헌 검증만 사용한다." in db and "재현성" in db
    assert (env.vault / "My MOSFET.md").read_text().endswith("User note.\n")


def test_yaml_config_and_custom_cli(env):
    custom = env.bin / "custom-ai"
    env.stub.rename(custom)
    env.config.unlink()
    cfg = env.tmp / "simtcad-notes.yaml"
    cfg.write_text(yaml.safe_dump({"notes": {
        "enabled": True, "mode": "obsidian", "vault_path": "relative-vault",
        "ai_cli": [str(custom)], "attachments_dir": "figures",
    }}), encoding="utf-8")
    loaded = load_config()
    assert loaded.vault_path == str(env.tmp / "relative-vault")
    r = write_simulation(make_run(env))
    assert Path(r["path"]).is_file()
    assert len(env.calls()) == 1


def test_quartz_frontmatter_and_optional_build(env):
    site = env.tmp / "site"
    site.mkdir()
    (site / "quartz.config.ts").write_text("export default {};")
    (site / "content").mkdir()
    (site / "content" / "index.md").write_text("# Existing home\n")
    marker = env.tmp / "build-ran"
    command = [sys.executable, "-c", f"from pathlib import Path; Path({str(marker)!r}).write_text('yes')"]
    env.configure(mode="quartz", vault_path=str(site), quartz_build_command=command)
    r = write_simulation(make_run(env))
    meta, _ = parse_note(Path(r["path"]).read_text())
    assert Path(r["path"]).is_relative_to(site / "content")
    assert {"title", "tags", "date", "draft"} <= set(meta)
    assert meta["draft"] is True
    assert not marker.exists()
    assert (site / "content" / "index.md").read_text() == "# Existing home\n"

    env.configure(mode="quartz", vault_path=str(site / "content"), quartz_build=True,
                  quartz_build_command=command, draft=False)
    result = Notebook().sync([make_run(env, "mos1"), make_run(env, "mos2")])
    assert result["quartz_build"] == "ok" and marker.exists()
    assert parse_note(Path(r["path"]).read_text())[0]["draft"] is False


def test_redaction_before_ai_and_before_writing(env, monkeypatch):
    vendor = VENDOR_WORDS[0]
    run = make_run(env)
    monkeypatch.setenv("MY_API_KEY", "environment-secret-123")
    (run / "input_deck.toml").write_text(
        f"# {vendor}\npassword = 'fake-dummy-deck-password'\n"
        "host = '192.0.2.10'\nlicense = '1234@license.example.org'\n"
        "extra = 'environment-secret-123'\n", encoding="utf-8")
    m = json.loads((run / "manifest.json").read_text())
    m["nodes"][0]["params"].update({
        "api_key": "parameter-secret", "license_server": "private-license-host",
        "ipv6": "2001:db8::1",
    })
    (run / "manifest.json").write_text(json.dumps(m))
    monkeypatch.setenv("FAKE_AI_LEAK", "1")
    monkeypatch.setenv("FAKE_VENDOR", vendor)
    write_simulation(run)
    combined = "\n".join(env.calls()) + "\n".join(
        p.read_text(encoding="utf-8") for p in env.vault.rglob("*") if p.is_file() and p.suffix in (".md", ".json"))
    for secret in (vendor, "fake-dummy-deck-password", "192.0.2.10", "1234@license.example.org",
                   "environment-secret-123", "parameter-secret", "private-license-host",
                   "2001:db8::1", "fake-dummy-ai-password", "192.0.2.55"):
        assert secret.lower() not in combined.lower()


def test_scientific_text_is_preserved(env):
    s = "2026-12-30 12:34:56 T=300 K, current=1.23e-12 A, Vth=0.42 V"
    assert scrub(s) == s
    assert clean({"reference": {"tag": "analytic"}}) == {"reference": {"tag": "analytic"}}


def test_ai_failure_does_not_break_simulation(env, monkeypatch, capsys):
    run = make_run(env)
    monkeypatch.setenv("FAKE_AI_FAIL", "1")
    result = SimpleNamespace(manifest_path=str(run / "manifest.json"))

    @hooks.completed_run
    def runner():
        return result

    assert runner() is result
    assert "could not write simulation note" in capsys.readouterr().err
    assert not list(env.vault.rglob("*.md"))
    assert main(["notes", "sync", str(run)]) == 1


def test_nested_hooks_write_once(env):
    run = make_run(env)

    @hooks.completed_run
    def inner():
        return run

    @hooks.deferred_run
    def outer():
        result = inner()
        assert env.calls() == []
        return result

    outer()
    assert len(env.calls()) == 1


def test_real_runner_invokes_hook(env, monkeypatch):
    from simtcad.flow.runner import FlowNodeResult, FlowRunner, run_deck_file

    deck = env.tmp / "deck.toml"
    deck.write_text('[project]\nname="hooked"\n[device]\ntype="pn_diode"\n', encoding="utf-8")

    def fake_execute(self, node_id, device_type, dev, phys, sol, params, out):
        return FlowNodeResult(node_id=node_id, params=params, device_type=device_type,
                              bias_terminal="anode", bias_values=[], currents={},
                              metrics={"Ion": 1e-3}, converged=True, elapsed_s=0.1,
                              settings={"device": dev, "physics": phys, "solve": sol})

    monkeypatch.setattr(FlowRunner, "_execute_single", fake_execute)
    res = run_deck_file(deck, output_root=env.tmp / "results")
    assert Path(res.manifest_path).exists()
    assert len(env.calls()) == 1
    assert "input_deck.toml" in env.calls()[0]


def test_sync_discovers_all_types_and_protects_paths(env):
    make_run(env)
    d = env.tmp / "results"
    (d / "x.decision.json").write_text(json.dumps({"decision": "Keep grid", "topics": ["mesh"]}))
    lit = env.tmp / "home" / "lit" / "reports" / "2026-W52"
    lit.mkdir(parents=True)
    (lit / "report_ko.md").write_text("Literature text")
    result = Notebook().sync()
    assert len(result["written"]) == 3 and not result["errors"]
    assert len(Notebook().sync()["skipped"]) == 3

    with pytest.raises(ValueError, match="relative path"):
        env.configure(attachments_dir="../outside")
    env.configure()
    p = env.vault / "simtcad" / "index.md"
    p.write_text("Existing user index\n")
    with pytest.raises(FileExistsError):
        Notebook().initialize()
    assert p.read_text() == "Existing user index\n"


def test_reuses_literature_watcher_detector(env, monkeypatch):
    calls = []

    class Adapter:
        def __init__(self):
            self.inner = SimpleNamespace(timeout_s=1)

        def complete_json(self, system, user):
            return {"summary": "shared detector", "related": []}

    def detect_backend(provider="auto"):
        calls.append(provider)
        return Adapter()

    import types
    pkg = types.ModuleType("simtcad.lit")
    pkg.__path__ = []
    mod = types.ModuleType("simtcad.lit.llm")
    mod.detect_backend = detect_backend
    monkeypatch.setitem(sys.modules, "simtcad.lit", pkg)
    monkeypatch.setitem(sys.modules, "simtcad.lit.llm", mod)
    r = write_simulation(make_run(env))
    assert "shared detector" in Path(r["path"]).read_text()
    assert calls and set(calls) == {"claude-cli"}


def test_local_redaction_terms_file(env, monkeypatch):
    monkeypatch.delenv("SIMTCAD_REDACT_TERMS_FILE", raising=False)
    text = "ExampleVendorTool and exv and example"
    assert scrub(text) == text

    default = Path.home() / ".config" / "simtcad" / "redact_terms.txt"
    default.parent.mkdir(parents=True)
    default.write_text("# local terms\n\nExampleVendorTool\nexv\n", encoding="utf-8")
    assert scrub("ExampleVendorTool exv exvtra") == "commercial-tcad commercial-tcad exvtra"

    override = env.tmp / "override.txt"
    override.write_text("OtherPrivateLabel\n", encoding="utf-8")
    monkeypatch.setenv("SIMTCAD_REDACT_TERMS_FILE", str(override))
    assert clean({"key": "ExampleVendorTool OtherPrivateLabel"}) == {
        "key": "ExampleVendorTool commercial-tcad"
    }

    monkeypatch.setenv("SIMTCAD_REDACT_TERMS_FILE", str(env.tmp / "missing.txt"))
    with pytest.raises(FileNotFoundError):
        scrub("text")
