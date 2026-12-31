"""Command line interface: simtcad notes."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .config import NotesDisabled, find_config, get_status, load_config


def _dump(value: Any) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2, default=str))


def _save_initial(path: Path, vault: str, mode: str, enabled: bool, ai_cli: str, attachments: str) -> None:
    data = {
        "enabled": enabled, "mode": mode, "vault_path": vault,
        "ai_cli": ai_cli, "attachments_dir": attachments,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() in (".yaml", ".yml"):
        import yaml
        text = yaml.safe_dump({"notes": data}, allow_unicode=True, sort_keys=False)
    elif path.suffix.lower() == ".toml":
        lines = ["# SimTCAD research notes", "[notes]"]
        for k, v in data.items():
            lines.append(f"{k} = {json.dumps(v, ensure_ascii=False)}")
        text = "\n".join(lines) + "\n"
    else:
        raise ValueError("Config path must end in .toml, .yaml or .yml")
    with path.open("x", encoding="utf-8") as f:
        f.write(text)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="simtcad notes", description="AI-assisted Obsidian/Quartz research notes")
    parser.add_argument("--config", help="TOML/YAML configuration file")
    sub = parser.add_subparsers(dest="action", required=True)

    def add(name: str, help_: str) -> argparse.ArgumentParser:
        p = sub.add_parser(name, help=help_)
        p.add_argument("--config", default=argparse.SUPPRESS, help="TOML/YAML configuration file")
        return p

    init = add("init", "Create a configuration file and initialize the notes vault")
    init.add_argument("--vault", help="Obsidian vault, Quartz content folder, or Quartz site root")
    init.add_argument("--mode", choices=["obsidian", "quartz"], default=None)
    init.add_argument("--enable", action="store_true", help="Enable notes in a newly created config")
    init.add_argument("--ai-cli", default=None, help="AI CLI (default: auto, detects Claude Code)")
    init.add_argument("--attachments-dir", default=None)
    init.add_argument("--plain", action="store_true", help="Explicitly initialize without AI")

    add("status", "Show whether research notes are enabled")

    sync = add("sync", "Write notes for saved results, comparisons and literature reports")
    sync.add_argument("sources", nargs="*", help="Result files or directories")
    sync.add_argument("--type", choices=["simulation", "comparison", "literature", "decision"])
    sync.add_argument("--plain", action="store_true", help="Explicitly write structured notes without AI")
    sync.add_argument("--force", action="store_true", help="Rewrite notes even if their sources are unchanged")

    dec = add("decision", "Record a research decision")
    dec.add_argument("decision")
    dec.add_argument("--reason", default="")
    dec.add_argument("--title", default="")
    dec.add_argument("--device", default="")
    dec.add_argument("--topic", action="append", default=[])
    dec.add_argument("--related", action="append", default=[])
    dec.add_argument("--plain", action="store_true")

    args = parser.parse_args(argv)
    try:
        from .core import Notebook, write_decision
        from .sanitize import scrub

        if args.action == "init":
            import os
            explicit = args.config or os.environ.get("SIMTCAD_NOTES_CONFIG")
            if explicit:
                target = Path(explicit).expanduser().resolve()
                exists = target.is_file()
            else:
                found = find_config()
                target = found or (Path.cwd() / "simtcad-notes.toml")
                exists = found is not None
            if exists:
                if any(x is not None for x in (args.vault, args.mode, args.ai_cli, args.attachments_dir)) or args.enable:
                    raise ValueError(f"Config already exists; edit it directly: {target}")
            else:
                mode = args.mode or "obsidian"
                vault = str(Path(args.vault).expanduser().resolve()) if args.vault else ""
                _save_initial(target, vault, mode, args.enable,
                              args.ai_cli if args.ai_cli is not None else "auto",
                              args.attachments_dir or "attachments")
                print(f"Created notes config: {target}", file=sys.stderr)
            cfg = load_config(target)
            st, _ = get_status(cfg, args.plain)
            if not st["active"]:
                _dump(st)
                print(st["message"], file=sys.stderr)
                return 0
            _dump(Notebook(cfg).initialize(plain_mode=args.plain))
            return 0

        cfg = load_config(args.config)
        if args.action == "status":
            st, _ = get_status(cfg)
            _dump(st)
            if not st["active"]:
                print(st["message"], file=sys.stderr)
            return 0

        if args.action == "sync":
            result = Notebook(cfg).sync(args.sources or None, kind=args.type,
                                        plain_mode=args.plain, force=args.force)
            _dump(result)
            return 1 if result["errors"] or result.get("quartz_build") == "failed" else 0

        if args.action == "decision":
            r = write_decision(args.decision, reason=args.reason, device=args.device,
                               topics=args.topic or ["decisions"], related=args.related,
                               title=args.title, config=cfg, plain_mode=args.plain)
            _dump(r)
            return 1 if r.get("quartz_build") == "failed" else 0
    except NotesDisabled as e:
        print(str(e), file=sys.stderr)
        return 2
    except Exception as e:
        from .sanitize import scrub
        print("simtcad notes: " + scrub(str(e)), file=sys.stderr)
        return 2
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
