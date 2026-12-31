"""SimTCAD Command-Line Interface: simtcad run | shell | export | design | report | triage | serve | mcp | lit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from simtcad.ai import DesignAgent, DesignGoal
from simtcad.flow import run_deck_file
from simtcad.mcp_server import main as mcp_main


def main(argv: list[str] | None = None) -> int:
    import sys
    actual = list(sys.argv[1:] if argv is None else argv)
    if actual and actual[0] == "notes":
        from simtcad.notes.cli import main as notes_main
        return notes_main(actual[1:])

    if actual and actual[0] == "editor":
        ep = argparse.ArgumentParser(prog="simtcad editor", description="Launch SimTCAD browser 2D structure editor")
        ep.add_argument("--host", default="127.0.0.1", help="Bind host (default 127.0.0.1)")
        ep.add_argument("--port", type=int, default=8765, help="Bind port (default 8765)")
        ep.add_argument("--open", action="store_true", help="Open the editor in the default web browser")
        ea = ep.parse_args(actual[1:])
        from simtcad.web.editor.server import serve_editor
        return serve_editor(host=ea.host, port=ea.port, open_browser=ea.open)

    parser = argparse.ArgumentParser(prog="simtcad", description="SimTCAD Semiconductor TCAD CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Run a .toml, .otd, .otp, or existing TCAD .cmd simulation deck")
    p_run.add_argument("deck", help="Path to .toml, .otd, .otp, or existing TCAD .cmd deck")
    p_run.add_argument("-o", "--output", default="results", help="Output directory root")
    p_run.add_argument("-p", "--param", action="append", default=[], help="Parameter override KEY=VALUE (repeatable)")
    p_run.add_argument("--export-plt", action="store_true", help="Also export IV curves to plain-text DF-ISE .plt")
    p_run.add_argument("--export-vtk", action="store_true", help="Also export 2D/3D fields to VTK XML .vtu")
    p_run.add_argument("--jobs", type=int, default=None,
                       help="Parallel worker processes for TOML sweeps (overrides [parallel]; default 1)")
    p_run.add_argument("--threads-per-worker", type=int, default=None,
                       help="Numerical threads per parallel worker (default 1)")

    p_sh = sub.add_parser("shell", help="Start interactive TCAD REPL (Octave-style)")
    p_sh.add_argument("deck", nargs="?", default=None, help="Optional initial deck to load")
    p_sh.add_argument("-o", "--output", default="results/interactive", help="Output directory root")
    p_sh.add_argument("-c", "--command", default=None, help="Run semicolon-separated commands and exit")

    p_exp = sub.add_parser("export", help="Convert SimTCAD CSV/NPZ results to CSV, DF-ISE .plt, or VTK (.vtu/.vtk)")
    p_exp.add_argument("source", help="Source CSV curve file or NPZ field archive")
    p_exp.add_argument("output", help="Destination path (.csv, .plt, .vtu, or .vtk)")

    p_vtk = sub.add_parser("export-vtk", help="Export device fields to VTK XML (.vtu/.vts) for ParaView")
    p_vtk.add_argument("source", nargs="?", default=None,
                       help="NPZ field archive with x, y, (z), psi, n, p, net_doping")
    p_vtk.add_argument("-o", "--output", default=None, help="Output .vtu or .vts file (or directory with --case)")
    p_vtk.add_argument("--case", choices=["diode3d", "mosfet3d", "mosfet3d_narrow", "mosfet2d", "all"], default=None,
                       help="Run a built-in validation case and export it")
    p_vtk.add_argument("--format", choices=["vtu", "vts"], default="vtu", help="VTK XML format for --case output")
    p_vtk.add_argument("--length-unit", choices=["um", "nm", "cm"], default="um", help="Coordinate unit written to the file")
    p_vtk.add_argument("--extrude-um", type=float, default=None, help="Extrude a 2D result along z by this thickness [um]")
    p_vtk.add_argument("--extrude-layers", type=int, default=1, help="Number of z slabs used by --extrude-um")

    p_des = sub.add_parser("design", help="Run AI-assisted closed-loop device design")
    p_des.add_argument("goal", help='Natural-language target, e.g. "MOSFET Vth = 0.70 V"')
    p_des.add_argument("--max-evals", type=int, default=6, help="Maximum physics solver evaluations")
    p_des.add_argument("--provider", default="auto", help="LLM provider: auto|openai|anthropic|xai|local|offline")
    p_des.add_argument("--save-deck", default="", help="Optional path to save the verified TOML deck")

    p_rep = sub.add_parser("report", help="Generate a report from simulation, validation, or benchmark results")
    p_rep.add_argument("run_dir", help="Result directory (or a specific result manifest/benchmark JSON)")
    p_rep.add_argument("-o", "--output", default=None, help="Output directory (default: <run_dir>/report_<lang>)")
    p_rep.add_argument("--lang", choices=["ko", "en"], default="ko")
    p_rep.add_argument("--format", default="auto",
                       help="Comma-separated md,html,pdf or all. Default: md, plus html if Plotly is installed")
    p_rep.add_argument("--provider", default="auto", choices=["auto", "openai", "anthropic", "xai", "local", "offline"])
    p_rep.add_argument("--plotly-js", choices=["inline", "cdn"], default="inline",
                       help="Embed Plotly.js (default) or load it from a CDN")
    p_rep.add_argument("--benchmark", default=None, help="Additional benchmark directory or JSON/CSV file")
    p_rep.add_argument("--validation", default=None, help="Additional validation directory or JSON file")

    p_tri = sub.add_parser("triage", help="Classify commercial TCAD TCAD project runs: SimTCAD-runnable vs license-required")
    p_tri.add_argument("path", help="TCAD project project, TCAD project database root, or folder/deck of commercial TCAD inputs")
    p_tri.add_argument("--run", action="store_true", help="Actually run convertible cases with SimTCAD (default: classify only)")
    p_tri.add_argument("--jobs", type=int, default=1, help="Parallel SimTCAD workers for --run")
    p_tri.add_argument("-o", "--output", default="triage_out", help="Output directory for reports")
    p_tri.add_argument("--timeout", type=float, default=600.0, help="Per-run SimTCAD timeout in seconds")

    p_srv = sub.add_parser("serve", help="Start the SimTCAD FastAPI Web UI server")
    p_srv.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    p_srv.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    p_srv.add_argument("--decks-dir", default="decks", help="Decks directory")
    p_srv.add_argument("--results-dir", default="results", help="Results directory")
    p_srv.add_argument("--triage-dir", default="", help="Optional triage JSON output directory")

    sub.add_parser("mcp", help="Start the SimTCAD MCP stdio server")
    sub.add_parser("notes", help="Write Obsidian/Quartz research notes (init, sync, status, decision)")

    from simtcad.lit.cli import add_lit_parser

    add_lit_parser(sub)

    from simtcad.dtco.cli import register_dtco_subparser
    from simtcad.mixedmode.cli import register_mixed_subparser
    register_mixed_subparser(sub)

    register_dtco_subparser(sub)

    args = parser.parse_args(argv)

    if args.cmd == "run":
        params: dict[str, str] = {}
        for item in args.param:
            if "=" not in item:
                parser.exit(2, f"simtcad run: invalid --param {item!r} (expected KEY=VALUE)\n")
            k, _, v = item.partition("=")
            params[k] = v
        parallel_kw = {}
        if args.jobs is not None:
            parallel_kw["jobs"] = args.jobs
        if args.threads_per_worker is not None:
            parallel_kw["threads_per_worker"] = args.threads_per_worker
        from simtcad.parallel import positive_int
        try:
            for name, value in parallel_kw.items():
                positive_int(value, "--" + name.replace("_", "-"))
        except ValueError as exc:
            parser.exit(2, "simtcad run: " + str(exc) + "\n")
        res = run_deck_file(
            args.deck,
            output_root=args.output,
            params=params or None,
            export_plt=args.export_plt,
            export_vtk=args.export_vtk,
            **parallel_kw,
        )
        summary: dict = {"project": res.project_name, "manifest": res.manifest_path, "nodes": len(res.nodes)}
        failures = getattr(res, "failures", [])
        if failures:
            summary["failures"] = [
                {k: f[k] for k in ("node_id", "error_type", "error")} for f in failures
            ]
        print(json.dumps(summary, indent=2))
        return 1 if failures else 0

    if args.cmd == "shell":
        from simtcad.compat.repl import start_shell
        return start_shell(deck=args.deck, output_root=args.output, command=args.command)

    if args.cmd == "export-vtk":
        from simtcad.io.vtk_export import export_vtk as _export_vtk_rich

        written: list[str] = []
        try:
            if args.case:
                from simtcad.io.vtk_cases import run_case

                out_dir = Path(args.output) if args.output else Path("results/viz3d")
                cases = ["diode3d", "mosfet3d", "mosfet3d_narrow", "mosfet2d"] if args.case == "all" else [args.case]
                for c in cases:
                    written.extend(str(w) for w in run_case(c, out_dir, fmt=args.format))
            else:
                if not args.source or not args.output:
                    parser.exit(2, "simtcad export-vtk: provide SOURCE and --output, or --case\n")
                written.append(str(_export_vtk_rich(args.source, args.output, length_unit=args.length_unit,
                                                    extrude_um=args.extrude_um,
                                                    extrude_layers=args.extrude_layers)))
        except (FileNotFoundError, ValueError, KeyError) as exc:
            parser.exit(2, f"simtcad export-vtk: {exc}\n")
        print(json.dumps({"exported": written}, indent=2))
        return 0

    if args.cmd == "export":
        from simtcad.compat.exporters import export_iv_plt_from_csv, export_vtk
        src = Path(args.source)
        dst = Path(args.output)
        ext = dst.suffix.lower()
        if ext == ".plt":
            out = export_iv_plt_from_csv(src, dst)
        elif ext in (".vtu", ".vtk"):
            out = export_vtk(dst, src)
        elif ext == ".csv":
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
            out = dst
        else:
            parser.exit(2, f"simtcad export: unsupported target extension {ext!r} (expected .csv, .plt, .vtu, .vtk)\n")
        print(json.dumps({"source": str(src), "exported": str(out)}, indent=2))
        return 0

    if args.cmd == "design":
        goal = DesignGoal.from_natural_language(args.goal, max_evals=args.max_evals)
        report = DesignAgent(provider=args.provider).design(goal)
        if args.save_deck:
            Path(args.save_deck).write_text(report.toml_deck, encoding="utf-8")
        print(
            json.dumps(
                {
                    "device_type": report.goal.device_type,
                    "metric": report.goal.metric,
                    "target": report.goal.target_value,
                    "achieved": report.best_achieved,
                    "error": report.best_error,
                    "verified": report.verified_by_physics_solver,
                    "best_params": report.best_params,
                    "trials": len(report.trials),
                },
                indent=2,
            )
        )
        return 0

    if args.cmd == "report":
        from simtcad.report import generate_report

        try:
            result = generate_report(
                args.run_dir, output=args.output, lang=args.lang, formats=args.format,
                provider=args.provider, plotly_js=args.plotly_js,
                benchmark=args.benchmark, validation=args.validation,
            )
        except (FileNotFoundError, ValueError, RuntimeError) as exc:
            parser.exit(2, f"simtcad report: {exc}\n")
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "triage":
        from simtcad.triage.pipeline import TriageOptions, run_triage

        try:
            summary = run_triage(TriageOptions(path=args.path, output=args.output, run=args.run,
                                               jobs=args.jobs, timeout_s=args.timeout))
        except FileNotFoundError as exc:
            parser.exit(2, f"simtcad triage: {exc}\n")
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "serve":
        import uvicorn
        from simtcad.server import create_app

        app = create_app(
            decks_dir=args.decks_dir,
            results_dir=args.results_dir,
            triage_dir=args.triage_dir or None,
        )
        uvicorn.run(app, host=args.host, port=args.port)
        return 0

    if args.cmd == "mcp":
        mcp_main()
        return 0

    if args.cmd == "lit":
        from simtcad.lit.cli import run_lit

        return run_lit(args, parser)

    if args.cmd == "dtco":
        from simtcad.dtco.cli import run_dtco_cli

        try:
            return run_dtco_cli(args)
        except (FileNotFoundError, ValueError, RuntimeError) as exc:
            parser.exit(2, f"simtcad dtco: {exc}\n")

    if args.cmd == "mixed":
        from simtcad.mixedmode.cli import run_mixed_cli

        try:
            return run_mixed_cli(args)
        except (FileNotFoundError, ValueError, RuntimeError) as exc:
            parser.exit(2, f"simtcad mixed: {exc}\n")

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
