"""Interactive Octave-style TCAD REPL (`simtcad shell`)."""

from __future__ import annotations

import cmd
import json
import shlex
import sys
from typing import Any

from simtcad.compat.session import Session


class SimTCADShell(cmd.Cmd):
    """Interactive command-line shell for loading, tweaking, solving, plotting, and exporting TCAD decks."""

    intro = (
        "SimTCAD Interactive Shell (type 'help' for commands, 'quit' to exit)\n"
        "Commands: load, set, vars, info, solve, sweep, plot, export, meas, compare, calibrate"
    )
    prompt = "simtcad> "

    def __init__(self, session: Session | None = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.session = session or Session()

    def _err(self, exc: Exception) -> None:
        print(f"error: {type(exc).__name__}: {exc}", file=self.stdout)

    def do_load(self, arg: str) -> None:
        """load <deck_path> [key=val ...]  -- Load a .toml, .otd, .otp, or existing TCAD .cmd deck."""
        parts = shlex.split(arg)
        if not parts:
            print("usage: load <deck_path> [key=val ...]", file=self.stdout)
            return
        path = parts[0]
        params: dict[str, str] = {}
        for tok in parts[1:]:
            if "=" in tok:
                k, _, v = tok.partition("=")
                params[k] = v
        try:
            d = self.session.load(path, params=params or None)
            print(f"Loaded {d.source_path} (kind={d.kind}, device={d.device_type or 'native'})", file=self.stdout)
            if d.params:
                print(f"  params: {d.params}", file=self.stdout)
        except Exception as exc:
            self._err(exc)

    def do_set(self, arg: str) -> None:
        """set <key> <value>  or  set <key>=<value>  -- Set a @param@ or dotted TOML key (e.g. device.Na)."""
        parts = shlex.split(arg)
        if len(parts) == 1 and "=" in parts[0]:
            k, _, v = parts[0].partition("=")
        elif len(parts) >= 2:
            k, v = parts[0], parts[1]
        else:
            print("usage: set <key> <value>", file=self.stdout)
            return
        try:
            val = self.session.set(k, v)
            print(f"{k} = {val!r}", file=self.stdout)
        except Exception as exc:
            self._err(exc)

    def do_vars(self, _arg: str) -> None:
        """vars  -- Show current parameters and overrides."""
        print(json.dumps(self.session.vars(), indent=2, ensure_ascii=False), file=self.stdout)

    def do_info(self, _arg: str) -> None:
        """info  -- Show loaded deck summary and last simulation metrics."""
        print(json.dumps(self.session.info(), indent=2, ensure_ascii=False, default=str), file=self.stdout)

    def do_solve(self, _arg: str) -> None:
        """solve  -- Run the currently loaded deck."""
        try:
            res = self.session.solve()
            n0 = res.nodes[0]
            print(
                f"Solved {res.project_name}: converged={n0.converged}, points={len(n0.bias_values)}, "
                f"metrics={n0.metrics}",
                file=self.stdout,
            )
        except Exception as exc:
            self._err(exc)

    def do_sweep(self, arg: str) -> None:
        """sweep <terminal> <start> <stop> [steps]  -- Override DC sweep and solve immediately."""
        parts = shlex.split(arg)
        if len(parts) < 3:
            print("usage: sweep <terminal> <start> <stop> [steps]", file=self.stdout)
            return
        try:
            term = parts[0]
            start, stop = float(parts[1]), float(parts[2])
            steps = int(parts[3]) if len(parts) >= 4 else 21
            res = self.session.sweep(term, start, stop, steps=steps)
            n0 = res.nodes[0]
            print(
                f"Swept {term} [{start}, {stop}] ({steps} pts): converged={n0.converged}, metrics={n0.metrics}",
                file=self.stdout,
            )
        except Exception as exc:
            self._err(exc)

    def do_plot(self, arg: str) -> None:
        """plot [iv|field:<name>] [--out <path>] [--logy] [--html]  -- Plot IV or 2D field."""
        parts = shlex.split(arg)
        kind = "iv"
        out: str | None = None
        logy = False
        backend = "auto"
        i = 0
        while i < len(parts):
            tok = parts[i]
            if tok in ("-o", "--out") and i + 1 < len(parts):
                out = parts[i + 1]
                i += 2
            elif tok == "--logy":
                logy = True
                i += 1
            elif tok == "--html":
                backend = "plotly"
                i += 1
            elif not tok.startswith("-"):
                kind = tok
                i += 1
            else:
                i += 1
        try:
            path, _ = self.session.plot(kind=kind, out=out, logy=logy, backend=backend)
            print(f"Saved plot: {path}", file=self.stdout)
        except Exception as exc:
            self._err(exc)

    def do_export(self, arg: str) -> None:
        """export <out_path> [csv|plt|vtu|vtk]  -- Export IV curves or fields."""
        parts = shlex.split(arg)
        if not parts:
            print("usage: export <out_path> [csv|plt|vtu|vtk]", file=self.stdout)
            return
        out = parts[0]
        fmt = parts[1] if len(parts) >= 2 else None
        try:
            p = self.session.export(out, fmt=fmt)
            print(f"Exported: {p}", file=self.stdout)
        except Exception as exc:
            self._err(exc)

    def do_meas(self, arg: str) -> None:
        """meas [list] | meas load [file] [x=Vg] [y=Id|A,B|*] [xunit=V] [yunit=A/cm]
        [W=10um] [T=300] [tag=measured|simulated-literature|analytic] [tool=...] [model=...]
        [doi=...] [figure=...] [curve=...] [sheet=...] [group_by=...]
        -- List or load reference data; bare file names are looked up in measurements/."""
        parts = shlex.split(arg)
        try:
            if not parts or parts[0] == "list":
                files = self.session.measurement_files()
                if not files:
                    print("No measurement files found in measurements/", file=self.stdout)
                for f in files:
                    print(f, file=self.stdout)
                return
            if parts[0] != "load":
                raise ValueError("usage: meas list | meas load [file] [key=value ...]")
            path = None
            kw: dict[str, Any] = {}
            units: dict[str, str] = {}
            meta: dict[str, Any] = {}
            source: dict[str, Any] = {}
            xname = "x"
            for i, tok in enumerate(parts[1:]):
                if "=" not in tok:
                    if i == 0:
                        path = tok
                        continue
                    raise ValueError(f"Unexpected argument {tok!r}")
            opts = dict(tok.split("=", 1) for tok in parts[1:] if "=" in tok)
            if "x" in opts:
                kw["x"] = xname = opts.pop("x")
            yname: str | None = None
            y: Any = None
            if "y" in opts:
                v = opts.pop("y")
                y = v if v == "*" or "," not in v else v.split(",")
                kw["y"] = y
            for key, val in opts.items():
                if key == "xunit":
                    units[xname if "x" in kw else "x"] = val
                elif key == "yunit":
                    units["y"] = val
                elif key in ("W", "T", "tag", "device", "tool", "model", "analysis", "polarity"):
                    meta[key] = float(val) if key == "T" else val
                elif key in ("doi", "figure", "curve"):
                    source[key] = val
                elif key in ("sheet", "group_by"):
                    kw[key] = val
                else:
                    raise ValueError(f"Unknown option {key!r}")
            if units:
                kw["units"] = units
            if meta:
                kw["meta"] = meta
            if source:
                kw["source"] = source
            m = self.session.load_measurement(path, **kw)
            print(f"Loaded reference {m.path} (tag={m.tag}, curves={list(m.curves)}, normalized to A/cm)",
                  file=self.stdout)
        except Exception as exc:
            self._err(exc)

    def complete_meas(self, text: str, line: str, begidx: int, endidx: int) -> list[str]:
        words = line[:begidx].split()
        if len(words) <= 1:
            return [w for w in ("list", "load") if w.startswith(text)]
        return [f.name for f in self.session.measurement_files() if f.name.startswith(text)]

    def do_compare(self, arg: str) -> None:
        """compare [file] [curve=NAME] [unit=A/cm] [kind=transfer|breakdown|iv]
        [vth=CURRENT] [bv=CURRENT] [out=DIR]
        -- Compare the last sweep with reference data (auto-loads measurements/ data if needed).
        out=DIR writes CSV, JSON, PNG, and HTML reports."""
        try:
            path = None
            out = None
            kw: dict[str, Any] = {}
            for i, tok in enumerate(shlex.split(arg)):
                if "=" not in tok:
                    if i != 0:
                        raise ValueError(f"Unexpected argument {tok!r}")
                    path = tok
                    continue
                k, _, v = tok.partition("=")
                if k in ("curve", "unit", "kind", "terminal"):
                    kw[k] = v
                elif k == "vth":
                    kw["vth_current"] = float(v)
                elif k == "bv":
                    kw["bv_current"] = float(v)
                elif k == "out":
                    out = v
                else:
                    raise ValueError(f"Unknown option {k!r}")
            cmp = self.session.compare(path, **kw)
            print(repr(cmp), file=self.stdout)
            if out:
                for kind, p in cmp.export(out).items():
                    print(f"{kind}: {p}", file=self.stdout)
        except Exception as exc:
            self._err(exc)

    def complete_compare(self, text: str, line: str, begidx: int, endidx: int) -> list[str]:
        return [f.name for f in self.session.measurement_files() if f.name.startswith(text)]

    def do_calibrate(self, arg: str) -> None:
        """calibrate <param>=<lower>:<upper> [...] [max_evals=N] [curve=NAME]
        -- Fit only the listed parameters within the given bounds.
        Results are recorded as calibrated. Example: calibrate device.Na=5e15:5e16"""
        try:
            params: dict[str, tuple[float, float]] = {}
            kw: dict[str, Any] = {}
            for tok in shlex.split(arg):
                k, sep, v = tok.partition("=")
                if not sep:
                    raise ValueError(f"Expected <param>=<lower>:<upper>, got {tok!r}")
                if k == "max_evals":
                    kw[k] = int(v)
                elif k == "curve":
                    kw[k] = v
                else:
                    lo, colon, hi = v.partition(":")
                    if not colon:
                        raise ValueError(f"Parameter {k!r} requires lower:upper bounds")
                    params[k] = (float(lo), float(hi))
            result = self.session.calibrate(params, **kw)
            print("Calibrated parameters:", file=self.stdout)
            for k, v in result.parameters.items():
                print(f"  {k}: {result.initial[k]:.6g} -> {v:.6g}", file=self.stdout)
            print(repr(result.comparison), file=self.stdout)
        except Exception as exc:
            self._err(exc)

    def preloop(self) -> None:
        try:
            files = self.session.measurement_files()
        except OSError:
            files = []
        if files:
            print(f"Found {len(files)} reference file(s) in measurements/ (use 'meas load <file>')",
                  file=self.stdout)

    def do_quit(self, _arg: str) -> bool:
        """Exit the shell."""
        return True

    do_exit = do_quit
    do_EOF = do_quit

    def emptyline(self) -> bool:
        return False

    def run_script(self, script: str) -> None:
        """Execute semicolon- or newline-separated commands non-interactively."""
        for raw in script.replace(";", "\n").splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if self.onecmd(line):
                break


def start_shell(
    deck: str | None = None,
    output_root: str = "results/interactive",
    command: str | None = None,
) -> int:
    """Entry point for `simtcad shell`."""
    try:
        import readline  # noqa: F401
    except ImportError:
        pass
    sh = SimTCADShell(session=Session(output_root=output_root))
    if deck:
        sh.do_load(deck)
    if command:
        sh.run_script(command)
        return 0
    if not sys.stdin.isatty():
        sh.run_script(sys.stdin.read())
        return 0
    sh.cmdloop()
    return 0
