"""Local design viewer with live update, embedded Python console and GUI action log (phase B, first slice).

A small HTTP server bound to localhost only serves one HTML page (canvas rendering of
materials, doping and mesh) and a JSON API:

* GET  /api/state   structure snapshot (regions, mesh, doping, contacts, history, version)
* GET  /api/events  server-sent events; emits the version whenever the model changes
* POST /api/exec    run Python in the console namespace (s is the live structure)
* POST /api/action  perform a GUI action, executed as the same Structure2D call
* GET  /api/script  replayable Python script of the whole session

Every operation, typed in the console or triggered by a GUI action, ends up in
s.history as the equivalent Python call, so the script replays the session exactly.
"""

from __future__ import annotations

import ast
import contextlib
import io
import json
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import numpy as np

from simtcad.design import Structure2D

GUI_METHODS = ("rect", "polygon", "circle", "union", "intersect", "subtract", "dope", "contact",
               "mesh", "refine", "set_priority")


class DesignSession:
    """One live structure shared by the viewer, the console and the GUI actions."""

    def __init__(self, structure: Structure2D | None = None) -> None:
        self.s = structure or Structure2D("design", units="um")
        self.version = 0
        self.lock = threading.RLock()
        self.changed = threading.Condition(self.lock)
        self.ns: dict[str, Any] = {}
        self.reset_namespace()
        self.gui_actions: list[str] = []

    def reset_namespace(self) -> None:
        import simtcad as ot
        self.ns = {"ot": ot, "np": np, "s": self.s}

    def touch(self) -> None:
        with self.changed:
            self.version += 1
            self.changed.notify_all()

    def execute(self, code: str, source: str = "console") -> dict[str, Any]:
        """Execute code with s bound to the live structure."""
        out = io.StringIO()
        error = None
        with self.lock:
            self.ns["s"] = self.s
            before = len(self.s.history)
            try:
                tree = ast.parse(code, mode="exec")
                last_expr = None
                if tree.body and isinstance(tree.body[-1], ast.Expr):
                    last_expr = ast.Expression(tree.body.pop().value)
                with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
                    exec(compile(tree, "<console>", "exec"), self.ns)
                    if last_expr is not None:
                        val = eval(compile(last_expr, "<console>", "eval"), self.ns)
                        if val is not None:
                            print(repr(val), file=out)
                new_s = self.ns.get("s")
                if isinstance(new_s, Structure2D) and new_s is not self.s:
                    self.s = new_s
            except Exception:
                error = traceback.format_exc(limit=3)
            added = self.s.history[before:] if error is None else []
        self.touch()
        return {"ok": error is None, "output": out.getvalue(), "error": error, "recorded": added,
                "version": self.version}

    def action(self, method: str, args: list[Any] | None = None, kwargs: dict[str, Any] | None = None,
               assign: str | None = None) -> dict[str, Any]:
        """Run a GUI action as the equivalent Python call."""
        if method not in GUI_METHODS:
            return {"ok": False, "error": f"unsupported GUI action {method!r}", "version": self.version}
        args = list(args or [])
        kwargs = dict(kwargs or {})

        def lit(v: Any) -> str:
            if isinstance(v, dict) and "$region" in v:
                return repr(str(v["$region"]))  # regions are addressable by name
            if isinstance(v, list):
                return "(" + ", ".join(lit(x) for x in v) + ("," if len(v) == 1 else "") + ")"
            return repr(v)

        parts = [lit(a) for a in args] + [f"{k}={lit(v)}" for k, v in kwargs.items()]
        line = f"s.{method}({', '.join(parts)})"
        if assign and assign.isidentifier():
            line = f"{assign} = {line}"
        res = self.execute(line, source="gui")
        if res["ok"]:
            self.gui_actions.append(line)
        res["python"] = line
        return res

    def script(self) -> str:
        return self.s.to_script()

    def state(self) -> dict[str, Any]:
        with self.lock:
            s = self.s
            regions = [{"name": r.name, "material": r.material, "priority": r.priority,
                        "bounds": list(r.bounds)} for r in s._physical_regions()]
            out: dict[str, Any] = {"version": self.version, "name": s.name, "units": s.units,
                                   "regions": regions, "history": s.history, "script": s.to_script(),
                                   "gui_actions": list(self.gui_actions), "error": None, "mesh": None}
            if not regions:
                return out
            try:
                m = s.build()
                f = s._u2cm()
                eff = m.effective_region_materials()
                ids = sorted(int(v) for v in np.unique(m.cell_region))
                names = {}
                for rid in ids:
                    mm = m.region_materials.get(rid) or eff.get(rid)
                    names[str(rid)] = mm.name if mm else str(rid)
                Nd = m.Nd if m.Nd is not None else 0.5 * (m.total_doping + m.net_doping)
                Na = m.Na if m.Na is not None else 0.5 * (m.total_doping - m.net_doping)
                contacts = []
                for cname, c in m.contacts.items():
                    contacts.append({"name": cname, "kind": c.kind,
                                     "x": (m.x[c.node_indices % m.nx] / f).tolist(),
                                     "y": (m.y[c.node_indices // m.nx] / f).tolist()})
                out["mesh"] = {
                    "x": (m.x / f).tolist(), "y": (m.y / f).tolist(),
                    "cell_region": m.cell_region.astype(int).tolist(),
                    "materials": names,
                    "net": (Nd - Na).tolist(), "abs": (Nd + Na).tolist(),
                    "contacts": contacts,
                }
                out["warnings"] = list(s.warnings)
            except Exception as exc:
                out["error"] = f"{type(exc).__name__}: {exc}"
            return out


def _page() -> bytes:
    return (Path(__file__).with_name("design_viewer_page.html")).read_bytes()


from pathlib import Path  # noqa: E402


def make_handler(session: DesignSession):
    class Handler(BaseHTTPRequestHandler):
        server_version = "SimTCADDesignViewer/0.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def _local(self) -> bool:
            return self.client_address[0] in ("127.0.0.1", "::1")

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj: Any, code: int = 200) -> None:
            self._send(code, json.dumps(obj).encode("utf-8"), "application/json")

        def do_GET(self) -> None:  # noqa: N802
            if not self._local():
                self._json({"error": "localhost only"}, 403)
                return
            path = self.path.split("?")[0]
            if path in ("/", "/index.html"):
                self._send(200, _page(), "text/html; charset=utf-8")
            elif path == "/api/state":
                self._json(session.state())
            elif path == "/api/script":
                self._send(200, session.script().encode("utf-8"), "text/x-python; charset=utf-8")
            elif path == "/api/events":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                last = -1
                try:
                    while True:
                        with session.changed:
                            if session.version == last:
                                session.changed.wait(timeout=15.0)
                            v = session.version
                        self.wfile.write(f"data: {v}\n\n".encode())
                        self.wfile.flush()
                        last = v
                except (BrokenPipeError, ConnectionResetError):
                    return
            else:
                self._json({"error": "not found"}, 404)

        def do_POST(self) -> None:  # noqa: N802
            if not self._local():
                self._json({"error": "localhost only"}, 403)
                return
            n = int(self.headers.get("Content-Length", "0"))
            try:
                req = json.loads(self.rfile.read(n) or b"{}")
            except json.JSONDecodeError:
                self._json({"error": "invalid JSON"}, 400)
                return
            if self.path == "/api/exec":
                self._json(session.execute(str(req.get("code", ""))))
            elif self.path == "/api/action":
                self._json(session.action(str(req.get("method", "")), req.get("args"), req.get("kwargs"),
                                          req.get("assign")))
            else:
                self._json({"error": "not found"}, 404)

    return Handler


def start_viewer(structure: Structure2D | None = None, port: int = 8765,
                 host: str = "127.0.0.1") -> tuple[ThreadingHTTPServer, DesignSession]:
    """Start the viewer server in a background thread (localhost only)."""
    if host not in ("127.0.0.1", "localhost"):
        raise ValueError("the design viewer is served on localhost only")
    session = DesignSession(structure)
    httpd = ThreadingHTTPServer((host, port), make_handler(session))
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, session


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="SimTCAD design viewer (localhost only)")
    ap.add_argument("script", nargs="?", help="design script that defines s = ot.Structure2D(...)")
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args(argv)
    s = None
    if a.script:
        ns: dict = {"__name__": "__simtcad_design__"}
        exec(compile(Path(a.script).read_text(encoding="utf-8"), a.script, "exec"), ns)
        s = ns.get("s")
        if not isinstance(s, Structure2D):
            s = next((v for v in ns.values() if isinstance(v, Structure2D)), None)
        if s is None:
            ap.error("script does not define a Structure2D")
    httpd, _ = start_viewer(s, port=a.port)
    print(f"SimTCAD design viewer: http://127.0.0.1:{a.port}/  (Ctrl+C to stop)")
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        httpd.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
