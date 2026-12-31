"""Zero-dependency HTTP server for the SimTCAD browser 2D structure editor."""

from __future__ import annotations

import json
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from simtcad.web.editor.model import (
    AVAILABLE_MATERIALS,
    PRESETS,
    export_editor_formats,
    import_editor_payload,
    preview_editor_mesh,
    run_editor_simulation,
)

_HTML_PATH = Path(__file__).with_name("index.html")


class EditorRequestHandler(BaseHTTPRequestHandler):
    """HTTP request handler serving the static editor SPA and local TCAD APIs."""

    server_version = "SimTCAD-Editor/1.0"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length) if length > 0 else b"{}"
        return json.loads(body.decode("utf-8"))

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            html = _HTML_PATH.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
            return

        if path == "/api/health":
            self._send_json({"status": "ok", "materials": AVAILABLE_MATERIALS})
            return

        if path == "/api/presets":
            self._send_json({"presets": PRESETS})
            return

        self._send_json({"error": f"Not found: {path}"}, status=HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        try:
            body = self._read_json()
            if path == "/api/export":
                self._send_json(export_editor_formats(body.get("model", body)))
                return
            if path == "/api/import":
                model = import_editor_payload(str(body.get("payload", "")), str(body.get("format", "auto")))
                self._send_json({"model": model})
                return
            if path == "/api/mesh-preview":
                self._send_json(preview_editor_mesh(body.get("model", body)))
                return
            if path == "/api/run":
                res = run_editor_simulation(
                    body.get("model", body),
                    bias=body.get("bias"),
                    sweep=body.get("sweep"),
                )
                self._send_json(res)
                return
            self._send_json({"error": f"Not found: {path}"}, status=HTTPStatus.NOT_FOUND)
        except Exception as exc:  # noqa: BLE001
            self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)


def create_editor_server(host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer bound to (host, port)."""
    return ThreadingHTTPServer((host, port), EditorRequestHandler)


def serve_editor(host: str = "127.0.0.1", port: int = 8765, open_browser: bool = False) -> int:
    """Run the SimTCAD browser structure editor until interrupted."""
    srv = create_editor_server(host=host, port=port)
    actual_port = srv.server_address[1]
    url = f"http://{host}:{actual_port}/"
    print(f"SimTCAD Structure Editor running at {url} (Ctrl+C to stop)")
    if open_browser:
        threading.Timer(0.3, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0
