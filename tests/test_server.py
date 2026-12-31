"""Smoke and integration tests for the SimTCAD FastAPI REST + WebSocket server."""

from __future__ import annotations

import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from simtcad.server import create_app  # noqa: E402


def test_server_rest_and_websocket(tmp_path):
    app = create_app(
        decks_dir="decks",
        results_dir=tmp_path / "results",
        triage_dir=None,
    )
    with TestClient(app) as client:
        # Health
        r = client.get("/api/health")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "ok"
        assert "rust_available" in body

        # Decks list & read
        r = client.get("/api/decks")
        assert r.status_code == 200
        names = [d["name"] for d in r.json()["decks"]]
        assert "pn_diode_2d.toml" in names

        r = client.get("/api/decks/pn_diode_2d.toml")
        assert r.status_code == 200
        assert "[device]" in r.json()["content"]

        # Triage placeholder format check
        r = client.get("/api/triage")
        assert r.status_code == 200
        tri = r.json()
        expected_cats = {
            "RUN_SIMTCAD",
            "RUN_SIMTCAD_WITH_CAVEAT",
            "UNSUPPORTED",
            "HAVE_RESULT",
            "STRUCTURE_ONLY",
        }
        assert set(tri["summary"]["categories"]) == expected_cats
        assert len(tri["runs"]) >= 5

        # Start run + WebSocket progress
        engine = "rust" if body["rust_available"] else "python"
        r = client.post(
            "/api/runs",
            json={"deck_name": "pn_diode_2d.toml", "engine": engine, "project_name": "test_ws_diode"},
        )
        assert r.status_code == 200
        run_id = r.json()["run_id"]

        events = []
        with client.websocket_connect(f"/ws/runs/{run_id}") as ws:
            while True:
                ev = ws.receive_json()
                events.append(ev)
                if ev.get("type") in ("done", "error"):
                    break

        assert any(e.get("type") == "done" for e in events), f"Unexpected events: {events}"

        # Inspect saved run detail (IV, band diagram, 2D fields)
        r = client.get("/api/runs/test_ws_diode")
        assert r.status_code == 200
        detail = r.json()
        assert detail["band_diagram"] is not None
        assert detail["fields"] is not None
        assert len(detail["node"]["bias_values"]) > 0
