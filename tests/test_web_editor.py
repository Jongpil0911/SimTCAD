"""Tests for the SimTCAD browser 2D structure editor (round-trip & HTTP endpoints)."""

from __future__ import annotations

import json
import threading
from urllib.request import Request, urlopen

import pytest

from simtcad.web.editor import (
    PRESETS,
    create_editor_server,
    editor_model_to_structure,
    export_editor_formats,
    import_editor_payload,
    structure_to_editor_model,
)


def _http_json(url: str, payload: dict | None = None) -> tuple[int, dict]:
    if payload is None:
        with urlopen(url, timeout=15) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    data = json.dumps(payload).encode("utf-8")
    req = Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urlopen(req, timeout=30) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def test_editor_ots_and_python_roundtrip() -> None:
    """Export to native .ots JSON and Python script, then re-import without losing geometry/doping/contacts."""
    model = {
        "format": "simtcad-editor",
        "version": 1,
        "name": "custom_poly_dev",
        "units": "um",
        "width": 1.0,
        "regions": [
            {"name": "sub", "kind": "rect", "p0": [0.0, 0.0], "p1": [1.0, 0.5], "material": "Si", "priority": 0},
            {"name": "trench_ox", "kind": "polygon", "points": [[0.4, 0.0], [0.6, 0.0], [0.55, 0.2], [0.45, 0.2]], "material": "SiO2", "priority": 1},
        ],
        "dopings": [
            {"target": "sub", "species": "boron", "profile": "uniform", "conc": 1e17},
            {"target": [0.0, 0.0, 0.35, 0.15], "species": "phosphorus", "profile": "gaussian", "peak": 1e19, "center": [0.15, 0.0], "sigma": [0.1, 0.05]},
        ],
        "contacts": [
            {"name": "anode", "kind": "ohmic", "side": "bottom"},
            {"name": "cathode", "kind": "ohmic", "side": "top", "span": [0.0, 0.3]},
        ],
        "mesh": {
            "max_size": 0.06,
            "refinements": [{"box": [0.35, 0.0, 0.65, 0.25], "max_size": 0.025}],
        },
    }

    exported = export_editor_formats(model)
    assert '"format": "simtcad-structure"' in exported["ots_json"]
    assert "Structure2D" in exported["python_script"]
    assert 'structure = "custom_poly_dev.ots"' in exported["deck_toml"]

    # Round-trip through .ots JSON
    reimported = import_editor_payload(exported["ots_json"], fmt="ots")
    assert reimported["name"] == "custom_poly_dev"
    assert len(reimported["regions"]) == 2
    assert reimported["regions"][1]["kind"] == "polygon"
    assert len(reimported["dopings"]) == 2
    assert reimported["dopings"][1]["profile"] == "gaussian"
    assert len(reimported["contacts"]) == 2
    assert len(reimported["mesh"]["refinements"]) == 1

    # Structure built from original and reimported produce identical mesh dimensions
    m1 = editor_model_to_structure(model).build()
    m2 = editor_model_to_structure(reimported).build()
    assert (m1.nx, m1.ny) == (m2.nx, m2.ny)


def test_editor_import_structure_dvs_cmd() -> None:
    """Import a standalone Scheme-style *_dvs.cmd structure script into the editor model."""
    dvs_script = """
    (define W 1.0)
    (define H 0.5)
    (sdegeo:create-rectangle (position 0 0 0) (position W H 0) "Silicon" "substrate")
    (sdedr:define-constant-profile "p_prof" "BoronActiveConcentration" 1e17)
    (sdegeo:define-contact-set "bottom" 4 (color:rgb 1 0 0) "##")
    """
    imported = import_editor_payload(dvs_script, fmt="auto")
    assert len(imported["regions"]) == 1
    assert imported["regions"][0]["material"] == "Si"


def test_editor_http_endpoints_and_local_solve() -> None:
    """Verify GET /, /api/health, /api/presets and POST /api/export, /api/import, /api/mesh-preview, /api/run."""
    srv = create_editor_server(host="127.0.0.1", port=0)
    port = srv.server_address[1]
    base = f"http://127.0.0.1:{port}"
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        with urlopen(f"{base}/", timeout=10) as resp:
            assert resp.status == 200
            html = resp.read().decode("utf-8")
            assert "SimTCAD" in html and "<canvas" in html

        st, health = _http_json(f"{base}/api/health")
        assert st == 200 and health["status"] == "ok" and "Si" in health["materials"]

        st, pr = _http_json(f"{base}/api/presets")
        assert st == 200 and "pn_diode_2d" in pr["presets"]

        diode = PRESETS["pn_diode_2d"]
        st, exp = _http_json(f"{base}/api/export", {"model": diode})
        assert st == 200 and "ots_json" in exp and "python_script" in exp

        st, imp = _http_json(f"{base}/api/import", {"payload": exp["ots_json"], "format": "ots"})
        assert st == 200 and imp["model"]["name"] == "pn_diode_2d"

        st, mp = _http_json(f"{base}/api/mesh-preview", {"model": diode})
        assert st == 200 and mp["nx"] >= 10 and mp["ny"] >= 4

        st, res = _http_json(
            f"{base}/api/run",
            {"model": diode, "sweep": {"contact": "anode", "v_start": 0.0, "v_stop": 0.5, "n_steps": 4}},
        )
        assert st == 200
        assert res["converged"] is True
        assert len(res["iv_sweep"]) == 4
        # Forward current at 0.5 V must exceed equilibrium current at 0.0 V
        assert abs(res["iv_sweep"][-1]["I_A_cm"]) > abs(res["iv_sweep"][0]["I_A_cm"])
        assert len(res["psi_2d"]) == res["ny"]
        assert len(res["psi_2d"][0]) == res["nx"]
        # The solved bias point is also returned as VTK XML (.vtu) for ParaView
        assert res["vtk_vtu"].startswith("<?xml")
        assert 'type="UnstructuredGrid"' in res["vtk_vtu"] or 'type="StructuredGrid"' in res["vtk_vtu"]
        assert 'Name="psi"' in res["vtk_vtu"] and 'Name="log10_n"' in res["vtk_vtu"]
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=5)
