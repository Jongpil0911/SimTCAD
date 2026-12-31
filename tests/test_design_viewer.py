"""Tests for the design viewer session: console, GUI actions, record -> replay."""

from __future__ import annotations

import json
import urllib.request

import numpy as np

from simtcad.design import Structure2D
from simtcad.design_viewer import DesignSession, start_viewer


def _gui_session() -> DesignSession:
    ses = DesignSession(Structure2D("gui", background="SiO2"))
    assert ses.action("rect", ["sub", [0, 0], [2, 1]], {"material": "Si"}, assign="sub")["ok"]
    assert ses.action("rect", ["ox", [0.5, 1], [1.5, 1.02]], {"material": "SiO2"}, assign="ox")["ok"]
    assert ses.action("dope", [{"$region": "sub"}, "boron", 1e17])["ok"]
    assert ses.action("contact", ["bulk"], {"side": "bottom"})["ok"]
    assert ses.action("contact", ["gate"], {"on": {"$region": "ox"}, "kind": "gate"})["ok"]
    return ses


def test_gui_actions_are_python_calls():
    ses = _gui_session()
    assert ses.gui_actions[0] == "sub = s.rect('sub', (0, 0), (2, 1), material='Si')"
    assert "s.dope('sub', 'boron', 1e+17)" in ses.gui_actions
    # the canonical history records the same operations (formatting may differ)
    assert len(ses.gui_actions) == len(ses.s.history)
    assert [op["method"] for op in ses.s.operations] == ["rect", "rect", "dope", "contact", "contact"]


def test_record_replay_identical_structure(tmp_path):
    ses = _gui_session()
    # mix in console edits on the same model
    r = ses.execute("s.refine((0.5, 0.9, 1.5, 1.02), 0.005)\ns.dope((0, 0.8, 0.3, 1.0), 'arsenic', 1e19)")
    assert r["ok"], r["error"]
    script = tmp_path / "session.py"
    script.write_text(ses.script(), encoding="utf-8")
    replay = Structure2D.from_script(script)
    assert replay.history == ses.s.history
    a, b = ses.s.build(), replay.build()
    for k in ("x", "y", "cell_region", "net_doping", "total_doping"):
        assert np.array_equal(getattr(a, k), getattr(b, k)), k
    assert set(a.contacts) == set(b.contacts)
    for c in a.contacts:
        assert np.array_equal(a.contacts[c].node_indices, b.contacts[c].node_indices)
    saved = tmp_path / "session.ots"
    ses.s.save(saved)
    assert Structure2D.load(saved).to_script() == ses.script()


def test_console_errors_and_replacement():
    ses = DesignSession()
    r = ses.execute("1/0")
    assert not r["ok"] and "ZeroDivisionError" in r["error"]
    r = ses.execute("s = ot.Structure2D('other')\nq = s.rect('q', (0, 0), (1, 1))\ns.name")
    assert r["ok"] and "other" in r["output"]
    assert ses.s.name == "other"


def test_http_api_localhost():
    httpd, ses = start_viewer(port=0)
    port = httpd.server_address[1]
    base = f"http://127.0.0.1:{port}"
    try:
        page = urllib.request.urlopen(base + "/").read().decode()
        assert "SimTCAD Design Viewer" in page
        req = urllib.request.Request(base + "/api/action", method="POST",
                                     data=json.dumps({"method": "rect", "args": ["a", [0, 0], [1, 1]],
                                                      "kwargs": {"material": "Si"}, "assign": "a"}).encode(),
                                     headers={"Content-Type": "application/json"})
        res = json.loads(urllib.request.urlopen(req).read())
        assert res["ok"] and res["python"] == "a = s.rect('a', (0, 0), (1, 1), material='Si')"
        req = urllib.request.Request(base + "/api/exec", method="POST",
                                     data=json.dumps({"code": "s.contact('l', side='left')"}).encode(),
                                     headers={"Content-Type": "application/json"})
        assert json.loads(urllib.request.urlopen(req).read())["ok"]
        st = json.loads(urllib.request.urlopen(base + "/api/state").read())
        assert st["mesh"] is not None and st["error"] is None
        assert len(st["history"]) == 2 and st["history"][1] == "s.contact('l', side='left')"
        assert st["version"] >= 2
        script = urllib.request.urlopen(base + "/api/script").read().decode()
        assert script == ses.script()
    finally:
        httpd.shutdown()
        httpd.server_close()
