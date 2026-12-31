"""Replication pipeline: classify new open-access papers, build an SimTCAD deck, run it with a
timeout, and compare against numbers reported in the paper.

Without an AI backend the deck comes from a deterministic template for the detected device type,
filled with structure parameters found by regex in the title/abstract; missing parameters keep
SimTCAD defaults and are listed as assumptions. With an AI backend the model extracts the
structure/doping/models into the deck JSON.

Only open-access content is used (arXiv, or an OpenAlex/S2/Crossref OA URL). Paywalled PDFs are
never downloaded.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
import tomllib
import urllib.request
from pathlib import Path
from typing import Any

from simtcad.lit import paths

SUPPORTED_DEVICES = ("pn_diode", "mosfet", "mos_capacitor", "gan_hemt", "gan_hemt_dmode", "gan_hemt_pgate")

_DEVICE_PATTERNS: list[tuple[str, str, bool]] = [
    ("gan_hemt_pgate", r"p-?gan[- ]gate|p-gan hemt|enhancement[- ]mode gan|e-mode gan|normally[- ]off gan", True),
    ("gan_hemt", r"\bhemt|algan/gan|gan-on-\w+|2deg|ingan/gan", True),
    ("finfet", r"finfet|gate[- ]all[- ]around|\bgaa\b|nanosheet|nanowire transistor", False),
    ("sic", r"\bsic\b|4h-sic|silicon carbide", False),
    ("igbt", r"\bigbt\b", False),
    ("opto", r"solar cell|photovolta|\bled\b|photodetector|laser diode", False),
    ("memory", r"\bdram\b|\bflash memory|reram|ferroelectric memory|\bmram\b", False),
    ("mosfet", r"mosfet|\bnmos|\bpmos|mos transistor", True),
    ("mos_capacitor", r"mos capacitor|moscap", True),
    ("pn_diode", r"p-?n (junction|diode)|\bpn diode|pin diode|zener|band-to-band|btbt|tunnel diode|schottky diode", True),
]

_NUM = r"([0-9]+(?:\.[0-9]+)?)"


def detect_device(text: str, hint: str = "") -> tuple[str, bool]:
    t = text.lower()
    for dev, pat, ok in _DEVICE_PATTERNS:
        if re.search(pat, t):
            return dev, ok
    if hint:
        return hint, hint in SUPPORTED_DEVICES
    return "", False


def _to_cm3(value: float, unit: str) -> float:
    u = unit.lower().replace(" ", "")
    if u.startswith("m"):
        return value * 1e6
    return value


def extract_structure_params(text: str, device: str) -> dict[str, float]:
    """Regex extraction of common structure/doping parameters from title+abstract text."""
    t = text.replace("\u00b5", "u").replace("\u03bc", "u").replace("\u2212", "-")
    p: dict[str, float] = {}

    def find(pat: str) -> re.Match | None:
        return re.search(pat, t, re.I)

    m = find(r"(?:gate length|\bl_?g\b)\s*(?:of|=|:|is)?\s*" + _NUM + r"\s*(nm|um)")
    if m:
        v = float(m.group(1)) / (1000.0 if m.group(2).lower() == "nm" else 1.0)
        p["L_gate_um" if device == "mosfet" else "L_g_um"] = v
    m = find(_NUM + r"\s*(nm|um)\s*(?:long\s*)?gate")
    if m and "L_gate_um" not in p and "L_g_um" not in p:
        v = float(m.group(1)) / (1000.0 if m.group(2).lower() == "nm" else 1.0)
        p["L_gate_um" if device == "mosfet" else "L_g_um"] = v
    m = find(r"(?:oxide thickness|\bt_?ox\b|gate oxide)\s*(?:of|=|:|is)?\s*" + _NUM + r"\s*nm")
    if not m:
        m = find(_NUM + r"\s*nm[- ]thick\s*(?:gate\s*)?oxide")
    if m:
        p["t_ox_nm"] = float(m.group(1))
    m = find(r"(?:barrier thickness|barrier layer thickness|algan thickness)\s*(?:of|=|:|is)?\s*" + _NUM + r"\s*nm")
    if not m:
        m = find(_NUM + r"\s*nm[- ]thick\s*(?:algan|barrier)")
    if m:
        p["t_bar_nm"] = float(m.group(1))
    m = find(r"al\s*(?:mole fraction|composition|content)\s*(?:of|=|:|is)?\s*" + _NUM + r"\s*(%?)")
    if m:
        v = float(m.group(1))
        p["al_fraction"] = v / 100.0 if (m.group(2) == "%" or v > 1) else v
    else:
        m = find(r"al\s*\(?\s*(0?\.\d+)\s*\)?\s*ga")
        if m:
            p["al_fraction"] = float(m.group(1))
    m = find(r"p-?gan(?:\s*(?:layer|cap))?\s*(?:thickness)?\s*(?:of|=|:|is)?\s*" + _NUM + r"\s*nm")
    if m and device == "gan_hemt_pgate":
        p["t_pgan_nm"] = float(m.group(1))
    dop = (r"([0-9]+(?:\.[0-9]+)?)\s*(?:x|\u00d7|\*)\s*10\s*\^?\s*\{?\s*([0-9]{1,2})\s*\}?\s*"
           r"(cm\s*\^?\s*-?\s*3|cm-3|/cm3|m\s*\^?\s*-?\s*3)")
    m = find(r"(?:substrate|channel|body|bulk)\s*(?:doping|concentration)\s*(?:of|=|:|is)?\s*" + dop)
    if m:
        v = _to_cm3(float(m.group(1)) * 10 ** int(m.group(2)), m.group(3))
        p["Na_sub" if device in ("mosfet", "mos_capacitor") else "Nd_ch"] = v
    m = find(r"(?:p-type|acceptor|boron)\s*(?:doping|concentration)?\s*(?:of|=|:|is)?\s*" + dop)
    if m and device == "pn_diode":
        p["Na"] = _to_cm3(float(m.group(1)) * 10 ** int(m.group(2)), m.group(3))
    m = find(r"(?:n-type|donor|phosphorus)\s*(?:doping|concentration)?\s*(?:of|=|:|is)?\s*" + dop)
    if m and device == "pn_diode":
        p["Nd"] = _to_cm3(float(m.group(1)) * 10 ** int(m.group(2)), m.group(3))
    m = find(r"(?:mg|magnesium)\s*(?:doping)?\s*(?:concentration)?\s*(?:of|=|:|is)?\s*" + dop)
    if m and device == "gan_hemt_pgate":
        p["Na_pgan"] = _to_cm3(float(m.group(1)) * 10 ** int(m.group(2)), m.group(3))
    return p


_METRIC_PATTERNS: list[tuple[str, str, dict[str, float]]] = [
    ("vth", r"(?:threshold voltage|\bv_?th\b)\s*(?:\(vth\))?\s*(?:of|=|:|is|was|about|around)?\s*([+-]?[0-9]+(?:\.[0-9]+)?)\s*(mv|v)\b",
     {"mv": 1e-3, "v": 1.0}),
    ("ss_mV_dec", r"(?:subthreshold swing|\bss\b)\s*(?:\(ss\))?\s*(?:of|=|:|is|was|about|around)?\s*" + _NUM + r"\s*mv\s*/\s*dec",
     {}),
    ("bv", r"(?:breakdown voltage|\bbv\b|\bv_?br\b)\s*(?:of|=|:|is|was|about|around)?\s*" + _NUM + r"\s*(kv|v)\b",
     {"kv": 1e3, "v": 1.0}),
    ("ideality_factor", r"ideality factor\s*(?:of|=|:|is|was|about|around)?\s*" + _NUM, {}),
    ("gm_max_mS_mm", r"(?:peak |maximum |max\.? )?transconductance\s*(?:\(gm\))?\s*(?:of|=|:|is|was)?\s*" + _NUM + r"\s*ms/mm", {}),
    ("id_max_A_mm", r"(?:maximum|max\.?|peak|saturation) drain current\s*(?:density)?\s*(?:of|=|:|is|was)?\s*" + _NUM + r"\s*(ma/mm|a/mm)",
     {"ma/mm": 1e-3, "a/mm": 1.0}),
    ("ion_ioff_ratio", r"on/off(?: current)? ratio\s*(?:of|=|:|is|was)?\s*(?:[0-9.]+\s*(?:x|\u00d7)\s*)?10\s*\^?\s*\{?\s*([0-9]{1,2})", {}),
]


def extract_reported_metrics(text: str, device: str) -> dict[str, float]:
    t = text.replace("\u2212", "-")
    out: dict[str, float] = {}
    for key, pat, conv in _METRIC_PATTERNS:
        m = re.search(pat, t, re.I)
        if not m:
            continue
        if key == "ion_ioff_ratio":
            out[key] = float(10 ** int(m.group(1)))
            continue
        v = float(m.group(1))
        if conv and m.lastindex and m.lastindex >= 2 and m.group(2):
            v *= conv.get(m.group(2).lower(), 1.0)
        if key == "vth":
            key = {"mosfet": "vth_cc_V", "gan_hemt": "vth_1mA_mm_V", "gan_hemt_dmode": "vth_1mA_mm_V",
                   "gan_hemt_pgate": "vth_1mA_mm_V"}.get(device, "vth")
        if key == "bv":
            key = "bv_V"
        out[key] = v
    return out


def is_open_access(rec: dict[str, Any]) -> bool:
    return bool(rec.get("arxiv_id")) or bool(rec.get("is_oa") and rec.get("oa_url"))


def _get_html(url: str, timeout: float) -> str:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "SimTCAD-litwatch/0.1"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if "pdf" in resp.headers.get("Content-Type", "").lower():
                return ""
            html = resp.read(3_000_000).decode("utf-8", errors="replace")
    except Exception:
        return ""
    html = re.sub(r"(?is)<(script|style).*?</\1>", " ", html)
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html))


def fetch_oa_text(rec: dict[str, Any], timeout: float = 30.0) -> str:
    """Fetch open-access HTML full text (arXiv HTML or an OA landing page). Never fetches PDFs or paywalled pages."""
    url = ""
    if rec.get("arxiv_id"):
        url = f"https://arxiv.org/html/{rec['arxiv_id']}"
        txt = _get_html(url, timeout)
        if txt:
            return txt
        url = f"https://arxiv.org/abs/{rec['arxiv_id']}"
    elif rec.get("is_oa") and rec.get("oa_url"):
        cand = str(rec["oa_url"])
        if cand.lower().endswith("/pdf"):
            cand = cand[:-4]  # e.g. MDPI .../pdf -> article landing page
        if not cand.lower().endswith(".pdf"):
            url = cand
    if not url:
        return ""
    return _get_html(url, timeout)


def digitize_figure_stub(rec: dict[str, Any], figure: str = "") -> dict[str, Any]:
    """Placeholder for figure digitization (planned): returns no data."""
    return {"status": "not_implemented", "figure": figure, "points": []}


def classify(rec: dict[str, Any], theme_hint: str = "", text: str | None = None) -> dict[str, Any]:
    text = text if text is not None else f"{rec.get('title', '')}. {rec.get('abstract', '')}"
    device, supported = detect_device(text, theme_hint)
    params = extract_structure_params(text, device) if device else {}
    metrics = extract_reported_metrics(text, device) if device else {}
    reasons = []
    if not is_open_access(rec):
        reasons.append("not open access (paywalled; not downloaded)")
    if not device:
        reasons.append("device type not identified")
    elif not supported:
        reasons.append(f"device type '{device}' not yet supported by SimTCAD")
    if supported and not params:
        reasons.append("no structure/doping parameters found in available text")
    if supported and not metrics:
        reasons.append("no comparable reported numbers (Vth, SS, BV, ideality, gm, Ion/Ioff) found")
    return {"device_type": device, "supported": supported, "params": params, "reported": metrics,
            "replicable": not reasons, "reasons": reasons}


_TEMPLATES: dict[str, dict[str, Any]] = {
    "mosfet": {"device": {"type": "mosfet", "L_gate_um": 1.0, "L_sd_um": 0.5, "H_si_um": 0.8, "xj_um": 0.15,
                          "Na_sub": 1.0e17, "Nd_sd": 1.0e19, "t_ox_nm": 10.0},
               "physics": {"mobility_model": "caughey_thomas", "enable_srh": True},
               "solve": {"terminal": "gate", "start": 0.0, "stop": 2.0, "steps": 21, "fixed_biases": {"drain": 0.05}}},
    "mos_capacitor": {"device": {"type": "mos_capacitor", "t_ox_nm": 10.0, "Na_sub": 1.0e17},
                      "physics": {}, "solve": {"terminal": "gate", "start": -2.0, "stop": 2.0, "steps": 21}},
    "pn_diode": {"device": {"type": "pn_diode", "length_um": 2.0, "height_um": 0.5, "junction_um": 1.0, "Na": 1.0e16, "Nd": 1.0e16},
                 "physics": {"mobility_model": "caughey_thomas", "enable_srh": True},
                 "solve": {"terminal": "anode", "start": -0.5, "stop": 0.7, "steps": 25}},
    "gan_hemt": {"device": {"type": "gan_hemt", "al_fraction": 0.25, "t_bar_nm": 22.0, "L_g_um": 1.0},
                 "physics": {}, "solve": {"terminal": "gate", "start": -6.0, "stop": 1.0, "steps": 29,
                                          "fixed_biases": {"drain": 0.1}}},
    "gan_hemt_pgate": {"device": {"type": "gan_hemt_pgate", "al_fraction": 0.16, "t_bar_nm": 14.0, "t_pgan_nm": 80.0,
                                  "Na_pgan": 1.5e19, "L_g_um": 1.2},
                       "physics": {}, "solve": {"terminal": "gate", "start": -2.0, "stop": 4.0, "steps": 25,
                                                "fixed_biases": {"drain": 0.1}}},
}
_TEMPLATES["gan_hemt_dmode"] = _TEMPLATES["gan_hemt"]


def _toml_value(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, dict):
        return "{ " + ", ".join(f"{k} = {_toml_value(x)}" for k, x in v.items()) + " }"
    if isinstance(v, list):
        return "[" + ", ".join(_toml_value(x) for x in v) + "]"
    return json.dumps(str(v))


def deck_from_template(device: str, params: dict[str, float], name: str) -> tuple[str, list[str]]:
    tpl = _TEMPLATES[device]
    dev = dict(tpl["device"])
    assumptions = [k for k in dev if k != "type" and k not in params]
    for k, v in params.items():
        dev[k] = v
    lines = ["[project]", f"name = {_toml_value(name)}", "", "[device]"]
    lines += [f"{k} = {_toml_value(v)}" for k, v in dev.items()]
    if tpl["physics"]:
        lines += ["", "[physics]"] + [f"{k} = {_toml_value(v)}" for k, v in tpl["physics"].items()]
    lines += ["", "[solve]"] + [f"{k} = {_toml_value(v)}" for k, v in tpl["solve"].items()]
    return "\n".join(lines) + "\n", assumptions


def deck_from_llm(backend: Any, rec: dict[str, Any], cls: dict[str, Any], text: str) -> dict[str, Any] | None:
    system = ("You convert an open-access semiconductor paper into an SimTCAD TOML deck. "
              f"Supported device types: {', '.join(SUPPORTED_DEVICES)}. "
              "Return JSON {\"replicable\": bool, \"reason\": str, \"device_type\": str, \"deck_toml\": str, "
              "\"reported_metrics\": {metric_name: number}, \"assumptions\": [str]}. "
              "Metric names: vth_cc_V, ss_mV_dec, vth_1mA_mm_V, gm_max_mS_mm, id_max_A_mm, ideality_factor, ion_ioff_ratio. "
              "If the paper lacks structure data or the device is unsupported, set replicable=false with a reason.")
    user = f"Title: {rec.get('title', '')}\nDetected device: {cls.get('device_type')}\nText:\n{text[:12000]}"
    try:
        out = backend.complete_json(system, user)
    except Exception as exc:
        return {"error": f"LLM extraction failed: {exc}"}
    return out if isinstance(out, dict) else {"error": "LLM returned non-object"}


def validate_deck(deck_toml: str) -> tuple[bool, str]:
    try:
        cfg = tomllib.loads(deck_toml)
    except Exception as exc:
        return False, f"invalid TOML: {exc}"
    dev = str((cfg.get("device") or {}).get("type", ""))
    if dev not in SUPPORTED_DEVICES:
        return False, f"unsupported device type in deck: {dev!r}"
    return True, dev


def run_deck(deck_path: Path, out_dir: Path, timeout_s: float) -> dict[str, Any]:
    env = dict(os.environ)
    env.setdefault("OMP_NUM_THREADS", "2")
    src_root = str(Path(__file__).resolve().parents[2])
    env["PYTHONPATH"] = src_root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    cmd = [sys.executable, "-m", "simtcad.cli", "run", str(deck_path), "-o", str(out_dir)]
    t0 = time.monotonic()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, env=env, check=False)
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": f"timeout after {timeout_s:g} s", "elapsed_s": time.monotonic() - t0}
    elapsed = time.monotonic() - t0
    if proc.returncode != 0:
        return {"ok": False, "error": (proc.stderr or proc.stdout)[-800:], "elapsed_s": elapsed}
    manifests = sorted(out_dir.glob("*/manifest.json"), key=lambda p: p.stat().st_mtime)
    if not manifests:
        return {"ok": False, "error": "no manifest produced", "elapsed_s": elapsed}
    man = json.loads(manifests[-1].read_text(encoding="utf-8"))
    node = (man.get("nodes") or [{}])[0]
    return {"ok": True, "metrics": node.get("metrics", {}), "converged": node.get("converged"),
            "manifest": str(manifests[-1]), "elapsed_s": elapsed}


def compare(reported: dict[str, float], simulated: dict[str, Any], rel_tol: float = 0.2) -> list[dict[str, Any]]:
    import math
    rows = []
    for k, ref in reported.items():
        sim = simulated.get(k)
        if sim is None and k == "vth_cc_V":
            sim = simulated.get("vth_extrap_V")
        if sim is None:
            rows.append({"metric": k, "reported": ref, "simulated": None, "rel_error": None, "pass": None})
            continue
        try:
            ref_f, sim_f = float(ref), float(sim)
        except (TypeError, ValueError):
            continue
        if k.startswith("vth"):
            err = abs(sim_f - ref_f) / max(abs(ref_f), 0.1)
        elif k == "ion_ioff_ratio":
            lr, ls = math.log10(max(ref_f, 1e-300)), math.log10(max(sim_f, 1e-300))
            err = abs(ls - lr) / max(abs(lr), 1.0)
        else:
            err = abs(sim_f - ref_f) / max(abs(ref_f), 1e-300)
        rows.append({"metric": k, "reported": ref_f, "simulated": sim_f, "rel_error": err, "pass": err <= rel_tol})
    return rows


def replicate_paper(rec: dict[str, Any], work_dir: Path, backend: Any = None, timeout_s: float = 180.0,
                    rel_tol: float = 0.2, theme_hints: dict[str, str] | None = None,
                    fetch_fulltext: bool = True) -> dict[str, Any]:
    theme_hints = theme_hints or {}
    hint = next((theme_hints[t] for t in rec.get("themes", []) if theme_hints.get(t)), "")
    result: dict[str, Any] = {"id": rec.get("id"), "title": rec.get("title"), "url": rec.get("url"),
                              "themes": rec.get("themes", []), "status": "", "reason": "", "deck": "",
                              "comparisons": [], "assumptions": [], "deck_source": ""}
    if not is_open_access(rec):
        result.update(status="not_replicable", reason="not open access (paywalled; not downloaded)")
        return result
    text = f"{rec.get('title', '')}. {rec.get('abstract', '')}"
    if fetch_fulltext:
        full = fetch_oa_text(rec)
        if len(full) > len(text):
            text = text + " " + full
            result["fulltext"] = "oa_html"
    cls = classify(rec, hint, text)
    # The device type comes from title+abstract only; OA full text often mentions other devices in the
    # introduction/references. Full text is used only to fill in missing structure parameters and numbers.
    base = f"{rec.get('title', '')}. {rec.get('abstract', '')}"
    dev, supported = detect_device(base, hint)
    if dev != cls["device_type"]:
        params = dict(extract_structure_params(text, dev)) if dev else {}
        metrics = dict(extract_reported_metrics(text, dev)) if dev else {}
        cls = classify(rec, hint, base)
        cls["params"] = {**params, **cls["params"]}
        cls["reported"] = {**metrics, **cls["reported"]}
        reasons = [x for x in cls["reasons"] if not x.startswith(("no structure", "no comparable"))]
        if supported and not cls["params"]:
            reasons.append("no structure/doping parameters found in available text")
        if supported and not cls["reported"]:
            reasons.append("no comparable reported numbers (Vth, SS, BV, ideality, gm, Ion/Ioff) found")
        cls["reasons"] = reasons
        cls["replicable"] = not reasons
    result.update(device_type=cls["device_type"], reported=cls["reported"], params=cls["params"])
    deck_toml = ""
    name = "lit_" + re.sub(r"[^A-Za-z0-9]+", "_", str(rec.get("id") or "paper"))[:60]
    if backend is not None:
        llm = deck_from_llm(backend, rec, cls, text)
        if llm and llm.get("error"):
            result["llm_error"] = llm["error"]
        elif llm and not llm.get("replicable", True):
            result.update(status="not_replicable", reason=f"AI: {llm.get('reason', 'not replicable')}")
            return result
        elif llm and llm.get("deck_toml"):
            ok, info = validate_deck(str(llm["deck_toml"]))
            if ok:
                deck_toml = str(llm["deck_toml"])
                result["deck_source"] = "llm"
                result["assumptions"] = list(llm.get("assumptions") or [])
                if isinstance(llm.get("reported_metrics"), dict) and llm["reported_metrics"]:
                    merged = dict(cls["reported"])
                    merged.update({k: v for k, v in llm["reported_metrics"].items() if isinstance(v, (int, float))})
                    result["reported"] = merged
                cls["device_type"] = info
            else:
                result["llm_error"] = info
    if not deck_toml:
        if not cls["replicable"]:
            result.update(status="not_replicable", reason="; ".join(cls["reasons"]))
            return result
        deck_toml, assumptions = deck_from_template(cls["device_type"], cls["params"], name)
        result["deck_source"] = "template"
        result["assumptions"] = assumptions
    if not result.get("reported"):
        result.update(status="not_replicable", reason="no comparable reported numbers found")
        return result
    work_dir.mkdir(parents=True, exist_ok=True)
    deck_path = work_dir / f"{name}.toml"
    deck_path.write_text(deck_toml, encoding="utf-8")
    result["deck"] = str(deck_path)
    run = run_deck(deck_path, work_dir / "run", timeout_s)
    result["elapsed_s"] = run.get("elapsed_s")
    if not run["ok"]:
        result.update(status="error", reason=run["error"])
        return result
    result["simulated"] = run["metrics"]
    result["manifest"] = run["manifest"]
    comps = compare(result["reported"], run["metrics"], rel_tol)
    result["comparisons"] = comps
    judged = [c for c in comps if c["pass"] is not None]
    if not judged:
        result.update(status="inconclusive", reason="reported metrics have no matching SimTCAD output")
    elif all(c["pass"] for c in judged):
        result["status"] = "pass"
    else:
        result["status"] = "fail"
    return result


def select_candidates(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Open-access papers, deterministic order (theme, newest first, id)."""
    oa = [r for r in records if is_open_access(r)]
    return sorted(oa, key=lambda r: ((r.get("themes") or [""])[0], _rev(r.get("published", "")), str(r.get("id"))))


def _rev(s: str) -> str:
    return "".join(chr(0x10FF - ord(c)) for c in s)


def run_replication(records: list[dict[str, Any]], week: str, backend: Any = None, max_replications: int = 0,
                    time_budget_s: float | None = None, cost_budget_usd: float | None = None,
                    llm_cost_per_call_usd: float = 0.02, timeout_s: float = 180.0, rel_tol: float = 0.2,
                    theme_hints: dict[str, str] | None = None, fetch_fulltext: bool = True,
                    log: Any = None) -> dict[str, Any]:
    """Classify papers; attempt replication for OA candidates up to the user's cap/budgets.

    "attempted" counts papers for which a deck was built and a simulation was started.

    max_replications = 0 means unlimited. Budgets None mean no limit.
    """
    out_root = paths.reports_dir() / week / "replication"
    results: list[dict[str, Any]] = []
    classified_only: list[dict[str, Any]] = []
    for r in records:
        if not is_open_access(r):
            classified_only.append({"id": r.get("id"), "title": r.get("title"), "url": r.get("url"),
                                    "themes": r.get("themes", []), "status": "not_replicable",
                                    "reason": "not open access (paywalled; not downloaded)", "comparisons": []})
    candidates = select_candidates(records)
    t0 = time.monotonic()
    calls0 = getattr(backend, "calls", 0) if backend is not None else 0
    attempted = 0
    skipped: list[dict[str, Any]] = []
    stop_reason = ""
    for i, rec in enumerate(candidates):
        if max_replications and attempted >= max_replications:
            stop_reason = f"user cap max_replications={max_replications} reached"
        elif time_budget_s is not None and (time.monotonic() - t0) >= time_budget_s:
            stop_reason = "time budget " + format(time_budget_s, "g") + " s exhausted"
        elif cost_budget_usd is not None and backend is not None and \
                (getattr(backend, "calls", 0) - calls0) * llm_cost_per_call_usd >= cost_budget_usd:
            stop_reason = "cost budget " + format(cost_budget_usd, "g") + " USD exhausted"
        if stop_reason:
            skipped = [{"id": c.get("id"), "title": c.get("title"), "reason": stop_reason} for c in candidates[i:]]
            break
        res = replicate_paper(rec, out_root / f"p{i:03d}", backend, timeout_s, rel_tol, theme_hints, fetch_fulltext)
        if res.get("deck"):
            attempted += 1
        results.append(res)
        if log:
            log(f"replicate {attempted}: {res['status']} {str(rec.get('title'))[:70]}")
    calls = (getattr(backend, "calls", 0) - calls0) if backend is not None else 0
    all_results = results + classified_only
    counts: dict[str, int] = {}
    for r in all_results:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    return {
        "attempted": attempted,
        "processed_oa": len(results),
        "candidates_oa": len(candidates),
        "not_oa": len(classified_only),
        "skipped": skipped,
        "stop_reason": stop_reason,
        "max_replications": max_replications,
        "time_budget_s": time_budget_s,
        "cost_budget_usd": cost_budget_usd,
        "llm_calls": calls,
        "estimated_llm_cost_usd": round(calls * llm_cost_per_call_usd, 4),
        "elapsed_s": round(time.monotonic() - t0, 2),
        "counts": counts,
        "results": all_results,
        "backend": getattr(backend, "provider", "none") if backend is not None else "none",
    }
