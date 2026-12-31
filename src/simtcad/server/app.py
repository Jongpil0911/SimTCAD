"""FastAPI backend for SimTCAD Web UI (REST + live WebSocket simulation progress)."""

from __future__ import annotations

import asyncio
import json
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from simtcad.constants import MaterialParams
from simtcad.device.solver2d import DeviceSolver2D, SolverConfig, rust_engine_available
from simtcad.flow.runner import FlowRunner, _build_mesh_from_spec

TRIAGE_CATEGORIES = (
    "RUN_SIMTCAD",
    "RUN_SIMTCAD_WITH_CAVEAT",
    "UNSUPPORTED",
    "HAVE_RESULT",
    "STRUCTURE_ONLY",
)


class DeckSaveRequest(BaseModel):
    content: str


class RunStartRequest(BaseModel):
    deck_name: str | None = None
    deck_content: str | None = None
    deck_ext: str = ".toml"
    engine: str = "rust"
    project_name: str | None = None


class TriageUploadRequest(BaseModel):
    summary: dict[str, Any] | None = None
    runs: list[dict[str, Any]] | None = None


def _safe_filename(name: str) -> str:
    clean = Path(name).name
    if clean != name or not clean or clean.startswith("."):
        raise HTTPException(status_code=400, detail="잘못된 파일 이름입니다.")
    return clean


def _extract_band_diagram(fields: dict[str, Any], mat: MaterialParams | None = None) -> dict[str, Any]:
    """Compute 1D mid-y band diagram (Ec, Ev, Ei) from 2D psi [V] field."""
    mat = mat or MaterialParams()
    x = np.asarray(fields["x"], dtype=np.float64)
    psi = np.asarray(fields["psi"], dtype=np.float64)
    iy = psi.shape[0] // 2
    psi_1d = psi[iy, :]
    ei = -psi_1d
    ec = ei + 0.5 * mat.Eg
    ev = ei - 0.5 * mat.Eg
    return {
        "x_um": (x * 1e4).tolist(),
        "Ec_eV": ec.tolist(),
        "Ev_eV": ev.tolist(),
        "Ei_eV": ei.tolist(),
        "slice_iy": int(iy),
    }


def _demo_triage_payload() -> dict[str, Any]:
    """Fallback placeholder matching simtcad triage_summary.json / triage_runs.json format."""
    runs = [
        {
            "run_id": "n101_si_diode",
            "tool": "device",
            "category": "RUN_SIMTCAD",
            "reason": "2D 정상상태 Si drift-diffusion (SimTCAD 직접 실행 가능)",
            "required_licenses": [],
            "deck": "pn_diode_2d.otd",
        },
        {
            "run_id": "n102_si_mosfet",
            "tool": "device",
            "category": "RUN_SIMTCAD",
            "reason": "2D Si MOSFET Id-Vg / Id-Vd 스윕 (SimTCAD 직접 실행 가능)",
            "required_licenses": [],
            "deck": "mosfet_2d.otd",
        },
        {
            "run_id": "n103_mosfet_mob_approx",
            "tool": "device",
            "category": "RUN_SIMTCAD_WITH_CAVEAT",
            "reason": "Lombardi 표면 이동도 대신 Caughey-Thomas + Canali 근사 적용",
            "required_licenses": [],
            "deck": "mosfet_2d.toml",
        },
        {
            "run_id": "n104_prev_iv",
            "tool": "device",
            "category": "HAVE_RESULT",
            "reason": "기존 .plt 결과가 이미 존재함",
            "required_licenses": [],
            "deck": "prev_diode.cmd",
        },
        {
            "run_id": "n105_structure",
            "tool": "structure",
            "category": "STRUCTURE_ONLY",
            "reason": "구조/메시 생성 단계 (structure editor)",
            "required_licenses": [],
            "deck": "struct_dvs.cmd",
        },
        {
            "run_id": "n106_gan_breakdown",
            "tool": "device",
            "category": "UNSUPPORTED",
            "reason": "충돌 이온화(항복전압) 및 과도해석 미구현",
            "required_licenses": ["hetero", "avalanche"],
            "deck": "gan_bv_des.cmd",
        },
    ]
    counts = {cat: sum(1 for r in runs if r["category"] == cat) for cat in TRIAGE_CATEGORIES}
    return {
        "source": "placeholder",
        "summary": {
            "total_runs": len(runs),
            "counts": counts,
            "categories": list(TRIAGE_CATEGORIES),
        },
        "runs": runs,
    }


def create_app(
    decks_dir: str | Path = "decks",
    results_dir: str | Path = "results",
    triage_dir: str | Path | None = None,
    web_dist_dir: str | Path | None = None,
) -> FastAPI:
    decks_path = Path(decks_dir).resolve()
    results_path = Path(results_dir).resolve()
    results_path.mkdir(parents=True, exist_ok=True)
    triage_path = Path(triage_dir).resolve() if triage_dir else None

    if web_dist_dir is None:
        cand = Path(__file__).resolve().parents[3] / "web" / "dist"
        web_dist_path = cand if cand.exists() else None
    else:
        p = Path(web_dist_dir).resolve()
        web_dist_path = p if p.exists() else None

    app = FastAPI(title="SimTCAD Server", version="0.1.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # In-memory state for active/recent runs and custom loaded triage JSON
    run_events: dict[str, list[dict[str, Any]]] = {}
    run_queues: dict[str, list[asyncio.Queue]] = {}
    run_status: dict[str, dict[str, Any]] = {}
    custom_triage: dict[str, Any] = {}
    loop_holder: dict[str, asyncio.AbstractEventLoop | None] = {"loop": None}

    @app.on_event("startup")
    async def _on_startup() -> None:
        loop_holder["loop"] = asyncio.get_running_loop()

    def _emit(run_id: str, event: dict[str, Any]) -> None:
        run_events.setdefault(run_id, []).append(event)
        loop = loop_holder.get("loop")
        queues = run_queues.get(run_id, [])
        if loop and queues:
            for q in list(queues):
                loop.call_soon_threadsafe(q.put_nowait, event)

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        threads = 1
        rs_ok = rust_engine_available()
        if rs_ok:
            from simtcad import _core
            threads = int(_core.num_threads())
        return {
            "status": "ok",
            "version": "0.1.0",
            "rust_available": rs_ok,
            "rust_threads": threads,
            "decks_dir": str(decks_path),
            "results_dir": str(results_path),
        }

    @app.get("/api/decks")
    def list_decks() -> dict[str, Any]:
        items = []
        if decks_path.exists():
            for p in sorted(decks_path.iterdir()):
                if p.is_file() and p.suffix.lower() in (".toml", ".otd", ".ots"):
                    items.append({"name": p.name, "ext": p.suffix.lower(), "size": p.stat().st_size})
        return {"decks": items}

    @app.get("/api/decks/{name}")
    def get_deck(name: str) -> dict[str, Any]:
        fname = _safe_filename(name)
        p = decks_path / fname
        if not p.exists() or not p.is_file():
            raise HTTPException(status_code=404, detail=f"덱을 찾을 수 없습니다: {fname}")
        return {"name": fname, "ext": p.suffix.lower(), "content": p.read_text(encoding="utf-8")}

    @app.put("/api/decks/{name}")
    def save_deck(name: str, req: DeckSaveRequest) -> dict[str, Any]:
        fname = _safe_filename(name)
        if Path(fname).suffix.lower() not in (".toml", ".otd", ".ots"):
            raise HTTPException(status_code=400, detail=".toml, .otd, .ots 파일만 저장할 수 있습니다.")
        decks_path.mkdir(parents=True, exist_ok=True)
        p = decks_path / fname
        p.write_text(req.content, encoding="utf-8")
        return {"saved": fname, "size": len(req.content)}

    def _run_job(run_id: str, req: RunStartRequest) -> None:
        t0 = time.perf_counter()
        engine = req.engine if req.engine in ("python", "rust") else "python"
        if engine == "rust" and not rust_engine_available():
            engine = "python"

        try:
            _emit(run_id, {"type": "log", "message": f"시뮬레이션 시작 (엔진: {engine})", "elapsed_s": 0.0})

            if req.deck_content is not None:
                ext = req.deck_ext if req.deck_ext.startswith(".") else f".{req.deck_ext}"
                tmp_dir = Path(tempfile.mkdtemp(prefix="simtcad_ui_"))
                stem = req.project_name or (Path(req.deck_name).stem if req.deck_name else f"run_{run_id[:8]}")
                deck_file = tmp_dir / f"{stem}{ext}"
                deck_file.write_text(req.deck_content, encoding="utf-8")
            elif req.deck_name:
                deck_file = decks_path / _safe_filename(req.deck_name)
                if not deck_file.exists():
                    raise FileNotFoundError(f"덱 파일 없음: {req.deck_name}")
            else:
                raise ValueError("deck_name 또는 deck_content가 필요합니다.")

            # Run via FlowRunner, injecting selected engine into SolverConfig via monkeypatch-free hook
            runner = FlowRunner(output_root=results_path)
            _emit(run_id, {"type": "progress", "step": 1, "total": 3, "message": f"덱 파싱 중: {deck_file.name}", "elapsed_s": round(time.perf_counter() - t0, 3)})

            # If TOML, inject engine into [solve] cleanly via temp copy
            run_target = deck_file
            if deck_file.suffix.lower() == ".toml":
                try:
                    import tomllib
                except ModuleNotFoundError:  # Python 3.10
                    import tomli as tomllib
                raw_txt = deck_file.read_text(encoding="utf-8")
                cfg = tomllib.loads(raw_txt)
                proj_name = req.project_name or f"{cfg.get('project', {}).get('name', deck_file.stem)}_{run_id[:6]}"
                device_cfg = dict(cfg.get("device", {}))
                device_type = str(device_cfg.pop("type", "pn_diode"))
                physics_cfg = dict(cfg.get("physics", {}))
                solve_cfg = dict(cfg.get("solve", {}))

                mesh = _build_mesh_from_spec(device_type, device_cfg)
                mat = MaterialParams(
                    T=float(physics_cfg.get("temperature_K", 300.0)),
                    tau_n=float(physics_cfg.get("tau_n", 1e-7)),
                    tau_p=float(physics_cfg.get("tau_p", 1e-7)),
                )
                scfg = SolverConfig(
                    mobility_model=str(physics_cfg.get("mobility_model", "caughey_thomas")),
                    enable_srh=bool(physics_cfg.get("enable_srh", True)),
                    enable_auger=bool(physics_cfg.get("enable_auger", False)),
                    engine=engine,
                )
                solver = DeviceSolver2D(mesh, mat, scfg)
                terminal = str(solve_cfg.get("terminal", "anode" if device_type == "pn_diode" else "gate"))
                v_start = float(solve_cfg.get("v_start", 0.0))
                v_end = float(solve_cfg.get("v_end", 0.7 if device_type == "pn_diode" else 1.5))
                n_pts = int(solve_cfg.get("n_points", 15))
                fixed = {k: float(v) for k, v in solve_cfg.get("fixed_biases", {}).items()}
                values = np.linspace(v_start, v_end, n_pts).tolist()

                _emit(run_id, {"type": "progress", "step": 0, "total": n_pts, "message": f"평형 푸아송 계산 중 ({mesh.n_nodes} 노드)", "elapsed_s": round(time.perf_counter() - t0, 3)})
                solver.solve_equilibrium()

                base_b = {name: 0.0 for name in mesh.contacts}
                base_b.update(fixed)
                results = []
                for idx, val in enumerate(values, 1):
                    b = dict(base_b)
                    b[terminal] = float(val)
                    r = solver.solve_bias(b)
                    results.append(r)
                    cur_key = "anode" if "anode" in r.currents else ("drain" if "drain" in r.currents else next(iter(r.currents)))
                    _emit(
                        run_id,
                        {
                            "type": "progress",
                            "step": idx,
                            "total": n_pts,
                            "bias": float(val),
                            "current": float(r.currents.get(cur_key, 0.0)),
                            "message": f"{terminal}={val:.3f} V → I={r.currents.get(cur_key, 0.0):.3e} A/cm (iter={r.iterations})",
                            "elapsed_s": round(time.perf_counter() - t0, 3),
                        },
                    )

                # Save standard result directory so /api/runs/{run_id} can load it seamlessly
                out_dir = results_path / proj_name
                out_dir.mkdir(parents=True, exist_ok=True)
                last = results[-1]
                fields_npz = out_dir / "node_000_fields.npz"
                np.savez_compressed(
                    fields_npz,
                    x=mesh.x, y=mesh.y,
                    psi=last.psi, n=last.n, p=last.p,
                    net_doping=mesh.net_doping,
                )
                currents_map = {
                    cname: [float(r.currents.get(cname, 0.0)) for r in results]
                    for cname in mesh.contacts
                }
                from simtcad.device.analytic import extract_diode_ideality, extract_mosfet_metrics
                metrics: dict[str, float] = {}
                if device_type == "pn_diode":
                    n_id, i0 = extract_diode_ideality(np.array(values), np.abs(currents_map.get("anode", [0.0])))
                    metrics = {"ideality": float(n_id), "I_max_A_cm": float(max(abs(v) for v in currents_map.get("anode", [0.0])))}
                elif device_type == "mosfet":
                    vd_v = float(fixed.get("drain", 0.05))
                    mm = extract_mosfet_metrics(np.array(values), np.abs(currents_map.get("drain", [0.0])), Vd=vd_v)
                    metrics = {
                        "Vth_V": float(mm.vth_extrap),
                        "SS_mV_dec": float(mm.ss_mv_dec),
                        "I_on_A_cm": float(mm.i_on),
                        "I_off_A_cm": float(mm.i_off),
                    }
                elapsed = round(time.perf_counter() - t0, 4)
                manifest = {
                    "project": proj_name,
                    "deck_path": str(deck_file),
                    "engine": engine,
                    "elapsed_s": elapsed,
                    "assembly_time_s": round(float(solver.assembly_time_s), 4),
                    "linear_solve_time_s": round(float(solver.linear_solve_time_s), 4),
                    "nodes": [
                        {
                            "node_id": "node_000",
                            "device_type": device_type,
                            "bias_terminal": terminal,
                            "bias_values": values,
                            "currents": currents_map,
                            "metrics": metrics,
                            "converged": all(r.converged for r in results),
                            "elapsed_s": elapsed,
                            "fields_path": str(fields_npz),
                            "mesh_stats": {"nx": mesh.nx, "ny": mesh.ny, "n_nodes": mesh.n_nodes},
                            "settings": {"engine": engine, "mobility_model": scfg.mobility_model},
                        }
                    ],
                }
                (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
                run_status[run_id] = {"status": "done", "project": proj_name, "elapsed_s": elapsed}
                _emit(run_id, {"type": "done", "project": proj_name, "elapsed_s": elapsed, "message": f"완료 ({elapsed:.2f}s)"})
                return

            # Fallback for .otd decks via FlowRunner
            res = runner.run_file(run_target)
            elapsed = round(time.perf_counter() - t0, 4)
            run_status[run_id] = {"status": "done", "project": res.project_name, "elapsed_s": elapsed}
            _emit(run_id, {"type": "done", "project": res.project_name, "elapsed_s": elapsed, "message": f"완료 ({elapsed:.2f}s)"})
        except Exception as exc:
            elapsed = round(time.perf_counter() - t0, 4)
            run_status[run_id] = {"status": "error", "error": str(exc), "elapsed_s": elapsed}
            _emit(run_id, {"type": "error", "message": str(exc), "elapsed_s": elapsed})

    @app.post("/api/runs")
    def start_run(req: RunStartRequest) -> dict[str, Any]:
        run_id = uuid.uuid4().hex[:12]
        run_events[run_id] = []
        run_queues[run_id] = []
        run_status[run_id] = {"status": "running", "started_at": time.time()}
        t = threading.Thread(target=_run_job, args=(run_id, req), daemon=True)
        t.start()
        return {"run_id": run_id, "status": "running"}

    @app.websocket("/ws/runs/{run_id}")
    async def ws_run_progress(websocket: WebSocket, run_id: str) -> None:
        await websocket.accept()
        q: asyncio.Queue = asyncio.Queue()
        run_queues.setdefault(run_id, []).append(q)
        try:
            # Replay buffered events
            for ev in list(run_events.get(run_id, [])):
                await websocket.send_json(ev)
                if ev.get("type") in ("done", "error"):
                    return
            while True:
                ev = await q.get()
                await websocket.send_json(ev)
                if ev.get("type") in ("done", "error"):
                    return
        except WebSocketDisconnect:
            pass
        finally:
            if run_id in run_queues and q in run_queues[run_id]:
                run_queues[run_id].remove(q)

    @app.get("/api/runs")
    def list_runs() -> dict[str, Any]:
        runs = []
        if results_path.exists():
            for mf in sorted(results_path.glob("*/manifest.json"), key=lambda p: p.stat().st_mtime, reverse=True):
                try:
                    data = json.loads(mf.read_text(encoding="utf-8"))
                    nodes = data.get("nodes", [])
                    first = nodes[0] if nodes else {}
                    runs.append({
                        "id": mf.parent.name,
                        "project": data.get("project", mf.parent.name),
                        "device_type": first.get("device_type", "unknown"),
                        "engine": data.get("engine", first.get("settings", {}).get("engine", "python")),
                        "converged": bool(first.get("converged", True)),
                        "elapsed_s": data.get("elapsed_s", first.get("elapsed_s", 0.0)),
                        "metrics": first.get("metrics", {}),
                        "mtime": mf.stat().st_mtime,
                    })
                except Exception:
                    continue
        return {"runs": runs}

    @app.get("/api/runs/{run_id}")
    def get_run(run_id: str) -> dict[str, Any]:
        clean = _safe_filename(run_id)
        mf = results_path / clean / "manifest.json"
        if not mf.exists():
            raise HTTPException(status_code=404, detail=f"결과를 찾을 수 없습니다: {clean}")
        data = json.loads(mf.read_text(encoding="utf-8"))
        nodes = data.get("nodes", [])
        first = nodes[0] if nodes else {}
        fields_payload = None
        band_payload = None
        fp_str = first.get("fields_path", "")
        fp = Path(fp_str) if fp_str else None
        if fp and not fp.exists():
            alt = mf.parent / fp.name
            fp = alt if alt.exists() else None
        if fp and fp.exists():
            npz = np.load(fp)
            fields_raw = {k: npz[k] for k in npz.files}
            band_payload = _extract_band_diagram(fields_raw)
            fields_payload = {
                "x_um": (fields_raw["x"] * 1e4).tolist(),
                "y_um": (fields_raw["y"] * 1e4).tolist(),
                "psi": fields_raw["psi"].tolist(),
                "log10_n": np.log10(np.maximum(fields_raw["n"], 1.0)).tolist(),
                "log10_p": np.log10(np.maximum(fields_raw["p"], 1.0)).tolist(),
                "net_doping": fields_raw["net_doping"].tolist() if "net_doping" in fields_raw else None,
            }
        return {
            "id": clean,
            "manifest": data,
            "node": first,
            "band_diagram": band_payload,
            "fields": fields_payload,
        }

    @app.get("/api/triage")
    def get_triage() -> dict[str, Any]:
        if custom_triage:
            return custom_triage
        if triage_path and triage_path.exists():
            s_file = triage_path / "triage_summary.json"
            r_file = triage_path / "triage_runs.json"
            if s_file.exists() or r_file.exists():
                summary = json.loads(s_file.read_text(encoding="utf-8")) if s_file.exists() else {}
                runs = json.loads(r_file.read_text(encoding="utf-8")) if r_file.exists() else []
                return {"source": str(triage_path), "summary": summary, "runs": runs}
        return _demo_triage_payload()

    @app.post("/api/triage/load")
    def load_triage(req: TriageUploadRequest) -> dict[str, Any]:
        runs = req.runs or []
        summary = req.summary or {
            "total_runs": len(runs),
            "counts": {cat: sum(1 for r in runs if r.get("category") == cat) for cat in TRIAGE_CATEGORIES},
            "categories": list(TRIAGE_CATEGORIES),
        }
        custom_triage.clear()
        custom_triage.update({"source": "uploaded", "summary": summary, "runs": runs})
        return custom_triage

    if web_dist_path and (web_dist_path / "index.html").exists():
        assets_dir = web_dist_path / "assets"
        if assets_dir.exists():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        @app.get("/")
        def serve_index() -> FileResponse:
            return FileResponse(str(web_dist_path / "index.html"))

    return app
