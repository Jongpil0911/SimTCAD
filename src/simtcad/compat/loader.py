"""Clean-room direct loader and runner for existing TCAD command decks and native decks.

Enables Octave-style direct execution: pass any .toml, .otd, .otp, or existing
TCAD .cmd deck (device or process) directly to ``simtcad run`` or the REPL
without manual conversion.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import re
from typing import Any, Mapping

from simtcad.compat.deckbuild import atlas_to_toml, detect_in_deck_kind, parse_atlas_deck, run_athena_deck
from simtcad.compat.exporters import export_csv, export_iv_plt_from_csv, export_vtk
from simtcad.compat.structure_loader import LoadedStructure, load_sde_structure
from simtcad.fab.deck import run_process_deck, run_process_subset_deck
from simtcad.triage import capabilities as cap
from simtcad.triage.convert import Converted, convert
from simtcad.triage.decide import decide
from simtcad.triage.deck_device import Features, parse_device_deck, structure_info
from simtcad.triage.deck_project import Run, substitute


@dataclass
class LoadedDeck:
    """Normalized representation of any supported TCAD deck."""

    kind: str  # toml | otd | otp | external_device | external_process
    source_path: Path
    raw_text: str
    toml_text: str | None = None
    params: dict[str, str] = field(default_factory=dict)
    structure_files: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    device_type: str = ""
    sweep_terminal: str = ""
    current_electrode: str = ""
    converted: Converted | None = None
    features: Features | None = None
    loaded_structure: LoadedStructure | None = None


_PROCESS_CMD_RE = re.compile(r"(?mi)^\s*(?:line|region|init|deposit|implant|diffuse|etch|struct)\b")
_DEVICE_BLOCK_RE = re.compile(r"(?mi)^\s*(?:Electrode|Physics|Solve|File)\s*(?:\([^)]*\))?\s*\{")
_STRUCTURE_CMD_RE = re.compile(r"(?i)\(sdegeo:|\(sdedr:")


def detect_deck_kind(path: str | Path, text: str | None = None) -> str:
    """Classify a deck file as toml, otd, otp, external_device, external_process, or structure."""
    p = Path(path)
    suf = p.suffix.lower()
    if suf == ".toml":
        return "toml"
    if suf == ".otd":
        return "otd"
    if suf == ".otp":
        return "otp"
    if suf == ".ots":
        return "structure"
    if suf == ".in":
        body = text if text is not None else p.read_text(encoding="utf-8", errors="replace")
        return detect_in_deck_kind(body)
    body = text if text is not None else p.read_text(encoding="utf-8", errors="replace")
    name_low = p.name.lower()
    if name_low.endswith("_dvs.cmd") or (_STRUCTURE_CMD_RE.search(body) and not _DEVICE_BLOCK_RE.search(body)):
        return "structure"
    if name_low.endswith("_fps.cmd") or (_PROCESS_CMD_RE.search(body) and not _DEVICE_BLOCK_RE.search(body)):
        return "external_process"
    if suf == ".cmd" or _DEVICE_BLOCK_RE.search(body):
        return "external_device"
    raise ValueError(f"Unsupported deck extension or format: {p.name!r}")


def discover_default_params(deck_path: str | Path) -> dict[str, str]:
    """Extract default @param@ values from a sibling gtree.dat if present."""
    p = Path(deck_path)
    gtree = p.parent / "gtree.dat"
    if not gtree.is_file():
        return {}
    defaults: dict[str, str] = {}
    text = gtree.read_text(encoding="utf-8", errors="replace")
    in_flow = False
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if line.startswith("# --- simulation flow"):
            in_flow = True
            continue
        if line.startswith("# ---") and in_flow:
            break
        if not in_flow or not line or line.startswith("#"):
            continue
        # Format: <tool> <param_name> "<default>" {<values...>}
        m = re.match(r'^\S+\s+(\w+)\s+"([^"]*)"\s+\{([^}]*)\}', line)
        if not m:
            continue
        pname, default_val, vals_str = m.group(1), m.group(2).strip(), m.group(3).strip()
        if default_val:
            defaults.setdefault(pname, default_val)
        elif vals_str:
            first = vals_str.split()[0]
            defaults.setdefault(pname, first)
    return defaults


def discover_structure_files(deck_path: str | Path) -> list[str]:
    """Locate sibling structure command files (e.g. *_dvs.cmd) in the same directory."""
    p = Path(deck_path)
    out: list[str] = []
    for cand in sorted(p.parent.glob("*.cmd")):
        if cand.resolve() == p.resolve():
            continue
        low = cand.name.lower()
        if low.endswith("_dvs.cmd") or low.startswith("structure"):
            out.append(str(cand))
    return out


def load_deck(
    path: str | Path,
    params: Mapping[str, Any] | None = None,
) -> LoadedDeck:
    """Load any supported deck (.toml, .otd, .otp, or existing TCAD .cmd) cleanly."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Deck file not found: {p}")
    raw = p.read_text(encoding="utf-8", errors="replace")
    kind = detect_deck_kind(p, raw)
    if kind == "structure":
        defaults = discover_default_params(p)
        merged_p: dict[str, str] = {**defaults}
        if params:
            for k, v in params.items():
                merged_p[str(k)] = str(v)
        if p.suffix.lower() == ".ots":
            return LoadedDeck(kind="structure", source_path=p, raw_text=raw, params=merged_p, device_type="structure")
        ls = load_sde_structure(raw, name=p.stem, params=merged_p)
        return LoadedDeck(
            kind="structure",
            source_path=p,
            raw_text=raw,
            params=merged_p,
            notes=list(ls.notes),
            device_type="structure",
            loaded_structure=ls,
        )

    defaults = discover_default_params(p) if kind in ("external_device", "external_process") else {}
    merged_params: dict[str, str] = {**defaults}
    if params:
        for k, v in params.items():
            merged_params[str(k)] = str(v)

    if kind == "toml":
        return LoadedDeck(kind="toml", source_path=p, raw_text=raw, toml_text=raw, params=merged_params)
    if kind == "otd":
        return LoadedDeck(kind="otd", source_path=p, raw_text=raw, params=merged_params)
    if kind in ("otp", "external_process", "athena_in"):
        return LoadedDeck(kind=kind, source_path=p, raw_text=raw, params=merged_params, device_type="process")
    if kind == "atlas_in":
        adeck = parse_atlas_deck(raw, params=merged_params)
        toml_str, meta = atlas_to_toml(adeck, name=p.stem)
        return LoadedDeck(
            kind="atlas_in",
            source_path=p,
            raw_text=raw,
            toml_text=toml_str,
            params=merged_params,
            notes=list(meta["notes"]),
            device_type=str(meta["device_type"]),
            sweep_terminal=str(meta["sweep_terminal"]),
            current_electrode=str(meta["current_electrode"]),
        )

    # external_device (.cmd)
    node_num = int(merged_params["node"]) if "node" in merged_params and merged_params["node"].isdigit() else 0
    substituted, unresolved = substitute(raw, merged_params, node=node_num)
    if unresolved:
        raise ValueError(
            f"Unresolved workbench parameters in {p.name}: {unresolved}. "
            f"Pass them via --param NAME=VALUE (or params={{{{...}}}})."
        )
    struct_files = discover_structure_files(p)
    features = parse_device_deck(substituted)
    if struct_files:
        sinfo = structure_info(struct_files)
        features.structure = sinfo
        features.dimension = max(features.dimension, int(sinfo.get("dimension", 2)))
        for mat in sinfo.get("materials", []):
            if mat not in features.materials:
                features.materials.append(mat)

    run_obj = Run(
        project=p.parent.name,
        project_dir=str(p.parent),
        node=node_num,
        tool="device",
        label=p.stem,
        deck_path=str(p),
        deck_text=substituted,
        params=merged_params,
        unresolved=unresolved,
        structure_files=struct_files,
    )
    decision, parsed_f = decide(run_obj)
    if parsed_f is not None:
        features = parsed_f
    conv = convert(run_obj, features, decision.device_type, cap.gan_available())
    return LoadedDeck(
        kind="external_device",
        source_path=p,
        raw_text=raw,
        toml_text=conv.toml_text,
        params=merged_params,
        structure_files=struct_files,
        notes=list(conv.notes),
        device_type=conv.device_type,
        sweep_terminal=conv.sweep_terminal,
        current_electrode=conv.current_electrode,
        converted=conv,
        features=features,
    )


def run_compatible_deck(
    path: str | Path,
    output_root: str | Path = "results",
    params: Mapping[str, Any] | None = None,
    export_plt_flag: bool = False,
    export_vtk_flag: bool = False,
) -> Any:
    """Execute any supported deck directly (.toml, .otd, .otp, or existing TCAD .cmd)."""
    from simtcad.flow.runner import FlowNodeResult, FlowRunResult, FlowRunner

    loaded = load_deck(path, params=params)
    out_root = Path(output_root)
    out_root.mkdir(parents=True, exist_ok=True)

    if loaded.kind == "structure":
        proj_name = f"{loaded.source_path.parent.name}_{loaded.source_path.stem}"
        out_dir = out_root / proj_name
        out_dir.mkdir(parents=True, exist_ok=True)
        ls = loaded.loaded_structure
        metrics: dict[str, float] = {}
        script_path = ""
        if ls is not None:
            sp = out_dir / "structure_script.py"
            sp.write_text(ls.script, encoding="utf-8")
            script_path = str(sp)
            metrics = {"nx": float(ls.mesh.nx), "ny": float(ls.mesh.ny), "n_contacts": float(len(ls.mesh.contacts))}
            if export_vtk_flag:
                export_vtk(out_dir / "structure_mesh.vtu", {"x": ls.mesh.x, "y": ls.mesh.y, "net_doping": ls.mesh.Nd - ls.mesh.Na})
        manifest = {
            "project": proj_name,
            "source_deck": str(loaded.source_path),
            "deck_kind": "structure",
            "script_path": script_path,
            "metrics": metrics,
            "compat_notes": loaded.notes,
        }
        mpath = out_dir / "manifest.json"
        mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        node_res = FlowNodeResult(
            node_id="node_000",
            params=dict(loaded.params),
            device_type="structure",
            bias_terminal="",
            bias_values=[],
            currents={},
            metrics=metrics,
            converged=True,
            elapsed_s=0.0,
            csv_path=script_path,
            fields_path="",
        )
        return FlowRunResult(project_name=proj_name, deck_path=str(loaded.source_path), output_dir=str(out_dir), nodes=[node_res], manifest_path=str(mpath))

    if loaded.kind in ("otp", "external_process", "athena_in"):
        proj_name = f"{loaded.source_path.parent.name}_{loaded.source_path.stem}"
        out_dir = out_root / proj_name
        out_dir.mkdir(parents=True, exist_ok=True)
        if loaded.kind == "otp":
            proc_out = run_process_deck(loaded.raw_text, params=dict(loaded.params))
        elif loaded.kind == "athena_in":
            proc_out = run_athena_deck(loaded.raw_text, params=dict(loaded.params))
        else:
            proc_out = run_process_subset_deck(loaded.raw_text)
        csv_path = out_dir / "node_000_process.csv"
        if proc_out.state_1d is not None:
            cols: dict[str, Any] = {"depth_um": proc_out.state_1d.z_um}
            for sp, arr in proc_out.state_1d.species_cm3.items():
                cols[f"conc_{sp}_cm3"] = arr
            cols["net_doping_cm3"] = proc_out.state_1d.doping_cm3
            export_csv(csv_path, cols)
        else:
            export_csv(csv_path, {"depth_um": [0.0]})
        deck_copy = out_dir / f"input_deck{loaded.source_path.suffix.lower()}"
        deck_copy.write_text(loaded.raw_text, encoding="utf-8")
        metrics = dict(proc_out.extracted)
        metrics["dimension"] = proc_out.dimension
        depth_vals = proc_out.state_1d.z_um.tolist() if proc_out.state_1d is not None else [0.0]
        net_vals = proc_out.state_1d.doping_cm3.tolist() if proc_out.state_1d is not None else [0.0]
        node_res = FlowNodeResult(
            node_id="node_000",
            params=dict(loaded.params),
            device_type="process",
            bias_terminal="depth_um",
            bias_values=depth_vals,
            currents={"net_doping_cm3": net_vals},
            metrics={k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))},
            converged=True,
            elapsed_s=0.0,
            csv_path=str(csv_path),
            fields_path="",
        )
        manifest = {
            "project": proj_name,
            "source_deck": str(loaded.source_path),
            "deck_kind": loaded.kind,
            "input_deck": str(deck_copy),
            "nodes": [
                {
                    "node_id": node_res.node_id,
                    "params": node_res.params,
                    "converged": node_res.converged,
                    "metrics": node_res.metrics,
                    "csv_path": node_res.csv_path,
                }
            ],
        }
        manifest_path = out_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
        return FlowRunResult(project_name=proj_name, deck_path=str(loaded.source_path), output_dir=str(out_dir), nodes=[node_res], manifest_path=str(manifest_path))

    runner = FlowRunner(output_root=out_root)
    if loaded.kind == "toml":
        res = runner.run_toml(loaded.source_path, extra_params=dict(loaded.params) if loaded.params else None)
    elif loaded.kind == "otd":
        res = runner.run_native(loaded.source_path, params=dict(loaded.params) if loaded.params else None)
    elif loaded.kind in ("external_device", "atlas_in"):
        assert loaded.toml_text is not None
        proj_dir = out_root / f"{loaded.source_path.parent.name}_{loaded.source_path.stem}"
        proj_dir.mkdir(parents=True, exist_ok=True)
        conv_toml = proj_dir / "converted_deck.toml"
        conv_toml.write_text(loaded.toml_text, encoding="utf-8")
        res = runner.run_toml(conv_toml)
        # Preserve original .cmd and compatibility metadata in manifest
        out_dir = Path(res.output_dir)
        orig_copy = out_dir / "input_deck.cmd"
        orig_copy.write_text(loaded.raw_text, encoding="utf-8")
        mpath = Path(res.manifest_path)
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
        manifest["source_deck"] = str(loaded.source_path)
        manifest["deck_kind"] = loaded.kind
        manifest["input_deck"] = str(orig_copy)
        manifest["converted_toml"] = str(conv_toml)
        manifest["compat_notes"] = loaded.notes
        manifest["resolved_params"] = loaded.params
        mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    else:
        raise ValueError(f"Unsupported deck kind: {loaded.kind}")

    # Optional compatible exports (.plt curves and .vtu fields)
    if export_plt_flag or export_vtk_flag:
        fixed_b = loaded.converted.fixed_biases if loaded.converted else None
        mpath = Path(res.manifest_path)
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
        exports: dict[str, list[str]] = {"plt": [], "vtk": []}
        for node in res.nodes:
            if export_plt_flag and node.csv_path and Path(node.csv_path).is_file():
                plt_out = Path(node.csv_path).with_suffix(".plt")
                export_iv_plt_from_csv(node.csv_path, plt_out, fixed_biases=fixed_b)
                exports["plt"].append(str(plt_out))
            if export_vtk_flag and node.fields_path and Path(node.fields_path).is_file():
                vtu_out = Path(node.fields_path).with_suffix(".vtu")
                export_vtk(vtu_out, node.fields_path)
                exports["vtk"].append(str(vtu_out))
        manifest["exports"] = exports
        mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return res
