"""Convert classified commercial TCAD device runs into SimTCAD TOML decks.

SimTCAD builds structures from a small set of device templates (pn diode,
planar MOSFET, and - after the GaN merge - depletion-mode and p-GaN-gate
HEMTs).  The converter maps electrode roles, bias ramps and material/doping
parameters onto those templates.  Anything it cannot map raises
:class:`ConversionError`, and the pipeline escalates the run to UNSUPPORTED.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Any

from simtcad.triage.deck_device import Features, strip_comments
from simtcad.triage.deck_project import Run


class ConversionError(RuntimeError):
    pass


@dataclass
class Converted:
    device_type: str
    toml_text: str
    sweep_terminal: str
    sweep: tuple[float, float, int]
    fixed_biases: dict[str, float]
    current_electrode: str  # commercial TCAD electrode whose current is the output
    notes: list[str] = field(default_factory=list)
    geometry_known: bool = True


_ROLE_ALIASES = {
    "anode": "anode", "a": "anode", "cathode": "cathode", "c": "cathode",
    "source": "source", "s": "source", "drain": "drain", "d": "drain",
    "gate": "gate", "g": "gate", "bulk": "bulk", "b": "bulk", "substrate": "substrate",
    "sub": "substrate", "body": "bulk",
}


def role_of(name: str) -> str:
    low = name.lower()
    if low in _ROLE_ALIASES:
        return _ROLE_ALIASES[low]
    for key in ("anode", "cathode", "source", "drain", "gate", "substrate", "bulk"):
        if low.startswith(key):
            return key
    return low


def _to_float(v: Any) -> float | None:
    try:
        return float(str(v).strip())
    except (TypeError, ValueError):
        return None


def _param_lookup(params: dict[str, str], names: tuple[str, ...]) -> float | None:
    low = {k.lower(): v for k, v in params.items()}
    for n in names:
        if n.lower() in low:
            val = _to_float(low[n.lower()])
            if val is not None:
                return val
    return None


def _structure_defines(paths: list[str], params: dict[str, str], node: int | None) -> dict[str, str]:
    from simtcad.triage.deck_project import substitute

    out: dict[str, str] = {}
    for p in paths:
        try:
            text = Path(p).read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        text, _ = substitute(text, params, node)
        text = strip_comments(text, scheme=p.lower().endswith((".cmd", ".scm")) and "_dvs" in p.lower())
        for m in re.finditer(r"\(define\s+([\w-]+)\s+([-+\d.eE]+)\s*\)", text):
            out.setdefault(m.group(1).lower(), m.group(2))
        # Constant doping profiles: (sdedr:define-constant-profile "name" "Species" value)
        for m in re.finditer(
            r'\(sdedr:define-constant-profile\s+"[^"]*"\s+"([^"]+)"\s+([-+\d.eE]+)\s*\)',
            text,
            re.I,
        ):
            species = m.group(1).lower()
            val = m.group(2)
            if "boron" in species or "acceptor" in species:
                out.setdefault("na", val)
            elif "phosphorus" in species or "arsenic" in species or "donor" in species:
                out.setdefault("nd", val)
        # Rectangle extents: (sdegeo:create-rectangle (position x0 y0 z0) (position x1 y1 z1) "Material" ...)
        for m in re.finditer(
            r'\(sdegeo:create-rectangle\s+\(position\s+([-+\d.eE]+)\s+([-+\d.eE]+)(?:\s+[-+\d.eE]+)?\)\s+'
            r'\(position\s+([-+\d.eE]+)\s+([-+\d.eE]+)(?:\s+[-+\d.eE]+)?\)\s+"([^"]+)"',
            text,
            re.I,
        ):
            try:
                dx = abs(float(m.group(3)) - float(m.group(1)))
                dy = abs(float(m.group(4)) - float(m.group(2)))
            except ValueError:
                continue
            mat = m.group(5).lower()
            if mat in ("oxide", "sio2") and dy > 0:
                out.setdefault("tox", f"{dy:g}")
                if dx > 0:
                    out.setdefault("lg", f"{dx:g}")
            elif mat == "algan" and dy > 0:
                out.setdefault("tbarrier", f"{dy:g}")
            elif mat == "silicon" and dx > 0:
                out.setdefault("l", f"{dx:g}")
    return out


def _length_um(v: float) -> float:
    """structure editor lengths are in um; TCAD project parameters are sometimes given in m or nm."""
    if v <= 0:
        return v
    if v < 1e-3:  # metres
        return v * 1e6
    if v > 1e3:  # nm? unlikely for um scale; leave
        return v
    return v


def _toml_value(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, str):
        return '"' + v.replace('"', '\\"') + '"'
    if isinstance(v, dict):
        return "{ " + ", ".join(f"{k} = {_toml_value(x)}" for k, x in v.items()) + " }"
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_toml_value(x) for x in v) + "]"
    if isinstance(v, float):
        return repr(v)
    return str(v)


def _emit_toml(sections: dict[str, dict[str, Any]], header: list[str]) -> str:
    lines = [f"# {h}" for h in header]
    for sec, kv in sections.items():
        lines.append(f"\n[{sec}]")
        for k, v in kv.items():
            lines.append(f"{k} = {_toml_value(v)}")
    return "\n".join(lines) + "\n"


def _ramps(f: Features) -> list[tuple[str, float]]:
    return [(r.electrode, r.goal) for r in f.ramps if r.kind == "quasistationary" and r.electrode]


def _transient_params(text: str) -> dict[str, Any]:
    """Extract Transient ( InitialTime=.. FinalTime=.. InitialStep=.. MaxStep=.. ) settings."""
    t = strip_comments(text)
    m = re.search(r"(?is)\bTransient\s*\(([^)]*)\)", t)
    args = m.group(1) if m else ""

    def g(name: str, default: float) -> float:
        mm = re.search(rf"(?i)\b{name}\s*=\s*([-+\d.eE]+)", args)
        try:
            return float(mm.group(1)) if mm else default
        except ValueError:
            return default

    return {
        "method": "tr_bdf2",
        "t_start": g("InitialTime", 0.0),
        "t_end": g("FinalTime", 1.0e-6),
        "dt_init": g("InitialStep", 1.0e-12),
        "dt_max": g("MaxStep", 1.0e-8),
    }


def _structure_z_extent(paths: list[str], params: dict[str, str], node: int | None) -> float | None:
    """Width [um] of a 3D structure editor structure from cuboid z extents."""
    from simtcad.triage.deck_project import substitute

    zs: list[float] = []
    for p in paths:
        try:
            text = Path(p).read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        text, _ = substitute(text, params, node)
        for m in re.finditer(
            r"create-cuboid\s*\(position\s+([-\d.eE+]+)\s+([-\d.eE+]+)\s+([-\d.eE+]+)\)\s*"
            r"\(position\s+([-\d.eE+]+)\s+([-\d.eE+]+)\s+([-\d.eE+]+)\)", text):
            zs += [float(m.group(3)), float(m.group(6))]
    if len(zs) >= 2 and max(zs) > min(zs):
        return _length_um(max(zs) - min(zs))
    return None


def convert(run: Run, f: Features, device_type: str, gan_ok: bool) -> Converted:
    if device_type.startswith("gan_hemt") and not gan_ok:
        raise ConversionError("GaN HEMT 솔버가 이 브랜치에 아직 없음(main의 GaN 작업 병합 필요)")
    if device_type not in ("pn_diode", "mosfet", "gan_hemt_dmode", "gan_hemt_pgate", "mosfet_3d", "pn_diode_3d"):
        raise ConversionError(f"SimTCAD 템플릿으로 변환할 수 없는 소자 유형: {device_type}")

    roles = {name: role_of(name) for name in f.electrodes}
    notes: list[str] = []
    ramps = _ramps(f)
    if not ramps:
        raise ConversionError("Solve 블록에서 바이어스 스윕(Quasistationary Goal)을 찾지 못함")
    unresolved_goals = [e for e, g in ramps if g is None]
    if unresolved_goals:
        raise ConversionError("스윕 목표 전압을 해석하지 못함(파라미터 미치환): " + ", ".join(unresolved_goals))

    # final bias per electrode = last goal for that electrode
    final: dict[str, float] = {}
    for e, g in ramps:
        final[e] = float(g)  # type: ignore[arg-type]
    is_breakdown = "recomb.avalanche" in f.physics or "ionization_integrals" in f.physics
    selected = len(ramps) - 1
    if is_breakdown:
        # Breakdown decks commonly set the gate after (or before) sweeping the
        # drain. Select the reverse/drain junction sweep rather than a final
        # zero-bias gate step.
        candidates = {"anode", "cathode"} if device_type == "pn_diode" else {"drain"}
        indices = [i for i, (e, g) in enumerate(ramps) if roles.get(e, role_of(e)) in candidates]
        if not indices:
            raise ConversionError("항복 해석에서 스윕할 드레인 또는 다이오드 전극을 찾지 못함")
        selected = max(indices, key=lambda i: (abs(float(ramps[i][1])), i))
    sweep_e = ramps[selected][0]
    sweep_role = roles.get(sweep_e, role_of(sweep_e))
    prev = [g for e, g in ramps[:selected] if e == sweep_e]
    start = float(prev[-1]) if prev else _to_float(f.electrodes.get(sweep_e, {}).get("voltage", 0.0)) or 0.0
    stop = float(ramps[selected][1])  # type: ignore[arg-type]
    span = abs(stop - start)
    steps = int(min(61, max(11, round(span / 0.05) + 1)))

    fixed: dict[str, float] = {}
    for e, v in final.items():
        if e != sweep_e:
            fixed[roles.get(e, role_of(e))] = v
    distinct_swept = list(dict.fromkeys(e for e, _ in ramps))
    sequential = len(distinct_swept) > 1 and not is_breakdown
    if len(distinct_swept) > 1:
        if is_breakdown:
            notes.append("여러 전극을 순차 스윕하는 덱: 항복 스윕(" + sweep_e + ")만 재현하고 나머지는 최종 바이어스로 고정")
        else:
            notes.append("여러 전극을 순차 스윕하는 덱: " + " -> ".join(distinct_swept) + " 순차 램프를 모두 재현")

    is_3d = f.dimension == 3
    if is_3d and device_type in ("mosfet", "pn_diode"):
        device_type = device_type + "_3d"
    is_transient = "transient" in f.solve_types
    is_ac = "ac" in f.solve_types and not is_transient

    params = dict(run.params)
    defs = _structure_defines(run.structure_files, params, run.node)
    merged = {**defs, **{k.lower(): v for k, v in params.items()}}

    def pick(names: tuple[str, ...]) -> float | None:
        return _param_lookup(merged, names)

    geometry_known = True
    device: dict[str, Any] = {"type": device_type}
    if is_3d:
        device["dim"] = 3
    physics: dict[str, Any] = {}
    mob = "caughey_thomas"
    if "mobility.high_field_saturation" in f.physics:
        mob = "canali"
    elif "mobility.doping_dependence" not in f.physics and "mobility.constant" in f.physics:
        mob = "constant"
    physics["mobility_model"] = "gan_2deg" if device_type.startswith("gan_hemt") else mob
    if not device_type.startswith("gan_hemt"):
        hfs = "mobility.high_field_saturation" in f.physics
        bulk = "constant" if mob == "constant" else "caughey_thomas"
        if "mobility.phumob" in f.physics:
            bulk = "philips"
        surface = "mobility.enormal" in f.physics
        if surface or bulk == "philips":
            name = ("lombardi_" + bulk) if surface else bulk
            if hfs:
                name += "_canali"
            if "mobility.carrier_carrier" not in f.physics and bulk == "philips":
                pass
            physics["mobility_model"] = name
        if "mobility.carrier_carrier" in f.physics and bulk != "philips":
            # carrier-carrier scattering is part of the Philips unified model
            physics["mobility_model"] = ("lombardi_" if surface else "") + "philips" + ("_canali" if hfs else "")
        bgn_keys = [k for k in f.physics if k.startswith("bgn.") and k != "bgn.none"]
        if bgn_keys:
            bgn = bgn_keys[0].split(".", 1)[1].replace(" ", "")
            physics["bgn_model"] = {"slotboom": "slotboom", "oldslotboom": "oldslotboom",
                                    "delalamo": "delalamo", "klaassen": "klaassen"}.get(bgn, "slotboom")
        if "recomb.srh_doping_dep" in f.physics:
            physics["srh_lifetime_model"] = "doping"
        if "recomb.srh_temp_dep" in f.physics:
            physics["srh_temp_dependence"] = True
    physics["enable_srh"] = "recomb.srh" in f.physics or not any(k.startswith("recomb.") for k in f.physics)
    physics["enable_auger"] = "recomb.auger" in f.physics
    if "statistics.fermi" in f.physics:
        physics["statistics"] = "fermi"
    if "bgn.klaassen" in f.physics:
        physics["bgn_model"] = "klaassen"
    elif "bgn.slotboom" in f.physics or "bgn.oldslotboom" in f.physics:
        physics["bgn_model"] = "slotboom"
    if "recomb.band2band" in f.physics:
        physics["band2band"] = "kane_indirect"
        notes.append("밴드간 터널링: 국소 Kane/Hurkx 모델(band2band = kane_indirect)")
    if "recomb.tat" in f.physics:
        physics["tat"] = True
        notes.append("트랩 보조 터널링: Hurkx 전계 증강 SRH(tat = true)")
    if "tunneling" in f.physics:
        physics["gate_tunneling"] = "fn"
        notes.append("게이트 누설: Fowler-Nordheim/직접 터널링 후처리(gate_tunneling = fn)")
    if f.temperature:
        physics["T"] = f.temperature

    if device_type == "pn_diode":
        if sweep_role not in ("anode", "cathode"):
            notes.append(f"스윕 전극 {sweep_e}를 anode로 간주")
        na = pick(("Na", "NA", "Na_p", "p_doping", "doping_p"))
        nd = pick(("Nd", "ND", "Nd_n", "n_doping", "doping_n"))
        if na is None or nd is None:
            geometry_known = False
            notes.append("다이오드 도핑을 찾지 못해 기본값(1e16)을 사용")
        device["Na"] = na if na is not None else 1.0e16
        device["Nd"] = nd if nd is not None else 1.0e16
        L = pick(("L", "length", "Ldiode"))
        if L is not None:
            device["length_um"] = _length_um(L)
        terminal = "anode"
        if sweep_role == "cathode":
            start, stop = -start, -stop
            fixed = {("anode" if k == "cathode" else k): -v for k, v in fixed.items()}
        fixed = {k: v for k, v in fixed.items() if k in ("anode", "cathode")}
        current_e = sweep_e
    elif device_type in ("mosfet", "mosfet_3d"):
        tox = pick(("tox", "t_ox", "Tox_nm", "gate_oxide"))
        if tox is not None:
            device["t_ox_nm"] = tox * 1e3 if tox < 1.0 else tox  # um -> nm if < 1 um
        else:
            geometry_known = False
            notes.append("산화막 두께를 찾지 못해 기본값(15 nm)을 사용")
        lg = pick(("Lg", "L_gate", "lgate", "Lg_um"))
        if lg is not None:
            device["L_gate_um"] = _length_um(lg)
        na = pick(("Na", "Nsub", "N_sub", "Na_sub", "B_doping", "channel_doping"))
        if na is not None:
            device["Na_sub"] = na
        else:
            geometry_known = False
            notes.append("기판 도핑을 찾지 못해 기본값(1e17)을 사용")
        nd = pick(("Nd", "Nsd", "Nd_sd", "sd_doping"))
        if nd is not None:
            device["Nd_sd"] = nd
        terminal = {"gate": "gate", "drain": "drain"}.get(sweep_role, "gate")
        if is_3d:
            w = pick(("W", "W_um", "width", "Wg"))
            if w is not None:
                device["W_um"] = _length_um(w)
            else:
                wz = _structure_z_extent(run.structure_files, params, run.node)
                if wz is not None:
                    device["W_um"] = wz
                else:
                    notes.append("3D 폭(W)을 찾지 못해 기본값(1 um)을 사용")
        if terminal == "gate" and sweep_role != "gate":
            raise ConversionError(f"MOSFET 스윕 전극 {sweep_e}를 gate/drain으로 해석하지 못함")
        fixed = {k: v for k, v in fixed.items() if k in ("source", "drain", "gate", "bulk")}
        current_e = next((e for e, r in roles.items() if r == "drain"), "drain")
    else:
        physics["enable_incomplete_ionization"] = "incomplete_ionization" in f.physics
        physics["enable_traps"] = any(k.startswith("traps") for k in f.physics)
        al = pick(("xAl", "AlMole", "al_fraction", "x_al"))
        if al is not None:
            device["al_fraction"] = al
        tb = pick(("tB", "tbarrier", "t_barrier", "AlGaN"))
        if tb is not None:
            device["t_barrier_nm"] = tb * 1e3 if tb < 1.0 else tb
        lg = pick(("Lg", "L_g"))
        if lg is not None:
            device["L_g_um"] = _length_um(lg)
        for ename, edata in f.electrodes.items():
            if roles.get(ename, role_of(ename)) == "gate":
                wf = _to_float(edata.get("workfunction"))
                if wf is not None:
                    device["gate_workfunction_eV"] = wf
                break
        terminal = "gate" if sweep_role == "gate" else "drain"
        fixed = {k: v for k, v in fixed.items() if k in ("source", "drain", "gate", "substrate")}
        current_e = next((e for e, r in roles.items() if r == "drain"), "drain")

    solve: dict[str, Any] = {"terminal": terminal, "start": float(start), "stop": float(stop), "steps": steps,
                   "fixed_biases": fixed}
    if is_transient or is_ac:
        # All quasi-stationary goals become the DC bias point held during the transient / AC analysis
        held = dict(fixed)
        held[terminal] = float(stop)
        if is_transient:
            tp = _transient_params(run.deck_text)
            solve = {"mode": "transient", "fixed_biases": held, "transient": tp}
            notes.append("과도 해석: 준정상 스윕의 최종 바이어스를 유지한 채 Transient 구간을 TR-BDF2로 적분")
            terminal = "time"
        else:
            solve = {"mode": "ac", "fixed_biases": held,
                     "ac": {"terminal": terminal, "start": float(start), "stop": float(stop),
                             "steps": steps, "freq_hz": 1.0e6}}
            notes.append("AC 해석: 준정상 스윕 구간에서 1 MHz 소신호 C-V")
    if sequential and not (is_transient or is_ac):
        seq: list[dict[str, Any]] = []
        state: dict[str, float] = {}
        for e, g in ramps:
            rl = roles.get(e, role_of(e))
            if device_type == "pn_diode":
                rl = "anode"
            st = float(state.get(e, _to_float(f.electrodes.get(e, {}).get("voltage", 0.0)) or 0.0))
            sp = float(g)  # type: ignore[arg-type]
            if device_type == "pn_diode" and sweep_role == "cathode":
                st, sp = -st, -sp
            n_st = int(min(61, max(3, round(abs(sp - st) / 0.05) + 1)))
            seq.append({"terminal": rl, "start": st, "stop": sp, "steps": n_st})
            state[e] = sp
        # the reported curve is the last ramp (same as terminal/start/stop above)
        solve["ramps"] = seq
    if is_breakdown:
        if device_type not in ("mosfet", "pn_diode") or is_3d:
            raise ConversionError(f"충돌 이온화 결합 해석은 현재 2D Si MOSFET과 pn 다이오드로 제한됨 ({device_type})")
        if is_transient or is_ac:
            raise ConversionError("충돌 이온화와 과도/AC 해석의 결합은 아직 지원하지 않음")
        text = strip_comments(run.deck_text)
        low = text.lower()
        aval = "van_overstraeten"
        m = re.search(r"(?is)\bAvalanche\s*\(((?:[^()]|\([^()]*\))*)\)", text)
        opts = m.group(1).lower() if m else ""
        drive = "grad_quasi_fermi"
        if "okuto" in opts:
            aval = "okuto_crowell"
        elif "vanoverstraeten" in opts or "vanoverstraeten" in low and "avalanche" in low:
            aval = "van_overstraeten"
        if "eparallel" in opts or "electricfield" in opts:
            drive = "electric_field"
        unknown = []
        for tok in re.findall(r"[a-z_][a-z0-9_]*", opts):
            if tok not in {
                "gradquasifermi", "eparallel", "electricfield", "drivingforce",
                "okutocrowell", "okuto", "vanoverstraeten", "chynoweth",
            }:
                unknown.append(tok)
        if "chynoweth" in opts:
            aval = "chynoweth"
        if unknown:
            raise ConversionError("지원하지 않는 Avalanche 옵션: " + ", ".join(dict.fromkeys(unknown)))
        integral_only = "recomb.avalanche" not in f.physics
        physics["avalanche_model"] = "none" if integral_only else aval
        physics["avalanche_material"] = "Si"
        physics["avalanche_driving_force"] = drive
        if device_type == "mosfet" and "workfunction_shift" not in device:
            device["workfunction_shift"] = -0.56
            notes.append("항복 해석 MOSFET: 게이트 일함수 보정 기본값 -0.56 V 사용")
        compliance = 1.0e-4 if device_type == "mosfet" else 1.0e-5
        solve = {
            "mode": "breakdown",
            "terminal": terminal,
            "start": float(start),
            "stop": float(stop),
            "fixed_biases": fixed,
            "method": "ionization_integral" if integral_only else "voltage",
            "compliance": compliance,
            "record_ionization": "ionization_integrals" in f.physics and not integral_only,
        }
        notes.append("항복 해석: SimTCAD breakdown 솔버로 " + terminal + " 스윕")
    name = re.sub(r"[^\w.-]+", "_", run.run_id)
    sections = {
        "project": {"name": name},
        "device": device,
        "physics": physics,
        "solve": solve,
    }
    header = [
        f"SimTCAD deck converted from commercial TCAD run {run.run_id}",
        f"source: {run.deck_path}",
        "Generated by simtcad triage. Template-based conversion; check geometry notes.",
    ] + notes
    return Converted(device_type, _emit_toml(sections, header), terminal, (float(start), float(stop), steps),
                     fixed, current_e, notes, geometry_known)
