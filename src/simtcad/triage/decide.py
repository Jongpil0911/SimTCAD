"""Decision engine: map extracted features to a triage category."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from pathlib import Path
from typing import Any

from simtcad.triage import capabilities as cap
from simtcad.triage.deck_device import Features, parse_structure_input, parse_process_input, parse_device_deck, structure_info
from simtcad.triage.deck_project import Run

RUN = "RUN_SIMTCAD"
CAVEAT = "RUN_SIMTCAD_WITH_CAVEAT"
LICENSE = "UNSUPPORTED"
HAVE = "HAVE_RESULT"
STRUCTURE = "STRUCTURE_ONLY"

CATEGORY_KO = {
    RUN: "SimTCAD 실행 가능",
    CAVEAT: "SimTCAD 실행 가능(근사 주의)",
    LICENSE: "상용 라이선스 필요",
    HAVE: "기존 commercial TCAD 결과 있음(라이선스 불필요)",
    STRUCTURE: "구조 생성 단계(소자 해석 아님)",
}

_GAN = re.compile(r"gan|nitride|aln\b", re.I)
_PGAN = re.compile(r"p[-_]?gan|pgate|p_gate", re.I)


@dataclass
class Decision:
    category: str
    device_type: str = "unknown"
    reasons: list[str] = field(default_factory=list)
    blocking: list[str] = field(default_factory=list)  # feature keys
    caveats: list[str] = field(default_factory=list)
    licenses: list[str] = field(default_factory=list)
    features: list[str] = field(default_factory=list)
    dimension: int = 2
    has_result: bool = False
    base_category: str = ""  # category before HAVE_RESULT override
    details: dict[str, Any] = field(default_factory=dict)


def infer_device_type(f: Features, struct: dict[str, Any], run: Run) -> str:
    names = " ".join(f.electrodes.keys()).lower()
    mats = " ".join(f.materials + struct.get("materials", []) + list(f.files.values()))
    # Only the deck file name may hint at the device type: the absolute deck_path also
    # contains the checkout directory, so a path such as .../simtcad-fdgan/... would
    # otherwise classify every Si deck as GaN.
    text_hint = run.project + " " + run.label + " " + (Path(run.deck_path).name if run.deck_path else "")
    gan = bool(_GAN.search(mats)) or "polarization" in f.physics or bool(re.search(r"hemt|gan", text_hint, re.I))
    elec = set(n.lower() for n in f.electrodes)
    has_gate = any(n in elec or n.startswith("gate") for n in ("gate", "g")) or "gate" in names
    has_sd = (any(n in elec for n in ("source", "s")) and any(n in elec for n in ("drain", "d")))
    if gan:
        pgan = bool(_PGAN.search(mats + " " + text_hint + " " + " ".join(struct.get("materials", []))))
        if not pgan:
            # look into structure files for a p-GaN gate layer
            for p in struct.get("structure", []) + struct.get("process", []):
                try:
                    if _PGAN.search(Path(p).read_text(errors="replace")):
                        pgan = True
                        break
                except OSError:
                    pass
        return "gan_hemt_pgate" if pgan else "gan_hemt_dmode"
    if has_gate and has_sd:
        return "mosfet"
    if any(n in elec for n in ("anode", "cathode")) or (len(elec) == 2 and not has_gate):
        return "pn_diode"
    if has_sd and not has_gate:
        return "resistor_or_diode"
    return "unknown"


def _feature_keys(f: Features) -> list[str]:
    keys = list(f.physics)
    for eq in f.equations:
        e = eq.lower()
        if e == "poisson":
            keys.append("eq.poisson")
        elif e in ("electron", "hole"):
            keys.append(f"eq.{e}")
        elif "temperature" in e:
            keys.append("eq.temperature")
        elif "hydrodynamic" in e:
            keys.append("eq.hydrodynamic")
        elif "quantum" in e:
            keys.append("eq.quantum")
        elif e == "circuit":
            keys.append("eq.circuit")
    for st in f.solve_types:
        keys.append(f"solve.{st}")
    if not f.solve_types:
        keys.append("solve.quasistationary")
    return list(dict.fromkeys(keys))


def decide(run: Run) -> tuple[Decision, Features | None]:
    has_result = bool(run.plt_paths) and run.status == "ok"

    if run.tool == "structure":
        d = Decision(STRUCTURE, reasons=["structure editor 구조 생성 단계: 소자 해석이 아니므로 라이선스 판단에서 제외"], has_result=has_result)
        d.base_category = STRUCTURE
        return d, None

    if run.tool == "process":
        info = parse_process_input(run.deck_text)
        steps = info["steps"]
        real = {k: v for k, v in steps.items() if k in ("implant", "diffuse", "oxidation", "etch", "deposit", "epitaxy", "cmp")}
        supported_steps = {"implant", "diffuse", "oxidation", "etch", "deposit"}
        outside = sorted(k for k in real if k not in supported_steps)
        c = cap.lookup("process.subset")
        d = Decision(RUN, device_type="process", dimension=info["dimension"], has_result=has_result)
        d.features = ["process.subset"]
        if info["dimension"] == 3:
            d.category = LICENSE
            d.blocking = ["process.subset", "dim.3d"]
            d.licenses = [c.license]
            d.reasons = ["3D 공정 시뮬레이션: SimTCAD 공정 솔버는 1D/2D만 지원"]
        elif outside:
            d.category = CAVEAT
            d.caveats = [f"지원 범위(주입/확산/산화/증착/식각) 밖의 공정 단계: {', '.join(outside)} (생략 또는 근사)"]
            d.reasons = [f"{c.label_ko}: {c.note_ko} (단계: {', '.join(sorted(real))})"]
        else:
            d.reasons = [f"{c.label_ko}: {c.note_ko}" + (f" (단계: {', '.join(sorted(real))})" if real else "")]
        d.base_category = d.category
        if d.category == LICENSE and (has_result or run.tdr_paths):
            d.category = HAVE
            d.reasons.append("이미 결과 파일(.tdr)이 있어 다시 돌릴 필요 없음")
            d.has_result = True
        return d, None

    f = parse_device_deck(run.deck_text)
    struct = structure_info(run.structure_files)
    f.structure = struct
    f.dimension = int(struct.get("dimension", 2))
    keys = _feature_keys(f)
    if f.dimension == 3:
        keys.append("dim.3d")
    grid = f.files.get("grid", "") + " " + f.files.get("parameter", "")
    dtype = infer_device_type(f, struct, run)

    blocking: list[str] = []
    caveats: list[str] = []
    reasons: list[str] = []
    licenses: list[str] = []
    for k in keys:
        c = cap.lookup(k)
        if c.status == cap.UNSUPPORTED:
            blocking.append(k)
            reasons.append(f"{c.label_ko}: {c.note_ko}" + (f" [로드맵: {c.roadmap}]" if c.roadmap else ""))
            if c.license not in licenses:
                licenses.append(c.license)
        elif c.status == cap.APPROX:
            caveats.append(f"{c.label_ko}: {c.note_ko}")
    if dtype in ("unknown", "resistor_or_diode"):
        blocking.append("geom.unmapped")
        reasons.append("소자 구조를 SimTCAD 템플릿(다이오드/MOSFET/HEMT)으로 판별하지 못함")
        if "device" not in licenses:
            licenses.append("device")
    if run.unresolved:
        caveats.append("치환되지 않은 파라미터: " + ", ".join(run.unresolved[:8]))
    if struct.get("process_steps"):
        real = [k for k in struct["process_steps"] if k in ("implant", "diffuse", "oxidation", "etch", "epitaxy")]
        if real:
            caveats.append("구조가 process deck 공정 결과에서 옴(" + ", ".join(real) + "): SimTCAD는 해석적 도핑 프로파일로 근사")

    if blocking:
        cat = LICENSE
    elif caveats:
        cat = CAVEAT
    else:
        cat = RUN
    if not licenses and cat == LICENSE:
        licenses = ["device"]
    # license accounting: hetero/traps features also consume their own feature when run in commercial TCAD
    d = Decision(cat, dtype, reasons, blocking, caveats, licenses, keys, f.dimension, has_result, cat)
    d.details = {"grid": grid.strip(), "solve_types": f.solve_types, "materials": f.materials or struct.get("materials", [])}
    if cat == LICENSE and has_result:
        d.category = HAVE
        d.reasons = reasons + ["같은 조건의 commercial TCAD 결과(.plt)가 이미 있어 라이선스가 필요 없음"]
    return d, f
