"""Declarative capability matrix: which commercial TCAD deck features SimTCAD can reproduce.

Status values:
  supported    - SimTCAD computes it with the same physics
  approximated - SimTCAD can run it but with a modelling difference (caveat)
  unsupported  - SimTCAD cannot do it today (roadmap item)
  ignore       - output/numerics setting that does not change the physics

``pending_merge`` marks features that the GaN HEMT work on ``main`` adds but
that are not in this branch yet.  They count as supported for classification;
the runner checks at execution time whether the installed code really has them.
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib

SUPPORTED = "supported"
APPROX = "approximated"
UNSUPPORTED = "unsupported"
IGNORE = "ignore"


@dataclass(frozen=True)
class Capability:
    key: str
    status: str
    label_ko: str
    note_ko: str = ""
    license: str = "device"
    pending_merge: bool = False
    roadmap: str = ""


def _c(key, status, label, note="", lic="device", pending=False, roadmap=""):
    return Capability(key, status, label, note, lic, pending, roadmap)


MATRIX: dict[str, Capability] = {c.key: c for c in [
    # equations / solve types
    _c("eq.poisson", SUPPORTED, "Poisson 방정식"),
    _c("eq.electron", SUPPORTED, "전자 연속방정식"),
    _c("eq.hole", SUPPORTED, "정공 연속방정식"),
    _c("eq.temperature", SUPPORTED, "격자 온도 방정식(자기발열)", "2D 열-전기 연성 자기발열 솔버(SelfHeatingSolver2D)"),
    _c("eq.hydrodynamic", UNSUPPORTED, "Hydrodynamic 수송", "에너지 수송 모델 미구현", roadmap="Hydrodynamic"),
    _c("eq.quantum", SUPPORTED, "양자 퍼텐셜(Density-Gradient)", "1D/2D Density-Gradient 양자 보정 솔버 지원"),
    _c("eq.circuit", UNSUPPORTED, "혼합모드 회로 방정식", "회로 결합 미구현"),
    _c("solve.quasistationary", SUPPORTED, "준정상(DC 스윕) 해석"),
    _c("solve.transient", SUPPORTED, "과도 해석", "TR-BDF2 시간 적분(TransientSolver2D)"),
    _c("solve.ac", SUPPORTED, "AC 소신호 해석", "DC 야코비안 소신호 선형화(C-V, fT)"),
    _c("solve.plugin", APPROX, "Solve 내부 Plug-in", "플러그인 동작은 해석하지 않음"),
    # mobility
    _c("mobility.constant", SUPPORTED, "일정 이동도"),
    _c("mobility.doping_dependence", SUPPORTED, "도핑 의존 이동도(Caughey-Thomas)"),
    _c("mobility.high_field_saturation", SUPPORTED, "고전기장 속도포화(Canali)"),
    _c("mobility.enormal", SUPPORTED, "수직전계 이동도 저하(Lombardi/Enormal)", "Lombardi 1988 음향 포논·표면 거칠기 산란을 Matthiessen 결합, 계면 수직 전계 사용"),
    _c("mobility.carrier_carrier", SUPPORTED, "캐리어-캐리어 산란", "Philips 통합 이동도(Klaassen 1992)의 전자-정공 산란항"),
    _c("mobility.phumob", SUPPORTED, "Philips 통합 이동도", "Klaassen 1992 통합 이동도(불순물 클러스터링·캐리어 스크리닝 포함)"),
    _c("mobility.ialmob", APPROX, "반전/축적층 이동도(IALMob)", "표면 산란 미반영"),
    _c("mobility.thin_layer", APPROX, "박막 이동도", "미반영"),
    _c("mobility.balmob", APPROX, "탄도 이동도", "미반영"),
    # recombination
    _c("recomb.srh", SUPPORTED, "SRH 재결합"),
    _c("recomb.srh_doping_dep", SUPPORTED, "도핑 의존 SRH 수명", "Scharfetter 관계식(Fossum 1976)"),
    _c("recomb.srh_temp_dep", SUPPORTED, "온도 의존 SRH 수명", "tau(T) = tau(300K) (T/300)^alpha"),
    _c("recomb.auger", SUPPORTED, "Auger 재결합"),
    _c("recomb.avalanche", SUPPORTED, "충돌 이온화(애벌런치)", "2D 드리프트-확산 결합 충돌 이온화 및 항복 스윕 (Si: van Overstraeten–de Man, GaN: Cao 2021)"),
    _c("recomb.band2band", SUPPORTED, "밴드간 터널링(Band2Band)", "국소 Kane/Hurkx 모델(Si 간접 A=3.29e15, B=2.38e7 V/cm, P=2.5) 및 Schenk 모델, 완전 Newton 야코비안"),
    _c("recomb.radiative", APPROX, "복사 재결합", "무시"),
    _c("recomb.coupled_defect_level", UNSUPPORTED, "결합 결함 준위 재결합", "미구현"),
    _c("ionization_integrals", SUPPORTED, "이온화 적분", "전자·정공 이온화 적분으로 항복전압 계산"),
    # GaN / heterostructure (pending merge of the GaN work on main)
    _c("polarization", SUPPORTED, "압전/자발 분극 전하", "AlGaN/GaN 분극 계면전하", "hetero"),
    _c("thermionic_heterointerface", SUPPORTED, "이종계면 열전자 방출", "이종접합 Scharfetter-Gummel 플럭스", "hetero"),
    _c("traps", SUPPORTED, "트랩(정상상태·과도 점유)", "정상상태 및 과도 SRH 트랩 동특성(메시 BulkTrap과 동일 모델)", "traps"),
    _c("traps.donor", SUPPORTED, "도너형 트랩", "", "traps"),
    _c("traps.acceptor", SUPPORTED, "억셉터형 트랩", "", "traps"),
    _c("traps.fixedcharge", SUPPORTED, "고정 전하", "", "traps"),
    _c("traps.eneutral", SUPPORTED, "전자 중성 트랩", "", "traps"),
    _c("traps.hneutral", SUPPORTED, "정공 중성 트랩", "", "traps"),
    _c("incomplete_ionization", SUPPORTED, "불완전 이온화(Mg 등)", "Mg 억셉터 불완전 이온화"),
    _c("contact.schottky", SUPPORTED, "쇼트키 접촉", "일함수/장벽 높이 지정 쇼트키 게이트"),
    _c("mole_fraction", SUPPORTED, "몰분율(AlGaN 조성)", "", "hetero"),
    _c("interface_physics", SUPPORTED, "계면별 Physics 지정", "", "hetero"),
    # other physics
    _c("statistics.fermi", SUPPORTED, "Fermi-Dirac 통계", "F_{1/2} 적분·일반화 아인슈타인 관계·γ-인자 수정 Scharfetter-Gummel 지원"),
    _c("bgn.none", SUPPORTED, "밴드갭 축소 없음"),
    _c("bgn.slotboom", SUPPORTED, "밴드갭 축소(BGN)", "Slotboom-de Graaff 1976 겉보기 BGN, 유효 ni"),
    _c("bgn.oldslotboom", SUPPORTED, "밴드갭 축소(BGN)", "OldSlotboom 파라미터(오프셋 포함)"),
    _c("tunneling", SUPPORTED, "터널링(게이트 누설 등)", "Fowler-Nordheim/직접 산화막 터널링 후처리(Lenzlinger-Snow 1969); 비국소 경로는 미지원"),
    _c("recomb.tat", SUPPORTED, "트랩 보조 터널링(Hurkx TAT)", "Hurkx 1992 전계 증강 인자로 SRH 생성 증가"),
    _c("quantum.density_gradient", SUPPORTED, "Density-Gradient 양자 보정", "1D/2D Density-Gradient 양자 보정 지원"),
    _c("quantum.schrodinger", SUPPORTED, "Schrödinger 해석", "1D 자기일관 Schrödinger-Poisson 솔버 지원"),
    _c("self_heating", SUPPORTED, "자기발열", "2D 열-전기 연성 자기발열 솔버(SelfHeatingSolver2D)"),
    _c("thermode", SUPPORTED, "열 전극(Thermode)", "등온 및 열저항(Thermode) 경계조건 지원"),
    _c("hydrodynamic", UNSUPPORTED, "Hydrodynamic 수송", "미구현", roadmap="Hydrodynamic"),
    _c("optics", SUPPORTED, "광학/광생성", "Beer-Lambert/TMM 광생성 및 태양전지 솔버 지원"),
    _c("radiation", UNSUPPORTED, "방사선 효과", "미구현"),
    _c("anisotropic", UNSUPPORTED, "이방성 물성", "미구현"),
    _c("barrier_lowering", APPROX, "쇼트키 장벽 저하", "영상전하 장벽 저하 미반영"),
    _c("fixed_charge", APPROX, "고정 전하(Physics Charge)", "계면 고정전하 미반영 가능"),
    _c("mixed_mode", UNSUPPORTED, "혼합모드(회로) 해석", "회로 소자 결합 미구현"),
    _c("contact.resistive", APPROX, "저항성 접촉", "접촉 저항을 0으로 근사"),
    _c("contact.current_boundary", UNSUPPORTED, "전류 경계조건 전극", "전압 경계만 지원"),
    _c("contact.charge_boundary", UNSUPPORTED, "전하 경계조건 전극", "전압 경계만 지원"),
    # dimension / structure / process
    _c("dim.3d", SUPPORTED, "3D 소자", "3D FVM Poisson-DD 솔버(사각 블록 격자, dim 3)"),
    _c("geom.arbitrary", APPROX, "임의 형상(필드 플레이트·리세스 등)", "SimTCAD는 정해진 소자 템플릿(사각 격자)만 생성", roadmap="임의 형상"),
    _c("process.subset", SUPPORTED, "공정 시뮬레이션(process deck)", "이온주입·확산·산화·증착·식각 지원(simtcad.fab)", "process"),
    _c("process.subset_approx", APPROX, "공정 시뮬레이션(근사 단계 포함)", "지원 범위(주입/확산/산화/증착/식각) 밖의 공정 단계는 생략하거나 근사", "process", roadmap="공정 시뮬레이션"),
    _c("structure.editor", IGNORE, "structure editor 구조 생성", "구조 자체는 라이선스 판단 대상이 아님", "structure"),
]}


def gan_available() -> bool:
    """True when the installed SimTCAD has the GaN HEMT device templates."""
    try:
        mesh2d = importlib.import_module("simtcad.geom.mesh2d")
    except Exception:
        return False
    return hasattr(mesh2d, "build_gan_hemt_dmode_2d")


def available_mobility_models() -> list[str]:
    return ["constant", "caughey_thomas", "canali", "masetti", "philips", "lombardi",
            "lombardi_canali", "philips_canali", "masetti_canali", "lombardi_philips"]


def lookup(key: str) -> Capability:
    if key in MATRIX:
        return MATRIX[key]
    if key.startswith("mobility."):
        return Capability(key, APPROX, f"이동도 모델 {key.split('.', 1)[1]}", "알려지지 않은 이동도 모델; 근사 처리")
    if key.startswith("recomb."):
        return Capability(key, APPROX, f"재결합 모델 {key.split('.', 1)[1]}", "알려지지 않은 재결합 모델; 무시하고 근사")
    if key.startswith("bgn."):
        return MATRIX["bgn.slotboom"]
    return Capability(key, APPROX, f"알 수 없는 키워드 {key}", "해석하지 못한 키워드; 보수적으로 근사 처리")


def matrix_rows() -> list[dict[str, str]]:
    gan = gan_available()
    rows = []
    for c in MATRIX.values():
        status = c.status
        if c.pending_merge and not gan:
            status = f"{c.status} (pending merge)"
        rows.append({
            "key": c.key, "status": status, "label": c.label_ko, "note": c.note_ko,
            "license": c.license, "roadmap": c.roadmap,
        })
    return rows
