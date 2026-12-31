"""Deck support and post-processing for tunneling models.

SimTCAD device deck (.otd) syntax, written in the Models block::

    Models {
        band2band = "kane_indirect"     # none | kane_indirect | kane_direct | schenk
        band2band_field = "grad_psi"    # grad_psi | path
        tat = true                      # Hurkx trap-assisted tunneling (field-enhanced SRH)
        tat_mt = 0.25                   # TAT tunneling mass (m0)
        gate_tunneling = "fn"           # none | fn : Fowler-Nordheim / direct oxide tunneling (post-processing)
    }

``simtcad run deck.otd`` picks these keys up through a small hook in
flow/runner.py.  Command line for stand-alone use::

    python -m simtcad.device.tunneling_deck decks/zener_btbt.otd [-o results]
"""

from __future__ import annotations

from typing import Any

import numpy as np

from simtcad.device.tunneling import FNParams, fowler_nordheim_current, oxide_tunnel_current
from simtcad.device.tunneling_solver import TunnelingModel, enable_tunneling
from simtcad.device.tunneling import HurkxTATParams, SchenkParams

_OFF = (None, "none", "off", "false", "", False)


def tunneling_requested(phys_p: dict[str, Any]) -> bool:
    b = phys_p.get("band2band", "none")
    b = b.lower() if isinstance(b, str) else b
    tat = phys_p.get("tat", False)
    if isinstance(tat, str):
        tat = tat.lower() in ("true", "yes", "on", "1", "hurkx")
    return (b not in _OFF) or bool(tat)


def apply_deck_tunneling(solver: Any, phys_p: dict[str, Any]) -> TunnelingModel | None:
    """Enable tunneling on ``solver`` if the deck Models block requests it."""
    if not tunneling_requested(phys_p):
        return None
    b = phys_p.get("band2band", "none")
    b = b.lower() if isinstance(b, str) else "none"
    if b in _OFF:
        b = None
    tat = phys_p.get("tat", False)
    if isinstance(tat, str):
        tat = tat.lower() in ("true", "yes", "on", "1", "hurkx")
    tat_p = HurkxTATParams(
        m_tunnel=float(phys_p.get("tat_mt", 0.25)),
        Et_eV=float(phys_p["tat_et_eV"]) if "tat_et_eV" in phys_p else None,
    )
    sch = SchenkParams(A=float(phys_p["schenk_A"])) if "schenk_A" in phys_p else SchenkParams()
    model = TunnelingModel(
        btbt=b, tat=bool(tat), field=str(phys_p.get("band2band_field", "grad_psi")).lower(),
        tat_params=tat_p, schenk=sch, T=float(solver.mat.T),
    )
    return enable_tunneling(solver, model=model)


def gate_requested(phys_p: dict[str, Any]) -> bool:
    g = phys_p.get("gate_tunneling", "none")
    g = g.lower() if isinstance(g, str) else g
    return g not in _OFF


def oxide_field_profile(mesh: Any, psi: np.ndarray) -> dict[str, np.ndarray]:
    """Vertical oxide field under the gate from the potential drop across the oxide.

    psi has shape (ny, nx).  Returns x [cm], E_ox [V/cm] (signed, positive when the
    gate is positive w.r.t. the silicon surface), and t_ox [cm].
    """
    from simtcad.geom.mesh2d import RegionType

    psi = np.asarray(psi)
    cell = mesh.cell_region
    ox_rows = np.where(np.any(cell == RegionType.OXIDE, axis=1))[0]
    if ox_rows.size == 0:
        raise ValueError("no oxide region in mesh")
    iy_if = int(ox_rows.min())        # interface row (bottom of oxide)
    iy_top = int(ox_rows.max()) + 1   # gate row
    gate = mesh.contacts.get("gate")
    if gate is not None and gate.node_indices.size:
        cols = np.unique(gate.node_indices % mesh.nx)
    else:
        cols = np.arange(mesh.nx)
    t_ox = float(mesh.y[iy_top] - mesh.y[iy_if])
    E = (psi[iy_top, cols] - psi[iy_if, cols]) / t_ox
    return dict(x=mesh.x[cols], E_ox=E, t_ox=np.full(cols.size, t_ox), iy_iface=iy_if, iy_gate=iy_top)


def gate_tunneling_current(
    mesh: Any,
    psi: np.ndarray,
    prm: FNParams = FNParams(),
    direct: bool = True,
) -> dict[str, Any]:
    """Gate leakage by Fowler-Nordheim (and direct tunneling for V_ox < barrier).

    Electrons tunnel from the silicon to the gate for E_ox > 0 (substrate
    inversion / accumulation of electrons at the surface is not distinguished:
    the supply function is assumed sufficient, as in Lenzlinger & Snow's
    analysis of the oxide-limited current).  For E_ox < 0 electrons tunnel from
    the gate.  Returns per-column J [A/cm^2] and the integrated gate current
    per unit width [A/cm].
    """
    prof = oxide_field_profile(mesh, psi)
    E = prof["E_ox"]
    t_ox = float(prof["t_ox"][0])
    J = oxide_tunnel_current(E, t_ox, prm) if direct else fowler_nordheim_current(E, prm)
    J = np.where(E >= 0, J, -J)
    x = prof["x"]
    I = float(np.trapezoid(J, x)) if x.size > 1 else float(J[0])
    return dict(x=x, E_ox=E, J=J, I_gate_A_per_cm=I, t_ox_cm=t_ox)
