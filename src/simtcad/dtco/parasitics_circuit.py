"""Apply extracted parasitics to BSIM4 cards and build parasitic circuit netlists."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

from simtcad.dtco.bsim4 import BSIM4ModelCard


@dataclass
class WireSpec:
    """Per-stage interconnect pi-model.

    Defaults: capacitance 0.2 fF/um is the rule-of-thumb value quoted for
    minimum-pitch wires in Rabaey, Chandrakasan, Nikolic, "Digital Integrated
    Circuits: A Design Perspective", 2nd ed. (2003), Ch. 4. The resistance
    0.10 ohm/um corresponds to a local Cu line of about 0.4 um x 0.5 um cross
    section with an effective resistivity near 2.0e-8 ohm m (bulk Cu is
    1.7e-8 ohm m; narrow lines are higher because of scattering).
    """

    length_um: float = 20.0
    r_ohm_per_um: float = 0.10
    c_fF_per_um: float = 0.20

    @property
    def r_ohm(self) -> float:
        return self.r_ohm_per_um * self.length_um

    @property
    def c_f(self) -> float:
        return self.c_fF_per_um * self.length_um * 1e-15


@dataclass
class LayoutSpec:
    """Source/drain layout used for AS/AD/PS/PD.

    AS = AD = W * L_sd. PS = PD = W: the extracted CJSW is the per-width
    capacitance of the gate-facing junction sidewall of the 2D cross-section;
    the outer S/D edge is the simulation boundary and the two ends along the
    width are outside the 2D model.
    """

    sd_len_um: float = 0.5


def layout_areas(w_m: float, layout: LayoutSpec) -> dict[str, float]:
    lsd_m = layout.sd_len_um * 1e-6
    return {"as": w_m * lsd_m, "ad": w_m * lsd_m, "ps": w_m, "pd": w_m}


def apply_parasitics(
    card: BSIM4ModelCard,
    *,
    cgso_F_per_m: float,
    rdsw_ohm_um: float,
    junction: dict[str, Any],
) -> BSIM4ModelCard:
    c = copy.deepcopy(card)
    c.cgso = cgso_F_per_m
    c.cgdo = cgso_F_per_m
    c.cgbo = 0.0
    c.rdsw = rdsw_ohm_um
    c.cj = float(junction["cj_F_per_m2"])
    c.mj = float(junction["mj"])
    c.pb = float(junction["pb_V"])
    c.cjsw = float(junction["cjsw_F_per_m"])
    c.mjsw = float(junction["mjsw"])
    c.pbsw = float(junction["pbsw_V"])
    c.parasitics = True
    return c


def instance_suffix(card: BSIM4ModelCard, w_m: float, layout: LayoutSpec) -> str:
    if not card.parasitics:
        return ""
    a = layout_areas(w_m, layout)
    return f" AS={a['as']:.6e} AD={a['ad']:.6e} PS={a['ps']:.6e} PD={a['pd']:.6e}"
