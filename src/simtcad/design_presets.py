"""Preset devices rebuilt with the design API (used by examples and tests).

Each builder reproduces the mesh of the corresponding built-in preset
(pn_diode, mosfet, gan_hemt) exactly when given the preset grid lines, which
makes the comparison a strict equivalence check of geometry, doping, contacts
and attached physics.
"""

from __future__ import annotations

import numpy as np

from simtcad.design import Structure2D


def design_pn_diode(length_um: float = 2.0, height_um: float = 0.5, junction_um: float = 1.0,
                    Na: float = 1e16, Nd: float = 1e16, grid: tuple[np.ndarray, np.ndarray] | None = None,
                    units: str = "um") -> Structure2D:
    k = 1e-4 if units == "cm" else 1.0
    L, H, xj = length_um * k, height_um * k, junction_um * k
    s = Structure2D("pn_diode", units=units)
    s.rect("silicon", (0, 0), (L, H), material="Si")
    # abrupt junction: nodes exactly on x = xj stay undoped, as in the preset
    s.dope((0, 0, xj, H), "boron", Na, closed={"x1": False})
    s.dope((xj, 0, L, H), "phosphorus", Nd, closed={"x0": False})
    s.contact("anode", side="left")
    s.contact("cathode", side="right")
    if grid is not None:
        s.mesh(x=np.asarray(grid[0]) / s._u2cm(), y=np.asarray(grid[1]) / s._u2cm())
    else:
        s.mesh(max_size_x=0.05 * k, max_size_y=0.125 * k)
        s.refine((xj - 0.2 * k, 0, xj + 0.2 * k, H), 0.01 * k)
    return s


def design_mosfet(L_gate_um: float = 1.0, L_sd_um: float = 0.5, H_si_um: float = 0.8, t_ox_nm: float = 15.0,
                  xj_um: float = 0.15, Na_sub: float = 1e17, Nd_sd: float = 1e19,
                  grid: tuple[np.ndarray, np.ndarray] | None = None, units: str = "um") -> Structure2D:
    k = 1e-4 if units == "cm" else 1.0
    L_sd, L_g, H, t_ox, xj = L_sd_um * k, L_gate_um * k, H_si_um * k, t_ox_nm * 1e-3 * k, xj_um * k
    L_tot = 2 * L_sd + L_g
    s = Structure2D("nmos", units=units)
    sub = s.rect("substrate", (0, 0), (L_tot, H), material="Si")
    ox = s.rect("gate_oxide", (0, H), (L_tot, H + t_ox), material="SiO2")
    s.dope(sub, "boron", Na_sub)
    s.dope((0, H - xj, L_sd, H), "arsenic", Nd_sd)
    s.dope((L_sd + L_g, H - xj, L_tot, H), "arsenic", Nd_sd)
    s.contact("source", at=(0, H, 0.6 * L_sd, H))
    s.contact("drain", at=(L_tot - 0.6 * L_sd, H, L_tot, H))
    s.contact("gate", at=(L_sd, H + t_ox, L_sd + L_g, H + t_ox), kind="gate")
    s.contact("bulk", side="bottom")
    if grid is not None:
        s.mesh(x=np.asarray(grid[0]) / s._u2cm(), y=np.asarray(grid[1]) / s._u2cm())
    else:
        s.mesh(max_size_x=0.05 * k, max_size_y=0.05 * k, y_lines=[H + t_ox * i / 4 for i in range(5)])
        s.refine((0, H - xj, L_tot, H + t_ox), 0.005 * k, max_size_x=0.02 * k)
    return s


def design_gan_hemt(L_g_um: float = 1.0, L_sg_um: float = 0.8, L_gd_um: float = 2.0, L_ohmic_um: float = 0.3,
                    al_fraction: float = 0.25, t_bar_nm: float = 22.0, H_ch_nm: float = 150.0,
                    H_buf_nm: float = 800.0, Nd_ch: float = 1e15, Nd_sd: float = 1e19,
                    ohmic_depth_nm: float = 40.0, N_trap_buf: float = 1e17, E_trap_buf_from_Ev: float = 0.9,
                    gate_workfunction_eV: float = 5.15, surface_donor_conc: float = 5e13,
                    surface_donor_energy_eV: float = 1.4,
                    grid: tuple[np.ndarray, np.ndarray] | None = None, units: str = "um") -> Structure2D:
    """Depletion-mode AlGaN/GaN HEMT (same stack, doping, traps and contacts as the preset)."""
    from simtcad.constants import Q_E
    from simtcad.materials import algan_material

    k = 1e-4 if units == "cm" else 1.0
    L_oh, L_sg, L_g, L_gd = L_ohmic_um * k, L_sg_um * k, L_g_um * k, L_gd_um * k
    x_s1 = L_oh
    x_g0 = x_s1 + L_sg
    x_g1 = x_g0 + L_g
    x_d0 = x_g1 + L_gd
    L_tot = x_d0 + L_oh
    y_buf = H_buf_nm * 1e-3 * k
    y_ch = y_buf + H_ch_nm * 1e-3 * k
    y_top = y_ch + t_bar_nm * 1e-3 * k
    y_ohm = y_ch - ohmic_depth_nm * 1e-3 * k

    s = Structure2D("gan_hemt", units=units)
    buf = s.rect("buffer", (0, 0), (L_tot, y_buf), material="GaN")
    ch = s.rect("channel", (0, y_buf), (L_tot, y_ch), material="GaN")
    bar = s.rect("barrier", (0, y_ch), (L_tot, y_top), material="AlGaN", al_fraction=al_fraction)
    # keep the preset region ids so buffer traps stay attached to the buffer
    s.region_id(buf, 9)
    s.region_id(ch, 3)
    s.region_id(bar, 4)
    s.dope((0, 0, L_tot, y_ch), "donor", Nd_ch, type="donor")
    s.dope((0, y_ohm, x_s1, y_top), "donor", Nd_sd, type="donor", combine="replace")
    s.dope((x_d0, y_ohm, L_tot, y_top), "donor", Nd_sd, type="donor", combine="replace")
    s.contact("source", side="left", span=(y_ohm, y_ch))
    s.contact("drain", side="right", span=(y_ohm, y_ch))
    s.contact("gate", at=(x_g0, y_top, x_g1, y_top), kind="schottky", workfunction=gate_workfunction_eV)
    s.contact("substrate", side="bottom")
    sigma_top = algan_material(al_fraction, strained_on="GaN").P_total / Q_E
    for nm, span in (("sg_access", (x_s1, x_g0)), ("gd_access", (x_g1, x_d0))):
        s.sheet_charge(f"pol_top_{nm}", sigma_top, span=span, inclusive=False)
        if surface_donor_conc > 0:
            s.surface_trap(f"surface_donor_{nm}", "donor", surface_donor_conc, surface_donor_energy_eV,
                           span=span, inclusive=False)
    if N_trap_buf > 0:
        s.bulk_trap("buffer_C_acceptor", "acceptor", N_trap_buf, E_trap_buf_from_Ev, ref="Ev", regions=[buf])
    s.polarization(True)
    s.channel_2deg((x_s1, y_ch - 15e-3 * k, x_d0, y_ch))
    if grid is not None:
        s.mesh(x=np.asarray(grid[0]) / s._u2cm(), y=np.asarray(grid[1]) / s._u2cm())
    else:
        s.mesh(max_size_x=0.1 * k, max_size_y=0.05 * k)
        s.refine((0, y_ch - 0.03 * k, L_tot, y_top), 0.002 * k, max_size_x=0.05 * k)
    return s


def design_fg_nand_cell(
    L_gate_um: float = 0.5,
    L_sd_um: float = 0.3,
    H_si_um: float = 0.5,
    t_tun_nm: float = 8.5,
    t_fg_nm: float = 30.0,
    t_ipd_nm: float = 12.0,
    xj_um: float = 0.10,
    Na_sub: float = 1e17,
    Nd_sd: float = 1e19,
    units: str = "um",
) -> Structure2D:
    """2D planar floating-gate NAND cell geometry (substrate / tunnel ox / FG / IPD / CG)."""
    k = 1e-4 if units == "cm" else 1.0
    L_sd, L_g, H, xj = L_sd_um * k, L_gate_um * k, H_si_um * k, xj_um * k
    t_tun, t_fg, t_ipd = t_tun_nm * 1e-3 * k, t_fg_nm * 1e-3 * k, t_ipd_nm * 1e-3 * k
    L_tot = 2 * L_sd + L_g
    y1 = H + t_tun
    y2 = y1 + t_fg
    y3 = y2 + t_ipd

    s = Structure2D("fg_nand_cell", units=units)
    sub = s.rect("substrate", (0, 0), (L_tot, H), material="Si")
    s.rect("tunnel_oxide", (0, H), (L_tot, y1), material="SiO2")
    s.rect("floating_gate", (L_sd, y1), (L_sd + L_g, y2), material="Si")
    s.rect("interpoly_oxide", (L_sd, y2), (L_sd + L_g, y3), material="SiO2")
    s.dope(sub, "boron", Na_sub)
    s.dope((0, H - xj, L_sd, H), "arsenic", Nd_sd)
    s.dope((L_sd + L_g, H - xj, L_tot, H), "arsenic", Nd_sd)
    s.contact("source", at=(0, H, 0.6 * L_sd, H))
    s.contact("drain", at=(L_tot - 0.6 * L_sd, H, L_tot, H))
    s.contact("control_gate", at=(L_sd, y3, L_sd + L_g, y3), kind="gate")
    s.contact("bulk", side="bottom")
    s.mesh(max_size_x=0.04 * k, max_size_y=0.04 * k)
    s.refine((0, H - xj, L_tot, y3), 0.005 * k, max_size_x=0.02 * k)
    return s


def design_sonos_cell(
    L_gate_um: float = 0.5,
    L_sd_um: float = 0.3,
    H_si_um: float = 0.5,
    t_tun_nm: float = 3.5,
    t_nit_nm: float = 6.0,
    t_blk_nm: float = 7.0,
    xj_um: float = 0.10,
    Na_sub: float = 1e17,
    Nd_sd: float = 1e19,
    units: str = "um",
) -> Structure2D:
    """2D planar SONOS charge-trap cell geometry (Si / tunnel SiO2 / Si3N4 / blocking SiO2)."""
    k = 1e-4 if units == "cm" else 1.0
    L_sd, L_g, H, xj = L_sd_um * k, L_gate_um * k, H_si_um * k, xj_um * k
    t_tun, t_nit, t_blk = t_tun_nm * 1e-3 * k, t_nit_nm * 1e-3 * k, t_blk_nm * 1e-3 * k
    L_tot = 2 * L_sd + L_g
    y1 = H + t_tun
    y2 = y1 + t_nit
    y3 = y2 + t_blk

    s = Structure2D("sonos_cell", units=units)
    sub = s.rect("substrate", (0, 0), (L_tot, H), material="Si")
    s.rect("tunnel_oxide", (0, H), (L_tot, y1), material="SiO2")
    s.rect("charge_trap_nitride", (L_sd, y1), (L_sd + L_g, y2), material="Si3N4")
    s.rect("blocking_oxide", (L_sd, y2), (L_sd + L_g, y3), material="SiO2")
    s.dope(sub, "boron", Na_sub)
    s.dope((0, H - xj, L_sd, H), "arsenic", Nd_sd)
    s.dope((L_sd + L_g, H - xj, L_tot, H), "arsenic", Nd_sd)
    s.contact("source", at=(0, H, 0.6 * L_sd, H))
    s.contact("drain", at=(L_tot - 0.6 * L_sd, H, L_tot, H))
    s.contact("gate", at=(L_sd, y3, L_sd + L_g, y3), kind="gate")
    s.contact("bulk", side="bottom")
    s.mesh(max_size_x=0.04 * k, max_size_y=0.04 * k)
    s.refine((0, H - xj, L_tot, y3), 0.004 * k, max_size_x=0.02 * k)
    return s

def design_sic_sbd(
    Nd: float = 8.0e15,
    W_drift_um: float = 9.5,
    W_sub_um: float = 1.0,
    Nd_sub: float = 1.0e19,
    width_um: float = 2.0,
    barrier_eV: float = 1.19,
    units: str = "um",
) -> Structure2D:
    """Vertical 4H-SiC Schottky Barrier Diode (SBD) built with the design API."""
    k = 1e-4 if units == "cm" else 1.0
    W = width_um * k
    Wsub = W_sub_um * k
    H = (W_sub_um + W_drift_um) * k
    s = Structure2D("sic_sbd", units=units)
    s.rect("drift", (0, 0), (W, H), material="4H-SiC")
    s.dope((0, 0, W, H), "N", Nd, type="donor")
    s.dope((0, 0, W, Wsub), "N", Nd_sub, type="donor", combine="replace")
    s.contact("cathode", side="bottom")
    s.contact("anode", side="top", kind="schottky", barrier=barrier_eV)
    s.mesh(max_size_x=0.5 * k, max_size_y=0.4 * k)
    s.refine((0, H - 0.5 * k, W, H), 0.05 * k)
    return s


def design_sic_jbs(
    Nd: float = 8.0e15,
    W_drift_um: float = 10.0,
    Wp_half_um: float = 1.0,
    Ws_half_um: float = 1.5,
    dp_um: float = 0.8,
    Na_pplus: float = 1.0e19,
    W_sub_um: float = 1.0,
    Nd_sub: float = 1.0e19,
    barrier_eV: float = 1.19,
    units: str = "um",
) -> Structure2D:
    """Vertical 4H-SiC Junction Barrier Schottky (JBS) diode half-cell."""
    k = 1e-4 if units == "cm" else 1.0
    Wp = Wp_half_um * k
    W_half = (Wp_half_um + Ws_half_um) * k
    Wsub = W_sub_um * k
    H = (W_sub_um + W_drift_um) * k
    dp = dp_um * k
    s = Structure2D("sic_jbs", units=units)
    s.rect("drift", (0, 0), (W_half, H), material="4H-SiC")
    s.dope((0, 0, W_half, H), "N", Nd, type="donor")
    s.dope((0, 0, W_half, Wsub), "N", Nd_sub, type="donor", combine="replace")
    s.dope((0, H - dp, Wp, H), "Al", Na_pplus, type="acceptor", combine="replace")
    s.contact("cathode", side="bottom")
    s.contact("anode_p", at=(0, H, Wp, H), kind="ohmic")
    s.contact("anode_s", at=(Wp, H, W_half, H), kind="schottky", barrier=barrier_eV)
    s.mesh(max_size_x=0.25 * k, max_size_y=0.4 * k)
    s.refine((0, H - dp - 0.2 * k, W_half, H), 0.08 * k)
    return s


def design_sic_dmosfet(
    Nd_drift: float = 2.0e16,
    W_drift_um: float = 6.0,
    W_jfet_half_um: float = 0.6,
    N_jfet: float = 4.0e16,
    L_ch_um: float = 0.5,
    W_nplus_um: float = 1.1,
    W_pplus_um: float = 1.0,
    d_pwell_um: float = 0.8,
    d_nplus_um: float = 0.25,
    Na_pwell: float = 2.0e17,
    t_ox_nm: float = 40.0,
    Dit_cm2: float = 1.0e12,
    units: str = "um",
) -> Structure2D:
    """Vertical planar 4H-SiC DMOSFET half-cell built with the design API."""
    k = 1e-4 if units == "cm" else 1.0
    Wpp = W_pplus_um * k
    Wnp = W_nplus_um * k
    Lch = L_ch_um * k
    Wjf = W_jfet_half_um * k
    x_src = Wpp + Wnp
    x_ox = Wpp + 0.7 * Wnp
    x_ch = x_src + Lch
    W_half = x_ch + Wjf
    Wsub = 0.8 * k
    H_semi = (0.8 + W_drift_um) * k
    dpw = d_pwell_um * k
    dnp = d_nplus_um * k
    tox = t_ox_nm * 1e-3 * k
    s = Structure2D("sic_dmosfet", units=units)
    s.rect("drift", (0, 0), (W_half, H_semi), material="4H-SiC")
    s.rect("oxide", (0, H_semi), (W_half, H_semi + tox), material="SiO2")
    s.dope((0, 0, W_half, H_semi), "N", Nd_drift, type="donor")
    s.dope((0, 0, W_half, Wsub), "N", 1.0e19, type="donor", combine="replace")
    s.dope((x_ch, H_semi - dpw, W_half, H_semi), "N", N_jfet, type="donor", combine="replace")
    s.dope((0, H_semi - dpw, x_ch, H_semi), "Al", Na_pwell, type="acceptor", combine="replace")
    s.dope((0, H_semi - dnp, Wpp, H_semi), "Al", 1.0e19, type="acceptor", combine="replace")
    s.dope((Wpp, H_semi - dnp, x_src, H_semi), "N", 1.0e19, type="donor", combine="replace")
    s.contact("drain", side="bottom")
    s.contact("source", at=(0, H_semi, x_ox, H_semi), kind="ohmic")
    s.contact("gate", at=(x_ox, H_semi + tox, W_half, H_semi + tox), kind="gate", workfunction_shift=-0.5)
    if Dit_cm2 > 0.0:
        s.surface_trap("sic_sio2_it", "acceptor", Dit_cm2, 0.2, span=(x_ox, W_half))
    s.mesh(max_size_x=0.2 * k, max_size_y=0.3 * k)
    s.refine((x_src, H_semi - dnp, x_ch, H_semi), 0.05 * k)
    return s

def gan_power_fp_hemt(
    *,
    L_g_um: float = 2.0,
    L_sg_um: float = 2.0,
    L_gd_um: float = 10.0,
    al_fraction: float = 0.25,
    t_bar_nm: float = 22.0,
    H_ch_nm: float = 250.0,
    H_buf_nm: float = 2000.0,
    L_gfp_um: float = 2.0,
    t_pass_nm: float = 200.0,
    passivation_material: str = "SiO2",
    L_sfp_um: float = 0.0,
    t_sfp_diel_nm: float = 500.0,
    buffer_doping_kind: str = "C",
    N_trap_buf: float = 1.0e16,
    N_trap_fe: float = 0.0,
    mu_2deg: float = 1500.0,
    gate_workfunction_eV: float = 5.15,
):
    """Build a passivated AlGaN/GaN power HEMT with gate/source field plates and C/Fe buffer traps.

    Returns (Mesh2D, info_dict) ready for DeviceSolver2D or sweep_gan_hemt_breakdown.
    """
    from simtcad.device.gan_power import GaNPowerSpec, build_gan_power_hemt
    from simtcad.geom.fieldplate import FieldPlateSpec, PassivationSpec

    passivations = [PassivationSpec(material=passivation_material, thickness_nm=t_pass_nm, y_bottom_nm=0.0)]
    fps: list[FieldPlateSpec] = []
    if L_gfp_um > 0.0:
        fps.append(
            FieldPlateSpec(
                name="gfp",
                connect="gate",
                length_um=L_gfp_um,
                dielectric_nm=t_pass_nm,
                thickness_nm=100.0,
            )
        )
    if L_sfp_um > 0.0:
        if t_sfp_diel_nm > t_pass_nm:
            passivations.append(
                PassivationSpec(
                    material="SiN",
                    thickness_nm=t_sfp_diel_nm - t_pass_nm,
                    y_bottom_nm=t_pass_nm,
                )
            )
        fps.append(
            FieldPlateSpec(
                name="sfp",
                connect="source",
                x_start_um=0.0,
                x_end_um=L_sfp_um,
                dielectric_nm=t_sfp_diel_nm,
                thickness_nm=100.0,
            )
        )
    spec = GaNPowerSpec(
        mode="dmode",
        L_g_um=L_g_um,
        L_sg_um=L_sg_um,
        L_gd_um=L_gd_um,
        al_fraction=al_fraction,
        t_bar_nm=t_bar_nm,
        H_ch_nm=H_ch_nm,
        H_buf_nm=H_buf_nm,
        mu_2deg=mu_2deg,
        gate_workfunction_eV=gate_workfunction_eV,
        surface_donor_conc=0.0,  # passivated surface
        buffer_doping_kind=buffer_doping_kind,
        N_trap_buf=N_trap_buf,
        N_trap_fe=N_trap_fe,
        passivations=passivations,
        field_plates=fps,
    )
    return build_gan_power_hemt(spec)


def gan_power_pgan_hemt(
    *,
    L_g_um: float = 2.0,
    L_sg_um: float = 2.0,
    L_gd_um: float = 8.0,
    al_fraction: float = 0.15,
    t_bar_nm: float = 15.0,
    t_pgan_nm: float = 80.0,
    Na_pgan: float = 2.0e19,
    gate_kind: str = "schottky",
    gate_workfunction_eV: float = 5.15,
    schottky_gate_model: str = "thermionic_tunneling",
    mg_activation_fraction: float = 1.0,
    mg_profile: str = "uniform",
    mg_depth_points_nm: list[float] | None = None,
    mg_conc_points_cm3: list[float] | None = None,
    mg_outdiffusion_decay_nm: float = 0.0,
    buffer_doping_kind: str = "C",
    N_trap_buf: float = 1.0e17,
    L_gfp_um: float = 0.0,
    t_pass_nm: float = 200.0,
):
    """Build an enhancement-mode p-GaN gate AlGaN/GaN power HEMT with optional field plate.

    Returns (Mesh2D, info_dict) ready for DeviceSolver2D or sweep_gan_hemt_breakdown.
    """
    from simtcad.device.gan_power import GaNPowerSpec, build_gan_power_hemt
    from simtcad.geom.fieldplate import FieldPlateSpec, PassivationSpec

    passivations = [PassivationSpec(material="SiN", thickness_nm=t_pass_nm, y_bottom_nm=0.0)] if L_gfp_um > 0 else []
    fps = (
        [FieldPlateSpec(name="gfp", connect="gate", length_um=L_gfp_um, dielectric_nm=t_pass_nm, thickness_nm=100.0)]
        if L_gfp_um > 0
        else []
    )
    spec = GaNPowerSpec(
        mode="pgate",
        L_g_um=L_g_um,
        L_sg_um=L_sg_um,
        L_gd_um=L_gd_um,
        al_fraction=al_fraction,
        t_bar_nm=t_bar_nm,
        t_pgan_nm=t_pgan_nm,
        Na_pgan=Na_pgan,
        gate_kind=gate_kind,
        gate_workfunction_eV=gate_workfunction_eV,
        schottky_gate_model=schottky_gate_model,
        mg_activation_fraction=mg_activation_fraction,
        mg_profile=mg_profile,
        mg_depth_points_nm=mg_depth_points_nm,
        mg_conc_points_cm3=mg_conc_points_cm3,
        mg_outdiffusion_decay_nm=mg_outdiffusion_decay_nm,
        buffer_doping_kind=buffer_doping_kind,
        N_trap_buf=N_trap_buf,
        passivations=passivations,
        field_plates=fps,
    )
    return build_gan_power_hemt(spec)
