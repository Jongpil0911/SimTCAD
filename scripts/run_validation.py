"""End-to-end validation of SimTCAD 2D vs DEVSIM 2.13.1 and analytic theory.

Generates:
  - Quantitative error tables (results/validation/validation_summary.json & validation_report.md)
  - 300 DPI SciencePlots ['science', 'ieee'] figures (fig1..fig5)
"""

from __future__ import annotations

import json
from pathlib import Path
import time
import numpy as np
import devsim

from simtcad.constants import EPS_0, Q_E, MaterialParams
from simtcad.device import (
    DeviceSolver2D,
    SolverConfig,
    extract_diode_ideality,
    extract_mosfet_metrics,
    mosfet_analytic_vth,
    mosfet_square_law,
    shockley_diode_current,
)
from simtcad.geom import build_mosfet_2d, build_pn_diode_2d
from simtcad.viz import (
    plot_band_diagram_1d,
    plot_diode_validation,
    plot_field_map_2d,
    plot_mosfet_output_validation,
    plot_mosfet_transfer_validation,
)


def _setup_devsim_si_physics(device: str, region: str, mat: MaterialParams, mu_n: float, mu_p: float) -> None:
    """Register standard Silicon Poisson + Drift-Diffusion + SRH equations in DEVSIM."""
    vt = mat.V_T
    devsim.set_parameter(device=device, region=region, name="Permittivity", value=mat.eps_si)
    devsim.set_parameter(device=device, region=region, name="ElectronCharge", value=Q_E)
    devsim.set_parameter(device=device, region=region, name="n_i", value=mat.ni)
    devsim.set_parameter(device=device, region=region, name="V_t", value=vt)
    devsim.set_parameter(device=device, region=region, name="mu_n", value=mu_n)
    devsim.set_parameter(device=device, region=region, name="mu_p", value=mu_p)
    devsim.set_parameter(device=device, region=region, name="taun", value=mat.tau_n)
    devsim.set_parameter(device=device, region=region, name="taup", value=mat.tau_p)

    # Initial potential & equilibrium carriers
    devsim.node_solution(device=device, region=region, name="Potential")
    devsim.edge_from_node_model(device=device, region=region, node_model="Potential")
    devsim.node_model(
        device=device, region=region, name="IntrinsicElectrons", equation="n_i*exp(Potential/V_t)"
    )
    devsim.node_model(
        device=device, region=region, name="IntrinsicElectrons:Potential", equation="IntrinsicElectrons/V_t"
    )
    devsim.node_model(
        device=device, region=region, name="IntrinsicHoles", equation="n_i*exp(-Potential/V_t)"
    )
    devsim.node_model(
        device=device, region=region, name="IntrinsicHoles:Potential", equation="-IntrinsicHoles/V_t"
    )
    devsim.node_model(
        device=device,
        region=region,
        name="PotentialIntrinsicCharge",
        equation="-ElectronCharge*(IntrinsicHoles - IntrinsicElectrons + NetDoping)",
    )
    devsim.node_model(
        device=device,
        region=region,
        name="PotentialIntrinsicCharge:Potential",
        equation="-ElectronCharge*(IntrinsicHoles:Potential - IntrinsicElectrons:Potential)",
    )
    devsim.edge_model(
        device=device,
        region=region,
        name="ElectricField",
        equation="(Potential@n0 - Potential@n1)*EdgeInverseLength",
    )
    devsim.edge_model(
        device=device, region=region, name="ElectricField:Potential@n0", equation="EdgeInverseLength"
    )
    devsim.edge_model(
        device=device, region=region, name="ElectricField:Potential@n1", equation="-EdgeInverseLength"
    )
    devsim.edge_model(
        device=device, region=region, name="PotentialEdgeFlux", equation="Permittivity*ElectricField"
    )
    devsim.edge_model(
        device=device,
        region=region,
        name="PotentialEdgeFlux:Potential@n0",
        equation="Permittivity*ElectricField:Potential@n0",
    )
    devsim.edge_model(
        device=device,
        region=region,
        name="PotentialEdgeFlux:Potential@n1",
        equation="Permittivity*ElectricField:Potential@n1",
    )
    devsim.equation(
        device=device,
        region=region,
        name="PotentialEquation",
        variable_name="Potential",
        node_model="PotentialIntrinsicCharge",
        edge_model="PotentialEdgeFlux",
        variable_update="log_damp",
    )


def _setup_devsim_dd_equations(device: str, region: str) -> None:
    """Switch PotentialEquation to full carrier density and add SG Electron/Hole Continuity + SRH."""
    devsim.node_solution(device=device, region=region, name="Electrons")
    devsim.node_solution(device=device, region=region, name="Holes")
    devsim.edge_from_node_model(device=device, region=region, node_model="Electrons")
    devsim.edge_from_node_model(device=device, region=region, node_model="Holes")

    devsim.set_node_values(
        device=device, region=region, name="Electrons", init_from="IntrinsicElectrons"
    )
    devsim.set_node_values(
        device=device, region=region, name="Holes", init_from="IntrinsicHoles"
    )

    # Full Poisson charge
    devsim.node_model(
        device=device,
        region=region,
        name="PotentialNodeCharge",
        equation="-ElectronCharge*(Holes - Electrons + NetDoping)",
    )
    devsim.node_model(
        device=device, region=region, name="PotentialNodeCharge:Electrons", equation="ElectronCharge"
    )
    devsim.node_model(
        device=device, region=region, name="PotentialNodeCharge:Holes", equation="-ElectronCharge"
    )
    devsim.delete_equation(device=device, region=region, name="PotentialEquation")
    devsim.equation(
        device=device,
        region=region,
        name="PotentialEquation",
        variable_name="Potential",
        node_model="PotentialNodeCharge",
        edge_model="PotentialEdgeFlux",
        variable_update="log_damp",
    )

    # Scharfetter-Gummel edge currents
    devsim.edge_model(
        device=device, region=region, name="vdiff", equation="(Potential@n0 - Potential@n1)/V_t"
    )
    devsim.edge_model(device=device, region=region, name="vdiff:Potential@n0", equation="1/V_t")
    devsim.edge_model(device=device, region=region, name="vdiff:Potential@n1", equation="-1/V_t")
    devsim.edge_model(device=device, region=region, name="Bern01", equation="B(vdiff)")
    devsim.edge_model(device=device, region=region, name="Bern01:Potential@n0", equation="dBdx(vdiff)*vdiff:Potential@n0")
    devsim.edge_model(device=device, region=region, name="Bern01:Potential@n1", equation="dBdx(vdiff)*vdiff:Potential@n1")
    devsim.edge_model(device=device, region=region, name="Bern10", equation="B(-vdiff)")
    devsim.edge_model(device=device, region=region, name="Bern10:Potential@n0", equation="-dBdx(-vdiff)*vdiff:Potential@n0")
    devsim.edge_model(device=device, region=region, name="Bern10:Potential@n1", equation="-dBdx(-vdiff)*vdiff:Potential@n1")

    devsim.edge_model(
        device=device,
        region=region,
        name="ElectronCurrent",
        equation="ElectronCharge*mu_n*EdgeInverseLength*V_t*(Electrons@n1*Bern10 - Electrons@n0*Bern01)",
    )
    for var in ("Electrons@n0", "Electrons@n1", "Potential@n0", "Potential@n1"):
        devsim.edge_model(
            device=device,
            region=region,
            name=f"ElectronCurrent:{var}",
            equation=f"diff(ElectronCharge*mu_n*EdgeInverseLength*V_t*(Electrons@n1*Bern10 - Electrons@n0*Bern01), {var})",
        )

    devsim.edge_model(
        device=device,
        region=region,
        name="HoleCurrent",
        equation="-ElectronCharge*mu_p*EdgeInverseLength*V_t*(Holes@n1*Bern01 - Holes@n0*Bern10)",
    )
    for var in ("Holes@n0", "Holes@n1", "Potential@n0", "Potential@n1"):
        devsim.edge_model(
            device=device,
            region=region,
            name=f"HoleCurrent:{var}",
            equation=f"diff(-ElectronCharge*mu_p*EdgeInverseLength*V_t*(Holes@n1*Bern01 - Holes@n0*Bern10), {var})",
        )

    # SRH recombination
    devsim.node_model(
        device=device,
        region=region,
        name="USRH",
        equation="(Electrons*Holes - n_i^2)/(taup*(Electrons + n_i) + taun*(Holes + n_i))",
    )
    devsim.node_model(
        device=device,
        region=region,
        name="ElectronGeneration",
        equation="-ElectronCharge*USRH",
    )
    devsim.node_model(
        device=device,
        region=region,
        name="HoleGeneration",
        equation="ElectronCharge*USRH",
    )
    for name, expr in [
        ("ElectronGeneration", "-ElectronCharge*(Electrons*Holes - n_i^2)/(taup*(Electrons + n_i) + taun*(Holes + n_i))"),
        ("HoleGeneration", "ElectronCharge*(Electrons*Holes - n_i^2)/(taup*(Electrons + n_i) + taun*(Holes + n_i))"),
    ]:
        for var in ("Electrons", "Holes"):
            devsim.node_model(device=device, region=region, name=f"{name}:{var}", equation=f"diff({expr}, {var})")

    devsim.equation(
        device=device,
        region=region,
        name="ElectronContinuityEquation",
        variable_name="Electrons",
        edge_model="ElectronCurrent",
        node_model="ElectronGeneration",
        variable_update="positive",
    )
    devsim.equation(
        device=device,
        region=region,
        name="HoleContinuityEquation",
        variable_name="Holes",
        edge_model="HoleCurrent",
        node_model="HoleGeneration",
        variable_update="positive",
    )


def _setup_devsim_ohmic_contact(device: str, region: str, contact: str, dd: bool = False) -> None:
    bias_name = f"{contact}_bias"
    devsim.set_parameter(device=device, name=bias_name, value=0.0)
    devsim.contact_node_model(
        device=device,
        contact=contact,
        name=f"{contact}_bc",
        equation=f"Potential - V_t*asinh(NetDoping/(2*n_i)) - {bias_name}",
    )
    devsim.contact_node_model(device=device, contact=contact, name=f"{contact}_bc:Potential", equation="1")
    devsim.contact_equation(
        device=device,
        contact=contact,
        name="PotentialEquation",
        node_model=f"{contact}_bc",
    )
    if dd:
        devsim.contact_node_model(
            device=device,
            contact=contact,
            name=f"{contact}_n_bc",
            equation="Electrons - ifelse(NetDoping >= 0, 0.5*(NetDoping + ((NetDoping^2 + 4*n_i^2)^0.5)), n_i^2/(0.5*(abs(NetDoping) + ((NetDoping^2 + 4*n_i^2)^0.5))))",
        )
        devsim.contact_node_model(device=device, contact=contact, name=f"{contact}_n_bc:Electrons", equation="1")
        devsim.contact_node_model(
            device=device,
            contact=contact,
            name=f"{contact}_p_bc",
            equation="Holes - ifelse(NetDoping < 0, 0.5*(-NetDoping + ((NetDoping^2 + 4*n_i^2)^0.5)), n_i^2/(0.5*(abs(NetDoping) + ((NetDoping^2 + 4*n_i^2)^0.5))))",
        )
        devsim.contact_node_model(device=device, contact=contact, name=f"{contact}_p_bc:Holes", equation="1")
        devsim.contact_equation(
            device=device,
            contact=contact,
            name="ElectronContinuityEquation",
            node_model=f"{contact}_n_bc",
            edge_current_model="ElectronCurrent",
        )
        devsim.contact_equation(
            device=device,
            contact=contact,
            name="HoleContinuityEquation",
            node_model=f"{contact}_p_bc",
            edge_current_model="HoleCurrent",
        )


def run_devsim_pn_diode_2d(mesh, mat: MaterialParams, va_values: np.ndarray) -> np.ndarray:
    """Run DEVSIM 2D PN diode on the exact same x, y mesh coordinates and parameters."""
    dev = "pn2d"
    if dev in devsim.get_device_list():
        devsim.delete_device(device=dev)
    devsim.create_2d_mesh(mesh=dev)
    pad = 1e-6
    devsim.add_2d_mesh_line(mesh=dev, dir="x", pos=float(mesh.x[0]) - pad, ps=pad)
    for xv in mesh.x:
        devsim.add_2d_mesh_line(mesh=dev, dir="x", pos=float(xv), ps=1.0)
    devsim.add_2d_mesh_line(mesh=dev, dir="x", pos=float(mesh.x[-1]) + pad, ps=pad)
    for yv in mesh.y:
        devsim.add_2d_mesh_line(mesh=dev, dir="y", pos=float(yv), ps=1.0)
    devsim.add_2d_region(mesh=dev, material="Silicon", region="si", xl=float(mesh.x[0]), xh=float(mesh.x[-1]), yl=float(mesh.y[0]), yh=float(mesh.y[-1]))
    devsim.add_2d_region(mesh=dev, material="metal", region="m_anode", xl=float(mesh.x[0]) - pad, xh=float(mesh.x[0]), yl=float(mesh.y[0]), yh=float(mesh.y[-1]))
    devsim.add_2d_region(mesh=dev, material="metal", region="m_cathode", xl=float(mesh.x[-1]), xh=float(mesh.x[-1]) + pad, yl=float(mesh.y[0]), yh=float(mesh.y[-1]))
    devsim.add_2d_contact(mesh=dev, name="anode", region="si", material="metal", xl=float(mesh.x[0]), xh=float(mesh.x[0]), yl=float(mesh.y[0]), yh=float(mesh.y[-1]), bloat=1e-10)
    devsim.add_2d_contact(mesh=dev, name="cathode", region="si", material="metal", xl=float(mesh.x[-1]), xh=float(mesh.x[-1]), yl=float(mesh.y[0]), yh=float(mesh.y[-1]), bloat=1e-10)
    devsim.finalize_mesh(mesh=dev)
    devsim.create_device(mesh=dev, device=dev)

    # Set exact same NetDoping values per node
    xs = np.array(devsim.get_node_model_values(device=dev, region="si", name="x"))
    xj = 1.0e-4
    Na = 1.0e16
    Nd = 1.0e16
    net_dop = np.where(xs < xj - 1e-12, -Na, np.where(xs > xj + 1e-12, Nd, 0.5 * (Nd - Na)))
    devsim.node_solution(device=dev, region="si", name="NetDoping")
    devsim.set_node_values(device=dev, region="si", name="NetDoping", values=net_dop.tolist())

    _setup_devsim_si_physics(dev, "si", mat, mat.mu_n0, mat.mu_p0)
    _setup_devsim_ohmic_contact(dev, "si", "anode", dd=False)
    _setup_devsim_ohmic_contact(dev, "si", "cathode", dd=False)
    devsim.solve(type="dc", absolute_error=1e-10, relative_error=1e-6, maximum_iterations=40)

    _setup_devsim_dd_equations(dev, "si")
    _setup_devsim_ohmic_contact(dev, "si", "anode", dd=True)
    _setup_devsim_ohmic_contact(dev, "si", "cathode", dd=True)
    devsim.solve(type="dc", absolute_error=1e8, relative_error=1e-6, maximum_iterations=40)

    currents = []
    # Sweep negative from 0, then positive from 0 for smooth continuation
    neg_idx = np.where(va_values < 0.0)[0][::-1]
    pos_idx = np.where(va_values >= 0.0)[0]
    i_out = np.zeros_like(va_values)

    for idx in neg_idx:
        devsim.set_parameter(device=dev, name="anode_bias", value=float(va_values[idx]))
        devsim.solve(type="dc", absolute_error=1e8, relative_error=1e-6, maximum_iterations=50)
        ie = devsim.get_contact_current(device=dev, contact="anode", equation="ElectronContinuityEquation")
        ih = devsim.get_contact_current(device=dev, contact="anode", equation="HoleContinuityEquation")
        i_out[idx] = ie + ih

    # Return to 0 and sweep positive
    devsim.set_parameter(device=dev, name="anode_bias", value=0.0)
    devsim.solve(type="dc", absolute_error=1e8, relative_error=1e-6, maximum_iterations=40)
    for idx in pos_idx:
        devsim.set_parameter(device=dev, name="anode_bias", value=float(va_values[idx]))
        devsim.solve(type="dc", absolute_error=1e8, relative_error=1e-6, maximum_iterations=50)
        ie = devsim.get_contact_current(device=dev, contact="anode", equation="ElectronContinuityEquation")
        ih = devsim.get_contact_current(device=dev, contact="anode", equation="HoleContinuityEquation")
        i_out[idx] = ie + ih

    devsim.delete_device(device=dev)
    devsim.delete_mesh(mesh=dev)
    return i_out


def run_devsim_mosfet_2d(
    mesh,
    mat: MaterialParams,
    vg_sweep: np.ndarray,
    vd_lin: float,
    vd_sweep: np.ndarray,
    vg_curves: list[float],
    L_sd_cm: float,
    L_g_cm: float,
    H_si_cm: float,
    xj_cm: float,
    Na_sub: float,
    Nd_sd: float,
    wf_shift: float,
) -> tuple[np.ndarray, dict[float, np.ndarray]]:
    """Run DEVSIM 2D planar n-MOSFET on the exact same mesh, doping, and constant mobility."""
    dev = "mos2d"
    if dev in devsim.get_device_list():
        devsim.delete_device(device=dev)
    devsim.create_2d_mesh(mesh=dev)
    pad = 1e-6
    L_tot = float(mesh.x[-1])
    y_top = float(mesh.y[-1])
    for xv in mesh.x:
        devsim.add_2d_mesh_line(mesh=dev, dir="x", pos=float(xv), ps=1.0)
    devsim.add_2d_mesh_line(mesh=dev, dir="y", pos=-pad, ps=pad)
    for yv in mesh.y:
        devsim.add_2d_mesh_line(mesh=dev, dir="y", pos=float(yv), ps=1.0)
    devsim.add_2d_mesh_line(mesh=dev, dir="y", pos=y_top + pad, ps=pad)

    # Find exact x coordinates for source/drain top contacts matching SimTCAD
    x_src_end = float(mesh.x[mesh.x <= 0.6 * L_sd_cm + 1e-12][-1])
    x_drn_start = float(mesh.x[mesh.x >= L_tot - 0.6 * L_sd_cm - 1e-12][0])

    devsim.add_2d_region(mesh=dev, material="Silicon", region="si", xl=0.0, xh=L_tot, yl=0.0, yh=H_si_cm)
    devsim.add_2d_region(mesh=dev, material="Oxide", region="ox", xl=x_src_end, xh=x_drn_start, yl=H_si_cm, yh=y_top)
    devsim.add_2d_region(mesh=dev, material="metal", region="m_src", xl=0.0, xh=x_src_end, yl=H_si_cm, yh=y_top)
    devsim.add_2d_region(mesh=dev, material="metal", region="m_drn", xl=x_drn_start, xh=L_tot, yl=H_si_cm, yh=y_top)
    devsim.add_2d_region(mesh=dev, material="metal", region="m_bulk", xl=0.0, xh=L_tot, yl=-pad, yh=0.0)
    devsim.add_2d_region(mesh=dev, material="metal", region="m_gate", xl=L_sd_cm, xh=L_sd_cm + L_g_cm, yl=y_top, yh=y_top + pad)
    devsim.add_2d_interface(mesh=dev, name="si_ox", region0="si", region1="ox")

    devsim.add_2d_contact(
        mesh=dev, name="source", region="si", material="metal", xl=0.0, xh=x_src_end, yl=H_si_cm, yh=H_si_cm, bloat=1e-10
    )
    devsim.add_2d_contact(
        mesh=dev, name="drain", region="si", material="metal", xl=x_drn_start, xh=L_tot, yl=H_si_cm, yh=H_si_cm, bloat=1e-10
    )
    devsim.add_2d_contact(
        mesh=dev, name="bulk", region="si", material="metal", xl=0.0, xh=L_tot, yl=0.0, yh=0.0, bloat=1e-10
    )
    devsim.add_2d_contact(
        mesh=dev, name="gate", region="ox", material="metal", xl=L_sd_cm, xh=L_sd_cm + L_g_cm, yl=y_top, yh=y_top, bloat=1e-10
    )
    devsim.finalize_mesh(mesh=dev)
    devsim.create_device(mesh=dev, device=dev)

    # Box S/D doping matching SimTCAD
    xs = np.array(devsim.get_node_model_values(device=dev, region="si", name="x"))
    ys = np.array(devsim.get_node_model_values(device=dev, region="si", name="y"))
    depth = H_si_cm - ys
    in_src = (xs <= L_sd_cm + 1e-12) & (depth >= -1e-12) & (depth <= xj_cm + 1e-12)
    in_drn = (xs >= L_sd_cm + L_g_cm - 1e-12) & (depth >= -1e-12) & (depth <= xj_cm + 1e-12)
    net_dop = np.where(in_src | in_drn, Nd_sd - Na_sub, -Na_sub)
    devsim.node_solution(device=dev, region="si", name="NetDoping")
    devsim.set_node_values(device=dev, region="si", name="NetDoping", values=net_dop.tolist())

    # Oxide Poisson
    devsim.set_parameter(device=dev, region="ox", name="Permittivity", value=mat.eps_ox)
    devsim.node_solution(device=dev, region="ox", name="Potential")
    devsim.edge_from_node_model(device=dev, region="ox", node_model="Potential")
    devsim.edge_model(device=dev, region="ox", name="ElectricField", equation="(Potential@n0 - Potential@n1)*EdgeInverseLength")
    devsim.edge_model(device=dev, region="ox", name="ElectricField:Potential@n0", equation="EdgeInverseLength")
    devsim.edge_model(device=dev, region="ox", name="ElectricField:Potential@n1", equation="-EdgeInverseLength")
    devsim.edge_model(device=dev, region="ox", name="PotentialEdgeFlux", equation="Permittivity*ElectricField")
    devsim.edge_model(device=dev, region="ox", name="PotentialEdgeFlux:Potential@n0", equation="Permittivity*ElectricField:Potential@n0")
    devsim.edge_model(device=dev, region="ox", name="PotentialEdgeFlux:Potential@n1", equation="Permittivity*ElectricField:Potential@n1")
    devsim.equation(
        device=device if False else dev,
        region="ox",
        name="PotentialEquation",
        variable_name="Potential",
        edge_model="PotentialEdgeFlux",
        variable_update="default",
    )

    # Gate contact BC: Potential = gate_bias - wf_shift
    devsim.set_parameter(device=dev, name="gate_bias", value=0.0)
    devsim.set_parameter(device=dev, name="wf_shift", value=wf_shift)
    devsim.contact_node_model(device=dev, contact="gate", name="gate_bc", equation="Potential - gate_bias + wf_shift")
    devsim.contact_node_model(device=dev, contact="gate", name="gate_bc:Potential", equation="1")
    devsim.contact_equation(device=dev, contact="gate", name="PotentialEquation", node_model="gate_bc")

    # Si physics + Si/Ox interface continuity
    _setup_devsim_si_physics(dev, "si", mat, mat.mu_n0, mat.mu_p0)
    for c in ("source", "drain", "bulk"):
        _setup_devsim_ohmic_contact(dev, "si", c, dd=False)

    devsim.interface_model(device=dev, interface="si_ox", name="continuousPotential", equation="Potential@r0 - Potential@r1")
    devsim.interface_model(device=dev, interface="si_ox", name="continuousPotential:Potential@r0", equation="1")
    devsim.interface_model(device=dev, interface="si_ox", name="continuousPotential:Potential@r1", equation="-1")
    devsim.interface_equation(
        device=dev,
        interface="si_ox",
        name="PotentialEquation",
        interface_model="continuousPotential",
        type="continuous",
    )

    devsim.solve(type="dc", absolute_error=1e-10, relative_error=1e-6, maximum_iterations=50)

    _setup_devsim_dd_equations(dev, "si")
    for c in ("source", "drain", "bulk"):
        _setup_devsim_ohmic_contact(dev, "si", c, dd=True)
    devsim.solve(type="dc", absolute_error=1e8, relative_error=1e-6, maximum_iterations=50)

    # 1) Transfer curve Id-Vg at Vd = vd_lin
    devsim.set_parameter(device=dev, name="drain_bias", value=vd_lin)
    devsim.solve(type="dc", absolute_error=1e8, relative_error=1e-6, maximum_iterations=50)
    id_vg = np.zeros_like(vg_sweep)
    for i, vg in enumerate(vg_sweep):
        devsim.set_parameter(device=dev, name="gate_bias", value=float(vg))
        devsim.solve(type="dc", absolute_error=1e8, relative_error=1e-6, maximum_iterations=60)
        ie = devsim.get_contact_current(device=dev, contact="drain", equation="ElectronContinuityEquation")
        ih = devsim.get_contact_current(device=dev, contact="drain", equation="HoleContinuityEquation")
        id_vg[i] = abs(ie + ih)

    # 2) Output curves Id-Vd at each Vg in vg_curves
    id_vd_curves: dict[float, np.ndarray] = {}
    for vg_target in vg_curves:
        # Reset drain to 0, set gate to vg_target
        devsim.set_parameter(device=dev, name="drain_bias", value=0.0)
        devsim.set_parameter(device=dev, name="gate_bias", value=float(vg_target))
        devsim.solve(type="dc", absolute_error=1e8, relative_error=1e-6, maximum_iterations=60)
        arr = np.zeros_like(vd_sweep)
        for j, vd in enumerate(vd_sweep):
            devsim.set_parameter(device=dev, name="drain_bias", value=float(vd))
            devsim.solve(type="dc", absolute_error=1e8, relative_error=1e-6, maximum_iterations=60)
            ie = devsim.get_contact_current(device=dev, contact="drain", equation="ElectronContinuityEquation")
            ih = devsim.get_contact_current(device=dev, contact="drain", equation="HoleContinuityEquation")
            arr[j] = abs(ie + ih)
        id_vd_curves[vg_target] = arr

    devsim.delete_device(device=dev)
    devsim.delete_mesh(mesh=dev)
    return id_vg, id_vd_curves


def main() -> None:
    out_dir = Path("results/validation")
    out_dir.mkdir(parents=True, exist_ok=True)
    mat = MaterialParams(mu_n0=1000.0, mu_p0=400.0, tau_n=1e-7, tau_p=1e-7)

    # === 1. 2D PN DIODE VALIDATION ===
    t0 = time.perf_counter()
    mesh_d = build_pn_diode_2d(length_um=2.0, height_um=0.5, junction_um=1.0, Na=1e16, Nd=1e16, nx_half=35, ny=5)
    va = np.linspace(-0.5, 0.7, 25)
    sol_d = DeviceSolver2D(mesh_d, mat, SolverConfig(mobility_model="constant", enable_srh=True))
    res_d = sol_d.sweep_bias("anode", va, reset_equilibrium=True)
    i_ot_d = np.array([r.currents["anode"] for r in res_d])
    t_diode_ot = time.perf_counter() - t0

    i_ds_d = run_devsim_pn_diode_2d(mesh_d, mat, va)
    area_cm2 = 0.5e-4 * 1.0  # H * W
    i_sh_d = shockley_diode_current(va, 1e16, 1e16, 1.0e-4, 1.0e-4, area_cm2, mat=mat)

    # Relative error vs DEVSIM on forward/reverse nonzero points (|Va| >= 0.05)
    nz = np.abs(va) >= 0.05
    rel_err_d = np.abs(i_ot_d[nz] - i_ds_d[nz]) / np.maximum(np.abs(i_ds_d[nz]), 1e-30)
    fwd_low = (va >= 0.15) & (va <= 0.55)
    n_ot, i0_ot = extract_diode_ideality(va, np.abs(i_ot_d), mat=mat)
    n_ds, i0_ds = extract_diode_ideality(va, np.abs(i_ds_d), mat=mat)

    fig1 = plot_diode_validation(va, i_ot_d, i_ds_d, i_sh_d, out_dir / "fig1_pn_diode_iv.png")
    fig2 = plot_band_diagram_1d(
        res_d[int(np.argmin(np.abs(va - 0.5)))],
        out_dir / "fig2_pn_diode_bands.png",
        mat=mat,
        title="2D PN Diode Band Diagram ($V_a = 0.5$ V)",
    )

    # === 2. 2D LONG-CHANNEL MOSFET VALIDATION ===
    t1 = time.perf_counter()
    L_g_um, L_sd_um, H_si_um, t_ox_nm, xj_um = 1.0, 0.5, 0.8, 15.0, 0.15
    Na_sub, Nd_sd, wf_shift = 1e17, 1e19, -0.56
    mesh_m = build_mosfet_2d(
        L_gate_um=L_g_um,
        L_sd_um=L_sd_um,
        H_si_um=H_si_um,
        t_ox_nm=t_ox_nm,
        xj_um=xj_um,
        Na_sub=Na_sub,
        Nd_sd=Nd_sd,
        workfunction_shift=wf_shift,
        nx_sd=10,
        nx_ch=24,
        ny_si_surf=14,
        ny_si_bulk=8,
        ny_ox=4,
    )
    sol_m = DeviceSolver2D(mesh_m, mat, SolverConfig(mobility_model="constant", enable_srh=True))
    sol_m.solve_equilibrium()
    vd_lin = 0.05
    sol_m.solve_bias({"drain": vd_lin})
    vg_sweep = np.linspace(0.0, 2.0, 21)
    res_m_vg = sol_m.sweep_bias("gate", vg_sweep, fixed_biases={"drain": vd_lin})
    id_ot_vg = np.abs(np.array([r.currents["drain"] for r in res_m_vg]))

    vd_sweep = np.linspace(0.0, 1.5, 16)
    vg_curves = [1.0, 1.5, 2.0]
    id_ot_vd: dict[float, np.ndarray] = {}
    last_on_state = None
    for vg_val in vg_curves:
        sol_m.solve_equilibrium()
        # Ramp gate smoothly to vg_val at Vd=0
        for v_step in np.linspace(0.0, vg_val, 6)[1:]:
            sol_m.solve_bias({"gate": float(v_step), "drain": 0.0})
        res_vd = sol_m.sweep_bias("drain", vd_sweep, fixed_biases={"gate": vg_val})
        id_ot_vd[vg_val] = np.abs(np.array([r.currents["drain"] for r in res_vd]))
        last_on_state = res_vd[-1]
    t_mos_ot = time.perf_counter() - t1

    id_ds_vg, id_ds_vd = run_devsim_mosfet_2d(
        mesh_m,
        mat,
        vg_sweep,
        vd_lin,
        vd_sweep,
        vg_curves,
        L_sd_um * 1e-4,
        L_g_um * 1e-4,
        H_si_um * 1e-4,
        xj_um * 1e-4,
        Na_sub,
        Nd_sd,
        wf_shift,
    )

    met_ot = extract_mosfet_metrics(vg_sweep, id_ot_vg, vd_lin, W_cm=1.0, L_cm=L_g_um * 1e-4)
    met_ds = extract_mosfet_metrics(vg_sweep, id_ds_vg, vd_lin, W_cm=1.0, L_cm=L_g_um * 1e-4)
    vth_ana = mosfet_analytic_vth(Na_sub, t_ox_nm * 1e-7, wf_shift, mat)

    id_ana_vg = mosfet_square_law(
        vg_sweep, vd_lin, 1.0, L_g_um * 1e-4, t_ox_nm * 1e-7, Na_sub, mat.mu_n0, wf_shift, vth_override=met_ot.vth_extrap, mat=mat
    )
    id_ana_vd = {
        vg_v: mosfet_square_law(
            vg_v, vd_sweep, 1.0, L_g_um * 1e-4, t_ox_nm * 1e-7, Na_sub, mat.mu_n0, wf_shift, vth_override=met_ot.vth_extrap, mat=mat
        )
        for vg_v in vg_curves
    }

    on_mask = vg_sweep >= 0.8
    rel_err_vg = np.abs(id_ot_vg[on_mask] - id_ds_vg[on_mask]) / np.maximum(id_ds_vg[on_mask], 1e-30)
    vd_nz = vd_sweep >= 0.1
    rel_err_vd_all = np.concatenate(
        [np.abs(id_ot_vd[v][vd_nz] - id_ds_vd[v][vd_nz]) / np.maximum(id_ds_vd[v][vd_nz], 1e-30) for v in vg_curves]
    )

    fig3 = plot_mosfet_transfer_validation(vg_sweep, id_ot_vg, id_ds_vg, id_ana_vg, vd_lin, out_dir / "fig3_mosfet_id_vg.png")
    fig4 = plot_mosfet_output_validation(vd_sweep, id_ot_vd, id_ds_vd, id_ana_vd, out_dir / "fig4_mosfet_id_vd.png")
    fig5 = plot_field_map_2d(
        last_on_state,
        out_dir / "fig5_mosfet_2d_fields.png",
        title="2D n-MOSFET ($V_{gs}=2.0$ V, $V_{ds}=1.5$ V)",
    )

    summary = {
        "devsim_version": devsim.get_parameter(name="info")["version"],
        "pn_diode": {
            "simtcad_time_s": round(t_diode_ot, 3),
            "all_converged": all(r.converged for r in res_d),
            "ideality_simtcad": round(n_ot, 4),
            "ideality_devsim": round(n_ds, 4),
            "I_0p6V_simtcad": float(i_ot_d[int(np.argmin(np.abs(va - 0.6)))]),
            "I_0p6V_devsim": float(i_ds_d[int(np.argmin(np.abs(va - 0.6)))]),
            "I_0p6V_shockley": float(i_sh_d[int(np.argmin(np.abs(va - 0.6)))]),
            "mean_rel_err_vs_devsim_pct": round(float(np.mean(rel_err_d) * 100.0), 4),
            "max_rel_err_vs_devsim_pct": round(float(np.max(rel_err_d) * 100.0), 4),
        },
        "mosfet": {
            "simtcad_time_s": round(t_mos_ot, 3),
            "vth_simtcad_V": round(met_ot.vth_extrap, 4),
            "vth_devsim_V": round(met_ds.vth_extrap, 4),
            "vth_analytic_V": round(vth_ana, 4),
            "vth_diff_vs_devsim_mV": round(abs(met_ot.vth_extrap - met_ds.vth_extrap) * 1000.0, 2),
            "ss_simtcad_mV_dec": round(met_ot.ss_mv_dec, 2),
            "ss_devsim_mV_dec": round(met_ds.ss_mv_dec, 2),
            "id_vg_mean_rel_err_vs_devsim_pct": round(float(np.mean(rel_err_vg) * 100.0), 4),
            "id_vg_max_rel_err_vs_devsim_pct": round(float(np.max(rel_err_vg) * 100.0), 4),
            "id_vd_mean_rel_err_vs_devsim_pct": round(float(np.mean(rel_err_vd_all) * 100.0), 4),
            "id_vd_max_rel_err_vs_devsim_pct": round(float(np.max(rel_err_vd_all) * 100.0), 4),
        },
        "figures": [str(fig1), str(fig2), str(fig3), str(fig4), str(fig5)],
    }

    (out_dir / "validation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
