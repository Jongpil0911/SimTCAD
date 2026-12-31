"""Optional DEVSIM cross-check backend (lazy-imported only when devsim is installed).

SPDX-License-Identifier: Apache-2.0

Wraps the open-source DEVSIM Python package (Copyright 2013--2026 DEVSIM LLC,
Apache-2.0, https://github.com/devsim/devsim) to cross-check SimTCAD's 1D/2D
PN diode solutions on identical geometry, doping, mobility, and SRH parameters.

Note:
  Solver-to-solver cross-checks are NOT literature validation. Always keep
  cross-check results clearly labeled as solver comparison rather than measured
  literature benchmarks.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


def is_devsim_available() -> bool:
    """Return True if the optional devsim Python package can be imported."""
    try:
        import devsim  # noqa: F401
        return True
    except ImportError:
        return False


@dataclass
class DevsimDiodeCrossCheck:
    """I-V result returned by the optional DEVSIM 1D diode cross-check."""

    biases_V: np.ndarray
    currents_A_cm2: np.ndarray
    Vbi_V: float
    converged: list[bool]


def run_devsim_pn_diode_1d(
    L_cm: float,
    Na_cm3: float,
    Nd_cm3: float,
    biases_V: list[float] | np.ndarray,
    *,
    n_points: int = 81,
    mu_n: float = 1417.0,
    mu_p: float = 470.5,
    ni: float = 1.0e10,
    tau_n: float = 1.0e-7,
    tau_p: float = 1.0e-7,
    eps_r: float = 11.7,
    T: float = 300.0,
) -> DevsimDiodeCrossCheck:
    """Run a 1D Silicon PN diode in DEVSIM for solver cross-checking.

    Raises ImportError if devsim is not installed.
    """
    import devsim  # type: ignore[import-not-found]
    from devsim.python_packages import simple_physics  # type: ignore[import-not-found]

    dev = "simtcad_xcheck_diode"
    reg = "Silicon"
    msh = "simtcad_xcheck_mesh"

    # Clean up any prior run in this process
    if dev in devsim.get_device_list():
        devsim.delete_device(device=dev)
    if msh in devsim.get_mesh_list():
        devsim.delete_mesh(mesh=msh)

    devsim.create_1d_mesh(mesh=msh)
    ps = L_cm / float(n_points - 1)
    devsim.add_1d_mesh_line(mesh=msh, pos=0.0, ps=ps, tag="anode")
    devsim.add_1d_mesh_line(mesh=msh, pos=0.5 * L_cm, ps=ps * 0.5)
    devsim.add_1d_mesh_line(mesh=msh, pos=L_cm, ps=ps, tag="cathode")
    devsim.add_1d_contact(mesh=msh, name="anode", tag="anode", material="metal")
    devsim.add_1d_contact(mesh=msh, name="cathode", tag="cathode", material="metal")
    devsim.add_1d_region(mesh=msh, material="Silicon", region=reg, tag1="anode", tag2="cathode")
    devsim.finalize_mesh(mesh=msh)
    devsim.create_device(mesh=msh, device=dev)

    # Set identical physical parameters to SimTCAD
    simple_physics.SetSiliconParameters(dev, reg, T)
    eps0 = 8.854187817e-14
    devsim.set_parameter(device=dev, region=reg, name="Permittivity", value=eps_r * eps0)
    devsim.set_parameter(device=dev, region=reg, name="n_i", value=ni)
    devsim.set_parameter(device=dev, region=reg, name="mu_n", value=mu_n)
    devsim.set_parameter(device=dev, region=reg, name="mu_p", value=mu_p)
    devsim.set_parameter(device=dev, region=reg, name="taun", value=tau_n)
    devsim.set_parameter(device=dev, region=reg, name="taup", value=tau_p)
    devsim.set_parameter(device=dev, region=reg, name="n1", value=ni)
    devsim.set_parameter(device=dev, region=reg, name="p1", value=ni)

    # Step junction doping at x = L/2
    devsim.node_model(device=dev, region=reg, name="Acceptors", equation=f"{Na_cm3:.12e}*step({0.5 * L_cm:.12e}-x)")
    devsim.node_model(device=dev, region=reg, name="Donors", equation=f"{Nd_cm3:.12e}*step(x-{0.5 * L_cm:.12e})")
    devsim.node_model(device=dev, region=reg, name="NetDoping", equation="Donors-Acceptors")

    # Equilibrium Poisson
    simple_physics.CreateSolution(dev, reg, "Potential")
    simple_physics.CreateSiliconPotentialOnly(dev, reg)
    for c in ("anode", "cathode"):
        devsim.set_parameter(device=dev, name=simple_physics.GetContactBiasName(c), value=0.0)
        simple_physics.CreateSiliconPotentialOnlyContact(dev, reg, c)
    devsim.solve(type="dc", absolute_error=1.0, relative_error=1e-12, maximum_iterations=50)

    psi_eq = np.asarray(devsim.get_node_model_values(device=dev, region=reg, name="Potential"), dtype=np.float64)
    vbi = float(np.max(psi_eq) - np.min(psi_eq))

    # Full Drift-Diffusion + SRH
    simple_physics.CreateSolution(dev, reg, "Electrons")
    simple_physics.CreateSolution(dev, reg, "Holes")
    devsim.set_node_values(device=dev, region=reg, name="Electrons", init_from="IntrinsicElectrons")
    devsim.set_node_values(device=dev, region=reg, name="Holes", init_from="IntrinsicHoles")
    simple_physics.CreateSiliconDriftDiffusion(dev, reg, mu_n="mu_n", mu_p="mu_p")
    for c in ("anode", "cathode"):
        simple_physics.CreateSiliconDriftDiffusionAtContact(dev, reg, c)

    devsim.solve(type="dc", absolute_error=1e10, relative_error=1e-10, maximum_iterations=50)

    bias_arr = np.asarray(biases_V, dtype=np.float64)
    currents = np.zeros_like(bias_arr)
    convs: list[bool] = []
    cur_v = 0.0
    for idx, v_target in enumerate(bias_arr):
        # Ramp in <= 0.1 V steps for robust convergence
        n_steps = max(1, int(np.ceil(abs(float(v_target) - cur_v) / 0.1)))
        ok = True
        for s in range(1, n_steps + 1):
            vs = cur_v + (float(v_target) - cur_v) * (s / n_steps)
            devsim.set_parameter(device=dev, name=simple_physics.GetContactBiasName("anode"), value=vs)
            try:
                devsim.solve(type="dc", absolute_error=1e10, relative_error=1e-10, maximum_iterations=50)
            except devsim.error:
                ok = False
                break
        cur_v = float(v_target)
        convs.append(ok)
        if ok:
            e_curr = devsim.get_contact_current(device=dev, contact="anode", equation="ElectronContinuityEquation")
            h_curr = devsim.get_contact_current(device=dev, contact="anode", equation="HoleContinuityEquation")
            currents[idx] = float(e_curr + h_curr)
        else:
            currents[idx] = np.nan

    devsim.delete_device(device=dev)
    devsim.delete_mesh(mesh=msh)
    return DevsimDiodeCrossCheck(biases_V=bias_arr, currents_A_cm2=currents, Vbi_V=vbi, converged=convs)
