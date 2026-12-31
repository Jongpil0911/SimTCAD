"""LED models: radiative recombination, ABC internal quantum efficiency, droop.

ABC model for a uniform active region with carrier density n (cm^-3):
    R_SRH = A n,   R_rad = B n^2,   R_Auger = C n^3
    IQE(n) = B n^2 / (A n + B n^2 + C n^3)
    J(n)   = q d (A n + B n^2 + C n^3)        (d = active-region thickness)
The IQE maximum occurs at n_peak = sqrt(A / C) (analytic), with
    IQE_max = 1 / (1 + 2 sqrt(A C) / B).
Droop is the fall of IQE for n > n_peak caused by the cubic Auger term.

Radiative coefficients B (literature values, tagged in docs):
    Si   B = 4.73e-15 cm^3/s  (indirect gap; see docs for source)
    GaAs B = 7.2e-10 cm^3/s   (direct gap; typical literature value)
Photon recycling is out of scope.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from simtcad.constants import Q_E
from simtcad.device.physics import auger_recombination, srh_recombination

B_RADIATIVE = {
    "Si": 4.73e-15,
    "GaAs": 7.2e-10,
}

HC_EV_NM = 1239.841984


def radiative_recombination(n, p, B: float, ni: float):
    """Radiative recombination rate B (n p - ni^2) [cm^-3 s^-1] and derivatives."""
    n = np.asarray(n, float)
    p = np.asarray(p, float)
    diff = n * p - ni * ni
    return B * diff, B * p, B * n


def abc_rates(n, A: float, B: float, C: float):
    n = np.asarray(n, float)
    return A * n, B * n**2, C * n**3


def abc_iqe(n, A: float, B: float, C: float):
    rs, rr, ra = abc_rates(n, A, B, C)
    return rr / (rs + rr + ra)


def abc_current_density(n, A: float, B: float, C: float, d_cm: float):
    rs, rr, ra = abc_rates(n, A, B, C)
    return Q_E * d_cm * (rs + rr + ra)


def abc_peak_analytic(A: float, B: float, C: float) -> tuple[float, float]:
    """(n_peak, IQE_max) from d IQE / dn = 0: n_peak = sqrt(A/C)."""
    n_peak = np.sqrt(A / C)
    iqe_max = 1.0 / (1.0 + 2.0 * np.sqrt(A * C) / B)
    return float(n_peak), float(iqe_max)


def abc_iqe_vs_current(J, A: float, B: float, C: float, d_cm: float):
    """IQE at each current density J [A/cm^2] by solving the cubic for n."""
    out = []
    for j in np.atleast_1d(J):
        target = j / (Q_E * d_cm)
        roots = np.roots([C, B, A, -target])
        real = [r.real for r in roots if abs(r.imag) < 1e-6 * max(1.0, abs(r.real)) and r.real > 0]
        n = min(real) if real else np.nan
        out.append(float(abc_iqe(n, A, B, C)))
    return np.array(out)


def emitted_power_density(radiative_rate_integral_cm2: float, photon_energy_eV: float,
                          extraction_efficiency: float = 1.0) -> float:
    """Emitted optical power density [W/cm^2] = eta_ext * h nu * integral(R_rad dx).

    ``radiative_rate_integral_cm2`` is the radiative recombination integrated over
    depth [cm^-2 s^-1].
    """
    return float(extraction_efficiency * photon_energy_eV * Q_E * radiative_rate_integral_cm2)


@dataclass
class LEDOperatingPoint:
    voltage: float
    current_density: float
    iqe: float
    radiative_integral: float
    total_recombination_integral: float
    emitted_power_density: float
    wall_plug_efficiency: float


LED_FORWARD_SWEEP_STATUS = "unvalidated example"


def led_forward_sweep(stack, voltages, B_rad: float, photon_energy_eV: float,
                      extraction_efficiency: float = 1.0, enable_srh=True, enable_auger=True):
    """UNVALIDATED example: Forward-bias LED sweep on the drift-diffusion solar-cell stack.

    Not compared against literature or an analytic reference; do not use its
    output as a validated result.

    IQE = integral(R_rad) / integral(R_SRH + R_Auger + R_rad) over the device.
    Contact recombination (ohmic contacts) is not counted as a loss channel here;
    at high injection in a long diode the contact contribution is small only if
    diffusion lengths are shorter than the device, so treat IQE as an upper bound
    for structures with ohmic end contacts.
    """
    from simtcad.device.solar import SolarCellSimulator, _jdensity
    from simtcad.device.physics import srh_recombination_arrays, auger_recombination_arrays

    sim = SolarCellSimulator(stack, enable_srh=enable_srh, enable_auger=enable_auger, B_rad=B_rad)
    sim.set_illumination(None)
    s = sim.solver
    mesh = sim.mesh
    s.solve_equilibrium({"anode": 0.0, "cathode": 0.0})
    pol = stack.polarity
    mat = stack.material
    # depth weight per x column: control volumes / lateral height
    x = mesh.x
    hx = np.zeros_like(x)
    hx[0] = 0.5 * (x[1] - x[0]); hx[-1] = 0.5 * (x[-1] - x[-2])
    hx[1:-1] = 0.5 * (x[2:] - x[:-2])
    pts = []
    for V in voltages:
        r = s.solve_bias({"anode": pol * float(V), "cathode": 0.0})
        if not r.converged:
            continue
        n = np.asarray(r.n).mean(axis=0)
        p = np.asarray(r.p).mean(axis=0)
        ni = mat.ni
        r_srh = (n * p - ni**2) / (mat.tau_p * (n + ni) + mat.tau_n * (p + ni)) if enable_srh else 0.0
        r_aug = (mat.C_n * n + mat.C_p * p) * (n * p - ni**2) if enable_auger else 0.0
        r_rad = B_rad * (n * p - ni**2)
        I_rad = float(np.sum(r_rad * hx))
        I_tot = float(np.sum((r_srh + r_aug + r_rad) * hx))
        J = pol * _jdensity(r, mesh)
        iqe = I_rad / I_tot if I_tot > 0 else float("nan")
        p_opt = emitted_power_density(I_rad, photon_energy_eV, extraction_efficiency)
        wpe = p_opt / (J * V) if J > 0 and V > 0 else float("nan")
        pts.append(LEDOperatingPoint(float(V), float(J), float(iqe), I_rad, I_tot, p_opt, float(wpe)))
    return pts
