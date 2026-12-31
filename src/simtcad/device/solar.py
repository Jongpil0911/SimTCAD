"""Solar-cell simulation under illumination on the 2D drift-diffusion solver.

A 1D solar-cell stack (depth x, uniform laterally) is mapped onto a thin
quasi-1D strip of the existing 2D Poisson + drift-diffusion solver. Optical
generation G(x) from :mod:`simtcad.device.optics` is added to the continuity
equations through ``DeviceSolver2D.optical_generation``; optional radiative
recombination B (np - ni^2) through ``DeviceSolver2D.radiative_B``.

Sign convention: J is the terminal current density in the generator convention
(positive = power delivered by the cell). Terminal current density is the
contact current divided by the lateral strip height.

Contacts are ohmic, i.e. the minority-carrier density is pinned to equilibrium
at the metal (infinite surface recombination). Passivated / locally contacted
surfaces are not modelled yet, which lowers the predicted performance of
passivated cells; Jsc, FF and efficiency are unvalidated examples.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from simtcad.constants import Q_E, MaterialParams
from simtcad.device import optics
from simtcad.device.solver2d import DeviceSolver2D, SolverConfig
from simtcad.geom.mesh2d import graded_1d, merge_grid_segments
from simtcad.geom import Mesh2D
from simtcad.geom.mesh2d import Contact, RegionType


@dataclass
class SolarCellStack:
    """Layers from the illuminated front: (thickness_um, net doping Nd-Na [cm^-3])."""
    layers: list[tuple[float, float]]
    material: MaterialParams = field(default_factory=MaterialParams)
    optical_material: str = "Si"
    height_um: float = 1.0
    ny: int = 3
    points_per_layer: int = 60

    @property
    def front_is_n(self) -> bool:
        return self.layers[0][1] > 0

    @property
    def polarity(self) -> float:
        """+1 if the front contact is p-type (forward bias = +V on anode), else -1."""
        return -1.0 if self.front_is_n else 1.0

    @property
    def thickness_cm(self) -> float:
        return sum(t for t, _ in self.layers) * 1e-4

    def mesh(self) -> Mesh2D:
        edges = np.concatenate([[0.0], np.cumsum([t * 1e-4 for t, _ in self.layers])])
        segs = []
        for a, b in zip(edges[:-1], edges[1:]):
            left = a + graded_1d(0.0, 0.5 * (b - a), self.points_per_layer // 2, bias=2.5)
            right = b - graded_1d(0.0, 0.5 * (b - a), self.points_per_layer // 2, bias=2.5)[::-1]
            segs.append(np.concatenate([left, right]))
        x = merge_grid_segments(segs)
        y = np.linspace(0.0, self.height_um * 1e-4, self.ny)
        nx, ny_n = x.size, y.size
        X, _ = np.meshgrid(x, y)
        idx = np.clip(np.searchsorted(edges, X, side="right") - 1, 0, len(self.layers) - 1)
        dop = np.array([d for _, d in self.layers])[idx]
        front = np.array([iy * nx for iy in range(ny_n)], dtype=np.int64)
        back = np.array([iy * nx + nx - 1 for iy in range(ny_n)], dtype=np.int64)
        return Mesh2D(
            x=x, y=y,
            cell_region=np.full((ny_n - 1, nx - 1), RegionType.SILICON, dtype=np.int32),
            net_doping=dop, total_doping=np.abs(dop),
            contacts={"anode": Contact(name="anode", kind="ohmic", node_indices=front),
                      "cathode": Contact(name="cathode", kind="ohmic", node_indices=back)},
            width=1.0,
        )


def generation_on_mesh(mesh: Mesh2D, stack: SolarCellStack, **opt) -> tuple[np.ndarray, optics.GenerationProfile]:
    """Beer-Lambert AM1.5G generation mapped to mesh nodes (depth = x)."""
    X, _ = np.meshgrid(mesh.x, mesh.y)
    prof = optics.beer_lambert_generation(mesh.x, stack.optical_material,
                                          thickness_cm=stack.thickness_cm, **opt)
    return np.interp(X.ravel(), prof.x_cm, prof.generation), prof


def _jdensity(res, mesh: Mesh2D) -> float:
    height = float(mesh.y[-1] - mesh.y[0])
    return float(res.currents["anode"]) / height


@dataclass
class SolarIVResult:
    voltage: np.ndarray
    current_density: np.ndarray
    jsc: float
    voc: float
    ff: float
    efficiency: float
    vmp: float
    jmp: float
    p_in: float
    converged: bool


def extract_solar_metrics(V, J, p_in: float = 0.1) -> dict:
    """Jsc, Voc, FF, efficiency from an illuminated J-V curve (generator convention)."""
    V = np.asarray(V, float)
    J = np.asarray(J, float)
    order = np.argsort(V)
    V, J = V[order], J[order]
    jsc = float(np.interp(0.0, V, J))
    voc = float("nan")
    s = np.where((J[:-1] > 0) & (J[1:] <= 0))[0]
    if len(s):
        i = s[0]
        voc = float(V[i] + (V[i + 1] - V[i]) * J[i] / (J[i] - J[i + 1]))
    P = np.where(V >= 0, V * J, -np.inf)
    k = int(np.argmax(P))
    pmax = float(P[k])
    ff = pmax / (voc * jsc) if voc > 0 and jsc > 0 else float("nan")
    return dict(jsc=jsc, voc=voc, ff=ff, efficiency=pmax / p_in, vmp=float(V[k]), jmp=float(J[k]), pmax=pmax)


class SolarCellSimulator:
    def __init__(self, stack: SolarCellStack, enable_srh=True, enable_auger=True, B_rad: float | None = None):
        self.stack = stack
        self.mesh = stack.mesh()
        cfg = SolverConfig(enable_srh=enable_srh, enable_auger=enable_auger)
        self.solver = DeviceSolver2D(self.mesh, mat=stack.material, config=cfg)
        if B_rad:
            self.solver.radiative_B = B_rad
        self.profile = None

    def set_illumination(self, G: np.ndarray | None):
        self.solver.optical_generation = G

    def illuminate_am15g(self, **opt):
        G, prof = generation_on_mesh(self.mesh, self.stack, **opt)
        self.profile = prof
        self.set_illumination(G)
        return prof

    def sweep(self, voltages, p_in: float = 0.1) -> SolarIVResult:
        s = self.solver
        s.solve_equilibrium({"anode": 0.0, "cathode": 0.0})
        Vs, Js, ok_all = [], [], True
        pol = self.stack.polarity
        for V in voltages:
            r = s.solve_bias({"anode": pol * float(V), "cathode": 0.0})
            if not r.converged:
                ok_all = False
                continue
            Vs.append(float(V))
            # generator convention: photocurrent leaves the p contact; the anode
            # current is positive into the device, so flip when the anode is n-type
            Js.append(-pol * _jdensity(r, self.mesh))
        Vs, Js = np.array(Vs), np.array(Js)
        m = extract_solar_metrics(Vs, Js, p_in)
        return SolarIVResult(Vs, Js, m["jsc"], m["voc"], m["ff"], m["efficiency"], m["vmp"], m["jmp"], p_in, ok_all)

    def dark_saturation_current(self, voltages=(0.30, 0.35, 0.40)) -> float:
        """J0 [A/cm^2] from the dark forward IV: J0 = J / (exp(V/VT) - 1), averaged."""
        saved = getattr(self.solver, "optical_generation", None)
        self.set_illumination(None)
        s = self.solver
        s.solve_equilibrium({"anode": 0.0, "cathode": 0.0})
        vt = self.stack.material.V_T
        vals = []
        for V in voltages:
            pol = self.stack.polarity
            r = s.solve_bias({"anode": pol * float(V), "cathode": 0.0})
            vals.append(pol * _jdensity(r, self.mesh) / np.expm1(V / vt))
        self.set_illumination(saved)
        return float(np.mean(vals))

    def eqe(self, wavelengths_nm, intensity_scale: float = 1.0, **opt) -> dict:
        """Spectral response at short circuit: EQE and IQE vs wavelength.

        Monochromatic illumination with the AM1.5G spectral irradiance scaled by
        ``intensity_scale`` (only ratios matter). EQE = collected electrons /
        incident photons; IQE = collected / photons entering the semiconductor.
        """
        wl_s, irr = optics.load_am15g()
        X, _ = np.meshgrid(self.mesh.x, self.mesh.y)
        out = {k: [] for k in ("wavelength_nm", "eqe", "iqe", "reflectance", "j_sc")}
        s = self.solver
        for wl in np.atleast_1d(wavelengths_nm):
            prof = optics.beer_lambert_generation(
                self.mesh.x, self.stack.optical_material, wavelengths_nm=np.array([wl - 1.0, wl, wl + 1.0]),
                thickness_cm=self.stack.thickness_cm, intensity_suns=intensity_scale, **opt)
            G = np.interp(X.ravel(), prof.x_cm, prof.generation)
            self.set_illumination(G)
            s.solve_equilibrium({"anode": 0.0, "cathode": 0.0})
            r = s.solve_bias({"anode": 0.0, "cathode": 0.0})
            j = -self.stack.polarity * _jdensity(r, self.mesh)
            phi_inc = float(np.trapezoid(prof.incident_photon_flux, prof.wavelengths_nm))
            R = float(prof.reflectance[1])
            eqe = j / (Q_E * phi_inc) if phi_inc > 0 else 0.0
            out["wavelength_nm"].append(float(wl))
            out["eqe"].append(float(eqe))
            out["iqe"].append(float(eqe / (1.0 - R)) if R < 1 else 0.0)
            out["reflectance"].append(R)
            out["j_sc"].append(float(j))
        return {k: np.array(v) for k, v in out.items()}


def ideal_diode_voc(jsc: float, j0: float, n_ideality: float = 1.0, vt: float = 0.025852) -> float:
    """Ideal-diode Voc = n VT ln(Jsc / J0 + 1)."""
    return float(n_ideality * vt * np.log(jsc / j0 + 1.0))


def sq_detailed_balance_jsc(eg_eV: float) -> float:
    """Shockley-Queisser maximum Jsc [A/cm^2]: every AM1.5G photon above Eg collected."""
    wl, irr = optics.load_am15g()
    m = optics.HC_EV_NM / wl >= eg_eV
    phi = optics.photon_flux_density(wl[m], irr[m])
    return float(Q_E * np.trapezoid(phi, wl[m]))
