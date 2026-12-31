"""Process simulation engine (simtcad.fab): 1D and 2D physical fabrication flows.

Implements 1D and 2D silicon process simulation:
  - Ion implantation: Gaussian & Pearson IV with published B/P/As/BF2 tables, tilt,
    screen-oxide stopping, and 2D Furukawa lateral mask straggle.
  - Thermal diffusion / anneal: implicit Crank-Nicolson / BDF1 with Fair's vacancy-charge-state
    diffusivity, Si/SiO2 segregation, inert vs oxidizing ambient (moving boundary + OED),
    and optional approximate TED factor.
  - Thermal oxidation: Deal-Grove + Massoud thin-oxide correction, 0.44 Si consumption.
  - Deposition & etch: isotropic and anisotropic rectangular layer operations.
  - Electrical extraction: solid-solubility activation, junction depth x_j, sheet resistance R_s.
  - Process-to-device export: builds an simtcad.geom.mesh2d.Mesh2D ready for Solver2D.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import importlib.util
from typing import Any
import numpy as np

from simtcad.fab.diffusion import (
    diffuse_1d,
    diffuse_2d,
)
from simtcad.fab.electrical import (
    extract_junction_depths,
    extract_sheet_resistance,
    solid_solubility_cm3,
)
from simtcad.fab.implant import (
    SPECIES_SIGN,
    compute_implant_1d,
    compute_implant_2d,
    normalize_species,
)
from simtcad.fab.oxidation import grow_oxide_1d
from simtcad.geom.mesh2d import Contact, Mesh2D, RegionType, graded_1d


def _is_oxide_material(material: str) -> bool:
    m = material.strip().lower()
    return m in ("oxide", "sio2", "sio2_thermal", "thermal_oxide", "gate_oxide", "screen_oxide")


@dataclass
class ProcessState1D:
    """1D vertical wafer state tracked across process steps (coordinates in micrometers)."""

    z_um: np.ndarray            # depth grid downward from current Si/SiO2 interface [um]
    doping_cm3: np.ndarray      # net doping profile N_D - N_A [cm^-3]
    oxide_thickness_nm: float = 0.0
    si_surface_um: float = 0.0  # cumulative Si consumed by oxidation [um]
    species_cm3: dict[str, np.ndarray] = field(default_factory=dict)
    layer_stack: list[tuple[str, float]] = field(default_factory=list)  # (material, thickness_nm)
    orientation: str = "100"
    last_anneal_temp_c: float = 1000.0
    history: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.z_um = np.asarray(self.z_um, dtype=np.float64)
        self.doping_cm3 = np.asarray(self.doping_cm3, dtype=np.float64)
        if not self.species_cm3:
            p_conc = np.maximum(-self.doping_cm3, 0.0)
            n_conc = np.maximum(self.doping_cm3, 0.0)
            if np.any(p_conc > 0):
                self.species_cm3["Boron"] = p_conc.copy()
            if np.any(n_conc > 0):
                self.species_cm3["Phosphorus"] = n_conc.copy()
        else:
            self.sync_doping()

    def sync_doping(self, apply_solubility: bool = False) -> None:
        """Recompute net doping N_D - N_A from per-species concentration profiles."""
        net = np.zeros_like(self.z_um, dtype=np.float64)
        for sp, conc in self.species_cm3.items():
            c_use = conc
            if apply_solubility:
                c_sol = solid_solubility_cm3(sp, self.last_anneal_temp_c)
                c_use = np.minimum(conc, c_sol)
            net += SPECIES_SIGN[normalize_species(sp)] * c_use
        self.doping_cm3 = net

    @property
    def total_doping_cm3(self) -> np.ndarray:
        """Total dopant concentration N_D + N_A [cm^-3]."""
        if not self.species_cm3:
            return np.abs(self.doping_cm3)
        tot = np.zeros_like(self.z_um, dtype=np.float64)
        for conc in self.species_cm3.values():
            tot += np.abs(conc)
        return tot

    def active_doping_cm3(self, temperature_c: float | None = None) -> np.ndarray:
        """Electrically active net doping after solid-solubility clipping [cm^-3]."""
        T_c = self.last_anneal_temp_c if temperature_c is None else temperature_c
        net = np.zeros_like(self.z_um, dtype=np.float64)
        for sp, conc in self.species_cm3.items():
            c_sol = solid_solubility_cm3(sp, T_c)
            net += SPECIES_SIGN[normalize_species(sp)] * np.minimum(conc, c_sol)
        return net

    def extract_metrics(self, active: bool = True) -> dict[str, Any]:
        """Extract junction depths, sheet resistance, peak doping, and oxide thickness."""
        net = self.active_doping_cm3() if active else self.doping_cm3
        juncs = extract_junction_depths(self.z_um, net)
        rs = extract_sheet_resistance(self.z_um, net, self.total_doping_cm3)
        idx_peak = int(np.argmax(np.abs(net)))
        return {
            "junction_depths_um": juncs,
            "xj_um": juncs[0] if juncs else None,
            "sheet_resistance_ohm_sq": rs,
            "peak_net_cm3": float(net[idx_peak]),
            "peak_depth_um": float(self.z_um[idx_peak]),
            "oxide_thickness_nm": float(self.oxide_thickness_nm),
            "si_consumed_nm": float(self.si_surface_um * 1e3),
        }


@dataclass
class OxidationStep:
    """Deal-Grove + Massoud thermal oxidation with 0.44 Si consumption and moving boundary."""

    temperature_c: float = 950.0
    time_min: float = 30.0
    ambient: str = "dry"
    orientation: str = "100"
    use_massoud: bool = True
    pressure_atm: float = 1.0
    couple_diffusion: bool = False

    def run(self, state: ProcessState1D) -> ProcessState1D:
        if self.couple_diffusion and state.species_cm3:
            anneal = AnnealStep(
                temperature_c=self.temperature_c,
                time_s=self.time_min * 60.0,
                ambient=self.ambient,
                orientation=self.orientation,
                use_massoud=self.use_massoud,
            )
            return anneal.run(state)

        res = grow_oxide_1d(
            initial_oxide_nm=state.oxide_thickness_nm,
            temperature_c=self.temperature_c,
            time_min=self.time_min,
            ambient=self.ambient,
            orientation=self.orientation,
            use_massoud=self.use_massoud,
            pressure_atm=self.pressure_atm,
        )
        si_shift_um = res.si_consumed_nm * 1e-3
        if si_shift_um > 0.0:
            state.si_surface_um += si_shift_um
            for sp, conc in list(state.species_cm3.items()):
                state.species_cm3[sp] = np.interp(state.z_um + si_shift_um, state.z_um, conc, right=conc[-1])
            state.sync_doping()

        state.oxide_thickness_nm = res.oxide_thickness_nm
        state.layer_stack.append(("SiO2_thermal", res.delta_oxide_nm))
        state.history.append({
            "step": "oxidation",
            "temperature_c": self.temperature_c,
            "time_min": self.time_min,
            "ambient": self.ambient,
            "oxide_thickness_nm": res.oxide_thickness_nm,
            "si_consumed_nm": res.si_consumed_nm,
            "used_massoud": res.used_massoud,
        })
        return state


@dataclass
class ImplantStep:
    """Ion implantation step supporting Gaussian and Pearson IV profiles, tilt, and screen oxide."""

    species: str = "Phosphorus"
    dose_cm2: float = 1.0e15
    energy_kev: float | None = None
    rp_um: float | None = 0.05
    drp_um: float | None = 0.025
    model: str = "pearson4"
    tilt_deg: float = 0.0
    use_screen_oxide: bool = True
    screen_oxide_nm: float | None = None

    def run(self, state: ProcessState1D) -> ProcessState1D:
        sp = normalize_species(self.species)
        ox_nm = (
            float(self.screen_oxide_nm)
            if self.screen_oxide_nm is not None
            else (state.oxide_thickness_nm if self.use_screen_oxide else 0.0)
        )
        if self.energy_kev is not None:
            prof, eff = compute_implant_1d(
                state.z_um,
                species=sp,
                dose_cm2=self.dose_cm2,
                energy_kev=self.energy_kev,
                model=self.model,
                tilt_deg=self.tilt_deg,
                screen_oxide_nm=ox_nm,
            )
        else:
            prof, eff = compute_implant_1d(
                state.z_um,
                species=sp,
                dose_cm2=self.dose_cm2,
                energy_kev=None,
                model="gaussian",
                tilt_deg=self.tilt_deg,
                screen_oxide_nm=ox_nm,
                rp_um=self.rp_um,
                drp_um=self.drp_um,
            )

        target_sp = "Boron" if sp == "BF2" else sp
        if target_sp not in state.species_cm3:
            state.species_cm3[target_sp] = np.zeros_like(state.z_um, dtype=np.float64)
        state.species_cm3[target_sp] = state.species_cm3[target_sp] + prof
        state.sync_doping()
        state.history.append({
            "step": "implant",
            "species": sp,
            "dose_cm2": self.dose_cm2,
            "energy_kev": self.energy_kev,
            "rp_um": eff.rp_um,
            "drp_um": eff.drp_um,
            "model": self.model if self.energy_kev is not None else "gaussian",
            "screen_oxide_nm": ox_nm,
        })
        return state


@dataclass
class AnnealStep:
    """Implicit thermal diffusion / anneal step (Fair vacancy-charge-state or Arrhenius model)."""

    temperature_c: float = 1000.0
    time_s: float = 30.0
    model: str = "fair"
    method: str = "crank_nicolson"
    ambient: str = "inert"
    surface_bc: str = "neumann"
    D0_cm2_s: float | None = None
    Ea_eV: float | None = None
    n_steps: int | None = None
    orientation: str = "100"
    use_massoud: bool = True
    use_field_enhancement: bool = True
    oed_factor: float | None = None
    ted_factor: float = 1.0

    def run(self, state: ProcessState1D) -> ProcessState1D:
        state.last_anneal_temp_c = self.temperature_c
        if self.time_s <= 0.0:
            return state

        amb = self.ambient.strip().lower()
        oxidizing = amb in ("dry", "wet")
        ox_before = state.oxide_thickness_nm
        ox_after = ox_before
        si_consumed_nm = 0.0

        mdl = "arrhenius" if (self.D0_cm2_s is not None and self.Ea_eV is not None) else self.model

        new_species: dict[str, np.ndarray] = {}
        for sp, conc in state.species_cm3.items():
            other_net = np.zeros_like(state.z_um, dtype=np.float64)
            for sp2, c2 in state.species_cm3.items():
                if sp2 != sp:
                    other_net += SPECIES_SIGN[normalize_species(sp2)] * c2
            res = diffuse_1d(
                state.z_um,
                conc,
                temperature_c=self.temperature_c,
                time_s=self.time_s,
                species=sp,
                model=mdl,
                D0_cm2_s=self.D0_cm2_s,
                Ea_eV=self.Ea_eV,
                other_net_doping_cm3=other_net,
                method=self.method,
                n_steps=self.n_steps,
                surface_bc=self.surface_bc,
                ambient=amb,
                initial_oxide_nm=ox_before,
                orientation=self.orientation,
                use_massoud=self.use_massoud,
                use_field_enhancement=self.use_field_enhancement,
                oed_factor=self.oed_factor,
                ted_factor=self.ted_factor,
            )
            new_species[sp] = res.conc_cm3
            ox_after = res.oxide_thickness_nm
            si_consumed_nm = res.si_consumed_nm

        if not state.species_cm3 and oxidizing:
            ox_res = grow_oxide_1d(ox_before, self.temperature_c, self.time_s / 60.0, amb, self.orientation, self.use_massoud)
            ox_after = ox_res.oxide_thickness_nm
            si_consumed_nm = ox_res.si_consumed_nm

        state.species_cm3 = new_species
        if oxidizing:
            state.oxide_thickness_nm = ox_after
            state.si_surface_um += si_consumed_nm * 1e-3
            state.layer_stack.append(("SiO2_thermal", max(0.0, ox_after - ox_before)))
        state.sync_doping()
        state.history.append({
            "step": "diffuse",
            "temperature_c": self.temperature_c,
            "time_s": self.time_s,
            "model": mdl,
            "method": self.method,
            "ambient": amb,
            "oxide_thickness_nm": state.oxide_thickness_nm,
            "si_consumed_nm": si_consumed_nm,
            "approximate_ted": self.ted_factor != 1.0,
            "ted_factor": self.ted_factor,
        })
        return state


DiffuseStep = AnnealStep


@dataclass
class DepositStep:
    """Layer deposition step (isotropic or anisotropic rectangular layer)."""

    material: str = "PolySi"
    thickness_nm: float = 100.0
    mode: str = "isotropic"

    def run(self, state: ProcessState1D) -> ProcessState1D:
        state.layer_stack.append((self.material, self.thickness_nm))
        if _is_oxide_material(self.material):
            state.oxide_thickness_nm += float(self.thickness_nm)
        state.history.append({
            "step": "deposit",
            "material": self.material,
            "thickness_nm": self.thickness_nm,
            "mode": self.mode,
        })
        return state


@dataclass
class EtchStep:
    """Directional (anisotropic) or isotropic etch removing thickness from a layer."""

    material: str = "SiO2"
    depth_nm: float = 20.0
    mode: str = "anisotropic"

    def run(self, state: ProcessState1D) -> ProcessState1D:
        state.layer_stack.append((f"etch:{self.material}", -self.depth_nm))
        if _is_oxide_material(self.material):
            state.oxide_thickness_nm = max(0.0, state.oxide_thickness_nm - float(self.depth_nm))
        state.history.append({
            "step": "etch",
            "material": self.material,
            "depth_nm": self.depth_nm,
            "mode": self.mode,
        })
        return state


class ProcessRecipe:
    """Sequential 1D fabrication recipe runner."""

    def __init__(self, steps: list[Any]) -> None:
        self.steps = steps

    def execute(self, initial_state: ProcessState1D) -> ProcessState1D:
        state = initial_state
        for step in self.steps:
            state = step.run(state)
        return state


# --------------------------------------------------------------------------- #
# 2D Process Simulation (Structured Rectangular Grid) + Device Mesh Export
# --------------------------------------------------------------------------- #


@dataclass
class Layer2D:
    """Rectangular surface layer on top of the 2D Silicon wafer."""

    material: str
    thickness_nm: float
    x_intervals_um: list[tuple[float, float]]


@dataclass
class ProcessState2D:
    """2D structured rectangular wafer state (x_um horizontal, z_um depth from Si surface)."""

    x_um: np.ndarray
    z_um: np.ndarray
    species_cm3: dict[str, np.ndarray] = field(default_factory=dict)
    oxide_nm: np.ndarray = field(default_factory=lambda: np.array([]))
    layers: list[Layer2D] = field(default_factory=list)
    active_mask_openings_um: list[tuple[float, float]] | None = None
    last_anneal_temp_c: float = 1000.0
    history: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.x_um = np.asarray(self.x_um, dtype=np.float64)
        self.z_um = np.asarray(self.z_um, dtype=np.float64)
        if self.oxide_nm.size == 0:
            self.oxide_nm = np.zeros_like(self.x_um, dtype=np.float64)

    @classmethod
    def uniform(
        cls,
        width_um: float = 2.0,
        depth_um: float = 0.8,
        nx: int = 81,
        nz: int = 81,
        substrate_species: str = "Boron",
        substrate_conc_cm3: float = 1.0e17,
    ) -> "ProcessState2D":
        """Create a uniform 2D Silicon substrate."""
        x = np.linspace(0.0, width_um, nx)
        z = graded_1d(0.0, depth_um, nz, bias=2.0)
        sp = normalize_species(substrate_species)
        return cls(
            x_um=x,
            z_um=z,
            species_cm3={sp: np.full((nz, nx), float(substrate_conc_cm3), dtype=np.float64)},
            oxide_nm=np.zeros(nx, dtype=np.float64),
        )

    @property
    def net_doping_cm3(self) -> np.ndarray:
        """2D net doping N_D - N_A [cm^-3] with shape (nz, nx)."""
        net = np.zeros((self.z_um.size, self.x_um.size), dtype=np.float64)
        for sp, conc in self.species_cm3.items():
            net += SPECIES_SIGN[normalize_species(sp)] * conc
        return net

    @property
    def total_doping_cm3(self) -> np.ndarray:
        """2D total doping N_D + N_A [cm^-3] with shape (nz, nx)."""
        tot = np.zeros((self.z_um.size, self.x_um.size), dtype=np.float64)
        for conc in self.species_cm3.values():
            tot += np.abs(conc)
        return tot

    def active_net_doping_cm3(self, temperature_c: float | None = None) -> np.ndarray:
        T_c = self.last_anneal_temp_c if temperature_c is None else temperature_c
        net = np.zeros((self.z_um.size, self.x_um.size), dtype=np.float64)
        for sp, conc in self.species_cm3.items():
            c_sol = solid_solubility_cm3(sp, T_c)
            net += SPECIES_SIGN[normalize_species(sp)] * np.minimum(conc, c_sol)
        return net

    def slice_1d(self, x_um: float) -> ProcessState1D:
        """Extract a vertical 1D slice at horizontal coordinate x_um."""
        ix = int(np.argmin(np.abs(self.x_um - x_um)))
        sp1d = {sp: conc[:, ix].copy() for sp, conc in self.species_cm3.items()}
        st = ProcessState1D(
            z_um=self.z_um.copy(),
            doping_cm3=np.zeros_like(self.z_um),
            oxide_thickness_nm=float(self.oxide_nm[ix]),
            species_cm3=sp1d,
            last_anneal_temp_c=self.last_anneal_temp_c,
        )
        st.sync_doping()
        return st


def _subtract_intervals(
    intervals: list[tuple[float, float]],
    cut: tuple[float, float],
) -> list[tuple[float, float]]:
    cl, cr = cut
    out: list[tuple[float, float]] = []
    for a, b in intervals:
        if cr <= a or cl >= b:
            out.append((a, b))
        else:
            if a < cl:
                out.append((a, cl))
            if b > cr:
                out.append((cr, b))
    return out


def _blocking_openings(
    x_min: float,
    x_max: float,
    blocked: list[tuple[float, float]],
) -> list[tuple[float, float]]:
    open_list = [(-np.inf, np.inf)]
    for b in blocked:
        open_list = _subtract_intervals(open_list, b)
    return open_list


@dataclass
class MaskStep2D:
    """Define or clear a rectangular implant/etch mask on ProcessState2D.

    Specify either openings_um (open windows) or blocked_um (covered regions, e.g., poly gate).
    Pass both None to clear the mask (blanket open)."""

    openings_um: list[tuple[float, float]] | None = None
    blocked_um: list[tuple[float, float]] | None = None

    def run(self, state: ProcessState2D) -> ProcessState2D:
        if self.openings_um is not None:
            state.active_mask_openings_um = list(self.openings_um)
        elif self.blocked_um is not None:
            state.active_mask_openings_um = _blocking_openings(
                float(state.x_um[0]), float(state.x_um[-1]), list(self.blocked_um)
            )
        else:
            state.active_mask_openings_um = None
        state.history.append({"step": "mask", "openings_um": state.active_mask_openings_um})
        return state


@dataclass
class OxidationStep2D:
    """2D thermal oxidation (column-wise Deal-Grove + Massoud on exposed Si / oxide)."""

    temperature_c: float = 950.0
    time_min: float = 20.0
    ambient: str = "dry"
    orientation: str = "100"
    use_massoud: bool = True

    def run(self, state: ProcessState2D) -> ProcessState2D:
        if np.allclose(state.oxide_nm, state.oxide_nm[0]):
            res = grow_oxide_1d(
                float(state.oxide_nm[0]),
                self.temperature_c,
                self.time_min,
                self.ambient,
                self.orientation,
                self.use_massoud,
            )
            state.oxide_nm[:] = res.oxide_thickness_nm
            shift_um = res.si_consumed_nm * 1e-3
            if shift_um > 0.0:
                for sp, conc in list(state.species_cm3.items()):
                    shifted = np.empty_like(conc)
                    for ix in range(state.x_um.size):
                        shifted[:, ix] = np.interp(state.z_um + shift_um, state.z_um, conc[:, ix], right=conc[-1, ix])
                    state.species_cm3[sp] = shifted
        else:
            for ix in range(state.x_um.size):
                res = grow_oxide_1d(
                    float(state.oxide_nm[ix]),
                    self.temperature_c,
                    self.time_min,
                    self.ambient,
                    self.orientation,
                    self.use_massoud,
                )
                state.oxide_nm[ix] = res.oxide_thickness_nm
                shift_um = res.si_consumed_nm * 1e-3
                if shift_um > 0.0:
                    for sp, conc in state.species_cm3.items():
                        conc[:, ix] = np.interp(state.z_um + shift_um, state.z_um, conc[:, ix], right=conc[-1, ix])
        state.history.append({
            "step": "oxidation_2d",
            "temperature_c": self.temperature_c,
            "time_min": self.time_min,
            "ambient": self.ambient,
            "mean_oxide_nm": float(np.mean(state.oxide_nm)),
        })
        return state


@dataclass
class DepositStep2D:
    """2D rectangular layer deposition (full wafer or patterned intervals)."""

    material: str = "PolySi"
    thickness_nm: float = 150.0
    x_intervals_um: list[tuple[float, float]] | None = None
    mode: str = "isotropic"

    def run(self, state: ProcessState2D) -> ProcessState2D:
        intervals = (
            [(float(state.x_um[0]), float(state.x_um[-1]))]
            if self.x_intervals_um is None
            else list(self.x_intervals_um)
        )
        state.layers.append(Layer2D(self.material, float(self.thickness_nm), intervals))
        if _is_oxide_material(self.material):
            for xl, xr in intervals:
                m = (state.x_um >= xl - 1e-12) & (state.x_um <= xr + 1e-12)
                state.oxide_nm[m] += float(self.thickness_nm)
        state.history.append({
            "step": "deposit_2d",
            "material": self.material,
            "thickness_nm": self.thickness_nm,
            "intervals": intervals,
            "mode": self.mode,
        })
        return state


@dataclass
class EtchStep2D:
    """2D rectangular etch (anisotropic vertical or isotropic with lateral undercut)."""

    material: str = "PolySi"
    depth_nm: float = 150.0
    mode: str = "anisotropic"
    keep_intervals_um: list[tuple[float, float]] | None = None

    def run(self, state: ProcessState2D) -> ProcessState2D:
        undercut_um = (self.depth_nm * 1e-3) if self.mode.strip().lower() == "isotropic" else 0.0
        for layer in state.layers:
            if layer.material.lower() != self.material.lower():
                continue
            if self.keep_intervals_um is not None:
                new_ints: list[tuple[float, float]] = []
                for kl, kr in self.keep_intervals_um:
                    nl = kl + undercut_um
                    nr = kr - undercut_um
                    if nr > nl:
                        new_ints.append((nl, nr))
                layer.x_intervals_um = new_ints
            else:
                layer.thickness_nm = max(0.0, layer.thickness_nm - float(self.depth_nm))
                if layer.thickness_nm == 0.0:
                    layer.x_intervals_um = []

        if _is_oxide_material(self.material):
            if self.keep_intervals_um is not None:
                protected = np.zeros_like(state.x_um, dtype=bool)
                for kl, kr in self.keep_intervals_um:
                    protected |= (state.x_um >= kl + undercut_um) & (state.x_um <= kr - undercut_um)
                state.oxide_nm[~protected] = np.maximum(0.0, state.oxide_nm[~protected] - float(self.depth_nm))
            else:
                state.oxide_nm = np.maximum(0.0, state.oxide_nm - float(self.depth_nm))

        state.history.append({
            "step": "etch_2d",
            "material": self.material,
            "depth_nm": self.depth_nm,
            "mode": self.mode,
        })
        return state


@dataclass
class ImplantStep2D:
    """2D masked ion implantation (Pearson IV/Gaussian vertical x Furukawa lateral straggle)."""

    species: str = "Arsenic"
    dose_cm2: float = 5.0e15
    energy_kev: float = 40.0
    model: str = "pearson4"
    tilt_deg: float = 0.0
    use_screen_oxide: bool = True
    use_poly_mask: bool = True
    openings_um: list[tuple[float, float]] | None = None

    def run(self, state: ProcessState2D) -> ProcessState2D:
        sp = normalize_species(self.species)
        openings = self.openings_um if self.openings_um is not None else state.active_mask_openings_um
        if openings is None and self.use_poly_mask:
            poly_blocks: list[tuple[float, float]] = []
            for layer in state.layers:
                if layer.material.lower() in ("polysi", "poly", "polysilicon", "photoresist", "pr") and layer.thickness_nm > 30.0:
                    poly_blocks.extend(layer.x_intervals_um)
            if poly_blocks:
                openings = _blocking_openings(float(state.x_um[0]), float(state.x_um[-1]), poly_blocks)

        ox = state.oxide_nm if self.use_screen_oxide else 0.0
        prof2d, eff = compute_implant_2d(
            state.x_um,
            state.z_um,
            species=sp,
            dose_cm2=self.dose_cm2,
            energy_kev=self.energy_kev,
            model=self.model,
            tilt_deg=self.tilt_deg,
            screen_oxide_nm=ox,
            openings_um=openings,
        )
        target_sp = "Boron" if sp == "BF2" else sp
        if target_sp not in state.species_cm3:
            state.species_cm3[target_sp] = np.zeros((state.z_um.size, state.x_um.size), dtype=np.float64)
        state.species_cm3[target_sp] = state.species_cm3[target_sp] + prof2d
        state.history.append({
            "step": "implant_2d",
            "species": sp,
            "dose_cm2": self.dose_cm2,
            "energy_kev": self.energy_kev,
            "rp_um": eff.rp_um,
            "drp_lat_um": eff.drp_lat_um,
            "openings_um": openings,
        })
        return state


@dataclass
class DiffuseStep2D:
    """2D implicit thermal diffusion step on ProcessState2D."""

    temperature_c: float = 1000.0
    time_s: float = 30.0
    model: str = "fair"
    method: str = "bdf1"
    n_steps: int = 15
    use_field_enhancement: bool = True
    oed_factor: float = 1.0
    ted_factor: float = 1.0

    def run(self, state: ProcessState2D) -> ProcessState2D:
        state.last_anneal_temp_c = self.temperature_c
        if self.time_s <= 0.0:
            return state
        new_sp: dict[str, np.ndarray] = {}
        for sp, conc in state.species_cm3.items():
            other_net = np.zeros_like(conc)
            for sp2, c2 in state.species_cm3.items():
                if sp2 != sp:
                    other_net += SPECIES_SIGN[normalize_species(sp2)] * c2
            new_sp[sp] = diffuse_2d(
                state.x_um,
                state.z_um,
                conc,
                temperature_c=self.temperature_c,
                time_s=self.time_s,
                species=sp,
                model=self.model,
                other_net_doping_cm3=other_net,
                method=self.method,
                n_steps=self.n_steps,
                use_field_enhancement=self.use_field_enhancement,
                oed_factor=self.oed_factor,
                ted_factor=self.ted_factor,
            )
        state.species_cm3 = new_sp
        state.history.append({
            "step": "diffuse_2d",
            "temperature_c": self.temperature_c,
            "time_s": self.time_s,
            "model": self.model,
            "approximate_ted": self.ted_factor != 1.0,
        })
        return state


class ProcessRecipe2D:
    """Sequential 2D fabrication recipe runner."""

    def __init__(self, steps: list[Any]) -> None:
        self.steps = steps

    def execute(self, initial_state: ProcessState2D) -> ProcessState2D:
        state = initial_state
        for step in self.steps:
            state = step.run(state)
        return state


def export_to_device_mesh(
    state: ProcessState2D,
    gate_interval_um: tuple[float, float] | None = None,
    t_ox_nm: float | None = None,
    workfunction_shift: float = -0.35,
    nx_sd: int = 12,
    nx_ch: int = 24,
    ny_si_surf: int = 14,
    ny_si_bulk: int = 10,
    ny_ox: int = 4,
    apply_solubility: bool = True,
    width_cm: float = 1.0,
) -> Mesh2D:
    """Export a 2D process simulation state into an simtcad.geom.mesh2d.Mesh2D for Solver2D.

    Automatically detects the PolySi gate interval and simulated gate oxide thickness
    from state when not explicitly overridden, interpolates the 2D active net & total
    doping onto the device mesh, and places source, drain, gate, and bulk contacts."""
    from scipy.interpolate import RegularGridInterpolator

    L_tot_um = float(state.x_um[-1] - state.x_um[0])
    H_si_um = float(state.z_um[-1] - state.z_um[0])

    if gate_interval_um is None:
        for layer in reversed(state.layers):
            if layer.material.lower() in ("polysi", "poly", "polysilicon") and layer.x_intervals_um:
                gate_interval_um = layer.x_intervals_um[0]
                break
    if gate_interval_um is None:
        gate_interval_um = (0.25 * L_tot_um, 0.75 * L_tot_um)

    gx_l, gx_r = float(gate_interval_um[0]), float(gate_interval_um[1])
    if t_ox_nm is None:
        ch_mask = (state.x_um >= gx_l) & (state.x_um <= gx_r)
        t_ox_val = float(np.mean(state.oxide_nm[ch_mask])) if np.any(ch_mask) else float(np.mean(state.oxide_nm))
        t_ox_nm = max(t_ox_val, 2.0)

    L_tot = L_tot_um * 1e-4
    H_si = H_si_um * 1e-4
    t_ox = t_ox_nm * 1e-7
    gx_l_cm = (gx_l - float(state.x_um[0])) * 1e-4
    gx_r_cm = (gx_r - float(state.x_um[0])) * 1e-4

    x_s = graded_1d(0.0, gx_l_cm, nx_sd, bias=0.65)
    x_ch_l = graded_1d(gx_l_cm, 0.5 * (gx_l_cm + gx_r_cm), nx_ch // 2 + 1, bias=1.5)
    x_ch_r = graded_1d(0.5 * (gx_l_cm + gx_r_cm), gx_r_cm, nx_ch // 2 + 1, bias=1.0 / 1.5)
    x_d = graded_1d(gx_r_cm, L_tot, nx_sd, bias=1.55)
    x = np.unique(np.concatenate([x_s, x_ch_l, x_ch_r, x_d]))

    surf_depth = min(0.25 * H_si, 0.2e-4)
    y_bulk = graded_1d(0.0, H_si - surf_depth, ny_si_bulk, bias=0.6)
    y_surf = graded_1d(H_si - surf_depth, H_si, ny_si_surf, bias=0.45)
    y_ox = np.linspace(H_si, H_si + t_ox, ny_ox + 1)
    y = np.unique(np.concatenate([y_bulk, y_surf, y_ox]))

    nx, ny = x.size, y.size
    cell_region = np.full((ny - 1, nx - 1), RegionType.SILICON, dtype=np.int32)
    y_mid = 0.5 * (y[:-1] + y[1:])
    cell_region[y_mid > H_si, :] = RegionType.OXIDE

    net_src = state.active_net_doping_cm3() if apply_solubility else state.net_doping_cm3
    tot_src = state.total_doping_cm3
    interp_net = RegularGridInterpolator((state.z_um, state.x_um), net_src, bounds_error=False, fill_value=None)
    interp_tot = RegularGridInterpolator((state.z_um, state.x_um), tot_src, bounds_error=False, fill_value=None)

    X, Y = np.meshgrid(x, y)
    depth_um = np.clip((H_si - Y) * 1e4, float(state.z_um[0]), float(state.z_um[-1]))
    x_query_um = np.clip(X * 1e4 + float(state.x_um[0]), float(state.x_um[0]), float(state.x_um[-1]))
    pts = np.stack([depth_um.ravel(), x_query_um.ravel()], axis=-1)

    net = np.where(Y <= H_si + 1e-12, interp_net(pts).reshape((ny, nx)), 0.0)
    tot = np.where(Y <= H_si + 1e-12, np.maximum(interp_tot(pts).reshape((ny, nx)), np.abs(net)), 0.0)

    src_mask = (np.abs(Y - H_si) < 1e-12) & (X <= 0.6 * gx_l_cm + 1e-12)
    drn_mask = (np.abs(Y - H_si) < 1e-12) & (X >= gx_r_cm + 0.4 * (L_tot - gx_r_cm) - 1e-12)
    gate_mask = (np.abs(Y - y[-1]) < 1e-12) & (X >= gx_l_cm - 1e-12) & (X <= gx_r_cm + 1e-12)
    bulk_mask = np.abs(Y - y[0]) < 1e-12

    def _idx(m: np.ndarray) -> np.ndarray:
        iys, ixs = np.where(m)
        return (iys * nx + ixs).astype(np.int64)

    contacts = {
        "source": Contact(name="source", kind="ohmic", node_indices=_idx(src_mask)),
        "drain": Contact(name="drain", kind="ohmic", node_indices=_idx(drn_mask)),
        "gate": Contact(name="gate", kind="gate", node_indices=_idx(gate_mask), workfunction_shift=workfunction_shift),
        "bulk": Contact(name="bulk", kind="ohmic", node_indices=_idx(bulk_mask)),
    }

    return Mesh2D(
        x=x,
        y=y,
        cell_region=cell_region,
        net_doping=net,
        total_doping=tot,
        contacts=contacts,
        width=width_cm,
    )


class ViennaPSBridge:
    """Integration adapter for TU Wien's ViennaPS / ViennaLS C++/Python level-set process simulator."""

    @staticmethod
    def is_available() -> bool:
        return importlib.util.find_spec("viennaps2d") is not None or importlib.util.find_spec("viennaps") is not None

    @staticmethod
    def info() -> dict[str, str | bool]:
        avail = ViennaPSBridge.is_available()
        return {
            "backend": "ViennaPS / ViennaLS",
            "available": avail,
            "install_hint": "pip install viennaps (requires compatible C++/Python wheel)",
            "supported_steps": "isotropic_etch, directional_etch, conformal_deposit, sf6_o2_plasma_etch",
        }
