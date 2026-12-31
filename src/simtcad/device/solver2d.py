"""2D Finite-Volume (Box-Integration) coupled Poisson + Drift-Diffusion device solver.

Features:
  - Heterojunction Scharfetter-Gummel edge flux discretization via effective band-edge potentials
  - Multi-material support: Silicon, SiO2, SiN, wurtzite GaN, AlN, Al_xGa_{1-x}N
  - Spontaneous + piezoelectric polarization bound sheet charges with automatic continuation
  - Incomplete dopant ionization (Mg acceptor ~0.17 eV, Si donor in GaN)
  - Steady-state SRH bulk traps (C/Fe buffer traps) and surface donor traps (Ibbetson model)
  - Contacts: ohmic, MOS gate, and Schottky gate (blocking or thermionic)
  - Exact sparse analytical Jacobian with Bank-Rose / damped Newton-Raphson
  - Recombination: SRH + Auger
  - Mobility: constant, Caughey-Thomas, Canali, gan_2deg, gan_farahmand
  - Equilibrium Poisson initialization (with polarization ramp) + adaptive bias continuation
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import time
import warnings
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from simtcad.constants import Q_E, MaterialParams
from simtcad.device.statistics import (
    auger_recombination_fd,
    degeneracy_quantities,
    fermi_half,
    fermi_mhalf,
    incomplete_ionization_fd,
    normalize_statistics,
    scharfetter_gummel_fd_edges,
    srh_recombination_fd,
)
from simtcad.device.physics import (
    auger_recombination_arrays,
    bernoulli,
    bernoulli_deriv,
    canali_arrays,
    caughey_thomas_arrays,
    farahmand_gan_electron_mobility,
    incomplete_ionization,
    srh_recombination_arrays,
    srh_trap_charge,
)
from simtcad.geom.mesh2d import Mesh2D, RegionType
from simtcad.materials import (
    Material,
    interface_polarization_charge,
    silicon_material,
    sio2_material,
)


@dataclass
class SolverConfig:
    """Numerical and physical model options for DeviceSolver2D."""

    mobility_model: str = "caughey_thomas"  # constant | caughey_thomas | canali | gan_2deg | gan_farahmand
    enable_srh: bool = True
    enable_auger: bool = False
    enable_incomplete_ionization: bool = True
    enable_traps: bool = True
    polarization_scale: float | None = None  # None => use mesh.polarization_scale
    max_newton_iter: int = 60
    psi_tol: float = 1e-8           # [V] max potential update tolerance
    rel_carrier_tol: float = 1e-6   # relative carrier update tolerance
    res_tol: float = 1e-10          # scaled residual norm tolerance
    max_psi_step_vt: float = 6.0    # Bank-Rose damping threshold in units of V_T
    adaptive_bias_step: bool = True # Bisect bias step automatically on non-convergence
    max_bisect_depth: int = 5
    verbose: bool = False
    linear_solver: str = "superlu"  # superlu | umfpack | pardiso | gmres_ilu | bicgstab_ilu | gmres_amg | cudss ...
    linear_rtol: float = 1e-10      # relative tolerance for iterative backends
    linear_maxiter: int = 50        # GMRES restart cycles / BiCGSTAB iteration budget unit
    engine: str = "python"          # "python" (reference oracle) | "rust" (simtcad._core)
    ptc_fallback: bool = True       # Tiered pseudo-transient continuation fallback for heterojunctions
    ptc_dt0: float = 1e-10          # Initial pseudo-time step [s] for PTC Tier 1
    ptc_lam_psi0: float = 1e-2      # Initial Poisson diagonal regularization factor for PTC Tier 1
    ptc_max_iter: int = 80          # Max iterations per PTC solve attempt
    hetero_step_limit_vt: float = 8.0   # Potential step limit [V_T] for heterojunction Newton
    hetero_dln_limit: float = 6.0       # Log-carrier step limit for heterojunction Newton
    record_residual_history: bool = False  # Store per-iteration ||F||_inf in SolverResult
    statistics: str = "boltzmann"   # "boltzmann" (default) | "fermi" (Fermi-Dirac)
    # Terminal-current conservation check on accepted states: |sum_k I_k| / max_k |I_k| must be
    # below conservation_tol when max_k |I_k| exceeds conservation_floor [A/cm]. A violating state
    # is rejected (converged=False) so the bias-step bisection retries with smaller steps.
    check_conservation: bool = True
    conservation_tol: float = 1.0e-3
    conservation_floor: float = 1.0e-12
    # Detect carrier populations decoupled from every ohmic contact (floating regions) and warn.
    detect_floating_regions: bool = True
    floating_conductance_floor: float = 1.0e-30  # edge carrier conductance [A per V_T] treated as decoupled
    # Pin the quasi-Fermi level of floating hole/electron populations to its equilibrium value (0 V).
    pin_floating_qfl: bool = False
    # Bandgap narrowing: none | slotboom | oldslotboom | klaassen | delalamo (mobility_models.py)
    bgn_model: str = "none"
    # SRH lifetime: constant (material tau) | doping (Scharfetter relation, Fossum 1976)
    srh_lifetime_model: str = "constant"
    srh_temp_dependence: bool = False  # tau_max(T) = tau_max(300K) * (T/300)^alpha
    masetti_donor: str = "As"         # As | P for Masetti electron parameters
    quantum_model: str = "none"       # "none" (default) | "density_gradient"
    dg_gamma_n: float = 1.0           # Density-gradient electron fit factor gamma_n
    dg_m_eff_n: float | None = None   # Optional DG electron effective mass override [m_0]


@dataclass
class SolverResult:
    """Solution state at a single DC bias point."""

    biases: dict[str, float]
    psi: np.ndarray                 # shape (ny, nx) electrostatic potential [V]
    n: np.ndarray                   # shape (ny, nx) electron concentration [cm^-3]
    p: np.ndarray                   # shape (ny, nx) hole concentration [cm^-3]
    currents: dict[str, float]      # contact currents [A] (for mesh.width)
    converged: bool
    iterations: int
    residual_norm: float
    mesh: Mesh2D = field(repr=False)
    Ec: np.ndarray | None = field(default=None, repr=False)  # shape (ny, nx) [eV]
    Ev: np.ndarray | None = field(default=None, repr=False)  # shape (ny, nx) [eV]
    vol_n: np.ndarray | None = field(default=None, repr=False)  # shape (ny, nx) [cm^2]
    ptc_used: bool = False
    residual_history: list[float] | None = field(default=None, repr=False)
    current_imbalance: float = 0.0   # |sum I_k| / max |I_k| over all contacts
    warnings: list[str] = field(default_factory=list)

    def sheet_electron_density(
        self,
        x_pos_cm: float | None = None,
        y_min_cm: float | None = None,
        y_max_cm: float | None = None,
    ) -> tuple[float, float]:
        """Integrate electron density vertically along y at x_pos_cm to get sheet density n_s [cm^-2]."""
        x = self.mesh.x
        y = self.mesh.y
        if x_pos_cm is None:
            if "gate" in self.mesh.contacts and self.mesh.contacts["gate"].node_indices.size > 0:
                g_ix = self.mesh.contacts["gate"].node_indices % self.mesh.nx
                ix = int(round(float(np.mean(g_ix))))
            else:
                ix = self.mesh.nx // 2
        else:
            ix = int(np.argmin(np.abs(x - x_pos_cm)))

        n_cut = self.n[:, ix]
        mask = np.ones(y.size, dtype=bool)
        if y_min_cm is not None:
            mask &= y >= y_min_cm - 1e-12
        if y_max_cm is not None:
            mask &= y <= y_max_cm + 1e-12
        if np.count_nonzero(mask) < 2:
            return 0.0
        if self.vol_n is not None:
            dx_col = 0.0
            if ix > 0:
                dx_col += 0.5 * (x[ix] - x[ix - 1])
            if ix < x.size - 1:
                dx_col += 0.5 * (x[ix + 1] - x[ix])
            if dx_col > 0.0:
                return float(np.sum(self.vol_n[mask, ix] * n_cut[mask]) / dx_col)
        return float(np.trapezoid(n_cut[mask], y[mask]))

    def to_vtk(self, path, *, length_unit: str = "um", extrude_um=None, extrude_layers: int = 1):
        """Export this bias point to VTK XML (.vtu or .vts) for ParaView.

        See simtcad.io.vtk_export for the list of written point-data arrays.
        """
        from simtcad.io.vtk_export import export_vtk as _export_vtk_rich

        return _export_vtk_rich(self, path, length_unit=length_unit,
                                extrude_um=extrude_um, extrude_layers=extrude_layers)



_GL16_X, _GL16_W = np.polynomial.legendre.leggauss(16)
_GL16_U = 0.5 * (_GL16_X + 1.0)
_GL16_WU = 0.5 * _GL16_W
_HBAR_SI = 1.054571817e-34  # J*s
_M0_SI = 9.1093837015e-31   # kg


def _schottky_tfe_transmission(
    E_s_Vcm: np.ndarray,
    phi_b_eV: np.ndarray,
    m_eff_m0: np.ndarray,
    V_T: float,
) -> np.ndarray:
    """Overflow-free WKB triangular-barrier thermionic-field emission factor T_WKB in [0, 1].

    Computes the combined Boltzmann * WKB integral:
        T_WKB(E_s) = int_0^{phi_b/V_T} exp(-(phi_b/V_T - u) - C_tun * (u * V_T)^{3/2} / E_s) du
    so J_TFE = q * v_r * T_WKB * (carrier_s * exp(phi_b/V_T) - N_dos) = q * v_r * (T_WKB * exp(phi_b/V_T)) * (carrier_s - carrier_0).
    Every exponent is <= 0, eliminating overflow while preserving exact equilibrium detailed balance.
    """
    E_abs = np.maximum(np.abs(E_s_Vcm), 0.0)
    phi_pos = np.maximum(phi_b_eV, 0.05)
    u_max = phi_pos / V_T
    c_si = (4.0 * np.sqrt(2.0 * m_eff_m0 * _M0_SI * (Q_E ** 3))) / (3.0 * _HBAR_SI)
    c_vcm = c_si / 100.0  # [V^{-1/2} / cm]
    twkb = np.zeros_like(E_abs, dtype=np.float64)
    active = E_abs > 1.0e4
    if not np.any(active):
        return twkb
    ea = E_abs[active][:, None]
    um = u_max[active][:, None]
    cv = c_vcm[active][:, None]
    u = um * _GL16_U[None, :]
    arg = -(um - u) - cv * ((u * V_T) ** 1.5) / ea
    twkb[active] = np.sum(_GL16_WU[None, :] * um * np.exp(np.clip(arg, -700.0, 0.0)), axis=1)
    return twkb


class DeviceSolver2D:
    """Coupled 2D FVM Poisson + Drift-Diffusion solver with heterojunction & GaN HEMT support."""

    def __init__(
        self,
        mesh: Mesh2D,
        mat: MaterialParams | None = None,
        config: SolverConfig | None = None,
    ) -> None:
        self.mesh = mesh
        self.mat = mat or MaterialParams()
        self.config = config or SolverConfig()

        self._statistics = normalize_statistics(self.config.statistics)
        self._use_fermi = self._statistics == "fermi"
        self.n_nodes = mesh.n_nodes
        self.is_hetero = mesh.is_heterostructure()
        self._init_materials()

        self.is_si = self.is_semi  # backwards-compatible alias
        self.vol_si = self.vol_semi

        # Separate Nd / Na arrays
        if mesh.Nd is not None and mesh.Na is not None:
            self.Nd = mesh.Nd.ravel().astype(np.float64)
            self.Na = mesh.Na.ravel().astype(np.float64)
        else:
            net = mesh.net_doping.ravel().astype(np.float64)
            tot = mesh.total_doping.ravel().astype(np.float64)
            self.Nd = np.maximum(0.5 * (tot + net), 0.0)
            self.Na = np.maximum(0.5 * (tot - net), 0.0)
        self.net_dop = self.Nd - self.Na
        self.tot_dop = self.Nd + self.Na

        self._apply_bandgap_narrowing()
        self._apply_srh_lifetime_model()

        self._build_edges()
        self._build_fixed_charges_and_traps()
        self._compute_low_field_mobility()

        self.si_nodes = np.where(self.is_semi)[0]
        self.n_si = int(self.si_nodes.size)
        self.node_to_si = np.full(self.n_nodes, -1, dtype=np.int64)
        self.node_to_si[self.si_nodes] = np.arange(self.n_si, dtype=np.int64)
        self.n_dof = self.n_nodes + 2 * self.n_si

        max_dop = float(np.max(np.abs(self.net_dop[self.is_semi]))) if self.n_si > 0 else 1.0e15
        if self.has_polarization:
            max_dop = max(max_dop, 1.0e19)
        self.N_scale = max(max_dop, 1.0e15)

        self._precompute_contact_masks()

        from simtcad.device.linsolve import normalize_backend

        self._linear_backend = normalize_backend(self.config.linear_solver)
        self.linear_solve_count = 0
        self.linear_solve_time_s = 0.0
        self.assembly_time_s = 0.0
        self._rust_solver = None
        if self.config.engine not in ("python", "rust"):
            raise ValueError(f"Unsupported engine: {self.config.engine!r} (expected 'python' or 'rust')")
        if self.config.engine == "rust" and not self._use_fermi:
            from simtcad.device.mobility_models import parse_mobility_model
            _spec = parse_mobility_model(self.config.mobility_model)
            if (_spec.bulk in ("masetti", "philips") or _spec.surface != "none"
                    or str(self.config.bgn_model).lower() not in ("none", "off", "")
                    or str(self.config.srh_lifetime_model).lower() not in ("constant", "off", "")):
                # The Rust core does not implement the advanced mobility/BGN/lifetime models yet
                self.config.engine = "python"
            else:
                self._init_rust_solver()

        self.psi = np.zeros(self.n_nodes, dtype=np.float64)
        self.n = np.zeros(self.n_nodes, dtype=np.float64)
        self.p = np.zeros(self.n_nodes, dtype=np.float64)
        self._E_c0_base = self.E_c0.copy()
        self._V_n_base = self.V_n.copy()
        self._dg2d = None
        if str(self.config.quantum_model).lower() in ("density_gradient", "dg"):
            from simtcad.device.quantum_dg2d import DensityGradient2D
            self._rust_solver = None
            self._dg2d = DensityGradient2D(
                self, gamma_n=self.config.dg_gamma_n, m_eff_n=self.config.dg_m_eff_n
            )
        self._initialized = False

    def _init_materials(self) -> None:
        """Build per-cell and per-node material arrays and heterojunction band potentials."""
        m = self.mesh
        nx, ny = m.nx, m.ny
        if m.region_materials:
            self.region_materials: dict[int, Material] = dict(m.region_materials)
        else:
            self.region_materials = {
                int(RegionType.SILICON): silicon_material(params=self.mat),
                int(RegionType.OXIDE): sio2_material(params=self.mat),
            }

        semi_mats = [mat for mat in self.region_materials.values() if mat.is_semiconductor]
        # Reference material: narrowest bandgap semiconductor (Silicon for Si meshes, GaN for GaN meshes)
        self.ref_mat = min(semi_mats, key=lambda x: x.Eg)
        self.V_T = self.ref_mat.V_T
        vt = self.V_T

        # Per-cell material lookup
        cell_reg = m.cell_region
        self.cell_eps = np.zeros_like(cell_reg, dtype=np.float64)
        self.cell_is_semi = np.zeros_like(cell_reg, dtype=bool)
        for rid, rmat in self.region_materials.items():
            mask = cell_reg == rid
            self.cell_eps[mask] = rmat.eps
            self.cell_is_semi[mask] = rmat.is_semiconductor

        # Assign each semiconductor node to its narrowest-bandgap touching semiconductor cell
        node_rid = np.full((ny, nx), -1, dtype=np.int32)
        node_best_eg = np.full((ny, nx), np.inf, dtype=np.float64)
        for rid, rmat in self.region_materials.items():
            if not rmat.is_semiconductor:
                continue
            cm = cell_reg == rid
            if not np.any(cm):
                continue
            touch = np.zeros((ny, nx), dtype=bool)
            touch[:-1, :-1] |= cm
            touch[:-1, 1:] |= cm
            touch[1:, :-1] |= cm
            touch[1:, 1:] |= cm
            better = touch & (rmat.Eg < node_best_eg)
            node_rid[better] = rid
            node_best_eg[better] = rmat.Eg

        self.node_region_id = node_rid.ravel()
        self.is_semi = self.node_region_id >= 0

        # Per-node material parameter arrays
        n_nodes = self.n_nodes
        self.node_chi = np.full(n_nodes, self.ref_mat.chi, dtype=np.float64)
        self.node_Eg = np.full(n_nodes, self.ref_mat.Eg, dtype=np.float64)
        self.node_Nc = np.full(n_nodes, self.ref_mat.Nc, dtype=np.float64)
        self.node_Nv = np.full(n_nodes, self.ref_mat.Nv, dtype=np.float64)
        self.node_ni = np.full(n_nodes, self.ref_mat.ni, dtype=np.float64)
        self.node_tau_n = np.full(n_nodes, self.ref_mat.tau_n, dtype=np.float64)
        self.node_tau_p = np.full(n_nodes, self.ref_mat.tau_p, dtype=np.float64)
        self.node_Cn = np.full(n_nodes, self.ref_mat.C_n, dtype=np.float64)
        self.node_Cp = np.full(n_nodes, self.ref_mat.C_p, dtype=np.float64)
        self.node_E_D = np.zeros(n_nodes, dtype=np.float64)
        self.node_g_D = np.full(n_nodes, 2.0, dtype=np.float64)
        self.node_E_A = np.zeros(n_nodes, dtype=np.float64)
        self.node_g_A = np.full(n_nodes, 4.0, dtype=np.float64)

        for rid, rmat in self.region_materials.items():
            if not rmat.is_semiconductor:
                continue
            nm = self.node_region_id == rid
            if not np.any(nm):
                continue
            self.node_chi[nm] = rmat.chi
            self.node_Eg[nm] = rmat.Eg
            self.node_Nc[nm] = rmat.Nc
            self.node_Nv[nm] = rmat.Nv
            self.node_ni[nm] = rmat.ni
            self.node_tau_n[nm] = rmat.tau_n
            self.node_tau_p[nm] = rmat.tau_p
            self.node_Cn[nm] = rmat.C_n
            self.node_Cp[nm] = rmat.C_p
            self.node_E_D[nm] = rmat.E_D
            self.node_g_D[nm] = rmat.g_D
            self.node_E_A[nm] = rmat.E_A
            self.node_g_A[nm] = rmat.g_A

        # Reference band edges at psi = 0 [eV] and heterojunction band-parameter potentials V_n, V_p [V]
        chi_ref = self.ref_mat.chi
        Eg_ref = self.ref_mat.Eg
        ni_ref = max(self.ref_mat.ni, 1.0e-200)
        self.E_c0 = (chi_ref - self.node_chi) + 0.5 * Eg_ref
        self.E_v0 = self.E_c0 - self.node_Eg
        self.V_n = -self.E_c0 + vt * np.log(np.maximum(self.node_Nc, 1.0) / ni_ref)
        self.V_p = -self.E_v0 - vt * np.log(np.maximum(self.node_Nv, 1.0) / ni_ref)

        # Control volumes: total semiconductor vol_semi, and band-offset-weighted vol_n, vol_p
        dx = np.diff(m.x)
        dy = np.diff(m.y)
        quarter = 0.25 * np.outer(dy, dx)
        vol_semi = np.zeros((ny, nx), dtype=np.float64)
        vol_n = np.zeros((ny, nx), dtype=np.float64)
        vol_p = np.zeros((ny, nx), dtype=np.float64)

        Vn_2d = self.V_n.reshape(ny, nx)
        Vp_2d = self.V_p.reshape(ny, nx)
        for rid, rmat in self.region_materials.items():
            if not rmat.is_semiconductor:
                continue
            cm = cell_reg == rid
            if not np.any(cm):
                continue
            q_area = np.where(cm, quarter, 0.0)
            ec0_c = (chi_ref - rmat.chi) + 0.5 * Eg_ref
            ev0_c = ec0_c - rmat.Eg
            vn_c = -ec0_c + vt * np.log(max(rmat.Nc, 1.0) / ni_ref)
            vp_c = -ev0_c - vt * np.log(max(rmat.Nv, 1.0) / ni_ref)

            for dy_i, dx_i in ((0, 0), (0, 1), (1, 0), (1, 1)):
                sy = slice(dy_i, ny - 1 + dy_i)
                sx = slice(dx_i, nx - 1 + dx_i)
                vol_semi[sy, sx] += q_area
                if self.is_hetero:
                    wn = np.exp(np.clip((vn_c - Vn_2d[sy, sx]) / vt, -200.0, 0.0))
                    wp = np.exp(np.clip((Vp_2d[sy, sx] - vp_c) / vt, -200.0, 0.0))
                    vol_n[sy, sx] += q_area * wn
                    vol_p[sy, sx] += q_area * wp
                else:
                    vol_n[sy, sx] += q_area
                    vol_p[sy, sx] += q_area

        self.vol_semi = vol_semi.ravel()
        self.vol_n = vol_n.ravel()
        self.vol_p = vol_p.ravel()

    def _build_hetero_carrier_edge_widths(self) -> None:
        """Band-offset-weighted transport widths for electrons and holes on heterojunction meshes.

        At a node lying on a heterojunction the stored carrier density is the density on the
        low-band-offset side (the same convention as the Poisson control volumes vol_n / vol_p).
        The control-surface part of an edge that runs *parallel* to the junction extends into the
        neighbouring material, where the carrier density is smaller by the band-offset factor
        w = exp((V_n,cell - V_n,node) / V_T) for electrons (holes: exp((V_p,node - V_p,cell)/V_T)).
        Using the plain geometric width there overcounts the current carried by the junction node
        (for AlGaN/GaN the AlGaN half of the interface edge is counted with the GaN 2DEG density).
        Edges crossing the junction are unchanged: their transverse neighbours lie in one material.
        Homojunction meshes keep si_edge_w unchanged.
        """
        ew = self.si_edge_w
        self.si_edge_w_n = ew.copy()
        self.si_edge_w_p = ew.copy()
        if not self.is_hetero or ew.size == 0:
            return
        m = self.mesh
        nx, ny = m.nx, m.ny
        vt = self.V_T
        ni_ref = max(self.ref_mat.ni, 1.0e-200)
        dx = np.diff(m.x)
        dy = np.diff(m.y)
        cell_reg = m.cell_region
        cvn = np.zeros_like(cell_reg, dtype=np.float64)
        cvp = np.zeros_like(cell_reg, dtype=np.float64)
        for rid, rmat in self.region_materials.items():
            cm = cell_reg == rid
            if not np.any(cm):
                continue
            ec0 = (self.ref_mat.chi - rmat.chi) + 0.5 * self.ref_mat.Eg
            ev0 = ec0 - rmat.Eg
            cvn[cm] = -ec0 + vt * np.log(max(rmat.Nc, 1.0) / ni_ref)
            cvp[cm] = -ev0 - vt * np.log(max(rmat.Nv, 1.0) / ni_ref)
        eu, ev = self.si_edge_u, self.si_edge_v
        horiz = (eu // nx) == (ev // nx)
        wn = np.zeros_like(ew)
        wp = np.zeros_like(ew)
        for e in range(eu.size):
            u, v = int(eu[e]), int(ev[e])
            if horiz[e]:
                iy, ix = u // nx, u % nx
                sides = []
                if iy > 0:
                    sides.append((iy - 1, ix, 0.5 * dy[iy - 1]))
                if iy < ny - 1:
                    sides.append((iy, ix, 0.5 * dy[iy]))
                # parallel to a junction only if the transverse neighbours differ in material
                mats = {int(cell_reg[c, i]) for c, i, _ in sides if self.cell_is_semi[c, i]}
                if len(mats) < 2:
                    wn[e] = wp[e] = ew[e]
                    continue
            else:
                iy, ix = u // nx, u % nx
                sides = []
                if ix > 0:
                    sides.append((iy, ix - 1, 0.5 * dx[ix - 1]))
                if ix < nx - 1:
                    sides.append((iy, ix, 0.5 * dx[ix]))
                mats = {int(cell_reg[c, i]) for c, i, _ in sides if self.cell_is_semi[c, i]}
                if len(mats) < 2:
                    wn[e] = wp[e] = ew[e]
                    continue
            for c, i, half in sides:
                if not self.cell_is_semi[c, i]:
                    continue
                fu = np.exp(np.clip((cvn[c, i] - self.V_n[u]) / vt, -200.0, 0.0))
                fv = np.exp(np.clip((cvn[c, i] - self.V_n[v]) / vt, -200.0, 0.0))
                wn[e] += half * np.sqrt(fu * fv)
                gu = np.exp(np.clip((self.V_p[u] - cvp[c, i]) / vt, -200.0, 0.0))
                gv = np.exp(np.clip((self.V_p[v] - cvp[c, i]) / vt, -200.0, 0.0))
                wp[e] += half * np.sqrt(gu * gv)
        self.si_edge_w_n = wn
        self.si_edge_w_p = wp

    def _build_fixed_charges_and_traps(self) -> None:
        """Assemble polarization sheet charges, explicit sheet charges, bulk traps, and surface traps."""
        m = self.mesh
        nx, ny = m.nx, m.ny
        dx = np.diff(m.x)
        dy = np.diff(m.y)
        quarter = 0.25 * np.outer(dy, dx)

        pol_scale = m.polarization_scale if self.config.polarization_scale is None else self.config.polarization_scale
        fixed_q = np.zeros(self.n_nodes, dtype=np.float64)  # [C/cm] per node

        # 1) Automatic internal semiconductor-semiconductor horizontal polarization sheet charges
        if m.auto_polarization and abs(pol_scale) > 0.0:
            cr = m.cell_region
            for iy in range(1, ny - 1):
                for ix in range(nx - 1):
                    r_lo = int(cr[iy - 1, ix])
                    r_hi = int(cr[iy, ix])
                    if r_lo == r_hi:
                        continue
                    m_lo = self.region_materials[r_lo]
                    m_hi = self.region_materials[r_hi]
                    if not (m_lo.is_semiconductor and m_hi.is_semiconductor):
                        continue
                    sigma = interface_polarization_charge(m_hi, m_lo, scale=pol_scale)
                    if abs(sigma) > 0.0:
                        half_q = 0.5 * dx[ix] * sigma
                        fixed_q[iy * nx + ix] += half_q
                        fixed_q[iy * nx + (ix + 1)] += half_q

        # 2) Explicit sheet charges (e.g., top-surface bound charge or fixed oxide charge)
        for sc in m.sheet_charges:
            # Scale polarization-named sheet charges consistently if config overrides polarization_scale
            s_factor = 1.0
            if (
                self.config.polarization_scale is not None
                and m.polarization_scale != 0.0
                and sc.name.startswith("pol_")
            ):
                s_factor = self.config.polarization_scale / m.polarization_scale
            np.add.at(fixed_q, sc.node_indices, Q_E * (sc.sigma_cm2 * s_factor) * sc.edge_lengths_cm)

        self.fixed_charge_full = fixed_q  # [C/cm]
        self.has_polarization = bool(np.any(np.abs(fixed_q) > 0.0))

        # 3) Bulk trap control volumes per trap definition
        self._bulk_trap_specs: list[tuple[np.ndarray, float, float, float, float, str, str]] = []
        if self.config.enable_traps:
            for bt in m.bulk_traps:
                if bt.conc <= 0.0:
                    continue
                if bt.node_mask is not None:
                    vol_t = np.where(bt.node_mask, self.vol_semi, 0.0)
                elif bt.region_ids:
                    cm = np.isin(m.cell_region, bt.region_ids)
                    vt_2d = np.zeros((ny, nx), dtype=np.float64)
                    qa = np.where(cm, quarter, 0.0)
                    vt_2d[:-1, :-1] += qa
                    vt_2d[:-1, 1:] += qa
                    vt_2d[1:, :-1] += qa
                    vt_2d[1:, 1:] += qa
                    vol_t = vt_2d.ravel()
                else:
                    vol_t = self.vol_semi.copy()
                self._bulk_trap_specs.append(
                    (vol_t, bt.conc, bt.energy_eV, bt.sigma_n, bt.sigma_p, bt.kind, bt.ref)
                )

        # 4) Surface traps
        self._surface_traps = list(m.surface_traps) if self.config.enable_traps else []
    def _init_rust_solver(self) -> None:
        try:
            from simtcad import _core
        except ImportError as exc:
            raise RuntimeError(
                "Rust engine requested (engine='rust'), but simtcad._core is not built. "
                "Build it with: maturin develop --release"
            ) from exc

        contacts = [
            (
                c.name,
                c.kind,
                [int(i) for i in c.node_indices.tolist()],
                float(c.workfunction_shift),
            )
            for c in self.mesh.contacts.values()
        ]
        self._rust_solver = _core.RustSolver2D(
            np.ascontiguousarray(self.mesh.x, dtype=np.float64),
            np.ascontiguousarray(self.mesh.y, dtype=np.float64),
            np.ascontiguousarray(self.mesh.cell_region, dtype=np.int32),
            np.ascontiguousarray(self.mesh.net_doping, dtype=np.float64),
            np.ascontiguousarray(self.mesh.total_doping, dtype=np.float64),
            contacts,
            float(self.mesh.width),
            asdict(self.mat),
            asdict(self.config),
        )

    def _wrap_rust_result(self, r) -> SolverResult:
        psi2d = np.asarray(r.psi(), dtype=np.float64)
        n2d = np.asarray(r.n(), dtype=np.float64)
        p2d = np.asarray(r.p(), dtype=np.float64)
        self.psi = psi2d.ravel().copy()
        self.n = n2d.ravel().copy()
        self.p = p2d.ravel().copy()
        self._initialized = True
        cnt, t_asm, t_ls = self._rust_solver.stats()
        self.linear_solve_count = int(cnt)
        self.assembly_time_s = float(t_asm)
        self.linear_solve_time_s = float(t_ls)
        return SolverResult(
            biases=dict(r.biases),
            psi=psi2d,
            n=n2d,
            p=p2d,
            currents=dict(r.currents),
            converged=bool(r.converged),
            iterations=int(r.iterations),
            residual_norm=float(r.residual_norm),
            mesh=self.mesh,
        )

    def _linsolve(self, J, rhs: np.ndarray) -> np.ndarray:
        """Solve the Newton linear system with the configured backend (default: SuperLU)."""
        self.linear_solve_count += 1
        t0 = time.perf_counter()
        try:
            if self._linear_backend == "superlu":
                return spsolve(J, rhs)
            from simtcad.device.linsolve import solve_linear

            return solve_linear(
                J, rhs, self._linear_backend,
                rtol=self.config.linear_rtol, maxiter=self.config.linear_maxiter,
            )
        finally:
            self.linear_solve_time_s += time.perf_counter() - t0

    def _build_edges(self) -> None:
        """Build undirected edge arrays (u, v) with lengths, Poisson weights, and semiconductor flux widths."""
        m = self.mesh
        nx, ny = m.nx, m.ny
        dx = np.diff(m.x)
        dy = np.diff(m.y)
        eps_cell = self.cell_eps
        is_semi_cell = self.cell_is_semi

        u_list, v_list, d_list, eps_w_list, semi_w_list = [], [], [], [], []

        for iy in range(ny):
            for ix in range(nx - 1):
                u = iy * nx + ix
                v = iy * nx + (ix + 1)
                ew = 0.0
                sw = 0.0
                if iy > 0:
                    half_dy = 0.5 * dy[iy - 1]
                    ew += eps_cell[iy - 1, ix] * half_dy
                    if is_semi_cell[iy - 1, ix]:
                        sw += half_dy
                if iy < ny - 1:
                    half_dy = 0.5 * dy[iy]
                    ew += eps_cell[iy, ix] * half_dy
                    if is_semi_cell[iy, ix]:
                        sw += half_dy
                u_list.append(u)
                v_list.append(v)
                d_list.append(dx[ix])
                eps_w_list.append(ew)
                semi_w_list.append(sw)

        for iy in range(ny - 1):
            for ix in range(nx):
                u = iy * nx + ix
                v = (iy + 1) * nx + ix
                ew = 0.0
                sw = 0.0
                if ix > 0:
                    half_dx = 0.5 * dx[ix - 1]
                    ew += eps_cell[iy, ix - 1] * half_dx
                    if is_semi_cell[iy, ix - 1]:
                        sw += half_dx
                if ix < nx - 1:
                    half_dx = 0.5 * dx[ix]
                    ew += eps_cell[iy, ix] * half_dx
                    if is_semi_cell[iy, ix]:
                        sw += half_dx
                u_list.append(u)
                v_list.append(v)
                d_list.append(dy[iy])
                eps_w_list.append(ew)
                semi_w_list.append(sw)

        self.edge_u = np.array(u_list, dtype=np.int64)
        self.edge_v = np.array(v_list, dtype=np.int64)
        self.edge_d = np.array(d_list, dtype=np.float64)
        self.edge_eps_w = np.array(eps_w_list, dtype=np.float64)
        self.edge_si_w = np.array(semi_w_list, dtype=np.float64)
        self.edge_pois_coeff = self.edge_eps_w / self.edge_d

        si_e = self.edge_si_w > 0.0
        self.si_edge_u = self.edge_u[si_e]
        self.si_edge_v = self.edge_v[si_e]
        self.si_edge_d = self.edge_d[si_e]
        self.si_edge_w = self.edge_si_w[si_e]
        self._build_hetero_carrier_edge_widths()

        # Precompute heterojunction band-potential differences across each semiconductor edge
        self.si_edge_dVn = self.V_n[self.si_edge_v] - self.V_n[self.si_edge_u]
        self.si_edge_dVp = self.V_p[self.si_edge_v] - self.V_p[self.si_edge_u]
        self.si_edge_is_horiz = (self.si_edge_u // self.mesh.nx) == (self.si_edge_v // self.mesh.nx)

    def _apply_bandgap_narrowing(self) -> None:
        """Apply apparent BGN: split Delta Eg symmetrically, n_ie^2 = ni^2 exp(dEg / V_T)."""
        model = str(getattr(self.config, "bgn_model", "none")).lower()
        self.node_dEg_bgn = np.zeros(self.n_nodes, dtype=np.float64)
        if model in ("none", "off", ""):
            return
        from simtcad.device.mobility_models import bandgap_narrowing
        dEg = bandgap_narrowing(self.tot_dop, model)
        # BGN applies to silicon only (models are Si-specific)
        is_si = np.zeros(self.n_nodes, dtype=bool)
        for rid, rmat in self.region_materials.items():
            if rmat.is_semiconductor and rmat.name.lower() in ("silicon", "si"):
                is_si |= self.node_region_id == rid
        dEg = np.where(is_si, dEg, 0.0)
        if not np.any(dEg > 0.0):
            return
        vt = self.V_T
        self.node_dEg_bgn = dEg
        self.E_c0 = self.E_c0 - 0.5 * dEg
        self.E_v0 = self.E_v0 + 0.5 * dEg
        self.node_Eg = self.node_Eg - dEg
        self.node_ni = self.node_ni * np.exp(dEg / (2.0 * vt))
        self.V_n = self.V_n + 0.5 * dEg
        self.V_p = self.V_p - 0.5 * dEg

    def _apply_srh_lifetime_model(self) -> None:
        """Doping/temperature dependent SRH lifetimes (Scharfetter relation)."""
        model = str(getattr(self.config, "srh_lifetime_model", "constant")).lower()
        temp_dep = bool(getattr(self.config, "srh_temp_dependence", False))
        if model in ("constant", "off", "") and not temp_dep:
            return
        from simtcad.device.mobility_models import srh_lifetime_doping
        prm = {}
        # Use the material lifetimes as tau_max when they differ from defaults
        tn, tp = srh_lifetime_doping(
            self.tot_dop, T=self.mat.T, doping_dep=(model in ("doping", "scharfetter")), temp_dep=temp_dep,
        )
        self.node_tau_n = np.where(self.is_semi, tn, self.node_tau_n)
        self.node_tau_p = np.where(self.is_semi, tp, self.node_tau_p)

    def _compute_low_field_mobility(self) -> None:
        """Compute per-edge low-field electron and hole mobilities and high-field parameters."""
        eu, ev = self.si_edge_u, self.si_edge_v
        n_e = eu.size
        # Gather per-node material mobility parameters
        n_nodes = self.n_nodes
        mu_n0 = np.full(n_nodes, self.ref_mat.mu_n0)
        mu_p0 = np.full(n_nodes, self.ref_mat.mu_p0)
        mu_2deg = np.full(n_nodes, self.ref_mat.mu_2deg)
        mu_n_min = np.full(n_nodes, self.ref_mat.mu_n_min)
        mu_n_max = np.full(n_nodes, self.ref_mat.mu_n_max)
        Nref_n = np.full(n_nodes, self.ref_mat.Nref_n)
        alpha_n = np.full(n_nodes, self.ref_mat.alpha_n)
        mu_p_min = np.full(n_nodes, self.ref_mat.mu_p_min)
        mu_p_max = np.full(n_nodes, self.ref_mat.mu_p_max)
        Nref_p = np.full(n_nodes, self.ref_mat.Nref_p)
        alpha_p = np.full(n_nodes, self.ref_mat.alpha_p)
        vsat_n = np.full(n_nodes, self.ref_mat.vsat_n)
        vsat_p = np.full(n_nodes, self.ref_mat.vsat_p)
        beta_n = np.full(n_nodes, self.ref_mat.beta_n)
        beta_p = np.full(n_nodes, self.ref_mat.beta_p)

        for rid, rmat in self.region_materials.items():
            if not rmat.is_semiconductor:
                continue
            nm = self.node_region_id == rid
            if not np.any(nm):
                continue
            mu_n0[nm] = rmat.mu_n0
            mu_p0[nm] = rmat.mu_p0
            mu_2deg[nm] = rmat.mu_2deg
            mu_n_min[nm] = rmat.mu_n_min
            mu_n_max[nm] = rmat.mu_n_max
            Nref_n[nm] = rmat.Nref_n
            alpha_n[nm] = rmat.alpha_n
            mu_p_min[nm] = rmat.mu_p_min
            mu_p_max[nm] = rmat.mu_p_max
            Nref_p[nm] = rmat.Nref_p
            alpha_p[nm] = rmat.alpha_p
            vsat_n[nm] = rmat.vsat_n
            vsat_p[nm] = rmat.vsat_p
            beta_n[nm] = rmat.beta_n
            beta_p[nm] = rmat.beta_p

        avg = lambda a: 0.5 * (a[eu] + a[ev])
        self._edge_vsat_n = avg(vsat_n)
        self._edge_vsat_p = avg(vsat_p)
        self._edge_beta_n = avg(beta_n)
        self._edge_beta_p = avg(beta_p)

        model = self.config.mobility_model
        from simtcad.device.mobility_models import parse_mobility_model
        self.mob_spec = parse_mobility_model(model)
        self._edge_N = 0.5 * (self.tot_dop[eu] + self.tot_dop[ev])
        self._edge_Nd = 0.5 * (self.Nd[eu] + self.Nd[ev])
        self._edge_Na = 0.5 * (self.Na[eu] + self.Na[ev])
        if self.mob_spec.surface == "lombardi":
            self._build_normal_field_stencil()
        if model == "constant" or self.mob_spec.bulk == "constant":
            self.mu_n_low = avg(mu_n0)
            self.mu_p_low = avg(mu_p0)
        elif self.mob_spec.bulk == "masetti":
            from simtcad.device.mobility_models import masetti_mobility
            self.mu_n_low, self.mu_p_low = masetti_mobility(
                self._edge_Nd, self._edge_Na, n_dopant=self.config.masetti_donor, T=self.mat.T)
        elif self.mob_spec.bulk == "philips":
            from simtcad.device.mobility_models import philips_mobility
            self.mu_n_low, self.mu_p_low = philips_mobility(
                self._edge_Nd, self._edge_Na, self._edge_Nd, self._edge_Na, T=self.mat.T,
                carrier_carrier=self.mob_spec.carrier_carrier)
        else:
            N_edge = 0.5 * (self.tot_dop[eu] + self.tot_dop[ev])
            self.mu_n_low, self.mu_p_low = caughey_thomas_arrays(
                N_edge,
                avg(mu_n_min), avg(mu_n_max), avg(Nref_n), avg(alpha_n),
                avg(mu_p_min), avg(mu_p_max), avg(Nref_p), avg(alpha_p),
            )
            if model in ("gan_2deg", "gan_farahmand") and self.mesh.channel_2deg_mask is not None:
                ch = self.mesh.channel_2deg_mask.ravel()
                in_ch = ch[eu] & ch[ev]
                self.mu_n_low = np.where(in_ch, avg(mu_2deg), self.mu_n_low)

    def _build_normal_field_stencil(self) -> None:
        """Precompute, for every semiconductor edge, the stencil of adjacent edges whose
        field is normal to the Si/insulator interface (interface-normal component).

        Planar devices: the interface is horizontal, so the normal field is the vertical
        field E_y.  For each node we average the silicon-side vertical edges touching it
        (oxide-side edges are excluded because eps_ox E_ox != eps_si E_si).  If the mesh
        has vertical insulator interfaces (e.g. trench sidewalls) and no horizontal ones,
        the horizontal field E_x is used instead.
        """
        m = self.mesh
        nx = m.nx
        eu_all, ev_all = self.edge_u, self.edge_v
        horiz_all = (eu_all // nx) == (ev_all // nx)
        semi_e = self.edge_si_w > 0.0
        # interface orientation detection from cell adjacency
        cr = m.cell_region
        semi_c = self.cell_is_semi
        ncy, ncx = cr.shape
        h_iface = 0
        v_iface = 0
        if ncy > 1:
            h_iface = int(np.sum(semi_c[1:, :] != semi_c[:-1, :]))
        if ncx > 1:
            v_iface = int(np.sum(semi_c[:, 1:] != semi_c[:, :-1]))
        use_vertical_component = not (v_iface > 0 and h_iface == 0)
        self._normal_is_vertical = use_vertical_component
        cand = (~horiz_all) if use_vertical_component else horiz_all
        cand = cand & semi_e
        idx_c = np.where(cand)[0]
        # map node -> candidate edges
        from collections import defaultdict
        node_edges: dict[int, list[int]] = defaultdict(list)
        for ie in idx_c:
            node_edges[int(eu_all[ie])].append(int(ie))
            node_edges[int(ev_all[ie])].append(int(ie))
        rows_e, rows_c, w = [], [], []
        for k, (a, b) in enumerate(zip(self.si_edge_u, self.si_edge_v)):
            lst = node_edges.get(int(a), []) + node_edges.get(int(b), [])
            if not lst:
                continue
            wk = 1.0 / len(lst)
            for ie in lst:
                rows_e.append(k)
                rows_c.append(ie)
                w.append(wk)
        n_se = self.si_edge_u.size
        self._nf_matrix = sparse.csr_matrix(
            (np.asarray(w), (np.asarray(rows_e, dtype=np.int64), np.asarray(rows_c, dtype=np.int64))),
            shape=(n_se, eu_all.size),
        )
        self._nf_all_d = self.edge_d

    def _normal_field_edges(self, psi: np.ndarray) -> np.ndarray:
        """Magnitude of the interface-normal field [V/cm] on each semiconductor edge."""
        E_all = np.abs(psi[self.edge_v] - psi[self.edge_u]) / self._nf_all_d
        return np.asarray(self._nf_matrix.dot(E_all)).ravel()

    def _edge_mobilities(
        self, psi: np.ndarray, with_deriv: bool = False,
        n: np.ndarray | None = None, p: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        spec = getattr(self, "mob_spec", None)
        if spec is not None and not spec.legacy and (
            spec.surface == "lombardi" or spec.bulk in ("philips", "masetti")
        ):
            return self._edge_mobilities_advanced(psi, with_deriv, n, p)
        model = self.config.mobility_model
        if model in ("canali", "gan_canali", "gan_2deg"):
            dpsi_e = psi[self.si_edge_v] - psi[self.si_edge_u]
            E_edge = np.abs(dpsi_e) / self.si_edge_d
            if model == "gan_2deg":
                E_edge = np.where(self.si_edge_is_horiz, E_edge, 0.0)
            mu_n, mu_p = canali_arrays(
                self.mu_n_low, self.mu_p_low, E_edge,
                self._edge_vsat_n, self._edge_vsat_p, self._edge_beta_n, self._edge_beta_p,
            )
            if not with_deriv:
                return mu_n, mu_p
            sgn = np.sign(dpsi_e)
            un = (self.mu_n_low * E_edge / self._edge_vsat_n) ** self._edge_beta_n
            up = (self.mu_p_low * E_edge / self._edge_vsat_p) ** self._edge_beta_p
            E_safe = np.maximum(E_edge, 1.0e-12)
            dmun_dE = np.where(E_edge > 1.0e-12, -mu_n * un / (E_safe * (1.0 + un)), 0.0)
            dmup_dE = np.where(E_edge > 1.0e-12, -mu_p * up / (E_safe * (1.0 + up)), 0.0)
            return mu_n, mu_p, dmun_dE * (sgn / self.si_edge_d), dmup_dE * (sgn / self.si_edge_d)
        if model == "gan_farahmand":
            dpsi_e = psi[self.si_edge_v] - psi[self.si_edge_u]
            E_edge = np.abs(dpsi_e) / self.si_edge_d
            mu_n = farahmand_gan_electron_mobility(self.mu_n_low, E_edge)
            _, mu_p = canali_arrays(
                self.mu_n_low, self.mu_p_low, E_edge,
                self._edge_vsat_n, self._edge_vsat_p, self._edge_beta_n, self._edge_beta_p,
            )
            if not with_deriv:
                return mu_n, mu_p
            z = np.zeros_like(mu_n)
            return mu_n, mu_p, z, z
        if not with_deriv:
            return self.mu_n_low, self.mu_p_low
        z = np.zeros_like(self.mu_n_low)
        return self.mu_n_low, self.mu_p_low, z, z

    def _edge_mobilities_advanced(
        self, psi: np.ndarray, with_deriv: bool = False,
        n: np.ndarray | None = None, p: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Low-field mobility for Masetti / Philips (+ Lombardi surface), then Canali if selected.

        Derivatives w.r.t. psi are returned only for the Canali parallel-field dependence;
        the dependence on the normal field and on carrier densities is lagged (Picard),
        which converges reliably with the existing damping.
        """
        from simtcad.device.mobility_models import lombardi_surface_mobility, philips_mobility
        spec = self.mob_spec
        eu, ev = self.si_edge_u, self.si_edge_v
        mu_n = self.mu_n_low
        mu_p = self.mu_p_low
        if spec.bulk == "philips" and spec.carrier_carrier:
            nn = self.n if n is None else n
            pp = self.p if p is None else p
            if np.any(nn > 0.0):
                mu_n, mu_p = philips_mobility(
                    self._edge_Nd, self._edge_Na, 0.5 * (nn[eu] + nn[ev]), 0.5 * (pp[eu] + pp[ev]),
                    T=self.mat.T, carrier_carrier=True)
        if spec.surface == "lombardi":
            E_perp = self._normal_field_edges(psi)
            mu_n, mu_p = lombardi_surface_mobility(mu_n, mu_p, E_perp, self._edge_N, T=self.mat.T)
            self.last_E_perp = E_perp
        self.last_mu_n_edge, self.last_mu_p_edge = mu_n, mu_p
        if spec.high_field:
            dpsi_e = psi[ev] - psi[eu]
            E_edge = np.abs(dpsi_e) / self.si_edge_d
            mu_n_lf, mu_p_lf = mu_n, mu_p
            mu_n, mu_p = canali_arrays(
                mu_n_lf, mu_p_lf, E_edge,
                self._edge_vsat_n, self._edge_vsat_p, self._edge_beta_n, self._edge_beta_p,
            )
            if with_deriv:
                sgn = np.sign(dpsi_e)
                un = (mu_n_lf * E_edge / self._edge_vsat_n) ** self._edge_beta_n
                up = (mu_p_lf * E_edge / self._edge_vsat_p) ** self._edge_beta_p
                E_safe = np.maximum(E_edge, 1.0e-12)
                dmun_dE = np.where(E_edge > 1.0e-12, -mu_n * un / (E_safe * (1.0 + un)), 0.0)
                dmup_dE = np.where(E_edge > 1.0e-12, -mu_p * up / (E_safe * (1.0 + up)), 0.0)
                return mu_n, mu_p, dmun_dE * (sgn / self.si_edge_d), dmup_dE * (sgn / self.si_edge_d)
            return mu_n, mu_p
        if not with_deriv:
            return mu_n, mu_p
        z = np.zeros_like(mu_n)
        return mu_n, mu_p, z, z

    def _solve_local_neutrality(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute local thermal-equilibrium neutral (psi, n, p) at every semiconductor node."""
        vt = self.V_T
        psi_eq = np.zeros(self.n_nodes, dtype=np.float64)
        n_eq = np.zeros(self.n_nodes, dtype=np.float64)
        p_eq = np.zeros(self.n_nodes, dtype=np.float64)

        semi = self.is_semi
        if not np.any(semi):
            return psi_eq, n_eq, p_eq

        # Initial guess from full-ionization analytical formula
        C = self.net_dop[semi]
        ni_s = np.maximum(self.node_ni[semi], 1.0e-200)
        Nc_s = self.node_Nc[semi]
        Nv_s = self.node_Nv[semi]
        Ec0_s = self.E_c0[semi]
        Ev0_s = self.E_v0[semi]
        Nd_s = self.Nd[semi]
        Na_s = self.Na[semi]
        ED_s = self.node_E_D[semi] if self.config.enable_incomplete_ionization else np.zeros_like(Nd_s)
        EA_s = self.node_E_A[semi] if self.config.enable_incomplete_ionization else np.zeros_like(Na_s)
        gD_s = self.node_g_D[semi]
        gA_s = self.node_g_A[semi]

        # Midgap potential psi_mid = 0.5*(Ec0 + Ev0) + 0.5*vt*log(Nv/Nc)
        psi_mid = 0.5 * (Ec0_s + Ev0_s) + 0.5 * vt * np.log(Nv_s / Nc_s)
        # Asymptotically safe initial guess even when ni_s ~ 1e-10
        psi_g = np.where(
            C > 0.0,
            Ec0_s + vt * np.log(np.maximum(C, ni_s) / Nc_s),
            np.where(
                C < 0.0,
                Ev0_s - vt * np.log(np.maximum(-C, ni_s) / Nv_s),
                psi_mid,
            ),
        )

        # Refine with scalar Newton (exact with incomplete ionization, FD or Boltzmann, and arbitrary Eg)
        eta_hi = 500.0 if self._use_fermi else 35.0
        for _ in range(40 if self._use_fermi else 25):
            eta_n = np.clip((psi_g - Ec0_s) / vt, -200.0, eta_hi)
            eta_p = np.clip((Ev0_s - psi_g) / vt, -200.0, eta_hi)
            if self._use_fermi:
                n_loc = Nc_s * fermi_half(eta_n)
                p_loc = Nv_s * fermi_half(eta_p)
                dn_dpsi = Nc_s * fermi_mhalf(eta_n) / vt
                dp_dpsi = -Nv_s * fermi_mhalf(eta_p) / vt
                Nd_p, Na_m, dNd_dn, dNa_dp = incomplete_ionization_fd(
                    Nd_s, Na_s, n_loc, p_loc, Nc_s, Nv_s, ED_s, EA_s, gD_s, gA_s, vt
                )
                f = p_loc - n_loc + Nd_p - Na_m
                df = dp_dpsi - dn_dpsi + dNd_dn * dn_dpsi - dNa_dp * dp_dpsi
            else:
                n_loc = Nc_s * np.exp(eta_n)
                p_loc = Nv_s * np.exp(eta_p)
                Nd_p, Na_m, dNd_dn, dNa_dp = incomplete_ionization(
                    Nd_s, Na_s, n_loc, p_loc, Nc_s, Nv_s, ED_s, EA_s, gD_s, gA_s, vt
                )
                f = p_loc - n_loc + Nd_p - Na_m
                df = (-(p_loc + n_loc) + dNd_dn * n_loc + dNa_dp * p_loc) / vt
            step = np.where(np.abs(df) > 1.0e-200, -f / df, 0.0)
            step = np.clip(step, -5.0 * vt, 5.0 * vt)
            psi_g = psi_g + step
            if float(np.max(np.abs(step))) < 1.0e-12:
                break

        eta_n = np.clip((psi_g - Ec0_s) / vt, -200.0, eta_hi)
        eta_p = np.clip((Ev0_s - psi_g) / vt, -200.0, eta_hi)
        psi_eq[semi] = psi_g
        if self._use_fermi:
            n_eq[semi] = Nc_s * fermi_half(eta_n)
            p_eq[semi] = Nv_s * fermi_half(eta_p)
        else:
            n_eq[semi] = Nc_s * np.exp(eta_n)
            p_eq[semi] = Nv_s * np.exp(eta_p)
        return psi_eq, n_eq, p_eq

    def _precompute_contact_masks(self) -> None:
        self.psi_eq_neutral, self.n_eq_neutral, self.p_eq_neutral = self._solve_local_neutrality()

        self.ohmic_node_mask = np.zeros(self.n_nodes, dtype=bool)
        self.gate_node_mask = np.zeros(self.n_nodes, dtype=bool)
        self.schottky_node_mask = np.zeros(self.n_nodes, dtype=bool)
        for c in self.mesh.contacts.values():
            if c.kind == "ohmic":
                self.ohmic_node_mask[c.node_indices] = True
            elif c.kind == "gate":
                self.gate_node_mask[c.node_indices] = True
            elif c.kind == "schottky":
                self.schottky_node_mask[c.node_indices] = True
        self.psi_dirichlet_mask = self.ohmic_node_mask | self.gate_node_mask | self.schottky_node_mask
        # Schottky contacts with schottky_blocking=False use the thermionic (infinite
        # surface recombination) carrier BC: n, p pinned to the barrier-limited
        # equilibrium densities, independent of bias.  Blocking gates keep n, p free.
        self.schottky_thermionic_mask = np.zeros(self.n_nodes, dtype=bool)
        self.schottky_robin_mask = np.zeros(self.n_nodes, dtype=bool)
        robin_nodes_l: list[np.ndarray] = []
        robin_len_l: list[np.ndarray] = []
        robin_vrn_l: list[np.ndarray] = []
        robin_vrp_l: list[np.ndarray] = []
        robin_me_l: list[np.ndarray] = []
        robin_mh_l: list[np.ndarray] = []
        robin_phib_l: list[np.ndarray] = []
        robin_eps_l: list[np.ndarray] = []
        robin_nbr_l: list[np.ndarray] = []
        robin_dist_l: list[np.ndarray] = []

        nx_m, ny_m = self.mesh.nx, self.mesh.ny
        x_m, y_m = self.mesh.x, self.mesh.y
        for c in self.mesh.contacts.values():
            if c.kind != "schottky":
                continue
            smod = str(getattr(c, "schottky_model", "blocking")).lower().strip()
            blocking = bool(getattr(c, "schottky_blocking", True))
            if smod == "blocking" and not blocking:
                smod = "thermionic"
            if smod == "thermionic":
                self.schottky_thermionic_mask[c.node_indices] = True
            elif smod == "thermionic_tunneling":
                idx_all = np.asarray(c.node_indices, dtype=np.int64)
                idx_s = idx_all[self.is_semi[idx_all] & ~self.ohmic_node_mask[idx_all]]
                if idx_s.size == 0:
                    continue
                self.schottky_robin_mask[idx_s] = True
                # Compute dual contact edge length along the contact and interior normal neighbor for E_s
                iys = idx_s // nx_m
                ixs = idx_s % nx_m
                lengths = np.zeros(idx_s.size, dtype=np.float64)
                nbrs = np.zeros(idx_s.size, dtype=np.int64)
                dists = np.ones(idx_s.size, dtype=np.float64) * 1.0e-7
                # Sort along x for horizontal contacts (standard HEMT gate)
                order = np.argsort(ixs)
                if np.all(iys == iys[0]) and idx_s.size >= 2:
                    xs_ord = x_m[ixs[order]]
                    dx_l = np.diff(xs_ord)
                    l_ord = np.zeros(idx_s.size, dtype=np.float64)
                    l_ord[:-1] += 0.5 * dx_l
                    l_ord[1:] += 0.5 * dx_l
                    lengths[order] = np.maximum(l_ord, 1.0e-8)
                    iy0 = int(iys[0])
                    iy_in = iy0 - 1 if iy0 > 0 else min(iy0 + 1, ny_m - 1)
                    nbrs[:] = iy_in * nx_m + ixs
                    dists[:] = max(abs(float(y_m[iy0] - y_m[iy_in])), 1.0e-8)
                else:
                    # Fallback for vertical or single-node Schottky contacts
                    lengths[:] = max(float(np.min(np.diff(x_m))) if nx_m > 1 else 1.0e-5, 1.0e-8)
                    for k_i, (iy_k, ix_k) in enumerate(zip(iys, ixs)):
                        iy_in = int(iy_k) - 1 if iy_k > 0 else min(int(iy_k) + 1, ny_m - 1)
                        nbrs[k_i] = iy_in * nx_m + int(ix_k)
                        dists[k_i] = max(abs(float(y_m[iy_k] - y_m[iy_in])), 1.0e-8)
                pb_arr = self._contact_schottky_phi_bn(c, idx_s)
                robin_nodes_l.append(idx_s)
                robin_len_l.append(lengths)
                robin_vrn_l.append(np.full(idx_s.size, float(getattr(c, "v_rn", 2.0e7)), dtype=np.float64))
                robin_vrp_l.append(np.full(idx_s.size, float(getattr(c, "v_rp", 5.2e6)), dtype=np.float64))
                robin_me_l.append(np.full(idx_s.size, float(getattr(c, "tunneling_mass_e", 0.20)), dtype=np.float64))
                robin_mh_l.append(np.full(idx_s.size, float(getattr(c, "tunneling_mass_h", 0.80)), dtype=np.float64))
                robin_phib_l.append(pb_arr)
                # Local dielectric constant at contact nodes (default GaN 9.5)
                eps_loc = np.full(idx_s.size, 9.5, dtype=np.float64)
                for k_i, nid in enumerate(idx_s):
                    iy_k, ix_k = int(nid // nx_m), int(nid % nx_m)
                    cy = min(max(iy_k - 1, 0), ny_m - 2)
                    cx = min(max(ix_k, 0), nx_m - 2)
                    rid = int(self.mesh.cell_region[cy, cx])
                    if rid in self.mesh.region_materials:
                        eps_loc[k_i] = float(self.mesh.region_materials[rid].eps_rel)
                robin_eps_l.append(eps_loc)
                robin_nbr_l.append(nbrs)
                robin_dist_l.append(dists)

        self.schottky_thermionic_mask &= self.is_semi & ~self.ohmic_node_mask
        self.carrier_dirichlet_mask = self.ohmic_node_mask | self.schottky_thermionic_mask
        if robin_nodes_l:
            self._srobin_nodes = np.concatenate(robin_nodes_l)
            self._srobin_si = self.node_to_si[self._srobin_nodes]
            self._srobin_len = np.concatenate(robin_len_l)
            self._srobin_vrn = np.concatenate(robin_vrn_l)
            self._srobin_vrp = np.concatenate(robin_vrp_l)
            self._srobin_me = np.concatenate(robin_me_l)
            self._srobin_mh = np.concatenate(robin_mh_l)
            self._srobin_phib = np.concatenate(robin_phib_l)
            self._srobin_eps = np.concatenate(robin_eps_l)
            self._srobin_nbr = np.concatenate(robin_nbr_l)
            self._srobin_dist = np.concatenate(robin_dist_l)
        else:
            self._srobin_nodes = np.array([], dtype=np.int64)
            self._srobin_si = np.array([], dtype=np.int64)

    def _contact_schottky_phi_bn(self, c: Contact, idx: np.ndarray) -> np.ndarray:
        """Compute electron Schottky barrier height phi_Bn [eV] with Cowley-Sze Fermi-level pinning.

        Validation status of the Schottky p-GaN gate Vth: UNVALIDATED. The ideal
        Schottky-Mott Ni/p-GaN contact gives a hole barrier of about 2.35 eV, versus
        about 0.6-1.1 eV reported for real contacts; the optional Cowley-Sze pinning
        (fermi_pinning_S < 1) is an experiment, not a calibrated model. The Robin
        Jacobian includes finite-difference dpsi terms of the barrier lowering, but
        p-GaN gate sweeps still fail to converge around Vg = 2 V and the extracted
        Vth depends on the sweep direction.

        When fermi_pinning_S < 1.0 and cnl_from_ev_eV is provided:
            phi_Bn = S * (Phi_M - chi) + (1 - S) * (Eg - E_CNL_from_Ev)
            phi_Bp = Eg - phi_Bn = S * (Eg + chi - Phi_M) + (1 - S) * E_CNL_from_Ev
        """
        idx_a = np.asarray(idx, dtype=np.int64)
        if c.barrier_height_eV is not None:
            return np.full(idx_a.size, float(c.barrier_height_eV), dtype=np.float64)
        if c.workfunction_eV is not None:
            phi_mott = float(c.workfunction_eV) - self.node_chi[idx_a]
            S = float(getattr(c, "fermi_pinning_S", 1.0))
            cnl = getattr(c, "cnl_from_ev_eV", None)
            if S < 1.0 and cnl is not None:
                return S * phi_mott + (1.0 - S) * (self.node_Eg[idx_a] - float(cnl))
            return np.asarray(phi_mott, dtype=np.float64)
        return np.full(idx_a.size, 1.0, dtype=np.float64)

    def _contact_dirichlet_values(
        self, biases: dict[str, float]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        psi_bc = np.zeros(self.n_nodes, dtype=np.float64)
        n_bc = self.n_eq_neutral.copy()
        p_bc = self.p_eq_neutral.copy()
        for name, c in self.mesh.contacts.items():
            vb = float(biases.get(name, 0.0))
            if c.kind == "ohmic":
                psi_bc[c.node_indices] = self.psi_eq_neutral[c.node_indices] + vb
            elif c.kind == "gate":
                psi_bc[c.node_indices] = vb - c.workfunction_shift
            elif c.kind == "schottky":
                phi_b = self._contact_schottky_phi_bn(c, c.node_indices)
                psi_bc[c.node_indices] = self._E_c0_base[c.node_indices] - phi_b + vb
                if not getattr(c, "schottky_blocking", True):
                    idx = c.node_indices[self.schottky_thermionic_mask[c.node_indices]]
                    pb = np.broadcast_to(np.asarray(phi_b, dtype=np.float64), np.shape(c.node_indices))[
                        self.schottky_thermionic_mask[c.node_indices]]
                    vt = self.V_T
                    n_bc[idx] = self.node_Nc[idx] * np.exp(-pb / vt)
                    p_bc[idx] = self.node_Nv[idx] * np.exp(-(self.node_Eg[idx] - pb) / vt)
        return psi_bc, n_bc, p_bc

    def _eval_schottky_robin_terms(
        self, psi: np.ndarray, n: np.ndarray, p: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray]]:
        """Return (r_si, In_sr, Ip_sr, dIn_dn, dIp_dp, (dIn_dpsi_nbr, dIp_dpsi_nbr)) for Robin Schottky nodes.

        In_sr = Q_E * L_c * v_rn_eff * (n - n_0)  (enters F_n with minus sign)
        Ip_sr = Q_E * L_c * v_rp_eff * (p - p_0)  (enters F_p with plus sign)
        """
        r_nodes = self._srobin_nodes
        r_si = self._srobin_si
        vt = self.V_T
        dpsi_rn = psi[r_nodes] - psi[self._srobin_nbr]
        E_s = np.abs(dpsi_rn) / self._srobin_dist
        sgn_dpsi = np.where(dpsi_rn >= 0.0, 1.0, -1.0)
        phi_bn = np.maximum(self._srobin_phib, 0.05)
        phi_bp = np.maximum(self.node_Eg[r_nodes] - self._srobin_phib, 0.05)

        def _eval_at_E(E_val: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            dphi_ifbl = np.sqrt(
                np.maximum(Q_E * E_val / (4.0 * np.pi * 8.8541878128e-14 * self._srobin_eps), 0.0)
            )
            dphi_n = np.minimum(dphi_ifbl, 0.35 * phi_bn)
            dphi_p = np.minimum(dphi_ifbl, 0.35 * phi_bp)
            phi_bn_eff = np.maximum(phi_bn - dphi_n, 0.05)
            phi_bp_eff = np.maximum(phi_bp - dphi_p, 0.05)
            twkb_n = _schottky_tfe_transmission(E_val, phi_bn_eff, self._srobin_me, vt)
            twkb_p = _schottky_tfe_transmission(E_val, phi_bp_eff, self._srobin_mh, vt)
            exp_n = np.exp(-phi_bn_eff / vt)
            exp_p = np.exp(-phi_bp_eff / vt)
            fac_n = 1.0 + twkb_n * np.exp(np.minimum(phi_bn_eff / vt, 300.0))
            fac_p = 1.0 + twkb_p * np.exp(np.minimum(phi_bp_eff / vt, 300.0))
            gn_l = Q_E * self._srobin_len * self._srobin_vrn * fac_n
            gp_l = Q_E * self._srobin_len * self._srobin_vrp * fac_p
            In_l = gn_l * n[r_nodes] - Q_E * self._srobin_len * self._srobin_vrn * self.node_Nc[r_nodes] * (exp_n + twkb_n)
            Ip_l = gp_l * p[r_nodes] - Q_E * self._srobin_len * self._srobin_vrp * self.node_Nv[r_nodes] * (exp_p + twkb_p)
            return In_l, Ip_l, gn_l, gp_l

        In_sr, Ip_sr, gn, gp = _eval_at_E(E_s)
        dE = np.maximum(1.0e-4 * E_s, 1.0e2)
        In_p, Ip_p, _, _ = _eval_at_E(E_s + dE)
        # dE_s / d(psi_nbr) = -sgn_dpsi / dist
        dIn_dpsi_nbr = ((In_p - In_sr) / dE) * (-sgn_dpsi / self._srobin_dist)
        dIp_dpsi_nbr = ((Ip_p - Ip_sr) / dE) * (-sgn_dpsi / self._srobin_dist)
        return r_si, In_sr, Ip_sr, gn, gp, (dIn_dpsi_nbr, dIp_dpsi_nbr)

    def _eval_dopants_and_traps(
        self, n: np.ndarray, p: np.ndarray, pol_factor: float = 1.0
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute total fixed+ionized+trap charge Q_extra [C/cm] per node and dQ/dn, dQ/dp [C*cm^2]."""
        vt = self.V_T
        q_node = pol_factor * self.fixed_charge_full.copy()
        dq_dn = np.zeros(self.n_nodes, dtype=np.float64)
        dq_dp = np.zeros(self.n_nodes, dtype=np.float64)

        si = self.si_nodes
        if self.config.enable_incomplete_ionization and self.is_hetero:
            ii_fn = incomplete_ionization_fd if self._use_fermi else incomplete_ionization
            Nd_p, Na_m, dNd_dn, dNa_dp = ii_fn(
                self.Nd[si], self.Na[si], n[si], p[si],
                self.node_Nc[si], self.node_Nv[si],
                self.node_E_D[si], self.node_E_A[si],
                self.node_g_D[si], self.node_g_A[si], vt,
            )
            q_node[si] += Q_E * self.vol_semi[si] * (Nd_p - Na_m)
            dq_dn[si] += Q_E * self.vol_semi[si] * dNd_dn
            dq_dp[si] -= Q_E * self.vol_semi[si] * dNa_dp
        else:
            q_node[si] += Q_E * self.vol_semi[si] * self.net_dop[si]

        # Bulk traps
        for vol_t, conc, energy_eV, sig_n, sig_p, kind, ref in self._bulk_trap_specs:
            active = vol_t > 0.0
            if not np.any(active):
                continue
            et_ec = energy_eV if ref == "Ec" else (self.node_Eg[active] - energy_eV)
            rho_q, dr_dn, dr_dp = srh_trap_charge(
                n[active], p[active],
                self.node_Nc[active], self.node_Nv[active], self.node_Eg[active],
                et_ec, conc, sig_n, sig_p, vt, kind=kind,
            )
            q_node[active] += Q_E * vol_t[active] * rho_q
            dq_dn[active] += Q_E * vol_t[active] * dr_dn
            dq_dp[active] += Q_E * vol_t[active] * dr_dp

        # Surface traps
        for st in self._surface_traps:
            idx = st.node_indices
            et_ec = st.energy_eV if st.ref == "Ec" else (self.node_Eg[idx] - st.energy_eV)
            rho_q, dr_dn, dr_dp = srh_trap_charge(
                n[idx], p[idx],
                self.node_Nc[idx], self.node_Nv[idx], self.node_Eg[idx],
                et_ec, st.conc_cm2, st.sigma_n, st.sigma_p, vt, kind=st.kind,
            )
            np.add.at(q_node, idx, Q_E * st.edge_lengths_cm * rho_q * pol_factor)
            np.add.at(dq_dn, idx, Q_E * st.edge_lengths_cm * dr_dn * pol_factor)
            np.add.at(dq_dp, idx, Q_E * st.edge_lengths_cm * dr_dp * pol_factor)

        return q_node, dq_dn, dq_dp

    def _band_edges_2d(self, psi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        Ec = (self.E_c0 - psi).reshape(self.mesh.ny, self.mesh.nx).copy()
        Ev = (self.E_v0 - psi).reshape(self.mesh.ny, self.mesh.nx).copy()
        return Ec, Ev

    def _solve_equilibrium_step(
        self,
        psi_init: np.ndarray,
        psi_bc: np.ndarray,
        L_pois: sparse.csr_matrix,
        pol_factor: float,
    ) -> tuple[np.ndarray, bool, int, float]:
        """Solve nonlinear Poisson at thermal equilibrium for a given polarization scale factor."""
        vt = self.V_T
        psi = psi_init.copy()
        psi[self.psi_dirichlet_mask] = psi_bc[self.psi_dirichlet_mask]
        free_mask = ~self.psi_dirichlet_mask
        converged = False
        res_norm = np.inf
        it = 0

        eta_hi = 500.0 if self._use_fermi else 35.0
        for it in range(1, max(self.config.max_newton_iter, 80) + 1):
            eta_n = np.clip((psi - self.E_c0) / vt, -200.0, eta_hi)
            eta_p = np.clip((self.E_v0 - psi) / vt, -200.0, eta_hi)
            if self._use_fermi:
                n = np.where(self.is_semi, self.node_Nc * fermi_half(eta_n), 0.0)
                p = np.where(self.is_semi, self.node_Nv * fermi_half(eta_p), 0.0)
                dn_dpsi = np.where(self.is_semi, self.node_Nc * fermi_mhalf(eta_n) / vt, 0.0)
                dp_dpsi = np.where(self.is_semi, -self.node_Nv * fermi_mhalf(eta_p) / vt, 0.0)
                q_ext, dq_dn, dq_dp = self._eval_dopants_and_traps(n, p, pol_factor=pol_factor)
                rho = Q_E * (self.vol_p * p - self.vol_n * n) + q_ext
                drho_dpsi = (
                    Q_E * (self.vol_p * dp_dpsi - self.vol_n * dn_dpsi)
                    + dq_dn * dn_dpsi
                    + dq_dp * dp_dpsi
                )
            else:
                n = np.where(self.is_semi, self.node_Nc * np.exp(eta_n), 0.0)
                p = np.where(self.is_semi, self.node_Nv * np.exp(eta_p), 0.0)
                q_ext, dq_dn, dq_dp = self._eval_dopants_and_traps(n, p, pol_factor=pol_factor)
                rho = Q_E * (self.vol_p * p - self.vol_n * n) + q_ext
                drho_dpsi = (
                    -Q_E * (self.vol_p * p + self.vol_n * n)
                    + dq_dn * n
                    - dq_dp * p
                ) / vt

            F = L_pois.dot(psi) - rho
            F[self.psi_dirichlet_mask] = psi[self.psi_dirichlet_mask] - psi_bc[self.psi_dirichlet_mask]

            J = L_pois - sparse.diags(drho_dpsi, format="csr")
            J = J.tolil()
            for k in np.where(self.psi_dirichlet_mask)[0]:
                J.rows[k] = [int(k)]
                J.data[k] = [1.0]
            J = J.tocsr()

            dpsi = self._linsolve(J, -F)
            max_step = float(np.max(np.abs(dpsi)) / vt)
            if max_step > 1.0:
                dpsi = np.sign(dpsi) * vt * np.log1p(np.abs(dpsi) / vt)

            psi = psi + dpsi
            psi[self.psi_dirichlet_mask] = psi_bc[self.psi_dirichlet_mask]
            res_norm = float(np.linalg.norm(F[free_mask], ord=np.inf)) if np.any(free_mask) else 0.0

            if float(np.max(np.abs(dpsi))) < self.config.psi_tol:
                converged = True
                break

        return psi, converged, it, res_norm

    def solve_equilibrium(self, biases: dict[str, float] | None = None) -> SolverResult:
        """Solve nonlinear Poisson equation at thermal equilibrium (with polarization ramp if needed)."""
        if self._dg2d is not None:
            return self._dg2d.solve_equilibrium(biases)
        return self._solve_equilibrium_classical(biases)

    def _solve_equilibrium_classical(self, biases: dict[str, float] | None = None) -> SolverResult:
        biases = biases or {name: 0.0 for name in self.mesh.contacts}
        if self._rust_solver is not None:
            return self._wrap_rust_result(
                self._rust_solver.solve_equilibrium({k: float(v) for k, v in biases.items()})
            )
        psi_bc, n_bc, p_bc = self._contact_dirichlet_values(biases)
        vt = self.V_T

        psi = np.where(self.is_semi, self.psi_eq_neutral, 0.0)
        psi[self.psi_dirichlet_mask] = psi_bc[self.psi_dirichlet_mask]

        u, v, c = self.edge_u, self.edge_v, self.edge_pois_coeff
        rows = np.concatenate([u, v, u, v])
        cols = np.concatenate([u, v, v, u])
        vals = np.concatenate([c, c, -c, -c])
        L_pois = sparse.coo_matrix((vals, (rows, cols)), shape=(self.n_nodes, self.n_nodes)).tocsr()

        ramp_steps = [0.0, 0.25, 0.5, 0.75, 1.0] if self.has_polarization else [1.0]
        total_it = 0
        converged = False
        res_norm = np.inf
        for pf in ramp_steps:
            psi, converged, it, res_norm = self._solve_equilibrium_step(psi, psi_bc, L_pois, pf)
            total_it += it

        eta_hi = 500.0 if self._use_fermi else 35.0
        eta_n = np.clip((psi - self.E_c0) / vt, -200.0, eta_hi)
        eta_p = np.clip((self.E_v0 - psi) / vt, -200.0, eta_hi)
        if self._use_fermi:
            n = np.where(self.is_semi, self.node_Nc * fermi_half(eta_n), 0.0)
            p = np.where(self.is_semi, self.node_Nv * fermi_half(eta_p), 0.0)
        else:
            n = np.where(self.is_semi, self.node_Nc * np.exp(eta_n), 0.0)
            p = np.where(self.is_semi, self.node_Nv * np.exp(eta_p), 0.0)
        n[self.carrier_dirichlet_mask] = n_bc[self.carrier_dirichlet_mask]
        p[self.carrier_dirichlet_mask] = p_bc[self.carrier_dirichlet_mask]

        self.psi, self.n, self.p = psi, n, p
        self._initialized = True
        self._psi_eq, self._n_eq, self._p_eq = psi.copy(), n.copy(), p.copy()
        currents = self._compute_contact_currents(psi, n, p)
        Ec, Ev = self._band_edges_2d(psi)
        return SolverResult(
            biases=dict(biases),
            psi=psi.reshape(self.mesh.ny, self.mesh.nx).copy(),
            n=n.reshape(self.mesh.ny, self.mesh.nx).copy(),
            p=p.reshape(self.mesh.ny, self.mesh.nx).copy(),
            currents=currents,
            converged=converged,
            iterations=total_it,
            residual_norm=res_norm,
            mesh=self.mesh,
            Ec=Ec,
            Ev=Ev,
            vol_n=self.vol_n.reshape(self.mesh.ny, self.mesh.nx).copy(),
        )

    def solve_bias(self, biases: dict[str, float]) -> SolverResult:
        """Solve a DC bias point, then check terminal-current conservation and floating regions."""
        if self._dg2d is not None:
            return self._dg2d.solve_bias(biases)
        pin = bool(getattr(self.config, "pin_floating_qfl", False)) and self._rust_solver is None and self.is_hetero
        prev_state = (self.psi.copy(), self.n.copy(), self.p.copy()) if self._initialized else None
        if pin:
            self._prepare_floating_pin(biases)
        try:
            r = self._solve_bias_classical(biases)
            if pin and r.converged:
                # Re-detect on the converged state and re-solve if the floating set changed.
                for _ in range(2):
                    new_masks = self._floating_masks(r.psi.ravel(), r.n.ravel(), r.p.ravel())
                    old = self._pin_masks
                    if all(np.array_equal(new_masks[k], old[k]) for k in ("n", "p")):
                        break
                    self._pin_masks = {k: new_masks[k] | old[k] for k in ("n", "p")}
                    r = self._solve_bias_classical(biases)
                    if not r.converged:
                        break
        finally:
            self._pin_masks = None
        return self._post_solve_checks(r, prev_state)

    def _solve_bias_classical(self, biases: dict[str, float]) -> SolverResult:
        """Classical (non-DG) coupled 2D Poisson + Drift-Diffusion solve.

        For heterojunction devices (e.g. AlGaN/GaN HEMTs) when config.ptc_fallback
        is enabled, runs pure log-carrier Newton first with fast stall detection, then
        escalates to two-tier Pseudo-Transient Continuation (PTC) with Switched
        Evolution Relaxation (SER) adaptive pseudo-time stepping.
        """
        if self._rust_solver is not None:
            return self._wrap_rust_result(
                self._rust_solver.solve_bias({k: float(v) for k, v in biases.items()})
            )
        if not self._initialized:
            self.solve_equilibrium({name: 0.0 for name in self.mesh.contacts})

        if not (self.is_hetero and self.config.ptc_fallback):
            return self._solve_bias_once(biases, use_ptc=False, max_it=self.config.max_newton_iter)

        newton_cap = min(self.config.max_newton_iter, 35)
        r = self._solve_bias_once(biases, use_ptc=False, max_it=newton_cap, fast_abort=True)
        if r.converged:
            return r

        hist = list(r.residual_history) if r.residual_history is not None else None
        t1_max = min(self.config.ptc_max_iter, 60)
        r1 = self._solve_bias_once(
            biases,
            use_ptc=True,
            dt0=self.config.ptc_dt0,
            lam_psi0=self.config.ptc_lam_psi0,
            max_it=t1_max,
        )
        if hist is not None and r1.residual_history is not None:
            hist.extend(r1.residual_history)
        if r1.converged:
            if hist is not None:
                r1.residual_history = hist
            return r1

        r2 = self._solve_bias_once(
            biases,
            use_ptc=True,
            dt0=self.config.ptc_dt0 * 1.0e-2,
            lam_psi0=min(self.config.ptc_lam_psi0 * 10.0, 1.0),
            max_it=self.config.ptc_max_iter,
        )
        if hist is not None and r2.residual_history is not None:
            hist.extend(r2.residual_history)
            r2.residual_history = hist
        return r2

    def _solve_bias_once(
        self,
        biases: dict[str, float],
        *,
        use_ptc: bool = False,
        dt0: float = 1e-10,
        lam_psi0: float = 1e-2,
        max_it: int = 60,
        fast_abort: bool = False,
    ) -> SolverResult:
        """Single Newton or Pseudo-Transient Continuation solve attempt."""
        psi_bc, n_bc, p_bc = self._contact_dirichlet_values(biases)
        psi = self.psi.copy()
        n = self.n.copy()
        p = self.p.copy()

        psi[self.psi_dirichlet_mask] = psi_bc[self.psi_dirichlet_mask]
        n[self.carrier_dirichlet_mask] = n_bc[self.carrier_dirichlet_mask]
        p[self.carrier_dirichlet_mask] = p_bc[self.carrier_dirichlet_mask]

        vt = self.V_T
        Ns = self.N_scale
        n_nodes = self.n_nodes
        n_si = self.n_si
        n_dof = self.n_dof

        vol_ref = float(np.median(self.vol_semi[self.is_semi]))
        s_pois = 1.0 / (Q_E * Ns * vol_ref)
        D_ref = max(self.ref_mat.mu_n0 * vt, 1.0)
        s_cont = 1.0 / (Q_E * D_ref * Ns)

        pu, pv, pc = self.edge_u, self.edge_v, self.edge_pois_coeff
        eu, ev, ed, ew = self.si_edge_u, self.si_edge_v, self.si_edge_d, self.si_edge_w
        ew_n, ew_p = self.si_edge_w_n, self.si_edge_w_p
        dVn_e, dVp_e = self.si_edge_dVn, self.si_edge_dVp
        eu_si = self.node_to_si[eu]
        ev_si = self.node_to_si[ev]

        si_nodes = self.si_nodes
        ohmic_si_idx = np.where(self.carrier_dirichlet_mask[si_nodes])[0]
        dir_psi_idx = np.where(self.psi_dirichlet_mask)[0]

        ni_si = self.node_ni[si_nodes]
        taun_si = self.node_tau_n[si_nodes]
        taup_si = self.node_tau_p[si_nodes]
        Cn_si = self.node_Cn[si_nodes]
        Cp_si = self.node_Cp[si_nodes]
        vol_n_si = self.vol_n[si_nodes]
        vol_p_si = self.vol_p[si_nodes]
        vol_rec_si = np.minimum(vol_n_si, vol_p_si) if self.is_hetero else self.vol_semi[si_nodes]

        off_n = n_nodes
        off_p = n_nodes + n_si
        dir_dof_mask = np.zeros(n_dof, dtype=bool)
        dir_dof_mask[dir_psi_idx] = True
        dir_dof_mask[off_n + ohmic_si_idx] = True
        dir_dof_mask[off_p + ohmic_si_idx] = True
        dir_dofs = np.where(dir_dof_mask)[0]

        pois_diag: np.ndarray | None = None
        if use_ptc:
            pois_diag = np.zeros(n_nodes, dtype=np.float64)
            np.add.at(pois_diag, pu, pc * vt * s_pois)
            np.add.at(pois_diag, pv, pc * vt * s_pois)
            pois_diag = np.maximum(pois_diag, 1.0e-12)

        carrier_floor = 1.0e-30 if self.is_hetero else 1.0e-12
        dt = dt0
        prev_res = np.inf
        res0: float | None = None
        stall_cnt = 0
        converged = False
        res_norm = np.inf
        it = 0
        res_hist: list[float] | None = [] if self.config.record_residual_history else None

        use_post_rel_conv = self.is_hetero and self._use_fermi
        _crit = getattr(self, "_conv_criterion", "auto")
        if self.is_hetero and _crit == "post":
            use_post_rel_conv = True
        elif self.is_hetero and _crit == "legacy":
            use_post_rel_conv = False
        # Boltzmann heterojunctions keep the legacy acceptance test, but a state that the
        # legacy test accepts is only stored if the post-update terminal currents are
        # conserved; otherwise the solve switches to the post-update local-flux criterion.
        bz_hetero_guard = self.is_hetero and not self._use_fermi and _crit == "auto"
        _no_accept = bool(getattr(self, "_diag_no_accept", False))
        _trace = getattr(self, "_diag_trace", None)
        i_floor = 1.0e-15  # physical current resolution [A/cm]
        last_psi_err = np.inf
        last_rel_n = np.inf
        last_rel_p = np.inf
        prev_rel_cont = np.inf
        best_rel_cont = np.inf
        rel_cont = np.inf
        loop_end = max_it + 2 if (use_post_rel_conv or bz_hetero_guard) else max_it + 1
        for it in range(1, loop_end):
            if it > max_it and not use_post_rel_conv:
                it = max_it
                break
            t_asm_0 = time.perf_counter()
            mu_n_e, mu_p_e, dmun_dpsi_v, dmup_dpsi_v = self._edge_mobilities(psi, with_deriv=True, n=n, p=p)
            Dn_e = mu_n_e * vt
            Dp_e = mu_p_e * vt

            n_si_val = n[si_nodes]
            p_si_val = p[si_nodes]
            if self._use_fermi:
                _, ln_gn_si, gn_si, _, dlgn_si = degeneracy_quantities(n_si_val, self.node_Nc[si_nodes])
                _, ln_gp_si, gp_si, _, dlgp_si = degeneracy_quantities(p_si_val, self.node_Nv[si_nodes])
                (
                    In_uv, dIn_dpsi_u, dIn_dpsi_v, dIn_dn_u, dIn_dn_v,
                    Ip_uv, dIp_dpsi_u, dIp_dpsi_v, dIp_dp_u, dIp_dp_v,
                ) = scharfetter_gummel_fd_edges(
                    psi[eu], psi[ev], n[eu], n[ev], p[eu], p[ev],
                    ln_gn_si[eu_si], ln_gn_si[ev_si], dlgn_si[eu_si], dlgn_si[ev_si],
                    ln_gp_si[eu_si], ln_gp_si[ev_si], dlgp_si[eu_si], dlgp_si[ev_si],
                    dVn_e, dVp_e, mu_n_e, mu_p_e, ew_n, ed, vt,
                    dmun_dpsi_v=dmun_dpsi_v, dmup_dpsi_v=dmup_dpsi_v,
                )
                if ew_p is not ew_n and np.any(ew_p != ew_n):
                    (
                        _In, _a, _b, _c, _d,
                        Ip_uv, dIp_dpsi_u, dIp_dpsi_v, dIp_dp_u, dIp_dp_v,
                    ) = scharfetter_gummel_fd_edges(
                        psi[eu], psi[ev], n[eu], n[ev], p[eu], p[ev],
                        ln_gn_si[eu_si], ln_gn_si[ev_si], dlgn_si[eu_si], dlgn_si[ev_si],
                        ln_gp_si[eu_si], ln_gp_si[ev_si], dlgp_si[eu_si], dlgp_si[ev_si],
                        dVn_e, dVp_e, mu_n_e, mu_p_e, ew_p, ed, vt,
                        dmun_dpsi_v=dmun_dpsi_v, dmup_dpsi_v=dmup_dpsi_v,
                    )
            else:
                # Heterojunction Scharfetter-Gummel edge fluxes (Boltzmann)
                delta_n = (psi[ev] - psi[eu] + dVn_e) / vt
                Bpn = bernoulli(delta_n)
                Bmn = bernoulli(-delta_n)
                dBpn = bernoulli_deriv(delta_n)
                dBmn = bernoulli_deriv(-delta_n)

                kn = ew_n * Q_E * Dn_e / ed
                In_uv = kn * (Bpn * n[ev] - Bmn * n[eu])
                dIn_ddelta = kn * (dBpn * n[ev] + dBmn * n[eu])
                dIn_dpsi_v = dIn_ddelta / vt + (In_uv / np.maximum(mu_n_e, 1.0e-30)) * dmun_dpsi_v
                dIn_dpsi_u = -dIn_dpsi_v
                dIn_dn_v = kn * Bpn
                dIn_dn_u = -kn * Bmn

                delta_p = (psi[ev] - psi[eu] + dVp_e) / vt
                Bpp = bernoulli(delta_p)
                Bmp = bernoulli(-delta_p)
                dBpp = bernoulli_deriv(delta_p)
                dBmp = bernoulli_deriv(-delta_p)

                kp = ew_p * Q_E * Dp_e / ed
                Ip_uv = kp * (Bpp * p[eu] - Bmp * p[ev])
                dIp_ddelta = kp * (dBpp * p[eu] + dBmp * p[ev])
                dIp_dpsi_v = dIp_ddelta / vt + (Ip_uv / np.maximum(mu_p_e, 1.0e-30)) * dmup_dpsi_v
                dIp_dpsi_u = -dIp_dpsi_v
                dIp_dp_u = kp * Bpp
                dIp_dp_v = -kp * Bmp

            R = np.zeros(n_si, dtype=np.float64)
            dR_dn = np.zeros(n_si, dtype=np.float64)
            dR_dp = np.zeros(n_si, dtype=np.float64)
            if self.config.enable_srh:
                if self._use_fermi:
                    r_s, drn_s, drp_s = srh_recombination_fd(
                        n_si_val, p_si_val, ni_si, taun_si, taup_si,
                        gn_si, gp_si, dlgn_si, dlgp_si,
                    )
                else:
                    r_s, drn_s, drp_s = srh_recombination_arrays(n_si_val, p_si_val, ni_si, taun_si, taup_si)
                R += r_s
                dR_dn += drn_s
                dR_dp += drp_s
            if self.config.enable_auger:
                if self._use_fermi:
                    r_a, drn_a, drp_a = auger_recombination_fd(
                        n_si_val, p_si_val, ni_si, Cn_si, Cp_si,
                        gn_si, gp_si, dlgn_si, dlgp_si,
                    )
                else:
                    r_a, drn_a, drp_a = auger_recombination_arrays(n_si_val, p_si_val, ni_si, Cn_si, Cp_si)
                R += r_a
                dR_dn += drn_a
                dR_dp += drp_a

            if getattr(self, "radiative_B", None):
                dR_dn = dR_dn + float(self.radiative_B) * p_si_val
                dR_dp = dR_dp + float(self.radiative_B) * n_si_val
            q_ext, dq_dn, dq_dp = self._eval_dopants_and_traps(n, p, pol_factor=1.0)

            F_psi = np.zeros(n_nodes, dtype=np.float64)
            pois_flux = pc * (psi[pu] - psi[pv])
            np.add.at(F_psi, pu, pois_flux)
            np.add.at(F_psi, pv, -pois_flux)
            F_psi[si_nodes] -= Q_E * (vol_p_si * p_si_val - vol_n_si * n_si_val)
            F_psi -= q_ext
            F_psi *= s_pois

            F_n = np.zeros(n_si, dtype=np.float64)
            np.add.at(F_n, eu_si, In_uv)
            np.add.at(F_n, ev_si, -In_uv)
            R_opt = R
            _G = getattr(self, "optical_generation", None)
            if _G is not None:
                R_opt = R - np.asarray(_G, dtype=np.float64).ravel()[si_nodes]
            _B = getattr(self, "radiative_B", None)
            if _B:
                R_opt = R_opt + float(_B) * (n_si_val * p_si_val - ni_si ** 2)
            F_n -= Q_E * vol_rec_si * R_opt
            _sr_terms = None
            if self._srobin_nodes.size > 0:
                _sr_terms = self._eval_schottky_robin_terms(psi, n, p)
                F_n[_sr_terms[0]] -= _sr_terms[1]
            F_n *= s_cont

            F_p = np.zeros(n_si, dtype=np.float64)
            np.add.at(F_p, eu_si, Ip_uv)
            np.add.at(F_p, ev_si, -Ip_uv)
            F_p += Q_E * vol_rec_si * R_opt
            if _sr_terms is not None:
                F_p[_sr_terms[0]] += _sr_terms[2]
            F_p *= s_cont

            F_psi[dir_psi_idx] = (psi[dir_psi_idx] - psi_bc[dir_psi_idx]) / vt
            if self.is_hetero:
                F_n[ohmic_si_idx] = np.log(
                    np.maximum(n_si_val[ohmic_si_idx], 1.0e-200)
                    / np.maximum(n_bc[si_nodes[ohmic_si_idx]], 1.0e-200)
                )
                F_p[ohmic_si_idx] = np.log(
                    np.maximum(p_si_val[ohmic_si_idx], 1.0e-200)
                    / np.maximum(p_bc[si_nodes[ohmic_si_idx]], 1.0e-200)
                )
            else:
                F_n[ohmic_si_idx] = (n_si_val[ohmic_si_idx] - n_bc[si_nodes[ohmic_si_idx]]) / Ns
                F_p[ohmic_si_idx] = (p_si_val[ohmic_si_idx] - p_bc[si_nodes[ohmic_si_idx]]) / Ns

            if getattr(self, "_tunneling_model", None) is not None:  # band-to-band / trap-assisted tunneling
                from simtcad.device.tunneling_solver import apply_residual as _tun_res
                _tun_res(self, psi, n, p, F_n, F_p)
            self._apply_pin_residual(psi, n, p, F_n, F_p)

            F = np.concatenate([F_psi, F_n, F_p])
            res_norm = float(np.linalg.norm(F, ord=np.inf))
            flx_n: np.ndarray | None = None
            flx_p: np.ndarray | None = None
            if use_post_rel_conv:
                # Local-flux-relative continuity residual [dimensionless] with physical current
                # resolution floor and IEEE-754 gross-flux cancellation floor.
                div_n_raw = np.abs(F_n) / s_cont
                div_p_raw = np.abs(F_p) / s_cont
                div_n_raw[ohmic_si_idx] = 0.0
                div_p_raw[ohmic_si_idx] = 0.0
                flx_n = np.zeros(n_si, dtype=np.float64)
                np.add.at(flx_n, eu_si, np.abs(In_uv))
                np.add.at(flx_n, ev_si, np.abs(In_uv))
                flx_n += Q_E * vol_rec_si * np.abs(R)
                flx_p = np.zeros(n_si, dtype=np.float64)
                np.add.at(flx_p, eu_si, np.abs(Ip_uv))
                np.add.at(flx_p, ev_si, np.abs(Ip_uv))
                flx_p += Q_E * vol_rec_si * np.abs(R)
                if _sr_terms is not None:
                    flx_n[_sr_terms[0]] += np.abs(_sr_terms[1])
                    flx_p[_sr_terms[0]] += np.abs(_sr_terms[2])
                gross_n = np.zeros(n_si, dtype=np.float64)
                gn_e = np.abs(dIn_dn_u) * n[eu] + np.abs(dIn_dn_v) * n[ev]
                np.add.at(gross_n, eu_si, gn_e)
                np.add.at(gross_n, ev_si, gn_e)
                gross_p = np.zeros(n_si, dtype=np.float64)
                gp_e = np.abs(dIp_dp_u) * p[eu] + np.abs(dIp_dp_v) * p[ev]
                np.add.at(gross_p, eu_si, gp_e)
                np.add.at(gross_p, ev_si, gp_e)
                cont_rtol = 1.0e-4
                cont_mtol = 5.0e-13
                tol_n = cont_rtol * (flx_n + i_floor) + cont_mtol * gross_n
                tol_p = cont_rtol * (flx_p + i_floor) + cont_mtol * gross_p
                rel_cont_n = float(np.max(div_n_raw / tol_n))
                rel_cont_p = float(np.max(div_p_raw / tol_p))
                rel_cont = max(rel_cont_n, rel_cont_p)
                res_pois = float(np.max(np.abs(F_psi)))
                if it > 1:
                    psi_ok = last_psi_err < max(self.config.psi_tol, 1.0e-6)
                    car_ok = max(last_rel_n, last_rel_p) < max(self.config.rel_carrier_tol, 1.0e-4)
                    # Check both local per-node flux conservation and global terminal conservation
                    c_term, i_term = self._terminal_imbalance(psi, n, p)
                    # Keep the historical 1e-13 A/cm floor unless the caller explicitly
                    # raises conservation_floor (SiC low-current forward sweeps use 1e-9).
                    floor_cfg = float(self.config.conservation_floor)
                    floor_eff = 1.0e-13 if floor_cfg == 1.0e-12 else floor_cfg
                    global_ok = (i_term <= floor_eff) or (c_term < 5.0e-4)
                    cont_ok = (rel_cont <= 1.0) and global_ok
                    res_tol_eff = max(self.config.res_tol, 1.0e-7)
                    step_conv = psi_ok and car_ok and res_pois < 1.0e-5 and cont_ok
                    res_conv = res_pois < res_tol_eff and res_norm < res_tol_eff and cont_ok and last_psi_err < 1.0e-2
                    if step_conv or res_conv:
                        if (not use_ptc) or dt > 1.0e-5 or (res_norm < res_tol_eff and cont_ok):
                            if not _no_accept:
                                converged = True
                                it = it - 1
                                break
                if it > max_it:
                    it = max_it
                    break
            if _trace is not None:
                _dn = np.abs(F_n) / s_cont
                _dp = np.abs(F_p) / s_cont
                _dn[ohmic_si_idx] = 0.0
                _dp[ohmic_si_idx] = 0.0
                _fp = np.abs(F_psi).copy()
                _cc = self._compute_contact_currents(psi, n, p)
                _trace.append(dict(
                    it=it, post_mode=bool(use_post_rel_conv), ptc=bool(use_ptc),
                    F_inf=res_norm,
                    pois_scaled=float(np.max(np.abs(F_psi))),
                    n_scaled=float(np.max(np.abs(F_n))),
                    p_scaled=float(np.max(np.abs(F_p))),
                    n_div_max=float(np.max(_dn)),
                    p_div_max=float(np.max(_dp)),
                    n_div_sum=float(np.sum(_dn)),
                    rel_cont=float(rel_cont),
                    currents=dict(_cc),
                    psi=psi.copy(), n=n.copy(), p=p.copy(),
                    Fn_uns=_dn.copy(), Fp_uns=_dp.copy(), Fpsi=F_psi.copy(),
                ))
            if res_hist is not None:
                res_hist.append(res_norm)
            if res0 is None:
                res0 = max(res_norm, 1.0e-30)

            if fast_abort and (not use_ptc) and it > 1:
                if res_norm > 1.0e-7:
                    stalled = res_norm > 2.0 * prev_res or res_norm > 5.0 * res0
                elif use_post_rel_conv:
                    stalled = rel_cont > 0.9 * best_rel_cont and rel_cont > 1.0
                else:
                    stalled = False
                if stalled:
                    stall_cnt += 1
                else:
                    stall_cnt = 0
                if stall_cnt >= 3 or (res_norm > 1.0e-7 and res_norm > 20.0 * res0):
                    break
            elif use_ptc and it > 1:
                if res_norm < prev_res or (use_post_rel_conv and res_norm < 1.0e-7 and rel_cont < prev_rel_cont):
                    grow = min(max(prev_res / max(res_norm, 1.0e-30), 1.5), 10.0)
                    dt = min(dt * grow, 1.0e6)
                else:
                    dt = max(dt * 0.25, 1.0e-16)
            prev_res = res_norm
            if use_post_rel_conv:
                prev_rel_cont = rel_cont
                if rel_cont < best_rel_cont:
                    best_rel_cont = rel_cont

            rows_l, cols_l, vals_l = [], [], []

            def add_blk(r: np.ndarray, c_: np.ndarray, v_: np.ndarray) -> None:
                rows_l.append(r)
                cols_l.append(c_)
                vals_l.append(v_)

            c_sc = pc * vt * s_pois
            add_blk(pu, pu, c_sc)
            add_blk(pv, pv, c_sc)
            add_blk(pu, pv, -c_sc)
            add_blk(pv, pu, -c_sc)

            if self.is_hetero:
                # Log-carrier column scaling: unknowns are (psi/vt, ln(n), ln(p))
                # so dF/d(ln n) = (dF/dn) * n and dF/d(ln p) = (dF/dp) * p.
                col_n_si = np.maximum(n_si_val, 1.0e-200)
                col_p_si = np.maximum(p_si_val, 1.0e-200)
                col_n_u = col_n_si[eu_si]
                col_n_v = col_n_si[ev_si]
                col_p_u = col_p_si[eu_si]
                col_p_v = col_p_si[ev_si]
            else:
                col_n_si = Ns
                col_p_si = Ns
                col_n_u = Ns
                col_n_v = Ns
                col_p_u = Ns
                col_p_v = Ns

            dFpsi_dn = (Q_E * vol_n_si - dq_dn[si_nodes]) * col_n_si * s_pois
            dFpsi_dp = (-Q_E * vol_p_si - dq_dp[si_nodes]) * col_p_si * s_pois
            add_blk(si_nodes, off_n + np.arange(n_si), dFpsi_dn)
            add_blk(si_nodes, off_p + np.arange(n_si), dFpsi_dp)

            r_eu_n = off_n + eu_si
            r_ev_n = off_n + ev_si
            add_blk(r_eu_n, eu, dIn_dpsi_u * vt * s_cont)
            add_blk(r_eu_n, ev, dIn_dpsi_v * vt * s_cont)
            add_blk(r_ev_n, eu, -dIn_dpsi_u * vt * s_cont)
            add_blk(r_ev_n, ev, -dIn_dpsi_v * vt * s_cont)
            add_blk(r_eu_n, r_eu_n, dIn_dn_u * col_n_u * s_cont)
            add_blk(r_eu_n, r_ev_n, dIn_dn_v * col_n_v * s_cont)
            add_blk(r_ev_n, r_eu_n, -dIn_dn_u * col_n_u * s_cont)
            add_blk(r_ev_n, r_ev_n, -dIn_dn_v * col_n_v * s_cont)

            rec_sc_n = Q_E * vol_rec_si * col_n_si * s_cont
            rec_sc_p = Q_E * vol_rec_si * col_p_si * s_cont
            idx_n_all = off_n + np.arange(n_si)
            idx_p_all = off_p + np.arange(n_si)
            add_blk(idx_n_all, idx_n_all, -rec_sc_n * dR_dn)
            add_blk(idx_n_all, idx_p_all, -rec_sc_p * dR_dp)

            r_eu_p = off_p + eu_si
            r_ev_p = off_p + ev_si
            add_blk(r_eu_p, eu, dIp_dpsi_u * vt * s_cont)
            add_blk(r_eu_p, ev, dIp_dpsi_v * vt * s_cont)
            add_blk(r_ev_p, eu, -dIp_dpsi_u * vt * s_cont)
            add_blk(r_ev_p, ev, -dIp_dpsi_v * vt * s_cont)
            add_blk(r_eu_p, r_eu_p, dIp_dp_u * col_p_u * s_cont)
            add_blk(r_eu_p, r_ev_p, dIp_dp_v * col_p_v * s_cont)
            add_blk(r_ev_p, r_eu_p, -dIp_dp_u * col_p_u * s_cont)
            add_blk(r_ev_p, r_ev_p, -dIp_dp_v * col_p_v * s_cont)
            add_blk(idx_p_all, idx_n_all, rec_sc_n * dR_dn)
            add_blk(idx_p_all, idx_p_all, rec_sc_p * dR_dp)
            if _sr_terms is not None:
                sr_si, _, _, sr_gn, sr_gp, (sr_dIn_dpnbr, sr_dIp_dpnbr) = _sr_terms
                add_blk(off_n + sr_si, off_n + sr_si, -sr_gn * col_n_si[sr_si] * s_cont)
                add_blk(off_p + sr_si, off_p + sr_si, +sr_gp * col_p_si[sr_si] * s_cont)
                add_blk(off_n + sr_si, self._srobin_nbr, -sr_dIn_dpnbr * vt * s_cont)
                add_blk(off_p + sr_si, self._srobin_nbr, +sr_dIp_dpnbr * vt * s_cont)
                add_blk(off_n + sr_si, self._srobin_nodes, +sr_dIn_dpnbr * vt * s_cont)
                add_blk(off_p + sr_si, self._srobin_nodes, -sr_dIp_dpnbr * vt * s_cont)

            if use_ptc and dt < 1.0e4:
                inv_dt = 1.0 / dt
                add_blk(idx_n_all, idx_n_all, -Q_E * vol_n_si * col_n_si * s_cont * inv_dt)
                add_blk(idx_p_all, idx_p_all, +Q_E * vol_p_si * col_p_si * s_cont * inv_dt)
                lam_psi = min(dt0 / dt, 1.0) * lam_psi0
                if lam_psi > 1.0e-12 and pois_diag is not None:
                    add_blk(np.arange(n_nodes), np.arange(n_nodes), lam_psi * pois_diag)

            rows_all = np.concatenate(rows_l)
            cols_all = np.concatenate(cols_l)
            vals_all = np.concatenate(vals_l)

            keep = ~dir_dof_mask[rows_all]
            rows_final = np.concatenate([rows_all[keep], dir_dofs])
            cols_final = np.concatenate([cols_all[keep], dir_dofs])
            vals_final = np.concatenate([vals_all[keep], np.ones(dir_dofs.size)])

            J_csr = sparse.coo_matrix((vals_final, (rows_final, cols_final)), shape=(n_dof, n_dof)).tocsr()
            J_csr = self._apply_pin_jacobian(J_csr, psi)
            if getattr(self, "_tunneling_model", None) is not None:
                from simtcad.device.tunneling_solver import apply_jacobian as _tun_jac
                J_csr = _tun_jac(self, psi, n, p, J_csr)
            raw_max: np.ndarray | None = None
            if self.is_hetero:
                # Row equilibration: normalize each row by its infinity norm so wide-bandgap
                # rows (where p ~ 1e-40) have O(1) entries alongside 2DEG rows (n ~ 1e20).
                raw_max = np.asarray(np.abs(J_csr).max(axis=1).toarray()).ravel()
                zero_rows = raw_max < 1.0e-180
                if np.any(zero_rows):
                    # Decouple unreachable ultra-depleted minority-carrier DOFs cleanly
                    J_csr = J_csr + sparse.diags(zero_rows.astype(np.float64), format="csr")
                    raw_max = np.where(zero_rows, 1.0, raw_max)
                    F = np.where(zero_rows, 0.0, F)
                inv_r = 1.0 / raw_max
                J = (sparse.diags(inv_r, format="csr") @ J_csr).tocsc()
                rhs = -F * inv_r
            else:
                J = J_csr.tocsc()
                rhs = -F
            self.assembly_time_s += time.perf_counter() - t_asm_0

            dx = self._linsolve(J, rhs)
            if use_post_rel_conv and np.all(np.isfinite(dx)):
                rhs_nrm = float(np.max(np.abs(rhs))) if rhs.size else 0.0
                lin_err = float(np.max(np.abs(J @ dx - rhs))) if rhs.size else 0.0
                if lin_err > 1.0e-11 * max(rhs_nrm, 1.0):
                    # Fallback to Ruiz row+column equilibration when row-only scaling suffers
                    # extreme pivot loss (e.g. ultra-depleted wide-bandgap islands).
                    J_eq = J.tocoo()
                    r_idx = J_eq.row
                    c_idx = J_eq.col
                    data = J_eq.data.copy()
                    dr = np.ones(n_dof, dtype=np.float64)
                    dc = np.ones(n_dof, dtype=np.float64)
                    for _ in range(5):
                        abs_d = np.abs(data)
                        rm = np.zeros(n_dof, dtype=np.float64)
                        np.maximum.at(rm, r_idx, abs_d)
                        cm = np.zeros(n_dof, dtype=np.float64)
                        np.maximum.at(cm, c_idx, abs_d)
                        inv_rm = 1.0 / np.sqrt(np.maximum(rm, 1.0e-100))
                        inv_cm = 1.0 / np.sqrt(np.maximum(cm, 1.0e-100))
                        dr *= inv_rm
                        dc *= inv_cm
                        data *= inv_rm[r_idx] * inv_cm[c_idx]
                    J_ruiz = sparse.coo_matrix((data, (r_idx, c_idx)), shape=(n_dof, n_dof)).tocsc()
                    dx_ruiz = dc * self._linsolve(J_ruiz, rhs * dr)
                    if np.all(np.isfinite(dx_ruiz)):
                        lin_err_r = float(np.max(np.abs(J @ dx_ruiz - rhs)))
                        if lin_err_r < lin_err:
                            dx = dx_ruiz
            if not np.all(np.isfinite(dx)):
                break
            if fast_abort and (not use_ptc) and use_post_rel_conv and float(np.max(np.abs(dx))) > 1.0e6:
                break

            dpsi = dx[:n_nodes] * vt
            if self.is_hetero:
                dln_n = dx[off_n:off_p]
                dln_p = dx[off_p:]
                psi_row_max = raw_max[si_nodes] if raw_max is not None else np.ones(n_si)
                n_sig = (n_si_val > max(1.0e-8 * float(np.max(n_si_val)), 1.0e8)) | (
                    np.abs(dFpsi_dn) > 1.0e-6 * psi_row_max
                )
                p_sig = (p_si_val > max(1.0e-8 * float(np.max(p_si_val)), 1.0e8)) | (
                    np.abs(dFpsi_dp) > 1.0e-6 * psi_row_max
                )
                if use_post_rel_conv and flx_n is not None and flx_p is not None:
                    n_sig = n_sig | (flx_n > i_floor)
                    p_sig = p_sig | (flx_p > i_floor)
                max_dpsi_vt = float(np.max(np.abs(dpsi)) / vt)
                max_dln_n = float(np.max(np.abs(dln_n[n_sig]))) if np.any(n_sig) else 0.0
                max_dln_p = float(np.max(np.abs(dln_p[p_sig]))) if np.any(p_sig) else 0.0
                max_dln = max(max_dln_n, max_dln_p)
                # Uniform step scaling keeps (psi, ln n, ln p) quasi-Fermi levels in sync
                alpha = 1.0
                if use_ptc:
                    step_lim = min(self.config.hetero_step_limit_vt, 4.0)
                    dln_lim = min(self.config.hetero_dln_limit, 4.0)
                else:
                    step_lim = max(self.config.max_psi_step_vt, self.config.hetero_step_limit_vt)
                    dln_lim = self.config.hetero_dln_limit
                if max_dpsi_vt > step_lim:
                    alpha = min(alpha, step_lim / max_dpsi_vt)
                if max_dln > dln_lim:
                    alpha = min(alpha, dln_lim / max_dln)

                psi = psi + alpha * dpsi
                n[si_nodes] = np.maximum(n_si_val * np.exp(np.clip(alpha * dln_n, -10.0, 10.0)), 1.0e-200)
                p[si_nodes] = np.maximum(p_si_val * np.exp(np.clip(alpha * dln_p, -10.0, 10.0)), 1.0e-200)

                psi[dir_psi_idx] = psi_bc[dir_psi_idx]
                n[self.carrier_dirichlet_mask] = n_bc[self.carrier_dirichlet_mask]
                p[self.carrier_dirichlet_mask] = p_bc[self.carrier_dirichlet_mask]

                psi_err = float(np.max(np.abs(dpsi)))
                rel_n = max_dln_n
                rel_p = max_dln_p
                if use_post_rel_conv:
                    last_psi_err = psi_err
                    last_rel_n = rel_n
                    last_rel_p = rel_p
                else:
                    psi_ok = psi_err < max(self.config.psi_tol, 1.0e-6)
                    car_ok = max(rel_n, rel_p) < max(self.config.rel_carrier_tol, 1.0e-4)
                    if (psi_ok and car_ok) or (res_norm < max(self.config.res_tol, 1.0e-7) and psi_err < 1.0e-2):
                        if (not use_ptc) or dt > 1.0e-5 or res_norm < max(self.config.res_tol, 1.0e-7):
                            reject = False
                            if bz_hetero_guard:
                                c_post, i_post = self._terminal_imbalance(psi, n, p)
                                reject = i_post > 1.0e-13 and c_post > 1.0e-3
                            if reject:
                                use_post_rel_conv = True
                                last_psi_err = psi_err
                                last_rel_n = rel_n
                                last_rel_p = rel_p
                            elif not _no_accept:
                                converged = True
                                break
            else:
                dn = dx[off_n:off_p] * Ns
                dp = dx[off_p:] * Ns

                max_dpsi_vt = float(np.max(np.abs(dpsi)) / vt)
                alpha = 1.0
                if max_dpsi_vt > self.config.max_psi_step_vt:
                    alpha = self.config.max_psi_step_vt / max_dpsi_vt
                if max_dpsi_vt > 2.0:
                    dpsi_damped = np.sign(dpsi) * vt * np.log1p(np.abs(dpsi) / vt)
                else:
                    dpsi_damped = alpha * dpsi

                psi = psi + dpsi_damped
                n_new = n[si_nodes] + alpha * dn
                p_new = p[si_nodes] + alpha * dp
                n_new = np.where(n_new > 0.0, n_new, np.maximum(0.1 * n[si_nodes], carrier_floor))
                p_new = np.where(p_new > 0.0, p_new, np.maximum(0.1 * p[si_nodes], carrier_floor))
                n[si_nodes] = n_new
                p[si_nodes] = p_new

                psi[dir_psi_idx] = psi_bc[dir_psi_idx]
                n[self.carrier_dirichlet_mask] = n_bc[self.carrier_dirichlet_mask]
                p[self.carrier_dirichlet_mask] = p_bc[self.carrier_dirichlet_mask]

                psi_err = float(np.max(np.abs(dpsi)))
                rel_n = float(np.max(np.abs(dn) / np.maximum(n[si_nodes], 1.0)))
                rel_p = float(np.max(np.abs(dp) / np.maximum(p[si_nodes], 1.0)))

                if psi_err < self.config.psi_tol and max(rel_n, rel_p) < self.config.rel_carrier_tol and not _no_accept:
                    converged = True
                    break

        if converged:
            self.psi, self.n, self.p = psi, n, p
        currents = self._compute_contact_currents(psi, n, p)
        Ec, Ev = self._band_edges_2d(psi)
        return SolverResult(
            biases=dict(biases),
            psi=psi.reshape(self.mesh.ny, self.mesh.nx).copy(),
            n=n.reshape(self.mesh.ny, self.mesh.nx).copy(),
            p=p.reshape(self.mesh.ny, self.mesh.nx).copy(),
            currents=currents,
            converged=converged,
            iterations=it,
            residual_norm=res_norm,
            mesh=self.mesh,
            Ec=Ec,
            Ev=Ev,
            vol_n=self.vol_n.reshape(self.mesh.ny, self.mesh.nx).copy(),
            ptc_used=use_ptc and converged,
            residual_history=res_hist,
        )

    def _solve_bias_adaptive(
        self,
        terminal: str,
        prev_val: float,
        target_val: float,
        base_biases: dict[str, float],
        depth: int = 0,
    ) -> SolverResult:
        """Solve to target_val, bisecting from prev_val if Newton fails to converge."""
        biases = dict(base_biases)
        biases[terminal] = float(target_val)
        res = self.solve_bias(biases)
        if res.converged or (not self.config.adaptive_bias_step) or depth >= self.config.max_bisect_depth:
            return res
        mid = 0.5 * (prev_val + target_val)
        res_mid = self._solve_bias_adaptive(terminal, prev_val, mid, base_biases, depth + 1)
        if not res_mid.converged:
            return res_mid
        return self._solve_bias_adaptive(terminal, mid, target_val, base_biases, depth + 1)

    def sweep_bias(
        self,
        terminal: str,
        values: np.ndarray | list[float],
        fixed_biases: dict[str, float] | None = None,
        reset_equilibrium: bool = False,
    ) -> list[SolverResult]:
        """Quasi-stationary bias ramp on one terminal using continuation from previous state."""
        if self._rust_solver is not None:
            fb = {k: float(v) for k, v in fixed_biases.items()} if fixed_biases else None
            r_list = self._rust_solver.sweep_bias(
                terminal, [float(v) for v in values], fb, bool(reset_equilibrium)
            )
            return [self._wrap_rust_result(r) for r in r_list]
        if reset_equilibrium or not self._initialized:
            self.solve_equilibrium({name: 0.0 for name in self.mesh.contacts})
        base = {name: 0.0 for name in self.mesh.contacts}
        if fixed_biases:
            base.update(fixed_biases)

        results: list[SolverResult] = []
        prev_val = float(base.get(terminal, 0.0))
        for val in values:
            fval = float(val)
            res = self._solve_bias_adaptive(terminal, prev_val, fval, base)
            results.append(res)
            if res.converged:
                prev_val = fval
        return results

    def _terminal_imbalance(
        self, psi: np.ndarray, n: np.ndarray, p: np.ndarray
    ) -> tuple[float, float]:
        """Relative violation of terminal-current continuity, |sum I_k| / max_k |I_k|.

        For a converged DC solution with negligible recombination the ohmic terminal
        currents sum to zero; a value >> 0 means the state does not conserve current.
        """
        cc = self._compute_contact_currents(psi, n, p)
        vals = [float(v) for v in cc.values()]
        if not vals:
            return 0.0
        scale = max(abs(v) for v in vals)
        if scale <= 0.0:
            return 0.0, 0.0
        return abs(sum(vals)) / scale, scale

    def _compute_contact_currents(
        self, psi: np.ndarray, n: np.ndarray, p: np.ndarray
    ) -> dict[str, float]:
        """Compute exact DC terminal currents [A] entering the device from each ohmic contact."""
        vt = self.V_T
        mu_n_e, mu_p_e = self._edge_mobilities(psi)
        eu, ev, ed, ew = self.si_edge_u, self.si_edge_v, self.si_edge_d, self.si_edge_w
        ew_n, ew_p = self.si_edge_w_n, self.si_edge_w_p

        if self._use_fermi:
            eu_si = self.node_to_si[eu]
            ev_si = self.node_to_si[ev]
            _, ln_gn_si, _, _, _ = degeneracy_quantities(n[self.si_nodes], self.node_Nc[self.si_nodes])
            _, ln_gp_si, _, _, _ = degeneracy_quantities(p[self.si_nodes], self.node_Nv[self.si_nodes])
            delta_n = (psi[ev] - psi[eu] + self.si_edge_dVn) / vt + (ln_gn_si[ev_si] - ln_gn_si[eu_si])
            delta_p = (psi[ev] - psi[eu] + self.si_edge_dVp) / vt - (ln_gp_si[ev_si] - ln_gp_si[eu_si])
        else:
            delta_n = (psi[ev] - psi[eu] + self.si_edge_dVn) / vt
            delta_p = (psi[ev] - psi[eu] + self.si_edge_dVp) / vt
        Bpn = bernoulli(delta_n)
        Bmn = bernoulli(-delta_n)
        In_uv = (ew_n * Q_E * mu_n_e * vt / ed) * (Bpn * n[ev] - Bmn * n[eu])
        Bpp = bernoulli(delta_p)
        Bmp = bernoulli(-delta_p)
        Ip_uv = (ew_p * Q_E * mu_p_e * vt / ed) * (Bpp * p[eu] - Bmp * p[ev])

        Itot_uv = In_uv + Ip_uv

        node_flux = np.zeros(self.n_nodes, dtype=np.float64)
        np.add.at(node_flux, eu, Itot_uv)
        np.add.at(node_flux, ev, -Itot_uv)

        currents: dict[str, float] = {}
        for name, c in self.mesh.contacts.items():
            if c.kind == "ohmic" or (
                c.kind == "schottky" and not getattr(c, "schottky_blocking", True)
            ):
                currents[name] = float(self.mesh.width * np.sum(node_flux[c.node_indices]))
            elif c.kind == "schottky":
                smod = str(getattr(c, "schottky_model", "blocking")).lower().strip()
                if (not getattr(c, "schottky_blocking", True)) or smod != "blocking":
                    currents[name] = float(self.mesh.width * np.sum(node_flux[c.node_indices]))
                else:
                    currents[name] = 0.0
            else:
                currents[name] = 0.0
        return currents

    def solve_transient(
        self,
        bias_schedule: dict[str, object],
        config: object | None = None,
        traps: list[object] | None = None,
        initialize_dc: bool = True,
    ) -> object:
        """Delegate time-domain simulation to TransientSolver2D."""
        from simtcad.device.transient import TransientConfig, TransientSolver2D

        cfg = config if isinstance(config, TransientConfig) else TransientConfig()
        ts = TransientSolver2D(self, traps=traps, config=cfg)  # type: ignore[arg-type]
        return ts.run(bias_schedule, initialize_dc=initialize_dc)  # type: ignore[arg-type]

    def solve_ac(
        self,
        freq_hz: float,
        biases: dict[str, float] | None = None,
        traps: list[object] | None = None,
        ports: list[str] | None = None,
        solve_dc: bool = True,
    ) -> object:
        """Delegate small-signal AC admittance analysis to ACSolver2D."""
        from simtcad.device.ac import ACSolver2D

        ac = ACSolver2D(self, traps=traps)  # type: ignore[arg-type]
        return ac.solve_frequency(freq_hz, biases=biases, ports=ports, solve_dc=solve_dc)



    # ------------------------------------------------------------------
    # Terminal-current conservation and floating-region diagnostics
    # ------------------------------------------------------------------
    @staticmethod
    def _bernoulli_np(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        out = np.empty_like(x)
        small = np.abs(x) < 1.0e-8
        out[small] = 1.0 - 0.5 * x[small]
        xs = x[~small]
        out[~small] = xs / np.expm1(xs)
        return out

    def _edge_carrier_coupling(self, psi, n, p):
        """Per-edge carrier conductance scale [A per V_T of quasi-Fermi difference] for n and p."""
        vt = self.V_T
        mu_n_e, mu_p_e = self._edge_mobilities(psi)
        eu, ev, ed = self.si_edge_u, self.si_edge_v, self.si_edge_d
        ew_n, ew_p = self.si_edge_w_n, self.si_edge_w_p
        if self._use_fermi:
            eu_si = self.node_to_si[eu]
            ev_si = self.node_to_si[ev]
            _, ln_gn_si, _, _, _ = degeneracy_quantities(n[self.si_nodes], self.node_Nc[self.si_nodes])
            _, ln_gp_si, _, _, _ = degeneracy_quantities(p[self.si_nodes], self.node_Nv[self.si_nodes])
            delta_n = (psi[ev] - psi[eu] + self.si_edge_dVn) / vt + (ln_gn_si[ev_si] - ln_gn_si[eu_si])
            delta_p = (psi[ev] - psi[eu] + self.si_edge_dVp) / vt - (ln_gp_si[ev_si] - ln_gp_si[eu_si])
        else:
            delta_n = (psi[ev] - psi[eu] + self.si_edge_dVn) / vt
            delta_p = (psi[ev] - psi[eu] + self.si_edge_dVp) / vt
        B = self._bernoulli_np
        Gn = (ew_n * Q_E * mu_n_e * vt / ed) * (np.abs(B(delta_n)) * n[ev] + np.abs(B(-delta_n)) * n[eu])
        Gp = (ew_p * Q_E * mu_p_e * vt / ed) * (np.abs(B(delta_p)) * p[eu] + np.abs(B(-delta_p)) * p[ev])
        return eu, ev, Gn, Gp

    def _floating_masks(self, psi, n, p) -> dict[str, np.ndarray]:
        """Nodes whose electron/hole population is decoupled from every ohmic contact.

        A carrier edge is treated as decoupled when its conductance scale is below
        config.floating_conductance_floor. A semiconductor node is floating for that carrier
        if its connected component (through coupled edges) contains no ohmic contact node.
        """
        from scipy.sparse.csgraph import connected_components

        psi = np.asarray(psi, dtype=np.float64).ravel()
        n = np.asarray(n, dtype=np.float64).ravel()
        p = np.asarray(p, dtype=np.float64).ravel()
        eu, ev, Gn, Gp = self._edge_carrier_coupling(psi, n, p)
        thr = float(getattr(self.config, "floating_conductance_floor", 1.0e-30))
        N = self.n_nodes
        contact = np.zeros(N, dtype=bool)
        for c in self.mesh.contacts.values():
            if c.kind == "ohmic":
                contact[np.asarray(c.node_indices, dtype=np.int64)] = True
            elif c.kind == "schottky":
                smod = str(getattr(c, "schottky_model", "blocking")).lower().strip()
                if (not getattr(c, "schottky_blocking", True)) or smod != "blocking":
                    contact[np.asarray(c.node_indices, dtype=np.int64)] = True
        out: dict[str, np.ndarray] = {}
        for car, G in (("n", Gn), ("p", Gp)):
            cond = G > thr
            g = sparse.coo_matrix((np.ones(int(cond.sum())), (eu[cond], ev[cond])), shape=(N, N))
            _, lab = connected_components(g, directed=False)
            reached = np.zeros(int(lab.max()) + 1 if lab.size else 1, dtype=bool)
            reached[lab[contact & self.is_semi]] = True
            out[car] = self.is_semi & ~reached[lab]
        return out

    def _equilibrium_carrier_targets(self, psi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Carrier densities corresponding to quasi-Fermi levels equal to the equilibrium Fermi level (0 V)."""
        vt = self.V_T
        eta_hi = 500.0 if self._use_fermi else 35.0
        eta_n = np.clip((psi - self.E_c0) / vt, -200.0, eta_hi)
        eta_p = np.clip((self.E_v0 - psi) / vt, -200.0, eta_hi)
        if self._use_fermi:
            return self.node_Nc * fermi_half(eta_n), self.node_Nv * fermi_half(eta_p)
        return self.node_Nc * np.exp(eta_n), self.node_Nv * np.exp(eta_p)

    def _prepare_floating_pin(self, biases: dict[str, float]) -> None:
        self._pin_masks = None
        if not self._initialized:
            self.solve_equilibrium({name: 0.0 for name in self.mesh.contacts})
        psi_bc, n_bc, p_bc = self._contact_dirichlet_values(biases)
        psi = self.psi.copy()
        n = self.n.copy()
        p = self.p.copy()
        psi[self.psi_dirichlet_mask] = psi_bc[self.psi_dirichlet_mask]
        n[self.ohmic_node_mask] = n_bc[self.ohmic_node_mask]
        p[self.ohmic_node_mask] = p_bc[self.ohmic_node_mask]
        masks = self._floating_masks(psi, n, p)
        for c in self.mesh.contacts.values():
            if c.kind == "ohmic":
                idx = np.asarray(c.node_indices, dtype=np.int64)
                masks["n"][idx] = False
                masks["p"][idx] = False
        self._pin_masks = masks

    def _apply_pin_residual(self, psi, n, p, F_n, F_p) -> None:
        masks = getattr(self, "_pin_masks", None)
        if not masks:
            return
        n_t, p_t = self._equilibrium_carrier_targets(psi)
        si = self.si_nodes
        mn = masks["n"][si]
        mp = masks["p"][si]
        if np.any(mn):
            F_n[mn] = np.log(np.maximum(n[si][mn], 1.0e-300) / np.maximum(n_t[si][mn], 1.0e-300))
        if np.any(mp):
            F_p[mp] = np.log(np.maximum(p[si][mp], 1.0e-300) / np.maximum(p_t[si][mp], 1.0e-300))

    def _apply_pin_jacobian(self, J_csr, psi):
        masks = getattr(self, "_pin_masks", None)
        if not masks:
            return J_csr
        n_nodes = self.n_nodes
        n_si = self.n_si
        si = self.si_nodes
        vt = self.V_T
        J = J_csr.tolil()
        n_t, p_t = self._equilibrium_carrier_targets(psi)
        # d ln(target)/d psi for FD: d ln F_{1/2}(eta) / d eta * d eta / d psi
        if self._use_fermi:
            eta_n = np.clip((psi - self.E_c0) / vt, -200.0, 500.0)
            eta_p = np.clip((self.E_v0 - psi) / vt, -200.0, 500.0)
            dn = fermi_mhalf(eta_n) / np.maximum(fermi_half(eta_n), 1.0e-300) / vt
            dp = -fermi_mhalf(eta_p) / np.maximum(fermi_half(eta_p), 1.0e-300) / vt
        else:
            dn = np.full(n_nodes, 1.0 / vt)
            dp = np.full(n_nodes, -1.0 / vt)
        for car, mask, off, dln in (("n", masks["n"], n_nodes, dn), ("p", masks["p"], n_nodes + n_si, dp)):
            idx = np.where(mask[si])[0]
            for k in idx:
                row = off + int(k)
                J.rows[row] = []
                J.data[row] = []
                node = int(si[k])
                if self.is_hetero:
                    J[row, node] = -float(dln[node]) * vt  # column is psi/vt
                    J[row, row] = 1.0  # column is ln(carrier)
                else:
                    J[row, node] = -float(dln[node])
                    J[row, row] = 1.0
        return J.tocsr()

    def _post_solve_checks(self, r: SolverResult, prev_state=None) -> SolverResult:
        psi = r.psi.ravel()
        n = r.n.ravel()
        p = r.p.ravel()
        warns: list[str] = []
        try:
            imb, scale = self._terminal_imbalance(psi, n, p)
        except Exception:
            imb, scale = 0.0, 0.0
        r.current_imbalance = float(imb)
        if (
            r.converged
            and self.is_hetero
            and getattr(self.config, "check_conservation", True)
            and scale > float(getattr(self.config, "conservation_floor", 1.0e-12))
            and imb > float(getattr(self.config, "conservation_tol", 1.0e-3))
        ):
            r.converged = False
            warns.append(
                f"rejected: terminal currents not conserved (|sum I| / max|I| = {imb:.2e}); retry with smaller bias steps"
            )
            if prev_state is not None:
                self.psi, self.n, self.p = (a.copy() for a in prev_state)
            # Do not keep a non-conserving state as the continuation start.
        if r.converged and getattr(self.config, "detect_floating_regions", True) and self.is_hetero:
            try:
                masks = self._floating_masks(psi, n, p)
            except Exception:
                masks = {}
            Y = np.repeat(self.mesh.y, self.mesh.nx)
            for car, label in (("p", "hole"), ("n", "electron")):
                fl = masks.get(car)
                if fl is None or not np.any(fl):
                    continue
                dens = p if car == "p" else n
                # Only report floating populations that carry appreciable density.
                if float(np.max(dens[fl])) < 1.0e3:
                    continue
                y0 = float(np.min(Y[fl])) * 1.0e7
                y1 = float(np.max(Y[fl])) * 1.0e7
                msg = (
                    f"floating {label} region: {int(fl.sum())} nodes (y = {y0:.0f}..{y1:.0f} nm) are decoupled "
                    f"from every ohmic contact (carrier coupling < {getattr(self.config, 'floating_conductance_floor', 1e-30):.0e} A/V_T); "
                    f"the {label} quasi-Fermi level there, and hence the local potential and current, can depend on bias history"
                )
                if getattr(self.config, "pin_floating_qfl", False):
                    msg += " [pin_floating_qfl enabled: quasi-Fermi level pinned to equilibrium]"
                warns.append(msg)
                warnings.warn(msg, RuntimeWarning, stacklevel=3)
        r.warnings = warns
        return r

def rust_engine_available() -> bool:
    """Return True if the compiled Rust kernel extension (simtcad._core) can be imported."""
    try:
        from simtcad import _core  # noqa: F401
        return True
    except ImportError:
        return False
