"""Dopant diffusion physical models: Fickian Arrhenius + Fair vacancy-charge-state model.

Implements 1D (tridiagonal banded) and 2D (sparse FVM) implicit Crank-Nicolson and BDF1
solvers with concentration-dependent Fair diffusivity, built-in electric-field enhancement,
Si/SiO2 segregation, oxidizing-ambient moving boundary + OED, and an optional approximate
TED (Transient Enhanced Diffusion) multiplier.

References
----------
- R. B. Fair, "Concentration Profiles of Diffused Dopants in Silicon", in *Impurity Doping
  Processes in Silicon*, ed. F. F. Y. Wang, North-Holland (1981), pp. 315-442.
- F. J. Morin and J. P. Maita, *Phys. Rev.* 96, 28 (1954) (intrinsic carrier concentration).
- A. S. Grove, O. Leistiko, and C. T. Sah, *J. Appl. Phys.* 35, 2695 (1964) (Si/SiO2 segregation).
- J. D. Plummer, M. D. Deal, and P. B. Griffin, *Silicon VLSI Technology*, Prentice Hall (2000), Ch. 7.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.linalg import solve_banded
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve

from simtcad.fab.implant import normalize_species
from simtcad.fab.oxidation import SI_CONSUMPTION_RATIO, grow_oxide_1d, oxide_growth_rate_um_hr

KB_EV = 8.617333262e-5

# Si/SiO2 segregation coefficient m = C_Si / C_SiO2 (Grove, Leistiko & Sah 1964; Plummer 2000)
# m < 1: dopant depletes into oxide (Boron); m > 1: dopant piles up in Silicon (P, As).
SEGREGATION_COEFF: dict[str, float] = {
    "Boron": 0.30,
    "BF2": 0.30,
    "Phosphorus": 10.0,
    "Arsenic": 10.0,
}

# Approximate Oxidation-Enhanced Diffusion (OED) multipliers at 900-1100 C (Plummer 2000 Ch. 7)
DEFAULT_OED_FACTOR: dict[str, float] = {
    "Boron": 2.5,
    "BF2": 2.5,
    "Phosphorus": 2.5,
    "Arsenic": 1.1,
}

# Fair (1981) / Plummer (2000) Table 7.1 vacancy-charge-state diffusivity parameters:
# Each entry: (D0_neutral, Ea_neutral, D0_single, Ea_single, D0_double, Ea_double) in cm^2/s and eV
FAIR_PARAMS: dict[str, dict[str, tuple[float, float]]] = {
    "Boron": {
        "0": (0.037, 3.46),
        "+": (0.72, 3.46),
    },
    "Phosphorus": {
        "0": (3.85, 3.66),
        "-": (4.44, 4.00),
        "2-": (44.2, 4.37),
    },
    "Arsenic": {
        "0": (0.066, 3.44),
        "-": (12.0, 4.05),
    },
}


def intrinsic_carrier_conc(temperature_c: float) -> float:
    """Intrinsic carrier concentration n_i(T) [cm^-3] in Silicon at process temperatures.

    Morin & Maita (1954) / Fair (1981):
      n_i(T) = 3.87e16 * T^(3/2) * exp(-0.605 / (k_B * T))  [cm^-3]
    """
    T_K = temperature_c + 273.15
    return float(3.87e16 * (T_K ** 1.5) * np.exp(-0.605 / (KB_EV * T_K)))


def fair_diffusivity(
    species: str,
    conc_cm3: np.ndarray,
    net_doping_cm3: np.ndarray,
    temperature_c: float,
    use_field_enhancement: bool = True,
    oed_factor: float = 1.0,
    ted_factor: float = 1.0,
) -> np.ndarray:
    """Compute Fair's concentration-dependent diffusivity D(C, T) [cm^2/s].

    Includes:
      - Neutral and charged vacancy/interstitial terms (Fair 1981)
      - Built-in electric field enhancement factor h = 1 + |C| / sqrt(C^2 + 4*ni^2)
      - Optional OED (oxidizing ambient) and approximate TED multipliers
    """
    sp = normalize_species(species)
    if sp == "BF2":
        sp = "Boron"
    T_K = temperature_c + 273.15
    ni = intrinsic_carrier_conc(temperature_c)

    # Local charge neutrality for n and p at process temperature
    net = np.asarray(net_doping_cm3, dtype=np.float64)
    n = 0.5 * (net + np.sqrt(net * net + 4.0 * ni * ni))
    p = (ni * ni) / np.maximum(n, 1.0)

    params = FAIR_PARAMS[sp]
    D0_n, Ea_n = params["0"]
    D = np.full_like(net, D0_n * np.exp(-Ea_n / (KB_EV * T_K)), dtype=np.float64)

    if sp == "Boron":
        D0_p, Ea_p = params["+"]
        D = D + (D0_p * np.exp(-Ea_p / (KB_EV * T_K))) * (p / ni)
    elif sp == "Phosphorus":
        D0_m, Ea_m = params["-"]
        D0_2m, Ea_2m = params["2-"]
        ratio = n / ni
        D = (
            D
            + (D0_m * np.exp(-Ea_m / (KB_EV * T_K))) * ratio
            + (D0_2m * np.exp(-Ea_2m / (KB_EV * T_K))) * (ratio * ratio)
        )
    elif sp == "Arsenic":
        D0_m, Ea_m = params["-"]
        D = D + (D0_m * np.exp(-Ea_m / (KB_EV * T_K))) * (n / ni)

    if use_field_enhancement:
        c_abs = np.abs(np.asarray(conc_cm3, dtype=np.float64))
        h = 1.0 + c_abs / np.sqrt(c_abs * c_abs + 4.0 * ni * ni)
        D = D * h

    return D * float(oed_factor) * float(ted_factor)


def arrhenius_diffusivity(D0_cm2_s: float, Ea_eV: float, temperature_c: float) -> float:
    """Simple Arrhenius diffusivity D = D0 * exp(-Ea / (k_B * T)) [cm^2/s]."""
    T_K = temperature_c + 273.15
    return float(D0_cm2_s * np.exp(-Ea_eV / (KB_EV * T_K)))


@dataclass
class DiffusionResult1D:
    """Output of a 1D implicit diffusion solve."""

    conc_cm3: np.ndarray
    oxide_thickness_nm: float
    si_consumed_nm: float
    method: str
    n_time_steps: int
    approximate_ted: bool
    ted_factor: float
    oed_factor: float


def _assemble_1d_operator(
    z_cm: np.ndarray,
    D_nodes: np.ndarray,
    surface_bc: str,
    surface_coeff: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assemble 1D finite-volume diffusion operator L such that dC/dt = L C.

    Returns (lower, diag, upper) tridiagonal arrays of length N.
    Supports non-uniform grids z_cm.
    """
    N = z_cm.size
    dz = np.diff(z_cm)  # length N-1
    # Dual control-volume widths
    vol = np.empty(N, dtype=np.float64)
    vol[0] = 0.5 * dz[0]
    vol[-1] = 0.5 * dz[-1]
    vol[1:-1] = 0.5 * (dz[:-1] + dz[1:])

    # Face diffusivities (harmonic-like / arithmetic mean; arithmetic is positive and smooth)
    D_face = 0.5 * (D_nodes[:-1] + D_nodes[1:])
    flux_coeff = D_face / dz  # length N-1

    lower = np.zeros(N, dtype=np.float64)
    diag = np.zeros(N, dtype=np.float64)
    upper = np.zeros(N, dtype=np.float64)

    # Interior & boundary flux contributions: (F_{i+1/2} - F_{i-1/2}) / vol_i
    diag[:-1] -= flux_coeff / vol[:-1]
    upper[:-1] += flux_coeff / vol[:-1]
    diag[1:] -= flux_coeff / vol[1:]
    lower[1:] += flux_coeff / vol[1:]

    # Surface BC at i=0:
    # - "neumann": zero flux (already satisfied)
    # - "robin" / "segregation": outgoing flux J_0 = surface_coeff * C_0 -> diag[0] -= surface_coeff / vol[0]
    if surface_bc in ("robin", "segregation"):
        diag[0] -= surface_coeff / vol[0]

    return lower, diag, upper


def diffuse_1d(
    z_um: np.ndarray,
    conc_cm3: np.ndarray,
    temperature_c: float,
    time_s: float,
    species: str = "Phosphorus",
    model: str = "fair",
    D0_cm2_s: float | None = None,
    Ea_eV: float | None = None,
    constant_D_cm2_s: float | None = None,
    other_net_doping_cm3: np.ndarray | None = None,
    method: str = "crank_nicolson",
    n_steps: int | None = None,
    surface_bc: str = "neumann",
    surface_conc_cm3: float | None = None,
    ambient: str = "inert",
    initial_oxide_nm: float = 0.0,
    orientation: str = "100",
    use_massoud: bool = True,
    use_field_enhancement: bool = True,
    oed_factor: float | None = None,
    ted_factor: float = 1.0,
    segregation_h_cm_s: float = 1.0e-7,
) -> DiffusionResult1D:
    """Solve 1D dopant diffusion with implicit Crank-Nicolson or BDF1 time stepping.

    Parameters
    ----------
    z_um : 1D depth grid [um] measured downward from the Si surface (z=0).
    conc_cm3 : initial species concentration profile [cm^-3] (non-negative or signed for legacy).
    temperature_c : anneal temperature [deg C].
    time_s : anneal duration [s].
    species : 'Boron', 'Phosphorus', 'Arsenic', or 'BF2'.
    model : 'fair' (concentration-dependent) or 'arrhenius' (constant D).
    method : 'crank_nicolson' (theta=0.5) or 'bdf1' (theta=1.0).
    surface_bc : 'neumann' (zero flux), 'dirichlet' (fixed surface_conc_cm3), or 'segregation'.
    ambient : 'inert', 'dry', or 'wet' (dry/wet couple Deal-Grove oxidation + moving boundary).
    ted_factor : optional approximate Transient Enhanced Diffusion multiplier (default 1.0;
        flagged in result.approximate_ted when != 1.0).
    """
    if time_s <= 0.0:
        return DiffusionResult1D(
            conc_cm3=conc_cm3.copy(),
            oxide_thickness_nm=initial_oxide_nm,
            si_consumed_nm=0.0,
            method=method,
            n_time_steps=0,
            approximate_ted=(ted_factor != 1.0),
            ted_factor=float(ted_factor),
            oed_factor=1.0,
        )

    sp = normalize_species(species)
    amb = ambient.strip().lower()
    oxidizing = amb in ("dry", "wet")
    if oed_factor is None:
        oed = DEFAULT_OED_FACTOR[sp] if oxidizing else 1.0
    else:
        oed = float(oed_factor)

    theta = 0.5 if method.strip().lower() in ("crank_nicolson", "cn") else 1.0
    z_cm = np.asarray(z_um, dtype=np.float64) * 1e-4
    N = z_cm.size
    C = np.asarray(conc_cm3, dtype=np.float64).copy()
    other_net = np.zeros_like(C) if other_net_doping_cm3 is None else np.asarray(other_net_doping_cm3, dtype=np.float64)

    # Determine reasonable number of time steps
    if n_steps is None:
        n_steps = 80 if (model == "fair" or oxidizing) else 50
    n_steps = max(int(n_steps), 4)
    dt = time_s / n_steps

    x_ox_nm = float(initial_oxide_nm)
    total_si_consumed_nm = 0.0
    m_seg = SEGREGATION_COEFF[sp]
    sign = -1.0 if sp in ("Boron", "BF2") else 1.0

    if surface_bc.strip().lower() == "dirichlet" and surface_conc_cm3 is not None:
        C[0] = float(surface_conc_cm3)
    # Track oxide-side interface concentration for segregation balance
    C_ox_iface = C[0] / m_seg if C[0] > 0 else 0.0

    for _ in range(n_steps):
        # 1. Compute diffusivity D(z) [cm^2/s]
        if constant_D_cm2_s is not None:
            D_nodes = np.full(N, float(constant_D_cm2_s) * oed * ted_factor, dtype=np.float64)
        elif model.strip().lower() == "arrhenius":
            if D0_cm2_s is None or Ea_eV is None:
                D0_n, Ea_n = FAIR_PARAMS["Boron" if sp == "BF2" else sp]["0"]
                D_val = arrhenius_diffusivity(D0_n, Ea_n, temperature_c)
            else:
                D_val = arrhenius_diffusivity(D0_cm2_s, Ea_eV, temperature_c)
            D_nodes = np.full(N, D_val * oed * ted_factor, dtype=np.float64)
        else:
            net_doping = other_net + sign * C
            D_nodes = fair_diffusivity(
                sp,
                C,
                net_doping,
                temperature_c,
                use_field_enhancement=use_field_enhancement,
                oed_factor=oed,
                ted_factor=ted_factor,
            )

        # 2. Oxidation moving-boundary velocity & segregation coefficient
        bc_mode = surface_bc.strip().lower()
        surf_coeff = 0.0
        surf_source = 0.0
        si_shift_um = 0.0

        if oxidizing:
            ox_step = grow_oxide_1d(
                x_ox_nm,
                temperature_c=temperature_c,
                time_min=dt / 60.0,
                ambient=amb,
                orientation=orientation,
                use_massoud=use_massoud,
                n_steps=10,
            )
            si_shift_um = ox_step.si_consumed_nm * 1e-3
            v_ox_cm_s = (ox_step.delta_oxide_nm * 1e-7) / dt
            v_si_cm_s = SI_CONSUMPTION_RATIO * v_ox_cm_s
            x_ox_nm = ox_step.oxide_thickness_nm
            total_si_consumed_nm += ox_step.si_consumed_nm
            # Moving Si/SiO2 segregation flux (Grove, Leistiko & Sah 1964):
            # J_out = v_ox * (1/m - alpha) * C_Si  (positive = depletion into oxide, negative = pile-up in Si)
            bc_mode = "segregation"
            surf_coeff = v_ox_cm_s * (1.0 / m_seg - SI_CONSUMPTION_RATIO)
        elif bc_mode == "segregation":
            # Stationary Si/SiO2 interface mass-transfer flux: J_out = h * (C_Si - m * C_ox)
            surf_coeff = segregation_h_cm_s
            surf_source = segregation_h_cm_s * m_seg * C_ox_iface

        # 3. Assemble 1D FVM operator and solve (I - theta*dt*L) C^{n+1} = (I + (1-theta)*dt*L) C^n + rhs
        lower, diag, upper = _assemble_1d_operator(z_cm, D_nodes, bc_mode, surf_coeff)

        # RHS = C + (1 - theta) * dt * (L @ C)
        LC = diag * C
        LC[1:] += lower[1:] * C[:-1]
        LC[:-1] += upper[:-1] * C[1:]
        rhs = C + (1.0 - theta) * dt * LC
        if bc_mode == "segregation" and surf_source != 0.0:
            dz0 = z_cm[1] - z_cm[0]
            rhs[0] += dt * surf_source / (0.5 * dz0)

        # LHS banded matrix (I - theta * dt * L)
        ab = np.zeros((3, N), dtype=np.float64)
        ab[0, 1:] = -theta * dt * upper[:-1]
        ab[1, :] = 1.0 - theta * dt * diag
        ab[2, :-1] = -theta * dt * lower[1:]

        if bc_mode == "dirichlet":
            if surface_conc_cm3 is None:
                raise ValueError("surface_conc_cm3 must be provided when surface_bc='dirichlet'")
            ab[0, 1] = 0.0
            ab[1, 0] = 1.0
            rhs[0] = float(surface_conc_cm3)

        C_new = solve_banded((1, 1), ab, rhs, overwrite_ab=True, overwrite_b=True)

        # 4. Shift Si grid if silicon was consumed by oxidation
        if si_shift_um > 0.0:
            # New z=0 corresponds to old z = si_shift_um
            C_new = np.interp(z_um + si_shift_um, z_um, C_new, right=C_new[-1])
            if other_net_doping_cm3 is not None:
                other_net = np.interp(z_um + si_shift_um, z_um, other_net, right=other_net[-1])

        C = C_new

    return DiffusionResult1D(
        conc_cm3=C,
        oxide_thickness_nm=x_ox_nm,
        si_consumed_nm=total_si_consumed_nm,
        method=method,
        n_time_steps=n_steps,
        approximate_ted=(ted_factor != 1.0),
        ted_factor=float(ted_factor),
        oed_factor=oed,
    )


def diffuse_2d(
    x_um: np.ndarray,
    z_um: np.ndarray,
    conc_cm3: np.ndarray,
    temperature_c: float,
    time_s: float,
    species: str = "Phosphorus",
    model: str = "fair",
    other_net_doping_cm3: np.ndarray | None = None,
    method: str = "bdf1",
    n_steps: int = 20,
    use_field_enhancement: bool = True,
    oed_factor: float = 1.0,
    ted_factor: float = 1.0,
) -> np.ndarray:
    """Solve 2D implicit dopant diffusion on a structured rectangular grid (nz, nx).

    Uses finite-volume discretization with zero-flux Neumann boundary conditions
    on all four boundaries and sparse direct solve (scipy.sparse.linalg.spsolve).
    """
    if time_s <= 0.0:
        return conc_cm3.copy()

    sp = normalize_species(species)
    sign = -1.0 if sp in ("Boron", "BF2") else 1.0
    theta = 0.5 if method.strip().lower() in ("crank_nicolson", "cn") else 1.0

    x_cm = np.asarray(x_um, dtype=np.float64) * 1e-4
    z_cm = np.asarray(z_um, dtype=np.float64) * 1e-4
    nx, nz = x_cm.size, z_cm.size
    N = nx * nz

    dx = np.diff(x_cm)
    dz = np.diff(z_cm)
    vx = np.empty(nx, dtype=np.float64)
    vx[0], vx[-1], vx[1:-1] = 0.5 * dx[0], 0.5 * dx[-1], 0.5 * (dx[:-1] + dx[1:])
    vz = np.empty(nz, dtype=np.float64)
    vz[0], vz[-1], vz[1:-1] = 0.5 * dz[0], 0.5 * dz[-1], 0.5 * (dz[:-1] + dz[1:])

    C = np.asarray(conc_cm3, dtype=np.float64).copy()
    other_net = np.zeros_like(C) if other_net_doping_cm3 is None else np.asarray(other_net_doping_cm3, dtype=np.float64)
    dt = time_s / max(int(n_steps), 1)

    for _ in range(max(int(n_steps), 1)):
        if model.strip().lower() == "arrhenius":
            D0_n, Ea_n = FAIR_PARAMS["Boron" if sp == "BF2" else sp]["0"]
            D = np.full((nz, nx), arrhenius_diffusivity(D0_n, Ea_n, temperature_c) * oed_factor * ted_factor)
        else:
            net = other_net + sign * C
            D = fair_diffusivity(
                sp, C, net, temperature_c,
                use_field_enhancement=use_field_enhancement,
                oed_factor=oed_factor,
                ted_factor=ted_factor,
            )

        # Build sparse operator L (N x N), node index k = iz * nx + ix
        L = lil_matrix((N, N), dtype=np.float64)

        # x-faces
        Dx_face = 0.5 * (D[:, :-1] + D[:, 1:])  # (nz, nx-1)
        fx = Dx_face / dx[None, :]
        # z-faces
        Dz_face = 0.5 * (D[:-1, :] + D[1:, :])  # (nz-1, nx)
        fz = Dz_face / dz[:, None]

        # Vectorized CSR assembly via COO triplets
        rows: list[np.ndarray] = []
        cols: list[np.ndarray] = []
        vals: list[np.ndarray] = []
        diag = np.zeros((nz, nx), dtype=np.float64)

        # Horizontal couplings
        iz_g, ix_g = np.meshgrid(np.arange(nz), np.arange(nx - 1), indexing="ij")
        k_l = (iz_g * nx + ix_g).ravel()
        k_r = (iz_g * nx + (ix_g + 1)).ravel()
        w_l = (fx / vx[None, :-1]).ravel()
        w_r = (fx / vx[None, 1:]).ravel()
        rows.extend([k_l, k_r])
        cols.extend([k_r, k_l])
        vals.extend([w_l, w_r])
        diag[:, :-1] -= fx / vx[None, :-1]
        diag[:, 1:] -= fx / vx[None, 1:]

        # Vertical couplings
        iz_g2, ix_g2 = np.meshgrid(np.arange(nz - 1), np.arange(nx), indexing="ij")
        k_t = (iz_g2 * nx + ix_g2).ravel()
        k_b = ((iz_g2 + 1) * nx + ix_g2).ravel()
        w_t = (fz / vz[:-1, None]).ravel()
        w_b = (fz / vz[1:, None]).ravel()
        rows.extend([k_t, k_b])
        cols.extend([k_b, k_t])
        vals.extend([w_t, w_b])
        diag[:-1, :] -= fz / vz[:-1, None]
        diag[1:, :] -= fz / vz[1:, None]

        k_all = np.arange(N)
        rows.append(k_all)
        cols.append(k_all)
        vals.append(diag.ravel())

        from scipy.sparse import coo_matrix
        L_csr = coo_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
            shape=(N, N),
        ).tocsr()

        c_vec = C.ravel()
        rhs = c_vec + (1.0 - theta) * dt * (L_csr @ c_vec)
        from scipy.sparse import eye
        A_mat = (eye(N, format="csr") - theta * dt * L_csr)
        C = spsolve(A_mat, rhs).reshape((nz, nx))

    return C
