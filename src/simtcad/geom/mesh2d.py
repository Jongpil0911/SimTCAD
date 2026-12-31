"""2D structured non-uniform tensor-product FVM mesh, regions, contacts, traps, and doping."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
import numpy as np

from simtcad.materials import (
    Material,
    algan_material,
    aln_material,
    gan_material,
    silicon_material,
    sin_material,
    sio2_material,
)


class RegionType(IntEnum):
    SILICON = 1
    OXIDE = 2
    GAN = 3
    ALGAN = 4
    ALN = 5
    SIN = 6
    PGAN = 7
    GAN_CAP = 8
    GAN_BUF = 9


@dataclass
class Contact:
    """Boundary contact definition on a 2D mesh."""

    name: str
    kind: str  # "ohmic", "gate", or "schottky"
    node_indices: np.ndarray  # 1D array of flattened node indices (iy * nx + ix)
    workfunction_shift: float = 0.0  # Phi_ms [V] for MOS gate contacts (V_eff = V_g - Phi_ms)
    barrier_height_eV: float | None = None  # Explicit Schottky barrier height phi_B [eV]
    workfunction_eV: float | None = None    # Metal workfunction Phi_M [eV] (phi_B = Phi_M - chi)
    schottky_blocking: bool = True          # Ideal zero-leakage blocking gate vs thermionic BC
    schottky_model: str = "blocking"        # "blocking" | "thermionic" | "thermionic_tunneling"
    v_rn: float = 2.0e7                     # Electron thermionic recombination velocity [cm/s]
    v_rp: float = 5.2e6                     # Hole thermionic recombination velocity [cm/s]
    tunneling_mass_e: float = 0.20          # Electron WKB tunneling effective mass [m0]
    tunneling_mass_h: float = 0.25          # Light-hole WKB tunneling effective mass [m0] (GaN)
    fermi_pinning_S: float = 1.0            # Cowley-Sze pinning slope S in [0, 1] (1.0 = ideal Schottky-Mott)
    cnl_from_ev_eV: float | None = None     # Charge neutrality level above Ev [eV] when S < 1.0


@dataclass
class SheetCharge:
    """Fixed sheet charge density sigma [cm^-2] along a 1D interface/surface."""

    name: str
    sigma_cm2: float               # Signed number density [cm^-2] (+ = positive fixed charge)
    node_indices: np.ndarray       # Flattened node indices along the interface
    edge_lengths_cm: np.ndarray    # Dual edge length [cm] belonging to each node


@dataclass
class BulkTrap:
    """Steady-state SRH bulk trap distribution in one or more semiconductor regions."""

    name: str
    kind: str                      # "acceptor" (0 / -1) or "donor" (+1 / 0)
    conc: float                    # Trap concentration N_t [cm^-3]
    energy_eV: float               # Trap energy level [eV] relative to ref ("Ec" or "Ev")
    ref: str = "Ec"                # "Ec" (E_c - energy_eV) or "Ev" (E_v + energy_eV)
    sigma_n: float = 1.0e-15       # Electron capture cross section [cm^2]
    sigma_p: float = 1.0e-15       # Hole capture cross section [cm^2]
    region_ids: tuple[int, ...] = ()  # RegionType IDs where trap is present (empty => all semi)
    node_mask: np.ndarray | None = None  # Optional explicit boolean mask (n_nodes,)


@dataclass
class SurfaceTrap:
    """Steady-state SRH interface/surface trap distribution (e.g. AlGaN surface donor states)."""

    name: str
    kind: str                      # "donor" (+1 / 0) or "acceptor" (0 / -1)
    conc_cm2: float                # Sheet trap density N_st [cm^-2]
    energy_eV: float               # Energy below E_c [eV] (when ref="Ec") or above E_v (ref="Ev")
    node_indices: np.ndarray       # Flattened node indices on the surface
    edge_lengths_cm: np.ndarray    # Dual edge length [cm] belonging to each surface node
    ref: str = "Ec"
    sigma_n: float = 1.0e-15
    sigma_p: float = 1.0e-15


@dataclass
class Mesh2D:
    """2D tensor-product finite-volume (Voronoi box) mesh.

    Coordinates are in centimeters [cm].
    Node index convention: k = iy * nx + ix, with x increasing left->right, y increasing bottom->top.
    Cell (ix, iy) lies in [x[ix], x[ix+1]] x [y[iy], y[iy+1]] and has a single material RegionType.
    """

    x: np.ndarray  # shape (nx,) [cm]
    y: np.ndarray  # shape (ny,) [cm]
    cell_region: np.ndarray  # shape (ny-1, nx-1) of RegionType
    net_doping: np.ndarray  # shape (ny, nx) [cm^-3], N_D - N_A (defined on semiconductor nodes)
    total_doping: np.ndarray  # shape (ny, nx) [cm^-3], N_D + N_A (for mobility models)
    contacts: dict[str, Contact] = field(default_factory=dict)
    width: float = 1.0  # Out-of-plane device width W [cm] (currents reported in A/cm when W=1)

    # Optional multi-material / heterojunction extensions (empty/None for legacy Si/SiO2 meshes)
    region_materials: dict[int, Material] = field(default_factory=dict)
    Nd: np.ndarray | None = None
    Na: np.ndarray | None = None
    sheet_charges: list[SheetCharge] = field(default_factory=list)
    bulk_traps: list[BulkTrap] = field(default_factory=list)
    surface_traps: list[SurfaceTrap] = field(default_factory=list)
    auto_polarization: bool = False
    polarization_scale: float = 1.0
    channel_2deg_mask: np.ndarray | None = None  # shape (ny, nx) bool marking 2DEG region

    @property
    def nx(self) -> int:
        return int(self.x.size)

    @property
    def ny(self) -> int:
        return int(self.y.size)

    @property
    def n_nodes(self) -> int:
        return self.nx * self.ny

    def idx(self, ix: int, iy: int) -> int:
        return iy * self.nx + ix

    def is_heterostructure(self) -> bool:
        """True if this mesh uses non-Si or multi-semiconductor regions (e.g. GaN/AlGaN, SiC, SiGe)."""
        if self.region_materials:
            semi_names = {
                m.name.lower() for m in self.region_materials.values() if m.is_semiconductor
            }
            if len(semi_names) > 1 or (semi_names and semi_names != {"silicon"}):
                return True
        regs = set(int(r) for r in np.unique(self.cell_region))
        return bool(regs - {int(RegionType.SILICON), int(RegionType.OXIDE)})

    def effective_region_materials(self) -> dict[int, Material]:
        """Return region-id -> Material mapping, defaulting to Silicon/SiO2 for legacy meshes."""
        if self.region_materials:
            return self.region_materials
        return {
            int(RegionType.SILICON): silicon_material(),
            int(RegionType.OXIDE): sio2_material(),
        }

    def cell_is_semiconductor(self) -> np.ndarray:
        """Boolean mask (ny-1, nx-1) True for semiconductor cells."""
        if not self.region_materials:
            return self.cell_region == RegionType.SILICON
        semi_ids = [rid for rid, m in self.region_materials.items() if m.is_semiconductor]
        return np.isin(self.cell_region, semi_ids)

    def node_is_semiconductor(self) -> np.ndarray:
        """Boolean mask (n_nodes,) True if node touches at least one semiconductor cell."""
        ny, nx = self.ny, self.nx
        mask = np.zeros((ny, nx), dtype=bool)
        semi = self.cell_is_semiconductor()
        mask[:-1, :-1] |= semi
        mask[:-1, 1:] |= semi
        mask[1:, :-1] |= semi
        mask[1:, 1:] |= semi
        return mask.ravel()

    def node_is_silicon(self) -> np.ndarray:
        """Backwards-compatible alias for semiconductor node mask."""
        return self.node_is_semiconductor()

    def semiconductor_control_volume(self) -> np.ndarray:
        """Area [cm^2] of each node's Voronoi control volume inside semiconductor cells."""
        ny, nx = self.ny, self.nx
        dx = np.diff(self.x)
        dy = np.diff(self.y)
        cell_area = np.outer(dy, dx)
        semi_area = np.where(self.cell_is_semiconductor(), 0.25 * cell_area, 0.0)
        vol = np.zeros((ny, nx), dtype=np.float64)
        vol[:-1, :-1] += semi_area
        vol[:-1, 1:] += semi_area
        vol[1:, :-1] += semi_area
        vol[1:, 1:] += semi_area
        return vol.ravel()

    def silicon_control_volume(self) -> np.ndarray:
        """Backwards-compatible alias for semiconductor control volume."""
        return self.semiconductor_control_volume()

    def total_control_volume(self) -> np.ndarray:
        """Total Voronoi box area [cm^2] (all regions) for each node."""
        ny, nx = self.ny, self.nx
        dx = np.diff(self.x)
        dy = np.diff(self.y)
        quarter = 0.25 * np.outer(dy, dx)
        vol = np.zeros((ny, nx), dtype=np.float64)
        vol[:-1, :-1] += quarter
        vol[:-1, 1:] += quarter
        vol[1:, :-1] += quarter
        vol[1:, 1:] += quarter
        return vol.ravel()


def graded_1d(start: float, end: float, n: int, bias: float = 1.0) -> np.ndarray:
    """Create n points from start to end; bias > 1 clusters near start, bias < 1 near end."""
    t = np.linspace(0.0, 1.0, n)
    if abs(bias - 1.0) < 1e-12:
        return start + (end - start) * t
    s = (np.exp(bias * t) - 1.0) / (np.exp(bias) - 1.0)
    return start + (end - start) * s


def merge_grid_segments(segments: list[np.ndarray]) -> np.ndarray:
    """Concatenate sorted 1D grid segments, removing duplicate boundary points."""
    pts = np.concatenate(segments)
    pts = np.sort(pts)
    keep = np.ones(pts.size, dtype=bool)
    keep[1:] = np.diff(pts) > 1e-13
    return pts[keep]


def _horizontal_edge_lengths(x: np.ndarray, ix_indices: np.ndarray) -> np.ndarray:
    """Compute dual horizontal edge length Delta_x [cm] for a subset of nodes along a horizontal line."""
    nx = x.size
    lengths = np.zeros(ix_indices.size, dtype=np.float64)
    ix_set = set(int(i) for i in ix_indices)
    for j, ix in enumerate(ix_indices):
        ix_i = int(ix)
        L = 0.0
        if ix_i > 0 and (ix_i - 1) in ix_set:
            L += 0.5 * (x[ix_i] - x[ix_i - 1])
        if ix_i < nx - 1 and (ix_i + 1) in ix_set:
            L += 0.5 * (x[ix_i + 1] - x[ix_i])
        lengths[j] = L
    return lengths


def build_pn_diode_2d(
    length_um: float = 2.0,
    height_um: float = 0.5,
    junction_um: float = 1.0,
    Na: float = 1.0e16,
    Nd: float = 1.0e16,
    nx_half: int = 30,
    ny: int = 5,
    width_cm: float = 1.0,
) -> Mesh2D:
    """Build a 2D rectangular abrupt PN diode mesh with grading around the junction."""
    L = length_um * 1e-4
    H = height_um * 1e-4
    xj = junction_um * 1e-4

    x_left = xj - graded_1d(0.0, xj, nx_half, bias=2.2)[::-1]
    x_right = graded_1d(xj, L, nx_half, bias=2.2)
    x = merge_grid_segments([x_left, x_right])
    y = np.linspace(0.0, H, ny)

    nx, ny_n = x.size, y.size
    cell_region = np.full((ny_n - 1, nx - 1), RegionType.SILICON, dtype=np.int32)

    X, _ = np.meshgrid(x, y)
    Nd_arr = np.where(X > xj, Nd, 0.0)
    Na_arr = np.where(X < xj, Na, 0.0)
    net = Nd_arr - Na_arr
    tot = Nd_arr + Na_arr

    anode_nodes = np.array([iy * nx + 0 for iy in range(ny_n)], dtype=np.int64)
    cathode_nodes = np.array([iy * nx + (nx - 1) for iy in range(ny_n)], dtype=np.int64)

    contacts = {
        "anode": Contact(name="anode", kind="ohmic", node_indices=anode_nodes),
        "cathode": Contact(name="cathode", kind="ohmic", node_indices=cathode_nodes),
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


def build_mosfet_2d(
    L_gate_um: float = 1.0,
    L_sd_um: float = 0.5,
    H_si_um: float = 0.8,
    t_ox_nm: float = 15.0,
    xj_um: float = 0.15,
    Na_sub: float = 1.0e17,
    Nd_sd: float = 1.0e19,
    workfunction_shift: float = 0.0,
    width_cm: float = 1.0,
    nx_sd: int = 12,
    nx_ch: int = 28,
    ny_si_surf: int = 16,
    ny_si_bulk: int = 10,
    ny_ox: int = 5,
    doping_profile: str = "box",
) -> Mesh2D:
    """Build a 2D planar long-channel n-MOSFET mesh (Si substrate + SiO2 gate oxide)."""
    L_sd = L_sd_um * 1e-4
    L_g = L_gate_um * 1e-4
    L_tot = 2.0 * L_sd + L_g
    H_si = H_si_um * 1e-4
    t_ox = t_ox_nm * 1e-7
    xj = xj_um * 1e-4

    x_src = L_sd - graded_1d(0.0, L_sd, nx_sd, bias=1.5)[::-1]
    x_ch_l = graded_1d(L_sd, L_sd + 0.5 * L_g, nx_ch // 2 + 1, bias=1.6)
    x_ch_r = (L_sd + L_g) - graded_1d(0.0, 0.5 * L_g, nx_ch // 2 + 1, bias=1.6)[::-1]
    x_drn = graded_1d(L_sd + L_g, L_tot, nx_sd, bias=1.5)
    x = merge_grid_segments([x_src, x_ch_l, x_ch_r, x_drn])

    y_bulk = (H_si - xj) - graded_1d(0.0, H_si - xj, ny_si_bulk, bias=1.6)[::-1]
    y_surf = H_si - graded_1d(0.0, xj, ny_si_surf, bias=2.5)[::-1]
    y_ox = np.linspace(H_si, H_si + t_ox, ny_ox)
    y = merge_grid_segments([y_bulk, y_surf, y_ox])

    nx, ny_n = x.size, y.size
    iy_iface = int(np.argmin(np.abs(y - H_si)))

    cell_region = np.full((ny_n - 1, nx - 1), RegionType.SILICON, dtype=np.int32)
    cell_region[iy_iface:, :] = RegionType.OXIDE

    X, Y = np.meshgrid(x, y)
    depth = H_si - Y

    if doping_profile == "gaussian":
        sigma_y = xj / np.sqrt(np.log(max(Nd_sd / Na_sub, 10.0)))
        sigma_x = 0.7 * sigma_y
        dx_s = np.maximum(X - L_sd, 0.0)
        dx_d = np.maximum((L_sd + L_g) - X, 0.0)
        dy_pos = np.maximum(depth, 0.0)
        nd_s = Nd_sd * np.exp(-0.5 * (dx_s / sigma_x) ** 2 - 0.5 * (dy_pos / sigma_y) ** 2)
        nd_d = Nd_sd * np.exp(-0.5 * (dx_d / sigma_x) ** 2 - 0.5 * (dy_pos / sigma_y) ** 2)
        Nd = np.where(Y <= H_si + 1e-12, nd_s + nd_d, 0.0)
        Na = np.where(Y <= H_si + 1e-12, Na_sub, 0.0)
    else:
        in_src = (X <= L_sd + 1e-12) & (depth >= -1e-12) & (depth <= xj + 1e-12)
        in_drn = (X >= L_sd + L_g - 1e-12) & (depth >= -1e-12) & (depth <= xj + 1e-12)
        Nd = np.where((in_src | in_drn) & (Y <= H_si + 1e-12), Nd_sd, 0.0)
        Na = np.where(Y <= H_si + 1e-12, Na_sub, 0.0)

    net = Nd - Na
    tot = Nd + Na

    src_mask = (Y == H_si) & (X <= 0.6 * L_sd + 1e-12)
    drn_mask = (Y == H_si) & (X >= L_tot - 0.6 * L_sd - 1e-12)
    gate_mask = (Y == y[-1]) & (X >= L_sd - 1e-12) & (X <= L_sd + L_g + 1e-12)
    bulk_mask = Y == y[0]

    def mask_to_indices(m: np.ndarray) -> np.ndarray:
        iys, ixs = np.where(m)
        return (iys * nx + ixs).astype(np.int64)

    contacts = {
        "source": Contact(name="source", kind="ohmic", node_indices=mask_to_indices(src_mask)),
        "drain": Contact(name="drain", kind="ohmic", node_indices=mask_to_indices(drn_mask)),
        "gate": Contact(
            name="gate",
            kind="gate",
            node_indices=mask_to_indices(gate_mask),
            workfunction_shift=workfunction_shift,
        ),
        "bulk": Contact(name="bulk", kind="ohmic", node_indices=mask_to_indices(bulk_mask)),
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



def build_pmos_2d(
    L_gate_um: float = 1.0,
    L_sd_um: float = 0.5,
    H_si_um: float = 0.8,
    t_ox_nm: float = 15.0,
    xj_um: float = 0.15,
    Nd_sub: float = 1.0e17,
    Na_sd: float = 1.0e19,
    workfunction_shift: float = 0.0,
    width_cm: float = 1.0,
    nx_sd: int = 12,
    nx_ch: int = 28,
    ny_si_surf: int = 16,
    ny_si_bulk: int = 10,
    ny_ox: int = 5,
    doping_profile: str = "box",
) -> Mesh2D:
    """Build a 2D planar long-channel p-MOSFET mesh (n-type Si substrate + p+ S/D + SiO2 oxide)."""
    nmos = build_mosfet_2d(
        L_gate_um=L_gate_um,
        L_sd_um=L_sd_um,
        H_si_um=H_si_um,
        t_ox_nm=t_ox_nm,
        xj_um=xj_um,
        Na_sub=Nd_sub,
        Nd_sd=Na_sd,
        workfunction_shift=workfunction_shift,
        width_cm=width_cm,
        nx_sd=nx_sd,
        nx_ch=nx_ch,
        ny_si_surf=ny_si_surf,
        ny_si_bulk=ny_si_bulk,
        ny_ox=ny_ox,
        doping_profile=doping_profile,
    )
    return Mesh2D(
        x=nmos.x,
        y=nmos.y,
        cell_region=nmos.cell_region,
        net_doping=-nmos.net_doping,
        total_doping=nmos.total_doping,
        contacts=nmos.contacts,
        width=nmos.width,
    )

def build_gan_1d_cap(
    al_fraction: float = 0.25,
    t_bar_nm: float = 22.0,
    t_aln_nm: float = 0.0,
    t_cap_nm: float = 0.0,
    H_ch_nm: float = 150.0,
    H_buf_nm: float = 500.0,
    Nd_ch: float = 1.0e15,
    N_trap_buf: float = 0.0,
    E_trap_buf_from_Ev: float = 0.9,
    gate_workfunction_eV: float = 5.15,
    gate_barrier_eV: float | None = None,
    polarization_scale: float = 1.0,
    T: float = 300.0,
    bowing_eg: float = 0.7,
    ny_bar: int = 18,
    ny_ch: int = 36,
    ny_buf: int = 14,
) -> Mesh2D:
    """Build a quasi-1D (nx=3) AlGaN/GaN Schottky capacitor mesh for exact 1D charge-control checks."""
    H_buf = H_buf_nm * 1e-7
    H_ch = H_ch_nm * 1e-7
    t_aln = t_aln_nm * 1e-7
    t_bar = t_bar_nm * 1e-7
    t_cap = t_cap_nm * 1e-7

    y_ch_bot = H_buf
    y_ch_top = y_ch_bot + H_ch
    y_aln_top = y_ch_top + t_aln
    y_bar_top = y_aln_top + t_bar
    y_top = y_bar_top + t_cap

    segs = [
        y_ch_bot - graded_1d(0.0, H_buf, ny_buf, bias=2.2)[::-1],
        y_ch_top - graded_1d(0.0, H_ch, ny_ch, bias=4.5)[::-1],
    ]
    if t_aln > 0.0:
        segs.append(np.linspace(y_ch_top, y_aln_top, max(5, int(round(t_aln_nm / 0.25)) + 1)))
    segs.append(graded_1d(y_aln_top, y_bar_top, ny_bar, bias=1.5))
    if t_cap > 0.0:
        segs.append(np.linspace(y_bar_top, y_top, max(4, int(round(t_cap_nm / 0.25)) + 1)))
    y = merge_grid_segments(segs)
    x = np.linspace(0.0, 1.0e-4, 3)

    nx, ny_n = x.size, y.size
    y_mid = 0.5 * (y[:-1] + y[1:])
    cell_region = np.full((ny_n - 1, nx - 1), RegionType.GAN, dtype=np.int32)
    cell_region[y_mid < y_ch_bot, :] = RegionType.GAN_BUF
    if t_aln > 0.0:
        cell_region[(y_mid >= y_ch_top) & (y_mid < y_aln_top), :] = RegionType.ALN
    cell_region[(y_mid >= y_aln_top) & (y_mid < y_bar_top), :] = RegionType.ALGAN
    if t_cap > 0.0:
        cell_region[y_mid >= y_bar_top, :] = RegionType.GAN_CAP

    gan = gan_material(T=T)
    algan = algan_material(al_fraction, T=T, strained_on="GaN", bowing_eg=bowing_eg)
    reg_mats: dict[int, Material] = {
        int(RegionType.GAN): gan,
        int(RegionType.GAN_BUF): gan,
        int(RegionType.ALGAN): algan,
    }
    if t_aln > 0.0:
        reg_mats[int(RegionType.ALN)] = aln_material(T=T, strained_on="GaN")
    if t_cap > 0.0:
        reg_mats[int(RegionType.GAN_CAP)] = gan

    _, Y = np.meshgrid(x, y)
    Nd = np.where(Y <= y_ch_top + 1e-12, Nd_ch, 0.0)
    Na = np.zeros_like(Nd)

    gate_nodes = np.array([(ny_n - 1) * nx + ix for ix in range(nx)], dtype=np.int64)
    sub_nodes = np.array([0 * nx + ix for ix in range(nx)], dtype=np.int64)
    contacts = {
        "gate": Contact(
            name="gate",
            kind="schottky",
            node_indices=gate_nodes,
            workfunction_eV=None if gate_barrier_eV is not None else gate_workfunction_eV,
            barrier_height_eV=gate_barrier_eV,
            schottky_blocking=True,
        ),
        "substrate": Contact(name="substrate", kind="ohmic", node_indices=sub_nodes),
    }

    bulk_traps: list[BulkTrap] = []
    if N_trap_buf > 0.0:
        bulk_traps.append(
            BulkTrap(
                name="buffer_acceptor_trap",
                kind="acceptor",
                conc=N_trap_buf,
                energy_eV=E_trap_buf_from_Ev,
                ref="Ev",
                region_ids=(int(RegionType.GAN_BUF),),
            )
        )

    ch_mask = (Y <= y_ch_top + 1e-12) & (Y >= y_ch_top - 15.0e-7)
    return Mesh2D(
        x=x,
        y=y,
        cell_region=cell_region,
        net_doping=Nd - Na,
        total_doping=Nd + Na,
        contacts=contacts,
        width=1.0,
        region_materials=reg_mats,
        Nd=Nd,
        Na=Na,
        bulk_traps=bulk_traps,
        auto_polarization=True,
        polarization_scale=polarization_scale,
        channel_2deg_mask=ch_mask,
    )


def _build_gan_buffer_traps(
    buffer_doping_kind: str,
    N_trap_buf: float,
    E_trap_buf_from_Ev: float,
    N_trap_fe: float,
    E_trap_fe_from_Ec: float,
    sigma_n_buf: float,
    sigma_p_buf: float,
) -> list[BulkTrap]:
    """Build literature GaN buffer deep-acceptor traps (C-doped, Fe-doped, or composite C/Fe).

    - C-doped buffer: C_N deep acceptor at E_v + 0.90 eV (Lyons et al., Appl. Phys. Lett. 2010).
    - Fe-doped buffer: Fe_Ga deep acceptor at E_c - 0.60 eV (Silvestri et al., IEEE TED 2013).
    """
    kind = str(buffer_doping_kind).lower().replace("-", "_").strip()
    traps: list[BulkTrap] = []
    reg = (int(RegionType.GAN_BUF),)
    if kind in ("c", "carbon", "c_fe", "cfe", "dual") and N_trap_buf > 0.0:
        traps.append(
            BulkTrap(
                name="buffer_C_acceptor",
                kind="acceptor",
                conc=float(N_trap_buf),
                energy_eV=float(E_trap_buf_from_Ev),
                ref="Ev",
                sigma_n=float(sigma_n_buf),
                sigma_p=float(sigma_p_buf),
                region_ids=reg,
            )
        )
    if kind in ("fe", "iron", "c_fe", "cfe", "dual"):
        n_fe = float(N_trap_fe) if N_trap_fe > 0.0 else float(N_trap_buf)
        if n_fe > 0.0:
            traps.append(
                BulkTrap(
                    name="buffer_Fe_acceptor",
                    kind="acceptor",
                    conc=n_fe,
                    energy_eV=float(E_trap_fe_from_Ec),
                    ref="Ec",
                    sigma_n=float(sigma_n_buf),
                    sigma_p=float(sigma_p_buf),
                    region_ids=reg,
                )
            )
    return traps


def build_gan_hemt_dmode_2d(
    L_g_um: float = 1.0,
    L_sg_um: float = 0.8,
    L_gd_um: float = 2.0,
    L_ohmic_um: float = 0.3,
    al_fraction: float = 0.25,
    t_bar_nm: float = 22.0,
    t_aln_nm: float = 0.0,
    t_cap_nm: float = 0.0,
    H_ch_nm: float = 150.0,
    H_buf_nm: float = 800.0,
    Nd_ch: float = 1.0e15,
    Nd_sd: float = 1.0e19,
    ohmic_depth_nm: float = 40.0,
    N_trap_buf: float = 1.0e17,
    E_trap_buf_from_Ev: float = 0.9,
    buffer_doping_kind: str = "C",
    N_trap_fe: float = 0.0,
    E_trap_fe_from_Ec: float = 0.60,
    sigma_n_buf: float = 1.0e-15,
    sigma_p_buf: float = 1.0e-15,
    gate_workfunction_eV: float = 5.15,
    gate_barrier_eV: float | None = None,
    polarization_scale: float = 1.0,
    surface_donor_conc: float = 5.0e13,
    surface_donor_energy_eV: float = 1.4,
    mu_2deg: float = 1500.0,
    T: float = 300.0,
    bowing_eg: float = 0.7,
    width_cm: float = 1.0,
    nx_ohmic: int = 5,
    nx_sg: int = 10,
    nx_g: int = 16,
    nx_gd: int = 14,
    ny_buf: int = 10,
    ny_ch: int = 24,
    ny_bar: int = 10,
) -> Mesh2D:
    """Build a 2D depletion-mode Al_xGa_{1-x}N/GaN HEMT mesh.

    Stack (bottom -> top along +y):
      - GaN buffer (optional C/Fe deep acceptor trap)
      - UID GaN channel (2DEG forms right below upper interface)
      - Optional AlN exclusion spacer
      - Strained Al_xGa_{1-x}N barrier
      - Optional GaN cap

    Lateral geometry (left -> right along +x):
      [0, L_ohmic]: n+ source ohmic region penetrating into GaN channel
      [L_ohmic, x_g0]: source-gate access region (surface donor traps on top surface)
      [x_g0, x_g1]: Schottky gate contact on top surface
      [x_g1, x_d0]: gate-drain access region (surface donor traps on top surface)
      [x_d0, L_tot]: n+ drain ohmic region penetrating into GaN channel
    """
    L_oh = L_ohmic_um * 1e-4
    L_sg = L_sg_um * 1e-4
    L_g = L_g_um * 1e-4
    L_gd = L_gd_um * 1e-4

    x_s1 = L_oh
    x_g0 = x_s1 + L_sg
    x_g1 = x_g0 + L_g
    x_d0 = x_g1 + L_gd
    L_tot = x_d0 + L_oh

    x_segs = [
        np.linspace(0.0, x_s1, nx_ohmic),
        x_g0 - graded_1d(0.0, L_sg, nx_sg, bias=1.5)[::-1],
        graded_1d(x_g0, x_g0 + 0.5 * L_g, nx_g // 2 + 1, bias=1.4),
        x_g1 - graded_1d(0.0, 0.5 * L_g, nx_g // 2 + 1, bias=1.4)[::-1],
        graded_1d(x_g1, x_d0, nx_gd, bias=1.5),
        np.linspace(x_d0, L_tot, nx_ohmic),
    ]
    x = merge_grid_segments(x_segs)

    H_buf = H_buf_nm * 1e-7
    H_ch = H_ch_nm * 1e-7
    t_aln = t_aln_nm * 1e-7
    t_bar = t_bar_nm * 1e-7
    t_cap = t_cap_nm * 1e-7

    y_ch_bot = H_buf
    y_ch_top = y_ch_bot + H_ch
    y_aln_top = y_ch_top + t_aln
    y_bar_top = y_aln_top + t_bar
    y_top = y_bar_top + t_cap

    y_segs = [
        y_ch_bot - graded_1d(0.0, H_buf, ny_buf, bias=2.0)[::-1],
        y_ch_top - graded_1d(0.0, H_ch, ny_ch, bias=4.0)[::-1],
    ]
    if t_aln > 0.0:
        y_segs.append(np.linspace(y_ch_top, y_aln_top, max(4, int(round(t_aln_nm / 0.3)) + 1)))
    y_segs.append(graded_1d(y_aln_top, y_bar_top, ny_bar, bias=1.4))
    if t_cap > 0.0:
        y_segs.append(np.linspace(y_bar_top, y_top, max(3, int(round(t_cap_nm / 0.4)) + 1)))
    y = merge_grid_segments(y_segs)

    nx, ny_n = x.size, y.size
    y_mid = 0.5 * (y[:-1] + y[1:])
    cell_region = np.full((ny_n - 1, nx - 1), RegionType.GAN, dtype=np.int32)
    cell_region[y_mid < y_ch_bot, :] = RegionType.GAN_BUF
    if t_aln > 0.0:
        cell_region[(y_mid >= y_ch_top) & (y_mid < y_aln_top), :] = RegionType.ALN
    cell_region[(y_mid >= y_aln_top) & (y_mid < y_bar_top), :] = RegionType.ALGAN
    if t_cap > 0.0:
        cell_region[y_mid >= y_bar_top, :] = RegionType.GAN_CAP

    gan = gan_material(T=T, mu_2deg=mu_2deg)
    algan = algan_material(al_fraction, T=T, strained_on="GaN", bowing_eg=bowing_eg, mu_2deg=mu_2deg)
    reg_mats: dict[int, Material] = {
        int(RegionType.GAN): gan,
        int(RegionType.GAN_BUF): gan,
        int(RegionType.ALGAN): algan,
    }
    if t_aln > 0.0:
        reg_mats[int(RegionType.ALN)] = aln_material(T=T, strained_on="GaN")
    if t_cap > 0.0:
        reg_mats[int(RegionType.GAN_CAP)] = gan

    X, Y = np.meshgrid(x, y)
    ohmic_y_min = y_ch_top - ohmic_depth_nm * 1e-7
    in_src = (X <= x_s1 + 1e-12) & (Y >= ohmic_y_min - 1e-12)
    in_drn = (X >= x_d0 - 1e-12) & (Y >= ohmic_y_min - 1e-12)
    Nd = np.where(in_src | in_drn, Nd_sd, np.where(Y <= y_ch_top + 1e-12, Nd_ch, 0.0))
    Na = np.zeros_like(Nd)

    def mask_to_indices(m: np.ndarray) -> np.ndarray:
        iys, ixs = np.where(m)
        return (iys * nx + ixs).astype(np.int64)

    # Ohmic source/drain on outer vertical edges of n+ contact plugs (direct low-R path to 2DEG)
    src_mask = (X == x[0]) & (Y >= ohmic_y_min - 1e-12) & (Y <= y_ch_top + 1e-12)
    drn_mask = (X == x[-1]) & (Y >= ohmic_y_min - 1e-12) & (Y <= y_ch_top + 1e-12)
    gate_mask = (Y == y[-1]) & (X >= x_g0 - 1e-12) & (X <= x_g1 + 1e-12)
    sub_mask = Y == y[0]

    contacts = {
        "source": Contact(name="source", kind="ohmic", node_indices=mask_to_indices(src_mask)),
        "drain": Contact(name="drain", kind="ohmic", node_indices=mask_to_indices(drn_mask)),
        "gate": Contact(
            name="gate",
            kind="schottky",
            node_indices=mask_to_indices(gate_mask),
            workfunction_eV=None if gate_barrier_eV is not None else gate_workfunction_eV,
            barrier_height_eV=gate_barrier_eV,
            schottky_blocking=True,
        ),
        "substrate": Contact(name="substrate", kind="ohmic", node_indices=mask_to_indices(sub_mask)),
    }

    # Ungated access-region top surface: negative top polarization bound charge + Ibbetson surface donor traps
    surface_traps: list[SurfaceTrap] = []
    sheet_charges: list[SheetCharge] = []
    if surface_donor_conc > 0.0:
        from simtcad.constants import Q_E

        top_mat = gan if t_cap > 0.0 else algan
        # Top bound polarization charge: sigma_top = P_top - P_air = P_top < 0
        sigma_top_cm2 = polarization_scale * top_mat.P_total / Q_E
        for seg_name, cond in [
            ("sg_access", (x > x_s1 + 1e-12) & (x < x_g0 - 1e-12)),
            ("gd_access", (x > x_g1 + 1e-12) & (x < x_d0 - 1e-12)),
        ]:
            ixs = np.where(cond)[0]
            if ixs.size > 0:
                nodes = ((ny_n - 1) * nx + ixs).astype(np.int64)
                lens = _horizontal_edge_lengths(x, ixs)
                sheet_charges.append(
                    SheetCharge(
                        name=f"pol_top_{seg_name}",
                        sigma_cm2=sigma_top_cm2,
                        node_indices=nodes,
                        edge_lengths_cm=lens,
                    )
                )
                surface_traps.append(
                    SurfaceTrap(
                        name=f"surface_donor_{seg_name}",
                        kind="donor",
                        conc_cm2=surface_donor_conc,
                        energy_eV=surface_donor_energy_eV,
                        node_indices=nodes,
                        edge_lengths_cm=lens,
                        ref="Ec",
                    )
                )

    bulk_traps = _build_gan_buffer_traps(
        buffer_doping_kind=buffer_doping_kind,
        N_trap_buf=N_trap_buf,
        E_trap_buf_from_Ev=E_trap_buf_from_Ev,
        N_trap_fe=N_trap_fe,
        E_trap_fe_from_Ec=E_trap_fe_from_Ec,
        sigma_n_buf=sigma_n_buf,
        sigma_p_buf=sigma_p_buf,
    )

    ch_mask = (Y <= y_ch_top + 1e-12) & (Y >= y_ch_top - 15.0e-7) & (X > x_s1) & (X < x_d0)
    return Mesh2D(
        x=x,
        y=y,
        cell_region=cell_region,
        net_doping=Nd - Na,
        total_doping=Nd + Na,
        contacts=contacts,
        width=width_cm,
        region_materials=reg_mats,
        Nd=Nd,
        Na=Na,
        sheet_charges=sheet_charges,
        bulk_traps=bulk_traps,
        surface_traps=surface_traps,
        auto_polarization=True,
        polarization_scale=polarization_scale,
        channel_2deg_mask=ch_mask,
    )


def build_gan_hemt_pgate_2d(
    L_g_um: float = 1.2,
    L_sg_um: float = 1.0,
    L_gd_um: float = 2.0,
    L_ohmic_um: float = 0.3,
    al_fraction: float = 0.20,
    t_bar_nm: float = 15.0,
    t_pgan_nm: float = 80.0,
    Na_pgan: float = 1.5e19,
    E_A_mg: float = 0.17,
    H_ch_nm: float = 150.0,
    H_buf_nm: float = 800.0,
    Nd_ch: float = 1.0e15,
    Nd_sd: float = 1.0e19,
    ohmic_depth_nm: float = 40.0,
    N_trap_buf: float = 1.0e17,
    E_trap_buf_from_Ev: float = 0.9,
    buffer_doping_kind: str = "C",
    N_trap_fe: float = 0.0,
    E_trap_fe_from_Ec: float = 0.60,
    sigma_n_buf: float = 1.0e-15,
    sigma_p_buf: float = 1.0e-15,
    gate_kind: str = "ohmic",
    gate_workfunction_eV: float = 5.15,
    schottky_gate_model: str = "thermionic_tunneling",
    fermi_pinning_S: float = 1.0,
    cnl_from_ev_eV: float | None = None,
    mg_activation_fraction: float = 1.0,
    mg_profile: str = "uniform",
    mg_depth_points_nm: tuple[float, ...] | list[float] | None = None,
    mg_conc_points_cm3: tuple[float, ...] | list[float] | None = None,
    mg_outdiffusion_decay_nm: float = 0.0,
    polarization_scale: float = 1.0,
    surface_donor_conc: float = 5.0e13,
    surface_donor_energy_eV: float = 1.2,
    mu_2deg: float = 1500.0,
    T: float = 300.0,
    bowing_eg: float = 0.7,
    width_cm: float = 1.0,
    nx_ohmic: int = 5,
    nx_sg: int = 10,
    nx_g: int = 16,
    nx_gd: int = 14,
    ny_buf: int = 10,
    ny_ch: int = 24,
    ny_bar: int = 10,
    ny_pgan: int = 10,
) -> Mesh2D:
    """Build a 2D enhancement-mode p-GaN gate Al_xGa_{1-x}N/GaN HEMT mesh.

    Above y = y_bar_top:
      - Gate region x in [x_g0, x_g1]: p-GaN gate mesa (Mg doped, E_A = 0.17 eV incomplete ionization)
      - Access regions outside gate: SiN passivation dielectric (eps_r = 7.5)
    """
    L_oh = L_ohmic_um * 1e-4
    L_sg = L_sg_um * 1e-4
    L_g = L_g_um * 1e-4
    L_gd = L_gd_um * 1e-4

    x_s1 = L_oh
    x_g0 = x_s1 + L_sg
    x_g1 = x_g0 + L_g
    x_d0 = x_g1 + L_gd
    L_tot = x_d0 + L_oh

    x_segs = [
        np.linspace(0.0, x_s1, nx_ohmic),
        x_g0 - graded_1d(0.0, L_sg, nx_sg, bias=1.5)[::-1],
        graded_1d(x_g0, x_g0 + 0.5 * L_g, nx_g // 2 + 1, bias=1.4),
        x_g1 - graded_1d(0.0, 0.5 * L_g, nx_g // 2 + 1, bias=1.4)[::-1],
        graded_1d(x_g1, x_d0, nx_gd, bias=1.5),
        np.linspace(x_d0, L_tot, nx_ohmic),
    ]
    x = merge_grid_segments(x_segs)

    H_buf = H_buf_nm * 1e-7
    H_ch = H_ch_nm * 1e-7
    t_bar = t_bar_nm * 1e-7
    t_pgan = t_pgan_nm * 1e-7

    y_ch_bot = H_buf
    y_ch_top = y_ch_bot + H_ch
    y_bar_top = y_ch_top + t_bar
    y_top = y_bar_top + t_pgan

    y_segs = [
        y_ch_bot - graded_1d(0.0, H_buf, ny_buf, bias=2.0)[::-1],
        y_ch_top - graded_1d(0.0, H_ch, ny_ch, bias=4.0)[::-1],
        graded_1d(y_ch_top, y_bar_top, ny_bar, bias=1.4),
        graded_1d(y_bar_top, y_bar_top + 0.5 * t_pgan, max(4, ny_pgan // 2 + 1), bias=1.6),
        y_top - graded_1d(0.0, 0.5 * t_pgan, max(4, ny_pgan // 2 + 1), bias=2.2)[::-1],
    ]
    y = merge_grid_segments(y_segs)

    nx, ny_n = x.size, y.size
    x_mid = 0.5 * (x[:-1] + x[1:])
    y_mid = 0.5 * (y[:-1] + y[1:])
    Xm, Ym = np.meshgrid(x_mid, y_mid)

    cell_region = np.full((ny_n - 1, nx - 1), RegionType.GAN, dtype=np.int32)
    cell_region[Ym < y_ch_bot] = RegionType.GAN_BUF
    cell_region[(Ym >= y_ch_top) & (Ym < y_bar_top)] = RegionType.ALGAN
    cell_region[Ym >= y_bar_top] = RegionType.SIN
    cell_region[(Ym >= y_bar_top) & (Xm >= x_g0) & (Xm <= x_g1)] = RegionType.PGAN

    gan = gan_material(T=T, mu_2deg=mu_2deg, E_A=E_A_mg)
    pgan = gan_material(T=T, mu_2deg=mu_2deg, E_A=E_A_mg)
    algan = algan_material(al_fraction, T=T, strained_on="GaN", bowing_eg=bowing_eg, mu_2deg=mu_2deg)
    sin = sin_material(T=T)
    reg_mats: dict[int, Material] = {
        int(RegionType.GAN): gan,
        int(RegionType.GAN_BUF): gan,
        int(RegionType.ALGAN): algan,
        int(RegionType.PGAN): pgan,
        int(RegionType.SIN): sin,
    }

    X, Y = np.meshgrid(x, y)
    ohmic_y_min = y_ch_top - ohmic_depth_nm * 1e-7
    in_src = (X <= x_s1 + 1e-12) & (Y >= ohmic_y_min - 1e-12) & (Y <= y_bar_top + 1e-12)
    in_drn = (X >= x_d0 - 1e-12) & (Y >= ohmic_y_min - 1e-12) & (Y <= y_bar_top + 1e-12)
    in_pgan = (Y > y_bar_top + 1e-12) & (X >= x_g0 - 1e-12) & (X <= x_g1 + 1e-12)

    Nd = np.where(in_src | in_drn, Nd_sd, np.where(Y <= y_ch_top + 1e-12, Nd_ch, 0.0))
    under_gate = (X >= x_g0 - 1e-12) & (X <= x_g1 + 1e-12)
    depth_nm = (y_top - Y) * 1.0e7  # depth downward from p-GaN top surface [nm]
    act = float(np.clip(mg_activation_fraction, 0.0, 1.0))
    prof_kind = str(mg_profile).lower().strip()
    if prof_kind == "table" and mg_depth_points_nm is not None and mg_conc_points_cm3 is not None:
        dp = np.asarray(mg_depth_points_nm, dtype=np.float64)
        cp = np.maximum(np.asarray(mg_conc_points_cm3, dtype=np.float64), 1.0e10)
        order = np.argsort(dp)
        dp, cp = dp[order], cp[order]
        # Log-linear interpolation of measured SIMS Mg profile (including out-diffusion below y_bar_top)
        log_na = np.interp(depth_nm, dp, np.log10(cp), left=np.log10(cp[0]), right=-30.0)
        na_prof = np.where(depth_nm <= dp[-1] + 1.0e-9, 10.0 ** log_na, 0.0)
        Na = np.where(under_gate & (Y <= y_top + 1e-12), act * na_prof, 0.0)
    elif prof_kind == "exponential_tail" and mg_outdiffusion_decay_nm > 0.0:
        below_bar = np.maximum((y_bar_top - Y) * 1.0e7, 0.0)
        tail = Na_pgan * np.exp(-below_bar / float(mg_outdiffusion_decay_nm))
        tail = np.where(tail >= 1.0e14, tail, 0.0)
        Na = np.where(in_pgan, act * Na_pgan, np.where(under_gate & (Y <= y_bar_top + 1e-12), act * tail, 0.0))
    else:
        Na = np.where(in_pgan, act * Na_pgan, 0.0)

    def mask_to_indices(m: np.ndarray) -> np.ndarray:
        iys, ixs = np.where(m)
        return (iys * nx + ixs).astype(np.int64)

    src_mask = (X == x[0]) & (Y >= ohmic_y_min - 1e-12) & (Y <= y_ch_top + 1e-12)
    drn_mask = (X == x[-1]) & (Y >= ohmic_y_min - 1e-12) & (Y <= y_ch_top + 1e-12)
    gate_mask = (Y == y[-1]) & (X >= x_g0 - 1e-12) & (X <= x_g1 + 1e-12)
    sub_mask = Y == y[0]

    contacts = {
        "source": Contact(name="source", kind="ohmic", node_indices=mask_to_indices(src_mask)),
        "drain": Contact(name="drain", kind="ohmic", node_indices=mask_to_indices(drn_mask)),
        "gate": Contact(
            name="gate",
            kind=gate_kind,
            node_indices=mask_to_indices(gate_mask),
            workfunction_eV=gate_workfunction_eV if gate_kind == "schottky" else None,
            schottky_blocking=(schottky_gate_model == "blocking") if gate_kind == "schottky" else True,
            schottky_model=schottky_gate_model if gate_kind == "schottky" else "blocking",
            fermi_pinning_S=fermi_pinning_S,
            cnl_from_ev_eV=cnl_from_ev_eV,
        ),
        "substrate": Contact(name="substrate", kind="ohmic", node_indices=mask_to_indices(sub_mask)),
    }

    # Access regions at y = y_bar_top (SiN / AlGaN interface): surface donor traps compensate top polarization
    iy_bar_top = int(np.argmin(np.abs(y - y_bar_top)))
    surface_traps: list[SurfaceTrap] = []
    sheet_charges: list[SheetCharge] = []
    if surface_donor_conc > 0.0:
        from simtcad.constants import Q_E

        sigma_top_cm2 = polarization_scale * algan.P_total / Q_E
        for seg_name, cond in [
            ("sg_access", (x > x_s1 + 1e-12) & (x < x_g0 - 1e-12)),
            ("gd_access", (x > x_g1 + 1e-12) & (x < x_d0 - 1e-12)),
        ]:
            ixs = np.where(cond)[0]
            if ixs.size > 0:
                nodes = (iy_bar_top * nx + ixs).astype(np.int64)
                lens = _horizontal_edge_lengths(x, ixs)
                sheet_charges.append(
                    SheetCharge(
                        name=f"pol_sin_algan_{seg_name}",
                        sigma_cm2=sigma_top_cm2,
                        node_indices=nodes,
                        edge_lengths_cm=lens,
                    )
                )
                surface_traps.append(
                    SurfaceTrap(
                        name=f"surface_donor_{seg_name}",
                        kind="donor",
                        conc_cm2=surface_donor_conc,
                        energy_eV=surface_donor_energy_eV,
                        node_indices=nodes,
                        edge_lengths_cm=lens,
                        ref="Ec",
                    )
                )

    bulk_traps = _build_gan_buffer_traps(
        buffer_doping_kind=buffer_doping_kind,
        N_trap_buf=N_trap_buf,
        E_trap_buf_from_Ev=E_trap_buf_from_Ev,
        N_trap_fe=N_trap_fe,
        E_trap_fe_from_Ec=E_trap_fe_from_Ec,
        sigma_n_buf=sigma_n_buf,
        sigma_p_buf=sigma_p_buf,
    )

    ch_mask = (Y <= y_ch_top + 1e-12) & (Y >= y_ch_top - 15.0e-7) & (X > x_s1) & (X < x_d0)
    return Mesh2D(
        x=x,
        y=y,
        cell_region=cell_region,
        net_doping=Nd - Na,
        total_doping=Nd + Na,
        contacts=contacts,
        width=width_cm,
        region_materials=reg_mats,
        Nd=Nd,
        Na=Na,
        sheet_charges=sheet_charges,
        bulk_traps=bulk_traps,
        surface_traps=surface_traps,
        auto_polarization=True,
        polarization_scale=polarization_scale,
        channel_2deg_mask=ch_mask,
    )
