# SimTCAD 3D Device Solver (DeviceSolver3D)

**English** | [한국어](solver3d_ko.md)


## 1. Overview

`simtcad.geom.mesh3d` and `simtcad.device.solver3d` form SimTCAD's three-dimensional coupled Poisson–drift-diffusion device solver based on the box-integration finite-volume method (FVM). It was implemented independently (clean room) from semiconductor device physics textbooks and original papers, without reference to commercial TCAD code or manuals, and reuses the existing 2D material-physics module (`simtcad.device.physics`) and linear-solver layer (`simtcad.device.linsolve`).

---

## 2. Governing equations (3D drift-diffusion)

Under static (DC) isothermal conditions ($T = 300\,\mathrm{K}$), the governing equations on the three-dimensional domain $\Omega = \Omega_{\mathrm{Si}} \cup \Omega_{\mathrm{Ox}} \subset \mathbb{R}^3$ are [Selberherr 1984]:

1. **Poisson equation** ($\Omega_{\mathrm{Si}} \cup \Omega_{\mathrm{Ox}}$):
```math
-\nabla \cdot (\varepsilon \nabla \psi) = q (p - n + N_D^+ - N_A^-) \quad (\rho = 0 \text{ in the oxide})
```
2. **Electron and hole continuity equations** ($\Omega_{\mathrm{Si}}$):
```math
\nabla \cdot \mathbf{J}_n = q R(n, p), \qquad \nabla \cdot \mathbf{J}_p = -q R(n, p)
```
3. **Drift-diffusion current densities**:
```math
\mathbf{J}_n = q \mu_n (-n \nabla \psi + V_T \nabla n), \qquad \mathbf{J}_p = q \mu_p (-p \nabla \psi - V_T \nabla p), \qquad V_T = \frac{k_B T}{q}
```

The material models are shared with `simtcad.device.physics`:

- Low-field doping-dependent mobility: **Caughey–Thomas** model [Caughey & Thomas 1967]
- High-field velocity-saturation mobility: **Canali** model [Canali et al. 1975]
- Recombination: **Shockley–Read–Hall (SRH)** and **Auger** recombination [Selberherr 1984]

---

## 3. 3D tensor-product Voronoi box discretisation and Scharfetter–Gummel fluxes

### 3.1 Tensor-product hexahedral mesh and control volumes

On the orthogonal tensor-product grid $(x_0, \dots, x_{n_x-1}) \times (y_0, \dots, y_{n_y-1}) \times (z_0, \dots, z_{n_z-1})$, the Voronoi dual control volume $\Omega_k$ of each node $k = (i_z n_y + i_y) n_x + i_x$ is the sum of $1/8$ of the volume of up to eight adjacent hexahedral cells $(c_z, c_y, c_x)$:

```math
|\Omega_k^{\mathrm{Si}}| = \sum_{c \in \mathcal{C}_{\mathrm{Si}}(k)} \frac{1}{8} \Delta x_c \Delta y_c \Delta z_c
```

### 3.2 Edge areas along the three axes ($x, y, z$) and Scharfetter–Gummel fluxes

Let $d_e$ be the length of the directed edge $e=(u,v)$ connecting neighbouring nodes $u$ and $v$, and let $A_e = \sum_{c \in \mathcal{C}(e)} \frac{1}{4} A_{\perp, c}$ be the perpendicular Voronoi cross-sectional area contributed by up to four cells sharing the edge. Then:

- **Poisson flux**:
```math
F_{\psi, uv} = \frac{\sum_{c \in \mathcal{C}(e)} \frac{1}{4} \varepsilon_c A_{\perp, c}}{d_e} (\psi_u - \psi_v)
```
Because the permittivity $\varepsilon_c$ is summed with cell weights at the silicon/oxide interface, continuity of the normal electric flux density ($\varepsilon \mathbf{E} \cdot \mathbf{n}$) is preserved exactly without a separate interface condition.

- **3D Scharfetter–Gummel current fluxes** [Scharfetter & Gummel 1969]:
```math
\Delta_{uv} = \frac{\psi_v - \psi_u}{V_T}, \qquad B(x) = \frac{x}{e^x - 1}
```
```math
I_{n, uv} = \frac{A_e^{\mathrm{Si}} q D_{n, e}}{d_e} \left[ B(\Delta_{uv}) n_v - B(-\Delta_{uv}) n_u \right]
```
```math
I_{p, uv} = \frac{A_e^{\mathrm{Si}} q D_{p, e}}{d_e} \left[ B(\Delta_{uv}) p_u - B(-\Delta_{uv}) p_v \right]
```
Unlike the 2D solver, $A_e^{\mathrm{Si}}$ is a real cross-sectional area ($\mathrm{cm}^2$), so $I_{n,uv}$ and $I_{p,uv}$ are directly in amperes ($\mathrm{A}$).

---

## 4. Coupled Newton–Raphson, scaling and linear solvers

The exact sparse analytic Jacobian $J = \partial \mathbf{F}/\partial \mathbf{x}$ is assembled for the unknown vector $\mathbf{x} = (\psi / V_T,\; n / N_{\mathrm{scale}},\; p / N_{\mathrm{scale}})^T$. To keep the residual and the Jacobian condition number $O(1)$ independently of the three-dimensional domain size ($W$), the following non-dimensional scaling is applied:

```math
s_{\mathrm{pois}} = \frac{1}{q N_{\mathrm{scale}} \Omega_{\mathrm{ref}}}, \qquad s_{\mathrm{cont}} = \frac{1}{q D_{\mathrm{ref}} N_{\mathrm{scale}} L_{\mathrm{ref}}}, \qquad L_{\mathrm{ref}} = \mathrm{median}\!\left(\frac{A_e^{\mathrm{Si}}}{d_e}\right)
```

**Bank–Rose logarithmic damping** [Bank & Rose 1981] is applied to large potential updates ($|\Delta \psi|/V_T > 6$), and if a bias step does not converge, continuation is performed by recursive midpoint subdivision (adaptive step halving).

With `linear_solver="auto"`, linear solvers are tried in the following order:

1. **Intel MKL PARDISO** (if `pypardiso` is installed)
2. **SciPy SuperLU** (`scipy.sparse.linalg.spsolve`, default fallback)
3. **Iterative solver options**: `gmres_ilu` (row scaling + GMRES preconditioned with `spilu`), `bicgstab_ilu`, `umfpack` — used to avoid the $O(N^2)$ fill-in memory of direct methods on large 3D meshes.

---

## 5. Deck syntax (`dim 3`)

Declare `dim 3` at the top of the structure deck (`.ots`) and specify 6-tuples `box=(x0, y0, z0, x1, y1, z1)` together with `nz_active` / `refine` (see `decks/mosfet_3d.ots` and `decks/mosfet_3d.otd`):

```text
dim 3
region "substrate" material="Silicon" L_gate_um=1.0 L_sd_um=0.5 box=(0.0, 0.0, 0.0, 2.0, 0.8, 1.0)
region "gate_oxide" material="SiO2" thickness_nm=15.0
refine "channel_surface" y=(0.72, 0.80) spacing=0.015
build_mesh nx_sd=6 nx_ch=12 ny_si_surf=10 ny_si_bulk=5 ny_ox=3 nz_active=4
```

CLI:

```bash
uv run simtcad run decks/mosfet_3d.otd -o results/
```

---

## 6. Validation results (`results/3d_validation/`)

Results of `scripts/run_3d_validation.py` (CPU, SciPy SuperLU and GMRES+ILU):

| Validation case | 3D nodes / DOF | Linear solver | Metric | Runtime |
|---|---:|---|---|---:|
| (c-1) Narrow MOSFET — planar isolation (NWE) | 2,717 / 7,315 | SuperLU | $W: 2.0 \to 0.2\,\mu\mathrm{m}$, $V_{\mathrm{th}}: 0.6028 \to 0.6929\,\mathrm{V}$ (**$\Delta V_{\mathrm{th}} = +90.1\,\mathrm{mV}$**, proportional to $+1/W$) | ~20 s / sweep |
| (c-2) Narrow MOSFET — recessed STI (INWE) | 2,717 / 7,315 | SuperLU | $W: 2.0 \to 0.2\,\mu\mathrm{m}$, $V_{\mathrm{th}}: 0.5733 \to 0.4639\,\mathrm{V}$ (**$\Delta V_{\mathrm{th}} = -109.4\,\mathrm{mV}$**, corner field crowding) | ~20 s / sweep |

The 3D-vs-2D extrusion consistency checks are internal comparisons without a published reference and are not reported here.

### Physical interpretation of the narrow-width effect

- **Planar isolation (normal NWE)**: the lateral depletion layer extends into the p-substrate outside the gate edges, producing additional depletion charge $\Delta Q_d$; as $W$ decreases, the threshold voltage rises with $\Delta V_{\mathrm{th}} \propto +1/W$ [Kroell & Ackermann 1976; Taur & Ning 2021].
- **Recessed STI + gate overhang (inverse NWE, INWE)**: the gate wraps around the recessed oxide corner, so the vertical and horizontal fields overlap near the corner (corner field crowding) and inversion occurs earlier; as $W$ decreases, $V_{\mathrm{th}}$ falls [Akers et al. 1981; Bryant et al. 1994].

Generated 300-DPI figures (written when the validation script is run; `results/` is not part of the repository):


![Narrow-width effect](../figures/solver3d/fig3_narrow_width_vth.png)

---

## 7. Current limitations and future work

1. **Tensor-product orthogonal mesh restriction**: curved or sloped sidewalls (for example tapered FinFETs, cylindrical GAA nanowires) are staircased; unstructured tetrahedral/Delaunay 3D FVM is a future extension.
2. **Direct-solver memory scaling**: for 3D sparse LU factorisation (SuperLU), fill-in causes memory and time to grow rapidly above $N > 15{,}000$ nodes. For large 3D meshes, `pypardiso` (parallel PARDISO) or `gmres_ilu` / AMG preconditioners are recommended.
3. **Advanced physics not yet included (3D)**: the 3D solver currently supports only steady-state isothermal drift-diffusion; quantum confinement (density gradient), tunnelling, impact ionisation, self-heating (lattice heat conduction) and transient analysis will be integrated into 3D after the respective feature branches are merged.
4. **Optional Plotly 3D isosurfaces**: if `plotly` is not installed, `export_3d_isosurface_html` safely returns `None` and only the precise 2D cross-section slice PNGs are generated (enable with `uv pip install -e ".[report]"`).

---

## 8. References

- D. L. Scharfetter and H. K. Gummel, "Large-signal analysis of a silicon Read diode oscillator," *IEEE Trans. Electron Devices*, vol. 16, no. 1, pp. 64–77, Jan. 1969.
- R. E. Bank and D. J. Rose, "Global approximate Newton methods," *Numerische Mathematik*, vol. 37, pp. 279–295, 1981.
- S. Selberherr, *Analysis and Simulation of Semiconductor Devices*, Springer-Verlag, Wien, 1984.
- D. M. Caughey and R. E. Thomas, "Carrier mobilities in silicon empirically related to doping and field," *Proc. IEEE*, vol. 55, no. 12, pp. 2192–2193, Dec. 1967.
- C. Canali, G. Majni, R. Minder, and G. Ottaviani, "Electron and hole drift velocity measurements in silicon and their empirical relation to electric field and temperature," *IEEE Trans. Electron Devices*, vol. 22, no. 11, pp. 1045–1047, Nov. 1975.
- K. E. Kroell and G. K. Ackermann, "Threshold voltage of narrow channel field effect transistors," *Solid-State Electronics*, vol. 19, no. 1, pp. 77–81, Jan. 1976.
- L. A. Akers, M. M. E. Beguwala, and F. Z. Custode, "A model of a narrow-width MOSFET including tapered oxide and doping encroachment," *IEEE Trans. Electron Devices*, vol. 28, no. 12, pp. 1490–1495, Dec. 1981.
- A. Bryant, W. Haensch, and T. Mii, "Characteristics of CMOS device isolation for the ULSI age," *IEDM Tech. Dig.*, pp. 671–674, 1994.
- Y. Taur and T. H. Ning, *Fundamentals of Modern VLSI Devices*, 3rd ed., Cambridge University Press, 2021.
