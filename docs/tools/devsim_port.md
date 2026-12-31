# Selective DEVSIM Capability Port to SimTCAD

SimTCAD selectively adapts four high-impact capabilities from [DEVSIM](https://github.com/devsim/devsim) (Copyright 2013–2026 DEVSIM LLC, Apache License 2.0), while skipping components that SimTCAD already provides or develops separately.

## 1. Selection Matrix (Ported vs. Skipped)

| DEVSIM Capability | Action | SimTCAD Module | Rationale |
|---|---|---|---|
| Gmsh `.msh` (v2/v4) 2D unstructured triangular mesh + Voronoi circumcenter duals (`GmshLoader`, `TriangleEdgeCouple`, `TriangleNodeVolume`) | **Ported** | `simtcad.geom.gmsh_mesh2d`, `simtcad.device.unstructured_solver2d` | Removes the tensor-product grid limitation for trenches, curved edges, and field-plate corner refinement. |
| Symbolic equation evaluation & automatic derivatives (`AutoEquation` / `MathEval`) | **Ported (SymPy)** | `simtcad.device.symbolic_model` | Enables user-defined recombination and space-charge/trap models (e.g., interface pinning, hot-electron trapping) without editing solver internals. |
| Extended-precision (`float128`) mode | **Ported (`mpmath` quad, 34 digits)** | `simtcad.device.extended_precision` | Eliminates `float64` catastrophic cancellation in wide-bandgap (4H-SiC / GaN) off-state leakage. |
| DEVSIM Python package as optional cross-check backend | **Ported (optional)** | `simtcad.device.devsim_backend` | Lazy-imported solver cross-check when `devsim` is installed (not literature validation). |
| Mixed-mode circuit element | **Skipped** | — | Developed in a separate SimTCAD mixed-mode workstream. |
| Small-signal AC / noise | **Skipped** | `simtcad.device.ac` | Already implemented in SimTCAD. |
| Material parameter database | **Skipped** | `simtcad.materials*` | SimTCAD already covers Si, SiO2, SiN, GaN, AlGaN, AlN, 4H-SiC, and SiGe. |
| Sparse direct/iterative linear solvers | **Skipped** | `simtcad.device.linsolve` | SimTCAD already supports SuperLU, UMFPACK, Pardiso, AMG, and cuDSS. |
| 3D unstructured tetrahedral mesh | **Deferred** | — | 2D triangular FVM addresses the immediate device bottlenecks first. |

## 2. Validated Results (Analytic & Structured-Mesh Benchmarks)

### 2.1 Gmsh 2D Unstructured Triangular Mesh & Voronoi FVM Solver

Voronoi circumcenter edge couples and node control volumes ($V_{t,e} = \frac{1}{4} w_{t,e} L_e$) are computed following DEVSIM's `TriangleEdgeCouple` and `TriangleNodeVolume` definitions. On DEVSIM's reference `gmsh_diode2d.msh` (501 nodes, 922 triangles), the summed Voronoi area matches the exact geometric triangle area to `0.00e+00` relative error.

- **Si PN Diode ($N_a=10^{17}$, $N_d=10^{16}\text{ cm}^{-3}$, $L=2\ \mu\text{m}$):**
  - Built-in potential $V_{bi}$: analytic `0.77384 V`, structured `0.77384 V`, Gmsh unstructured `0.77384 V`, jittered Delaunay `0.77384 V`.
  - Forward I-V ($0.1\text{–}0.6\text{ V}$): structured vs. Gmsh unstructured max relative difference `0.012%`; structured vs. 15%-jittered Delaunay max relative difference `3.20%` (`0.057%` at `0.6 V`).
- **Si MOS Capacitor ($t_{\text{ox}}=10\text{ nm}$, $N_a=10^{17}\text{ cm}^{-3}$, $V_g \in [-1.5, +1.5]\text{ V}$):**
  - Surface potential $\psi_s$ agrees between structured and Gmsh unstructured meshes to `6.11e-16 V`.

![Gmsh unstructured mesh validation](../figures/devsim_unstructured_validation.png)

### 2.2 SymPy Symbolic Model API & Quad-Precision Off-State Leakage

- **Symbolic SRH Equivalence:** Defining Shockley–Read–Hall recombination via `SymbolicNodeModel` with automatic `sympy.diff` Jacobians reproduces the built-in SRH solver on the 2D PN diode to `0.0` relative current difference (`2.7084462053 A/cm^2` at `0.6 V`).
- **4H-SiC Off-State Leakage (`float64` vs. Quad Precision `dps=34`):**
  - At $V = -1.0\text{ V}$ reverse bias ($n_i = 8.54\times 10^{-9}\text{ cm}^{-3}$, $V_{bi} = 2.925\text{ V}$), standard `float64` stalls at a catastrophic-cancellation noise floor of `+3.62e-14 A/cm^2` (wrong sign).
  - Quad precision (`dps=34`, IEEE binary128 equivalent) resolves the physical negative SRH generation current of `-6.84e-27 A/cm^2` — a **12.7-decade** noise-floor reduction — and tracks smoothly from `-6.76e-27` (`-0.5 V`) to `-3.42e-26 A/cm^2` (`-5.0 V`) below the analytic SRH upper bound.

![Extended precision and symbolic model validation](../figures/devsim_precision_and_symbolic.png)

## 3. Unvalidated / Non-Literature Outputs

Outputs that are not literature-validated are kept out of `docs/figures/` and stored under `results/unvalidated/devsim_port/`:
- Optional DEVSIM solver-to-solver diode I-V cross-check (0.06%–1.36% difference at 0.4–0.6 V; solver comparison only, not literature validation).
- GaN field-plate 2D electrostatic peak-field unstructured mesh study at $V_d = 300\text{ V}$ (kept unvalidated because the target literature device lacks published gate-recess depth and Si substrate modeling).

## 4. License & Attribution

All adapted algorithms follow the Apache License 2.0 terms of DEVSIM (`Copyright 2013–2026 DEVSIM LLC`). Full notices and per-file derivation records are maintained in `NOTICE` and `THIRD_PARTY.md`.
