# 05. TCAD Tool Feature Matrix

**English** | [한국어](05_feature_matrix_ko.md)

The comparison below lists only facts that can be **verified directly** from each tool's official documentation or repository; sources are listed at the end.


---

## 1. Comparison of open-source TCAD platforms

| Item | **SimTCAD** (v0.1 → goal) | **DEVSIM** [1] | **Sandia Charon** [2] | **ViennaPS / ViennaLS** [3] |
|---|---|---|---|---|
| **Licence** | **Apache-2.0** (open source) | **Apache-2.0** (open source) | Open source (Sandia/BSD-style, C++ + Trilinos) | **GPL-3.0** (open source, TU Wien; external process only) |
| **Main language** | Python, with an optional Rust kernel and C ABI | C++ core + Python API | C++ + Trilinos + MPI | C++ (headers/libraries) + Python bindings |
| **Workbench / sweeps** | `simtcad.flow` (TOML + `@param@`, DAG) | None (built directly as Python scripts) | None (XML/YAML + external scripts) | None (Python/C++ API calls) |
| **Structure editing / meshing** | `simtcad.geom` (2D FVM; planned: OCCT + Gmsh + web UI) | Built-in 1D/2D structured mesh + Gmsh/Genius import | Exodus II (external Cubit/Trelis meshes) | Sparse level-set (ViennaLS) topography mesh |
| **Process simulation** | `simtcad.fab` (1D Deal–Grove / implant / anneal + ViennaPS bridge) | Not provided (device only) | Not provided (device only) | **Specialised**: etch, deposition, plasma and level-set topography (2D/3D) |
| **Device transport physics** | 2D FVM Poisson + DD (SG, Newton), SRH/Auger, CT/Canali, Fermi–Dirac, tunnelling, impact ionisation, transient/AC, 3D | User-defined PDE-based FVM (DC, small-signal AC, transient, impedance field) | FEM/FVM DD, large-scale MPI parallelism, radiation (SEE) effects, Xyce circuit coupling | Not provided (process only) |
| **Visualisation** | `simtcad.viz` (SciencePlots IEEE 300 DPI; planned: Three.js/vtk.js) | External (Tecplot, VTK/ParaView, Matplotlib) | ParaView / VisIt (Exodus II) | VTK / ParaView output |
| **Native command decks** | **Supported** (`.otd`/`.ots` + TOML + `@param@`) | Python scripts only | Trilinos XML / YAML input | C++ / Python scripts |
| **AI design agent / MCP** | **Built in as a first-class layer** (`simtcad.ai` LLM adapter + GP-BO + MCP server) | Not provided | Not provided | Not provided |
| **Large-scale parallelism (MPI/GPU)** | Optional GPU linear solvers; MPI planned | Multithreading / direct solvers (UMFPACK/SuperLU/MKL) | **Large-scale MPI cluster support** (Trilinos) | OpenMP multithreading |

---

## 2. Strategic positioning of SimTCAD

1. **Relation to DEVSIM and ViennaPS**: complementary tools and validation partners rather than competitors. Cross-checking the SimTCAD device solver against DEVSIM is planned, and ViennaPS/ViennaLS (GPL-3.0) are connected through an external-process bridge with file exchange only, so that no GPL code is linked into SimTCAD (Apache-2.0) ([bridge](../tools/viennaps_bridge.md)).
2. **Differentiation**: SimTCAD keeps the intuitive usability of workbench-style, block-structured command decks (`.otd`/`.ots`) and aims to run existing TCAD decks with minimal changes, while building in a fully open Apache-2.0 licence, provider-agnostic LLM/MCP agents, ML surrogates and a browser-based GUI modeler from the start.

---

## 3. References

1. DEVSIM TCAD Device Simulator (GitHub & JOSS DOI: 10.21105/joss.03898): <https://github.com/devsim/devsim>, <https://devsim.org>
2. Sandia National Laboratories Charon TCAD: <https://charon.sandia.gov/>, <https://github.com/tcadsoftware/charon>
3. TU Wien ViennaPS & ViennaLS (GitHub): <https://github.com/ViennaTools/ViennaPS>, <https://github.com/ViennaTools/ViennaLS>
