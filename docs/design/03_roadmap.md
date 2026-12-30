# 03. 3–5 Year Development Roadmap

**English** | [한국어](03_roadmap_ko.md)

Starting from the MVP (v0.1), SimTCAD evolves over 3–5 years into an **AI-native open-source TCAD** that covers the core capabilities of commercial TCAD suites.


---

## Phase 1 (Year 0–1): 2D core physics, workflow and AI foundation (MVP v0.1 → v0.5)

- **[Done in v0.1]** 2D FVM Poisson + drift-diffusion (Scharfetter–Gummel, Newton), SRH/Auger, Caughey–Thomas/Canali mobility.
- **[Done in v0.1]** TOML sweep workbench (`simtcad.flow`), native command-deck parser (`.otd`/`.ots`, `@param@`), MCP server, AI design agent (`LLMAdapter` + GP-BO + physics verification).
- **[v0.2–v0.5]**
  - Small-signal AC analysis ($Y/C$ matrices, C–V curves) and transient analysis (BDF1/TR-BDF2)
  - 2D unstructured triangular meshes (Delaunay/Voronoi, Gmsh integration) for non-planar structures (trench, LDMOS, Fin cross-sections)
  - Impact ionisation (Chynoweth / Okuto–Crowell) and band-to-band tunnelling (Kane/Hurkx) for breakdown voltage (BV) and TFET analysis
  - **Deck converter for existing TCAD deck formats**: a CLI migration tool that semi-automatically converts the structure, bias and physics blocks of existing commercial TCAD input decks into SimTCAD `.otd`/`.ots`

## Phase 2 (Year 1–2): high-performance core, process integration, web GUI modeler (v0.6 → v1.0)

- **High-performance geometry, mesh and assembly kernel**: OpenCASCADE (geometry) + Gmsh/TetGen/CGAL (adaptive meshing) + sparse linear solvers, targeting large speed-ups over Python. (A Rust kernel with a C ABI is already part of the codebase.)
- **Process–device coupling (`simtcad.fab` ↔ `simtcad.device`)**: link the level-set topography processes of TU Wien **ViennaPS / ViennaLS** and 2D thermal process solvers, and pass the resulting process mesh directly to the device solver.
- **Web GUI modeler v1.0**: **TypeScript + Three.js / vtk.js** front end with a browser-based backend, optimised for touch and tablet browsers.
- **AI design agent v1.0**: multi-objective Bayesian optimisation (Pareto front: $I_{\text{on}}$ vs $I_{\text{off}}$ vs $BV$), LLM-assisted automatic mesh refinement and recovery from convergence failures (automatic bias-step reduction and initial-guess interpolation).

## Phase 3 (Year 2–3): 3D devices, quantum corrections, energy transport and neural operators (v1.5 → v2.0)

- **3D FVM + MPI/GPU parallel solvers**: PETSc/Trilinos (MPI) and CUDA/cuDSS acceleration for 3D nanoscale devices such as FinFETs and GAA (gate-all-around) nanosheets.
- **Quantum and higher-order transport models**: density-gradient quantum correction, self-consistent 1D/2D Schrödinger–Poisson, hydrodynamic (energy-balance) transport and coupled electro-thermal lattice heating.
- **Mixed-mode circuits (TCAD + SPICE)**: couple device PDEs with external R/L/C/voltage-source circuits in a single Jacobian (inverter transient response, ESD/latch-up).
- **ML surrogates (FNO / DeepONet)**: physics-informed neural operators that predict 2D/3D electrostatic-potential and carrier-density fields within milliseconds, with an active-learning pipeline.

## Phase 4 (Year 3–5): wide band gap (SiC/GaN), compact-model extraction, community ecosystem (v2.5 → v3.0)

- **SiC / GaN / III-V heterojunctions**: anisotropic mobility, incomplete ionisation, spontaneous and piezoelectric polarisation charges, interface-trap dynamics.
- **Automatic BSIM/SPICE compact-model extraction**: the AI design agent generates TCAD I–V/C–V data and fits compact-model parameters automatically.
- **Open benchmark suite and publications**: submission of papers (for example to IEEE TED or the Journal of Open Source Software) and release of a reproducible open TCAD benchmark repository.

## GPU acceleration follow-up

Optional GPU linear solvers based on CuPy and cuDSS are available. Residual and Jacobian assembly still run on the CPU. The next step is Jacobian assembly on the GPU and minimising host–GPU data transfer; accuracy and performance must be verified on real NVIDIA GPUs.
