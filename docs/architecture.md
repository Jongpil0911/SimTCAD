# SimTCAD Multi-Language Architecture (Rust · C ABI · Python · TypeScript)

**English** | [한국어](architecture_ko.md)


SimTCAD is designed as four layers so that it can provide a high-performance numerical kernel, general native interoperability, access to the rich scientific and AI ecosystem, and a lightweight web UI that also works on a remote tablet, **without duplicating the physics implementation**.

---

## 1. Layer diagram

```mermaid
graph TD
    subgraph UI["TypeScript Web UI (web/)"]
        A1["Deck editor (syntax highlighting for .otd/.ots/.toml)"]
        A2["Runner & live WebSocket logs"]
        A3["Plotly viewer (I-V / bands / 2D fields)"]
        A4["Deck triage dashboard"]
    end

    subgraph PY["Python orchestration layer (src/simtcad/)"]
        B1["FastAPI server (simtcad serve)<br/>REST + WebSocket"]
        B2["CLI · FlowRunner · deck parser · AI design · reports · MCP"]
        B3["DeviceSolver2D (engine='python' | 'rust')<br/>keeps the Python reference oracle"]
    end

    subgraph FFI["Binding / interoperability layer"]
        C1["simtcad-py (PyO3 + maturin)<br/>module: simtcad._core"]
        C2["simtcad-capi (cdylib / staticlib)<br/>header: include/simtcad.h (cbindgen)"]
    end

    subgraph CORE["Rust physics kernel (crates/simtcad-core)"]
        D1["2D FVM mesh · Voronoi control volumes · edge couplings"]
        D2["Scharfetter-Gummel flux · numerically stable Bernoulli"]
        D3["Physics traits: MobilityModel · RecombinationModel<br/>extension hooks: BandEdgeModel · PolarizationModel · DynamicChargeModel"]
        D4["rayon parallel evaluation + deterministic CSC Jacobian assembly"]
        D5["LinearSolver trait<br/>FaerLuSolver (cached symbolic LU) / CallbackLinearSolver (C FFI)"]
    end

    subgraph EXT["External native ecosystem"]
        E1["C / C++ / Fortran / MATLAB callers<br/>(examples/c/diode.c)"]
        E2["External C linear-solver callbacks<br/>(UMFPACK / MKL PARDISO / cuDSS)"]
    end

    UI <-->|HTTP REST & WebSocket| B1
    B1 --> B2
    B2 --> B3
    B3 -->|engine='rust'| C1
    C1 --> CORE
    E1 --> C2
    C2 --> CORE
    D5 -.->|CallbackLinearSolver| E2
```

---

## 2. Data flow

1. **Deck input**: the user runs a `.toml` / `.otd` / `.ots` deck from the CLI (`simtcad run`), the Python API or the TypeScript web UI.
2. **Mesh and model setup**: the Python layer prepares the `Mesh2D` arrays (`x`, `y`, `cell_region`, `net_doping`, `total_doping`, `contacts`) together with `MaterialParams` and `SolverConfig`.
3. **Engine selection**:
   - `engine="python"`: runs the existing NumPy/SciPy reference solver (the oracle used for correctness comparison).
   - `engine="rust"`: PyO3 (`simtcad._core.RustSolver2D`) passes the NumPy arrays to the Rust kernel, releases the GIL (`py.allow_threads`), and runs the complete Newton loop and bias sweep in `simtcad-core`.
4. **Execution inside the Rust kernel**:
   - At initialisation, the fixed CSC sparsity pattern (`CscPattern`) and the value-slot indices of every edge and node are precomputed once.
   - In each Newton iteration, `rayon` evaluates the Scharfetter–Gummel fluxes, their derivatives and the recombination terms in parallel; the residual vector $F$ and the CSC value array are then filled in a deterministic order.
   - `FaerLuSolver` caches the symbolic LU factorisation (`SymbolicLu`) per pattern ID and reuses it in every iteration.
5. **Results and visualisation**: the converged 2D fields $(\psi, n, p)$, terminal currents and timing statistics (`assembly_time_s`, `linear_solve_time_s`) are returned as a `SolverResult`; FastAPI forwards WebSocket progress and JSON/NPZ results to the TypeScript Plotly viewer.

---

## 3. Building on each platform

### Common prerequisites

- **Rust**: `rustup` (stable 1.80+) and `cbindgen` (`cargo install cbindgen --locked`)
- **Python**: 3.10+ (`uv` or `venv`), `maturin`
- **C compiler**: Linux `gcc`/`clang`, macOS Xcode CLT (`clang`), Windows MSVC Build Tools
- **Node.js**: LTS (v20+) and `npm`

### Linux (Ubuntu / Debian / Arch)

```bash
# 1. Create the Python virtual environment and install dependencies
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -e ".[dev,report,serve]" maturin

# 2. Full build and verification (Rust + C header/example + PyO3 + TypeScript UI + tests)
bash scripts/build_all.sh

# 3. Start the web workbench
.venv/bin/simtcad serve --host 0.0.0.0 --port 8000
```

### macOS (Apple Silicon / Intel)

```bash
brew install rustup node uv
rustup-init -y && cargo install cbindgen --locked
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -e ".[dev,report,serve]" maturin
bash scripts/build_all.sh
# Note: on macOS, examples/c/Makefile uses libsimtcad.dylib and @rpath.
```

### Windows (PowerShell + MSVC)

```powershell
# After installing rustup (x86_64-pc-windows-msvc), Visual Studio C++ Build Tools, Node LTS and uv:
uv venv .venv --python 3.12
uv pip install --python .venv\Scripts\python.exe -e ".[dev,report,serve]" maturin
cargo build -p simtcad-core -p simtcad-capi --release
cbindgen --config crates/simtcad-capi/cbindgen.toml --crate simtcad-capi --output include/simtcad.h
.venv\Scripts\maturin.exe develop --release
cd web; npm install; npm run build; cd ..
.venv\Scripts\python.exe -m pytest -q
```

---

## 4. C ABI stability policy (`include/simtcad.h`)

- **Opaque handles**: `SimTcadMesh`, `SimTcadSolver` and `SimTcadResult` are exposed only as pointers, so changes to the internal Rust struct layout do not break binary compatibility.
- **Error handling**: every fallible function returns a `SimTcadStatus` enum, and the detailed cause is available from the thread-local `simtcad_last_error()`. Rust panics are caught at the FFI boundary.
- **No duplicated physics**: the C layer (`crates/simtcad-capi`) is a pure ABI wrapper and does not reimplement any physics. External C linear solvers (UMFPACK, MKL PARDISO, cuDSS) are connected through the `SimTcadLinearSolveCb` callback of `simtcad_solver_new_with_linsolver`.
- **Versioning rule**: in `0.x`, minor-version upgrades may add struct fields; from `1.0` onwards, backward compatibility is guaranteed by a struct-size field (`struct_size`) and symbol versioning.

---

## 5. Guide for porting the GaN physics models to Rust

The GaN HEMT physics models (depletion-mode and p-GaN gate) can be ported by implementing the trait hooks already defined in `crates/simtcad-core/src/hetero.rs`, without redesigning the FVM assembler or the linear solver.

| Step | Port target (Python) | Location in the Rust kernel | Verification criterion |
|---|---|---|---|
| **1. Multi-material database** | `materials.py` (GaN, AlN, AlGaN($x$), SiN, p-GaN) | Extend `RegionType` (ID $\ge 3$) + `MaterialTable` struct | Parameter unit tests |
| **2. Heterojunction band offsets** | $\psi_n = \psi + \theta_n$, $\psi_p = \psi - \theta_p$ | Implement `BandEdgeModel` (`sg_edge_flux` already separates `delta_n` and `delta_p`) | 1D AlGaN/GaN 2DEG density within $<1\%$ of the Ambacher analytic expression |
| **3. Polarisation sheet charge** | Spontaneous + piezoelectric polarisation $\sigma_{\text{pol}}$ | Implement `PolarizationModel::node_fixed_charge_c_per_cm` | 1D/2D interface charge conservation check |
| **4. Buffer/surface traps & incomplete Mg ionisation** | C/Fe acceptor traps, surface donor traps, p-GaN Mg ($E_A \approx 0.17\,\text{eV}$) | Implement `DynamicChargeModel::extra_charge_and_derivs` (the Jacobian terms `dq_dn`, `dq_dp` are already wired into the assembly loop) | Relative current error $\le 10^{-6}$ against the Python GaN solver |
| **5. Schottky gate contact** | Thermionic-emission boundary condition ($\Phi_B$, $v_{\text{th}}$) | Add `ContactKind::Schottky` and extend the boundary conditions in `solver.rs` | Agreement of depletion-mode HEMT $V_{\text{th}} \approx -5\,\text{V}$ and p-GaN HEMT $V_{\text{th}} \approx 1.26\text{--}1.48\,\text{V}$ |
| **6. C ABI & PyO3 extensions** | Passing heterojunction meshes/materials | Add `region_materials`, `polarization` and `traps` APIs to `simtcad-capi` and `simtcad-py` | All of `cargo test` and `pytest` pass |

---

## 6. Plan for fast external linear solvers

Benchmarks show that for 20k–80k nodes, Rust assembly is **8×–13.3×** faster than Python and has been reduced to $<1\%$ of the total time. The sparse LU factorisation accounts for the remaining 95%+. On a workstation with many threads, MKL PARDISO or a GPU solver such as cuDSS can be connected through `CallbackLinearSolver`; the combination of parallel Rust assembly and a multithreaded PARDISO is expected to further reduce the total compute time for large meshes (100k+ nodes).
