# SimTCAD

**English** | [한국어](README.ko.md)

> **Source release.** This repository contains the SimTCAD source code, documentation and examples. Published validation results include only comparisons that match published literature or analytic theory.

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0003--5434--1601-A6CE39?logo=orcid&logoColor=white)](https://orcid.org/0009-0003-5434-1601)

**SimTCAD** is an open-source, **AI-assisted semiconductor TCAD** (process and device simulation) platform.
Its long-term goal is an open physics engine comparable to the end-to-end workflow of commercial TCAD suites, combined with LLMs, MCP and ML surrogate models (GP Bayesian optimization, neural operators) as first-class layers for fast semiconductor design automation.

> **Author**: Jongpil Jeong ([ORCID: 0009-0003-5434-1601](https://orcid.org/0009-0003-5434-1601))  
> **Affiliation**: Independent Researcher, Daegu, Republic of Korea (personal open-source research project, independent of any employer; no commercial code, manual text or UI is copied).

---

## Module overview

| Module | Role |
|---|---|
| `simtcad.geom` | 2D and 3D non-uniform finite-volume (FVM) meshes, multi-region (Si / SiO₂), doping profiles, contacts |
| `simtcad.device` | Coupled 2D/3D FVM Poisson + drift-diffusion (Scharfetter–Gummel, exact sparse Jacobian, Bank–Rose Newton), SRH/Auger, Caughey–Thomas/Canali mobility, Boltzmann or Fermi–Dirac statistics ([docs](docs/models/fermi_dirac.md)), 3D solver ([docs](docs/models/solver3d.md)) |
| `simtcad.fab` | 1D/2D process simulation: implantation, diffusion, Deal–Grove oxidation and a standard process-deck subset, passed directly to the device solver ([docs](docs/models/process.md)) |
| `simtcad.deck` | Native TCAD command-deck parser (`.otd` device decks, `.ots` structure decks, `@param@` substitution) |
| `simtcad.flow` | Lightweight workbench runner (TOML parameter sweeps, DAG node execution, JSON/CSV output) |
| `simtcad.viz` | Publication-quality plots with SciencePlots `['science', 'ieee']` at 300 DPI (I–V, 2D field maps, 1D band diagrams) |
| `simtcad.ai` | Provider-agnostic `LLMAdapter` (OpenAI / Anthropic / xAI / local / offline), GP-BO surrogate and a closed-loop `DesignAgent` verified by the physics solver |
| `simtcad.mcp_server` | MCP server (`run_deck`, `list_results`, `get_iv`, `design_device`) |
| `simtcad.materials` | GaN/AlN/AlGaN properties, spontaneous and piezoelectric polarization, Ambacher 2DEG charge-control model |
| GaN HEMT | Heterojunction Scharfetter–Gummel, polarization interface charge, incomplete Mg ionization, buffer and surface traps, Schottky gate. Depletion-mode and p-GaN-gate enhancement-mode decks (`decks/gan_hemt_*.otd`) and validation script `scripts/run_gan_validation.py` ([docs](docs/models/gan_hemt.md)) |
| Transient and AC | Transient analysis with trap dynamics, AC small-signal analysis ([docs](docs/models/transient.md)) |
| Breakdown and tunnelling | Impact ionisation, band-to-band, trap-assisted and gate tunnelling ([breakdown](docs/models/breakdown.md), [tunnelling](docs/models/tunneling.md)) |
| `simtcad.triage` | Reads existing TCAD projects and runs every simulation SimTCAD supports, listing the rest with reasons ([docs](docs/tools/triage.md)) |

---

## Status

| | Features |
|---|---|
| **Implemented** | 2D/3D drift-diffusion, Boltzmann/Fermi–Dirac statistics, GaN HEMT, transient and AC analysis, impact ionisation and tunnelling, 1D/2D process simulation, native decks, AI design agent, MCP server, DTCO flow (device simulation, BSIM4 fitting and ngspice inverter/ring-oscillator checks), non-volatile memory (SONOS/FeFET), SiC power devices, GaN power devices (field plates, buffer traps, dynamic on-resistance; field-plate breakdown, p-GaN gate Vth and dynamic Ron unvalidated), Python design API, DTCO parasitic extraction, selective DEVSIM capability port, mixed-mode device-circuit simulation, input-deck syntax compatibility (line-oriented device/process decks, 2D process decks, standalone structure scripts), hydrodynamic (energy-balance) transport, DOE / response-surface / Sobol sensitivity / Pareto optimization, reliability models (NBTI, HCI, TDDB), ViennaPS/ViennaLS external-process bridge, 3D unstructured tetrahedral mesh and solver, multilayer transfer-matrix optics, transient thermal solver, browser 2D structure editor (`simtcad editor`), VTK (.vtu/.vts) export for ParaView (`simtcad export-vtk`) |
| **In development** | Self-heating (electrothermal), optical generation for solar cells and LEDs, FinFET, IGBT/superjunction, SiGe HBT, measured-data comparison and calibration, live design viewer |
| **Planned** | Quantum corrections |

Features are marked as validated only where they match published literature or analytic theory.

---

## Validation

Published validation results include only results that match published literature or analytic theory. See the [validation plan](docs/design/04_validation_plan.md) and the individual physics-model documents. Cross-tool comparison with solvers such as DEVSIM is a planned activity.

---

## Quick start

```bash
# 1. Install (editable)
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# 2. Run the tests
pytest -v

# 3. Run a deck (TOML sweep or native .otd deck)
simtcad run decks/pn_diode_2d.toml -o results
simtcad run decks/mosfet_2d.otd -o results

# 4. AI-assisted device design (offline GP-BO fallback available)
simtcad design "Design an n-MOSFET with target Vth = 0.70 V" --max-evals 6 --provider offline

# 5. Start the MCP server (for Claude Code / Codex)
simtcad mcp
```

---

## Documentation ([`docs/`](docs/README.md))
See the [documentation index](docs/README.md). It has three parts:
- **design/**: project design and planning, documents 01–08 (overview, architecture, roadmap, validation plan, feature matrix, AI strategy, deck format, language architecture)
- **models/**: physical models with their validation, usage and limitations (GaN HEMT, Fermi–Dirac, transient/AC, breakdown, tunnelling, process, 3D)
- **tools/**: workflow tools (deck triage)

The diagrams are editable by opening the `.excalidraw` files in [docs/diagrams/](docs/diagrams) at [excalidraw.com](https://excalidraw.com).

## Optional features: GPU linear solver and reports

- CPU `superlu` is the default linear solver. Install the optional GPU backend with `uv pip install -e ".[gpu,cudss]"`.
- Install reporting with `uv pip install -e ".[report]"`, then run `simtcad report <results-dir>`. `--lang en` produces an English report and `--format all` produces Markdown, Plotly HTML and PDF.

---

## Multi-language architecture (Rust · C ABI · Python · TypeScript)

SimTCAD is built in four language layers (design details: [docs/design/08_language_architecture.md](docs/design/08_language_architecture.md)):

| Layer | Path | Role |
|---|---|---|
| **Rust kernel** | `crates/simtcad-core` | 2D FVM mesh, Scharfetter–Gummel fluxes, `rayon` parallel assembly, precomputed CSC Jacobian, `faer` sparse LU with symbolic caching, GaN/heterojunction extension traits |
| **C ABI** | `crates/simtcad-capi`, `include/simtcad.h` | Stable C99 interface generated by `cbindgen` (`libsimtcad`), external C linear-solver callback, example `examples/c/diode.c` |
| **Python API** | `crates/simtcad-py`, `src/simtcad/` | PyO3 bindings (`simtcad._core`), `SolverConfig(engine="python"\|"rust")`, deck parser, AI design, reports, FastAPI server (`simtcad serve`) |
| **TypeScript web UI** | `web/` | Vite + React + strict TypeScript workbench (deck editor, live WebSocket runs, Plotly I–V / band / 2D field viewers, results dashboard) |

### Build and run

```bash
bash scripts/build_all.sh          # Rust + C header/example + PyO3 + TypeScript UI + full test suite
.venv/bin/simtcad serve            # web workbench at http://127.0.0.1:8000
```
