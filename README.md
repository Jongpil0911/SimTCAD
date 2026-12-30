# SimTCAD

**English** | [한국어](README.ko.md)

> 🚧 **Work in progress.** Source code, documentation and examples are being prepared for the first public release.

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
| `simtcad.geom` | 2D non-uniform finite-volume (FVM) mesh, multi-region (Si / SiO₂), doping profiles, contacts |
| `simtcad.device` | Coupled 2D FVM Poisson + drift-diffusion (Scharfetter–Gummel, exact sparse Jacobian, Bank–Rose Newton), SRH/Auger, Caughey–Thomas/Canali mobility, analytic models |
| `simtcad.fab` | Process abstractions (Deal–Grove oxidation, Gaussian implantation, Fickian annealing, deposition/etch) and a bridge to ViennaPS/ViennaLS |
| `simtcad.deck` | Native TCAD command-deck parser (`.otd` device decks, `.ots` structure decks, `@param@` substitution) |
| `simtcad.flow` | Lightweight workbench runner (TOML parameter sweeps, DAG node execution, JSON/CSV output) |
| `simtcad.viz` | Publication-quality plots with SciencePlots `['science', 'ieee']` at 300 DPI (I–V, 2D field maps, 1D band diagrams) |
| `simtcad.ai` | Provider-agnostic `LLMAdapter` (OpenAI / Anthropic / xAI / local / offline), GP-BO surrogate and a closed-loop `DesignAgent` verified by the physics solver |
| `simtcad.mcp_server` | MCP server (`run_deck`, `list_results`, `get_iv`, `design_device`) |
| `simtcad.materials` | GaN/AlN/AlGaN properties, spontaneous and piezoelectric polarization, Ambacher 2DEG charge-control model |
| GaN HEMT | Heterojunction Scharfetter–Gummel, polarization interface charge, incomplete Mg ionization, buffer and surface traps, Schottky gate. Depletion-mode and p-GaN-gate enhancement-mode decks (`decks/gan_hemt_*.otd`) and validation script `scripts/run_gan_validation.py` ([docs](docs/models/gan_hemt.md)) |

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
- [01. Project overview](docs/design/01_overview.md)
- [02. System architecture (including the GUI modeler plan)](docs/design/02_architecture.md)
- [03. 3–5 year roadmap](docs/design/03_roadmap.md)
- [04. Validation plan](docs/design/04_validation_plan.md)
- [05. TCAD feature matrix](docs/design/05_feature_matrix.md)
- [06. AI design agent and ML surrogate strategy](docs/design/06_ai_ml_surrogate.md)
- [07. Native command-deck syntax (.otd / .ots)](docs/design/07_command_deck_format.md)
- [GaN HEMT physics models and validation](docs/models/gan_hemt.md)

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
