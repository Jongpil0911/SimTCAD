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
| GaN HEMT | Heterojunction Scharfetter–Gummel, polarization interface charge, incomplete Mg ionization, buffer and surface traps, Schottky gate. Depletion-mode and p-GaN-gate enhancement-mode decks (`decks/gan_hemt_*.otd`) and validation script `scripts/run_gan_validation.py` ([docs](docs/gan_hemt.md)) |

---

## MVP v0.1 quantitative validation (vs DEVSIM 2.13.1)

Cross-validated against **DEVSIM 2.13.1** and analytic solutions on identical 2D meshes, doping and material parameters (`scripts/run_validation.py`):

| Benchmark | Metric | SimTCAD 2D | DEVSIM 2.13.1 | Error |
|---|---|---:|---:|---:|
| **2D PN diode** ($V_a \in [-0.5, 0.7]\,\text{V}$) | Ideality factor $n$ / $I_a(0.6\,\text{V})$ | 1.0531 / 3.6393e-4 A/cm | 1.0531 / 3.6393e-4 A/cm | mean **0.0002%** (max 0.0023%) |
| **2D long-channel n-MOSFET** ($L_g=1\,\mu\text{m}, t_{ox}=15\,\text{nm}$) | $V_{th}$ / $SS$ | 0.6450 V / 89.93 mV/dec | 0.6450 V / 89.93 mV/dec | **0.00 mV** / **0.00 mV/dec** |
| **2D n-MOSFET** $I_d\text{--}V_g$ and $I_d\text{--}V_d$ | Point-wise relative error (on-state) | — | reference | mean **0.0000%** (max 0.0000%) |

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

## Design documents (`docs/`)
- [01. Project overview](docs/01_overview.md)
- [02. System architecture (including the GUI modeler plan)](docs/02_architecture.md)
- [03. 3–5 year roadmap](docs/03_roadmap.md)
- [04. Validation plan and quantitative results](docs/04_validation_plan.md)
- [05. TCAD feature matrix](docs/05_feature_matrix.md)
- [06. AI design agent and ML surrogate strategy](docs/06_ai_ml_surrogate.md)
- [07. Native command-deck syntax (.otd / .ots)](docs/07_command_deck_format.md)
- [GaN HEMT physics models and validation](docs/gan_hemt.md)

## Optional features: GPU linear solver and reports

- CPU `superlu` is the default linear solver. Install the optional GPU backend with `uv pip install -e ".[gpu,cudss]"`.
- Install reporting with `uv pip install -e ".[report]"`, then run `simtcad report <results-dir>`. `--lang en` produces an English report and `--format all` produces Markdown, Plotly HTML and PDF.

---

## Multi-language architecture (Rust · C ABI · Python · TypeScript)

SimTCAD is built in four language layers (design details: [docs/architecture.md](docs/architecture.md)):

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
