# 01. SimTCAD Project Overview

**English** | [한국어](01_overview_ko.md)

**Author**: Jongpil Jeong ([ORCID: 0009-0003-5434-1601](https://orcid.org/0009-0003-5434-1601))  
**Affiliation**: Independent Researcher, Daegu, Republic of Korea (personal open-source research project, independent of any employer)  
**License**: Apache License 2.0  


---

## 1. Background and problem statement

In semiconductor process and device development, **TCAD (Technology Computer-Aided Design)** is a core infrastructure. Before wafers are fabricated, it solves the physics of processes (etching, deposition, ion implantation, thermal diffusion, oxidation) and of carrier transport in devices (Poisson, drift-diffusion, hydrodynamics, quantum corrections) as partial differential equations, and predicts I–V and C–V curves, electric-field distributions, energy bands and breakdown voltages.

The current TCAD ecosystem has three structural bottlenecks.

1. **Limited accessibility of commercial suites**: expensive commercial licences, closed binaries and workflows centred on legacy scripting make it hard for independent researchers and small laboratories to use and extend TCAD (custom physical models, AI/ML integration).
2. **Fragmentation of existing open-source TCAD**: good individual tools exist, such as DEVSIM (devices), Sandia Charon (parallel device simulation) and ViennaPS/ViennaLS (topography processes), but there is no integrated open-source platform that ties **workbench → structure editing → process → device → visualisation** into one consistent pipeline.
3. **Inefficient manual design loops**: engineers typically modify doping, oxide thickness, mesh and bias ramps by hand and run tens to hundreds of sweeps. Combining modern LLM agents, Bayesian optimisation (BO) and physics-based neural surrogate models (neural operators) as a **first-class layer** of TCAD can shorten design exploration cycles substantially.

---

## 2. Vision and two core pillars

The long-term goal of SimTCAD is an **open-source, AI-assisted semiconductor TCAD platform** whose end-to-end workflow is comparable to that of commercial TCAD suites. No commercial code, manual text or UI is copied; every module, syntax and kernel is designed and implemented independently. A further goal is that existing TCAD decks run with as few changes as possible, in the spirit of GNU Octave running MATLAB code.

### Pillar 1: a fully physics-based end-to-end TCAD pipeline

| Functional area | SimTCAD module | Main role |
|---|---|---|
| Workbench / experiment management | `simtcad.flow` | Project tree, parameter sweeps (`@param@`), DAG node execution, result indexing |
| Native command decks | `simtcad.deck` | Parser for block-structured device decks (`.otd`) and sequential structure decks (`.ots`) |
| Structure editing / meshing | `simtcad.geom` | 2D/3D non-uniform finite-volume (FVM) meshes, multiple regions (Si/SiO2), doping profiles, electrode definitions |
| Process simulation | `simtcad.fab` | Oxidation (Deal–Grove), ion implantation, thermal diffusion, deposition/etch, plus a bridge to ViennaPS/ViennaLS |
| Device simulation | `simtcad.device` | Coupled 2D/3D FVM Poisson + drift-diffusion (Scharfetter–Gummel, Newton), SRH/Auger, mobility models, AC and transient analysis |
| Visualisation | `simtcad.viz` | SciencePlots `['science','ieee']` plots at 300 DPI, 2D field maps, 1D energy-band diagrams, I–V curves |
| **AI design agent** | `simtcad.ai` + `simtcad.mcp_server` | **Provider-agnostic LLM adapter + MCP orchestration + GP Bayesian optimisation + verification guardrail by the physics solver** |

### Pillar 2: AI-assisted TCAD as a first-class pillar

In SimTCAD, AI is not an after-the-fact helper script but a **core design layer**.

- **Natural language to simulation deck**: an LLM adapter (OpenAI / Anthropic / xAI / local Ollama or vLLM) turns a design intent (for example "design an n-MOSFET with target $V_{th} = 0.70\,\text{V}$") into a structured deck and sweep plan.
- **MCP-based closed-loop orchestration**: `simtcad.mcp_server` exposes `run_deck`, `list_results`, `get_iv` and `design_device` as MCP tools, so external agents such as Claude Code or Codex can design, run and interpret experiments directly.
- **ML surrogates with the physics solver as ground truth**: Gaussian-process Bayesian optimisation, and later neural-operator surrogates (FNO/DeepONet), screen large parameter spaces quickly, but **final results and all key candidates are always re-verified with the SimTCAD physics solver**, which prevents unphysical hallucinations.
