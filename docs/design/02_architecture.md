# 02. System Architecture

**English** | [한국어](02_architecture_ko.md)


## 1. Layered architecture overview

SimTCAD is designed as four layers: **AI design agent layer → workflow/deck layer → geometry, process and device physics kernel layer → visualisation and GUI modeler layer**.

![SimTCAD layered architecture](../diagrams/layered_architecture.svg)

---

## 2. Device physics solver: equations and discretisation (`simtcad.device`)

### 2.1 Governing equations (drift-diffusion system)

In the semiconductor region $\Omega_{\text{Si}}$, the electrostatic potential $\psi$, electron density $n$ and hole density $p$ satisfy the coupled nonlinear PDE system

```math
-\nabla \cdot (\varepsilon_{\text{Si}} \nabla \psi) = q (p - n + N_D - N_A)
```
```math
\nabla \cdot \mathbf{J}_n = q R(n, p), \qquad \mathbf{J}_n = -q \mu_n n \nabla \psi + q D_n \nabla n
```
```math
\nabla \cdot \mathbf{J}_p = -q R(n, p), \qquad \mathbf{J}_p = -q \mu_p p \nabla \psi - q D_p \nabla p
```

In the insulator region $\Omega_{\text{ox}}$ ($\text{SiO}_2$) there are no free carriers, so only the Laplace/Poisson equation $-\nabla \cdot (\varepsilon_{\text{ox}} \nabla \psi) = 0$ is solved. At $\text{Si}/\text{SiO}_2$ interface nodes the Voronoi control volume is integrated separately over the lower $\text{Si}$ cell and the upper $\text{SiO}_2$ cell, so that continuity of the normal electric displacement ($\varepsilon_{\text{Si}} E_{\perp,\text{Si}} = \varepsilon_{\text{ox}} E_{\perp,\text{ox}}$) is satisfied exactly without additional approximation.

### 2.2 Scharfetter–Gummel finite-volume discretisation (box integration)

For an edge between neighbouring nodes $i$ and $j$ with length $d_{ij}$, Voronoi dual-edge width in silicon $w_{ij}^{\text{Si}}$ and normalised potential difference $\Delta \tilde{\psi}_{ij} = (\psi_j - \psi_i)/V_T$, the Bernoulli function $B(x) = x/(e^x - 1)$ gives

```math
I_{n, i\to j} = w_{ij}^{\text{Si}} \frac{q D_{n,ij}}{d_{ij}} \big[ B(\Delta \tilde{\psi}_{ij}) n_j - B(-\Delta \tilde{\psi}_{ij}) n_i \big]
```
```math
I_{p, i\to j} = w_{ij}^{\text{Si}} \frac{q D_{p,ij}}{d_{ij}} \big[ B(\Delta \tilde{\psi}_{ij}) p_i - B(-\Delta \tilde{\psi}_{ij}) p_j \big]
```

This discretisation prevents numerical oscillations even for steep potential gradients in depletion layers, and conserves the sum of currents flowing into all contacts, $\sum_c I_c = 0$, to floating-point precision ($\sim 10^{-15}\,\text{A/cm}$).

### 2.3 Physical models and numerical methods

- **Recombination**: Shockley–Read–Hall (SRH) + Auger recombination with exact analytic Jacobian derivatives ($\partial R/\partial n, \partial R/\partial p$).
- **Mobility**: constant, Caughey–Thomas (impurity scattering), Canali (high-field velocity saturation); further models are described in the mobility documentation.
- **Nonlinear solver**: variable scaling ($\tilde{\psi}=\psi/V_T, \tilde{n}=n/N_{\text{scale}}, \tilde{p}=p/N_{\text{scale}}$) + sparse analytic Jacobian (CSC format, SuperLU direct solver) + Bank–Rose logarithmically damped Newton–Raphson + positivity-preserving carrier update.

---

## 3. AI design agent layer (`simtcad.ai` + `simtcad.mcp_server`)

- **Provider-agnostic LLM adapter (`LLMAdapter`)**: `OpenAIAdapter`, `AnthropicAdapter`, `XAIAdapter`, `OllamaLocalAdapter`, and an `OfflineHeuristicAdapter` that works fully without any API key, all behind the same interface. All API keys are read only from environment variables (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `XAI_API_KEY`) and are never stored in code or decks.
- **Closed-loop optimisation (`DesignAgent`)**:

  ![Closed-loop optimisation](../diagrams/closed_loop_optimization.svg)

- **MCP server (`simtcad.mcp_server`)**: exposes `run_deck`, `list_results`, `get_iv` and `design_device` so that external coding/design agents can call SimTCAD directly.

---

## 4. Interactive GUI modeler architecture (planned: Phase 2–3)

An interactive **GUI modeler (structure and mesh modeler)** is planned with the following structure.

1. **Geometry/mesh kernel + Python API**:
   - **OpenCASCADE (OCCT)** is evaluated as the CAD B-Rep geometry kernel, and **Gmsh** and **TetGen/CGAL** as unstructured 2D/3D triangular/tetrahedral mesh generators.
   - All geometry operations (Boolean, fillet, extrude, doping window, adaptive refinement) are exposed through a **Python API**, so that the **GUI modeler, Python scripts and the AI design agent share exactly the same kernel API**.
2. **Web-based UI (primary)**:
   - A **TypeScript + Three.js / vtk.js** WebGL/WebGPU viewer with a FastAPI/WebSocket backend, served from a workstation and used from a browser.
   - Users can edit 3D device structures, inspect meshes and slice 2D/3D field contours from a tablet or desktop browser without a remote-desktop session. (A FastAPI server with a TypeScript web workbench is already included in `web/`.)
3. **Native desktop alternative (secondary)**:
   - For local rendering of very dense 3D meshes ($>10^6$ nodes), a **Qt6 + VTK** desktop client on top of the same kernel remains an option.
