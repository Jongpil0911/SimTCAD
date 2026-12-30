# 06. AI Design Agent and ML Surrogate Research Strategy

**English** | [한국어](06_ai_ml_surrogate_ko.md)


SimTCAD is more than a numerical solver. Its core research direction is **AI-assisted TCAD, in which AI drives the simulation design loop directly (LLM + MCP), machine-learning surrogates accelerate the search (GP-BO / neural operators), and the physics solver guarantees the final ground truth**.

The author's (Jongpil Jeong) research background in **deep learning, image processing and computer vision (2D/3D spatial field restoration, multi-scale feature extraction)** connects directly to neural-operator research that treats the 2D/3D electrostatic potential $\psi(x,y)$ and carrier densities $n(x,y), p(x,y)$ inside a semiconductor device as **"physics field images"**.

---

## 1. AI design agent architecture (`simtcad.ai`)

### 1.1 Provider-agnostic LLM adapter (`LLMAdapter`)

To avoid dependence on any particular LLM vendor, a single interface `complete_json(system_prompt, user_prompt)` is defined.

- **Supported backends**: OpenAI (`OPENAI_API_KEY`), Anthropic (`ANTHROPIC_API_KEY`), xAI (`XAI_API_KEY`), local Ollama/vLLM (`SIMTCAD_LLM_BASE_URL`), and a deterministic offline fallback (`OfflineHeuristicAdapter`).
- **Security principle**: API keys are read only from environment variables and are never committed to the repository, decks or logs.

### 1.2 MCP-based closed-loop orchestration (`simtcad.mcp_server`)

`simtcad.mcp_server` exposes four tools using the MCP standard.

- `run_deck(deck_path, output_root)`: run a `.toml` or `.otd` deck and perform sweeps
- `list_results(results_root)`: list completed simulation manifests and metrics
- `get_iv(csv_path)`: return bias–current series arrays
- `design_device(goal_prompt, max_evals, provider)`:

  ![AI device design pipeline](../diagrams/design_device_pipeline.svg)


### 1.3 Physics-solver ground-truth guardrail (hallucination prevention)

Numerical values predicted by an LLM or ML surrogate ($V_{th}$, $I_{\text{on}}$, $BV$, etc.) are **never accepted as final results on their own**.

1. Search: the LLM/GP-BO proposes the next candidate parameters (for example $N_A, t_{ox}, L_g$).
2. Evaluation: every candidate is solved numerically with the actual `DeviceSolver2D`.
3. Verification: the final winning design is confirmed in the report and TOML deck only after an independent physics-solver re-run (`verified_by_physics_solver == True`) and a convergence check (`converged == True`).

---

## 2. Two-stage ML surrogate roadmap

### Stage A (implemented in the current MVP): Gaussian process + Bayesian optimisation (`GaussianProcessSurrogate`)

- **Scope**: mapping a small number (2–10) of design variables ($N_A, N_D, t_{ox}, L_g, x_j, \tau_{\text{SRH}}$) to scalar performance metrics ($V_{th}, SS, I_{\text{on}}/I_{\text{off}}, n$).
- **Method**: isotropic RBF-kernel Cholesky GP + expected-improvement (EI) acquisition function.
- **Advantage**: converges to a target $V_{th}$ with only 5–15 physics simulations (in the offline test, the target $V_{th}=0.70\,\text{V}$ was approached within 5 evaluations and passed physics verification).

### Stage B (Phase 2–3 research topic): neural operators for 2D/3D field prediction (FNO / U-Net / DeepONet)

This is a **standalone paper topic** that can make full use of the author's image-processing and computer-vision expertise.

1. **Problem formulation (image-to-image / operator learning)**:
   - **Input tensor** $\mathcal{I}(x,y) \in \mathbb{R}^{C_{\text{in}} \times H \times W}$: doping map $\text{arcsinh}(C/2n_i)$, permittivity mask $\varepsilon(x,y)$, electrode boundary-condition maps (source/drain/gate/bulk voltage channels)
   - **Output tensor** $\mathcal{O}(x,y) \in \mathbb{R}^{3 \times H \times W}$: electrostatic potential $\psi(x,y)$, $\log_{10} n(x,y)$, $\log_{10} p(x,y)$
2. **Model architecture**:
   - **Fourier neural operator (FNO-2D)** or **physics-informed U-Net**: captures both the long-range global Poisson interaction (global kernel in frequency space) and the sharp junction boundaries (spatial convolution).
3. **Physics-informed loss + hybrid Newton initial guess (ML warm start)**:
   - Combine the pure data loss $\mathcal{L}_{\text{data}}$ with the residual of the discrete finite-volume Poisson and continuity equations, $\mathcal{L}_{\text{PDE}} = \|F_{\text{FVM}}(\hat{\psi}, \hat{n}, \hat{p})\|_2^2$.
   - **Practical acceleration strategy (ML-warm-started Newton)**: the surrogate prediction $(\hat{\psi}, \hat{n}, \hat{p})$ is used as the initial guess for the `DeviceSolver2D` Newton solver. The final answer still comes from the physics solver, so accuracy is set by the solver's convergence tolerance. How many Newton iterations this saves, including inference time, has not been measured yet and will be reported only after measurement. Related prior work includes CNN-predicted initial guesses for TCAD (Han et al., IEEE TED 2021) and FNO warm starts (SISPAD 2024).
4. **Active learning + automated training**:
   - Design points with large GP uncertainty or PDE residual $\|F_{\text{FVM}}\|$ are selected automatically, ground-truth data are generated for them with `DeviceSolver2D`, and the model is retrained incrementally.
