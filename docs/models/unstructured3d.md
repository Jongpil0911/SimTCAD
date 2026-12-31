# 3D Unstructured Tetrahedral Mesh & FVM Solver

SimTCAD provides a 3D unstructured tetrahedral finite-volume mesh loader (`simtcad.geom.gmsh_mesh3d`, supporting Gmsh `.msh` v2.2/v4.1 and built-in Kuhn 6-tetrahedra-per-brick generation) and a coupled 3D Poisson + Drift-Diffusion Newton FVM solver (`simtcad.device.unstructured_solver3d.UnstructuredSolver3D`).

- **Exact P1/Voronoi Dual Edge Weights**: $g_{ab} = -V_T (\nabla \phi_a \cdot \nabla \phi_b)$ and lumped dual control volumes $\Omega_a = \sum_{T \ni a} V_T / 4$ (Bank & Rose 1987; Xu & Zikatanov 1999).
- **License Isolation**: Optional Gmsh CLI invocation (`run_gmsh_cli_3d`, GPL-2.0+) runs strictly as an external subprocess.

## Validation

![3D unstructured tetrahedral validation](../figures/unstructured3d_validation.png)

| Benchmark | Reference Type | Result |
|---|---|---|
| 3D tetrahedral volume conservation | `analytic` | Relative error $< 10^{-12}$ |
| 3D linear Laplace equation | `analytic` | Max absolute error $< 10^{-12}\,\text{V}$ |
| 3D PN diode built-in potential $V_{\text{bi}}$ | `analytic` ($V_T \ln(N_a N_d / n_i^2)$) | Exact match ($< 0.01\%$) |
| 3D PN diode forward I–V ($0.2$–$0.65\,\text{V}$) | `simulated` (SimTCAD structured 3D `DeviceSolver3D`) | 0.10% at 0.65 V (max 3.98% over 0.2–0.65 V) |
