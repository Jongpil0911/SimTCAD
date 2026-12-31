# 3D 비정형 사면체 메쉬 및 FVM 솔버

SimTCAD는 Gmsh `.msh` v2.2/v4.1 3D 사면체 메쉬 로더 및 자체 Kuhn 6-사면체 생성기(`simtcad.geom.gmsh_mesh3d`)와 결합 3D Poisson + Drift-Diffusion Newton FVM 솔버(`simtcad.device.unstructured_solver3d.UnstructuredSolver3D`)를 제공해요.

- **정확한 P1/Voronoi 쌍대 모서리 가중치**: $g_{ab} = -V_T (\nabla \phi_a \cdot \nabla \phi_b)$와 노드 제어 체적 $\Omega_a = \sum_{T \ni a} V_T / 4$를 사용해요.
- **라이선스 격리**: Gmsh CLI(`run_gmsh_cli_3d`, GPL-2.0+)는 필요 시 외부 프로세스로만 호출해요.

## 검증 결과

![3D 비정형 사면체 검증](../figures/unstructured3d_validation.png)

| 벤치마크 | 기준 유형 | 결과 |
|---|---|---|
| 3D 사면체 체적 보존 | `analytic` | 상대 오차 $< 10^{-12}$ |
| 3D 선형 Laplace 방정식 | `analytic` | 최대 절대 오차 $< 10^{-12}\,\text{V}$ |
| 3D PN 다이오드 내장 전위 $V_{\text{bi}}$ | `analytic` ($V_T \ln(N_a N_d / n_i^2)$) | 0.65 V에서 0.10% (0.2–0.65 V 최대 3.98%) |
| 3D PN 다이오드 순방향 I–V ($0.2$–$0.65\,\text{V}$) | `simulated` (SimTCAD 구조 3D `DeviceSolver3D`) | 일치 ($< 0.01\%$) |
