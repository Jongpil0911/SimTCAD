/*
 * SimTCAD C ABI Example: 2D Silicon PN Junction Diode I-V Sweep
 *
 * Demonstrates using libsimtcad from pure C (no physics duplicated in C).
 * Matches scripts/run_validation.py PN diode validation parameters.
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "simtcad.h"

int main(void) {
    printf("SimTCAD C API v%s\n", simtcad_version());

    SimTcadMesh *mesh = NULL;
    SimTcadStatus st = simtcad_mesh_build_pn_diode(
        2.0,    /* length_um */
        0.5,    /* height_um */
        1.0,    /* junction_um */
        1.0e16, /* Na [cm^-3] */
        1.0e16, /* Nd [cm^-3] */
        35,     /* nx_half */
        7,      /* ny */
        2.2,    /* grade_junction */
        1.0,    /* width_cm */
        &mesh
    );
    if (st != OPEN_TCAD_STATUS_OK) {
        fprintf(stderr, "mesh build failed: %s\n", simtcad_last_error());
        return 1;
    }

    printf("Mesh: nx=%zu, ny=%zu, nodes=%zu\n",
           simtcad_mesh_nx(mesh), simtcad_mesh_ny(mesh), simtcad_mesh_n_nodes(mesh));

    SimTcadMaterialParams mat = simtcad_material_default();
    SimTcadSolverConfig cfg = simtcad_config_default();
    cfg.mobility_model = OPEN_TCAD_MOBILITY_CONSTANT;
    cfg.enable_srh = true;
    cfg.enable_auger = false;

    SimTcadSolver *solver = NULL;
    st = simtcad_solver_new(mesh, &mat, &cfg, &solver);
    if (st != OPEN_TCAD_STATUS_OK) {
        fprintf(stderr, "solver_new failed: %s\n", simtcad_last_error());
        simtcad_mesh_free(mesh);
        return 1;
    }

    const size_t n_pts = 25;
    double vas[25];
    for (size_t i = 0; i < n_pts; ++i) {
        vas[i] = -0.5 + 1.2 * ((double)i / 24.0);
    }

    SimTcadResult *results[25] = {0};
    st = simtcad_solver_sweep_bias(
        solver, "anode", vas, n_pts, NULL, NULL, 0, true, results
    );
    if (st != OPEN_TCAD_STATUS_OK) {
        fprintf(stderr, "sweep_bias failed: %s\n", simtcad_last_error());
        simtcad_solver_free(solver);
        simtcad_mesh_free(mesh);
        return 1;
    }

    printf("%8s  %14s  %14s  %4s  %5s\n", "Va [V]", "I_anode [A/cm]", "I_cath [A/cm]", "Iter", "Conv");
    for (size_t i = 0; i < n_pts; ++i) {
        double ia = 0.0, ic = 0.0;
        simtcad_result_current(results[i], "anode", &ia);
        simtcad_result_current(results[i], "cathode", &ic);
        printf("%8.3f  %14.6e  %14.6e  %4zu  %5s\n",
               vas[i], ia, ic,
               simtcad_result_iterations(results[i]),
               simtcad_result_converged(results[i]) ? "yes" : "no");
        simtcad_result_free(results[i]);
    }

    simtcad_solver_free(solver);
    simtcad_mesh_free(mesh);
    return 0;
}
