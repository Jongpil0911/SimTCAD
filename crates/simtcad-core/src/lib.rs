//! SimTCAD 2D Finite-Volume Semiconductor Device Kernel.

pub mod constants;
pub mod hetero;
pub mod linsolve;
pub mod mesh;
pub mod physics;
pub mod solver;

pub use constants::{MaterialParams, EPS_0, K_B, Q_E};
pub use linsolve::{CallbackLinearSolver, CscPattern, FaerLuSolver, LinearSolveError, LinearSolver};
pub use mesh::{build_mosfet_2d, build_pn_diode_2d, Contact, ContactKind, Mesh2D, RegionType};
pub use physics::{
    auger_recombination, bernoulli, bernoulli_deriv, canali_mobility, caughey_thomas_mobility,
    sg_edge_flux, srh_recombination, MobilityKind, MobilityModel, RecombinationModel,
    StandardRecombination,
};
pub use solver::{DeviceSolver2D, SolverConfig, SolverError, SolverResult, SolverStats};

pub const VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bernoulli_identities() {
        for &x in &[-100.0, -50.0, -10.0, -1e-5, 0.0, 1e-5, 10.0, 50.0, 100.0] {
            let b_pos = bernoulli(x);
            let b_neg = bernoulli(-x);
            // B(-x) - B(x) = x
            assert!(((b_neg - b_pos) - x).abs() < 1e-11 * (1.0 + x.abs()));
        }
        assert!((bernoulli(0.0) - 1.0).abs() < 1e-15);
        assert!((bernoulli_deriv(0.0) + 0.5).abs() < 1e-15);
    }

    #[test]
    fn test_pn_diode_validation_reference() {
        let mesh = build_pn_diode_2d(2.0, 0.5, 1.0, 1e16, 1e16, 35, 7, 2.2, 1.0);
        let cfg = SolverConfig {
            mobility_model: MobilityKind::Constant,
            enable_srh: true,
            enable_auger: false,
            ..Default::default()
        };
        let mut solver = DeviceSolver2D::new(mesh, MaterialParams::default(), cfg);
        let vas: Vec<f64> = (0..25).map(|i| -0.5 + 1.2 * (i as f64) / 24.0).collect();
        let results = solver.sweep_bias("anode", &vas, None, true).unwrap();
        assert!(results.iter().all(|r| r.converged));
        // Va = 0.6 V is index 22 (-0.5 + 22*0.05 = 0.6)
        let i_06 = results[22].currents["anode"];
        let rel_err = (i_06 - 3.6393e-4).abs() / 3.6393e-4;
        assert!(
            rel_err < 1e-3,
            "I(0.6 V) = {i_06:.6e}, expected ~3.6393e-4 (rel_err={rel_err:.2e})"
        );
    }

    #[test]
    fn test_mosfet_transfer_reference() {
        let mesh = build_mosfet_2d(
            1.0, 0.5, 0.8, 15.0, 0.15, 1e17, 1e19, -0.56, 1.0, 12, 28, 16, 10, 5, false,
        );
        let cfg = SolverConfig {
            mobility_model: MobilityKind::Constant,
            enable_srh: true,
            enable_auger: false,
            ..Default::default()
        };
        let mut solver = DeviceSolver2D::new(mesh, MaterialParams::default(), cfg);
        let vgs: Vec<f64> = (0..21).map(|i| 2.0 * (i as f64) / 20.0).collect();
        let mut fixed = std::collections::BTreeMap::new();
        fixed.insert("drain".to_string(), 0.05);
        let results = solver.sweep_bias("gate", &vgs, Some(&fixed), true).unwrap();
        assert!(results.iter().all(|r| r.converged));
        let id_off = results[0].currents["drain"].abs();
        let id_on = results[20].currents["drain"].abs();
        assert!(id_on / id_off.max(1e-20) > 1e6, "on/off ratio too low: {id_on} / {id_off}");
    }
}
