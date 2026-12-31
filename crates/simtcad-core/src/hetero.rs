//! Extension traits and stubs for heterojunction / GaN HEMT physics.
//!
//! These traits define the exact hook points where the GaN physics currently landing
//! on `main` (heterojunction band-edge potentials, spontaneous + piezoelectric
//! polarization sheet charge, bulk/interface traps, Mg incomplete ionization, and
//! Schottky gate contacts) will plug into `DeviceSolver2D` without redesigning the
//! FVM assembly or sparse linear solver layer.
//!
//! See `docs/architecture.md` ("GaN 물리 모델 Rust 이식 가이드") for the step-by-step
//! porting checklist.

/// Per-node band-edge offsets for heterojunction Scharfetter-Gummel discretization.
///
/// In a heterojunction (e.g. AlGaN/GaN), the effective potentials driving electrons and holes are:
/// - `psi_n = psi + theta_n` where `theta_n = (chi - chi_ref) + V_T * ln(N_c / N_c_ref)`
/// - `psi_p = psi - theta_p` where `theta_p = (chi - chi_ref + E_g - E_g_ref) - V_T * ln(N_v / N_v_ref)`
///
/// `sg_edge_flux` in `physics.rs` already accepts separate `delta_n` and `delta_p`.
pub trait BandEdgeModel: Send + Sync {
    /// Band-edge shift (theta_n, theta_p) in [V] at mesh node `node_idx`.
    fn band_edge_shifts(&self, node_idx: usize) -> (f64, f64);
}

/// Homojunction (zero band-edge shift) default implementation.
#[derive(Debug, Default, Clone, Copy)]
pub struct HomojunctionBandEdge;

impl BandEdgeModel for HomojunctionBandEdge {
    #[inline]
    fn band_edge_shifts(&self, _node_idx: usize) -> (f64, f64) {
        (0.0, 0.0)
    }
}

/// Fixed interface polarization sheet charge contribution to Poisson's equation.
///
/// At an AlGaN/GaN heterointerface, `sigma_pol = (P_sp + P_pz)_bottom - (P_sp + P_pz)_top`
/// contributes `+q * sigma_pol * L_iface` to the Voronoi box charge of interface nodes.
pub trait PolarizationModel: Send + Sync {
    /// Additional fixed charge Q_pol [C/cm] (integrated over interface length in Voronoi box)
    /// at node `node_idx`.
    fn node_fixed_charge_c_per_cm(&self, node_idx: usize) -> f64;
}

#[derive(Debug, Default, Clone, Copy)]
pub struct NoPolarization;

impl PolarizationModel for NoPolarization {
    #[inline]
    fn node_fixed_charge_c_per_cm(&self, _node_idx: usize) -> f64 {
        0.0
    }
}

/// Dynamic space-charge contribution (traps and incomplete dopant ionization).
///
/// Covers:
/// - C/Fe deep acceptor traps in GaN buffer: `rho_trap = -q * N_T * f_T(n, p)`
/// - Surface donor traps at passivation/AlGaN interface
/// - Incomplete Mg acceptor ionization in p-GaN: `N_A^- = N_A / (1 + g_A * (p / N_v) * exp(E_A / kT))`
pub trait DynamicChargeModel: Send + Sync {
    /// Returns `(n_charge_cm3, d_ncharge_dn, d_ncharge_dp)` in units of [cm^-3] (positive = positive charge,
    /// same sign convention as `p - n + N_net`) at semiconductor node `node_idx`.
    fn extra_charge_and_derivs(&self, node_idx: usize, n: f64, p: f64) -> (f64, f64, f64);
}

#[derive(Debug, Default, Clone, Copy)]
pub struct NoDynamicCharge;

impl DynamicChargeModel for NoDynamicCharge {
    #[inline]
    fn extra_charge_and_derivs(&self, _node_idx: usize, _n: f64, _p: f64) -> (f64, f64, f64) {
        (0.0, 0.0, 0.0)
    }
}
