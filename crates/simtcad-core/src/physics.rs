//! Semiconductor device physics models: Scharfetter-Gummel Bernoulli, SRH/Auger, Mobility.
//!
//! Physics models are exposed as traits (`MobilityModel`, `RecombinationModel`) so new
//! materials (e.g., GaN/AlGaN high-field and Caughey-Thomas variants, radiative recombination)
//! can be plugged in without rewriting the FVM assembly kernel.

use crate::constants::MaterialParams;

/// Numerically stable Bernoulli function B(x) = x / (exp(x) - 1).
#[inline]
pub fn bernoulli(x: f64) -> f64 {
    if x.abs() < 1e-4 {
        let x2 = x * x;
        1.0 - 0.5 * x + x2 / 12.0 - (x2 * x2) / 720.0
    } else if x > 50.0 {
        x * (-x).exp()
    } else if x < -50.0 {
        -x
    } else {
        x / x.exp_m1()
    }
}

/// Derivative dB(x)/dx = (exp(x) - 1 - x*exp(x)) / (exp(x) - 1)^2.
#[inline]
pub fn bernoulli_deriv(x: f64) -> f64 {
    if x.abs() < 1e-3 {
        -0.5 + x / 6.0 - (x * x * x) / 180.0
    } else if x > 50.0 {
        (1.0 - x) * (-x).exp()
    } else if x < -50.0 {
        -1.0
    } else {
        let em1 = x.exp_m1();
        let ex = em1 + 1.0;
        (em1 - x * ex) / (em1 * em1)
    }
}

/// Scharfetter-Gummel electron and hole edge flux + exact analytical derivatives.
#[derive(Debug, Clone, Copy)]
pub struct SgEdgeFlux {
    pub in_uv: f64,
    pub din_dpsi_u: f64,
    pub din_dpsi_v: f64,
    pub din_dn_u: f64,
    pub din_dn_v: f64,
    pub ip_uv: f64,
    pub dip_dpsi_u: f64,
    pub dip_dpsi_v: f64,
    pub dip_dp_u: f64,
    pub dip_dp_v: f64,
}

/// Compute Scharfetter-Gummel fluxes and derivatives on a single semiconductor edge (u -> v).
///
/// `delta_n` and `delta_p` are dimensionless potential differences `(psi_v - psi_u) / V_T`.
/// Keeping them separate prepares for heterojunction band-edge potentials
/// `psi_n = psi + theta_n` and `psi_p = psi - theta_p`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn sg_edge_flux(
    delta_n: f64,
    delta_p: f64,
    n_u: f64,
    n_v: f64,
    p_u: f64,
    p_v: f64,
    kn: f64,
    kp: f64,
    vt: f64,
) -> SgEdgeFlux {
    let bp_n = bernoulli(delta_n);
    let bm_n = bernoulli(-delta_n);
    let dbp_n = bernoulli_deriv(delta_n);
    let dbm_n = bernoulli_deriv(-delta_n);

    let in_uv = kn * (bp_n * n_v - bm_n * n_u);
    let din_ddelta = kn * (dbp_n * n_v + dbm_n * n_u);
    let din_dpsi_v = din_ddelta / vt;
    let din_dpsi_u = -din_dpsi_v;
    let din_dn_v = kn * bp_n;
    let din_dn_u = -kn * bm_n;

    let (bp_p, bm_p, dbp_p, dbm_p) = if (delta_p - delta_n).abs() == 0.0 {
        (bp_n, bm_n, dbp_n, dbm_n)
    } else {
        (
            bernoulli(delta_p),
            bernoulli(-delta_p),
            bernoulli_deriv(delta_p),
            bernoulli_deriv(-delta_p),
        )
    };

    let ip_uv = kp * (bp_p * p_u - bm_p * p_v);
    let dip_ddelta = kp * (dbp_p * p_u + dbm_p * p_v);
    let dip_dpsi_v = dip_ddelta / vt;
    let dip_dpsi_u = -dip_dpsi_v;
    let dip_dp_u = kp * bp_p;
    let dip_dp_v = -kp * bm_p;

    SgEdgeFlux {
        in_uv,
        din_dpsi_u,
        din_dpsi_v,
        din_dn_u,
        din_dn_v,
        ip_uv,
        dip_dpsi_u,
        dip_dpsi_v,
        dip_dp_u,
        dip_dp_v,
    }
}

/// Shockley-Read-Hall recombination rate R_SRH [cm^-3 s^-1] and derivatives (dR/dn, dR/dp).
#[inline]
pub fn srh_recombination(n: f64, p: f64, mat: &MaterialParams) -> (f64, f64, f64) {
    let ni = mat.ni;
    let tn = mat.tau_n;
    let tp = mat.tau_p;
    let denom = tp * (n + ni) + tn * (p + ni);
    let num = n * p - ni * ni;
    let inv_d = 1.0 / denom;
    let inv_d2 = inv_d * inv_d;
    let r = num * inv_d;
    let dr_dn = (p * denom - num * tp) * inv_d2;
    let dr_dp = (n * denom - num * tn) * inv_d2;
    (r, dr_dn, dr_dp)
}

/// Auger recombination rate R_Auger = (C_n n + C_p p)(np - ni^2) and derivatives.
#[inline]
pub fn auger_recombination(n: f64, p: f64, mat: &MaterialParams) -> (f64, f64, f64) {
    let ni2 = mat.ni * mat.ni;
    let cn = mat.c_n;
    let cp = mat.c_p;
    let diff = n * p - ni2;
    let factor = cn * n + cp * p;
    let r = factor * diff;
    let dr_dn = cn * diff + factor * p;
    let dr_dp = cp * diff + factor * n;
    (r, dr_dn, dr_dp)
}

/// Caughey-Thomas doping-dependent low-field mobility [cm^2/(V*s)].
#[inline]
pub fn caughey_thomas_mobility(total_doping: f64, mat: &MaterialParams) -> (f64, f64) {
    let n_tot = total_doping.max(1.0e10);
    let mu_n = mat.mu_n_min
        + (mat.mu_n_max - mat.mu_n_min) / (1.0 + (n_tot / mat.nref_n).powf(mat.alpha_n));
    let mu_p = mat.mu_p_min
        + (mat.mu_p_max - mat.mu_p_min) / (1.0 + (n_tot / mat.nref_p).powf(mat.alpha_p));
    (mu_n, mu_p)
}

/// Canali high-field velocity saturation mobility [cm^2/(V*s)].
#[inline]
pub fn canali_mobility(mu_low_n: f64, mu_low_p: f64, e_mag: f64, mat: &MaterialParams) -> (f64, f64) {
    let e = e_mag.abs();
    let mu_n = mu_low_n
        / (1.0 + (mu_low_n * e / mat.vsat_n).powf(mat.beta_n)).powf(1.0 / mat.beta_n);
    let mu_p = mu_low_p
        / (1.0 + (mu_low_p * e / mat.vsat_p).powf(mat.beta_p)).powf(1.0 / mat.beta_p);
    (mu_n, mu_p)
}

/// Mobility model trait for pluggable carrier transport physics.
pub trait MobilityModel: Send + Sync {
    /// Low-field (doping-dependent) electron and hole mobility on an edge.
    fn low_field(&self, edge_total_doping: f64, mat: &MaterialParams) -> (f64, f64);

    /// Whether high-field (electric-field dependent) mobility evaluation is active.
    fn is_field_dependent(&self) -> bool {
        false
    }

    /// High-field mobility given precomputed low-field mobility and edge |E|.
    fn high_field(
        &self,
        mu_low_n: f64,
        mu_low_p: f64,
        _e_mag: f64,
        _mat: &MaterialParams,
    ) -> (f64, f64) {
        (mu_low_n, mu_low_p)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MobilityKind {
    Constant,
    CaugheyThomas,
    Canali,
}

impl MobilityKind {
    pub fn from_str_kind(s: &str) -> Option<Self> {
        match s {
            "constant" => Some(Self::Constant),
            "caughey_thomas" => Some(Self::CaugheyThomas),
            "canali" => Some(Self::Canali),
            _ => None,
        }
    }
}

impl MobilityModel for MobilityKind {
    #[inline]
    fn low_field(&self, edge_total_doping: f64, mat: &MaterialParams) -> (f64, f64) {
        match self {
            MobilityKind::Constant => (mat.mu_n0, mat.mu_p0),
            MobilityKind::CaugheyThomas | MobilityKind::Canali => {
                caughey_thomas_mobility(edge_total_doping, mat)
            }
        }
    }

    #[inline]
    fn is_field_dependent(&self) -> bool {
        matches!(self, MobilityKind::Canali)
    }

    #[inline]
    fn high_field(
        &self,
        mu_low_n: f64,
        mu_low_p: f64,
        e_mag: f64,
        mat: &MaterialParams,
    ) -> (f64, f64) {
        match self {
            MobilityKind::Canali => canali_mobility(mu_low_n, mu_low_p, e_mag, mat),
            _ => (mu_low_n, mu_low_p),
        }
    }
}

/// Recombination model trait for pluggable generation/recombination physics.
pub trait RecombinationModel: Send + Sync {
    /// Returns (R, dR/dn, dR/dp) at a semiconductor node.
    fn rate_and_derivs(&self, n: f64, p: f64, mat: &MaterialParams) -> (f64, f64, f64);
}

#[derive(Debug, Clone, Copy)]
pub struct StandardRecombination {
    pub enable_srh: bool,
    pub enable_auger: bool,
}

impl RecombinationModel for StandardRecombination {
    #[inline]
    fn rate_and_derivs(&self, n: f64, p: f64, mat: &MaterialParams) -> (f64, f64, f64) {
        let (mut r, mut dr_dn, mut dr_dp) = (0.0, 0.0, 0.0);
        if self.enable_srh {
            let (rs, dn, dp) = srh_recombination(n, p, mat);
            r += rs;
            dr_dn += dn;
            dr_dp += dp;
        }
        if self.enable_auger {
            let (ra, dn, dp) = auger_recombination(n, p, mat);
            r += ra;
            dr_dn += dn;
            dr_dp += dp;
        }
        (r, dr_dn, dr_dp)
    }
}
