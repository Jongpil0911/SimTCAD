//! Physical constants and Silicon / SiO2 material parameters (CGS-cm-V-s units).

/// Elementary charge [C]
pub const Q_E: f64 = 1.602_176_634e-19;
/// Boltzmann constant [J/K]
pub const K_B: f64 = 1.380_649e-23;
/// Vacuum permittivity [F/cm]
pub const EPS_0: f64 = 8.854_187_812_8e-14;

/// Semiconductor and insulator material parameters at temperature `t`.
#[derive(Debug, Clone, Copy)]
pub struct MaterialParams {
    pub t: f64,
    pub eps_si_rel: f64,
    pub eps_ox_rel: f64,
    pub ni: f64,
    pub eg: f64,
    pub chi_si: f64,
    // Constant baseline mobilities
    pub mu_n0: f64,
    pub mu_p0: f64,
    // Caughey-Thomas doping-dependent mobility parameters (Si, 300 K)
    pub mu_n_min: f64,
    pub mu_n_max: f64,
    pub nref_n: f64,
    pub alpha_n: f64,
    pub mu_p_min: f64,
    pub mu_p_max: f64,
    pub nref_p: f64,
    pub alpha_p: f64,
    // Canali high-field velocity saturation parameters (Si, 300 K)
    pub vsat_n: f64,
    pub vsat_p: f64,
    pub beta_n: f64,
    pub beta_p: f64,
    // SRH recombination lifetimes [s]
    pub tau_n: f64,
    pub tau_p: f64,
    // Auger recombination coefficients [cm^6/s]
    pub c_n: f64,
    pub c_p: f64,
}

impl Default for MaterialParams {
    fn default() -> Self {
        Self {
            t: 300.0,
            eps_si_rel: 11.7,
            eps_ox_rel: 3.9,
            ni: 1.0e10,
            eg: 1.12,
            chi_si: 4.05,
            mu_n0: 1000.0,
            mu_p0: 400.0,
            mu_n_min: 55.24,
            mu_n_max: 1429.23,
            nref_n: 1.072e17,
            alpha_n: 0.733,
            mu_p_min: 49.7,
            mu_p_max: 479.37,
            nref_p: 1.606e17,
            alpha_p: 0.70,
            vsat_n: 1.07e7,
            vsat_p: 8.37e6,
            beta_n: 1.109,
            beta_p: 1.213,
            tau_n: 1.0e-7,
            tau_p: 1.0e-7,
            c_n: 2.8e-31,
            c_p: 9.9e-32,
        }
    }
}

impl MaterialParams {
    /// Thermal voltage k_B * T / q [V].
    #[inline]
    pub fn v_t(&self) -> f64 {
        K_B * self.t / Q_E
    }

    /// Silicon permittivity [F/cm].
    #[inline]
    pub fn eps_si(&self) -> f64 {
        self.eps_si_rel * EPS_0
    }

    /// SiO2 permittivity [F/cm].
    #[inline]
    pub fn eps_ox(&self) -> f64 {
        self.eps_ox_rel * EPS_0
    }
}
