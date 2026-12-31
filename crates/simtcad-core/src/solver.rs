//! 2D Finite-Volume (Box-Integration) coupled Poisson + Drift-Diffusion device solver.
//!
//! Numerically matches the Python reference oracle (`simtcad.device.solver2d.DeviceSolver2D`)
//! while precomputing the exact CSC sparsity pattern, parallelizing edge/node physics evaluation
//! via `rayon` with deterministic reduction, and caching symbolic sparse LU factorizations.

use std::collections::BTreeMap;
use std::time::Instant;

use rayon::prelude::*;
use thiserror::Error;

use crate::constants::{MaterialParams, Q_E};
use crate::hetero::{
    BandEdgeModel, DynamicChargeModel, HomojunctionBandEdge, NoDynamicCharge, NoPolarization,
    PolarizationModel,
};
use crate::linsolve::{CscPattern, FaerLuSolver, LinearSolveError, LinearSolver};
use crate::mesh::{ContactKind, Mesh2D, RegionType};
use crate::physics::{
    bernoulli, sg_edge_flux, MobilityKind, MobilityModel, RecombinationModel, SgEdgeFlux,
    StandardRecombination,
};

#[derive(Debug, Error)]
pub enum SolverError {
    #[error("linear solver error: {0}")]
    LinearSolve(#[from] LinearSolveError),
    #[error("invalid configuration: {0}")]
    InvalidConfig(String),
}

/// Numerical and physical model options for `DeviceSolver2D`.
#[derive(Debug, Clone)]
pub struct SolverConfig {
    pub mobility_model: MobilityKind,
    pub enable_srh: bool,
    pub enable_auger: bool,
    pub max_newton_iter: usize,
    pub psi_tol: f64,
    pub rel_carrier_tol: f64,
    pub res_tol: f64,
    pub max_psi_step_vt: f64,
}

impl Default for SolverConfig {
    fn default() -> Self {
        Self {
            mobility_model: MobilityKind::CaugheyThomas,
            enable_srh: true,
            enable_auger: false,
            max_newton_iter: 60,
            psi_tol: 1e-8,
            rel_carrier_tol: 1e-6,
            res_tol: 1e-10,
            max_psi_step_vt: 6.0,
        }
    }
}

/// Cumulative timing and iteration statistics for benchmarking.
#[derive(Debug, Default, Clone, Copy)]
pub struct SolverStats {
    pub linear_solve_count: usize,
    pub assembly_time_s: f64,
    pub linear_solve_time_s: f64,
}

/// Solution state at a single DC bias point.
#[derive(Debug, Clone)]
pub struct SolverResult {
    pub biases: BTreeMap<String, f64>,
    pub nx: usize,
    pub ny: usize,
    /// Electrostatic potential [V], flattened (ny * nx).
    pub psi: Vec<f64>,
    /// Electron concentration [cm^-3], flattened (ny * nx).
    pub n: Vec<f64>,
    /// Hole concentration [cm^-3], flattened (ny * nx).
    pub p: Vec<f64>,
    /// Contact currents [A] (scaled by `mesh.width`).
    pub currents: BTreeMap<String, f64>,
    pub converged: bool,
    pub iterations: usize,
    pub residual_norm: f64,
}

const NO_SLOT: usize = usize::MAX;

/// Precomputed CSC value-array slot indices for a Poisson edge (u, v).
#[derive(Debug, Clone, Copy)]
struct PoisEdgeSlots {
    uu: usize,
    vv: usize,
    uv: usize,
    vu: usize,
}

/// Precomputed CSC value-array slot indices for a semiconductor edge (eu, ev).
#[derive(Debug, Clone, Copy)]
struct SiEdgeSlots {
    // Electron continuity row eu_n, ev_n
    n_eu_pu: usize,
    n_eu_pv: usize,
    n_ev_pu: usize,
    n_ev_pv: usize,
    n_eu_nu: usize,
    n_eu_nv: usize,
    n_ev_nu: usize,
    n_ev_nv: usize,
    // Hole continuity row eu_p, ev_p
    p_eu_pu: usize,
    p_eu_pv: usize,
    p_ev_pu: usize,
    p_ev_pv: usize,
    p_eu_pu_c: usize,
    p_eu_pv_c: usize,
    p_ev_pu_c: usize,
    p_ev_pv_c: usize,
}

/// Precomputed CSC value-array slot indices for a semiconductor node.
#[derive(Debug, Clone, Copy)]
struct SiNodeSlots {
    pois_n: usize,
    pois_p: usize,
    rec_nn: usize,
    rec_np: usize,
    rec_pn: usize,
    rec_pp: usize,
}

/// Coupled 2D FVM Poisson + Drift-Diffusion solver.
pub struct DeviceSolver2D {
    pub mesh: Mesh2D,
    pub mat: MaterialParams,
    pub config: SolverConfig,

    n_nodes: usize,
    is_si: Vec<bool>,
    vol_si: Vec<f64>,
    net_dop: Vec<f64>,

    // All mesh edges (for Poisson)
    edge_u: Vec<usize>,
    edge_v: Vec<usize>,
    edge_pois_coeff: Vec<f64>,

    // Semiconductor edges (for continuity)
    si_edge_u: Vec<usize>,
    si_edge_v: Vec<usize>,
    si_edge_eu_si: Vec<usize>,
    si_edge_ev_si: Vec<usize>,
    si_edge_d: Vec<f64>,
    si_edge_w: Vec<f64>,
    mu_n_low: Vec<f64>,
    mu_p_low: Vec<f64>,

    // Silicon node mapping
    si_nodes: Vec<usize>,
    n_si: usize,
    n_dof: usize,

    // Scaling & neutrality
    n_scale: f64,
    v_t: f64,
    s_pois: f64,
    s_cont: f64,
    n_eq_neutral: Vec<f64>,
    p_eq_neutral: Vec<f64>,
    psi_eq_neutral: Vec<f64>,

    // Contact masks
    ohmic_node_mask: Vec<bool>,
    psi_dirichlet_mask: Vec<bool>,
    dir_psi_idx: Vec<usize>,
    ohmic_si_idx: Vec<usize>,

    // Precomputed sparsity patterns & slots
    eq_pattern: CscPattern,
    eq_edge_slots: Vec<PoisEdgeSlots>,
    eq_diag_slots: Vec<usize>,
    eq_dir_slots: Vec<usize>,

    dd_pattern: CscPattern,
    dd_pois_slots: Vec<PoisEdgeSlots>,
    dd_si_edge_slots: Vec<SiEdgeSlots>,
    dd_si_node_slots: Vec<SiNodeSlots>,
    dd_dir_slots: Vec<usize>,

    // Pluggable physics extension hooks (GaN / heterojunction ready)
    band_edge: Box<dyn BandEdgeModel>,
    polarization: Box<dyn PolarizationModel>,
    dynamic_charge: Box<dyn DynamicChargeModel>,

    // Linear solvers (separate instances so symbolic LU stays cached for both eq and dd)
    eq_linsolver: Box<dyn LinearSolver>,
    dd_linsolver: Box<dyn LinearSolver>,

    // Current state
    pub psi: Vec<f64>,
    pub n: Vec<f64>,
    pub p: Vec<f64>,
    pub initialized: bool,
    pub stats: SolverStats,
}

impl DeviceSolver2D {
    pub fn new(mesh: Mesh2D, mat: MaterialParams, config: SolverConfig) -> Self {
        Self::with_linear_solvers(
            mesh,
            mat,
            config,
            Box::new(FaerLuSolver::new()),
            Box::new(FaerLuSolver::new()),
        )
    }

    pub fn with_linear_solvers(
        mesh: Mesh2D,
        mat: MaterialParams,
        config: SolverConfig,
        eq_linsolver: Box<dyn LinearSolver>,
        dd_linsolver: Box<dyn LinearSolver>,
    ) -> Self {
        let n_nodes = mesh.n_nodes();
        let is_si = mesh.node_is_silicon();
        let vol_si = mesh.silicon_control_volume();
        let net_dop = mesh.net_doping.clone();
        let tot_dop = mesh.total_doping.clone();

        // Build edges
        let nx = mesh.nx();
        let ny = mesh.ny();
        let dx: Vec<f64> = mesh.x.windows(2).map(|w| w[1] - w[0]).collect();
        let dy: Vec<f64> = mesh.y.windows(2).map(|w| w[1] - w[0]).collect();

        let n_edges = ny * (nx - 1) + (ny - 1) * nx;
        let mut edge_u = Vec::with_capacity(n_edges);
        let mut edge_v = Vec::with_capacity(n_edges);
        let mut edge_d = Vec::with_capacity(n_edges);
        let mut edge_eps_w = Vec::with_capacity(n_edges);
        let mut edge_si_w = Vec::with_capacity(n_edges);

        let eps_si = mat.eps_si();
        let eps_ox = mat.eps_ox();

        for iy in 0..ny {
            for ix in 0..(nx - 1) {
                let u = iy * nx + ix;
                let v = iy * nx + (ix + 1);
                let mut ew = 0.0;
                let mut sw = 0.0;
                if iy > 0 {
                    let half_dy = 0.5 * dy[iy - 1];
                    let is_s = mesh.cell_region_at(ix, iy - 1) == RegionType::Silicon as i32;
                    ew += if is_s { eps_si } else { eps_ox } * half_dy;
                    if is_s {
                        sw += half_dy;
                    }
                }
                if iy < ny - 1 {
                    let half_dy = 0.5 * dy[iy];
                    let is_s = mesh.cell_region_at(ix, iy) == RegionType::Silicon as i32;
                    ew += if is_s { eps_si } else { eps_ox } * half_dy;
                    if is_s {
                        sw += half_dy;
                    }
                }
                edge_u.push(u);
                edge_v.push(v);
                edge_d.push(dx[ix]);
                edge_eps_w.push(ew);
                edge_si_w.push(sw);
            }
        }

        for iy in 0..(ny - 1) {
            for ix in 0..nx {
                let u = iy * nx + ix;
                let v = (iy + 1) * nx + ix;
                let mut ew = 0.0;
                let mut sw = 0.0;
                if ix > 0 {
                    let half_dx = 0.5 * dx[ix - 1];
                    let is_s = mesh.cell_region_at(ix - 1, iy) == RegionType::Silicon as i32;
                    ew += if is_s { eps_si } else { eps_ox } * half_dx;
                    if is_s {
                        sw += half_dx;
                    }
                }
                if ix < nx - 1 {
                    let half_dx = 0.5 * dx[ix];
                    let is_s = mesh.cell_region_at(ix, iy) == RegionType::Silicon as i32;
                    ew += if is_s { eps_si } else { eps_ox } * half_dx;
                    if is_s {
                        sw += half_dx;
                    }
                }
                edge_u.push(u);
                edge_v.push(v);
                edge_d.push(dy[iy]);
                edge_eps_w.push(ew);
                edge_si_w.push(sw);
            }
        }

        let edge_pois_coeff: Vec<f64> = edge_eps_w
            .iter()
            .zip(edge_d.iter())
            .map(|(&ew, &d)| ew / d)
            .collect();

        // Silicon node mapping
        let mut si_nodes = Vec::new();
        let mut node_to_si = vec![usize::MAX; n_nodes];
        for (k, &s) in is_si.iter().enumerate() {
            if s {
                node_to_si[k] = si_nodes.len();
                si_nodes.push(k);
            }
        }
        let n_si = si_nodes.len();
        let n_dof = n_nodes + 2 * n_si;

        let mut si_edge_u = Vec::new();
        let mut si_edge_v = Vec::new();
        let mut si_edge_eu_si = Vec::new();
        let mut si_edge_ev_si = Vec::new();
        let mut si_edge_d = Vec::new();
        let mut si_edge_w = Vec::new();
        for e in 0..edge_u.len() {
            if edge_si_w[e] > 0.0 {
                let u = edge_u[e];
                let v = edge_v[e];
                si_edge_u.push(u);
                si_edge_v.push(v);
                si_edge_eu_si.push(node_to_si[u]);
                si_edge_ev_si.push(node_to_si[v]);
                si_edge_d.push(edge_d[e]);
                si_edge_w.push(edge_si_w[e]);
            }
        }

        // Low-field mobility
        let mut mu_n_low = Vec::with_capacity(si_edge_u.len());
        let mut mu_p_low = Vec::with_capacity(si_edge_u.len());
        for e in 0..si_edge_u.len() {
            let n_edge = 0.5 * (tot_dop[si_edge_u[e]] + tot_dop[si_edge_v[e]]);
            let (mn, mp) = config.mobility_model.low_field(n_edge, &mat);
            mu_n_low.push(mn);
            mu_p_low.push(mp);
        }

        // Scaling & neutrality
        let mut max_dop = 1.0e15_f64;
        for &k in &si_nodes {
            max_dop = max_dop.max(net_dop[k].abs());
        }
        let n_scale = max_dop;
        let v_t = mat.v_t();

        let mut si_vols: Vec<f64> = si_nodes.iter().map(|&k| vol_si[k]).collect();
        si_vols.sort_by(|a, b| a.total_cmp(b));
        let vol_ref = if si_vols.is_empty() {
            1.0
        } else if si_vols.len() % 2 == 1 {
            si_vols[si_vols.len() / 2]
        } else {
            0.5 * (si_vols[si_vols.len() / 2 - 1] + si_vols[si_vols.len() / 2])
        };
        let s_pois = 1.0 / (Q_E * n_scale * vol_ref);
        let d_ref = (mat.mu_n0 * v_t).max(1.0);
        let s_cont = 1.0 / (Q_E * d_ref * n_scale);

        let ni = mat.ni;
        let mut n_eq_neutral = vec![0.0_f64; n_nodes];
        let mut p_eq_neutral = vec![0.0_f64; n_nodes];
        let mut psi_eq_neutral = vec![0.0_f64; n_nodes];
        for k in 0..n_nodes {
            let c = net_dop[k];
            let half_c = 0.5 * c;
            let rad = (half_c * half_c + ni * ni).sqrt();
            if c >= 0.0 {
                n_eq_neutral[k] = half_c + rad;
                p_eq_neutral[k] = (ni * ni) / (rad + half_c);
            } else {
                p_eq_neutral[k] = -half_c + rad;
                n_eq_neutral[k] = (ni * ni) / (rad - half_c);
            }
            psi_eq_neutral[k] = v_t * (c / (2.0 * ni)).asinh();
        }

        // Contact masks
        let mut ohmic_node_mask = vec![false; n_nodes];
        let mut gate_node_mask = vec![false; n_nodes];
        for c in mesh.contacts.values() {
            match c.kind {
                ContactKind::Ohmic => {
                    for &idx in &c.node_indices {
                        ohmic_node_mask[idx] = true;
                    }
                }
                ContactKind::Gate => {
                    for &idx in &c.node_indices {
                        gate_node_mask[idx] = true;
                    }
                }
            }
        }
        let psi_dirichlet_mask: Vec<bool> = (0..n_nodes)
            .map(|k| ohmic_node_mask[k] || gate_node_mask[k])
            .collect();
        let dir_psi_idx: Vec<usize> = (0..n_nodes).filter(|&k| psi_dirichlet_mask[k]).collect();
        let ohmic_si_idx: Vec<usize> = (0..n_si)
            .filter(|&i| ohmic_node_mask[si_nodes[i]])
            .collect();

        // Precompute equilibrium Poisson CSC pattern
        let mut eq_entries = Vec::with_capacity(4 * edge_u.len() + n_nodes);
        for e in 0..edge_u.len() {
            let u = edge_u[e];
            let v = edge_v[e];
            if !psi_dirichlet_mask[u] {
                eq_entries.push((u, u));
                eq_entries.push((u, v));
            }
            if !psi_dirichlet_mask[v] {
                eq_entries.push((v, v));
                eq_entries.push((v, u));
            }
        }
        for k in 0..n_nodes {
            eq_entries.push((k, k));
        }
        let (eq_pattern, eq_map) = CscPattern::from_entries(n_nodes, n_nodes, &eq_entries, 1);
        let eq_edge_slots: Vec<PoisEdgeSlots> = (0..edge_u.len())
            .map(|e| {
                let u = edge_u[e];
                let v = edge_v[e];
                PoisEdgeSlots {
                    uu: if psi_dirichlet_mask[u] { NO_SLOT } else { eq_map[&(u, u)] },
                    uv: if psi_dirichlet_mask[u] { NO_SLOT } else { eq_map[&(u, v)] },
                    vv: if psi_dirichlet_mask[v] { NO_SLOT } else { eq_map[&(v, v)] },
                    vu: if psi_dirichlet_mask[v] { NO_SLOT } else { eq_map[&(v, u)] },
                }
            })
            .collect();
        let eq_diag_slots: Vec<usize> = (0..n_nodes)
            .map(|k| if psi_dirichlet_mask[k] { NO_SLOT } else { eq_map[&(k, k)] })
            .collect();
        let eq_dir_slots: Vec<usize> = dir_psi_idx.iter().map(|&k| eq_map[&(k, k)]).collect();

        // Precompute coupled DD CSC pattern
        let off_n = n_nodes;
        let off_p = n_nodes + n_si;
        let mut dir_dof_mask = vec![false; n_dof];
        for &k in &dir_psi_idx {
            dir_dof_mask[k] = true;
        }
        for &i in &ohmic_si_idx {
            dir_dof_mask[off_n + i] = true;
            dir_dof_mask[off_p + i] = true;
        }

        let mut dd_entries =
            Vec::with_capacity(4 * edge_u.len() + 16 * si_edge_u.len() + 6 * n_si + n_dof);
        let push_if_free = |r: usize, c: usize, buf: &mut Vec<(usize, usize)>| {
            if !dir_dof_mask[r] {
                buf.push((r, c));
            }
        };
        for e in 0..edge_u.len() {
            let u = edge_u[e];
            let v = edge_v[e];
            push_if_free(u, u, &mut dd_entries);
            push_if_free(v, v, &mut dd_entries);
            push_if_free(u, v, &mut dd_entries);
            push_if_free(v, u, &mut dd_entries);
        }
        for i in 0..n_si {
            let k = si_nodes[i];
            let rn = off_n + i;
            let rp = off_p + i;
            push_if_free(k, rn, &mut dd_entries);
            push_if_free(k, rp, &mut dd_entries);
            push_if_free(rn, rn, &mut dd_entries);
            push_if_free(rn, rp, &mut dd_entries);
            push_if_free(rp, rn, &mut dd_entries);
            push_if_free(rp, rp, &mut dd_entries);
        }
        for e in 0..si_edge_u.len() {
            let eu = si_edge_u[e];
            let ev = si_edge_v[e];
            let r_eu_n = off_n + si_edge_eu_si[e];
            let r_ev_n = off_n + si_edge_ev_si[e];
            let r_eu_p = off_p + si_edge_eu_si[e];
            let r_ev_p = off_p + si_edge_ev_si[e];
            for &(r, c) in &[
                (r_eu_n, eu),
                (r_eu_n, ev),
                (r_ev_n, eu),
                (r_ev_n, ev),
                (r_eu_n, r_eu_n),
                (r_eu_n, r_ev_n),
                (r_ev_n, r_eu_n),
                (r_ev_n, r_ev_n),
                (r_eu_p, eu),
                (r_eu_p, ev),
                (r_ev_p, eu),
                (r_ev_p, ev),
                (r_eu_p, r_eu_p),
                (r_eu_p, r_ev_p),
                (r_ev_p, r_eu_p),
                (r_ev_p, r_ev_p),
            ] {
                push_if_free(r, c, &mut dd_entries);
            }
        }
        let mut dir_dofs = Vec::new();
        for (d, &is_dir) in dir_dof_mask.iter().enumerate() {
            if is_dir {
                dd_entries.push((d, d));
                dir_dofs.push(d);
            }
        }

        let (dd_pattern, dd_map) = CscPattern::from_entries(n_dof, n_dof, &dd_entries, 2);
        let slot = |r: usize, c: usize| -> usize {
            if dir_dof_mask[r] {
                NO_SLOT
            } else {
                dd_map[&(r, c)]
            }
        };

        let dd_pois_slots: Vec<PoisEdgeSlots> = (0..edge_u.len())
            .map(|e| {
                let u = edge_u[e];
                let v = edge_v[e];
                PoisEdgeSlots {
                    uu: slot(u, u),
                    vv: slot(v, v),
                    uv: slot(u, v),
                    vu: slot(v, u),
                }
            })
            .collect();

        let dd_si_edge_slots: Vec<SiEdgeSlots> = (0..si_edge_u.len())
            .map(|e| {
                let eu = si_edge_u[e];
                let ev = si_edge_v[e];
                let r_eu_n = off_n + si_edge_eu_si[e];
                let r_ev_n = off_n + si_edge_ev_si[e];
                let r_eu_p = off_p + si_edge_eu_si[e];
                let r_ev_p = off_p + si_edge_ev_si[e];
                SiEdgeSlots {
                    n_eu_pu: slot(r_eu_n, eu),
                    n_eu_pv: slot(r_eu_n, ev),
                    n_ev_pu: slot(r_ev_n, eu),
                    n_ev_pv: slot(r_ev_n, ev),
                    n_eu_nu: slot(r_eu_n, r_eu_n),
                    n_eu_nv: slot(r_eu_n, r_ev_n),
                    n_ev_nu: slot(r_ev_n, r_eu_n),
                    n_ev_nv: slot(r_ev_n, r_ev_n),
                    p_eu_pu: slot(r_eu_p, eu),
                    p_eu_pv: slot(r_eu_p, ev),
                    p_ev_pu: slot(r_ev_p, eu),
                    p_ev_pv: slot(r_ev_p, ev),
                    p_eu_pu_c: slot(r_eu_p, r_eu_p),
                    p_eu_pv_c: slot(r_eu_p, r_ev_p),
                    p_ev_pu_c: slot(r_ev_p, r_eu_p),
                    p_ev_pv_c: slot(r_ev_p, r_ev_p),
                }
            })
            .collect();

        let dd_si_node_slots: Vec<SiNodeSlots> = (0..n_si)
            .map(|i| {
                let k = si_nodes[i];
                let rn = off_n + i;
                let rp = off_p + i;
                SiNodeSlots {
                    pois_n: slot(k, rn),
                    pois_p: slot(k, rp),
                    rec_nn: slot(rn, rn),
                    rec_np: slot(rn, rp),
                    rec_pn: slot(rp, rn),
                    rec_pp: slot(rp, rp),
                }
            })
            .collect();

        let dd_dir_slots: Vec<usize> = dir_dofs.iter().map(|&d| dd_map[&(d, d)]).collect();

        Self {
            mesh,
            mat,
            config,
            n_nodes,
            is_si,
            vol_si,
            net_dop,
            edge_u,
            edge_v,
            edge_pois_coeff,
            si_edge_u,
            si_edge_v,
            si_edge_eu_si,
            si_edge_ev_si,
            si_edge_d,
            si_edge_w,
            mu_n_low,
            mu_p_low,
            si_nodes,
            n_si,
            n_dof,
            n_scale,
            v_t,
            s_pois,
            s_cont,
            n_eq_neutral,
            p_eq_neutral,
            psi_eq_neutral,
            ohmic_node_mask,
            psi_dirichlet_mask,
            dir_psi_idx,
            ohmic_si_idx,
            eq_pattern,
            eq_edge_slots,
            eq_diag_slots,
            eq_dir_slots,
            dd_pattern,
            dd_pois_slots,
            dd_si_edge_slots,
            dd_si_node_slots,
            dd_dir_slots,
            band_edge: Box::new(HomojunctionBandEdge),
            polarization: Box::new(NoPolarization),
            dynamic_charge: Box::new(NoDynamicCharge),
            eq_linsolver,
            dd_linsolver,
            psi: vec![0.0; n_nodes],
            n: vec![0.0; n_nodes],
            p: vec![0.0; n_nodes],
            initialized: false,
            stats: SolverStats::default(),
        }
    }

    /// Attach custom heterojunction / GaN physics models.
    pub fn set_hetero_models(
        &mut self,
        band_edge: Box<dyn BandEdgeModel>,
        polarization: Box<dyn PolarizationModel>,
        dynamic_charge: Box<dyn DynamicChargeModel>,
    ) {
        self.band_edge = band_edge;
        self.polarization = polarization;
        self.dynamic_charge = dynamic_charge;
    }

    fn contact_dirichlet_values(
        &self,
        biases: &BTreeMap<String, f64>,
    ) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let mut psi_bc = vec![0.0_f64; self.n_nodes];
        let n_bc = self.n_eq_neutral.clone();
        let p_bc = self.p_eq_neutral.clone();
        for (name, c) in &self.mesh.contacts {
            let vb = biases.get(name).copied().unwrap_or(0.0);
            match c.kind {
                ContactKind::Ohmic => {
                    for &idx in &c.node_indices {
                        psi_bc[idx] = self.psi_eq_neutral[idx] + vb;
                    }
                }
                ContactKind::Gate => {
                    for &idx in &c.node_indices {
                        psi_bc[idx] = vb - c.workfunction_shift;
                    }
                }
            }
        }
        (psi_bc, n_bc, p_bc)
    }

    /// Solve nonlinear Poisson equation at thermal equilibrium to initialize state.
    pub fn solve_equilibrium(
        &mut self,
        biases: Option<&BTreeMap<String, f64>>,
    ) -> Result<SolverResult, SolverError> {
        let zero_biases: BTreeMap<String, f64> = self
            .mesh
            .contacts
            .keys()
            .map(|k| (k.clone(), 0.0))
            .collect();
        let biases = biases.unwrap_or(&zero_biases);
        let (psi_bc, n_bc, p_bc) = self.contact_dirichlet_values(biases);
        let ni = self.mat.ni;
        let vt = self.v_t;

        let mut psi: Vec<f64> = (0..self.n_nodes)
            .map(|k| if self.is_si[k] { self.psi_eq_neutral[k] } else { 0.0 })
            .collect();
        for &k in &self.dir_psi_idx {
            psi[k] = psi_bc[k];
        }

        let mut j_vals = vec![0.0_f64; self.eq_pattern.nnz()];
        let mut f_vec = vec![0.0_f64; self.n_nodes];
        let mut rhs = vec![0.0_f64; self.n_nodes];

        let mut converged = false;
        let mut res_norm = f64::INFINITY;
        let mut it = 0usize;

        for iter in 1..=self.config.max_newton_iter {
            it = iter;
            let t_asm = Instant::now();

            f_vec.fill(0.0);
            j_vals.fill(0.0);

            for e in 0..self.edge_u.len() {
                let u = self.edge_u[e];
                let v = self.edge_v[e];
                let c = self.edge_pois_coeff[e];
                let flux = c * (psi[u] - psi[v]);
                f_vec[u] += flux;
                f_vec[v] -= flux;
                let sl = self.eq_edge_slots[e];
                if sl.uu != NO_SLOT {
                    j_vals[sl.uu] += c;
                    j_vals[sl.uv] -= c;
                }
                if sl.vv != NO_SLOT {
                    j_vals[sl.vv] += c;
                    j_vals[sl.vu] -= c;
                }
            }

            for k in 0..self.n_nodes {
                if self.is_si[k] {
                    let psi_clip = (psi[k] / vt).clamp(-40.0, 40.0);
                    let nk = ni * psi_clip.exp();
                    let pk = ni * (-psi_clip).exp();
                    let q_pol = self.polarization.node_fixed_charge_c_per_cm(k);
                    let rho = Q_E * self.vol_si[k] * (pk - nk + self.net_dop[k]) + q_pol;
                    let drho_dpsi = -Q_E * self.vol_si[k] * (pk + nk) / vt;
                    f_vec[k] -= rho;
                    let ds = self.eq_diag_slots[k];
                    if ds != NO_SLOT {
                        j_vals[ds] -= drho_dpsi;
                    }
                }
            }

            for (i, &k) in self.dir_psi_idx.iter().enumerate() {
                f_vec[k] = psi[k] - psi_bc[k];
                j_vals[self.eq_dir_slots[i]] = 1.0;
            }
            for k in 0..self.n_nodes {
                rhs[k] = -f_vec[k];
            }
            self.stats.assembly_time_s += t_asm.elapsed().as_secs_f64();

            let t_ls = Instant::now();
            self.stats.linear_solve_count += 1;
            let mut dpsi = self.eq_linsolver.solve(&self.eq_pattern, &j_vals, &rhs)?;
            self.stats.linear_solve_time_s += t_ls.elapsed().as_secs_f64();

            let max_abs_dpsi = dpsi.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
            if max_abs_dpsi / vt > 1.0 {
                for v in &mut dpsi {
                    *v = v.signum() * vt * (v.abs() / vt).ln_1p();
                }
            }
            let max_step = dpsi.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));

            for k in 0..self.n_nodes {
                psi[k] += dpsi[k];
            }
            for &k in &self.dir_psi_idx {
                psi[k] = psi_bc[k];
            }

            res_norm = (0..self.n_nodes)
                .filter(|&k| !self.psi_dirichlet_mask[k])
                .fold(0.0_f64, |acc, k| acc.max(f_vec[k].abs()));

            if max_step < self.config.psi_tol {
                converged = true;
                break;
            }
        }

        let mut n = vec![0.0_f64; self.n_nodes];
        let mut p = vec![0.0_f64; self.n_nodes];
        for k in 0..self.n_nodes {
            if self.is_si[k] {
                let psi_clip = (psi[k] / vt).clamp(-45.0, 45.0);
                n[k] = ni * psi_clip.exp();
                p[k] = ni * (-psi_clip).exp();
            }
            if self.ohmic_node_mask[k] {
                n[k] = n_bc[k];
                p[k] = p_bc[k];
            }
        }

        self.psi = psi;
        self.n = n;
        self.p = p;
        self.initialized = true;

        let currents = self.compute_contact_currents(&self.psi, &self.n, &self.p);
        Ok(SolverResult {
            biases: biases.clone(),
            nx: self.mesh.nx(),
            ny: self.mesh.ny(),
            psi: self.psi.clone(),
            n: self.n.clone(),
            p: self.p.clone(),
            currents,
            converged,
            iterations: it,
            residual_norm: res_norm,
        })
    }

    /// Solve coupled 2D Poisson + Drift-Diffusion at a specified terminal bias map.
    pub fn solve_bias(
        &mut self,
        biases: &BTreeMap<String, f64>,
    ) -> Result<SolverResult, SolverError> {
        if !self.initialized {
            self.solve_equilibrium(None)?;
        }

        let (psi_bc, n_bc, p_bc) = self.contact_dirichlet_values(biases);
        let mut psi = self.psi.clone();
        let mut n = self.n.clone();
        let mut p = self.p.clone();

        for &k in &self.dir_psi_idx {
            psi[k] = psi_bc[k];
        }
        for &i in &self.ohmic_si_idx {
            let k = self.si_nodes[i];
            n[k] = n_bc[k];
            p[k] = p_bc[k];
        }

        let vt = self.v_t;
        let ns = self.n_scale;
        let n_nodes = self.n_nodes;
        let n_si = self.n_si;
        let n_dof = self.n_dof;
        let off_n = n_nodes;
        let off_p = n_nodes + n_si;
        let s_pois = self.s_pois;
        let s_cont = self.s_cont;
        let mob = self.config.mobility_model;
        let field_dep = mob.is_field_dependent();
        let rec_model = StandardRecombination {
            enable_srh: self.config.enable_srh,
            enable_auger: self.config.enable_auger,
        };
        let mat = self.mat;

        let mut f_vec = vec![0.0_f64; n_dof];
        let mut rhs = vec![0.0_f64; n_dof];
        let mut j_vals = vec![0.0_f64; self.dd_pattern.nnz()];

        let mut converged = false;
        let mut res_norm = f64::INFINITY;
        let mut it = 0usize;

        // Precompute constant Poisson edge Jacobian coefficient
        let c_sc_factor = vt * s_pois;
        let vt_s_cont = vt * s_cont;
        let ns_s_cont = ns * s_cont;

        for iter in 1..=self.config.max_newton_iter {
            it = iter;
            let t_asm = Instant::now();

            // 1. Parallel evaluation of Scharfetter-Gummel edge fluxes & derivatives (deterministic)
            let edge_fluxes: Vec<SgEdgeFlux> = (0..self.si_edge_u.len())
                .into_par_iter()
                .map(|e| {
                    let eu = self.si_edge_u[e];
                    let ev = self.si_edge_v[e];
                    let ed = self.si_edge_d[e];
                    let ew = self.si_edge_w[e];
                    let (mu_n, mu_p) = if field_dep {
                        let e_mag = (psi[ev] - psi[eu]).abs() / ed;
                        mob.high_field(self.mu_n_low[e], self.mu_p_low[e], e_mag, &mat)
                    } else {
                        (self.mu_n_low[e], self.mu_p_low[e])
                    };
                    let (tn_u, tp_u) = self.band_edge.band_edge_shifts(eu);
                    let (tn_v, tp_v) = self.band_edge.band_edge_shifts(ev);
                    let delta_n = ((psi[ev] + tn_v) - (psi[eu] + tn_u)) / vt;
                    let delta_p = ((psi[ev] - tp_v) - (psi[eu] - tp_u)) / vt;
                    let kn = ew * Q_E * (mu_n * vt) / ed;
                    let kp = ew * Q_E * (mu_p * vt) / ed;
                    sg_edge_flux(delta_n, delta_p, n[eu], n[ev], p[eu], p[ev], kn, kp, vt)
                })
                .collect();

            // 2. Parallel evaluation of recombination & dynamic charge on Si nodes (deterministic)
            let node_phys: Vec<(f64, f64, f64, f64, f64, f64)> = (0..n_si)
                .into_par_iter()
                .map(|i| {
                    let k = self.si_nodes[i];
                    let nk = n[k];
                    let pk = p[k];
                    let (r, dr_dn, dr_dp) = rec_model.rate_and_derivs(nk, pk, &mat);
                    let (extra_q, dq_dn, dq_dp) =
                        self.dynamic_charge.extra_charge_and_derivs(k, nk, pk);
                    (r, dr_dn, dr_dp, extra_q, dq_dn, dq_dp)
                })
                .collect();

            // 3. Deterministic scatter into residual F and pre-indexed CSC Jacobian values
            f_vec.fill(0.0);
            j_vals.fill(0.0);

            // Poisson edges
            for e in 0..self.edge_u.len() {
                let u = self.edge_u[e];
                let v = self.edge_v[e];
                let pc = self.edge_pois_coeff[e];
                let flux = pc * (psi[u] - psi[v]);
                f_vec[u] += flux;
                f_vec[v] -= flux;
                let c_sc = pc * c_sc_factor;
                let sl = self.dd_pois_slots[e];
                if sl.uu != NO_SLOT {
                    j_vals[sl.uu] += c_sc;
                    j_vals[sl.uv] -= c_sc;
                }
                if sl.vv != NO_SLOT {
                    j_vals[sl.vv] += c_sc;
                    j_vals[sl.vu] -= c_sc;
                }
            }

            // Si node Poisson charge + continuity recombination
            for i in 0..n_si {
                let k = self.si_nodes[i];
                let (r, dr_dn, dr_dp, extra_q, dq_dn, dq_dp) = node_phys[i];
                let vol = self.vol_si[k];
                let q_pol = self.polarization.node_fixed_charge_c_per_cm(k);
                f_vec[k] -= Q_E * vol * (p[k] - n[k] + self.net_dop[k] + extra_q) + q_pol;

                let q_vol = Q_E * vol;
                f_vec[off_n + i] -= q_vol * r;
                f_vec[off_p + i] += q_vol * r;

                let sl = self.dd_si_node_slots[i];
                let q_vol_ns_pois = q_vol * ns * s_pois;
                if sl.pois_n != NO_SLOT {
                    j_vals[sl.pois_n] += q_vol_ns_pois * (1.0 - dq_dn);
                    j_vals[sl.pois_p] += q_vol_ns_pois * (-1.0 - dq_dp);
                }
                let rec_sc = q_vol * ns_s_cont;
                if sl.rec_nn != NO_SLOT {
                    j_vals[sl.rec_nn] -= rec_sc * dr_dn;
                    j_vals[sl.rec_np] -= rec_sc * dr_dp;
                }
                if sl.rec_pn != NO_SLOT {
                    j_vals[sl.rec_pn] += rec_sc * dr_dn;
                    j_vals[sl.rec_pp] += rec_sc * dr_dp;
                }
            }

            // Semiconductor continuity edges
            for e in 0..self.si_edge_u.len() {
                let fl = edge_fluxes[e];
                let eu_si = self.si_edge_eu_si[e];
                let ev_si = self.si_edge_ev_si[e];
                f_vec[off_n + eu_si] += fl.in_uv;
                f_vec[off_n + ev_si] -= fl.in_uv;
                f_vec[off_p + eu_si] += fl.ip_uv;
                f_vec[off_p + ev_si] -= fl.ip_uv;

                let sl = self.dd_si_edge_slots[e];
                if sl.n_eu_pu != NO_SLOT {
                    j_vals[sl.n_eu_pu] += fl.din_dpsi_u * vt_s_cont;
                    j_vals[sl.n_eu_pv] += fl.din_dpsi_v * vt_s_cont;
                    j_vals[sl.n_eu_nu] += fl.din_dn_u * ns_s_cont;
                    j_vals[sl.n_eu_nv] += fl.din_dn_v * ns_s_cont;
                }
                if sl.n_ev_pu != NO_SLOT {
                    j_vals[sl.n_ev_pu] -= fl.din_dpsi_u * vt_s_cont;
                    j_vals[sl.n_ev_pv] -= fl.din_dpsi_v * vt_s_cont;
                    j_vals[sl.n_ev_nu] -= fl.din_dn_u * ns_s_cont;
                    j_vals[sl.n_ev_nv] -= fl.din_dn_v * ns_s_cont;
                }
                if sl.p_eu_pu != NO_SLOT {
                    j_vals[sl.p_eu_pu] += fl.dip_dpsi_u * vt_s_cont;
                    j_vals[sl.p_eu_pv] += fl.dip_dpsi_v * vt_s_cont;
                    j_vals[sl.p_eu_pu_c] += fl.dip_dp_u * ns_s_cont;
                    j_vals[sl.p_eu_pv_c] += fl.dip_dp_v * ns_s_cont;
                }
                if sl.p_ev_pu != NO_SLOT {
                    j_vals[sl.p_ev_pu] -= fl.dip_dpsi_u * vt_s_cont;
                    j_vals[sl.p_ev_pv] -= fl.dip_dpsi_v * vt_s_cont;
                    j_vals[sl.p_ev_pu_c] -= fl.dip_dp_u * ns_s_cont;
                    j_vals[sl.p_ev_pv_c] -= fl.dip_dp_v * ns_s_cont;
                }
            }

            // Scale residual blocks
            for k in 0..n_nodes {
                f_vec[k] *= s_pois;
            }
            for i in 0..n_si {
                f_vec[off_n + i] *= s_cont;
                f_vec[off_p + i] *= s_cont;
            }

            // Apply Dirichlet boundary conditions
            for &k in &self.dir_psi_idx {
                f_vec[k] = (psi[k] - psi_bc[k]) / vt;
            }
            for &i in &self.ohmic_si_idx {
                let k = self.si_nodes[i];
                f_vec[off_n + i] = (n[k] - n_bc[k]) / ns;
                f_vec[off_p + i] = (p[k] - p_bc[k]) / ns;
            }
            for &sl in &self.dd_dir_slots {
                j_vals[sl] = 1.0;
            }

            res_norm = f_vec.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
            for d in 0..n_dof {
                rhs[d] = -f_vec[d];
            }
            self.stats.assembly_time_s += t_asm.elapsed().as_secs_f64();

            // 4. Solve linear system J * dx = -F
            let t_ls = Instant::now();
            self.stats.linear_solve_count += 1;
            let dx = self.dd_linsolver.solve(&self.dd_pattern, &j_vals, &rhs)?;
            self.stats.linear_solve_time_s += t_ls.elapsed().as_secs_f64();

            // 5. Damped Newton update (matches Python Bank-Rose / log damping exactly)
            let mut max_dpsi = 0.0_f64;
            for k in 0..n_nodes {
                max_dpsi = max_dpsi.max((dx[k] * vt).abs());
            }
            let max_dpsi_vt = max_dpsi / vt;
            let alpha = if max_dpsi_vt > self.config.max_psi_step_vt {
                self.config.max_psi_step_vt / max_dpsi_vt
            } else {
                1.0
            };

            if max_dpsi_vt > 2.0 {
                for k in 0..n_nodes {
                    let dp_k = dx[k] * vt;
                    psi[k] += dp_k.signum() * vt * (dp_k.abs() / vt).ln_1p();
                }
            } else {
                for k in 0..n_nodes {
                    psi[k] += alpha * dx[k] * vt;
                }
            }

            let mut rel_n = 0.0_f64;
            let mut rel_p = 0.0_f64;
            for i in 0..n_si {
                let k = self.si_nodes[i];
                let dn_k = dx[off_n + i] * ns;
                let dp_k = dx[off_p + i] * ns;
                let n_cand = n[k] + alpha * dn_k;
                let p_cand = p[k] + alpha * dp_k;
                n[k] = if n_cand > 0.0 {
                    n_cand
                } else {
                    (0.1 * n[k]).max(1e-12)
                };
                p[k] = if p_cand > 0.0 {
                    p_cand
                } else {
                    (0.1 * p[k]).max(1e-12)
                };
            }

            for &k in &self.dir_psi_idx {
                psi[k] = psi_bc[k];
            }
            for &i in &self.ohmic_si_idx {
                let k = self.si_nodes[i];
                n[k] = n_bc[k];
                p[k] = p_bc[k];
            }

            for i in 0..n_si {
                let k = self.si_nodes[i];
                let dn_k = dx[off_n + i] * ns;
                let dp_k = dx[off_p + i] * ns;
                rel_n = rel_n.max(dn_k.abs() / n[k].max(1.0));
                rel_p = rel_p.max(dp_k.abs() / p[k].max(1.0));
            }

            if max_dpsi < self.config.psi_tol && rel_n.max(rel_p) < self.config.rel_carrier_tol {
                converged = true;
                break;
            }
        }

        self.psi = psi;
        self.n = n;
        self.p = p;
        let currents = self.compute_contact_currents(&self.psi, &self.n, &self.p);

        Ok(SolverResult {
            biases: biases.clone(),
            nx: self.mesh.nx(),
            ny: self.mesh.ny(),
            psi: self.psi.clone(),
            n: self.n.clone(),
            p: self.p.clone(),
            currents,
            converged,
            iterations: it,
            residual_norm: res_norm,
        })
    }

    /// Quasi-stationary bias ramp on one terminal using continuation from previous state.
    pub fn sweep_bias(
        &mut self,
        terminal: &str,
        values: &[f64],
        fixed_biases: Option<&BTreeMap<String, f64>>,
        reset_equilibrium: bool,
    ) -> Result<Vec<SolverResult>, SolverError> {
        if reset_equilibrium || !self.initialized {
            self.solve_equilibrium(None)?;
        }
        let mut base: BTreeMap<String, f64> = self
            .mesh
            .contacts
            .keys()
            .map(|k| (k.clone(), 0.0))
            .collect();
        if let Some(fb) = fixed_biases {
            for (k, &v) in fb {
                base.insert(k.clone(), v);
            }
        }

        let mut results = Vec::with_capacity(values.len());
        for &val in values {
            let mut biases = base.clone();
            biases.insert(terminal.to_string(), val);
            results.push(self.solve_bias(&biases)?);
        }
        Ok(results)
    }

    fn compute_contact_currents(
        &self,
        psi: &[f64],
        n: &[f64],
        p: &[f64],
    ) -> BTreeMap<String, f64> {
        let vt = self.v_t;
        let mob = self.config.mobility_model;
        let field_dep = mob.is_field_dependent();
        let mat = self.mat;

        let mut node_flux = vec![0.0_f64; self.n_nodes];
        for e in 0..self.si_edge_u.len() {
            let eu = self.si_edge_u[e];
            let ev = self.si_edge_v[e];
            let ed = self.si_edge_d[e];
            let ew = self.si_edge_w[e];
            let (mu_n, mu_p) = if field_dep {
                let e_mag = (psi[ev] - psi[eu]).abs() / ed;
                mob.high_field(self.mu_n_low[e], self.mu_p_low[e], e_mag, &mat)
            } else {
                (self.mu_n_low[e], self.mu_p_low[e])
            };
            let (tn_u, tp_u) = self.band_edge.band_edge_shifts(eu);
            let (tn_v, tp_v) = self.band_edge.band_edge_shifts(ev);
            let delta_n = ((psi[ev] + tn_v) - (psi[eu] + tn_u)) / vt;
            let delta_p = ((psi[ev] - tp_v) - (psi[eu] - tp_u)) / vt;
            let bp_n = bernoulli(delta_n);
            let bm_n = bernoulli(-delta_n);
            let (bp_p, bm_p) = if (delta_p - delta_n).abs() == 0.0 {
                (bp_n, bm_n)
            } else {
                (bernoulli(delta_p), bernoulli(-delta_p))
            };
            let in_uv = (ew * Q_E * mu_n * vt / ed) * (bp_n * n[ev] - bm_n * n[eu]);
            let ip_uv = (ew * Q_E * mu_p * vt / ed) * (bp_p * p[eu] - bm_p * p[ev]);
            let itot = in_uv + ip_uv;
            node_flux[eu] += itot;
            node_flux[ev] -= itot;
        }

        let mut currents = BTreeMap::new();
        for (name, c) in &self.mesh.contacts {
            let val = match c.kind {
                ContactKind::Ohmic => {
                    let s: f64 = c.node_indices.iter().map(|&idx| node_flux[idx]).sum();
                    self.mesh.width * s
                }
                ContactKind::Gate => 0.0,
            };
            currents.insert(name.clone(), val);
        }
        currents
    }
}
