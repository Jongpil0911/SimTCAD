//! PyO3 bindings exposing `simtcad-core` as `simtcad._core`.

use std::collections::{BTreeMap, HashMap};
use std::sync::Mutex;

use numpy::{PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use simtcad_core::{
    Contact, ContactKind, DeviceSolver2D, MaterialParams, Mesh2D, MobilityKind, SolverConfig,
    SolverResult, VERSION,
};

#[pyfunction]
fn version() -> &'static str {
    VERSION
}

#[pyfunction]
fn num_threads() -> usize {
    rayon::current_num_threads()
}

#[pyclass]
struct RustSolverResult {
    inner: SolverResult,
}

#[pymethods]
impl RustSolverResult {
    #[getter]
    fn converged(&self) -> bool {
        self.inner.converged
    }

    #[getter]
    fn iterations(&self) -> usize {
        self.inner.iterations
    }

    #[getter]
    fn residual_norm(&self) -> f64 {
        self.inner.residual_norm
    }

    #[getter]
    fn biases(&self) -> HashMap<String, f64> {
        self.inner
            .biases
            .iter()
            .map(|(k, &v)| (k.clone(), v))
            .collect()
    }

    #[getter]
    fn currents(&self) -> HashMap<String, f64> {
        self.inner
            .currents
            .iter()
            .map(|(k, &v)| (k.clone(), v))
            .collect()
    }

    fn psi<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        PyArray2::from_vec2(py, &reshape_2d(&self.inner.psi, self.inner.ny, self.inner.nx))
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    fn n<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        PyArray2::from_vec2(py, &reshape_2d(&self.inner.n, self.inner.ny, self.inner.nx))
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    fn p<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        PyArray2::from_vec2(py, &reshape_2d(&self.inner.p, self.inner.ny, self.inner.nx))
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }
}

fn reshape_2d(flat: &[f64], ny: usize, nx: usize) -> Vec<Vec<f64>> {
    let mut rows = Vec::with_capacity(ny);
    for iy in 0..ny {
        rows.push(flat[iy * nx..(iy + 1) * nx].to_vec());
    }
    rows
}

fn extract_f64(dict: &Bound<'_, PyDict>, key: &str, default: f64) -> PyResult<f64> {
    match dict.get_item(key)? {
        Some(v) => v.extract::<f64>(),
        None => Ok(default),
    }
}

fn extract_bool(dict: &Bound<'_, PyDict>, key: &str, default: bool) -> PyResult<bool> {
    match dict.get_item(key)? {
        Some(v) => v.extract::<bool>(),
        None => Ok(default),
    }
}

fn extract_usize(dict: &Bound<'_, PyDict>, key: &str, default: usize) -> PyResult<usize> {
    match dict.get_item(key)? {
        Some(v) => v.extract::<usize>(),
        None => Ok(default),
    }
}

#[pyclass]
struct RustSolver2D {
    inner: Mutex<DeviceSolver2D>,
}

#[pymethods]
impl RustSolver2D {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        x: PyReadonlyArray1<'_, f64>,
        y: PyReadonlyArray1<'_, f64>,
        cell_region: PyReadonlyArray2<'_, i32>,
        net_doping: PyReadonlyArray2<'_, f64>,
        total_doping: PyReadonlyArray2<'_, f64>,
        contacts: Vec<(String, String, Vec<usize>, f64)>,
        width: f64,
        mat_dict: &Bound<'_, PyDict>,
        cfg_dict: &Bound<'_, PyDict>,
    ) -> PyResult<Self> {
        let mut c_map = BTreeMap::new();
        for (name, kind_s, indices, wf) in contacts {
            let kind = ContactKind::from_str_kind(&kind_s)
                .ok_or_else(|| PyValueError::new_err(format!("Unknown contact kind: {kind_s}")))?;
            c_map.insert(
                name.clone(),
                Contact {
                    name,
                    kind,
                    node_indices: indices,
                    workfunction_shift: wf,
                },
            );
        }

        let mesh = Mesh2D {
            x: x.as_slice()?.to_vec(),
            y: y.as_slice()?.to_vec(),
            cell_region: cell_region.as_array().iter().copied().collect(),
            net_doping: net_doping.as_array().iter().copied().collect(),
            total_doping: total_doping.as_array().iter().copied().collect(),
            contacts: c_map,
            width,
        };

        let def_m = MaterialParams::default();
        let mat = MaterialParams {
            t: extract_f64(mat_dict, "T", def_m.t)?,
            eps_si_rel: extract_f64(mat_dict, "eps_si_rel", def_m.eps_si_rel)?,
            eps_ox_rel: extract_f64(mat_dict, "eps_ox_rel", def_m.eps_ox_rel)?,
            ni: extract_f64(mat_dict, "ni", def_m.ni)?,
            eg: extract_f64(mat_dict, "Eg", def_m.eg)?,
            chi_si: extract_f64(mat_dict, "chi_si", def_m.chi_si)?,
            mu_n0: extract_f64(mat_dict, "mu_n0", def_m.mu_n0)?,
            mu_p0: extract_f64(mat_dict, "mu_p0", def_m.mu_p0)?,
            mu_n_min: extract_f64(mat_dict, "mu_n_min", def_m.mu_n_min)?,
            mu_n_max: extract_f64(mat_dict, "mu_n_max", def_m.mu_n_max)?,
            nref_n: extract_f64(mat_dict, "Nref_n", def_m.nref_n)?,
            alpha_n: extract_f64(mat_dict, "alpha_n", def_m.alpha_n)?,
            mu_p_min: extract_f64(mat_dict, "mu_p_min", def_m.mu_p_min)?,
            mu_p_max: extract_f64(mat_dict, "mu_p_max", def_m.mu_p_max)?,
            nref_p: extract_f64(mat_dict, "Nref_p", def_m.nref_p)?,
            alpha_p: extract_f64(mat_dict, "alpha_p", def_m.alpha_p)?,
            vsat_n: extract_f64(mat_dict, "vsat_n", def_m.vsat_n)?,
            vsat_p: extract_f64(mat_dict, "vsat_p", def_m.vsat_p)?,
            beta_n: extract_f64(mat_dict, "beta_n", def_m.beta_n)?,
            beta_p: extract_f64(mat_dict, "beta_p", def_m.beta_p)?,
            tau_n: extract_f64(mat_dict, "tau_n", def_m.tau_n)?,
            tau_p: extract_f64(mat_dict, "tau_p", def_m.tau_p)?,
            c_n: extract_f64(mat_dict, "C_n", def_m.c_n)?,
            c_p: extract_f64(mat_dict, "C_p", def_m.c_p)?,
        };

        let def_c = SolverConfig::default();
        let mob_str: String = match cfg_dict.get_item("mobility_model")? {
            Some(v) => v.extract()?,
            None => "caughey_thomas".to_string(),
        };
        let mobility_model = MobilityKind::from_str_kind(&mob_str)
            .ok_or_else(|| PyValueError::new_err(format!("Unknown mobility_model: {mob_str}")))?;
        let cfg = SolverConfig {
            mobility_model,
            enable_srh: extract_bool(cfg_dict, "enable_srh", def_c.enable_srh)?,
            enable_auger: extract_bool(cfg_dict, "enable_auger", def_c.enable_auger)?,
            max_newton_iter: extract_usize(cfg_dict, "max_newton_iter", def_c.max_newton_iter)?,
            psi_tol: extract_f64(cfg_dict, "psi_tol", def_c.psi_tol)?,
            rel_carrier_tol: extract_f64(cfg_dict, "rel_carrier_tol", def_c.rel_carrier_tol)?,
            res_tol: extract_f64(cfg_dict, "res_tol", def_c.res_tol)?,
            max_psi_step_vt: extract_f64(cfg_dict, "max_psi_step_vt", def_c.max_psi_step_vt)?,
        };

        Ok(Self {
            inner: Mutex::new(DeviceSolver2D::new(mesh, mat, cfg)),
        })
    }

    #[pyo3(signature = (biases=None))]
    fn solve_equilibrium(
        &self,
        py: Python<'_>,
        biases: Option<HashMap<String, f64>>,
    ) -> PyResult<RustSolverResult> {
        let bmap = biases.map(|m| m.into_iter().collect::<BTreeMap<_, _>>());
        let res = py
            .allow_threads(|| self.inner.lock().unwrap().solve_equilibrium(bmap.as_ref()))
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(RustSolverResult { inner: res })
    }

    fn solve_bias(
        &self,
        py: Python<'_>,
        biases: HashMap<String, f64>,
    ) -> PyResult<RustSolverResult> {
        let bmap: BTreeMap<_, _> = biases.into_iter().collect();
        let res = py
            .allow_threads(|| self.inner.lock().unwrap().solve_bias(&bmap))
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(RustSolverResult { inner: res })
    }

    #[pyo3(signature = (terminal, values, fixed_biases=None, reset_equilibrium=false))]
    fn sweep_bias(
        &self,
        py: Python<'_>,
        terminal: &str,
        values: Vec<f64>,
        fixed_biases: Option<HashMap<String, f64>>,
        reset_equilibrium: bool,
    ) -> PyResult<Vec<RustSolverResult>> {
        let f_map = fixed_biases.map(|m| m.into_iter().collect::<BTreeMap<_, _>>());
        let results = py
            .allow_threads(|| {
                self.inner
                    .lock()
                    .unwrap()
                    .sweep_bias(terminal, &values, f_map.as_ref(), reset_equilibrium)
            })
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(results
            .into_iter()
            .map(|r| RustSolverResult { inner: r })
            .collect())
    }

    fn stats(&self) -> (usize, f64, f64) {
        let g = self.inner.lock().unwrap();
        (
            g.stats.linear_solve_count,
            g.stats.assembly_time_s,
            g.stats.linear_solve_time_s,
        )
    }
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(version, m)?)?;
    m.add_function(wrap_pyfunction!(num_threads, m)?)?;
    m.add_class::<RustSolver2D>()?;
    m.add_class::<RustSolverResult>()?;
    Ok(())
}
