//! Stable C ABI for SimTCAD (`libsimtcad`).
//!
//! No physics is duplicated in C; every call delegates directly to `simtcad-core`.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::ffi::{c_char, c_void, CStr, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;
use std::slice;

use simtcad_core::{
    build_mosfet_2d, build_pn_diode_2d, CallbackLinearSolver, Contact, ContactKind, DeviceSolver2D,
    MaterialParams, Mesh2D, MobilityKind, SolverConfig, SolverResult, VERSION,
};

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::new("").unwrap());
}

fn set_last_error(msg: impl Into<String>) {
    let s = msg.into().replace('\0', " ");
    LAST_ERROR.with(|cell| {
        *cell.borrow_mut() = CString::new(s).unwrap_or_else(|_| CString::new("error").unwrap());
    });
}

fn clear_last_error() {
    LAST_ERROR.with(|cell| {
        *cell.borrow_mut() = CString::new("").unwrap();
    });
}

/// Return codes for SimTCAD C API functions.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimTcadStatus {
    Ok = 0,
    ErrNullPtr = 1,
    ErrInvalidArg = 2,
    ErrSolveFailed = 3,
    ErrInternal = 4,
}

/// Mobility model selector.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimTcadMobility {
    Constant = 0,
    CaugheyThomas = 1,
    Canali = 2,
}

/// Contact kind selector.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimTcadContactKind {
    Ohmic = 0,
    Gate = 1,
}

/// C-compatible material parameter struct.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SimTcadMaterialParams {
    pub t: f64,
    pub eps_si_rel: f64,
    pub eps_ox_rel: f64,
    pub ni: f64,
    pub eg: f64,
    pub chi_si: f64,
    pub mu_n0: f64,
    pub mu_p0: f64,
    pub mu_n_min: f64,
    pub mu_n_max: f64,
    pub nref_n: f64,
    pub alpha_n: f64,
    pub mu_p_min: f64,
    pub mu_p_max: f64,
    pub nref_p: f64,
    pub alpha_p: f64,
    pub vsat_n: f64,
    pub vsat_p: f64,
    pub beta_n: f64,
    pub beta_p: f64,
    pub tau_n: f64,
    pub tau_p: f64,
    pub c_n: f64,
    pub c_p: f64,
}

impl From<MaterialParams> for SimTcadMaterialParams {
    fn from(m: MaterialParams) -> Self {
        Self {
            t: m.t,
            eps_si_rel: m.eps_si_rel,
            eps_ox_rel: m.eps_ox_rel,
            ni: m.ni,
            eg: m.eg,
            chi_si: m.chi_si,
            mu_n0: m.mu_n0,
            mu_p0: m.mu_p0,
            mu_n_min: m.mu_n_min,
            mu_n_max: m.mu_n_max,
            nref_n: m.nref_n,
            alpha_n: m.alpha_n,
            mu_p_min: m.mu_p_min,
            mu_p_max: m.mu_p_max,
            nref_p: m.nref_p,
            alpha_p: m.alpha_p,
            vsat_n: m.vsat_n,
            vsat_p: m.vsat_p,
            beta_n: m.beta_n,
            beta_p: m.beta_p,
            tau_n: m.tau_n,
            tau_p: m.tau_p,
            c_n: m.c_n,
            c_p: m.c_p,
        }
    }
}

impl From<SimTcadMaterialParams> for MaterialParams {
    fn from(m: SimTcadMaterialParams) -> Self {
        Self {
            t: m.t,
            eps_si_rel: m.eps_si_rel,
            eps_ox_rel: m.eps_ox_rel,
            ni: m.ni,
            eg: m.eg,
            chi_si: m.chi_si,
            mu_n0: m.mu_n0,
            mu_p0: m.mu_p0,
            mu_n_min: m.mu_n_min,
            mu_n_max: m.mu_n_max,
            nref_n: m.nref_n,
            alpha_n: m.alpha_n,
            mu_p_min: m.mu_p_min,
            mu_p_max: m.mu_p_max,
            nref_p: m.nref_p,
            alpha_p: m.alpha_p,
            vsat_n: m.vsat_n,
            vsat_p: m.vsat_p,
            beta_n: m.beta_n,
            beta_p: m.beta_p,
            tau_n: m.tau_n,
            tau_p: m.tau_p,
            c_n: m.c_n,
            c_p: m.c_p,
        }
    }
}

/// C-compatible solver configuration struct.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SimTcadSolverConfig {
    pub mobility_model: SimTcadMobility,
    pub enable_srh: bool,
    pub enable_auger: bool,
    pub max_newton_iter: usize,
    pub psi_tol: f64,
    pub rel_carrier_tol: f64,
    pub res_tol: f64,
    pub max_psi_step_vt: f64,
}

impl From<SimTcadSolverConfig> for SolverConfig {
    fn from(c: SimTcadSolverConfig) -> Self {
        let mobility_model = match c.mobility_model {
            SimTcadMobility::Constant => MobilityKind::Constant,
            SimTcadMobility::CaugheyThomas => MobilityKind::CaugheyThomas,
            SimTcadMobility::Canali => MobilityKind::Canali,
        };
        Self {
            mobility_model,
            enable_srh: c.enable_srh,
            enable_auger: c.enable_auger,
            max_newton_iter: c.max_newton_iter,
            psi_tol: c.psi_tol,
            rel_carrier_tol: c.rel_carrier_tol,
            res_tol: c.res_tol,
            max_psi_step_vt: c.max_psi_step_vt,
        }
    }
}

/// Optional external C sparse linear solver callback (CSC format).
/// Return 0 on success, non-zero error code on failure.
pub type SimTcadLinearSolveCb = extern "C" fn(
    user_data: *mut c_void,
    n: usize,
    col_ptrs: *const usize,
    row_indices: *const usize,
    values: *const f64,
    rhs: *const f64,
    out_x: *mut f64,
) -> i32;

/// Opaque 2D mesh handle.
pub struct SimTcadMesh {
    inner: Mesh2D,
}

/// Opaque 2D device solver handle.
pub struct SimTcadSolver {
    inner: DeviceSolver2D,
}

/// Opaque DC simulation result handle.
pub struct SimTcadResult {
    inner: SolverResult,
}

static VERSION_CSTR: &[u8] = b"0.1.0\0";

/// Return null-terminated SimTCAD library version string.
#[no_mangle]
pub extern "C" fn simtcad_version() -> *const c_char {
    let _ = VERSION;
    VERSION_CSTR.as_ptr() as *const c_char
}

/// Return thread-local last error message (empty string if last call succeeded).
#[no_mangle]
pub extern "C" fn simtcad_last_error() -> *const c_char {
    LAST_ERROR.with(|cell| cell.borrow().as_ptr())
}

/// Return default Silicon/SiO2 material parameters at 300 K.
#[no_mangle]
pub extern "C" fn simtcad_material_default() -> SimTcadMaterialParams {
    MaterialParams::default().into()
}

/// Return default solver configuration.
#[no_mangle]
pub extern "C" fn simtcad_config_default() -> SimTcadSolverConfig {
    let c = SolverConfig::default();
    SimTcadSolverConfig {
        mobility_model: SimTcadMobility::CaugheyThomas,
        enable_srh: c.enable_srh,
        enable_auger: c.enable_auger,
        max_newton_iter: c.max_newton_iter,
        psi_tol: c.psi_tol,
        rel_carrier_tol: c.rel_carrier_tol,
        res_tol: c.res_tol,
        max_psi_step_vt: c.max_psi_step_vt,
    }
}

/// Construct a 2D mesh from raw C arrays.
#[no_mangle]
pub unsafe extern "C" fn simtcad_mesh_from_arrays(
    x: *const f64,
    nx: usize,
    y: *const f64,
    ny: usize,
    cell_region: *const i32,
    net_doping: *const f64,
    total_doping: *const f64,
    width_cm: f64,
    out_mesh: *mut *mut SimTcadMesh,
) -> SimTcadStatus {
    clear_last_error();
    if x.is_null()
        || y.is_null()
        || cell_region.is_null()
        || net_doping.is_null()
        || total_doping.is_null()
        || out_mesh.is_null()
    {
        set_last_error("null pointer passed to simtcad_mesh_from_arrays");
        return SimTcadStatus::ErrNullPtr;
    }
    if nx < 2 || ny < 2 || width_cm <= 0.0 {
        set_last_error("invalid mesh dimensions or width");
        return SimTcadStatus::ErrInvalidArg;
    }
    let mesh = Mesh2D {
        x: slice::from_raw_parts(x, nx).to_vec(),
        y: slice::from_raw_parts(y, ny).to_vec(),
        cell_region: slice::from_raw_parts(cell_region, (nx - 1) * (ny - 1)).to_vec(),
        net_doping: slice::from_raw_parts(net_doping, nx * ny).to_vec(),
        total_doping: slice::from_raw_parts(total_doping, nx * ny).to_vec(),
        contacts: BTreeMap::new(),
        width: width_cm,
    };
    *out_mesh = Box::into_raw(Box::new(SimTcadMesh { inner: mesh }));
    SimTcadStatus::Ok
}

/// Add a boundary contact to a mesh.
#[no_mangle]
pub unsafe extern "C" fn simtcad_mesh_add_contact(
    mesh: *mut SimTcadMesh,
    name: *const c_char,
    kind: SimTcadContactKind,
    node_indices: *const usize,
    n_indices: usize,
    workfunction_shift: f64,
) -> SimTcadStatus {
    clear_last_error();
    if mesh.is_null() || name.is_null() || (node_indices.is_null() && n_indices > 0) {
        set_last_error("null pointer passed to simtcad_mesh_add_contact");
        return SimTcadStatus::ErrNullPtr;
    }
    let Ok(name_str) = CStr::from_ptr(name).to_str() else {
        set_last_error("contact name is not valid UTF-8");
        return SimTcadStatus::ErrInvalidArg;
    };
    let m = &mut (*mesh).inner;
    let indices = if n_indices == 0 {
        Vec::new()
    } else {
        slice::from_raw_parts(node_indices, n_indices).to_vec()
    };
    let n_nodes = m.n_nodes();
    if indices.iter().any(|&idx| idx >= n_nodes) {
        set_last_error("contact node index out of range");
        return SimTcadStatus::ErrInvalidArg;
    }
    let ckind = match kind {
        SimTcadContactKind::Ohmic => ContactKind::Ohmic,
        SimTcadContactKind::Gate => ContactKind::Gate,
    };
    m.contacts.insert(
        name_str.to_string(),
        Contact {
            name: name_str.to_string(),
            kind: ckind,
            node_indices: indices,
            workfunction_shift,
        },
    );
    SimTcadStatus::Ok
}

/// Build the standard 2D Silicon PN diode mesh.
#[no_mangle]
pub unsafe extern "C" fn simtcad_mesh_build_pn_diode(
    length_um: f64,
    height_um: f64,
    junction_um: f64,
    na: f64,
    nd: f64,
    nx_half: usize,
    ny: usize,
    grade_junction: f64,
    width_cm: f64,
    out_mesh: *mut *mut SimTcadMesh,
) -> SimTcadStatus {
    clear_last_error();
    if out_mesh.is_null() {
        set_last_error("out_mesh is null");
        return SimTcadStatus::ErrNullPtr;
    }
    if nx_half < 2 || ny < 2 {
        set_last_error("nx_half and ny must be >= 2");
        return SimTcadStatus::ErrInvalidArg;
    }
    let mesh = build_pn_diode_2d(
        length_um,
        height_um,
        junction_um,
        na,
        nd,
        nx_half,
        ny,
        grade_junction,
        width_cm,
    );
    *out_mesh = Box::into_raw(Box::new(SimTcadMesh { inner: mesh }));
    SimTcadStatus::Ok
}

/// Build the standard 2D planar n-MOSFET mesh.
#[no_mangle]
pub unsafe extern "C" fn simtcad_mesh_build_mosfet(
    l_gate_um: f64,
    l_sd_um: f64,
    h_si_um: f64,
    t_ox_nm: f64,
    xj_um: f64,
    na_sub: f64,
    nd_sd: f64,
    workfunction_shift: f64,
    width_cm: f64,
    nx_sd: usize,
    nx_ch: usize,
    ny_si_surf: usize,
    ny_si_bulk: usize,
    ny_ox: usize,
    gaussian_doping: bool,
    out_mesh: *mut *mut SimTcadMesh,
) -> SimTcadStatus {
    clear_last_error();
    if out_mesh.is_null() {
        set_last_error("out_mesh is null");
        return SimTcadStatus::ErrNullPtr;
    }
    let mesh = build_mosfet_2d(
        l_gate_um,
        l_sd_um,
        h_si_um,
        t_ox_nm,
        xj_um,
        na_sub,
        nd_sd,
        workfunction_shift,
        width_cm,
        nx_sd,
        nx_ch,
        ny_si_surf,
        ny_si_bulk,
        ny_ox,
        gaussian_doping,
    );
    *out_mesh = Box::into_raw(Box::new(SimTcadMesh { inner: mesh }));
    SimTcadStatus::Ok
}

#[no_mangle]
pub unsafe extern "C" fn simtcad_mesh_nx(mesh: *const SimTcadMesh) -> usize {
    if mesh.is_null() { 0 } else { (*mesh).inner.nx() }
}

#[no_mangle]
pub unsafe extern "C" fn simtcad_mesh_ny(mesh: *const SimTcadMesh) -> usize {
    if mesh.is_null() { 0 } else { (*mesh).inner.ny() }
}

#[no_mangle]
pub unsafe extern "C" fn simtcad_mesh_n_nodes(mesh: *const SimTcadMesh) -> usize {
    if mesh.is_null() { 0 } else { (*mesh).inner.n_nodes() }
}

#[no_mangle]
pub unsafe extern "C" fn simtcad_mesh_free(mesh: *mut SimTcadMesh) {
    if !mesh.is_null() {
        drop(Box::from_raw(mesh));
    }
}

/// Create a 2D device solver (clones the mesh, so the mesh may be freed independently).
#[no_mangle]
pub unsafe extern "C" fn simtcad_solver_new(
    mesh: *const SimTcadMesh,
    mat: *const SimTcadMaterialParams,
    cfg: *const SimTcadSolverConfig,
    out_solver: *mut *mut SimTcadSolver,
) -> SimTcadStatus {
    clear_last_error();
    if mesh.is_null() || out_solver.is_null() {
        set_last_error("null pointer passed to simtcad_solver_new");
        return SimTcadStatus::ErrNullPtr;
    }
    let m_params = if mat.is_null() {
        MaterialParams::default()
    } else {
        (*mat).into()
    };
    let s_cfg = if cfg.is_null() {
        SolverConfig::default()
    } else {
        (*cfg).into()
    };
    let res = catch_unwind(AssertUnwindSafe(|| {
        DeviceSolver2D::new((*mesh).inner.clone(), m_params, s_cfg)
    }));
    match res {
        Ok(solver) => {
            *out_solver = Box::into_raw(Box::new(SimTcadSolver { inner: solver }));
            SimTcadStatus::Ok
        }
        Err(_) => {
            set_last_error("panic in simtcad_solver_new");
            SimTcadStatus::ErrInternal
        }
    }
}

/// Create a 2D device solver using an external C sparse linear solver callback (e.g. UMFPACK/PARDISO).
#[no_mangle]
pub unsafe extern "C" fn simtcad_solver_new_with_linsolver(
    mesh: *const SimTcadMesh,
    mat: *const SimTcadMaterialParams,
    cfg: *const SimTcadSolverConfig,
    cb: SimTcadLinearSolveCb,
    user_data: *mut c_void,
    out_solver: *mut *mut SimTcadSolver,
) -> SimTcadStatus {
    clear_last_error();
    if mesh.is_null() || out_solver.is_null() {
        set_last_error("null pointer passed to simtcad_solver_new_with_linsolver");
        return SimTcadStatus::ErrNullPtr;
    }
    let m_params = if mat.is_null() {
        MaterialParams::default()
    } else {
        (*mat).into()
    };
    let s_cfg = if cfg.is_null() {
        SolverConfig::default()
    } else {
        (*cfg).into()
    };
    let ud_addr = user_data as usize;
    let make_cb = move || {
        Box::new(CallbackLinearSolver::new(Box::new(
            move |n, col_ptrs, row_indices, values, rhs, out_x| {
                cb(
                    ud_addr as *mut c_void,
                    n,
                    col_ptrs.as_ptr(),
                    row_indices.as_ptr(),
                    values.as_ptr(),
                    rhs.as_ptr(),
                    out_x.as_mut_ptr(),
                )
            },
        )))
    };
    let solver = DeviceSolver2D::with_linear_solvers(
        (*mesh).inner.clone(),
        m_params,
        s_cfg,
        make_cb(),
        make_cb(),
    );
    *out_solver = Box::into_raw(Box::new(SimTcadSolver { inner: solver }));
    SimTcadStatus::Ok
}

#[no_mangle]
pub unsafe extern "C" fn simtcad_solver_free(solver: *mut SimTcadSolver) {
    if !solver.is_null() {
        drop(Box::from_raw(solver));
    }
}

unsafe fn parse_biases(
    names: *const *const c_char,
    values: *const f64,
    n_biases: usize,
) -> Result<BTreeMap<String, f64>, SimTcadStatus> {
    let mut map = BTreeMap::new();
    if n_biases == 0 {
        return Ok(map);
    }
    if names.is_null() || values.is_null() {
        set_last_error("null bias names or values array");
        return Err(SimTcadStatus::ErrNullPtr);
    }
    let name_slice = slice::from_raw_parts(names, n_biases);
    let val_slice = slice::from_raw_parts(values, n_biases);
    for i in 0..n_biases {
        if name_slice[i].is_null() {
            set_last_error("null contact name in bias array");
            return Err(SimTcadStatus::ErrNullPtr);
        }
        let Ok(s) = CStr::from_ptr(name_slice[i]).to_str() else {
            set_last_error("invalid UTF-8 contact name");
            return Err(SimTcadStatus::ErrInvalidArg);
        };
        map.insert(s.to_string(), val_slice[i]);
    }
    Ok(map)
}

/// Solve thermal equilibrium Poisson equation.
#[no_mangle]
pub unsafe extern "C" fn simtcad_solver_solve_equilibrium(
    solver: *mut SimTcadSolver,
    out_result: *mut *mut SimTcadResult,
) -> SimTcadStatus {
    clear_last_error();
    if solver.is_null() || out_result.is_null() {
        set_last_error("null pointer passed to simtcad_solver_solve_equilibrium");
        return SimTcadStatus::ErrNullPtr;
    }
    match (*solver).inner.solve_equilibrium(None) {
        Ok(res) => {
            *out_result = Box::into_raw(Box::new(SimTcadResult { inner: res }));
            SimTcadStatus::Ok
        }
        Err(e) => {
            set_last_error(e.to_string());
            SimTcadStatus::ErrSolveFailed
        }
    }
}

/// Solve coupled Poisson + Drift-Diffusion at a single bias point.
#[no_mangle]
pub unsafe extern "C" fn simtcad_solver_solve_bias(
    solver: *mut SimTcadSolver,
    contact_names: *const *const c_char,
    bias_values: *const f64,
    n_biases: usize,
    out_result: *mut *mut SimTcadResult,
) -> SimTcadStatus {
    clear_last_error();
    if solver.is_null() || out_result.is_null() {
        set_last_error("null pointer passed to simtcad_solver_solve_bias");
        return SimTcadStatus::ErrNullPtr;
    }
    let biases = match parse_biases(contact_names, bias_values, n_biases) {
        Ok(b) => b,
        Err(st) => return st,
    };
    match (*solver).inner.solve_bias(&biases) {
        Ok(res) => {
            *out_result = Box::into_raw(Box::new(SimTcadResult { inner: res }));
            SimTcadStatus::Ok
        }
        Err(e) => {
            set_last_error(e.to_string());
            SimTcadStatus::ErrSolveFailed
        }
    }
}

/// Sweep a single terminal across `n_values` bias points using continuation.
/// `out_results` must point to a caller-allocated array of `n_values` `SimTcadResult*` pointers.
#[no_mangle]
pub unsafe extern "C" fn simtcad_solver_sweep_bias(
    solver: *mut SimTcadSolver,
    terminal: *const c_char,
    values: *const f64,
    n_values: usize,
    fixed_names: *const *const c_char,
    fixed_values: *const f64,
    n_fixed: usize,
    reset_equilibrium: bool,
    out_results: *mut *mut SimTcadResult,
) -> SimTcadStatus {
    clear_last_error();
    if solver.is_null() || terminal.is_null() || values.is_null() || out_results.is_null() {
        set_last_error("null pointer passed to simtcad_solver_sweep_bias");
        return SimTcadStatus::ErrNullPtr;
    }
    let Ok(term_str) = CStr::from_ptr(terminal).to_str() else {
        set_last_error("terminal name is not valid UTF-8");
        return SimTcadStatus::ErrInvalidArg;
    };
    let fixed = match parse_biases(fixed_names, fixed_values, n_fixed) {
        Ok(b) => b,
        Err(st) => return st,
    };
    let vals = slice::from_raw_parts(values, n_values);
    let fixed_opt = if n_fixed == 0 { None } else { Some(&fixed) };
    match (*solver)
        .inner
        .sweep_bias(term_str, vals, fixed_opt, reset_equilibrium)
    {
        Ok(results) => {
            let out_slice = slice::from_raw_parts_mut(out_results, n_values);
            for (i, r) in results.into_iter().enumerate() {
                out_slice[i] = Box::into_raw(Box::new(SimTcadResult { inner: r }));
            }
            SimTcadStatus::Ok
        }
        Err(e) => {
            set_last_error(e.to_string());
            SimTcadStatus::ErrSolveFailed
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn simtcad_result_converged(res: *const SimTcadResult) -> bool {
    if res.is_null() { false } else { (*res).inner.converged }
}

#[no_mangle]
pub unsafe extern "C" fn simtcad_result_iterations(res: *const SimTcadResult) -> usize {
    if res.is_null() { 0 } else { (*res).inner.iterations }
}

#[no_mangle]
pub unsafe extern "C" fn simtcad_result_residual_norm(res: *const SimTcadResult) -> f64 {
    if res.is_null() { f64::NAN } else { (*res).inner.residual_norm }
}

/// Get contact current [A] by contact name.
#[no_mangle]
pub unsafe extern "C" fn simtcad_result_current(
    res: *const SimTcadResult,
    contact_name: *const c_char,
    out_current: *mut f64,
) -> SimTcadStatus {
    clear_last_error();
    if res.is_null() || contact_name.is_null() || out_current.is_null() {
        set_last_error("null pointer passed to simtcad_result_current");
        return SimTcadStatus::ErrNullPtr;
    }
    let Ok(name) = CStr::from_ptr(contact_name).to_str() else {
        set_last_error("invalid UTF-8 contact name");
        return SimTcadStatus::ErrInvalidArg;
    };
    match (*res).inner.currents.get(name) {
        Some(&val) => {
            *out_current = val;
            SimTcadStatus::Ok
        }
        None => {
            set_last_error(format!("contact '{name}' not found"));
            SimTcadStatus::ErrInvalidArg
        }
    }
}

/// Direct read-only pointer to flattened potential array `psi` (length `nx * ny`).
#[no_mangle]
pub unsafe extern "C" fn simtcad_result_psi(
    res: *const SimTcadResult,
    out_len: *mut usize,
) -> *const f64 {
    if res.is_null() {
        return ptr::null();
    }
    let v = &(*res).inner.psi;
    if !out_len.is_null() {
        *out_len = v.len();
    }
    v.as_ptr()
}

/// Direct read-only pointer to flattened electron density array `n` (length `nx * ny`).
#[no_mangle]
pub unsafe extern "C" fn simtcad_result_n(
    res: *const SimTcadResult,
    out_len: *mut usize,
) -> *const f64 {
    if res.is_null() {
        return ptr::null();
    }
    let v = &(*res).inner.n;
    if !out_len.is_null() {
        *out_len = v.len();
    }
    v.as_ptr()
}

/// Direct read-only pointer to flattened hole density array `p` (length `nx * ny`).
#[no_mangle]
pub unsafe extern "C" fn simtcad_result_p(
    res: *const SimTcadResult,
    out_len: *mut usize,
) -> *const f64 {
    if res.is_null() {
        return ptr::null();
    }
    let v = &(*res).inner.p;
    if !out_len.is_null() {
        *out_len = v.len();
    }
    v.as_ptr()
}

#[no_mangle]
pub unsafe extern "C" fn simtcad_result_free(res: *mut SimTcadResult) {
    if !res.is_null() {
        drop(Box::from_raw(res));
    }
}
