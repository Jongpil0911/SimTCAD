//! Pluggable sparse linear solver trait and pure-Rust `faer` direct LU implementation
//! with symbolic factorization caching across Newton iterations.

use std::collections::HashMap;
use thiserror::Error;

use faer::linalg::solvers::Solve;
use faer::mat::Mat;
use faer::sparse::linalg::solvers::{Lu, SymbolicLu};
use faer::sparse::{SparseColMatRef, SymbolicSparseColMatRef};

#[derive(Debug, Error)]
pub enum LinearSolveError {
    #[error("sparse symbolic factorization failed: {0}")]
    Symbolic(String),
    #[error("sparse numeric LU factorization failed: {0}")]
    Numeric(String),
    #[error("external linear solver callback failed with code {0}")]
    External(i32),
    #[error("invalid matrix dimensions: {0}")]
    InvalidMatrix(String),
}

/// Immutable CSC sparsity pattern + fast (row, col) -> value index lookup.
#[derive(Debug, Clone)]
pub struct CscPattern {
    pub nrows: usize,
    pub ncols: usize,
    pub col_ptrs: Vec<usize>,
    pub row_indices: Vec<usize>,
    /// Pattern version/ID for symbolic factorization cache validation.
    pub id: u64,
}

impl CscPattern {
    /// Build a sorted, deduplicated CSC pattern from (row, col) pairs.
    /// Also returns a lookup map `(row, col) -> nnz_index`.
    pub fn from_entries(
        nrows: usize,
        ncols: usize,
        entries: &[(usize, usize)],
        id: u64,
    ) -> (Self, HashMap<(usize, usize), usize>) {
        let mut cols: Vec<Vec<usize>> = vec![Vec::new(); ncols];
        for &(r, c) in entries {
            cols[c].push(r);
        }
        let mut col_ptrs = Vec::with_capacity(ncols + 1);
        let mut row_indices = Vec::new();
        let mut lookup = HashMap::with_capacity(entries.len());
        col_ptrs.push(0);
        for (c, rows) in cols.iter_mut().enumerate() {
            rows.sort_unstable();
            rows.dedup();
            for &r in rows.iter() {
                let idx = row_indices.len();
                row_indices.push(r);
                lookup.insert((r, c), idx);
            }
            col_ptrs.push(row_indices.len());
        }
        (
            Self {
                nrows,
                ncols,
                col_ptrs,
                row_indices,
                id,
            },
            lookup,
        )
    }

    #[inline]
    pub fn nnz(&self) -> usize {
        self.row_indices.len()
    }
}

/// Pluggable sparse linear solver trait.
///
/// Implementations may be pure-Rust (`FaerLuSolver`) or thin FFI wrappers around
/// C/Fortran/GPU solvers (UMFPACK, MKL PARDISO, cuDSS) via `CallbackLinearSolver`.
pub trait LinearSolver: Send {
    fn solve(
        &mut self,
        pattern: &CscPattern,
        values: &[f64],
        rhs: &[f64],
    ) -> Result<Vec<f64>, LinearSolveError>;
}

/// Pure-Rust sparse direct LU solver powered by `faer`, caching symbolic factorization
/// for each fixed sparsity pattern.
pub struct FaerLuSolver {
    cached_id: Option<u64>,
    cached_nrows: usize,
    cached_nnz: usize,
    symbolic: Option<SymbolicLu<usize>>,
}

impl Default for FaerLuSolver {
    fn default() -> Self {
        Self::new()
    }
}

impl FaerLuSolver {
    pub fn new() -> Self {
        Self {
            cached_id: None,
            cached_nrows: 0,
            cached_nnz: 0,
            symbolic: None,
        }
    }
}

impl LinearSolver for FaerLuSolver {
    fn solve(
        &mut self,
        pattern: &CscPattern,
        values: &[f64],
        rhs: &[f64],
    ) -> Result<Vec<f64>, LinearSolveError> {
        let n = pattern.nrows;
        if n != pattern.ncols || rhs.len() != n || values.len() != pattern.nnz() {
            return Err(LinearSolveError::InvalidMatrix(format!(
                "n={}x{}, rhs={}, values={}, nnz={}",
                pattern.nrows,
                pattern.ncols,
                rhs.len(),
                values.len(),
                pattern.nnz()
            )));
        }

        let sym_mat = SymbolicSparseColMatRef::new_checked(
            n,
            n,
            &pattern.col_ptrs,
            None,
            &pattern.row_indices,
        );

        let need_symbolic = self.symbolic.is_none()
            || self.cached_id != Some(pattern.id)
            || self.cached_nrows != n
            || self.cached_nnz != pattern.nnz();

        if need_symbolic {
            let sym = SymbolicLu::try_new(sym_mat)
                .map_err(|e| LinearSolveError::Symbolic(format!("{e:?}")))?;
            self.symbolic = Some(sym);
            self.cached_id = Some(pattern.id);
            self.cached_nrows = n;
            self.cached_nnz = pattern.nnz();
        }

        let sym_cloned = self.symbolic.as_ref().unwrap().clone();
        let mat = SparseColMatRef::new(sym_mat, values);
        let lu = Lu::try_new_with_symbolic(sym_cloned, mat)
            .map_err(|e| LinearSolveError::Numeric(format!("{e:?}")))?;

        let mut x = Mat::<f64>::from_fn(n, 1, |i, _| rhs[i]);
        lu.solve_in_place(x.as_mut());

        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            out.push(x[(i, 0)]);
        }
        Ok(out)
    }
}

/// Type alias for an external C/FFI sparse linear solver callback (e.g. UMFPACK / PARDISO).
pub type ExternalSolveFn = Box<
    dyn FnMut(usize, &[usize], &[usize], &[f64], &[f64], &mut [f64]) -> i32 + Send,
>;

/// Adapter wrapping an external C/FFI direct or iterative solver callback.
pub struct CallbackLinearSolver {
    callback: ExternalSolveFn,
}

impl CallbackLinearSolver {
    pub fn new(callback: ExternalSolveFn) -> Self {
        Self { callback }
    }
}

impl LinearSolver for CallbackLinearSolver {
    fn solve(
        &mut self,
        pattern: &CscPattern,
        values: &[f64],
        rhs: &[f64],
    ) -> Result<Vec<f64>, LinearSolveError> {
        let mut out = vec![0.0_f64; pattern.nrows];
        let rc = (self.callback)(
            pattern.nrows,
            &pattern.col_ptrs,
            &pattern.row_indices,
            values,
            rhs,
            &mut out,
        );
        if rc != 0 {
            return Err(LinearSolveError::External(rc));
        }
        Ok(out)
    }
}
