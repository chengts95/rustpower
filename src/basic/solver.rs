#[cfg(feature = "faer")]
mod faer;
#[cfg(feature = "faer")]
pub use faer::*;

#[cfg(any(feature = "klu", feature = "klu_dyn"))]
mod klu;
#[cfg(any(feature = "klu", feature = "klu_dyn"))]
pub use klu::*;

#[cfg(feature = "rslab")]
mod rslab;
#[cfg(feature = "rslab")]
pub use rslab::*;

#[cfg(feature = "qdldl")]
mod qdldl;
#[cfg(feature = "qdldl")]
pub use qdldl::*;

#[cfg(feature = "qdldl")]
pub type DefaultLmSolver = QDLDLSolver;
#[cfg(not(feature = "qdldl"))]
pub type DefaultLmSolver = DefaultSolver;

#[cfg(all(
    not(feature = "klu"),
    not(feature = "klu_dyn"),
    not(feature = "faer"),
    feature = "rslab"
))]
pub type DefaultSolver = RslabLuSolver;

#[cfg(any(feature = "klu", feature = "klu_dyn"))]
pub type DefaultSolver = KLUSolver;

#[cfg(all(not(feature = "klu"), not(feature = "klu_dyn"), feature = "faer"))]
pub type DefaultSolver = FaerSolver;

#[allow(non_snake_case)]
/// A trait for solving sparse linear systems.
pub trait Solve {
    /// Solves the sparse linear system.
    ///
    /// # Parameters
    ///
    /// * `Ap` - Column pointers of the matrix.
    /// * `Ai` - Row indices of the matrix.
    /// * `Ax` - Non-zero values of the matrix.
    /// * `_b` - Right-hand side vector.
    /// * `_n` - Dimension of the system.
    ///
    /// # Returns
    ///
    /// A result indicating success or failure.
    fn solve(
        &mut self,
        Ap: &mut [usize],
        Ai: &mut [usize],
        Ax: &mut [f64],
        _b: &mut [f64],
        _n: usize,
    ) -> Result<(), &'static str>;

    /// Solve another right-hand side with the most recent factorization.
    /// Backends without reusable numeric factors return an error.
    fn resolve(&mut self, _b: &mut [f64]) -> Result<(), &'static str> {
        Err("linear solver does not retain a reusable factorization")
    }

    /// Solve the transposed system `A^T x = b` with the most recent factorization.
    /// Used by zero-copy fused wavefront Schur in CPF (`(t^T J0^{-1}) U = (J0^{-T} t)^T U`).
    fn resolve_transpose(&mut self, _b: &mut [f64]) -> Result<(), &'static str> {
        Err("linear solver does not support transposed resolve")
    }

    /// Solve `nrhs` column-major right-hand sides stored contiguously in `b`
    /// (`b.len() == n * nrhs`) using the most recent factorization.
    /// Backends with native multi-RHS kernels (e.g. KLU, Faer) override this
    /// to reuse sparse L/U factors across columns in cache / SIMD registers.
    fn resolve_multi(&mut self, b: &mut [f64], nrhs: usize) -> Result<(), &'static str> {
        if nrhs == 0 {
            return Ok(());
        }
        if !b.len().is_multiple_of(nrhs) {
            return Err("multi-RHS buffer length is not divisible by nrhs");
        }
        let n = b.len() / nrhs;
        for col in b.chunks_exact_mut(n) {
            self.resolve(col)?;
        }
        Ok(())
    }

    /// Optional Masked Fused Dual-Sparse Schur evaluation (`S -= W^T J0^{-1} U` without
    /// materializing dense `Z = J0^{-1} U`). Returns `true` if handled by the backend.
    fn factor_schur_fused(
        &mut self,
        _n: usize,
        _u_cols: &[Vec<(usize, f64)>],
        _w_rows: &[Vec<(usize, f64)>],
        _s_row_major: &mut [f64],
    ) -> bool {
        false
    }

    /// Companion single-backsolve recovery `delta0 -= J0^{-1} U * delta_u` after `factor_schur_fused`.
    fn backsolve_schur_fused(&mut self, _n: usize, _delta_u: &[f64], _delta0: &mut [f64]) {}

    fn reset(&mut self);
}
