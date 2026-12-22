//! Spectra of the physical system [J0 U; W C], excluding the CPF arclength row.
use super::{BorderTable, MatrixWorkspace};
use crate::basic::solver::Solve;
use nalgebra::{DMatrix, DVector};
use nalgebra_sparse::{CooMatrix, CscMatrix};

#[derive(Clone, Copy, Debug, Default)]
pub struct SpectralDiagnostics {
    pub sigma_min_j0: Option<f64>,
    pub sigma_min_s: Option<f64>,
    pub sigma_min_augmented: Option<f64>,
}

// Storage crossover only. The branch equations are independent of this choice.
const DENSE_LIMIT: usize = 800;

fn factor<S: Solve + Default>(a: &CscMatrix<f64>) -> Option<S> {
    let mut solver = S::default();
    let n = a.nrows();
    solver
        .solve(
            &mut a.col_offsets().to_vec(),
            &mut a.row_indices().to_vec(),
            &mut a.values().to_vec(),
            &mut vec![0.; n],
            n,
        )
        .ok()?;
    Some(solver)
}

/// Inverse iteration on A^-T A^-1. Normalize between solves to avoid
/// squaring the magnitude of a near-singular inverse. KLU reuses its LU.
/// Solvers without transpose support factor the transpose once.
fn inverse_sigma<S: Solve + Default>(a: &CscMatrix<f64>, solver: &mut S) -> Option<f64> {
    let n = a.nrows();
    let mut transposed: Option<S> = None;
    let mut v = DVector::from_fn(n, |i, _| ((i + 1) as f64).sin());
    v.normalize_mut();
    let mut sigma = None;
    for _ in 0..128 {
        let mut y = v.clone();
        solver.resolve(y.as_mut_slice()).ok()?;
        let norm = y.normalize_mut();
        if !norm.is_finite() || norm == 0. {
            return None;
        }
        sigma = Some(norm.recip());
        if let Some(t) = transposed.as_mut() {
            t.resolve(y.as_mut_slice()).ok()?;
        } else {
            let mut z = y.clone();
            if solver.resolve_transpose(z.as_mut_slice()).is_ok() {
                y = z;
            } else {
                let mut t = factor::<S>(&a.transpose())?;
                t.resolve(y.as_mut_slice()).ok()?;
                transposed = Some(t);
            }
        }
        let norm = y.normalize_mut();
        if !norm.is_finite() || norm == 0. {
            return None;
        }
        if (&y - &v).norm() <= f64::EPSILON.sqrt() {
            break;
        }
        v = y;
    }
    sigma
}

#[cfg(test)]
thread_local! {
    pub(crate) static DENSE_SVDS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn dense_sigma(a: DMatrix<f64>) -> Option<f64> {
    if a.nrows() == 0 || !a.iter().all(|x| x.is_finite()) {
        return None;
    }
    #[cfg(test)]
    DENSE_SVDS.set(DENSE_SVDS.get() + 1);
    Some(a.svd(false, false).singular_values.min())
}

fn sigma<S: Solve + Default>(a: &CscMatrix<f64>) -> Option<f64> {
    if a.nrows() <= DENSE_LIMIT {
        return dense_sigma(DMatrix::from(a));
    }
    inverse_sigma(a, &mut factor::<S>(a)?)
}

/// Read the already assembled matrix without disturbing the tangent factorization.
/// NativeGlobal stores the physical borders directly. Schur stores them in ports.
pub(crate) fn diagnostics<S: Solve + Default + Send + Sync + 'static>(
    ws: &MatrixWorkspace<S>,
    n: usize,
    k: usize,
    ports: Option<&BorderTable>,
) -> SpectralDiagnostics {
    diagnostics_with_s(ws, n, k, ports, None)
}

/// For an event, reuse the exact incident Schur matrix. The event path
/// never refactors J0 for diagnostics. Large J0-only estimates are optional.
pub(crate) fn diagnostics_with_s<S: Solve + Default + Send + Sync + 'static>(
    ws: &MatrixWorkspace<S>,
    n: usize,
    k: usize,
    ports: Option<&BorderTable>,
    incident: Option<&DMatrix<f64>>,
) -> SpectralDiagnostics {
    let mut j = CooMatrix::new(n, n);
    let mut aug = CooMatrix::new(n + k, n + k);
    let mut u = DMatrix::zeros(n, k);
    let mut w = vec![Vec::new(); k];
    let mut s = DMatrix::zeros(k, k);
    let mut push = |r: usize, c: usize, x: f64| {
        if r >= n + k || c >= n + k {
            return;
        }
        aug.push(r, c, x);
        if r < n && c < n {
            j.push(r, c, x);
        } else if r < n {
            u[(r, c - n)] += x;
        } else if c < n {
            w[r - n].push((c, x));
        } else {
            s[(r - n, c - n)] += x;
        }
    };
    for c in 0..if ports.is_some() { n } else { n + k } {
        for p in ws.col_ptrs[c]..ws.col_ptrs[c + 1] {
            let r = ws.row_indices[p];
            if ports.is_none() || r < n {
                push(r, c, ws.j_values[p]);
            }
        }
    }
    if let Some(border) = ports {
        for (i, b) in border.ports()[..k].iter().enumerate() {
            for &(r, x) in &b.u_col {
                push(r, n + i, x);
            }
            for &(c, x) in &b.w_row {
                push(n + i, c, x);
            }
            for &(c, x) in &b.c_row {
                push(n + i, n + c, x);
            }
        }
    }
    let j = CscMatrix::from(&j);
    let mut result = SpectralDiagnostics::default();
    if let Some(pre) = incident {
        if n <= DENSE_LIMIT {
            result.sigma_min_j0 = dense_sigma(DMatrix::from(&j));
        }
        result.sigma_min_s = dense_sigma(pre.clone());
        result.sigma_min_augmented = if k == 0 {
            result.sigma_min_j0
        } else {
            sigma::<S>(&CscMatrix::from(&aug))
        };
        return result;
    }
    let solved = if n <= DENSE_LIMIT {
        let a = DMatrix::from(&j);
        result.sigma_min_j0 = dense_sigma(a.clone());
        n == 0 || k == 0 || a.lu().solve_mut(&mut u)
    } else if let Some(mut lu) = factor::<S>(&j) {
        result.sigma_min_j0 = inverse_sigma(&j, &mut lu);
        k == 0 || lu.resolve_multi(u.as_mut_slice(), k).is_ok()
    } else {
        false
    };
    result.sigma_min_augmented = if k == 0 {
        result.sigma_min_j0
    } else {
        sigma::<S>(&CscMatrix::from(&aug))
    };
    if solved && k > 0 {
        for (i, row) in w.iter().enumerate() {
            for &(r, x) in row {
                for c in 0..k {
                    s[(i, c)] -= x * u[(r, c)];
                }
            }
        }
        result.sigma_min_s = dense_sigma(s);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::basic::solver::DefaultSolver;
    #[test]
    fn nonnormal_inverse_iteration_and_distinct_spectra() {
        let mut a = CooMatrix::new(2, 2);
        a.push(0, 0, 1.);
        a.push(0, 1, 9.);
        a.push(1, 1, 1.);
        let a = CscMatrix::from(&a);
        let estimated = inverse_sigma(&a, &mut factor::<DefaultSolver>(&a).unwrap()).unwrap();
        assert!((estimated - dense_sigma(DMatrix::from(&a)).unwrap()).abs() < 1e-12);
        let mut ws =
            MatrixWorkspace::<DefaultSolver>::from_grid(&crate::kron_ecs::HostGrid::empty(0, 100.));
        ws.col_ptrs = vec![0, 2, 4];
        ws.row_indices = vec![0, 1, 0, 1];
        ws.j_values = vec![2., 1., 1., 2.];
        let d = diagnostics(&ws, 1, 1, None);
        assert_eq!(d.sigma_min_j0, Some(2.));
        assert_eq!(d.sigma_min_s, Some(1.5));
        assert!((d.sigma_min_augmented.unwrap() - 1.).abs() < 1e-12);
    }
}
