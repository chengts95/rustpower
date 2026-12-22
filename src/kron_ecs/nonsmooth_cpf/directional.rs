//! Oriented complementary pivot systems. All matrices here have order <= 8.
use super::EventKind::{self, AmbiguousDirection, DegenerateEvent};
use nalgebra::{DMatrix as Mat, DVector as VecD};

#[derive(Debug, Clone)]
pub struct Direction {
    pub matrix: Mat<f64>,
    pub delta: VecD<f64>,
    pub eta: VecD<f64>,
    pub w: VecD<f64>,
    pub chart: VecD<f64>,
    pub ratio: f64,
    pub loading_rate: f64,
    pub residual: f64,
}

fn minor(m: &Mat<f64>, set: &[usize]) -> Mat<f64> {
    Mat::from_fn(set.len(), set.len(), |i, j| m[(set[i], set[j])])
}
fn signed_log(m: Mat<f64>) -> Option<(f64, f64)> {
    let tol = f64::EPSILON * m.nrows() as f64 * m.amax().max(1.);
    let lu = m.lu();
    let mut sign = lu.p().determinant::<f64>();
    let mut log = 0.;
    for &p in lu.lu_internal().diagonal().iter() {
        if !p.is_finite() || p.abs() <= tol {
            return None;
        }
        sign *= p.signum();
        log += p.abs().ln();
    }
    Some((sign, log))
}

/// Incoming loading is oriented to increase. Normalize by a^T(delta*l - (M-I)eta)=1.
/// Hence l=1+a^T(M-I)eta and w=M eta-delta*l.
pub fn solve_direction(m: &Mat<f64>, d: &VecD<f64>, tol: f64) -> Result<Direction, EventKind> {
    let n = d.len();
    if !(1..=8).contains(&n)
        || m.shape() != (n, n)
        || !d.iter().chain(m.iter()).all(|x| x.is_finite())
        || d.max() <= tol
    {
        return Err(DegenerateEvent);
    }
    if n == 1 {
        let mu = m[(0, 0)];
        if mu.abs() <= tol {
            return Err(DegenerateEvent);
        }
        return Ok(Direction {
            matrix: m.clone(),
            delta: d.clone(),
            eta: d.clone(),
            w: VecD::zeros(1),
            chart: d.map(|x| 1. / x),
            ratio: mu,
            loading_rate: mu,
            residual: 0.,
        });
    }
    let b = m - Mat::identity(n, n);
    let mut axes = vec![d.map(|x| x.max(0.))];
    for i in 0..n {
        if d[i] > tol {
            axes.push(VecD::from_fn(n, |j, _| f64::from(i == j)))
        }
    }
    // Nonnegative charts preserve orientation on the incoming cone. Prefer
    // strong monotonicity, then reciprocal condition number.
    let (a, ma, _, _) = axes
        .into_iter()
        .filter_map(|mut a| {
            a /= a.dot(d);
            let ma = m - d * (a.transpose() * &b);
            // Exact 1-norm condition number of this tiny chart (order <= 8).
            let inv = ma.clone().full_piv_lu().try_inverse()?;
            let norm = |a: &Mat<f64>| a.abs().row_sum().max();
            let rcond = (norm(&ma) * norm(&inv)).recip();
            let margin = (&ma + ma.transpose()).symmetric_eigen().eigenvalues.min();
            (rcond > tol && (a.dot(d) - 1.).abs() <= tol).then_some((a, ma, margin > tol, rcond))
        })
        .max_by(|x, y| x.2.cmp(&y.2).then(x.3.total_cmp(&y.3)))
        .ok_or(DegenerateEvent)?;
    let mut solution = None;
    let mut degenerate = false;
    // Empty support would require -delta >= 0, already excluded above.
    for mask in 1..1usize << n {
        let active: Vec<_> = (0..n).filter(|&j| mask & (1 << j) != 0).collect();
        let aa = minor(&ma, &active);
        let rhs = VecD::from_iterator(active.len(), active.iter().map(|&i| d[i]));
        let Some(z) = aa.clone().lu().solve(&rhs) else {
            // A singular consistent support cannot certify an isolated direction.
            // Project onto the orthogonal complement of the column space.
            let qr = aa.col_piv_qr();
            let rank = qr
                .r()
                .diagonal()
                .iter()
                .take_while(|x| x.abs() > tol)
                .count();
            let mut y = rhs;
            qr.q_tr_mul(&mut y);
            if y.iter().skip(rank).all(|x| x.abs() <= tol) {
                degenerate = true
            }
            continue;
        };
        let mut eta = VecD::zeros(n);
        for (&i, &v) in active.iter().zip(z.iter()) {
            eta[i] = v
        }
        let w = &ma * &eta - d;
        if eta.min() < -tol || w.min() < -tol {
            continue;
        }
        let rate = 1. + a.dot(&(&b * &eta));
        let residual = (&w - m * &eta + d * rate)
            .amax()
            .max(eta.zip_map(&w, f64::min).amax())
            .max((&aa * z - rhs).amax());
        if residual > tol || !residual.is_finite() {
            continue;
        }
        if active.iter().any(|&i| eta[i] <= tol) || (0..n).any(|i| eta[i] <= tol && w[i] <= tol) {
            degenerate = true;
            continue;
        }
        let (s, l) = signed_log(minor(m, &active)).ok_or(DegenerateEvent)?;
        let (t, k) = signed_log(aa).ok_or(DegenerateEvent)?;
        let ratio = s * t * (l - k).exp();
        if !ratio.is_finite() || (ratio - rate).abs() > tol * (1. + rate.abs()) {
            return Err(DegenerateEvent);
        }
        if solution.is_some() {
            return Err(AmbiguousDirection);
        }
        solution = Some(Direction {
            matrix: m.clone(),
            delta: d.clone(),
            eta,
            w,
            chart: a.clone(),
            ratio,
            loading_rate: rate,
            residual,
        });
    }
    if degenerate {
        return Err(DegenerateEvent);
    }
    solution.ok_or(DegenerateEvent)
}
