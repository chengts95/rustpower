//! Shared Box-MCP mode enums, scalar classification, and dense `k x k` Schur-complement LU.

use nalgebra::{DMatrix, DVector};

use super::model::{LocalPvSpec, PreparedRemoteGroup};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LocalPvMode {
    Pv,
    QMin,
    QMax,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RemoteMode {
    Regulating,
    AtMin,
    AtMax,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BoxBranch {
    Lower,
    #[default]
    Interior,
    Upper,
}

#[derive(Clone, Copy, Debug)]
pub struct BoxEvaluation {
    pub branch: BoxBranch,
    pub phi: f64,
    pub d_actuator: f64,
    pub d_sensor: f64,
    pub lower_gap: f64,
    pub upper_gap: f64,
}

/// For l <= u, mid(a,b,c) = b + [a-b]+ - [b-c]+. Positive gaps point
/// into their respective saturated half-spaces. At equality choose the bound
/// (upper first). Evaluate the selected term directly to avoid cancellation.
#[inline]
pub fn evaluate_box_mcp(m: f64, x: f64, x_star: f64, l: f64, u: f64, gamma: f64) -> BoxEvaluation {
    let (a, b, c) = (m - u, gamma * (x - x_star), m - l);
    let (branch, phi, d_actuator, d_sensor) = if b <= a {
        (BoxBranch::Upper, a, 1.0, 0.0)
    } else if b >= c {
        (BoxBranch::Lower, c, 1.0, 0.0)
    } else {
        (BoxBranch::Interior, b, 0.0, gamma)
    };
    BoxEvaluation {
        branch,
        phi,
        d_actuator,
        d_sensor,
        lower_gap: b - c,
        upper_gap: a - b,
    }
}

impl BoxBranch {
    pub(crate) fn local(self, prev: LocalPvMode, allow_release: bool) -> LocalPvMode {
        match self {
            Self::Upper => LocalPvMode::QMax,
            Self::Lower => LocalPvMode::QMin,
            Self::Interior if allow_release => LocalPvMode::Pv,
            Self::Interior => prev,
        }
    }

    pub(crate) fn limit(self, lo: f64, hi: f64) -> (bool, f64) {
        match self {
            Self::Interior => (true, 0.0),
            Self::Lower => (false, lo),
            Self::Upper => (false, hi),
        }
    }
}

/// Box-MCP classification for a local PV bus:
/// `Phi = mid(Q_g - Q_max, gamma * (|V| - V_set), Q_g - Q_min)`.
#[inline]
pub(crate) fn classify_local_pv(
    q_gen: f64,
    v_mag: f64,
    spec: &LocalPvSpec,
    gamma: f64,
    prev_mode: LocalPvMode,
    allow_release: bool,
) -> LocalPvMode {
    let mut br = evaluate_box_mcp(
        q_gen,
        v_mag,
        spec.v_set_pu,
        spec.q_min_pu,
        spec.q_max_pu,
        gamma,
    )
    .branch;
    if spec.q_max_pu > spec.q_min_pu
        && matches!(
            (prev_mode, br),
            (LocalPvMode::QMin, BoxBranch::Upper) | (LocalPvMode::QMax, BoxBranch::Lower)
        )
    {
        br = BoxBranch::Interior;
    }
    br.local(prev_mode, allow_release)
}

/// Use an inward derivative at a clamped endpoint only if no member is
/// strictly interior. Injections and U must use the same member slopes.
pub(crate) fn remote_slopes(grp: &PreparedRemoteGroup, lam: f64) -> impl Iterator<Item = f64> + '_ {
    let inward = !grp.members.iter().any(|m| m.is_unsaturated(lam, 0.));
    grp.members.iter().map(move |m| {
        let raw = m.q0_pu + m.alpha * lam;
        if m.is_unsaturated(lam, 0.) || (inward && raw >= m.q_min_pu && raw <= m.q_max_pu) {
            m.alpha
        } else {
            0.
        }
    })
}

/// Emit sparse `(row, val)` entries for a remote voltage control group's border column `U_m`.
pub(crate) fn fill_remote_u_col_sparse(
    grp: &PreparedRemoteGroup,
    mode: RemoteMode,
    lam: f64,
    n_active: usize,
    u_out: &mut Vec<(usize, f64)>,
) -> bool {
    if mode != RemoteMode::Regulating {
        return false;
    }
    let start = u_out.len();
    for (m, slope) in grp.members.iter().zip(remote_slopes(grp, lam)) {
        if slope != 0. {
            u_out.push((n_active + m.perm_bus, -slope));
        }
    }
    u_out.len() > start
}

/// Factor once, including the damped normal equations if S is numerically
/// rank deficient. The pivot test is relative to the matrix scale.
pub(crate) struct SchurFactor {
    lu: nalgebra::LU<f64, nalgebra::Dyn, nalgebra::Dyn>,
    transpose: Option<DMatrix<f64>>,
}

impl SchurFactor {
    pub fn new(s: &DMatrix<f64>, damping: f64) -> Option<Self> {
        Self::factor(s, Some(damping))
    }

    /// A singular child block cannot supply a Schur equivalence certificate.
    pub(crate) fn factor(s: &DMatrix<f64>, fallback: Option<f64>) -> Option<Self> {
        if !s.iter().all(|v| v.is_finite()) {
            return None;
        }
        let lu = s.clone().lu();
        let tol = f64::EPSILON * s.nrows() as f64 * s.amax();
        if lu
            .lu_internal()
            .diagonal()
            .iter()
            .all(|p| p.is_finite() && p.abs() > tol)
        {
            return Some(Self {
                lu,
                transpose: None,
            });
        }
        let damping = fallback?;
        let st = s.transpose();
        let mut normal = &st * s;
        for i in 0..s.nrows() {
            normal[(i, i)] += damping;
        }
        let lu = normal.lu();
        lu.is_invertible().then_some(Self {
            lu,
            transpose: Some(st),
        })
    }

    pub fn solve(&self, rhs: &DVector<f64>) -> Option<DVector<f64>> {
        let mut x = match &self.transpose {
            Some(st) => st * rhs,
            None => rhs.clone(),
        };
        (self.lu.solve_mut(&mut x) && x.iter().all(|v| v.is_finite())).then_some(x)
    }
}

/// Returns (solution, used_damped_fallback).
pub(crate) fn solve_dense_schur(
    schur_s: &DMatrix<f64>,
    schur_rhs: &DVector<f64>,
    damping: f64,
) -> Option<(DVector<f64>, bool)> {
    let factor = SchurFactor::new(schur_s, damping)?;
    Some((factor.solve(schur_rhs)?, factor.transpose.is_some()))
}
