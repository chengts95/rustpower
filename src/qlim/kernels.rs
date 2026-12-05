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
    let a = q_gen - spec.q_max_pu; // <= c always
    let b = gamma * (v_mag - spec.v_set_pu);
    let c = q_gen - spec.q_min_pu;
    let candidate = if b <= a {
        LocalPvMode::QMax
    } else if b >= c {
        LocalPvMode::QMin
    } else {
        LocalPvMode::Pv
    };
    if !allow_release && prev_mode != LocalPvMode::Pv && candidate == LocalPvMode::Pv {
        prev_mode
    } else {
        candidate
    }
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
    let eps = 1e-12;
    let mut any_unsat = false;
    for m in &grp.members {
        if m.is_unsaturated(lam, eps) {
            u_out.push((n_active + m.perm_bus, -m.alpha));
            any_unsat = true;
        }
    }
    if !any_unsat {
        for m in &grp.members {
            let raw = m.q0_pu + m.alpha * lam;
            if raw >= m.q_min_pu - 1e-9 && raw <= m.q_max_pu + 1e-9 {
                u_out.push((n_active + m.perm_bus, -m.alpha));
                any_unsat = true;
            }
        }
    }
    any_unsat
}

/// Solve the dense `k x k` Schur-complement system `S * delta_u = rhs`.
/// Returns `(delta_u, used_damped_fallback)`.
pub(crate) fn solve_dense_schur(
    schur_s: &DMatrix<f64>,
    schur_rhs: &DVector<f64>,
    damping: f64,
) -> Option<(DVector<f64>, bool)> {
    if let Some(du) = schur_s.clone().lu().solve(schur_rhs) {
        return Some((du, false));
    }
    let k = schur_s.nrows();
    let mut damped = schur_s.transpose() * schur_s;
    for d in 0..k {
        damped[(d, d)] += damping;
    }
    let rhs_n = schur_s.transpose() * schur_rhs;
    damped.lu().solve(&rhs_n).map(|du| (du, true))
}
