//! Pure numerical kernels for Box-MCP classification, branch-free conjugate-mirror
//! border assembly, and dense `k x k` Schur-complement linear solves.

use nalgebra::{DMatrix, DVector};
use num_complex::Complex64;

use super::model::{LocalPvSpec, PreparedRemoteGroup, SharedQlimBaseline};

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

/// Box-MCP classification for a coordinated remote voltage control group:
/// `Phi = mid(lambda - lambda_max, gamma * (|V_target| - V_set), lambda - lambda_min)`.
#[inline]
pub(crate) fn classify_remote_group(
    lambda: f64,
    v_target: f64,
    grp: &PreparedRemoteGroup,
    gamma: f64,
) -> (RemoteMode, f64) {
    let a = lambda - grp.lambda_max;
    let b = gamma * (v_target - grp.v_set_pu);
    let c = lambda - grp.lambda_min;
    if b <= a {
        (RemoteMode::AtMax, a)
    } else if b >= c {
        (RemoteMode::AtMin, c)
    } else {
        (RemoteMode::Regulating, b)
    }
}

/// Fill border column `U_g = dF0 / d|V_g|` directly from the pre-permuted `Ybus` column `g`
/// using the branch-free `(pq_ends[g], active_ends[g])` partition slices.
#[allow(clippy::too_many_arguments)]
pub(crate) fn fill_local_pv_u_col(
    base: &SharedQlimBaseline,
    pq_ends: &[usize],
    active_ends: &[usize],
    v: &[Complex64],
    inv_vmag: &[f64],
    s_calc: &[Complex64],
    g_perm: usize,
    u_col: &mut [f64],
) {
    let start = base.y_bus.col_offsets()[g_perm];
    let ri = base.y_bus.row_indices();
    let y = base.y_bus.values();
    let n_active = base.npq + base.npv;
    let pq = pq_ends[g_perm];
    let active = active_ends[g_perm];

    let ek = v[g_perm].re;
    let fk = v[g_perm].im;
    let inv_k = inv_vmag[g_perm];

    for t in 0..pq {
        let p = start + t;
        let i = ri[p];
        let yi = y[p];
        let vi = v[i];
        let va_re = yi.re * ek - yi.im * fk;
        let va_im = yi.re * fk + yi.im * ek;
        let j11 = vi.im * va_re - vi.re * va_im;
        let j21 = -(vi.re * va_re + vi.im * va_im);
        u_col[i] = -j21 * inv_k;
        u_col[n_active + i] = j11 * inv_k;
    }
    for t in pq..active {
        let p = start + t;
        let i = ri[p];
        let yi = y[p];
        let vi = v[i];
        let va_re = yi.re * ek - yi.im * fk;
        let va_im = yi.re * fk + yi.im * ek;
        let j21 = -(vi.re * va_re + vi.im * va_im);
        u_col[i] = -j21 * inv_k;
    }
    u_col[g_perm] += s_calc[g_perm].re * inv_k;
}

/// Sparse counterpart of `fill_local_pv_u_col`: emits `(row, val)` pairs directly without zeroing `n_state`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn fill_local_pv_u_col_sparse(
    base: &SharedQlimBaseline,
    pq_ends: &[usize],
    active_ends: &[usize],
    v: &[Complex64],
    inv_vmag: &[f64],
    s_calc: &[Complex64],
    g_perm: usize,
    u_out: &mut Vec<(usize, f64)>,
) {
    let start = base.y_bus.col_offsets()[g_perm];
    let ri = base.y_bus.row_indices();
    let y = base.y_bus.values();
    let n_active = base.npq + base.npv;
    let pq = pq_ends[g_perm];
    let active = active_ends[g_perm];

    let ek = v[g_perm].re;
    let fk = v[g_perm].im;
    let inv_k = inv_vmag[g_perm];

    for t in 0..pq {
        let p = start + t;
        let i = ri[p];
        let yi = y[p];
        let vi = v[i];
        let va_re = yi.re * ek - yi.im * fk;
        let va_im = yi.re * fk + yi.im * ek;
        let j11 = vi.im * va_re - vi.re * va_im;
        let j21 = -(vi.re * va_re + vi.im * va_im);
        u_out.push((i, -j21 * inv_k));
        u_out.push((n_active + i, j11 * inv_k));
    }
    for t in pq..active {
        let p = start + t;
        let i = ri[p];
        let yi = y[p];
        let vi = v[i];
        let va_re = yi.re * ek - yi.im * fk;
        let va_im = yi.re * fk + yi.im * ek;
        let j21 = -(vi.re * va_re + vi.im * va_im);
        let mut val = -j21 * inv_k;
        if i == g_perm {
            val += s_calc[g_perm].re * inv_k;
        }
        u_out.push((i, val));
    }
}

/// Sparse counterpart of `fill_remote_u_col`: emits `(row, val)` pairs directly.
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

/// Fill sparse remote-group column `U_m = dF0 / dlambda_m = -sum_{i in active} alpha_i * e_{Q_{g_i}}`.
/// Returns `true` if at least one entry is non-zero.
pub(crate) fn fill_remote_u_col(
    grp: &PreparedRemoteGroup,
    mode: RemoteMode,
    lam: f64,
    n_active: usize,
    u_col: &mut [f64],
) -> bool {
    if mode != RemoteMode::Regulating {
        return false;
    }
    let eps = 1e-12;
    let mut any_unsat = false;
    for m in &grp.members {
        if m.is_unsaturated(lam, eps) {
            u_col[n_active + m.perm_bus] -= m.alpha;
            any_unsat = true;
        }
    }
    if !any_unsat {
        for m in &grp.members {
            let raw = m.q0_pu + m.alpha * lam;
            if raw >= m.q_min_pu - 1e-9 && raw <= m.q_max_pu + 1e-9 {
                u_col[n_active + m.perm_bus] -= m.alpha;
                any_unsat = true;
            }
        }
    }
    any_unsat
}

/// Fill sparse row `W_g^T = dQ_g / dx_0` and dense row entries `C[row, *] = dQ_g / d|V_{g'}|`
/// using the exact conjugate-mirror sweep and branch-free `(pq_ends[g], active_ends[g])` slices.
#[allow(clippy::too_many_arguments)]
pub(crate) fn fill_local_pv_w_and_c_row(
    base: &SharedQlimBaseline,
    pq_ends: &[usize],
    active_ends: &[usize],
    v: &[Complex64],
    inv_vmag: &[f64],
    s_calc: &[Complex64],
    g_perm: usize,
    border_row: usize,
    perm_to_local_border: &[usize],
    w_row: &mut Vec<(usize, f64)>,
    c_mat: &mut DMatrix<f64>,
) {
    let start = base.y_bus.col_offsets()[g_perm];
    let ri = base.y_bus.row_indices();
    let y = base.y_bus.values();
    let n_active = base.npq + base.npv;
    let pq = pq_ends[g_perm];
    let active = active_ends[g_perm];

    let ek = v[g_perm].re;
    let fk = -v[g_perm].im;
    let inv_k = inv_vmag[g_perm];

    // PQ neighbors: emit both dQ_g/dtheta_i and dQ_g/d|V_i| into W_g^T.
    for t in 0..pq {
        let p = start + t;
        let i = ri[p];
        let yi = y[base.mirror[p]];
        let vi = v[i];
        let fi = -vi.im;
        let va_re = yi.re * ek - yi.im * fk;
        let va_im = yi.re * fk + yi.im * ek;
        let j11 = fi * va_re - vi.re * va_im;
        let j21 = -(vi.re * va_re + fi * va_im);
        w_row.push((i, j21));
        w_row.push((n_active + i, j11 * inv_vmag[i]));
    }
    // PV neighbors: emit dQ_g/dtheta_i into W_g^T and bordered dQ_g/d|V_{g'}| into C.
    for t in pq..active {
        let p = start + t;
        let i = ri[p];
        let yi = y[base.mirror[p]];
        let vi = v[i];
        let fi = -vi.im;
        let va_re = yi.re * ek - yi.im * fk;
        let va_im = yi.re * fk + yi.im * ek;
        let j11 = fi * va_re - vi.re * va_im;
        let j21 = -(vi.re * va_re + fi * va_im);
        let dq_dtheta = if i == g_perm {
            j21 + s_calc[g_perm].re
        } else {
            j21
        };
        w_row.push((i, dq_dtheta));

        let b_col = perm_to_local_border[i];
        if b_col != usize::MAX {
            let mut val = j11 * inv_vmag[i];
            if i == g_perm {
                val += s_calc[g_perm].im * inv_k;
            }
            c_mat[(border_row, b_col)] = val;
        }
    }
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
