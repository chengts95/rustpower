//! Clean host Jacobian assembly, active-port `2 x 2` diagonal stamping, zero-fill-in
//! `PoiRvc` row elimination, and sparse global border emission.
//!
//! Operates strictly over `PlantMesh::ports` (O(|ports|), zero 65k scratch arrays) and
//! shares a single inline conjugate-mirror kernel across row elimination, recovery, and borders.

use nalgebra::DMatrix;
use num_complex::Complex64;

use crate::{
    basic::{
        jacobian_cache::JacobianCache,
        jacobian_operator::{JacobianBlock, JacobianOperator},
    },
    qlim::{
        kernels::{RemoteMode, fill_remote_u_col_sparse},
        model::PreparedRemoteGroup,
    },
};

use super::{
    mesh::{HostMesh, PlantMesh},
    plant::PlantPortState,
};

/// Single conjugate-mirror element returning `(j11, j21)` for row `Q_s` against bus `j`.
/// Here `ek = v[s].re`, `fk = -v[s].im`, `yi = y[mirror[p]]`.
#[inline(always)]
fn row_q_pair(yi: Complex64, ek: f64, fk: f64, vj: Complex64) -> (f64, f64) {
    let fj = -vj.im;
    let va_re = yi.re * ek - yi.im * fk;
    let va_im = yi.re * fk + yi.im * ek;
    let j11 = fj * va_re - vj.re * va_im;
    let j21 = -(vj.re * va_re + fj * va_im);
    (j11, j21)
}

/// Assemble `J_host` via [`JacobianOperator::fill`] on pure transmission `host.y_host`,
/// stamp active `PlantMesh::ports` `2 x 2` diagonal stiffness blocks `ΔJ_ss` (O(|ports|)),
/// and apply exact zero-fill-in row-`P_s` elimination for regulating `PoiRvc` ports.
#[allow(clippy::too_many_arguments)]
pub fn assemble_host_jacobian(
    host: &HostMesh,
    plants: &PlantMesh,
    port_states: &[PlantPortState],
    j_pat: &JacobianCache,
    v: &[Complex64],
    inv_vmag: &[f64],
    s_calc_grid: &[Complex64],
    j_values: &mut [f64],
) {
    let npq = host.npq;
    let npv = host.npv;
    let n_active = npq + npv;

    let block = JacobianBlock {
        column_starts: &j_pat.j_col_ptrs,
        base: 0,
        prefix: 0,
    };
    let op = JacobianOperator {
        ybus: &host.y_host,
        v,
        inv_vmag,
        scalc: s_calc_grid,
        pq_ends: &j_pat.pq_ends,
        active_ends: &j_pat.active_ends,
        diag_ptrs: &j_pat.diag_ptrs,
        mirror: &host.mirror,
        npq,
        npv,
    };
    op.fill::<false, false>(block, j_values);

    let y_cp = host.y_host.col_offsets();
    let y_ri = host.y_host.row_indices();
    let y_val = host.y_host.values();

    // 1. Stamp 2x2 plant tangent stiffness blocks strictly over active ports.
    for (port, pst) in plants.ports.iter().zip(port_states.iter()) {
        let s = port.host_perm_s;
        if s >= n_active {
            continue;
        }
        let dj = pst.dj;
        let d_off = j_pat.diag_ptrs[s] - y_cp[s];
        let c0 = j_pat.j_col_ptrs[s];
        let active_s = j_pat.active_ends[s];
        j_values[c0 + d_off] += dj[0][0];
        if s < npq {
            j_values[c0 + active_s + d_off] += dj[1][0];
            let c1 = j_pat.j_col_ptrs[n_active + s];
            j_values[c1 + d_off] += dj[0][1];
            j_values[c1 + active_s + d_off] += dj[1][1];
        }
    }

    // 2. Zero-fill-in row-P_s elimination strictly over regulating PoiRvc ports:
    //    row_{P_s} <- row_{P_s} - kappa_s * row_{Q_s}
    for (port, pst) in plants.ports.iter().zip(port_states.iter()) {
        let kappa = pst.kappa;
        if kappa == 0.0 {
            continue;
        }
        let s = port.host_perm_s;
        let start = y_cp[s];
        let pq_s = j_pat.pq_ends[s];
        let active_s = j_pat.active_ends[s];
        let ek = v[s].re;
        let fk = -v[s].im;

        for t in 0..pq_s {
            let p = start + t;
            let j = y_ri[p];
            let q = host.mirror[p];
            let (j11, j21) = row_q_pair(y_val[q], ek, fk, v[j]);
            let t_in_j = q - y_cp[j];
            j_values[j_pat.j_col_ptrs[j] + t_in_j] -= kappa * j21;
            j_values[j_pat.j_col_ptrs[n_active + j] + t_in_j] -= kappa * (j11 * inv_vmag[j]);
        }
        for t in pq_s..active_s {
            let p = start + t;
            let j = y_ri[p];
            let q = host.mirror[p];
            let (_, j21) = row_q_pair(y_val[q], ek, fk, v[j]);
            let mut dq_dtheta = j21;
            if j == s {
                dq_dtheta += s_calc_grid[s].re + pst.dj[1][0];
            }
            let t_in_j = q - y_cp[j];
            j_values[j_pat.j_col_ptrs[j] + t_in_j] -= kappa * dq_dtheta;
        }
    }
}

/// Recover the exact group scalar increment `d_lambda` for a regulating `PoiRvc` port `s`
/// after the host step `dx_host` (and any active local border `delta_u`) has been solved.
#[allow(clippy::too_many_arguments)]
pub fn recover_poi_rvc_dlambda(
    host: &HostMesh,
    j_pat: &JacobianCache,
    v: &[Complex64],
    inv_vmag: &[f64],
    s_calc_grid: &[Complex64],
    pst: &PlantPortState,
    dx_host: &[f64],
    perm_to_local_border: &[usize],
    delta_u: &[f64],
    s: usize,
) -> f64 {
    let n_active = host.n_active();
    let y_cp = host.y_host.col_offsets();
    let y_ri = host.y_host.row_indices();
    let y_val = host.y_host.values();
    let start = y_cp[s];
    let pq_s = j_pat.pq_ends[s];
    let active_s = j_pat.active_ends[s];
    let ek = v[s].re;
    let fk = -v[s].im;

    let mut dq_dot_dx = 0.0_f64;
    for t in 0..pq_s {
        let p = start + t;
        let j = y_ri[p];
        let (j11, j21) = row_q_pair(y_val[host.mirror[p]], ek, fk, v[j]);
        dq_dot_dx += j21 * dx_host[j] + (j11 * inv_vmag[j]) * dx_host[n_active + j];
    }
    for t in pq_s..active_s {
        let p = start + t;
        let j = y_ri[p];
        let (j11, j21) = row_q_pair(y_val[host.mirror[p]], ek, fk, v[j]);
        let mut dq_dtheta = j21;
        if j == s {
            dq_dtheta += s_calc_grid[s].re + pst.dj[1][0];
        }
        dq_dot_dx += dq_dtheta * dx_host[j];

        let b_col = perm_to_local_border[j];
        if b_col != usize::MAX && j != s {
            dq_dot_dx += (j11 * inv_vmag[j]) * delta_u[b_col];
        }
    }

    -(pst.rq_eff + dq_dot_dx) / pst.a_q
}

/// Emit sparse border column `U_g = dF_0 / d|V_g|` for a saturated host PV bus `g_perm`,
/// including attached plant `ΔJ_ss[0,1]` and exact `-kappa_i * (dQ_i / d|V_g|)` coupling
/// to any neighboring regulating `PoiRvc` host PV bus `i`.
#[allow(clippy::too_many_arguments)]
pub fn emit_host_pv_u_col_sparse(
    host: &HostMesh,
    plants: &PlantMesh,
    port_states: &[PlantPortState],
    j_pat: &JacobianCache,
    v: &[Complex64],
    inv_vmag: &[f64],
    s_calc_grid: &[Complex64],
    g_perm: usize,
    u_out: &mut Vec<(usize, f64)>,
) {
    let start = host.y_host.col_offsets()[g_perm];
    let ri = host.y_host.row_indices();
    let y = host.y_host.values();
    let n_active = host.n_active();
    let pq = j_pat.pq_ends[g_perm];
    let active = j_pat.active_ends[g_perm];

    let ek = v[g_perm].re;
    let fk = v[g_perm].im;
    let inv_k = inv_vmag[g_perm];
    let dj01 = plants
        .port_index(g_perm)
        .map_or(0.0, |p| port_states[p].dj[0][1]);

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
        let j11 = vi.im * va_re - vi.re * va_im;
        let j21 = -(vi.re * va_re + vi.im * va_im);
        let mut val = -j21 * inv_k;
        if i == g_perm {
            val += s_calc_grid[g_perm].re * inv_k + dj01;
        } else if let Some(p_idx) = plants.port_index(i) {
            let kappa = port_states[p_idx].kappa;
            if kappa != 0.0 {
                val -= kappa * (j11 * inv_k);
            }
        }
        u_out.push((i, val));
    }
}

/// Emit sparse border row `W_g^T = dQ_g / dx_0` and dense `C[row, *] = dQ_g / d|V_{g'}|`
/// for a saturated host PV bus `g_perm` (including attached plant `ΔJ_ss[1,*]`).
#[allow(clippy::too_many_arguments)]
pub fn emit_host_pv_w_and_c_row(
    host: &HostMesh,
    plants: &PlantMesh,
    port_states: &[PlantPortState],
    j_pat: &JacobianCache,
    v: &[Complex64],
    inv_vmag: &[f64],
    s_calc_grid: &[Complex64],
    g_perm: usize,
    border_row: usize,
    perm_to_local_border: &[usize],
    w_row: &mut Vec<(usize, f64)>,
    c_mat: &mut DMatrix<f64>,
) {
    let start = host.y_host.col_offsets()[g_perm];
    let ri = host.y_host.row_indices();
    let y = host.y_host.values();
    let n_active = host.n_active();
    let pq = j_pat.pq_ends[g_perm];
    let active = j_pat.active_ends[g_perm];

    let ek = v[g_perm].re;
    let fk = -v[g_perm].im;
    let inv_k = inv_vmag[g_perm];
    let (dj10, dj11) = plants
        .port_index(g_perm)
        .map_or((0.0, 0.0), |p| (port_states[p].dj[1][0], port_states[p].dj[1][1]));

    for t in 0..pq {
        let p = start + t;
        let i = ri[p];
        let (j11, j21) = row_q_pair(y[host.mirror[p]], ek, fk, v[i]);
        w_row.push((i, j21));
        w_row.push((n_active + i, j11 * inv_vmag[i]));
    }
    for t in pq..active {
        let p = start + t;
        let i = ri[p];
        let (j11, j21) = row_q_pair(y[host.mirror[p]], ek, fk, v[i]);
        let dq_dtheta = if i == g_perm {
            j21 + s_calc_grid[g_perm].re + dj10
        } else {
            j21
        };
        w_row.push((i, dq_dtheta));

        let b_col = perm_to_local_border[i];
        if b_col != usize::MAX {
            let mut val = j11 * inv_vmag[i];
            if i == g_perm {
                val += s_calc_grid[g_perm].im * inv_k + dj11;
            }
            c_mat[(border_row, b_col)] = val;
        }
    }
}

#[inline]
pub fn emit_global_rvc_u_col_sparse(
    grp: &PreparedRemoteGroup,
    mode: RemoteMode,
    lam: f64,
    n_active: usize,
    u_out: &mut Vec<(usize, f64)>,
) -> bool {
    fill_remote_u_col_sparse(grp, mode, lam, n_active, u_out)
}
