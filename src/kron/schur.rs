//! Outward Wavefront Sparse Schur engine for the Dual-Kron solver.
//!
//! Operates strictly on the remaining global multi-port constraints (`k_global`).

use std::time::Instant;

use nalgebra::{DMatrix, DVector};
use num_complex::Complex64;

use crate::{
    basic::{jacobian_cache::JacobianCache, solver::Solve},
    qlim::{
        kernels::{RemoteMode, solve_dense_schur},
        model::QlimTimings,
    },
};

use super::{
    assemble::{
        emit_global_rvc_u_col_sparse, emit_host_pv_u_col_sparse, emit_host_pv_w_and_c_row,
    },
    mesh::{KronMesh, KronOptions},
    plant::PlantPortState,
};

/// Active outward Schur border state (strictly global multi-port constraints).
pub struct OutwardBorder {
    pub active_host_pv: Vec<usize>,
    pub perm_to_local_border: Vec<usize>,
    pub phi: Vec<f64>,
}

impl OutwardBorder {
    pub fn new(n_host: usize) -> Self {
        Self {
            active_host_pv: Vec::new(),
            perm_to_local_border: vec![usize::MAX; n_host],
            phi: Vec::new(),
        }
    }

    #[inline]
    pub fn k_local(&self) -> usize {
        self.active_host_pv.len()
    }

    #[inline]
    pub fn k_total(&self) -> usize {
        self.phi.len()
    }
}

/// Reusable scratch buffers for Outward Wavefront / Blocked Multi-RHS Schur projection.
#[derive(Default)]
pub struct SchurScratch {
    pub u_cols: Vec<Vec<(usize, f64)>>,
    pub w_rows: Vec<Vec<(usize, f64)>>,
    pub z_buf: Vec<f64>,
}

/// Solve the outward `k x k` bordered Schur system around the already-factored `J_host`,
/// updating `f0` in-place from `delta_0^(0)` to final `delta_0` and returning `delta_u`.
#[allow(clippy::too_many_arguments)]
pub fn solve_outward_schur<S: Solve>(
    mesh: &KronMesh,
    port_states: &[PlantPortState],
    j_pat: &JacobianCache,
    solver: &mut S,
    scratch: &mut SchurScratch,
    v: &[Complex64],
    inv_vmag: &[f64],
    s_calc_grid: &[Complex64],
    border: &OutwardBorder,
    global_rvc_lam: &[f64],
    global_rvc_modes: &[RemoteMode],
    global_rvc_conflicting: &mut [bool],
    options: &KronOptions,
    f0: &mut [f64],
    extra_resolves: &mut usize,
    timings: &mut QlimTimings,
) -> Result<Vec<f64>, String> {
    let host = &mesh.host;
    let plants = &mesh.plants;
    let npq = host.npq;
    let n_active = host.n_active();
    let n_state = host.n_state();
    let k_local = border.k_local();
    let k_total = border.k_total();

    let t_w = Instant::now();
    if scratch.w_rows.len() < k_total {
        scratch.w_rows.resize_with(k_total, Vec::new);
    }
    let mut c_mat = DMatrix::<f64>::zeros(k_total, k_total);
    for i in 0..k_total {
        scratch.w_rows[i].clear();
        if i < k_local {
            let g_perm = npq + border.active_host_pv[i];
            emit_host_pv_w_and_c_row(
                host,
                plants,
                port_states,
                j_pat,
                v,
                inv_vmag,
                s_calc_grid,
                g_perm,
                i,
                &border.perm_to_local_border,
                &mut scratch.w_rows[i],
                &mut c_mat,
            );
        } else {
            let g_idx = i - k_local;
            let (_, grp) = &mesh.global_rvc[g_idx];
            let gamma = options.gamma_scale * grp.b_scale;
            match global_rvc_modes[g_idx] {
                RemoteMode::Regulating => {
                    let target_perm = grp.target_perm_bus;
                    if target_perm < npq {
                        scratch.w_rows[i].push((n_active + target_perm, gamma));
                    } else if border.perm_to_local_border[target_perm] != usize::MAX {
                        c_mat[(i, border.perm_to_local_border[target_perm])] = gamma;
                    }
                }
                RemoteMode::AtMin | RemoteMode::AtMax => c_mat[(i, i)] = 1.0,
            }
        }
    }

    if scratch.u_cols.len() < k_total {
        scratch.u_cols.resize_with(k_total, Vec::new);
    }
    for j in 0..k_total {
        scratch.u_cols[j].clear();
        if j < k_local {
            let g_perm = npq + border.active_host_pv[j];
            emit_host_pv_u_col_sparse(
                host,
                plants,
                port_states,
                j_pat,
                v,
                inv_vmag,
                s_calc_grid,
                g_perm,
                &mut scratch.u_cols[j],
            );
        } else {
            let g_idx = j - k_local;
            let (_, grp) = &mesh.global_rvc[g_idx];
            emit_global_rvc_u_col_sparse(
                grp,
                global_rvc_modes[g_idx],
                global_rvc_lam[g_idx],
                n_active,
                &mut scratch.u_cols[j],
            );
        }
    }
    timings.assemble += t_w.elapsed();

    if options.use_fused_schur && n_state >= 300 && k_total >= 4 {
        let t_res = Instant::now();
        let fused_ok = solver.factor_schur_fused(
            n_state,
            &scratch.u_cols[..k_total],
            &scratch.w_rows[..k_total],
            c_mat.as_mut_slice(),
        );
        if fused_ok {
            timings.resolve += t_res.elapsed();
            *extra_resolves += 1;

            let t_sch = Instant::now();
            let mut schur_rhs = DVector::<f64>::zeros(k_total);
            for i in 0..k_total {
                let w_dot_d0: f64 = scratch.w_rows[i]
                    .iter()
                    .map(|&(col, val)| val * f0[col])
                    .sum();
                schur_rhs[i] = -border.phi[i] - w_dot_d0;
            }
            let Some((du, used_fallback)) =
                solve_dense_schur(&c_mat, &schur_rhs, options.schur_damping)
            else {
                timings.schur += t_sch.elapsed();
                return Err("Outward Schur complement solve failed".into());
            };
            if used_fallback {
                for (g_idx, mode) in global_rvc_modes.iter().enumerate() {
                    if *mode == RemoteMode::Regulating {
                        global_rvc_conflicting[g_idx] = true;
                    }
                }
            }
            solver.backsolve_schur_fused(n_state, du.as_slice(), f0);
            timings.schur += t_sch.elapsed();
            return Ok(du.iter().copied().collect());
        }
    }

    let needed = n_state * k_total;
    if scratch.z_buf.len() < needed {
        scratch.z_buf.resize(needed, 0.0);
    }
    let mut col_slot: Vec<Option<usize>> = vec![None; k_total];
    let mut n_nz_cols = 0usize;
    for (j, slot) in col_slot.iter_mut().enumerate() {
        if scratch.u_cols[j].is_empty() {
            continue;
        }
        let off = n_nz_cols * n_state;
        let col_slice = &mut scratch.z_buf[off..off + n_state];
        col_slice.fill(0.0);
        for &(row, val) in &scratch.u_cols[j] {
            col_slice[row] += val;
        }
        *slot = Some(n_nz_cols);
        n_nz_cols += 1;
    }

    if n_nz_cols > 0 {
        let t_res = Instant::now();
        let batch = &mut scratch.z_buf[..n_state * n_nz_cols];
        let strip_b = options.strip_width(n_state);
        for chunk in batch.chunks_mut(n_state * strip_b) {
            if let Err(e) = solver.resolve_multi(chunk, chunk.len() / n_state) {
                timings.resolve += t_res.elapsed();
                return Err(format!("multi-RHS resolve failed: {e}"));
            }
        }
        timings.resolve += t_res.elapsed();
        *extra_resolves += n_nz_cols;
    }

    let t_sch = Instant::now();
    let mut schur_rhs = DVector::<f64>::zeros(k_total);
    for i in 0..k_total {
        let w_dot_d0: f64 = scratch.w_rows[i]
            .iter()
            .map(|&(col, val)| val * f0[col])
            .sum();
        schur_rhs[i] = -border.phi[i] - w_dot_d0;
        for (j, slot) in col_slot.iter().enumerate() {
            if let Some(s_idx) = *slot {
                let z_col = &scratch.z_buf[s_idx * n_state..(s_idx + 1) * n_state];
                let w_dot_z: f64 = scratch.w_rows[i]
                    .iter()
                    .map(|&(col, val)| val * z_col[col])
                    .sum();
                c_mat[(i, j)] -= w_dot_z;
            }
        }
    }

    let Some((du, used_fallback)) = solve_dense_schur(&c_mat, &schur_rhs, options.schur_damping)
    else {
        timings.schur += t_sch.elapsed();
        return Err("Outward Schur complement solve failed".into());
    };
    if used_fallback {
        for (g_idx, mode) in global_rvc_modes.iter().enumerate() {
            if *mode == RemoteMode::Regulating {
                global_rvc_conflicting[g_idx] = true;
            }
        }
    }

    for (j, slot) in col_slot.iter().enumerate() {
        if let Some(s_idx) = *slot {
            let du_j = du[j];
            if du_j != 0.0 {
                let z_col = &scratch.z_buf[s_idx * n_state..(s_idx + 1) * n_state];
                for r in 0..n_state {
                    f0[r] -= z_col[r] * du_j;
                }
            }
        }
    }
    timings.schur += t_sch.elapsed();
    Ok(du.iter().copied().collect())
}
