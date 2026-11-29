//! Unified Schur-complement border assembly and linear solvers shared by both
//! single-point QLim/RVC power flow and `(k + 1) x (k + 1)` Continuation Power Flow.
//!
//! Supports:
//! - Zero-copy wavefront-masked fused dual-sparse Schur (`factor_schur_fused` +
//!   `backsolve_schur_fused`, plus `resolve_transpose` for zero-copy CPF hyperplanes);
//! - Cache-blocked strip multi-RHS fallback for small grids or backends without
//!   factor extraction / transposed solves.

use std::time::Instant;

use nalgebra::{DMatrix, DVector};

use crate::basic::solver::Solve;

use super::{
    border::QlimWorkspace,
    kernels::{
        RemoteMode, fill_local_pv_u_col, fill_local_pv_u_col_sparse, fill_local_pv_w_and_c_row,
        fill_remote_u_col, fill_remote_u_col_sparse, solve_dense_schur,
    },
    model::{QlimOptions, QlimTimings, SharedQlimBaseline},
    partition::{BorderState, PromotedState},
};

/// Result of a `(k + 1) x (k + 1)` CPF Schur linear step (either tangent or corrector).
pub(crate) struct CpfSchurSolution {
    /// Host state update `delta_x0` (or tangent `t_x0`) in the active partition order (`n_state`).
    pub(crate) delta_x0: Vec<f64>,
    /// Border variable update `delta_u` (or tangent `t_u`), length `k_total`.
    pub(crate) delta_u: Vec<f64>,
    /// Loading factor update `delta_alpha` (or tangent `t_alpha`).
    pub(crate) delta_alpha: f64,
    /// Optional smallest singular value of the `k x k` Schur complement `S` (when requested).
    pub(crate) sigma_min_s: Option<f64>,
}

/// Parameters describing the `(k + 1)`-th CPF row/column appended to the border system.
pub(crate) struct CpfBorderExtension<'a> {
    /// Loading-direction vector `b_dir` in the active partition order (`n_state`).
    pub(crate) b_dir: &'a [f64],
    /// Pre-solved `z_b = J0^{-1} b_dir` when in tangent mode (`None` in corrector mode).
    pub(crate) pre_solved_zb: Option<&'a [f64]>,
    /// Hyperplane tangent `t_x0` in the active partition order (`None` at base tangent).
    pub(crate) t_x0: Option<&'a [f64]>,
    /// Hyperplane tangent `t_u` along active border ports `0..k_total` (`None` at base tangent).
    pub(crate) t_u: Option<&'a [f64]>,
    /// Hyperplane tangent loading component `t_alpha` (ignored when `t_x0` is `None`).
    pub(crate) t_alpha: f64,
    /// Hyperplane residual `g_arc` (`0.0` in tangent mode).
    pub(crate) g_arc: f64,
    /// `true` for tangent solve (`rhs = [0..0, 1]`), `false` for corrector (`rhs = [-Phi - W d0; -g_arc - tx d0]`).
    pub(crate) is_tangent: bool,
    /// Whether to compute `sigma_min(S)` on the `k x k` Schur complement.
    pub(crate) compute_sigma_min_s: bool,
}

impl<S: Solve> QlimWorkspace<S> {
    /// Assemble sparse `W^T` rows and dense `C` block into `self.w_rows` and a fresh `k x k` `DMatrix`.
    #[allow(clippy::too_many_arguments)]
    fn assemble_w_and_c(
        &mut self,
        base: &SharedQlimBaseline,
        promoted: Option<&PromotedState>,
        border: &BorderState,
        remote_modes: &[RemoteMode],
        gamma_scale: f64,
    ) -> DMatrix<f64> {
        let (cur_base, cur_pat, prom_specs) = match promoted {
            Some(p) => (&p.base, &p.j_pattern, Some(p.specs.as_slice())),
            None => (base, &self.j_pattern, None),
        };
        let npq = cur_base.npq;
        let n_active = cur_base.npq + cur_base.npv;
        let k_local = border.k_local();
        let k_rel = border.k_rel();
        let k_total = border.phi.len();

        if self.w_rows.len() < k_total {
            self.w_rows.resize_with(k_total, Vec::new);
        }
        let mut c_mat = DMatrix::<f64>::zeros(k_total, k_total);
        for i in 0..k_total {
            self.w_rows[i].clear();
            if i < k_local {
                let g_perm = cur_base.local_pv[border.active_local_pv[i]].perm_bus;
                fill_local_pv_w_and_c_row(
                    cur_base,
                    &cur_pat.pq_ends,
                    &cur_pat.active_ends,
                    &self.v,
                    &self.inv_vmag,
                    &self.s_calc,
                    g_perm,
                    i,
                    &border.perm_to_local_border,
                    &mut self.w_rows[i],
                    &mut c_mat,
                );
            } else if i < k_local + k_rel {
                let spec = &prom_specs.unwrap()[border.released_promoted[i - k_local]];
                let gamma = gamma_scale * spec.b_scale;
                self.w_rows[i].push((n_active + spec.perm_bus, gamma));
            } else {
                let g_idx = i - k_local - k_rel;
                let grp = &cur_base.remote_groups[g_idx];
                let gamma = gamma_scale * grp.b_scale;
                match remote_modes[g_idx] {
                    RemoteMode::Regulating => {
                        let target_perm = grp.target_perm_bus;
                        if target_perm < npq {
                            self.w_rows[i].push((n_active + target_perm, gamma));
                        } else if border.perm_to_local_border[target_perm] != usize::MAX {
                            c_mat[(i, border.perm_to_local_border[target_perm])] = gamma;
                        }
                    }
                    RemoteMode::AtMin | RemoteMode::AtMax => c_mat[(i, i)] = 1.0,
                }
            }
        }
        c_mat
    }

    /// Populate sparse `U` columns into `self.u_cols[..k_total]`.
    fn assemble_u_sparse(
        &mut self,
        base: &SharedQlimBaseline,
        promoted: Option<&PromotedState>,
        border: &BorderState,
        lambdas: &[f64],
        remote_modes: &[RemoteMode],
    ) {
        let (cur_base, cur_pat, prom_specs) = match promoted {
            Some(p) => (&p.base, &p.j_pattern, Some(p.specs.as_slice())),
            None => (base, &self.j_pattern, None),
        };
        let n_active = cur_base.npq + cur_base.npv;
        let k_local = border.k_local();
        let k_rel = border.k_rel();
        let k_total = border.phi.len();

        if self.u_cols.len() < k_total {
            self.u_cols.resize_with(k_total, Vec::new);
        }
        for j in 0..k_total {
            self.u_cols[j].clear();
            if j < k_local {
                let g_perm = cur_base.local_pv[border.active_local_pv[j]].perm_bus;
                fill_local_pv_u_col_sparse(
                    cur_base,
                    &cur_pat.pq_ends,
                    &cur_pat.active_ends,
                    &self.v,
                    &self.inv_vmag,
                    &self.s_calc,
                    g_perm,
                    &mut self.u_cols[j],
                );
            } else if j < k_local + k_rel {
                let g_perm = prom_specs.unwrap()[border.released_promoted[j - k_local]].perm_bus;
                self.u_cols[j].push((n_active + g_perm, -1.0));
            } else {
                let g_idx = j - k_local - k_rel;
                fill_remote_u_col_sparse(
                    &cur_base.remote_groups[g_idx],
                    remote_modes[g_idx],
                    lambdas[g_idx],
                    n_active,
                    &mut self.u_cols[j],
                );
            }
        }
    }

    /// Populate dense column-major non-zero `U` columns into `self.z_buf` (reserving `extra_trailing_cols`).
    fn assemble_u_dense_slots(
        &mut self,
        base: &SharedQlimBaseline,
        promoted: Option<&PromotedState>,
        border: &BorderState,
        lambdas: &[f64],
        remote_modes: &[RemoteMode],
        extra_trailing_cols: usize,
    ) -> (Vec<Option<usize>>, usize) {
        let (cur_base, cur_pat, prom_specs) = match promoted {
            Some(p) => (&p.base, &p.j_pattern, Some(p.specs.as_slice())),
            None => (base, &self.j_pattern, None),
        };
        let n_active = cur_base.npq + cur_base.npv;
        let n_state = cur_base.npv + 2 * cur_base.npq;
        let k_local = border.k_local();
        let k_rel = border.k_rel();
        let k_total = border.phi.len();

        let needed = n_state * (k_total + extra_trailing_cols);
        if self.z_buf.len() < needed {
            self.z_buf.resize(needed, 0.0);
        }
        let mut col_slot: Vec<Option<usize>> = vec![None; k_total];
        let mut n_nz_cols = 0usize;
        for (j, slot) in col_slot.iter_mut().enumerate() {
            let off = n_nz_cols * n_state;
            let col_slice = &mut self.z_buf[off..off + n_state];
            col_slice.fill(0.0);
            let u_nonzero = if j < k_local {
                let g_perm = cur_base.local_pv[border.active_local_pv[j]].perm_bus;
                fill_local_pv_u_col(
                    cur_base,
                    &cur_pat.pq_ends,
                    &cur_pat.active_ends,
                    &self.v,
                    &self.inv_vmag,
                    &self.s_calc,
                    g_perm,
                    col_slice,
                );
                true
            } else if j < k_local + k_rel {
                let g_perm = prom_specs.unwrap()[border.released_promoted[j - k_local]].perm_bus;
                col_slice[n_active + g_perm] = -1.0;
                true
            } else {
                let g_idx = j - k_local - k_rel;
                fill_remote_u_col(
                    &cur_base.remote_groups[g_idx],
                    remote_modes[g_idx],
                    lambdas[g_idx],
                    n_active,
                    col_slice,
                )
            };
            if u_nonzero {
                *slot = Some(n_nz_cols);
                n_nz_cols += 1;
            }
        }
        (col_slot, n_nz_cols)
    }

    /// Single-point PF Schur-complement bordered solve (`ext = None`).
    /// Updates active `f0` in-place with final `delta_0` and returns `delta_u`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn solve_schur_border(
        &mut self,
        base: &SharedQlimBaseline,
        mut promoted: Option<&mut PromotedState>,
        border: &BorderState,
        lambdas: &[f64],
        remote_modes: &[RemoteMode],
        remote_conflicting: &mut [bool],
        options: &QlimOptions,
        extra_resolves: &mut usize,
        timings: &mut QlimTimings,
    ) -> Result<Vec<f64>, String> {
        let cur_base = promoted.as_deref().map_or(base, |p| &p.base);
        let n_state = cur_base.npv + 2 * cur_base.npq;
        let k_total = border.phi.len();

        // 1. Assemble sparse W^T rows and dense C block.
        let t_w = Instant::now();
        let mut c_mat = self.assemble_w_and_c(
            base,
            promoted.as_deref(),
            border,
            remote_modes,
            options.gamma_scale,
        );
        timings.assemble += t_w.elapsed();

        // 2. Fast Path: Zero-Copy Wavefront Masked Fused Dual-Sparse Schur.
        if options.use_fused_schur && options.use_multi_rhs && n_state >= 300 && k_total >= 4 {
            let t_u = Instant::now();
            self.assemble_u_sparse(base, promoted.as_deref(), border, lambdas, remote_modes);
            timings.assemble += t_u.elapsed();

            let t_res = Instant::now();
            let active_solver = if promoted.is_some() {
                &mut self.promoted_solver
            } else {
                &mut self.solver
            };
            let fused_ok = active_solver.factor_schur_fused(
                n_state,
                &self.u_cols[..k_total],
                &self.w_rows[..k_total],
                c_mat.as_mut_slice(),
            );
            if fused_ok {
                timings.resolve += t_res.elapsed();
                *extra_resolves += 1;

                let t_sch = Instant::now();
                let is_promoted = promoted.is_some();
                let cur_f0 = match promoted.as_deref_mut() {
                    Some(p) => p.f0.as_mut_slice(),
                    None => self.f0.as_mut_slice(),
                };
                let mut schur_rhs = DVector::<f64>::zeros(k_total);
                for i in 0..k_total {
                    let w_dot_d0: f64 = self.w_rows[i]
                        .iter()
                        .map(|&(col, val)| val * cur_f0[col])
                        .sum();
                    schur_rhs[i] = -border.phi[i] - w_dot_d0;
                }
                let Some((du, used_fallback)) =
                    solve_dense_schur(&c_mat, &schur_rhs, options.schur_damping)
                else {
                    timings.schur += t_sch.elapsed();
                    return Err("Schur complement solve failed".into());
                };
                if used_fallback {
                    for (g_idx, mode) in remote_modes.iter().enumerate() {
                        if *mode == RemoteMode::Regulating {
                            remote_conflicting[g_idx] = true;
                        }
                    }
                }
                let active_solver = if is_promoted {
                    &mut self.promoted_solver
                } else {
                    &mut self.solver
                };
                active_solver.backsolve_schur_fused(n_state, du.as_slice(), cur_f0);
                timings.schur += t_sch.elapsed();
                return Ok(du.iter().copied().collect());
            }
        }

        // 3. Fallback Path: cache-blocked multi-RHS dense Z = J0^{-1} U.
        let t_u = Instant::now();
        let (col_slot, n_nz_cols) =
            self.assemble_u_dense_slots(base, promoted.as_deref(), border, lambdas, remote_modes, 0);
        timings.assemble += t_u.elapsed();

        if n_nz_cols > 0 {
            let t_res = Instant::now();
            let active_solver = if promoted.is_some() {
                &mut self.promoted_solver
            } else {
                &mut self.solver
            };
            let batch = &mut self.z_buf[..n_state * n_nz_cols];
            let res = if options.use_multi_rhs {
                let strip_b = options.strip_width(n_state);
                let mut err = Ok(());
                for chunk in batch.chunks_mut(n_state * strip_b) {
                    if let Err(e) = active_solver.resolve_multi(chunk, chunk.len() / n_state) {
                        err = Err(e);
                        break;
                    }
                }
                err
            } else {
                let mut err = Ok(());
                for col in batch.chunks_exact_mut(n_state) {
                    if let Err(e) = active_solver.resolve(col) {
                        err = Err(e);
                        break;
                    }
                }
                err
            };
            timings.resolve += t_res.elapsed();
            if let Err(err) = res {
                return Err(format!("bordered J0 resolve failed: {err}"));
            }
            *extra_resolves += n_nz_cols;
        }

        let t_sch = Instant::now();
        let cur_f0 = match promoted.as_deref_mut() {
            Some(p) => p.f0.as_mut_slice(),
            None => self.f0.as_mut_slice(),
        };
        let mut schur_s = c_mat;
        let mut schur_rhs = DVector::<f64>::zeros(k_total);
        for i in 0..k_total {
            let w_dot_d0: f64 = self.w_rows[i]
                .iter()
                .map(|&(col, val)| val * cur_f0[col])
                .sum();
            schur_rhs[i] = -border.phi[i] - w_dot_d0;
            for (j, slot_opt) in col_slot.iter().enumerate() {
                let Some(slot) = *slot_opt else { continue };
                let zj = &self.z_buf[slot * n_state..(slot + 1) * n_state];
                let w_dot_zj: f64 = self.w_rows[i]
                    .iter()
                    .map(|&(col, val)| val * zj[col])
                    .sum();
                schur_s[(i, j)] -= w_dot_zj;
            }
        }

        let Some((du, used_fallback)) =
            solve_dense_schur(&schur_s, &schur_rhs, options.schur_damping)
        else {
            timings.schur += t_sch.elapsed();
            return Err("Schur complement solve failed".into());
        };
        if used_fallback {
            for (g_idx, mode) in remote_modes.iter().enumerate() {
                if *mode == RemoteMode::Regulating {
                    remote_conflicting[g_idx] = true;
                }
            }
        }

        let delta_u: Vec<f64> = du.iter().copied().collect();
        for (j, slot_opt) in col_slot.iter().enumerate() {
            let duj = delta_u[j];
            let Some(slot) = *slot_opt else { continue };
            if duj == 0.0 {
                continue;
            }
            let zj = &self.z_buf[slot * n_state..(slot + 1) * n_state];
            for r in 0..n_state {
                cur_f0[r] -= duj * zj[r];
            }
        }
        timings.schur += t_sch.elapsed();
        Ok(delta_u)
    }

    /// Unified `(k + 1) x (k + 1)` CPF Schur linear solve (tangent or corrector),
    /// using zero-copy wavefront `factor_schur_fused` + `resolve_transpose` when supported,
    /// with seamless fallback to cache-blocked multi-RHS.
    ///
    /// Assumes the active host Jacobian (`self.solver` or `self.promoted_solver`) has
    /// already been factored:
    /// - Corrector (`!ext.is_tangent`): active `f0` holds `d0 = J0^{-1}(-F0)`.
    /// - Tangent (`ext.is_tangent`): `ext.pre_solved_zb` holds `z_b = J0^{-1} b_dir`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn solve_cpf_schur_step(
        &mut self,
        base: &SharedQlimBaseline,
        promoted: Option<&PromotedState>,
        border: &BorderState,
        lambdas: &[f64],
        remote_modes: &[RemoteMode],
        ext: &CpfBorderExtension<'_>,
        options: &QlimOptions,
        extra_resolves: &mut usize,
    ) -> Result<CpfSchurSolution, String> {
        let cur_base = promoted.map_or(base, |p| &p.base);
        let n_state = cur_base.npv + 2 * cur_base.npq;
        let k_total = border.phi.len();
        let damping = if ext.is_tangent { 1e-12 } else { 1e-10 };

        // Fast-path k_total == 0 (classic 1-D perpendicular-intersection CPF).
        if k_total == 0 {
            let z_b: Vec<f64> = if let Some(pre) = ext.pre_solved_zb {
                pre.to_vec()
            } else {
                let mut zb = ext.b_dir.to_vec();
                let active_solver = if promoted.is_some() {
                    &mut self.promoted_solver
                } else {
                    &mut self.solver
                };
                active_solver
                    .resolve(&mut zb)
                    .map_err(|e| format!("CPF z_b resolve failed: {e}"))?;
                *extra_resolves += 1;
                zb
            };
            if ext.is_tangent {
                let t_alpha = if let Some(tx) = ext.t_x0 {
                    let tx_zb: f64 = tx.iter().zip(&z_b).map(|(&a, &b)| a * b).sum();
                    let denom = ext.t_alpha + tx_zb;
                    if !denom.is_finite() || denom.abs() < 1e-14 {
                        return Err("CPF 1D tangent denominator singular".into());
                    }
                    1.0 / denom
                } else {
                    1.0
                };
                let delta_x0: Vec<f64> = z_b.iter().map(|&z| t_alpha * z).collect();
                return Ok(CpfSchurSolution {
                    delta_x0,
                    delta_u: Vec::new(),
                    delta_alpha: t_alpha,
                    sigma_min_s: None,
                });
            } else {
                let d0 = promoted.map_or(self.f0.as_slice(), |p| p.f0.as_slice());
                let tx = ext.t_x0.ok_or("CPF corrector requires tangent t_x0")?;
                let mut tx_zb = 0.0;
                let mut tx_d0 = 0.0;
                for ((&t, &zb), &d) in tx.iter().zip(&z_b).zip(d0) {
                    tx_zb += t * zb;
                    tx_d0 += t * d;
                }
                let denom = ext.t_alpha + tx_zb;
                if !denom.is_finite() || denom.abs() < 1e-14 {
                    return Err("CPF 1D corrector denominator singular".into());
                }
                let delta_alpha = (-ext.g_arc - tx_d0) / denom;
                let delta_x0: Vec<f64> = d0
                    .iter()
                    .zip(&z_b)
                    .map(|(&d, &zb)| d + delta_alpha * zb)
                    .collect();
                return Ok(CpfSchurSolution {
                    delta_x0,
                    delta_u: Vec::new(),
                    delta_alpha,
                    sigma_min_s: None,
                });
            }
        }

        // Assemble sparse W^T and dense C.
        let mut c_mat = self.assemble_w_and_c(
            base,
            promoted,
            border,
            remote_modes,
            options.gamma_scale,
        );

        // Fast Fused Path: Zero-Copy Wavefront Schur + single resolve(b_dir) + single resolve_transpose(t_x0).
        if options.use_fused_schur && options.use_multi_rhs && n_state >= 300 && k_total >= 4 {
            self.assemble_u_sparse(base, promoted, border, lambdas, remote_modes);

            // Check transpose solve first when t_x0 is present so we don't mutate c_mat if unsupported.
            let y_t_opt: Option<Result<Vec<f64>, ()>> = ext.t_x0.map(|tx| {
                let mut yt = tx.to_vec();
                let active_solver = if promoted.is_some() {
                    &mut self.promoted_solver
                } else {
                    &mut self.solver
                };
                active_solver.resolve_transpose(&mut yt).map(|()| yt).map_err(|_| ())
            });
            let transpose_ok = y_t_opt.as_ref().is_none_or(Result::is_ok);

            if transpose_ok {
                let mut c_fused = c_mat.clone();
                let active_solver = if promoted.is_some() {
                    &mut self.promoted_solver
                } else {
                    &mut self.solver
                };
                if active_solver.factor_schur_fused(
                    n_state,
                    &self.u_cols[..k_total],
                    &self.w_rows[..k_total],
                    c_fused.as_mut_slice(),
                ) {
                    *extra_resolves += 1;
                    if y_t_opt.is_some() {
                        *extra_resolves += 1;
                    }
                    let z_b: Vec<f64> = if let Some(pre) = ext.pre_solved_zb {
                        pre.to_vec()
                    } else {
                        let mut zb = ext.b_dir.to_vec();
                        let active_solver = if promoted.is_some() {
                            &mut self.promoted_solver
                        } else {
                            &mut self.solver
                        };
                        active_solver
                            .resolve(&mut zb)
                            .map_err(|e| format!("CPF z_b resolve failed: {e}"))?;
                        *extra_resolves += 1;
                        zb
                    };
                    let sigma_min_s = if ext.compute_sigma_min_s {
                        Some(c_fused.clone().svd(false, false).singular_values.min())
                    } else {
                        None
                    };

                    let mut s_cpf = DMatrix::<f64>::zeros(k_total + 1, k_total + 1);
                    let mut r_cpf = DVector::<f64>::zeros(k_total + 1);
                    let d0 = promoted.map_or(self.f0.as_slice(), |p| p.f0.as_slice());

                    for i in 0..k_total {
                        for j in 0..k_total {
                            s_cpf[(i, j)] = c_fused[(i, j)];
                        }
                        let w_zb: f64 = self.w_rows[i].iter().map(|&(col, val)| val * z_b[col]).sum();
                        s_cpf[(i, k_total)] = border.c_alpha[i] + w_zb;
                        if !ext.is_tangent {
                            let w_d0: f64 =
                                self.w_rows[i].iter().map(|&(col, val)| val * d0[col]).sum();
                            r_cpf[i] = -border.phi[i] - w_d0;
                        }
                    }

                    if let (Some(tx), Some(Ok(y_t))) = (ext.t_x0, y_t_opt) {
                        let tu = ext.t_u.unwrap();
                        for j in 0..k_total {
                            // (t_x0^T J0^{-1}) U_j = (J0^{-T} t_x0)^T U_j = y_t^T U_j
                            let tx_zj: f64 =
                                self.u_cols[j].iter().map(|&(row, val)| y_t[row] * val).sum();
                            s_cpf[(k_total, j)] = tu[j] - tx_zj;
                        }
                        let tx_zb: f64 = tx.iter().zip(&z_b).map(|(&a, &b)| a * b).sum();
                        s_cpf[(k_total, k_total)] = ext.t_alpha + tx_zb;
                        if ext.is_tangent {
                            r_cpf[k_total] = 1.0;
                        } else {
                            let tx_d0: f64 = tx.iter().zip(d0).map(|(&a, &b)| a * b).sum();
                            r_cpf[k_total] = -ext.g_arc - tx_d0;
                        }
                    } else {
                        s_cpf[(k_total, k_total)] = 1.0;
                        r_cpf[k_total] = 1.0;
                    }

                    let (sol, _) = solve_dense_schur(&s_cpf, &r_cpf, damping)
                        .ok_or_else(|| "CPF (k+1)x(k+1) fused Schur solve failed".to_string())?;
                    let delta_alpha = sol[k_total];
                    if !delta_alpha.is_finite() {
                        return Err("CPF delta_alpha is non-finite".into());
                    }
                    let delta_u: Vec<f64> = sol.as_slice()[..k_total].to_vec();

                    let mut delta_x0: Vec<f64> = if ext.is_tangent {
                        z_b.iter().map(|&z| delta_alpha * z).collect()
                    } else {
                        d0.iter()
                            .zip(&z_b)
                            .map(|(&d, &zb)| d + delta_alpha * zb)
                            .collect()
                    };
                    let active_solver = if promoted.is_some() {
                        &mut self.promoted_solver
                    } else {
                        &mut self.solver
                    };
                    active_solver.backsolve_schur_fused(n_state, &delta_u, &mut delta_x0);

                    return Ok(CpfSchurSolution {
                        delta_x0,
                        delta_u,
                        delta_alpha,
                        sigma_min_s,
                    });
                }
            }
        }

        // Fallback Path: dense multi-RHS Z = J0^{-1} [U_nz, optional b_dir].
        let need_zb_resolve = ext.pre_solved_zb.is_none();
        let (col_slot, n_nz_cols) = self.assemble_u_dense_slots(
            base,
            promoted,
            border,
            lambdas,
            remote_modes,
            usize::from(need_zb_resolve),
        );
        let total_rhs = if need_zb_resolve {
            let off = n_nz_cols * n_state;
            self.z_buf[off..off + n_state].copy_from_slice(ext.b_dir);
            n_nz_cols + 1
        } else {
            n_nz_cols
        };
        if total_rhs > 0 {
            let active_solver = if promoted.is_some() {
                &mut self.promoted_solver
            } else {
                &mut self.solver
            };
            let batch = &mut self.z_buf[..n_state * total_rhs];
            if options.use_multi_rhs {
                let strip_b = options.strip_width(n_state);
                for chunk in batch.chunks_mut(n_state * strip_b) {
                    active_solver
                        .resolve_multi(chunk, chunk.len() / n_state)
                        .map_err(|e| format!("CPF multi-RHS resolve failed: {e}"))?;
                }
            } else {
                for col in batch.chunks_exact_mut(n_state) {
                    active_solver
                        .resolve(col)
                        .map_err(|e| format!("CPF resolve failed: {e}"))?;
                }
            }
            *extra_resolves += total_rhs;
        }

        let z_b: &[f64] = match ext.pre_solved_zb {
            Some(pre) => pre,
            None => &self.z_buf[n_nz_cols * n_state..(n_nz_cols + 1) * n_state],
        };

        for (j, slot_opt) in col_slot.iter().enumerate() {
            let Some(slot) = *slot_opt else { continue };
            let zj = &self.z_buf[slot * n_state..(slot + 1) * n_state];
            for i in 0..k_total {
                let dot: f64 = self.w_rows[i].iter().map(|&(col, val)| val * zj[col]).sum();
                c_mat[(i, j)] -= dot;
            }
        }
        let sigma_min_s = if ext.compute_sigma_min_s {
            Some(c_mat.clone().svd(false, false).singular_values.min())
        } else {
            None
        };

        let d0 = promoted.map_or(self.f0.as_slice(), |p| p.f0.as_slice());
        let mut s_cpf = DMatrix::<f64>::zeros(k_total + 1, k_total + 1);
        let mut r_cpf = DVector::<f64>::zeros(k_total + 1);
        for i in 0..k_total {
            for j in 0..k_total {
                s_cpf[(i, j)] = c_mat[(i, j)];
            }
            let w_zb: f64 = self.w_rows[i].iter().map(|&(col, val)| val * z_b[col]).sum();
            s_cpf[(i, k_total)] = border.c_alpha[i] + w_zb;
            if !ext.is_tangent {
                let w_d0: f64 = self.w_rows[i].iter().map(|&(col, val)| val * d0[col]).sum();
                r_cpf[i] = -border.phi[i] - w_d0;
            }
        }

        if let Some(tx) = ext.t_x0 {
            let tu = ext.t_u.unwrap();
            for j in 0..k_total {
                let mut tx_zj = 0.0;
                if let Some(slot) = col_slot[j] {
                    let zj = &self.z_buf[slot * n_state..(slot + 1) * n_state];
                    tx_zj = tx.iter().zip(zj).map(|(&a, &b)| a * b).sum();
                }
                s_cpf[(k_total, j)] = tu[j] - tx_zj;
            }
            let tx_zb: f64 = tx.iter().zip(z_b).map(|(&a, &b)| a * b).sum();
            s_cpf[(k_total, k_total)] = ext.t_alpha + tx_zb;
            if ext.is_tangent {
                r_cpf[k_total] = 1.0;
            } else {
                let tx_d0: f64 = tx.iter().zip(d0).map(|(&a, &b)| a * b).sum();
                r_cpf[k_total] = -ext.g_arc - tx_d0;
            }
        } else {
            s_cpf[(k_total, k_total)] = 1.0;
            r_cpf[k_total] = 1.0;
        }

        let (sol, _) = solve_dense_schur(&s_cpf, &r_cpf, damping)
            .ok_or_else(|| "CPF (k+1)x(k+1) Schur solve failed".to_string())?;
        let delta_alpha = sol[k_total];
        if !delta_alpha.is_finite() {
            return Err("CPF delta_alpha is non-finite".into());
        }
        let delta_u: Vec<f64> = sol.as_slice()[..k_total].to_vec();

        let mut delta_x0: Vec<f64> = if ext.is_tangent {
            z_b.iter().map(|&z| delta_alpha * z).collect()
        } else {
            d0.iter()
                .zip(z_b)
                .map(|(&d, &zb)| d + delta_alpha * zb)
                .collect()
        };
        for (j, slot_opt) in col_slot.iter().enumerate() {
            let duj = delta_u[j];
            let Some(slot) = *slot_opt else { continue };
            if duj == 0.0 {
                continue;
            }
            let zj = &self.z_buf[slot * n_state..(slot + 1) * n_state];
            for (dst, &z) in delta_x0.iter_mut().zip(zj) {
                *dst -= duj * z;
            }
        }

        Ok(CpfSchurSolution {
            delta_x0,
            delta_u,
            delta_alpha,
            sigma_min_s,
        })
    }
}
