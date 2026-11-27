//! Fixed-pattern bordered Schur-complement Semismooth Newton solver.
//!
//! Keeps the base reduced Jacobian `J0` (`(2*npq + npv) x (2*npq + npv)`)
//! completely unchanged across all iterations and PV<->PQ / remote-voltage switches.
//! Only the currently active local Q-limited PV buses and configured remote voltage
//! control groups enter the `k x k` Schur-complement border:
//!
//!   [ J0   U ] [ delta_0 ]   [ -F0  ]
//!   [ W^T  C ] [ delta_u ] = [ -Phi ]
//!
//! Each Newton iteration performs ONE refactorization of `J0` (reusing symbolic
//! analysis), solves `J0 delta_0 = -F0`, reuses the same numeric factors via
//! `Solve::resolve` for the `k` border columns `J0 Z = U`, solves the tiny dense
//! `k x k` Schur complement `S = C - W^T Z`, and recovers `delta_0 -= Z delta_u`.

use std::time::Instant;

use bevy_ecs::prelude::Resource;
use nalgebra::{DMatrix, DVector};
use num_complex::Complex64;

use crate::basic::{
    jacobian_cache::JacobianCache,
    new_dsdvbus4::fill_jacobian_v4,
    newtonpf::{csc_matvec_and_scalc, fill_f_from_scalc},
    solver::Solve,
};

use super::model::{
    BusQStatus, LocalPvSpec, PreparedRemoteGroup, QlimOptions, QlimReport, QlimTimings,
    RemoteGroupResult, RemoteGroupStatus, SharedQlimBaseline,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LocalPvMode {
    Pv,
    QMin,
    QMax,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RemoteMode {
    Regulating,
    AtMin,
    AtMax,
}

/// Private numerical workspace owned by the QLim SubApp.
#[derive(Resource)]
pub struct QlimWorkspace<S: Solve> {
    j_pattern: JacobianCache,
    j_values: Vec<f64>,
    ibus: Vec<Complex64>,
    s_calc: Vec<Complex64>,
    s_eff: Vec<Complex64>,
    f0: Vec<f64>,
    v: Vec<Complex64>,
    v_m: Vec<f64>,
    v_a: Vec<f64>,
    v_norm: Vec<Complex64>,
    inv_vmag: Vec<f64>,
    solver: S,
    // Reusable column-major scratch for multi-RHS Schur solves (`n_state * nrhs`).
    z_buf: Vec<f64>,
    w_rows: Vec<Vec<(usize, f64)>>,
}

impl<S: Solve + Default> QlimWorkspace<S> {
    pub fn from_baseline(base: &SharedQlimBaseline) -> Self {
        let n_bus = base.y_bus.ncols();
        let n_state = base.npv + 2 * base.npq;
        let j_pattern = JacobianCache::build_from_permuted(
            base.y_bus.col_offsets(),
            base.y_bus.row_indices(),
            base.npv,
            base.npq,
        );
        let nnz = j_pattern.j_row_indices.len();
        Self {
            j_pattern,
            j_values: vec![0.0; nnz],
            ibus: vec![Complex64::new(0.0, 0.0); n_bus],
            s_calc: vec![Complex64::new(0.0, 0.0); n_bus],
            s_eff: vec![Complex64::new(0.0, 0.0); n_bus],
            f0: vec![0.0; n_state],
            v: vec![Complex64::new(1.0, 0.0); n_bus],
            v_m: vec![1.0; n_bus],
            v_a: vec![0.0; n_bus],
            v_norm: vec![Complex64::new(1.0, 0.0); n_bus],
            inv_vmag: vec![1.0; n_bus],
            solver: S::default(),
            z_buf: Vec::new(),
            w_rows: Vec::new(),
        }
    }
}

impl<S: Solve> QlimWorkspace<S> {
    pub fn reset_solver(&mut self) {
        self.solver.reset();
    }

    /// Run one complete bordered Schur-complement Semismooth Newton solve.
    pub fn solve(&mut self, base: &SharedQlimBaseline, options: &QlimOptions) -> QlimReport {
        let started = Instant::now();
        if let Err(err) = options.validate() {
            return QlimReport {
                error: Some(err),
                elapsed: started.elapsed(),
                ..Default::default()
            };
        }

        let n_bus = base.y_bus.ncols();
        let npq = base.npq;
        let npv = base.npv;
        let n_active = npq + npv;
        let n_state = npv + 2 * npq;

        if n_active >= n_bus || n_state == 0 {
            return QlimReport {
                error: Some("invalid bus partition: missing slack bus or empty active set".into()),
                elapsed: started.elapsed(),
                ..Default::default()
            };
        }

        // Initialize state from baseline.
        for i in 0..n_bus {
            let vi = base.v_bus_init[i];
            self.v[i] = vi;
            let vm = vi.norm();
            let va = vi.arg();
            self.v_m[i] = vm;
            self.v_a[i] = va;
            self.v_norm[i] = Complex64::from_polar(1.0, va);
            self.inv_vmag[i] = 1.0 / vm;
            self.s_eff[i] = base.s_bus[i];
        }

        let mut pv_modes = vec![LocalPvMode::Pv; npv];
        let mut qlim_active = false;
        let n_remote = base.remote_groups.len();
        let mut lambdas = vec![0.0_f64; n_remote];
        let mut remote_modes = vec![RemoteMode::Regulating; n_remote];
        let mut remote_conflicting = vec![false; n_remote];

        // Track active local PV bus -> border index lookup (`usize::MAX` if inactive).
        let mut perm_to_local_border = vec![usize::MAX; n_bus];
        let mut active_local_pv: Vec<usize> = Vec::new(); // indices into `base.local_pv`

        let mut factorizations = 0usize;
        let mut extra_resolves = 0usize;
        let mut max_border_size = 0usize;
        let mut last_residual = f64::INFINITY;
        let mut converged = false;
        let mut iters_done = 0usize;
        let mut last_error: Option<String> = None;
        let mut timings = QlimTimings::default();

        // Raw immutable-as-mut slices for `Solve::solve` signature (Ap/Ai are never mutated).
        let ap_ptr = self.j_pattern.j_col_ptrs.as_ptr() as *mut usize;
        let ap_len = self.j_pattern.j_col_ptrs.len();
        let ai_ptr = self.j_pattern.j_row_indices.as_ptr() as *mut usize;
        let ai_len = self.j_pattern.j_row_indices.len();

        for iter in 0..=options.max_iter {
            let t_asm = Instant::now();
            // 1. Apply current remote-group Q_G(lambda) into s_eff (PQ buses).
            for (g_idx, grp) in base.remote_groups.iter().enumerate() {
                let lam = lambdas[g_idx];
                for m in &grp.members {
                    self.s_eff[m.perm_bus].im = base.s_bus[m.perm_bus].im + m.q_at(lam);
                }
            }

            // 2. Evaluate I_bus and S_calc = V * conj(Y * V).
            csc_matvec_and_scalc(
                base.y_bus.col_offsets(),
                base.y_bus.row_indices(),
                base.y_bus.values(),
                &self.v,
                &mut self.ibus,
                &mut self.s_calc,
            );

            // 2b. Check base mismatch first so we do not trigger spurious local Q-limit
            //     clamping on unphysical flat-start reactive spikes at iter 0.
            let pre_norm_f0 = fill_f_from_scalc::<false>(
                &self.s_calc,
                &self.s_eff,
                npq,
                n_active,
                &mut self.f0,
            );
            if options.enable_local_qlim && !qlim_active && pre_norm_f0 < options.qlim_activation_tol {
                qlim_active = true;
            }

            // 3. Classify local PV buses via box-MCP `mid(Q_g - Q_max, gamma*(|V|-V_set), Q_g - Q_min)`.
            //    When a clamped bus releases back to Pv, snap |V_g| -> V_set and refresh S_calc
            //    so every non-bordered PV bus stays strictly at its voltage setpoint.
            if options.enable_local_qlim && qlim_active && npv > 0 {
                let mut any_released = false;
                for (local_idx, spec) in base.local_pv.iter().enumerate() {
                    let q_gen = self.s_calc[spec.perm_bus].im - spec.q_fixed_pu;
                    let gamma = options.gamma_scale * spec.b_scale;
                    let new_mode = classify_local_pv(
                        q_gen,
                        self.v_m[spec.perm_bus],
                        spec,
                        gamma,
                        pv_modes[local_idx],
                        options.allow_pv_release,
                    );
                    if new_mode == LocalPvMode::Pv && pv_modes[local_idx] != LocalPvMode::Pv {
                        self.v_m[spec.perm_bus] = spec.v_set_pu;
                        self.inv_vmag[spec.perm_bus] = 1.0 / spec.v_set_pu;
                        self.v[spec.perm_bus] = spec.v_set_pu * self.v_norm[spec.perm_bus];
                        any_released = true;
                    }
                    pv_modes[local_idx] = new_mode;
                }
                if any_released {
                    csc_matvec_and_scalc(
                        base.y_bus.col_offsets(),
                        base.y_bus.row_indices(),
                        base.y_bus.values(),
                        &self.v,
                        &mut self.ibus,
                        &mut self.s_calc,
                    );
                }
            }

            // 4. Assemble active border list: `[active local PV buses | remote groups]`.
            active_local_pv.clear();
            perm_to_local_border.fill(usize::MAX);
            for (local_idx, &mode) in pv_modes.iter().enumerate() {
                if mode != LocalPvMode::Pv {
                    let b_idx = active_local_pv.len();
                    perm_to_local_border[base.local_pv[local_idx].perm_bus] = b_idx;
                    active_local_pv.push(local_idx);
                }
            }
            let k_local = active_local_pv.len();
            let k_total = k_local + n_remote;
            max_border_size = max_border_size.max(k_total);

            // 5. Base residual F0 = S_calc - S_eff (using SPEC_MINUS_CALC=false).
            let norm_f0 = fill_f_from_scalc::<false>(
                &self.s_calc,
                &self.s_eff,
                npq,
                n_active,
                &mut self.f0,
            );

            // 6. Border residuals Phi (and classify remote group modes via exact box-MCP).
            let mut phi = vec![0.0_f64; k_total];
            let mut norm_phi = 0.0_f64;
            for (b_idx, &local_idx) in active_local_pv.iter().enumerate() {
                let spec = &base.local_pv[local_idx];
                let q_gen = self.s_calc[spec.perm_bus].im - spec.q_fixed_pu;
                let res = match pv_modes[local_idx] {
                    LocalPvMode::QMax => q_gen - spec.q_max_pu,
                    LocalPvMode::QMin => q_gen - spec.q_min_pu,
                    LocalPvMode::Pv => 0.0,
                };
                phi[b_idx] = res;
                norm_phi = norm_phi.max(res.abs());
            }

            // Also verify no inactive PV bus still violates its Q limit (guard after release snap).
            let mut norm_inactive_q_viol = 0.0_f64;
            if options.enable_local_qlim {
                for (local_idx, spec) in base.local_pv.iter().enumerate() {
                    if pv_modes[local_idx] == LocalPvMode::Pv {
                        let q_gen = self.s_calc[spec.perm_bus].im - spec.q_fixed_pu;
                        if q_gen > spec.q_max_pu {
                            norm_inactive_q_viol = norm_inactive_q_viol.max(q_gen - spec.q_max_pu);
                        } else if q_gen < spec.q_min_pu {
                            norm_inactive_q_viol = norm_inactive_q_viol.max(spec.q_min_pu - q_gen);
                        }
                    }
                }
            }

            for (g_idx, grp) in base.remote_groups.iter().enumerate() {
                let lam = lambdas[g_idx];
                let v_t = self.v_m[grp.target_perm_bus];
                let gamma = options.gamma_scale * grp.b_scale;
                let (mode, res) = classify_remote_group(lam, v_t, grp, gamma);
                remote_modes[g_idx] = mode;
                phi[k_local + g_idx] = res;
                // Report voltage residual in p.u. for convergence check alongside scaled residual.
                let physical_err = match mode {
                    RemoteMode::Regulating => (v_t - grp.v_set_pu).abs().max(res.abs()),
                    RemoteMode::AtMin | RemoteMode::AtMax => res.abs(),
                };
                norm_phi = norm_phi.max(physical_err);
            }

            last_residual = norm_f0.max(norm_phi).max(norm_inactive_q_viol);
            if last_residual < options.tol && (!options.enable_local_qlim || qlim_active) {
                timings.assemble += t_asm.elapsed();
                converged = true;
                iters_done = iter;
                break;
            }
            if iter == options.max_iter {
                timings.assemble += t_asm.elapsed();
                iters_done = iter;
                break;
            }

            // 7. Fill J0 (fixed reduced pattern) and solve J0 * delta_0 = -F0.
            fill_jacobian_v4::<false>(
                &base.y_bus,
                &self.v,
                &self.v_norm,
                &self.s_calc,
                &self.j_pattern.j_col_ptrs,
                &self.j_pattern.pq_ends,
                &self.j_pattern.active_ends,
                &self.j_pattern.diag_ptrs,
                npv,
                npq,
                &mut self.j_values,
            );

            // Solve J0 * delta_0 = -F0 in place in `self.f0`.
            for x in &mut self.f0 {
                *x = -*x;
            }
            timings.assemble += t_asm.elapsed();

            let t_fac = Instant::now();
            let ap = unsafe { std::slice::from_raw_parts_mut(ap_ptr, ap_len) };
            let ai = unsafe { std::slice::from_raw_parts_mut(ai_ptr, ai_len) };
            if let Err(err) = self
                .solver
                .solve(ap, ai, &mut self.j_values, &mut self.f0, n_state)
            {
                last_error = Some(format!("base J0 linear solve failed at iter {iter}: {err}"));
                iters_done = iter;
                break;
            }
            timings.factor += t_fac.elapsed();
            factorizations += 1;

            // 8. If border is non-empty, compute Schur complement S = C - W^T * (J0^{-1} U).
            let mut delta_u = vec![0.0_f64; k_total];
            if k_total > 0 {
                let t_u = Instant::now();
                if self.w_rows.len() < k_total {
                    self.w_rows.resize_with(k_total, Vec::new);
                }
                let mut c_mat = DMatrix::<f64>::zeros(k_total, k_total);

                // 8a. Assemble non-zero U_j columns into a contiguous column-major buffer
                //     and solve `J0 * Z = U` in a single batched `resolve_multi` call.
                let needed = n_state * k_total;
                if self.z_buf.len() < needed {
                    self.z_buf.resize(needed, 0.0);
                }
                let mut col_slot: Vec<Option<usize>> = vec![None; k_total];
                let mut n_nz_cols = 0usize;
                for j in 0..k_total {
                    let off = n_nz_cols * n_state;
                    let col_slice = &mut self.z_buf[off..off + n_state];
                    col_slice.fill(0.0);
                    let u_nonzero = if j < k_local {
                        let g_perm = base.local_pv[active_local_pv[j]].perm_bus;
                        fill_local_pv_u_col(
                            base,
                            &self.j_pattern.pq_ends,
                            &self.j_pattern.active_ends,
                            &self.v,
                            &self.inv_vmag,
                            &self.s_calc,
                            g_perm,
                            col_slice,
                        );
                        true
                    } else {
                        let g_idx = j - k_local;
                        let grp = &base.remote_groups[g_idx];
                        let lam = lambdas[g_idx];
                        if remote_modes[g_idx] == RemoteMode::Regulating {
                            // U_m = dF0/dlambda_m = -sum_{i in active} alpha_i * e_{Q_{g_i}}
                            let eps = 1e-12;
                            let mut any_unsat = false;
                            for m in &grp.members {
                                if m.is_unsaturated(lam, eps) {
                                    col_slice[n_active + m.perm_bus] -= m.alpha;
                                    any_unsat = true;
                                }
                            }
                            if !any_unsat {
                                for m in &grp.members {
                                    let raw = m.q0_pu + m.alpha * lam;
                                    if raw >= m.q_min_pu - 1e-9 && raw <= m.q_max_pu + 1e-9 {
                                        col_slice[n_active + m.perm_bus] -= m.alpha;
                                        any_unsat = true;
                                    }
                                }
                            }
                            any_unsat
                        } else {
                            false
                        }
                    };
                    if u_nonzero {
                        col_slot[j] = Some(n_nz_cols);
                        n_nz_cols += 1;
                    }
                }
                timings.assemble += t_u.elapsed();

                if n_nz_cols > 0 {
                    let t_res = Instant::now();
                    let batch = &mut self.z_buf[..n_state * n_nz_cols];
                    let res = if options.use_multi_rhs {
                        self.solver.resolve_multi(batch, n_nz_cols)
                    } else {
                        let mut err = Ok(());
                        for col in batch.chunks_exact_mut(n_state) {
                            if let Err(e) = self.solver.resolve(col) {
                                err = Err(e);
                                break;
                            }
                        }
                        err
                    };
                    timings.resolve += t_res.elapsed();
                    if let Err(err) = res {
                        last_error = Some(format!(
                            "bordered J0 resolve failed at iter {iter}: {err}"
                        ));
                        iters_done = iter;
                        break;
                    }
                    extra_resolves += n_nz_cols;
                }

                // 8b. Assemble sparse W_i rows and dense C_{i,*} entries.
                let t_w = Instant::now();
                for i in 0..k_total {
                    self.w_rows[i].clear();
                    if i < k_local {
                        let g_perm = base.local_pv[active_local_pv[i]].perm_bus;
                        fill_local_pv_w_and_c_row(
                            base,
                            &self.j_pattern.pq_ends,
                            &self.j_pattern.active_ends,
                            &self.v,
                            &self.inv_vmag,
                            &self.s_calc,
                            g_perm,
                            i,
                            &perm_to_local_border,
                            &mut self.w_rows[i],
                            &mut c_mat,
                        );
                    } else {
                        let g_idx = i - k_local;
                        let grp = &base.remote_groups[g_idx];
                        let gamma = options.gamma_scale * grp.b_scale;
                        match remote_modes[g_idx] {
                            RemoteMode::Regulating => {
                                let target_perm = grp.target_perm_bus;
                                if target_perm < npq {
                                    self.w_rows[i].push((n_active + target_perm, gamma));
                                } else if perm_to_local_border[target_perm] != usize::MAX {
                                    c_mat[(i, perm_to_local_border[target_perm])] = gamma;
                                }
                            }
                            RemoteMode::AtMin | RemoteMode::AtMax => {
                                c_mat[(i, i)] = 1.0;
                            }
                        }
                    }
                }
                timings.assemble += t_w.elapsed();

                // 8c. Form dense k x k Schur complement S = C - W^T * Z and rhs = -Phi - W^T * delta_0.
                let t_sch = Instant::now();
                let mut schur_s = c_mat;
                let mut schur_rhs = DVector::<f64>::zeros(k_total);
                for i in 0..k_total {
                    let mut w_dot_d0 = 0.0;
                    for &(col, val) in &self.w_rows[i] {
                        w_dot_d0 += val * self.f0[col];
                    }
                    schur_rhs[i] = -phi[i] - w_dot_d0;
                    for (j, slot_opt) in col_slot.iter().enumerate() {
                        let Some(slot) = *slot_opt else {
                            continue;
                        };
                        let zj = &self.z_buf[slot * n_state..(slot + 1) * n_state];
                        let mut w_dot_zj = 0.0;
                        for &(col, val) in &self.w_rows[i] {
                            w_dot_zj += val * zj[col];
                        }
                        schur_s[(i, j)] -= w_dot_zj;
                    }
                }

                // 8d. Solve S * delta_u = schur_rhs (with SVD/damped fallback if near-singular).
                let sol = schur_s.clone().lu().solve(&schur_rhs).or_else(|| {
                    for g_idx in 0..n_remote {
                        if remote_modes[g_idx] == RemoteMode::Regulating {
                            remote_conflicting[g_idx] = true;
                        }
                    }
                    let mut damped = schur_s.transpose() * &schur_s;
                    for d in 0..k_total {
                        damped[(d, d)] += options.schur_damping;
                    }
                    let rhs_n = schur_s.transpose() * &schur_rhs;
                    damped.lu().solve(&rhs_n)
                });
                let Some(du) = sol else {
                    last_error = Some(format!(
                        "Schur complement solve failed at iter {iter} (k={k_total})"
                    ));
                    iters_done = iter;
                    break;
                };
                for j in 0..k_total {
                    delta_u[j] = du[j];
                }

                // 8e. Recover base step: delta_0 <- delta_0 - Z * delta_u.
                for (j, slot_opt) in col_slot.iter().enumerate() {
                    let duj = delta_u[j];
                    let Some(slot) = *slot_opt else {
                        continue;
                    };
                    if duj == 0.0 {
                        continue;
                    }
                    let zj = &self.z_buf[slot * n_state..(slot + 1) * n_state];
                    for r in 0..n_state {
                        self.f0[r] -= duj * zj[r];
                    }
                }
                timings.schur += t_sch.elapsed();
            }

            // 9. Apply step with voltage positivity guard (`|V| > 0.1` p.u.).
            let mut step_alpha = 1.0_f64;
            for i in 0..npq {
                let dvm = self.f0[n_active + i];
                if self.v_m[i] + step_alpha * dvm < 0.1 {
                    let allowed = (0.1 - self.v_m[i]) / dvm;
                    if allowed > 0.0 {
                        step_alpha = step_alpha.min(0.5 * allowed);
                    }
                }
            }
            for (b_idx, &local_idx) in active_local_pv.iter().enumerate() {
                let g_perm = base.local_pv[local_idx].perm_bus;
                let dvm = delta_u[b_idx];
                if self.v_m[g_perm] + step_alpha * dvm < 0.1 {
                    let allowed = (0.1 - self.v_m[g_perm]) / dvm;
                    if allowed > 0.0 {
                        step_alpha = step_alpha.min(0.5 * allowed);
                    }
                }
            }

            for i in 0..n_active {
                self.v_a[i] += step_alpha * self.f0[i];
            }
            for i in 0..npq {
                self.v_m[i] += step_alpha * self.f0[n_active + i];
            }
            for (b_idx, &local_idx) in active_local_pv.iter().enumerate() {
                let g_perm = base.local_pv[local_idx].perm_bus;
                self.v_m[g_perm] += step_alpha * delta_u[b_idx];
            }
            for g_idx in 0..n_remote {
                let grp = &base.remote_groups[g_idx];
                let next_lam = lambdas[g_idx] + step_alpha * delta_u[k_local + g_idx];
                // Clamp gently only if stepping far outside finite group bounds to keep
                // active-set classification clean without stalling.
                lambdas[g_idx] = next_lam.clamp(grp.lambda_min, grp.lambda_max);
            }

            // Refresh complex voltage representation.
            for i in 0..n_active {
                let vm = self.v_m[i];
                let va = self.v_a[i];
                let unit = Complex64::from_polar(1.0, va);
                self.v_norm[i] = unit;
                self.v[i] = vm * unit;
                self.inv_vmag[i] = 1.0 / vm;
            }

            iters_done = iter + 1;
        }

        // Map voltages, statuses, and reactive generation back to original physical bus order.
        let mut voltage = DVector::zeros(n_bus);
        let mut bus_status = vec![BusQStatus::Pq; n_bus];
        let mut bus_q_gen_mvar = vec![0.0; n_bus];

        for perm in 0..n_bus {
            let orig = base.from_perm[perm];
            voltage[orig] = self.v[perm];
            bus_q_gen_mvar[orig] = (self.s_calc[perm].im - base.s_bus[perm].im) * base.sbase;
            if perm >= n_active {
                bus_status[orig] = BusQStatus::Slack;
            }
        }
        for (local_idx, spec) in base.local_pv.iter().enumerate() {
            bus_status[spec.orig_bus] = match pv_modes[local_idx] {
                LocalPvMode::Pv => BusQStatus::Pv,
                LocalPvMode::QMin => BusQStatus::QMin,
                LocalPvMode::QMax => BusQStatus::QMax,
            };
            bus_q_gen_mvar[spec.orig_bus] =
                (self.s_calc[spec.perm_bus].im - spec.q_fixed_pu) * base.sbase;
        }

        let mut remote_results = Vec::with_capacity(n_remote);
        for (g_idx, grp) in base.remote_groups.iter().enumerate() {
            let lam = lambdas[g_idx];
            let mut member_q_pu = Vec::with_capacity(grp.members.len());
            for m in &grp.members {
                let q = m.q_at(lam);
                bus_status[m.orig_bus] = BusQStatus::RemoteControlledGen;
                bus_q_gen_mvar[m.orig_bus] = q * base.sbase;
                member_q_pu.push((m.orig_bus, q));
            }
            let status = if remote_conflicting[g_idx] && !converged {
                RemoteGroupStatus::Conflicting
            } else {
                match remote_modes[g_idx] {
                    RemoteMode::Regulating => RemoteGroupStatus::Regulating,
                    RemoteMode::AtMin => RemoteGroupStatus::AllAtQMin,
                    RemoteMode::AtMax => RemoteGroupStatus::AllAtQMax,
                }
            };
            remote_results.push(RemoteGroupResult {
                target_bus_index: grp.target_orig_bus,
                v_set_pu: grp.v_set_pu,
                v_actual_pu: self.v_m[grp.target_perm_bus],
                lambda: lam,
                status,
                member_q_pu,
            });
        }

        QlimReport {
            converged,
            iterations: iters_done,
            factorizations,
            extra_resolves,
            max_residual: last_residual,
            max_border_size,
            voltage,
            bus_status,
            bus_q_gen_mvar,
            remote_groups: remote_results,
            timings,
            elapsed: started.elapsed(),
            error: last_error,
        }
    }
}

/// Box-MCP classification for a local PV bus:
/// `Phi = mid(Q_g - Q_max, gamma*(|V| - V_set), Q_g - Q_min)`.
#[inline]
fn classify_local_pv(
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
/// `Phi = mid(lambda - lambda_max, gamma*(|V_target| - V_set), lambda - lambda_min)`.
#[inline]
fn classify_remote_group(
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
fn fill_local_pv_u_col(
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

/// Fill sparse row `W_g^T = dQ_g / dx_0` and dense row entries `C[row, *] = dQ_g / d|V_{g'}|`
/// using the exact conjugate-mirror sweep and branch-free `(pq_ends[g], active_ends[g])` slices.
#[allow(clippy::too_many_arguments)]
fn fill_local_pv_w_and_c_row(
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
