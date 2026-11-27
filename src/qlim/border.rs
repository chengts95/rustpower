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
    /// Separate solver instance used only when adaptive promotion (`k_local > k*(n0)`)
    /// triggers, leaving `self.solver` and its base symbolic cache untouched.
    promoted_solver: S,
    // Reusable column-major scratch for multi-RHS Schur solves (`n_state * nrhs`).
    z_buf: Vec<f64>,
    w_rows: Vec<Vec<(usize, f64)>>,
}

struct PromotedState {
    base: SharedQlimBaseline,
    j_pattern: JacobianCache,
    j_values: Vec<f64>,
    f0: Vec<f64>,
    specs: Vec<LocalPvSpec>,
    modes: Vec<LocalPvMode>,
    q_rel: Vec<f64>,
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
            promoted_solver: S::default(),
            z_buf: Vec::new(),
            w_rows: Vec::new(),
        }
    }
}

impl<S: Solve> QlimWorkspace<S> {
    pub fn reset_solver(&mut self) {
        self.solver.reset();
        self.promoted_solver.reset();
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
        let init_n_active = base.npq + base.npv;
        let init_n_state = base.npv + 2 * base.npq;

        if init_n_active >= n_bus || init_n_state == 0 {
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

        let mut pv_modes = vec![LocalPvMode::Pv; base.npv];
        let mut qlim_active = false;
        let n_remote = base.remote_groups.len();
        let mut lambdas = vec![0.0_f64; n_remote];
        let mut remote_modes = vec![RemoteMode::Regulating; n_remote];
        let mut remote_conflicting = vec![false; n_remote];

        // Optional promoted partition activated once when `k_local > k*(n0)`.
        let mut promoted: Option<PromotedState> = None;
        let mut promoted_buses = 0usize;

        // Track active unpromoted local PV bus -> border index lookup (`usize::MAX` if inactive).
        let mut perm_to_local_border = vec![usize::MAX; n_bus];
        let mut active_local_pv: Vec<usize> = Vec::new();
        let mut released_promoted: Vec<usize> = Vec::new();

        let mut factorizations = 0usize;
        let mut extra_resolves = 0usize;
        let mut max_border_size = 0usize;
        let mut last_residual = f64::INFINITY;
        let mut converged = false;
        let mut iters_done = 0usize;
        let mut last_error: Option<String> = None;
        let mut timings = QlimTimings::default();

        let mut iter = 0usize;
        while iter <= options.max_iter {
            let t_asm = Instant::now();

            // Select active baseline/partition view (base vs. privately promoted).
            let (npq, npv, n_active, n_state) = match &promoted {
                Some(p) => (
                    p.base.npq,
                    p.base.npv,
                    p.base.npq + p.base.npv,
                    p.base.npv + 2 * p.base.npq,
                ),
                None => (base.npq, base.npv, init_n_active, init_n_state),
            };

            // 1. Apply current remote-group Q_G(lambda) and promoted-PV Q into s_eff (PQ buses).
            {
                let cur_base = promoted.as_ref().map_or(base, |p| &p.base);
                for (g_idx, grp) in cur_base.remote_groups.iter().enumerate() {
                    let lam = lambdas[g_idx];
                    for m in &grp.members {
                        self.s_eff[m.perm_bus].im = cur_base.s_bus[m.perm_bus].im + m.q_at(lam);
                    }
                }
                if let Some(p) = &promoted {
                    for (p_idx, spec) in p.specs.iter().enumerate() {
                        let q_inj = match p.modes[p_idx] {
                            LocalPvMode::QMax => spec.q_max_pu,
                            LocalPvMode::QMin => spec.q_min_pu,
                            LocalPvMode::Pv => p.q_rel[p_idx],
                        };
                        self.s_eff[spec.perm_bus].im = spec.q_fixed_pu + q_inj;
                    }
                }
            }

            // 2. Evaluate I_bus and S_calc = V * conj(Y * V).
            {
                let cur_base = promoted.as_ref().map_or(base, |p| &p.base);
                csc_matvec_and_scalc(
                    cur_base.y_bus.col_offsets(),
                    cur_base.y_bus.row_indices(),
                    cur_base.y_bus.values(),
                    &self.v,
                    &mut self.ibus,
                    &mut self.s_calc,
                );
            }

            // 2b. Check base mismatch first so we do not trigger spurious local Q-limit
            //     clamping on unphysical flat-start reactive spikes at iter 0.
            let pre_norm_f0 = match &mut promoted {
                Some(p) => fill_f_from_scalc::<false>(
                    &self.s_calc,
                    &self.s_eff,
                    npq,
                    n_active,
                    &mut p.f0,
                ),
                None => fill_f_from_scalc::<false>(
                    &self.s_calc,
                    &self.s_eff,
                    npq,
                    n_active,
                    &mut self.f0,
                ),
            };
            if options.enable_local_qlim && !qlim_active && pre_norm_f0 < options.qlim_activation_tol
            {
                qlim_active = true;
            }

            // 3. Classify local PV buses (both unpromoted and promoted) via exact box-MCP.
            if options.enable_local_qlim && qlim_active {
                let mut any_released_snap = false;
                {
                    let cur_base = promoted.as_ref().map_or(base, |p| &p.base);
                    for (local_idx, spec) in cur_base.local_pv.iter().enumerate() {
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
                            any_released_snap = true;
                        }
                        pv_modes[local_idx] = new_mode;
                    }
                }
                if any_released_snap {
                    let cur_base = promoted.as_ref().map_or(base, |p| &p.base);
                    csc_matvec_and_scalc(
                        cur_base.y_bus.col_offsets(),
                        cur_base.y_bus.row_indices(),
                        cur_base.y_bus.values(),
                        &self.v,
                        &mut self.ibus,
                        &mut self.s_calc,
                    );
                }

                // Classify promoted local PV buses (now living in `0..npq`):
                // clamping uses zero border ports; release opens a 1-nonzero RVC-style port.
                if let Some(p) = &mut promoted {
                    for (p_idx, spec) in p.specs.iter().enumerate() {
                        let prev = p.modes[p_idx];
                        let q_check = if prev == LocalPvMode::Pv {
                            p.q_rel[p_idx]
                        } else {
                            self.s_calc[spec.perm_bus].im - spec.q_fixed_pu
                        };
                        let gamma = options.gamma_scale * spec.b_scale;
                        let new_mode = classify_local_pv(
                            q_check,
                            self.v_m[spec.perm_bus],
                            spec,
                            gamma,
                            prev,
                            options.allow_pv_release,
                        );
                        if prev != LocalPvMode::Pv && new_mode == LocalPvMode::Pv {
                            p.q_rel[p_idx] = if prev == LocalPvMode::QMax {
                                spec.q_max_pu
                            } else {
                                spec.q_min_pu
                            };
                        }
                        if new_mode != prev {
                            let q_inj = match new_mode {
                                LocalPvMode::QMax => spec.q_max_pu,
                                LocalPvMode::QMin => spec.q_min_pu,
                                LocalPvMode::Pv => p.q_rel[p_idx],
                            };
                            self.s_eff[spec.perm_bus].im = spec.q_fixed_pu + q_inj;
                        }
                        p.modes[p_idx] = new_mode;
                    }
                }
            }

            // 3b. Adaptive private promotion: when unpromoted active local PV count exceeds
            //     `k*(n0)`, absorb them into a private PQ partition once so the Schur border
            //     collapses back to ~0 while keeping `base` and `self.solver` untouched.
            if promoted.is_none() && options.enable_adaptive_promotion && qlim_active {
                let k_loc_now = pv_modes.iter().filter(|&&m| m != LocalPvMode::Pv).count();
                let k_star = options.promote_threshold(n_state);
                if k_loc_now > k_star {
                    timings.assemble += t_asm.elapsed();
                    let t_prom = Instant::now();
                    let promote_mask: Vec<bool> =
                        pv_modes.iter().map(|&m| m != LocalPvMode::Pv).collect();
                    let mut p_modes = Vec::with_capacity(k_loc_now);
                    let mut p_q_rel = Vec::with_capacity(k_loc_now);
                    for (local_idx, &m) in pv_modes.iter().enumerate() {
                        if m != LocalPvMode::Pv {
                            p_modes.push(m);
                            let spec = &base.local_pv[local_idx];
                            p_q_rel.push(if m == LocalPvMode::QMax {
                                spec.q_max_pu
                            } else {
                                spec.q_min_pu
                            });
                        }
                    }
                    let (p_base, p_specs, rel_from) = base.with_promoted_local_pvs(&promote_mask);
                    let p_j_pattern = JacobianCache::build_from_permuted(
                        p_base.y_bus.col_offsets(),
                        p_base.y_bus.row_indices(),
                        p_base.npv,
                        p_base.npq,
                    );
                    let p_nnz = p_j_pattern.j_row_indices.len();
                    let p_n_state = p_base.npv + 2 * p_base.npq;

                    // Permute current iterate vectors into the promoted bus ordering.
                    let old_v = self.v.clone();
                    let old_vm = self.v_m.clone();
                    let old_va = self.v_a.clone();
                    let old_vnorm = self.v_norm.clone();
                    let old_inv = self.inv_vmag.clone();
                    for (new_p, &old_p) in rel_from.iter().enumerate() {
                        self.v[new_p] = old_v[old_p];
                        self.v_m[new_p] = old_vm[old_p];
                        self.v_a[new_p] = old_va[old_p];
                        self.v_norm[new_p] = old_vnorm[old_p];
                        self.inv_vmag[new_p] = old_inv[old_p];
                        self.s_eff[new_p] = p_base.s_bus[new_p];
                    }

                    pv_modes = vec![LocalPvMode::Pv; p_base.npv];
                    self.promoted_solver.reset();
                    promoted_buses = p_specs.len();
                    promoted = Some(PromotedState {
                        base: p_base,
                        j_pattern: p_j_pattern,
                        j_values: vec![0.0; p_nnz],
                        f0: vec![0.0; p_n_state],
                        specs: p_specs,
                        modes: p_modes,
                        q_rel: p_q_rel,
                    });
                    timings.promote += t_prom.elapsed();
                    // Re-evaluate this same iteration cleanly on the promoted partition.
                    continue;
                }
            }

            // 4. Assemble active border list:
            //    `[active unpromoted local PV | released promoted PV | remote groups]`.
            active_local_pv.clear();
            released_promoted.clear();
            perm_to_local_border.fill(usize::MAX);
            {
                let cur_base = promoted.as_ref().map_or(base, |p| &p.base);
                for (local_idx, &mode) in pv_modes.iter().enumerate() {
                    if mode != LocalPvMode::Pv {
                        let b_idx = active_local_pv.len();
                        perm_to_local_border[cur_base.local_pv[local_idx].perm_bus] = b_idx;
                        active_local_pv.push(local_idx);
                    }
                }
            }
            if let Some(p) = &promoted {
                for (p_idx, &mode) in p.modes.iter().enumerate() {
                    if mode == LocalPvMode::Pv {
                        released_promoted.push(p_idx);
                    }
                }
            }
            let k_local = active_local_pv.len();
            let k_rel = released_promoted.len();
            let k_total = k_local + k_rel + n_remote;
            max_border_size = max_border_size.max(k_total);

            // 5. Base residual F0 = S_calc - S_eff (using SPEC_MINUS_CALC=false).
            let norm_f0 = match &mut promoted {
                Some(p) => fill_f_from_scalc::<false>(
                    &self.s_calc,
                    &self.s_eff,
                    npq,
                    n_active,
                    &mut p.f0,
                ),
                None => fill_f_from_scalc::<false>(
                    &self.s_calc,
                    &self.s_eff,
                    npq,
                    n_active,
                    &mut self.f0,
                ),
            };

            // 6. Border residuals Phi (and classify remote group modes via exact box-MCP).
            let mut phi = vec![0.0_f64; k_total];
            let mut norm_phi = 0.0_f64;
            {
                let cur_base = promoted.as_ref().map_or(base, |p| &p.base);
                for (b_idx, &local_idx) in active_local_pv.iter().enumerate() {
                    let spec = &cur_base.local_pv[local_idx];
                    let q_gen = self.s_calc[spec.perm_bus].im - spec.q_fixed_pu;
                    let res = match pv_modes[local_idx] {
                        LocalPvMode::QMax => q_gen - spec.q_max_pu,
                        LocalPvMode::QMin => q_gen - spec.q_min_pu,
                        LocalPvMode::Pv => 0.0,
                    };
                    phi[b_idx] = res;
                    norm_phi = norm_phi.max(res.abs());
                }
            }
            if let Some(p) = &promoted {
                for (r_idx, &p_idx) in released_promoted.iter().enumerate() {
                    let spec = &p.specs[p_idx];
                    let gamma = options.gamma_scale * spec.b_scale;
                    let dv = self.v_m[spec.perm_bus] - spec.v_set_pu;
                    let res = gamma * dv;
                    phi[k_local + r_idx] = res;
                    norm_phi = norm_phi.max(dv.abs()).max(res.abs());
                }
            }

            // Verify no inactive PV bus (or released promoted bus) still violates its Q limit.
            let mut norm_inactive_q_viol = 0.0_f64;
            if options.enable_local_qlim {
                let cur_base = promoted.as_ref().map_or(base, |p| &p.base);
                for (local_idx, spec) in cur_base.local_pv.iter().enumerate() {
                    if pv_modes[local_idx] == LocalPvMode::Pv {
                        let q_gen = self.s_calc[spec.perm_bus].im - spec.q_fixed_pu;
                        if q_gen > spec.q_max_pu {
                            norm_inactive_q_viol = norm_inactive_q_viol.max(q_gen - spec.q_max_pu);
                        } else if q_gen < spec.q_min_pu {
                            norm_inactive_q_viol = norm_inactive_q_viol.max(spec.q_min_pu - q_gen);
                        }
                    }
                }
                if let Some(p) = &promoted {
                    for (p_idx, spec) in p.specs.iter().enumerate() {
                        if p.modes[p_idx] == LocalPvMode::Pv {
                            let q_gen = self.s_calc[spec.perm_bus].im - spec.q_fixed_pu;
                            if q_gen > spec.q_max_pu {
                                norm_inactive_q_viol =
                                    norm_inactive_q_viol.max(q_gen - spec.q_max_pu);
                            } else if q_gen < spec.q_min_pu {
                                norm_inactive_q_viol =
                                    norm_inactive_q_viol.max(spec.q_min_pu - q_gen);
                            }
                        }
                    }
                }
            }

            {
                let cur_base = promoted.as_ref().map_or(base, |p| &p.base);
                for (g_idx, grp) in cur_base.remote_groups.iter().enumerate() {
                    let lam = lambdas[g_idx];
                    let v_t = self.v_m[grp.target_perm_bus];
                    let gamma = options.gamma_scale * grp.b_scale;
                    let (mode, res) = classify_remote_group(lam, v_t, grp, gamma);
                    remote_modes[g_idx] = mode;
                    phi[k_local + k_rel + g_idx] = res;
                    let physical_err = match mode {
                        RemoteMode::Regulating => (v_t - grp.v_set_pu).abs().max(res.abs()),
                        RemoteMode::AtMin | RemoteMode::AtMax => res.abs(),
                    };
                    norm_phi = norm_phi.max(physical_err);
                }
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

            // 7. Fill J0 (fixed reduced pattern of current partition) and solve J0 * delta_0 = -F0.
            let solve_res = match &mut promoted {
                Some(p) => {
                    fill_jacobian_v4::<false>(
                        &p.base.y_bus,
                        &self.v,
                        &self.v_norm,
                        &self.s_calc,
                        &p.j_pattern.j_col_ptrs,
                        &p.j_pattern.pq_ends,
                        &p.j_pattern.active_ends,
                        &p.j_pattern.diag_ptrs,
                        npv,
                        npq,
                        &mut p.j_values,
                    );
                    for x in &mut p.f0 {
                        *x = -*x;
                    }
                    timings.assemble += t_asm.elapsed();
                    let t_fac = Instant::now();
                    let ap_ptr = p.j_pattern.j_col_ptrs.as_ptr() as *mut usize;
                    let ai_ptr = p.j_pattern.j_row_indices.as_ptr() as *mut usize;
                    let ap = unsafe {
                        std::slice::from_raw_parts_mut(ap_ptr, p.j_pattern.j_col_ptrs.len())
                    };
                    let ai = unsafe {
                        std::slice::from_raw_parts_mut(ai_ptr, p.j_pattern.j_row_indices.len())
                    };
                    let r = self
                        .promoted_solver
                        .solve(ap, ai, &mut p.j_values, &mut p.f0, n_state);
                    timings.factor += t_fac.elapsed();
                    r
                }
                None => {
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
                    for x in &mut self.f0 {
                        *x = -*x;
                    }
                    timings.assemble += t_asm.elapsed();
                    let t_fac = Instant::now();
                    let ap_ptr = self.j_pattern.j_col_ptrs.as_ptr() as *mut usize;
                    let ai_ptr = self.j_pattern.j_row_indices.as_ptr() as *mut usize;
                    let ap = unsafe {
                        std::slice::from_raw_parts_mut(ap_ptr, self.j_pattern.j_col_ptrs.len())
                    };
                    let ai = unsafe {
                        std::slice::from_raw_parts_mut(ai_ptr, self.j_pattern.j_row_indices.len())
                    };
                    let r = self
                        .solver
                        .solve(ap, ai, &mut self.j_values, &mut self.f0, n_state);
                    timings.factor += t_fac.elapsed();
                    r
                }
            };
            if let Err(err) = solve_res {
                last_error = Some(format!("base J0 linear solve failed at iter {iter}: {err}"));
                iters_done = iter;
                break;
            }
            factorizations += 1;

            // 8. If border is non-empty, compute Schur complement S = C - W^T * (J0^{-1} U).
            let mut delta_u = vec![0.0_f64; k_total];
            if k_total > 0 {
                let t_u = Instant::now();
                if self.w_rows.len() < k_total {
                    self.w_rows.resize_with(k_total, Vec::new);
                }
                let mut c_mat = DMatrix::<f64>::zeros(k_total, k_total);

                // 8a. Assemble non-zero U_j columns into a contiguous column-major buffer.
                let needed = n_state * k_total;
                if self.z_buf.len() < needed {
                    self.z_buf.resize(needed, 0.0);
                }
                let mut col_slot: Vec<Option<usize>> = vec![None; k_total];
                let mut n_nz_cols = 0usize;
                {
                    let (cur_base, cur_pat) = match &promoted {
                        Some(p) => (&p.base, &p.j_pattern),
                        None => (base, &self.j_pattern),
                    };
                    for j in 0..k_total {
                        let off = n_nz_cols * n_state;
                        let col_slice = &mut self.z_buf[off..off + n_state];
                        col_slice.fill(0.0);
                        let u_nonzero = if j < k_local {
                            let g_perm = cur_base.local_pv[active_local_pv[j]].perm_bus;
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
                            let p = promoted.as_ref().unwrap();
                            let g_perm = p.specs[released_promoted[j - k_local]].perm_bus;
                            col_slice[n_active + g_perm] = -1.0;
                            true
                        } else {
                            let g_idx = j - k_local - k_rel;
                            let grp = &cur_base.remote_groups[g_idx];
                            let lam = lambdas[g_idx];
                            if remote_modes[g_idx] == RemoteMode::Regulating {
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
                }
                timings.assemble += t_u.elapsed();

                // Cache-aware multi-RHS strip-blocked solve `J0 * Z = U`.
                if n_nz_cols > 0 {
                    let t_res = Instant::now();
                    let batch = &mut self.z_buf[..n_state * n_nz_cols];
                    let active_solver = if promoted.is_some() {
                        &mut self.promoted_solver
                    } else {
                        &mut self.solver
                    };
                    let res = if options.use_multi_rhs {
                        let strip_b = options.strip_width(n_state);
                        let mut err = Ok(());
                        for chunk in batch.chunks_mut(n_state * strip_b) {
                            let nrhs = chunk.len() / n_state;
                            if let Err(e) = active_solver.resolve_multi(chunk, nrhs) {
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
                {
                    let (cur_base, cur_pat) = match &promoted {
                        Some(p) => (&p.base, &p.j_pattern),
                        None => (base, &self.j_pattern),
                    };
                    for i in 0..k_total {
                        self.w_rows[i].clear();
                        if i < k_local {
                            let g_perm = cur_base.local_pv[active_local_pv[i]].perm_bus;
                            fill_local_pv_w_and_c_row(
                                cur_base,
                                &cur_pat.pq_ends,
                                &cur_pat.active_ends,
                                &self.v,
                                &self.inv_vmag,
                                &self.s_calc,
                                g_perm,
                                i,
                                &perm_to_local_border,
                                &mut self.w_rows[i],
                                &mut c_mat,
                            );
                        } else if i < k_local + k_rel {
                            let p = promoted.as_ref().unwrap();
                            let spec = &p.specs[released_promoted[i - k_local]];
                            let gamma = options.gamma_scale * spec.b_scale;
                            self.w_rows[i].push((n_active + spec.perm_bus, gamma));
                        } else {
                            let g_idx = i - k_local - k_rel;
                            let grp = &cur_base.remote_groups[g_idx];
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
                }
                timings.assemble += t_w.elapsed();

                // 8c. Form dense k x k Schur complement S = C - W^T * Z and rhs = -Phi - W^T * delta_0.
                let t_sch = Instant::now();
                let cur_f0 = match &mut promoted {
                    Some(p) => &mut p.f0,
                    None => &mut self.f0,
                };
                let mut schur_s = c_mat;
                let mut schur_rhs = DVector::<f64>::zeros(k_total);
                for i in 0..k_total {
                    let mut w_dot_d0 = 0.0;
                    for &(col, val) in &self.w_rows[i] {
                        w_dot_d0 += val * cur_f0[col];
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

                // 8d. Solve S * delta_u = schur_rhs (with damped fallback if near-singular).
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
                        cur_f0[r] -= duj * zj[r];
                    }
                }
                timings.schur += t_sch.elapsed();
            }

            // 9. Apply step with voltage positivity guard (`|V| > 0.1` p.u.).
            let mut step_alpha = 1.0_f64;
            {
                let (cur_base, cur_f0) = match &promoted {
                    Some(p) => (&p.base, &p.f0),
                    None => (base, &self.f0),
                };
                for i in 0..npq {
                    let dvm = cur_f0[n_active + i];
                    if self.v_m[i] + step_alpha * dvm < 0.1 {
                        let allowed = (0.1 - self.v_m[i]) / dvm;
                        if allowed > 0.0 {
                            step_alpha = step_alpha.min(0.5 * allowed);
                        }
                    }
                }
                for (b_idx, &local_idx) in active_local_pv.iter().enumerate() {
                    let g_perm = cur_base.local_pv[local_idx].perm_bus;
                    let dvm = delta_u[b_idx];
                    if self.v_m[g_perm] + step_alpha * dvm < 0.1 {
                        let allowed = (0.1 - self.v_m[g_perm]) / dvm;
                        if allowed > 0.0 {
                            step_alpha = step_alpha.min(0.5 * allowed);
                        }
                    }
                }
            }

            {
                let cur_f0 = match &promoted {
                    Some(p) => &p.f0,
                    None => &self.f0,
                };
                for i in 0..n_active {
                    self.v_a[i] += step_alpha * cur_f0[i];
                }
                for i in 0..npq {
                    self.v_m[i] += step_alpha * cur_f0[n_active + i];
                }
            }
            {
                let cur_base = promoted.as_ref().map_or(base, |p| &p.base);
                for (b_idx, &local_idx) in active_local_pv.iter().enumerate() {
                    let g_perm = cur_base.local_pv[local_idx].perm_bus;
                    self.v_m[g_perm] += step_alpha * delta_u[b_idx];
                }
            }
            if let Some(p) = &mut promoted {
                for (r_idx, &p_idx) in released_promoted.iter().enumerate() {
                    p.q_rel[p_idx] += step_alpha * delta_u[k_local + r_idx];
                }
            }
            {
                let cur_base = promoted.as_ref().map_or(base, |p| &p.base);
                for g_idx in 0..n_remote {
                    let grp = &cur_base.remote_groups[g_idx];
                    let next_lam = lambdas[g_idx] + step_alpha * delta_u[k_local + k_rel + g_idx];
                    lambdas[g_idx] = next_lam.clamp(grp.lambda_min, grp.lambda_max);
                }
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

            iter += 1;
            iters_done = iter;
        }

        // Map voltages, statuses, and reactive generation back to original physical bus order.
        let final_base = promoted.as_ref().map_or(base, |p| &p.base);
        let final_n_active = final_base.npq + final_base.npv;
        let mut voltage = DVector::zeros(n_bus);
        let mut bus_status = vec![BusQStatus::Pq; n_bus];
        let mut bus_q_gen_mvar = vec![0.0; n_bus];

        for perm in 0..n_bus {
            let orig = final_base.from_perm[perm];
            voltage[orig] = self.v[perm];
            bus_q_gen_mvar[orig] = (self.s_calc[perm].im - final_base.s_bus[perm].im) * base.sbase;
            if perm >= final_n_active {
                bus_status[orig] = BusQStatus::Slack;
            }
        }
        for (local_idx, spec) in final_base.local_pv.iter().enumerate() {
            bus_status[spec.orig_bus] = match pv_modes[local_idx] {
                LocalPvMode::Pv => BusQStatus::Pv,
                LocalPvMode::QMin => BusQStatus::QMin,
                LocalPvMode::QMax => BusQStatus::QMax,
            };
            bus_q_gen_mvar[spec.orig_bus] =
                (self.s_calc[spec.perm_bus].im - spec.q_fixed_pu) * base.sbase;
        }
        if let Some(p) = &promoted {
            for (p_idx, spec) in p.specs.iter().enumerate() {
                bus_status[spec.orig_bus] = match p.modes[p_idx] {
                    LocalPvMode::Pv => BusQStatus::Pv,
                    LocalPvMode::QMin => BusQStatus::QMin,
                    LocalPvMode::QMax => BusQStatus::QMax,
                };
                bus_q_gen_mvar[spec.orig_bus] =
                    (self.s_calc[spec.perm_bus].im - spec.q_fixed_pu) * base.sbase;
            }
        }

        let mut remote_results = Vec::with_capacity(n_remote);
        for (g_idx, grp) in final_base.remote_groups.iter().enumerate() {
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
            promoted_buses,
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
