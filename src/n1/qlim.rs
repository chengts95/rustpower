//! Worker-private Box-MCP Q-limit and coordinated RVC solvers (`DeltaSchur` and `Global`)
//! operating directly on `N1Worker`'s patched buffers and borrowed `SharedBaseline`.

use std::time::Instant;

use nalgebra::{DMatrix, DVector};
use num_complex::Complex64;

use crate::{
    basic::newtonpf::{csc_matvec_and_scalc, fill_f_from_scalc},
    kron_ecs::math::{classify_scalar_rvc, row_q_pair, tighten_vm_damping},
    qlim::kernels::{
        LocalPvMode, RemoteMode, classify_local_pv, fill_remote_u_col_sparse, solve_dense_schur,
    },
};

use super::{
    numeric::{fill_jacobian, fill_jacobian_global_masked},
    solver::{CaseStatus, N1QlimBackend, N1Worker, SharedBaseline, SharedQlimSpec, SolveStage},
};

#[derive(Clone, Copy)]
enum BorderPortKind {
    /// Base-unclamped PV bus (`perm_bus >= npq`) currently clamped at `QMin`/`QMax`.
    LocalPvClamped {
        perm_bus: usize,
    },
    /// Base-clamped PV bus (`perm_bus < npq`, absorbed into PQ) released back to `Pv`.
    BaseClampedReleased {
        pv_idx: usize,
        perm_bus: usize,
    },
    RemoteRvc {
        grp_idx: usize,
    },
}

/// Reusable worker-private workspace for Box-MCP Q-limits and coordinated RVC.
/// Absent (`None`) on unconstrained N-1 workers (0 extra bytes).
pub(super) struct WorkerQlimState {
    pv_modes: Vec<LocalPvMode>,
    released_q: Vec<f64>,
    q_row_active: Vec<bool>,
    rvc_modes: Vec<RemoteMode>,
    rvc_lambda: Vec<f64>,
    perm_to_vm: Vec<usize>,
    active_ports: Vec<BorderPortKind>,
    u_cols: Vec<Vec<(usize, f64)>>,
    w_rows: Vec<Vec<(usize, f64)>>,
    c_rows: Vec<Vec<(usize, f64)>>,
    phi: Vec<f64>,
    schur_z_buf: Vec<f64>,
    col_slot: Vec<Option<usize>>,
    inv_vm: Vec<f64>,
    s_calc_total: Vec<Complex64>,
    start_v_backup: Vec<Complex64>,
}

impl WorkerQlimState {
    pub(super) fn new(n_bus: usize, spec: &SharedQlimSpec) -> Self {
        let n_pv = spec.pv_specs.len();
        let n_rvc = spec.remote_groups.len();
        let q_row_active = if spec.backend == N1QlimBackend::Global {
            vec![true; n_bus]
        } else {
            Vec::new()
        };
        Self {
            pv_modes: vec![LocalPvMode::Pv; n_pv],
            released_q: vec![0.0; n_pv],
            q_row_active,
            rvc_modes: vec![RemoteMode::Regulating; n_rvc],
            rvc_lambda: vec![0.0; n_rvc],
            perm_to_vm: vec![usize::MAX; n_bus],
            active_ports: Vec::with_capacity(n_rvc + 16),
            u_cols: Vec::new(),
            w_rows: Vec::new(),
            c_rows: Vec::new(),
            phi: Vec::new(),
            schur_z_buf: Vec::new(),
            col_slot: Vec::new(),
            inv_vm: vec![1.0; n_bus],
            s_calc_total: vec![Complex64::new(0.0, 0.0); n_bus],
            start_v_backup: vec![Complex64::new(0.0, 0.0); n_bus],
        }
    }

    pub(super) fn allocated_bytes(&self) -> usize {
        self.pv_modes.capacity() * std::mem::size_of::<LocalPvMode>()
            + self.rvc_modes.capacity() * std::mem::size_of::<RemoteMode>()
            + (self.released_q.capacity()
                + self.rvc_lambda.capacity()
                + self.phi.capacity()
                + self.schur_z_buf.capacity()
                + self.inv_vm.capacity())
                * std::mem::size_of::<f64>()
            + self.perm_to_vm.capacity() * std::mem::size_of::<usize>()
            + self.q_row_active.capacity() * std::mem::size_of::<bool>()
            + self.active_ports.capacity() * std::mem::size_of::<BorderPortKind>()
            + self.col_slot.capacity() * std::mem::size_of::<Option<usize>>()
            + (self.s_calc_total.capacity() + self.start_v_backup.capacity())
                * std::mem::size_of::<Complex64>()
            + (self.u_cols.capacity() + self.w_rows.capacity() + self.c_rows.capacity())
                * std::mem::size_of::<Vec<(usize, f64)>>()
            + (self.u_cols.iter().map(Vec::capacity).sum::<usize>()
                + self.w_rows.iter().map(Vec::capacity).sum::<usize>()
                + self.c_rows.iter().map(Vec::capacity).sum::<usize>())
                * std::mem::size_of::<(usize, f64)>()
    }

    #[inline]
    fn clear_active_ports(&mut self) {
        for port in self.active_ports.drain(..) {
            if let BorderPortKind::LocalPvClamped { perm_bus } = port {
                self.perm_to_vm[perm_bus] = usize::MAX;
            }
        }
    }

    #[inline]
    fn push_port(&mut self, kind: BorderPortKind, phi: f64) -> usize {
        let idx = self.active_ports.len();
        self.active_ports.push(kind);
        if self.phi.len() <= idx {
            self.phi.resize(idx + 1, 0.0);
        }
        self.phi[idx] = phi;
        idx
    }

    fn ensure_port_buffers(&mut self, k: usize) {
        if self.u_cols.len() < k {
            self.u_cols.resize_with(k, Vec::new);
        }
        if self.w_rows.len() < k {
            self.w_rows.resize_with(k, Vec::new);
        }
        if self.c_rows.len() < k {
            self.c_rows.resize_with(k, Vec::new);
        }
        if self.phi.len() < k {
            self.phi.resize(k, 0.0);
        }
    }

    fn reset_active_set(&mut self, spec: &SharedQlimSpec) {
        if spec.has_base_warm_start {
            self.pv_modes.copy_from_slice(&spec.base_pv_modes);
            self.rvc_modes.copy_from_slice(&spec.base_rvc_modes);
            self.rvc_lambda.copy_from_slice(&spec.base_rvc_lambda);
        } else {
            self.pv_modes.fill(LocalPvMode::Pv);
            for (g_idx, grp) in spec.remote_groups.iter().enumerate() {
                self.rvc_modes[g_idx] = RemoteMode::Regulating;
                self.rvc_lambda[g_idx] = 0.0_f64.clamp(grp.lambda_min, grp.lambda_max);
            }
        }
        self.released_q.fill(0.0);
        self.clear_active_ports();
    }

    #[inline]
    fn apply_rvc_step(&mut self, spec: &SharedQlimSpec, grp_idx: usize, step: f64) {
        let grp = &spec.remote_groups[grp_idx];
        self.rvc_lambda[grp_idx] =
            (self.rvc_lambda[grp_idx] + step).clamp(grp.lambda_min, grp.lambda_max);
        match self.rvc_modes[grp_idx] {
            RemoteMode::AtMin => self.rvc_lambda[grp_idx] = grp.lambda_min,
            RemoteMode::AtMax => self.rvc_lambda[grp_idx] = grp.lambda_max,
            RemoteMode::Regulating => {}
        }
    }
}

/// Emit sparse `(U_g, W_g, C_g)` for a saturated host PV bus `g_perm` (`>= npq`) directly from
/// worker-patched `y_values` and shared `SharedBaseline` structure (zero allocation).
#[allow(clippy::too_many_arguments)]
fn emit_pv_border(
    base: &SharedBaseline,
    mirror: &[usize],
    y_values: &[Complex64],
    v: &[Complex64],
    inv_vm: &[f64],
    s_calc: &[Complex64],
    perm_to_vm: &[usize],
    g_perm: usize,
    u_col: &mut Vec<(usize, f64)>,
    w_row: &mut Vec<(usize, f64)>,
    c_row: &mut Vec<(usize, f64)>,
) {
    let start = base.y_bus.col_offsets()[g_perm];
    let ri = base.y_bus.row_indices();
    let n_active = base.npq + base.npv;
    let pq = base.j_pattern.pq_ends[g_perm];
    let active = base.j_pattern.active_ends[g_perm];

    let ek = v[g_perm].re;
    let fk_pos = v[g_perm].im;
    let fk_neg = -fk_pos;
    let inv_k = inv_vm[g_perm];

    u_col.clear();
    w_row.clear();
    c_row.clear();

    for t in 0..pq {
        let p = start + t;
        let i = ri[p];
        let yi = y_values[p];
        let vi = v[i];
        let va_re = yi.re * ek - yi.im * fk_pos;
        let va_im = yi.re * fk_pos + yi.im * ek;
        let j11_u = vi.im * va_re - vi.re * va_im;
        let j21_u = -(vi.re * va_re + vi.im * va_im);
        u_col.push((i, -j21_u * inv_k));
        u_col.push((n_active + i, j11_u * inv_k));

        let (j11_w, j21_w) = row_q_pair(y_values[mirror[p]], ek, fk_neg, vi);
        w_row.push((i, j21_w));
        w_row.push((n_active + i, j11_w * inv_vm[i]));
    }
    for t in pq..active {
        let p = start + t;
        let i = ri[p];
        let yi = y_values[p];
        let vi = v[i];

        let va_re = yi.re * ek - yi.im * fk_pos;
        let va_im = yi.re * fk_pos + yi.im * ek;
        let j21_u = -(vi.re * va_re + vi.im * va_im);
        let mut u_val = -j21_u * inv_k;
        if i == g_perm {
            u_val += s_calc[g_perm].re * inv_k;
        }
        u_col.push((i, u_val));

        let (j11_w, j21_w) = row_q_pair(y_values[mirror[p]], ek, fk_neg, vi);
        let dq_dtheta = if i == g_perm {
            j21_w + s_calc[g_perm].re
        } else {
            j21_w
        };
        w_row.push((i, dq_dtheta));

        let b_col = perm_to_vm[i];
        if b_col != usize::MAX {
            let mut c_val = j11_w * inv_vm[i];
            if i == g_perm {
                c_val += s_calc[g_perm].im * inv_k;
            }
            c_row.push((b_col, c_val));
        }
    }
}

impl N1Worker {
    /// Snapshot the last solved Box-MCP active set (used once during base adaptation).
    pub(super) fn snapshot_qlim_active_set(
        &self,
    ) -> Option<(Vec<LocalPvMode>, Vec<RemoteMode>, Vec<f64>)> {
        self.qlim.as_ref().map(|q| {
            (
                q.pv_modes.clone(),
                q.rvc_modes.clone(),
                q.rvc_lambda.clone(),
            )
        })
    }

    /// Single-loop Box-MCP Q-limit + coordinated RVC Newton solve (`DeltaSchur` or `Global`)
    /// with automatic single fresh-factor retry if warm-refactored pivots fail to converge.
    pub(super) fn solve_newton_qlim(
        &mut self,
        base: &SharedBaseline,
        max_iter: usize,
        tol: f64,
    ) -> CaseStatus {
        let Some(backend) = base.qlim_backend() else {
            return self.failed(
                SolveStage::NewtonFailed,
                0,
                f64::INFINITY,
                "Q-limit solver invoked on unconstrained baseline".into(),
            );
        };
        let had_prior_numeric = self.ac_numeric.has_numeric();
        if had_prior_numeric {
            if let Some(q) = self.qlim.as_mut() {
                q.start_v_backup.copy_from_slice(&self.v);
            }
        }
        let first = self.solve_newton_qlim_attempt(base, max_iter, tol, backend);
        if first.converged || !had_prior_numeric {
            return first;
        }
        if let Some(q) = self.qlim.as_ref() {
            self.v.copy_from_slice(&q.start_v_backup);
        }
        self.ac_numeric.reset_numeric();
        self.solve_newton_qlim_attempt(base, max_iter, tol, backend)
    }

    fn solve_newton_qlim_attempt(
        &mut self,
        base: &SharedBaseline,
        max_iter: usize,
        tol: f64,
        backend: N1QlimBackend,
    ) -> CaseStatus {
        let Some(spec) = base.qlim() else {
            return self.failed(
                SolveStage::NewtonFailed,
                0,
                f64::INFINITY,
                "Q-limit solver invoked on unconstrained baseline".into(),
            );
        };
        let Some(mut qlim) = self.qlim.take() else {
            return self.failed(
                SolveStage::NewtonFailed,
                0,
                f64::INFINITY,
                "worker missing Q-limit workspace".into(),
            );
        };

        let result = match backend {
            N1QlimBackend::DeltaSchur => {
                self.run_delta_schur_loop(base, spec, &mut qlim, max_iter, tol)
            }
            N1QlimBackend::Global => self.run_global_loop(base, spec, &mut qlim, max_iter, tol),
        };
        qlim.clear_active_ports();
        self.qlim = Some(qlim);

        match result {
            Ok((iters, residual)) => self.success(iters, residual),
            Err((iters, residual, msg)) => {
                self.failed(SolveStage::NewtonFailed, iters, residual, msg)
            }
        }
    }

    fn init_polar_from_v(&mut self, qlim: &mut WorkerQlimState, need_inv: bool) {
        for k in 0..self.v.len() {
            let vm_k = self.v[k].norm();
            let va_k = self.v[k].arg();
            self.vm[k] = vm_k;
            self.va[k] = va_k;
            self.v_norm[k] = Complex64::from_polar(1.0, va_k);
            if need_inv {
                qlim.inv_vm[k] = if vm_k > 1e-15 { 1.0 / vm_k } else { 0.0 };
            }
        }
    }

    fn refresh_v_from_polar(&mut self, qlim: &mut WorkerQlimState, need_inv: bool) {
        for k in 0..self.v.len() {
            self.v_norm[k] = Complex64::from_polar(1.0, self.va[k]);
            self.v[k] = self.v_norm[k] * self.vm[k];
            if need_inv {
                qlim.inv_vm[k] = if self.vm[k] > 1e-15 {
                    1.0 / self.vm[k]
                } else {
                    0.0
                };
            }
        }
    }

    /// Shared blocked multi-RHS Schur solver (`S = C - W J^{-1} U`, `dx_0 -= Z * du`)
    /// used by `DeltaSchur` (small `k` / fallback) and `Global` (optional `k = n_rvc` RVC border).
    #[allow(clippy::too_many_arguments)]
    fn solve_blocked_schur(
        &mut self,
        base: &SharedBaseline,
        qlim: &mut WorkerQlimState,
        k: usize,
        n_state: usize,
        c_mat: &mut DMatrix<f64>,
        schur_rhs: &DVector<f64>,
        use_multi_rhs: bool,
        strip_width: usize,
        schur_damping: f64,
    ) -> Result<DVector<f64>, String> {
        let needed = n_state * k;
        if qlim.schur_z_buf.len() < needed {
            qlim.schur_z_buf.resize(needed, 0.0);
        }
        qlim.col_slot.clear();
        qlim.col_slot.resize(k, None);
        let mut n_nz_cols = 0usize;
        for j_col in 0..k {
            if qlim.u_cols[j_col].is_empty() {
                continue;
            }
            let off = n_nz_cols * n_state;
            let col_slice = &mut qlim.schur_z_buf[off..off + n_state];
            col_slice.fill(0.0);
            for &(row, val) in &qlim.u_cols[j_col] {
                col_slice[row] += val;
            }
            qlim.col_slot[j_col] = Some(n_nz_cols);
            n_nz_cols += 1;
        }

        if n_nz_cols > 0 {
            let strip_b = if use_multi_rhs { strip_width } else { 1 };
            let batch = &mut qlim.schur_z_buf[..n_state * n_nz_cols];
            for chunk in batch.chunks_mut(n_state * strip_b) {
                let cols = chunk.len() / n_state;
                self.ac_numeric
                    .resolve_multi(&base.ac_analysis, chunk, cols)?;
            }
        }

        for i in 0..k {
            for j_col in 0..k {
                if let Some(s_idx) = qlim.col_slot[j_col] {
                    let z_col = &qlim.schur_z_buf[s_idx * n_state..(s_idx + 1) * n_state];
                    let w_dot_z: f64 = qlim.w_rows[i]
                        .iter()
                        .map(|&(col, val)| val * z_col[col])
                        .sum();
                    c_mat[(i, j_col)] -= w_dot_z;
                }
            }
        }

        let (du, _) = solve_dense_schur(c_mat, schur_rhs, schur_damping)
            .ok_or_else(|| "dense Schur complement solve failed".to_string())?;
        for j_col in 0..k {
            let du_j = du[j_col];
            if du_j == 0.0 {
                continue;
            }
            if let Some(s_idx) = qlim.col_slot[j_col] {
                let z_col = &qlim.schur_z_buf[s_idx * n_state..(s_idx + 1) * n_state];
                for r in 0..n_state {
                    self.mismatch[r] -= du_j * z_col[r];
                }
            }
        }
        Ok(du)
    }

    fn run_delta_schur_loop(
        &mut self,
        base: &SharedBaseline,
        spec: &SharedQlimSpec,
        qlim: &mut WorkerQlimState,
        max_iter: usize,
        tol: f64,
    ) -> Result<(usize, f64), (usize, f64, String)> {
        let active = base.npv + base.npq;
        let n_state = active + base.npq;
        let opts = spec.options;

        let mut qlim_active = false;
        qlim.reset_active_set(spec);
        self.init_polar_from_v(qlim, true);

        let j = &base.j_pattern;
        let y_offsets = base.y_bus.col_offsets();
        let y_rows = base.y_bus.row_indices();

        for it in 0..=max_iter {
            qlim.clear_active_ports();

            // 1. Evaluate grid injections + base-clamped PV Q + RVC member Q injections.
            let mut f0_inf = self.eval_grid_and_rvc(base, spec, qlim);
            if !f0_inf.is_finite() {
                return Err((it, f0_inf, "non-finite AC mismatch".into()));
            }

            // 2. Active-set switching latch (prevents spurious flips on iter-0 outage shock).
            let mut force_continue = false;
            if opts.enable_local_qlim && !qlim_active {
                if f0_inf >= opts.qlim_activation_tol {
                    force_continue = true;
                } else {
                    qlim_active = true;
                }
            }

            // 3. Classify local PV Box-MCP modes for base-clamped (`< npq`) and base-unclamped (`>= npq`).
            if opts.enable_local_qlim && qlim_active {
                let mut any_voltage_snapped = false;
                let mut any_base_clamped_changed = false;
                for (pv_idx, pv) in spec.pv_specs.iter().enumerate() {
                    let s = pv.perm_bus;
                    let prev = qlim.pv_modes[pv_idx];
                    if s < base.npq {
                        let new_mode = match prev {
                            LocalPvMode::QMax => {
                                if opts.allow_pv_release && self.vm[s] > pv.v_set_pu {
                                    LocalPvMode::Pv
                                } else {
                                    LocalPvMode::QMax
                                }
                            }
                            LocalPvMode::QMin => {
                                if opts.allow_pv_release && self.vm[s] < pv.v_set_pu {
                                    LocalPvMode::Pv
                                } else {
                                    LocalPvMode::QMin
                                }
                            }
                            LocalPvMode::Pv => classify_local_pv(
                                qlim.released_q[pv_idx],
                                self.vm[s],
                                pv,
                                opts.gamma_scale * pv.b_scale,
                                prev,
                                opts.allow_pv_release,
                            ),
                        };
                        if new_mode != prev {
                            if new_mode == LocalPvMode::Pv {
                                qlim.released_q[pv_idx] = match prev {
                                    LocalPvMode::QMax => pv.q_max_pu,
                                    LocalPvMode::QMin => pv.q_min_pu,
                                    LocalPvMode::Pv => qlim.released_q[pv_idx],
                                };
                            }
                            qlim.pv_modes[pv_idx] = new_mode;
                            any_base_clamped_changed = true;
                        }
                    } else {
                        let q_gen = qlim.s_calc_total[s].im - pv.q_fixed_pu;
                        let new_mode = classify_local_pv(
                            q_gen,
                            self.vm[s],
                            pv,
                            opts.gamma_scale * pv.b_scale,
                            prev,
                            opts.allow_pv_release,
                        );
                        if new_mode == LocalPvMode::Pv && prev != LocalPvMode::Pv {
                            self.vm[s] = pv.v_set_pu;
                            self.v[s] = self.v_norm[s] * self.vm[s];
                            qlim.inv_vm[s] = 1.0 / self.vm[s];
                            any_voltage_snapped = true;
                        }
                        qlim.pv_modes[pv_idx] = new_mode;
                    }
                }
                if any_voltage_snapped {
                    f0_inf = self.eval_grid_and_rvc(base, spec, qlim);
                    if !f0_inf.is_finite() {
                        return Err((it, f0_inf, "non-finite AC mismatch after PV release".into()));
                    }
                } else if any_base_clamped_changed {
                    f0_inf = self.refresh_s_calc_total_and_f0(base, spec, qlim);
                    if !f0_inf.is_finite() {
                        return Err((
                            it,
                            f0_inf,
                            "non-finite AC mismatch after mode switch".into(),
                        ));
                    }
                }
            }

            // 4. Register delta border ports (`k = |ΔA| + n_rvc`) and evaluate residuals.
            let mut extra_mismatch = 0.0_f64;
            if opts.enable_local_qlim && qlim_active {
                for (pv_idx, pv) in spec.pv_specs.iter().enumerate() {
                    let s = pv.perm_bus;
                    if s < base.npq {
                        match qlim.pv_modes[pv_idx] {
                            LocalPvMode::QMax if opts.allow_pv_release => {
                                extra_mismatch =
                                    extra_mismatch.max((self.vm[s] - pv.v_set_pu).max(0.0));
                            }
                            LocalPvMode::QMin if opts.allow_pv_release => {
                                extra_mismatch =
                                    extra_mismatch.max((pv.v_set_pu - self.vm[s]).max(0.0));
                            }
                            LocalPvMode::QMax | LocalPvMode::QMin => {}
                            LocalPvMode::Pv => {
                                let v_err = self.vm[s] - pv.v_set_pu;
                                let phi = (opts.gamma_scale * pv.b_scale) * v_err;
                                let rq = qlim.released_q[pv_idx];
                                extra_mismatch = extra_mismatch
                                    .max(v_err.abs())
                                    .max(phi.abs())
                                    .max(rq - pv.q_max_pu)
                                    .max(pv.q_min_pu - rq);
                                qlim.push_port(
                                    BorderPortKind::BaseClampedReleased {
                                        pv_idx,
                                        perm_bus: s,
                                    },
                                    phi,
                                );
                            }
                        }
                    } else {
                        let q_gen = qlim.s_calc_total[s].im - pv.q_fixed_pu;
                        match qlim.pv_modes[pv_idx] {
                            LocalPvMode::Pv => {
                                extra_mismatch = extra_mismatch
                                    .max(q_gen - pv.q_max_pu)
                                    .max(pv.q_min_pu - q_gen);
                            }
                            mode @ (LocalPvMode::QMax | LocalPvMode::QMin) => {
                                let lim = if mode == LocalPvMode::QMax {
                                    pv.q_max_pu
                                } else {
                                    pv.q_min_pu
                                };
                                let phi = q_gen - lim;
                                extra_mismatch = extra_mismatch.max(phi.abs());
                                let port_idx = qlim
                                    .push_port(BorderPortKind::LocalPvClamped { perm_bus: s }, phi);
                                qlim.perm_to_vm[s] = port_idx;
                            }
                        }
                    }
                }
            }

            for (grp_idx, grp) in spec.remote_groups.iter().enumerate() {
                let v_t = self.vm[grp.target_perm_bus];
                let (mode, res) = classify_scalar_rvc(
                    qlim.rvc_lambda[grp_idx],
                    v_t,
                    grp.v_set_pu,
                    grp.lambda_min,
                    grp.lambda_max,
                    opts.gamma_scale * grp.b_scale,
                    qlim.rvc_modes[grp_idx],
                    true,
                );
                qlim.rvc_modes[grp_idx] = mode;
                let err = match mode {
                    RemoteMode::Regulating => (v_t - grp.v_set_pu).abs().max(res.abs()),
                    RemoteMode::AtMin | RemoteMode::AtMax => res.abs(),
                };
                extra_mismatch = extra_mismatch.max(err);
                qlim.push_port(BorderPortKind::RemoteRvc { grp_idx }, res);
            }

            let residual = f0_inf.max(extra_mismatch);
            if !residual.is_finite() {
                return Err((it, residual, "non-finite Box-MCP residual".into()));
            }
            if !force_continue && residual < tol {
                return Ok((it, residual));
            }
            if it == max_iter {
                return Err((max_iter, residual, "Newton iteration limit reached".into()));
            }

            // 5. Assemble invariant-pattern J_0 and solve base RHS (`rhs_0 = -F_0`).
            let iteration_started = Instant::now();
            self.timings.attempted_iterations += 1;

            fill_jacobian::<false>(
                y_offsets,
                y_rows,
                &self.y_values,
                &self.v,
                &self.v_norm,
                &self.s_calc,
                &j.j_col_ptrs,
                &j.pq_ends,
                &j.active_ends,
                &j.diag_ptrs,
                base.npv,
                base.npq,
                &mut self.j_values,
            );
            for x in &mut self.mismatch {
                *x = -*x;
            }
            if let Err(e) =
                self.ac_numeric
                    .solve(&base.ac_analysis, &mut self.j_values, &mut self.mismatch)
            {
                self.timings.ac_iterations += iteration_started.elapsed();
                return Err((it, residual, e));
            }

            // 6. Solve delta bordered Schur complement only for `k = |ΔA| + n_rvc` active ports.
            let k = qlim.active_ports.len();
            let mut du_vec = DVector::<f64>::zeros(k);
            if k > 0 {
                qlim.ensure_port_buffers(k);
                for port_idx in 0..k {
                    match qlim.active_ports[port_idx] {
                        BorderPortKind::LocalPvClamped { perm_bus } => {
                            emit_pv_border(
                                base,
                                &spec.mirror,
                                &self.y_values,
                                &self.v,
                                &qlim.inv_vm,
                                &self.s_calc,
                                &qlim.perm_to_vm,
                                perm_bus,
                                &mut qlim.u_cols[port_idx],
                                &mut qlim.w_rows[port_idx],
                                &mut qlim.c_rows[port_idx],
                            );
                        }
                        BorderPortKind::BaseClampedReleased { pv_idx, perm_bus } => {
                            let gamma = opts.gamma_scale * spec.pv_specs[pv_idx].b_scale;
                            qlim.u_cols[port_idx].clear();
                            qlim.w_rows[port_idx].clear();
                            qlim.c_rows[port_idx].clear();
                            qlim.u_cols[port_idx].push((active + perm_bus, -1.0));
                            qlim.w_rows[port_idx].push((active + perm_bus, gamma));
                        }
                        BorderPortKind::RemoteRvc { grp_idx } => {
                            let grp = &spec.remote_groups[grp_idx];
                            let mode = qlim.rvc_modes[grp_idx];
                            let lam = qlim.rvc_lambda[grp_idx];
                            let gamma = opts.gamma_scale * grp.b_scale;
                            qlim.u_cols[port_idx].clear();
                            qlim.w_rows[port_idx].clear();
                            qlim.c_rows[port_idx].clear();
                            fill_remote_u_col_sparse(
                                grp,
                                mode,
                                lam,
                                active,
                                &mut qlim.u_cols[port_idx],
                            );
                            match mode {
                                RemoteMode::Regulating => {
                                    let target_perm = grp.target_perm_bus;
                                    if target_perm < base.npq {
                                        qlim.w_rows[port_idx].push((active + target_perm, gamma));
                                    } else if qlim.perm_to_vm[target_perm] != usize::MAX {
                                        qlim.c_rows[port_idx]
                                            .push((qlim.perm_to_vm[target_perm], gamma));
                                    }
                                }
                                RemoteMode::AtMin | RemoteMode::AtMax => {
                                    qlim.c_rows[port_idx].push((port_idx, 1.0));
                                }
                            }
                        }
                    }
                }

                let mut c_mat = DMatrix::<f64>::zeros(k, k);
                let mut schur_rhs = DVector::<f64>::zeros(k);
                for i in 0..k {
                    for &(col, val) in &qlim.c_rows[i] {
                        c_mat[(i, col)] += val;
                    }
                    let w_dot_d0: f64 = qlim.w_rows[i]
                        .iter()
                        .map(|&(col, val)| val * self.mismatch[col])
                        .sum();
                    schur_rhs[i] = -qlim.phi[i] - w_dot_d0;
                }

                let used_fused = opts.use_fused_schur
                    && opts.use_multi_rhs
                    && n_state >= 300
                    && k >= 4
                    && self.ac_numeric.factor_schur_fused(
                        &base.ac_analysis,
                        n_state,
                        &qlim.u_cols[..k],
                        &qlim.w_rows[..k],
                        c_mat.as_mut_slice(),
                    );

                if used_fused {
                    let Some((du, _)) = solve_dense_schur(&c_mat, &schur_rhs, opts.schur_damping)
                    else {
                        self.timings.ac_iterations += iteration_started.elapsed();
                        return Err((it, residual, "fused Schur complement solve failed".into()));
                    };
                    self.ac_numeric.backsolve_schur_fused(
                        &base.ac_analysis,
                        n_state,
                        du.as_slice(),
                        &mut self.mismatch,
                    );
                    du_vec = du;
                } else {
                    match self.solve_blocked_schur(
                        base,
                        qlim,
                        k,
                        n_state,
                        &mut c_mat,
                        &schur_rhs,
                        opts.use_multi_rhs,
                        opts.strip_width(n_state),
                        opts.schur_damping,
                    ) {
                        Ok(du) => du_vec = du,
                        Err(e) => {
                            self.timings.ac_iterations += iteration_started.elapsed();
                            return Err((it, residual, e));
                        }
                    }
                }
            }

            // 7. Positivity-guarded damping (`|V| >= 0.1`).
            let mut damp = 1.0_f64;
            for i in 0..base.npq {
                damp = tighten_vm_damping(damp, self.vm[i], self.mismatch[active + i], 0.1, None);
            }
            for (port_idx, &kind) in qlim.active_ports.iter().enumerate() {
                if let BorderPortKind::LocalPvClamped { perm_bus } = kind {
                    damp = tighten_vm_damping(damp, self.vm[perm_bus], du_vec[port_idx], 0.1, None);
                }
            }

            // 8. Apply Newton step.
            for idx in 0..active {
                self.va[idx] += damp * self.mismatch[idx];
            }
            for idx in 0..base.npq {
                self.vm[idx] += damp * self.mismatch[active + idx];
            }
            for port_idx in 0..qlim.active_ports.len() {
                match qlim.active_ports[port_idx] {
                    BorderPortKind::LocalPvClamped { perm_bus } => {
                        self.vm[perm_bus] += damp * du_vec[port_idx];
                    }
                    BorderPortKind::BaseClampedReleased { pv_idx, .. } => {
                        qlim.released_q[pv_idx] += damp * du_vec[port_idx];
                    }
                    BorderPortKind::RemoteRvc { grp_idx } => {
                        qlim.apply_rvc_step(spec, grp_idx, damp * du_vec[port_idx]);
                    }
                }
            }
            self.refresh_v_from_polar(qlim, true);
            self.timings.ac_iterations += iteration_started.elapsed();
        }

        unreachable!("loop returns at it == max_iter")
    }

    fn eval_grid_and_rvc(
        &mut self,
        base: &SharedBaseline,
        spec: &SharedQlimSpec,
        qlim: &mut WorkerQlimState,
    ) -> f64 {
        csc_matvec_and_scalc(
            base.y_bus.col_offsets(),
            base.y_bus.row_indices(),
            &self.y_values,
            &self.v,
            &mut self.ibus,
            &mut self.s_calc,
        );
        if self
            .s_calc
            .iter()
            .any(|z| !z.re.is_finite() || !z.im.is_finite())
        {
            return f64::INFINITY;
        }
        self.refresh_s_calc_total_and_f0(base, spec, qlim)
    }

    fn refresh_s_calc_total_and_f0(
        &mut self,
        base: &SharedBaseline,
        spec: &SharedQlimSpec,
        qlim: &mut WorkerQlimState,
    ) -> f64 {
        qlim.s_calc_total.copy_from_slice(&self.s_calc);
        for (pv_idx, pv) in spec.pv_specs.iter().enumerate() {
            if pv.perm_bus >= base.npq {
                break;
            }
            let q_inj = match qlim.pv_modes[pv_idx] {
                LocalPvMode::QMax => pv.q_max_pu,
                LocalPvMode::QMin => pv.q_min_pu,
                LocalPvMode::Pv => qlim.released_q[pv_idx],
            };
            qlim.s_calc_total[pv.perm_bus].im -= q_inj;
        }
        for (g_idx, grp) in spec.remote_groups.iter().enumerate() {
            let lam = qlim.rvc_lambda[g_idx];
            for m in &grp.members {
                qlim.s_calc_total[m.perm_bus].im -= m.q_at(lam);
            }
        }
        fill_f_from_scalc::<false>(
            &qlim.s_calc_total,
            base.s_bus.as_slice(),
            base.npq,
            base.npv + base.npq,
            &mut self.mismatch,
        )
    }

    /// Recompute `s_calc` + `s_calc_total` (with RVC injections) for `Global` backend.
    fn eval_global_scalc(
        &mut self,
        base: &SharedBaseline,
        spec: &SharedQlimSpec,
        qlim: &mut WorkerQlimState,
    ) -> bool {
        csc_matvec_and_scalc(
            base.y_bus.col_offsets(),
            base.y_bus.row_indices(),
            &self.y_values,
            &self.v,
            &mut self.ibus,
            &mut self.s_calc,
        );
        if self
            .s_calc
            .iter()
            .any(|z| !z.re.is_finite() || !z.im.is_finite())
        {
            return false;
        }
        qlim.s_calc_total.copy_from_slice(&self.s_calc);
        for (g_idx, grp) in spec.remote_groups.iter().enumerate() {
            let lam = qlim.rvc_lambda[g_idx];
            for m in &grp.members {
                qlim.s_calc_total[m.perm_bus].im -= m.q_at(lam);
            }
        }
        true
    }

    /// Fill `self.mismatch = -F_global` and `qlim.q_row_active` from `qlim.s_calc_total`.
    /// Returns `(f_inf, inactive_pv_extra)`.
    fn fill_global_mismatch(
        &mut self,
        base: &SharedBaseline,
        spec: &SharedQlimSpec,
        qlim: &mut WorkerQlimState,
        check_inactive_pv: bool,
    ) -> (f64, f64) {
        let active = base.npv + base.npq;
        let mut f_inf = 0.0_f64;
        for k in 0..active {
            let dp = qlim.s_calc_total[k].re - base.s_bus[k].re;
            self.mismatch[k] = -dp;
            f_inf = f_inf.max(dp.abs());
        }
        for k in 0..base.npq {
            let dq = qlim.s_calc_total[k].im - base.s_bus[k].im;
            self.mismatch[active + k] = -dq;
            f_inf = f_inf.max(dq.abs());
        }
        let mut extra = 0.0_f64;
        for (pv_idx, pv) in spec.pv_specs.iter().enumerate() {
            let s = pv.perm_bus;
            let q_gen = qlim.s_calc_total[s].im - pv.q_fixed_pu;
            match qlim.pv_modes[pv_idx] {
                LocalPvMode::Pv => {
                    self.mismatch[active + s] = 0.0;
                    qlim.q_row_active[s] = false;
                    if check_inactive_pv {
                        extra = extra.max(q_gen - pv.q_max_pu).max(pv.q_min_pu - q_gen);
                    }
                }
                mode @ (LocalPvMode::QMax | LocalPvMode::QMin) => {
                    let lim = if mode == LocalPvMode::QMax {
                        pv.q_max_pu
                    } else {
                        pv.q_min_pu
                    };
                    let dq = q_gen - lim;
                    self.mismatch[active + s] = -dq;
                    qlim.q_row_active[s] = true;
                    f_inf = f_inf.max(dq.abs());
                }
            }
        }
        (f_inf, extra)
    }

    /// Unified Global full-PQ masked Box-MCP loop (`n_state = 2 * active`, zero PV Schur,
    /// optional tiny `k = n_rvc` Schur border for coordinated remote voltage control).
    fn run_global_loop(
        &mut self,
        base: &SharedBaseline,
        spec: &SharedQlimSpec,
        qlim: &mut WorkerQlimState,
        max_iter: usize,
        tol: f64,
    ) -> Result<(usize, f64), (usize, f64, String)> {
        let active = base.npv + base.npq;
        let n_state = 2 * active;
        let opts = spec.options;

        let mut qlim_active = false;
        qlim.reset_active_set(spec);
        qlim.q_row_active.resize(active, true);
        qlim.q_row_active[..active].fill(true);
        self.init_polar_from_v(qlim, false);

        let j = &base.j_pattern;
        let y_offsets = base.y_bus.col_offsets();
        let y_rows = base.y_bus.row_indices();
        let n_rvc = spec.remote_groups.len();
        if n_rvc > 0 {
            qlim.ensure_port_buffers(n_rvc);
        }

        for it in 0..=max_iter {
            if !self.eval_global_scalc(base, spec, qlim) {
                return Err((it, f64::INFINITY, "non-finite AC power calculation".into()));
            }
            let (mut f_inf, mut extra) = self.fill_global_mismatch(base, spec, qlim, false);

            let mut force_continue = false;
            if opts.enable_local_qlim && !qlim_active {
                if f_inf >= opts.qlim_activation_tol {
                    force_continue = true;
                } else {
                    qlim_active = true;
                }
            }

            if opts.enable_local_qlim && qlim_active {
                let mut snapped = false;
                for (pv_idx, pv) in spec.pv_specs.iter().enumerate() {
                    let s = pv.perm_bus;
                    let q_gen = qlim.s_calc_total[s].im - pv.q_fixed_pu;
                    let prev = qlim.pv_modes[pv_idx];
                    let nm = classify_local_pv(
                        q_gen,
                        self.vm[s],
                        pv,
                        opts.gamma_scale * pv.b_scale,
                        prev,
                        opts.allow_pv_release,
                    );
                    if nm == LocalPvMode::Pv && prev != LocalPvMode::Pv {
                        self.vm[s] = pv.v_set_pu;
                        self.v[s] = self.v_norm[s] * self.vm[s];
                        snapped = true;
                    }
                    qlim.pv_modes[pv_idx] = nm;
                }
                if snapped && !self.eval_global_scalc(base, spec, qlim) {
                    return Err((
                        it,
                        f64::INFINITY,
                        "non-finite AC mismatch after PV release".into(),
                    ));
                }
                (f_inf, extra) = self.fill_global_mismatch(base, spec, qlim, true);
            }

            for (grp_idx, grp) in spec.remote_groups.iter().enumerate() {
                let v_t = self.vm[grp.target_perm_bus];
                let (mode, res) = classify_scalar_rvc(
                    qlim.rvc_lambda[grp_idx],
                    v_t,
                    grp.v_set_pu,
                    grp.lambda_min,
                    grp.lambda_max,
                    opts.gamma_scale * grp.b_scale,
                    qlim.rvc_modes[grp_idx],
                    true,
                );
                qlim.rvc_modes[grp_idx] = mode;
                let err = match mode {
                    RemoteMode::Regulating => (v_t - grp.v_set_pu).abs().max(res.abs()),
                    RemoteMode::AtMin | RemoteMode::AtMax => res.abs(),
                };
                extra = extra.max(err);
                qlim.phi[grp_idx] = res;
            }

            let residual = f_inf.max(extra);
            if !residual.is_finite() {
                return Err((it, residual, "non-finite Box-MCP residual".into()));
            }
            if !force_continue && residual < tol {
                return Ok((it, residual));
            }
            if it == max_iter {
                return Err((max_iter, residual, "Newton iteration limit reached".into()));
            }

            let iteration_started = Instant::now();
            self.timings.attempted_iterations += 1;

            fill_jacobian_global_masked(
                y_offsets,
                y_rows,
                &self.y_values,
                &self.v,
                &self.v_norm,
                &self.s_calc,
                &j.j_col_ptrs,
                &j.active_ends,
                &j.diag_ptrs,
                active,
                &qlim.q_row_active[..active],
                &mut self.j_values,
            );
            if let Err(e) =
                self.ac_numeric
                    .solve(&base.ac_analysis, &mut self.j_values, &mut self.mismatch)
            {
                self.timings.ac_iterations += iteration_started.elapsed();
                return Err((it, residual, e));
            }

            // Optional tiny `k = n_rvc` Schur complement for coordinated RVC groups.
            let mut du_rvc = DVector::<f64>::zeros(n_rvc);
            if n_rvc > 0 {
                let mut c_mat = DMatrix::<f64>::zeros(n_rvc, n_rvc);
                let mut schur_rhs = DVector::<f64>::zeros(n_rvc);
                for (grp_idx, grp) in spec.remote_groups.iter().enumerate() {
                    let mode = qlim.rvc_modes[grp_idx];
                    let lam = qlim.rvc_lambda[grp_idx];
                    let gamma = opts.gamma_scale * grp.b_scale;
                    qlim.u_cols[grp_idx].clear();
                    qlim.w_rows[grp_idx].clear();
                    fill_remote_u_col_sparse(grp, mode, lam, active, &mut qlim.u_cols[grp_idx]);
                    match mode {
                        RemoteMode::Regulating => {
                            qlim.w_rows[grp_idx].push((active + grp.target_perm_bus, gamma));
                        }
                        RemoteMode::AtMin | RemoteMode::AtMax => {
                            c_mat[(grp_idx, grp_idx)] = 1.0;
                        }
                    }
                    let w_dot_d0: f64 = qlim.w_rows[grp_idx]
                        .iter()
                        .map(|&(col, val)| val * self.mismatch[col])
                        .sum();
                    schur_rhs[grp_idx] = -qlim.phi[grp_idx] - w_dot_d0;
                }
                match self.solve_blocked_schur(
                    base,
                    qlim,
                    n_rvc,
                    n_state,
                    &mut c_mat,
                    &schur_rhs,
                    opts.use_multi_rhs,
                    opts.strip_width(n_state),
                    opts.schur_damping,
                ) {
                    Ok(du) => du_rvc = du,
                    Err(e) => {
                        self.timings.ac_iterations += iteration_started.elapsed();
                        return Err((it, residual, e));
                    }
                }
            }

            let mut damp = 1.0_f64;
            for k in 0..active {
                if qlim.q_row_active[k] {
                    damp =
                        tighten_vm_damping(damp, self.vm[k], self.mismatch[active + k], 0.1, None);
                }
            }
            for k in 0..active {
                self.va[k] += damp * self.mismatch[k];
                if qlim.q_row_active[k] {
                    self.vm[k] += damp * self.mismatch[active + k];
                }
            }
            for grp_idx in 0..n_rvc {
                qlim.apply_rvc_step(spec, grp_idx, damp * du_rvc[grp_idx]);
            }
            self.refresh_v_from_polar(qlim, false);
            self.timings.ac_iterations += iteration_started.elapsed();
        }

        unreachable!("loop returns at it == max_iter")
    }
}
