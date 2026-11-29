//! `CpfKernel` adapter and Bevy [`AugmentedBorderPlugin`] bridging the shared
//! `partition` + `schur` engine into `crate::cpf::CpfStudy`.
//!
//! Installing [`AugmentedBorderPlugin`] onto a `CpfStudy` replaces its `CpfKernelRes`
//! directly with [`AugmentedCpfKernel`], activating:
//! - Bidirectional Box-MCP local Q-limits (`clip` + `mid`);
//! - Coordinated multi-generator remote voltage control (RVC);
//! - Adaptive one-shot sparse promotion + 1-nonzero RVC-style reverse release;
//! - Zero-copy wavefront dual-sparse Schur (`factor_schur_fused` + `resolve_transpose`);
//! - Sharp Limit-Induced Bifurcation (LIB) corner turning.

use std::marker::PhantomData;
use std::time::Instant;

use bevy_app::{App, Plugin};
use nalgebra::{DMatrix, DVector};

use crate::basic::solver::{DefaultSolver, Solve};
use crate::cpf::{
    ContinuationCoords, CorrectorOutcome, CpfKernel, CpfKernelRes, CpfPluginErrorRes,
    CpfPointRecord, LibCornerOutput, PreparedCpfRes, TangentOutput,
};

use super::{
    border::QlimWorkspace,
    kernels::{LocalPvMode, RemoteMode, classify_local_pv, classify_remote_group},
    model::{QlimOptions, QlimTimings, RemoteVoltageGroup, SharedQlimBaseline},
    partition::{BorderState, PromotedState, build_loading_dir},
    schur::CpfBorderExtension,
};

/// Checkpoint stored in canonical base-bus order so rollbacks remain exact even if
/// adaptive promotion occurred during a rejected step.
#[derive(Clone)]
struct AugmentedCheckpoint {
    va_base: Vec<f64>,
    vm_base: Vec<f64>,
    /// Per original bus index: saved local PV mode (for both unpromoted and promoted PV specs).
    mode_by_orig: Vec<LocalPvMode>,
    /// Per original bus index: saved released reactive injection `q_rel`.
    q_rel_by_orig: Vec<f64>,
    rvc_lam: Vec<f64>,
    rvc_modes: Vec<RemoteMode>,
    loading: f64,
}

/// Unified `(k + 1) x (k + 1)` bordered Schur-complement + adaptive-promotion CPF kernel.
pub struct AugmentedCpfKernel<S: Solve = DefaultSolver> {
    base: SharedQlimBaseline,
    b_dir_base: Vec<f64>,
    ws: QlimWorkspace<S>,
    opts: QlimOptions,
    promoted: Option<PromotedState>,
    promotions_done: usize,
    pv_modes: Vec<LocalPvMode>,
    rvc_lam: Vec<f64>,
    rvc_modes: Vec<RemoteMode>,
    border: BorderState,
    loading: f64,
    /// Accepted per-original-bus local PV modes for detecting newly clamped trigger buses at LIB.
    accepted_mode_by_orig: Vec<LocalPvMode>,
    checkpoint: Option<AugmentedCheckpoint>,
}

impl<S: Solve + Default> AugmentedCpfKernel<S> {
    pub fn new(base: SharedQlimBaseline, opts: QlimOptions) -> Self {
        let ws = QlimWorkspace::<S>::from_baseline(&base);
        Self::from_parts(base, ws, opts)
    }
}

impl<S: Solve> AugmentedCpfKernel<S> {
    pub(crate) fn from_parts(
        base: SharedQlimBaseline,
        ws: QlimWorkspace<S>,
        opts: QlimOptions,
    ) -> Self {
        let n_bus = base.y_bus.ncols();
        let n_remote = base.remote_groups.len();
        let b_dir_base = build_loading_dir(&base);
        let pv_modes = vec![LocalPvMode::Pv; base.npv];
        Self {
            base,
            b_dir_base,
            ws,
            opts,
            promoted: None,
            promotions_done: 0,
            pv_modes,
            rvc_lam: vec![0.0; n_remote],
            rvc_modes: vec![RemoteMode::Regulating; n_remote],
            border: BorderState::new(n_bus),
            loading: 1.0,
            accepted_mode_by_orig: vec![LocalPvMode::Pv; n_bus],
            checkpoint: None,
        }
    }

    /// Borrow the underlying workspace (for legacy `PreparedQlim::run_cpf` reuse).
    pub(crate) fn into_workspace(self) -> QlimWorkspace<S> {
        self.ws
    }

    #[inline]
    fn active_base(&self) -> &SharedQlimBaseline {
        self.promoted.as_ref().map_or(&self.base, |p| &p.base)
    }

    #[inline]
    fn active_b_dir(&self) -> &[f64] {
        self.promoted
            .as_ref()
            .map_or(self.b_dir_base.as_slice(), |p| p.b_dir.as_slice())
    }

    #[inline]
    fn cur_to_base_perm(&self, cur_p: usize) -> usize {
        self.promoted
            .as_ref()
            .map_or(cur_p, |p| p.cur_to_base_perm[cur_p])
    }

    fn snapshot_mode_by_orig(&self) -> (Vec<LocalPvMode>, Vec<f64>) {
        let n_bus = self.base.y_bus.ncols();
        let mut mode_by_orig = vec![LocalPvMode::Pv; n_bus];
        let mut q_rel_by_orig = vec![0.0; n_bus];
        let cur_base = self.active_base();
        for (idx, spec) in cur_base.local_pv.iter().enumerate() {
            mode_by_orig[spec.orig_bus] = self.pv_modes[idx];
        }
        if let Some(p) = &self.promoted {
            for (idx, spec) in p.specs.iter().enumerate() {
                mode_by_orig[spec.orig_bus] = p.modes[idx];
                q_rel_by_orig[spec.orig_bus] = p.q_rel[idx];
            }
        }
        (mode_by_orig, q_rel_by_orig)
    }

    /// Project a canonical tangent into the current partition's `(t_x0, t_u)`.
    fn project_tangent_to_active(&self, tangent: &ContinuationCoords) -> (Vec<f64>, Vec<f64>) {
        let cur_base = self.active_base();
        let n_active = cur_base.npq + cur_base.npv;
        let n_state = cur_base.npv + 2 * cur_base.npq;
        let mut t_x0 = vec![0.0; n_state];
        for cur_p in 0..n_active {
            let base_p = self.cur_to_base_perm(cur_p);
            t_x0[cur_p] = tangent.va[base_p];
        }
        for cur_p in 0..cur_base.npq {
            let base_p = self.cur_to_base_perm(cur_p);
            t_x0[n_active + cur_p] = tangent.vm[base_p];
        }

        let k_local = self.border.k_local();
        let k_rel = self.border.k_rel();
        let k_rvc = cur_base.remote_groups.len();
        let mut t_u = vec![0.0; k_local + k_rel + k_rvc];
        for (j, &local_idx) in self.border.active_local_pv.iter().enumerate() {
            let cur_g = cur_base.local_pv[local_idx].perm_bus;
            t_u[j] = tangent.vm[self.cur_to_base_perm(cur_g)];
        }
        // Released promoted ports correspond to auxiliary `q_rel` (not in canonical `(va, vm, aux)`): t_u = 0.0.
        for g in 0..k_rvc {
            t_u[k_local + k_rel + g] = tangent.aux[g];
        }
        (t_x0, t_u)
    }

    /// Lift active-partition tangent components `(t_x0, t_u, t_alpha)` into canonical base coordinates.
    fn lift_tangent_to_canonical(
        &self,
        t_x0: &[f64],
        t_u: &[f64],
        t_alpha: f64,
    ) -> ContinuationCoords {
        let cur_base = self.active_base();
        let n_active = cur_base.npq + cur_base.npv;
        let mut va = vec![0.0; n_active];
        let mut vm = vec![0.0; n_active];
        for cur_p in 0..n_active {
            let base_p = self.cur_to_base_perm(cur_p);
            va[base_p] = t_x0[cur_p];
        }
        for cur_p in 0..cur_base.npq {
            let base_p = self.cur_to_base_perm(cur_p);
            vm[base_p] = t_x0[n_active + cur_p];
        }
        // Released promoted buses are back on PV (`|V| = V_set`), so force `vm = 0` cleanly.
        if let Some(p) = &self.promoted {
            for &p_idx in &self.border.released_promoted {
                let cur_g = p.specs[p_idx].perm_bus;
                vm[p.cur_to_base_perm[cur_g]] = 0.0;
            }
        }
        for (j, &local_idx) in self.border.active_local_pv.iter().enumerate() {
            let cur_g = cur_base.local_pv[local_idx].perm_bus;
            vm[self.cur_to_base_perm(cur_g)] = t_u[j];
        }
        let k_local = self.border.k_local();
        let k_rel = self.border.k_rel();
        let k_rvc = cur_base.remote_groups.len();
        let mut aux = vec![0.0; k_rvc];
        for g in 0..k_rvc {
            aux[g] = t_u[k_local + k_rel + g];
        }
        ContinuationCoords {
            va,
            vm,
            aux,
            lambda: t_alpha,
        }
    }

    fn maybe_promote_if_needed(&mut self) -> bool {
        if !self.opts.enable_adaptive_promotion || self.promotions_done >= self.opts.max_promotions
        {
            return false;
        }
        let k_loc = self
            .pv_modes
            .iter()
            .filter(|&&m| m != LocalPvMode::Pv)
            .count();
        let cur_base = self.active_base();
        let n_state = cur_base.npv + 2 * cur_base.npq;
        if k_loc > self.opts.promote_threshold(n_state) {
            let prev = self.promoted.take();
            self.promoted = Some(self.ws.promote_active_pvs_scaled(
                &self.base,
                prev,
                &mut self.pv_modes,
                self.loading,
            ));
            self.promotions_done += 1;
            return true;
        }
        false
    }

    fn compute_sigma_min_j0(&mut self) -> f64 {
        let (n_state, cp, ri, vals, use_prom) = match &self.promoted {
            Some(p) => (
                p.base.npv + 2 * p.base.npq,
                &p.j_pattern.j_col_ptrs,
                &p.j_pattern.j_row_indices,
                &p.j_values,
                true,
            ),
            None => (
                self.base.npv + 2 * self.base.npq,
                &self.ws.j_pattern.j_col_ptrs,
                &self.ws.j_pattern.j_row_indices,
                &self.ws.j_values,
                false,
            ),
        };
        if n_state <= 800 {
            let mut j0 = DMatrix::<f64>::zeros(n_state, n_state);
            for col in 0..n_state {
                for p in cp[col]..cp[col + 1] {
                    j0[(ri[p], col)] = vals[p];
                }
            }
            return j0.svd(false, false).singular_values.min();
        }
        let mut vec = vec![1.0 / (n_state as f64).sqrt(); n_state];
        let mut est = f64::NAN;
        let solver = if use_prom {
            &mut self.ws.promoted_solver
        } else {
            &mut self.ws.solver
        };
        for _ in 0..10 {
            if solver.resolve(&mut vec).is_err() {
                return 0.0;
            }
            let norm = vec.iter().map(|x| x * x).sum::<f64>().sqrt();
            if !norm.is_finite() || norm <= 0.0 {
                return 0.0;
            }
            est = 1.0 / norm;
            for x in &mut vec {
                *x /= norm;
            }
        }
        est
    }

    fn classify_remote_only(&mut self) {
        let cur_base = self.promoted.as_ref().map_or(&self.base, |p| &p.base);
        for (g_idx, grp) in cur_base.remote_groups.iter().enumerate() {
            let gamma = self.opts.gamma_scale * grp.b_scale;
            let (mode, _) = classify_remote_group(
                self.rvc_lam[g_idx],
                self.ws.v_m[grp.target_perm_bus],
                grp,
                gamma,
            );
            self.rvc_modes[g_idx] = mode;
        }
    }
}

impl<S: Solve + Send + Sync> CpfKernel for AugmentedCpfKernel<S> {
    fn solve_base_point(
        &mut self,
        base_lambda: f64,
        tol: f64,
        max_iter: usize,
        factorizations: &mut usize,
        resolves: &mut usize,
    ) -> Result<usize, String> {
        self.promoted = None;
        self.promotions_done = 0;
        self.ws.init_state(&self.base);
        self.pv_modes = vec![LocalPvMode::Pv; self.base.npv];
        self.rvc_lam.fill(0.0);
        self.rvc_modes.fill(RemoteMode::Regulating);
        self.loading = base_lambda;

        let mut qlim_active = false;
        let mut timings = QlimTimings::default();
        let mut remote_conflicting = vec![false; self.base.remote_groups.len()];
        let mut iter = 0usize;

        while iter <= max_iter {
            let t_asm = Instant::now();
            self.ws.apply_pq_injections_scaled(
                &self.base,
                self.promoted.as_ref(),
                self.loading,
                &self.rvc_lam,
            );
            let pre_f0 = self
                .ws
                .eval_scalc_and_base_f0(&self.base, self.promoted.as_mut());
            if !pre_f0.is_finite() {
                return Err(format!(
                    "CPF base solve at lambda={base_lambda} produced non-finite mismatch"
                ));
            }
            if self.opts.enable_local_qlim && !qlim_active && pre_f0 < self.opts.qlim_activation_tol
            {
                qlim_active = true;
            }
            if self.opts.enable_local_qlim && qlim_active {
                self.ws.classify_local_pvs_scaled(
                    &self.base,
                    self.promoted.as_mut(),
                    self.loading,
                    &mut self.pv_modes,
                    self.opts.gamma_scale,
                    self.opts.allow_pv_release,
                );
                if self.maybe_promote_if_needed() {
                    continue;
                }
            }
            self.classify_remote_only();

            let (norm_f0, norm_phi, norm_inactive) = self.ws.build_border_and_residuals_scaled(
                &self.base,
                self.promoted.as_mut(),
                self.loading,
                &self.pv_modes,
                &self.rvc_lam,
                &mut self.rvc_modes,
                &mut self.border,
                self.opts.enable_local_qlim && qlim_active,
                self.opts.gamma_scale,
            );
            let max_res = norm_f0.max(norm_phi).max(norm_inactive);
            if max_res < tol && (!self.opts.enable_local_qlim || qlim_active) {
                return Ok(iter);
            }
            if iter == max_iter {
                break;
            }

            self.ws
                .factor_and_solve_host(
                    &self.base,
                    self.promoted.as_mut(),
                    None,
                    t_asm,
                    &mut timings,
                )
                .map_err(|e| format!("CPF base J0 solve failed at iter {iter}: {e}"))?;
            *factorizations += 1;

            let k_total = self.border.phi.len();
            let delta_u = if k_total > 0 {
                self.ws.solve_schur_border(
                    &self.base,
                    self.promoted.as_mut(),
                    &self.border,
                    &self.rvc_lam,
                    &self.rvc_modes,
                    &mut remote_conflicting,
                    &self.opts,
                    resolves,
                    &mut timings,
                )?
            } else {
                Vec::new()
            };

            self.ws.apply_damped_step_scaled(
                &self.base,
                self.promoted.as_mut(),
                &self.border,
                &delta_u,
                &mut self.rvc_lam,
            );
            iter += 1;
        }

        Err(format!(
            "CPF base point lambda={base_lambda} did not converge in {max_iter} iterations"
        ))
    }

    fn save_checkpoint(&mut self) {
        let coords = self.coords();
        let (mode_by_orig, q_rel_by_orig) = self.snapshot_mode_by_orig();
        self.checkpoint = Some(AugmentedCheckpoint {
            va_base: coords.va,
            vm_base: coords.vm,
            mode_by_orig,
            q_rel_by_orig,
            rvc_lam: self.rvc_lam.clone(),
            rvc_modes: self.rvc_modes.clone(),
            loading: self.loading,
        });
    }

    fn rollback_checkpoint(&mut self) {
        let Some(cp) = self.checkpoint.clone() else {
            return;
        };
        let n_active = self.base.npq + self.base.npv;
        for cur_p in 0..n_active {
            let base_p = self.cur_to_base_perm(cur_p);
            self.ws.v_a[cur_p] = cp.va_base[base_p];
            self.ws.v_m[cur_p] = cp.vm_base[base_p];
        }
        self.ws.refresh_v(n_active);

        {
            let cur_base = self.promoted.as_ref().map_or(&self.base, |p| &p.base);
            for (idx, spec) in cur_base.local_pv.iter().enumerate() {
                self.pv_modes[idx] = cp.mode_by_orig[spec.orig_bus];
            }
        }
        if let Some(p) = &mut self.promoted {
            for (idx, spec) in p.specs.iter().enumerate() {
                p.modes[idx] = cp.mode_by_orig[spec.orig_bus];
                p.q_rel[idx] = cp.q_rel_by_orig[spec.orig_bus];
            }
        }
        self.rvc_lam.copy_from_slice(&cp.rvc_lam);
        self.rvc_modes.copy_from_slice(&cp.rvc_modes);
        self.loading = cp.loading;
    }

    fn commit_accepted_point(&mut self) {
        let (modes, _) = self.snapshot_mode_by_orig();
        self.accepted_mode_by_orig = modes;
        // Only promote newly saturated local PV buses AFTER a point has converged and been
        // accepted, so rejected predictor overshoots never pollute PromotedState with
        // transient ghost buses.
        if self.opts.enable_local_qlim && self.maybe_promote_if_needed() {
            self.ws.apply_pq_injections_scaled(
                &self.base,
                self.promoted.as_ref(),
                self.loading,
                &self.rvc_lam,
            );
            let _ = self
                .ws
                .eval_scalc_and_base_f0(&self.base, self.promoted.as_mut());
        }
    }

    fn coords(&self) -> ContinuationCoords {
        let n_active = self.base.npq + self.base.npv;
        let mut va = vec![0.0; n_active];
        let mut vm = vec![0.0; n_active];
        for cur_p in 0..n_active {
            let base_p = self.cur_to_base_perm(cur_p);
            va[base_p] = self.ws.v_a[cur_p];
            vm[base_p] = self.ws.v_m[cur_p];
        }
        ContinuationCoords {
            va,
            vm,
            aux: self.rvc_lam.clone(),
            lambda: self.loading,
        }
    }

    fn apply_prediction(&mut self, tangent: &ContinuationCoords, step: f64) -> ContinuationCoords {
        let n_active = self.base.npq + self.base.npv;
        let cur_npq = self.active_base().npq;

        for cur_p in 0..n_active {
            let base_p = self.cur_to_base_perm(cur_p);
            self.ws.v_a[cur_p] += step * tangent.va[base_p];
        }
        for cur_p in 0..cur_npq {
            let base_p = self.cur_to_base_perm(cur_p);
            self.ws.v_m[cur_p] = (self.ws.v_m[cur_p] + step * tangent.vm[base_p]).max(0.15);
        }
        if let Some(p) = &self.promoted {
            for (p_idx, spec) in p.specs.iter().enumerate() {
                if p.modes[p_idx] == LocalPvMode::Pv {
                    self.ws.v_m[spec.perm_bus] = spec.v_set_pu;
                }
            }
        }
        {
            let cur_base = self.promoted.as_ref().map_or(&self.base, |p| &p.base);
            for (local_idx, spec) in cur_base.local_pv.iter().enumerate() {
                if self.pv_modes[local_idx] != LocalPvMode::Pv {
                    let base_p = self
                        .promoted
                        .as_ref()
                        .map_or(spec.perm_bus, |p| p.cur_to_base_perm[spec.perm_bus]);
                    self.ws.v_m[spec.perm_bus] =
                        (self.ws.v_m[spec.perm_bus] + step * tangent.vm[base_p]).max(0.15);
                } else {
                    self.ws.v_m[spec.perm_bus] = spec.v_set_pu;
                }
            }
            for (g, grp) in cur_base.remote_groups.iter().enumerate() {
                self.rvc_lam[g] =
                    (self.rvc_lam[g] + step * tangent.aux[g]).clamp(grp.lambda_min, grp.lambda_max);
            }
        }
        self.loading += step * tangent.lambda;
        self.ws.refresh_v(n_active);
        self.coords()
    }

    fn compute_tangent(
        &mut self,
        prev_tangent: Option<&ContinuationCoords>,
        track_spectral: bool,
        factorizations: &mut usize,
        resolves: &mut usize,
    ) -> Result<TangentOutput, String> {
        let t_asm = Instant::now();
        let mut timings = QlimTimings::default();
        self.ws.apply_pq_injections_scaled(
            &self.base,
            self.promoted.as_ref(),
            self.loading,
            &self.rvc_lam,
        );
        let _ = self
            .ws
            .eval_scalc_and_base_f0(&self.base, self.promoted.as_mut());
        let _ = self.ws.build_border_and_residuals_scaled(
            &self.base,
            self.promoted.as_mut(),
            self.loading,
            &self.pv_modes,
            &self.rvc_lam,
            &mut self.rvc_modes,
            &mut self.border,
            self.opts.enable_local_qlim,
            self.opts.gamma_scale,
        );

        let mut z_b = self.active_b_dir().to_vec();
        self.ws
            .factor_and_solve_host(
                &self.base,
                self.promoted.as_mut(),
                Some(&mut z_b),
                t_asm,
                &mut timings,
            )
            .map_err(|e| format!("CPF tangent J0 factorization failed: {e}"))?;
        *factorizations += 1;

        let sigma_min_j0 = if track_spectral {
            Some(self.compute_sigma_min_j0())
        } else {
            None
        };

        let proj = prev_tangent.map(|pt| self.project_tangent_to_active(pt));
        let b_dir_cur = self.active_b_dir().to_vec();
        let ext = CpfBorderExtension {
            b_dir: &b_dir_cur,
            pre_solved_zb: Some(&z_b),
            t_x0: proj.as_ref().map(|(tx, _)| tx.as_slice()),
            t_u: proj.as_ref().map(|(_, tu)| tu.as_slice()),
            t_alpha: prev_tangent.map_or(1.0, |pt| pt.lambda),
            g_arc: 0.0,
            is_tangent: true,
            compute_sigma_min_s: track_spectral,
        };

        let sol = self.ws.solve_cpf_schur_step(
            &self.base,
            self.promoted.as_ref(),
            &self.border,
            &self.rvc_lam,
            &self.rvc_modes,
            &ext,
            &self.opts,
            resolves,
        )?;

        let mut tangent = self.lift_tangent_to_canonical(&sol.delta_x0, &sol.delta_u, sol.delta_alpha);
        let norm = tangent.norm();
        if !norm.is_finite() || norm < 1e-14 {
            return Err("CPF tangent norm collapsed".into());
        }
        tangent.scale(1.0 / norm);
        if let Some(prev) = prev_tangent {
            if prev.dot(&tangent) < 0.0 {
                tangent.scale(-1.0);
            }
        } else if tangent.lambda < 0.0 {
            tangent.scale(-1.0);
        }

        Ok(TangentOutput {
            tangent,
            sigma_min_j0,
            sigma_min_s: sol.sigma_min_s,
        })
    }

    fn run_corrector(
        &mut self,
        pred: &ContinuationCoords,
        tangent: &ContinuationCoords,
        tol: f64,
        max_iter: usize,
        factorizations: &mut usize,
        resolves: &mut usize,
    ) -> Result<CorrectorOutcome, ()> {
        let mut timings = QlimTimings::default();
        let mut it = 0usize;

        while it <= max_iter {
            let t_asm = Instant::now();
            self.ws.apply_pq_injections_scaled(
                &self.base,
                self.promoted.as_ref(),
                self.loading,
                &self.rvc_lam,
            );
            let pre_f0 = self
                .ws
                .eval_scalc_and_base_f0(&self.base, self.promoted.as_mut());
            if !pre_f0.is_finite() || self.loading < 0.0 {
                return Err(());
            }

            if self.opts.enable_local_qlim {
                self.ws.classify_local_pvs_scaled(
                    &self.base,
                    self.promoted.as_mut(),
                    self.loading,
                    &mut self.pv_modes,
                    self.opts.gamma_scale,
                    self.opts.allow_pv_release,
                );
            }
            self.classify_remote_only();

            let (norm_f0, norm_phi, norm_inactive) = self.ws.build_border_and_residuals_scaled(
                &self.base,
                self.promoted.as_mut(),
                self.loading,
                &self.pv_modes,
                &self.rvc_lam,
                &mut self.rvc_modes,
                &mut self.border,
                self.opts.enable_local_qlim,
                self.opts.gamma_scale,
            );
            let cur = self.coords();
            let g_arc = cur.plane_residual(pred, tangent);
            let max_res = norm_f0.max(norm_phi).max(norm_inactive).max(g_arc.abs());
            if max_res < tol {
                let (cur_modes, _) = self.snapshot_mode_by_orig();
                let newly_clamped_orig_buses: Vec<usize> = cur_modes
                    .iter()
                    .enumerate()
                    .filter(|&(orig, &m)| {
                        self.accepted_mode_by_orig[orig] == LocalPvMode::Pv && m != LocalPvMode::Pv
                    })
                    .map(|(orig, _)| orig)
                    .collect();
                return Ok(CorrectorOutcome {
                    iterations: it,
                    newly_clamped_orig_buses,
                });
            }
            if it == max_iter {
                return Err(());
            }

            self.ws
                .factor_and_solve_host(
                    &self.base,
                    self.promoted.as_mut(),
                    None,
                    t_asm,
                    &mut timings,
                )
                .map_err(|_| ())?;
            *factorizations += 1;

            let (t_x0, t_u) = self.project_tangent_to_active(tangent);
            let b_dir_cur = self.active_b_dir().to_vec();
            let ext = CpfBorderExtension {
                b_dir: &b_dir_cur,
                pre_solved_zb: None,
                t_x0: Some(&t_x0),
                t_u: Some(&t_u),
                t_alpha: tangent.lambda,
                g_arc,
                is_tangent: false,
                compute_sigma_min_s: false,
            };
            let sol = self
                .ws
                .solve_cpf_schur_step(
                    &self.base,
                    self.promoted.as_ref(),
                    &self.border,
                    &self.rvc_lam,
                    &self.rvc_modes,
                    &ext,
                    &self.opts,
                    resolves,
                )
                .map_err(|_| ())?;

            // Write `sol.delta_x0` into the active `f0` buffer so `apply_damped_step_scaled` can apply it uniformly.
            match self.promoted.as_mut() {
                Some(p) => p.f0.copy_from_slice(&sol.delta_x0),
                None => self.ws.f0.copy_from_slice(&sol.delta_x0),
            }
            let step_alpha = self.ws.apply_damped_step_scaled(
                &self.base,
                self.promoted.as_mut(),
                &self.border,
                &sol.delta_u,
                &mut self.rvc_lam,
            );
            self.loading += step_alpha * sol.delta_alpha;
            it += 1;
        }

        Err(())
    }

    fn try_turn_lib_corner(
        &mut self,
        pre_tangent: &ContinuationCoords,
        probe_step: f64,
        track_spectral: bool,
        factorizations: &mut usize,
        resolves: &mut usize,
    ) -> Option<LibCornerOutput> {
        if !self.opts.enable_local_qlim {
            return None;
        }
        self.save_checkpoint();

        // Probe slightly forward along `pre_tangent` to detect PV bus(es) hitting limits.
        let _ = self.apply_prediction(pre_tangent, probe_step);
        self.ws.apply_pq_injections_scaled(
            &self.base,
            self.promoted.as_ref(),
            self.loading,
            &self.rvc_lam,
        );
        let _ = self
            .ws
            .eval_scalc_and_base_f0(&self.base, self.promoted.as_mut());

        let probe_loading = self.loading;
        let mut trigger_unprom: Vec<(usize, LocalPvMode, usize)> = Vec::new();
        let mut trigger_prom: Vec<(usize, LocalPvMode, usize)> = Vec::new();

        {
            let cur_base = self.active_base();
            for (idx, spec) in cur_base.local_pv.iter().enumerate() {
                if self.pv_modes[idx] == LocalPvMode::Pv {
                    let q_gen = self.ws.s_calc[spec.perm_bus].im - probe_loading * spec.q_fixed_pu;
                    let gamma = self.opts.gamma_scale * spec.b_scale;
                    let cand = classify_local_pv(
                        q_gen,
                        self.ws.v_m[spec.perm_bus],
                        spec,
                        gamma,
                        LocalPvMode::Pv,
                        self.opts.allow_pv_release,
                    );
                    if cand != LocalPvMode::Pv {
                        trigger_unprom.push((idx, cand, spec.orig_bus));
                    }
                }
            }
            if let Some(p) = &self.promoted {
                for (idx, spec) in p.specs.iter().enumerate() {
                    if p.modes[idx] == LocalPvMode::Pv {
                        let q_gen = p.q_rel[idx];
                        let gamma = self.opts.gamma_scale * spec.b_scale;
                        let cand = classify_local_pv(
                            q_gen,
                            self.ws.v_m[spec.perm_bus],
                            spec,
                            gamma,
                            LocalPvMode::Pv,
                            self.opts.allow_pv_release,
                        );
                        if cand != LocalPvMode::Pv {
                            trigger_prom.push((idx, cand, spec.orig_bus));
                        }
                    }
                }
            }
        }

        // Restore exact corner state before applying candidate post-limit modes.
        self.rollback_checkpoint();
        self.ws.apply_pq_injections_scaled(
            &self.base,
            self.promoted.as_ref(),
            self.loading,
            &self.rvc_lam,
        );
        let _ = self
            .ws
            .eval_scalc_and_base_f0(&self.base, self.promoted.as_mut());

        // Fallback: if the small probe didn't cross yet, select the tightest PV bus near its Q-limit.
        if trigger_unprom.is_empty() && trigger_prom.is_empty() {
            let mut best: Option<(f64, bool, usize, LocalPvMode, usize)> = None;
            let cur_base = self.active_base();
            for (idx, spec) in cur_base.local_pv.iter().enumerate() {
                if self.pv_modes[idx] == LocalPvMode::Pv {
                    let q_gen = self.ws.s_calc[spec.perm_bus].im - self.loading * spec.q_fixed_pu;
                    let m_max = spec.q_max_pu - q_gen;
                    let m_min = q_gen - spec.q_min_pu;
                    if m_max.is_finite() && m_max < 0.08 && best.is_none_or(|b| m_max < b.0) {
                        best = Some((m_max, false, idx, LocalPvMode::QMax, spec.orig_bus));
                    }
                    if m_min.is_finite() && m_min < 0.08 && best.is_none_or(|b| m_min < b.0) {
                        best = Some((m_min, false, idx, LocalPvMode::QMin, spec.orig_bus));
                    }
                }
            }
            if let Some(p) = &self.promoted {
                for (idx, spec) in p.specs.iter().enumerate() {
                    if p.modes[idx] == LocalPvMode::Pv {
                        let q_gen = p.q_rel[idx];
                        let m_max = spec.q_max_pu - q_gen;
                        let m_min = q_gen - spec.q_min_pu;
                        if m_max.is_finite() && m_max < 0.08 && best.is_none_or(|b| m_max < b.0) {
                            best = Some((m_max, true, idx, LocalPvMode::QMax, spec.orig_bus));
                        }
                        if m_min.is_finite() && m_min < 0.08 && best.is_none_or(|b| m_min < b.0) {
                            best = Some((m_min, true, idx, LocalPvMode::QMin, spec.orig_bus));
                        }
                    }
                }
            }
            if let Some((_, is_prom, idx, mode, orig)) = best {
                if is_prom {
                    trigger_prom.push((idx, mode, orig));
                } else {
                    trigger_unprom.push((idx, mode, orig));
                }
            }
        }
        if trigger_unprom.is_empty() && trigger_prom.is_empty() {
            return None;
        }

        // Apply candidate post-limit modes at the corner.
        let mut trigger_buses = Vec::new();
        for &(idx, mode, orig) in &trigger_unprom {
            self.pv_modes[idx] = mode;
            trigger_buses.push(orig);
        }
        if let Some(p) = &mut self.promoted {
            for &(idx, mode, orig) in &trigger_prom {
                p.modes[idx] = mode;
                trigger_buses.push(orig);
            }
        }

        let Ok(mut post_out) =
            self.compute_tangent(None, track_spectral, factorizations, resolves)
        else {
            self.rollback_checkpoint();
            return None;
        };

        // Orient strictly into the KKT-feasible complementarity half-space:
        // QMax trigger -> d|V| < 0; QMin trigger -> d|V| > 0.
        let mut kkt_feas_score = 0.0;
        for &(_, mode, orig) in trigger_unprom.iter().chain(&trigger_prom) {
            let base_p = self.base.to_perm[orig];
            let tv = post_out.tangent.vm[base_p];
            match mode {
                LocalPvMode::QMax => kkt_feas_score -= tv,
                LocalPvMode::QMin => kkt_feas_score += tv,
                LocalPvMode::Pv => {}
            }
        }
        if kkt_feas_score < 0.0 {
            post_out.tangent.scale(-1.0);
        }

        if post_out.tangent.lambda < 0.0 {
            Some(LibCornerOutput {
                trigger_buses,
                post_tangent: post_out,
            })
        } else {
            self.rollback_checkpoint();
            None
        }
    }

    fn extract_point(
        &self,
        corr_iters: usize,
        t_lambda: f64,
        sigma_min_j0: Option<f64>,
        sigma_min_s: Option<f64>,
    ) -> CpfPointRecord {
        let cur_base = self.active_base();
        let n_bus = cur_base.y_bus.ncols();
        let mut voltage = DVector::zeros(n_bus);
        for (perm, &orig) in cur_base.from_perm.iter().enumerate() {
            voltage[orig] = self.ws.v[perm];
        }
        let mut clamped_qmax = self
            .pv_modes
            .iter()
            .filter(|&&m| m == LocalPvMode::QMax)
            .count();
        let mut clamped_qmin = self
            .pv_modes
            .iter()
            .filter(|&&m| m == LocalPvMode::QMin)
            .count();
        if let Some(p) = &self.promoted {
            clamped_qmax += p.modes.iter().filter(|&&m| m == LocalPvMode::QMax).count();
            clamped_qmin += p.modes.iter().filter(|&&m| m == LocalPvMode::QMin).count();
        }
        let active_border_k =
            self.border.k_local() + self.border.k_rel() + cur_base.remote_groups.len();
        let rvc_v_actual = cur_base
            .remote_groups
            .iter()
            .map(|g| self.ws.v_m[g.target_perm_bus])
            .collect();
        let rvc_status_code = self
            .rvc_modes
            .iter()
            .map(|&m| match m {
                RemoteMode::Regulating => 0u8,
                RemoteMode::AtMin => 1u8,
                RemoteMode::AtMax => 2u8,
            })
            .collect();

        CpfPointRecord {
            lambda: self.loading,
            voltage,
            corrector_iterations: corr_iters,
            clamped_qmax,
            clamped_qmin,
            active_border_k,
            t_lambda,
            sigma_min_j0,
            sigma_min_s,
            rvc_v_actual,
            rvc_status_code,
        }
    }
}

/// Pluggable Bevy [`Plugin`] activating bordered Box-MCP Q-limits, RVC, adaptive promotion,
/// and zero-copy wavefront Schur inside any [`crate::cpf::CpfStudy`] SubApp.
///
/// Installing this plugin via `CpfStudy::new(&prepared).with_plugin(AugmentedBorderPlugin::new(...))`
/// replaces `CpfKernelRes` directly so the legacy unconstrained path is never initialized or called.
pub struct AugmentedBorderPlugin<S: Solve + Default + Send + Sync + 'static = DefaultSolver> {
    options: QlimOptions,
    remote_groups: Vec<RemoteVoltageGroup>,
    _marker: PhantomData<S>,
}

impl AugmentedBorderPlugin<DefaultSolver> {
    pub fn new(options: QlimOptions, remote_groups: &[RemoteVoltageGroup]) -> Self {
        Self::with_solver(options, remote_groups)
    }

    pub fn local_qlim_only(options: QlimOptions) -> Self {
        Self::with_solver(options, &[])
    }
}

impl<S: Solve + Default + Send + Sync + 'static> AugmentedBorderPlugin<S> {
    pub fn with_solver(options: QlimOptions, remote_groups: &[RemoteVoltageGroup]) -> Self {
        Self {
            options,
            remote_groups: remote_groups.to_vec(),
            _marker: PhantomData,
        }
    }
}

impl<S: Solve + Default + Send + Sync + 'static> Plugin for AugmentedBorderPlugin<S> {
    fn build(&self, app: &mut App) {
        let Some(cpf_base_res) = app.world().get_resource::<PreparedCpfRes>() else {
            panic!("AugmentedBorderPlugin requires PreparedCpfRes in the CPF SubApp");
        };
        let cpf_base = cpf_base_res.0.clone();
        match SharedQlimBaseline::from_cpf_baseline(&cpf_base, &self.remote_groups) {
            Ok(qlim_base) => {
                let kernel = AugmentedCpfKernel::<S>::new(qlim_base, self.options);
                app.insert_resource(CpfKernelRes(Box::new(kernel)));
            }
            Err(err) => {
                app.insert_resource(CpfPluginErrorRes(Some(err)));
            }
        }
    }
}
