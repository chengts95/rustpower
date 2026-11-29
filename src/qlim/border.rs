//! Single-point Semismooth Newton power-flow driver over the shared sparse-host
//! (`partition`) and wavefront Schur-complement (`schur`) engine.
//!
//! Keeps the base reduced Jacobian `J0` (`(2*npq + npv) x (2*npq + npv)`)
//! unchanged across iterations and PV<->PQ / remote-voltage switches.
//! Active local Q-limited PV buses and configured remote voltage control groups
//! enter the `k x k` Schur-complement border; when `enable_adaptive_promotion`
//! is enabled and `k_local > k*(n0)`, persistently saturated PV buses are
//! absorbed once into a private PQ partition while any subsequent PV release is
//! handled by a 1-nonzero RVC-style border port without another symbolic rebuild.

use std::time::Instant;

use bevy_ecs::prelude::Resource;
use nalgebra::DVector;
use num_complex::Complex64;

use crate::basic::{jacobian_cache::JacobianCache, solver::Solve};

use super::{
    kernels::{LocalPvMode, RemoteMode},
    model::{
        BusQStatus, LocalPvSpec, QlimOptions, QlimReport, QlimTimings, RemoteGroupResult,
        RemoteGroupStatus, SharedQlimBaseline,
    },
    partition::{BorderState, PromotedState},
};

/// Private numerical workspace owned by the QLim SubApp (shared by both single-point
/// PF and the CPF `AugmentedCpfKernel` adapter).
#[derive(Resource)]
pub struct QlimWorkspace<S: Solve> {
    pub(crate) j_pattern: JacobianCache,
    pub(crate) j_values: Vec<f64>,
    pub(crate) ibus: Vec<Complex64>,
    pub(crate) s_calc: Vec<Complex64>,
    pub(crate) s_eff: Vec<Complex64>,
    pub(crate) f0: Vec<f64>,
    pub(crate) v: Vec<Complex64>,
    pub(crate) v_m: Vec<f64>,
    pub(crate) v_a: Vec<f64>,
    pub(crate) v_norm: Vec<Complex64>,
    pub(crate) inv_vmag: Vec<f64>,
    pub(crate) solver: S,
    /// Separate solver instance used only when adaptive promotion (`k_local > k*(n0)`)
    /// triggers, leaving `self.solver` and its base symbolic cache untouched.
    pub(crate) promoted_solver: S,
    // Reusable column-major scratch for multi-RHS Schur solves (`n_state * nrhs`).
    pub(crate) z_buf: Vec<f64>,
    pub(crate) u_cols: Vec<Vec<(usize, f64)>>,
    pub(crate) w_rows: Vec<Vec<(usize, f64)>>,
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
            u_cols: Vec::new(),
            w_rows: Vec::new(),
        }
    }
}

impl<S: Solve> QlimWorkspace<S> {
    pub fn reset_solver(&mut self) {
        self.solver.reset();
        self.promoted_solver.reset();
    }

    /// Run one complete single-point bordered Schur-complement Semismooth Newton solve.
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
        if init_n_active >= n_bus || (base.npv + 2 * base.npq) == 0 {
            return QlimReport {
                error: Some("invalid bus partition: missing slack bus or empty active set".into()),
                elapsed: started.elapsed(),
                ..Default::default()
            };
        }

        self.init_state(base);

        let n_remote = base.remote_groups.len();
        let mut pv_modes = vec![LocalPvMode::Pv; base.npv];
        let mut qlim_active = false;
        let mut lambdas = vec![0.0_f64; n_remote];
        let mut remote_modes = vec![RemoteMode::Regulating; n_remote];
        let mut remote_conflicting = vec![false; n_remote];
        let mut promoted: Option<PromotedState> = None;
        let mut promotions_done = 0usize;
        let mut border = BorderState::new(n_bus);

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
            self.apply_pq_injections_scaled(base, promoted.as_ref(), 1.0, &lambdas);
            let pre_norm_f0 = self.eval_scalc_and_base_f0(base, promoted.as_mut());

            if options.enable_local_qlim && !qlim_active && pre_norm_f0 < options.qlim_activation_tol
            {
                qlim_active = true;
            }
            if options.enable_local_qlim && qlim_active {
                self.classify_local_pvs_scaled(
                    base,
                    promoted.as_mut(),
                    1.0,
                    &mut pv_modes,
                    options.gamma_scale,
                    options.allow_pv_release,
                );
                if options.enable_adaptive_promotion && promotions_done < options.max_promotions {
                    let k_loc = pv_modes.iter().filter(|&&m| m != LocalPvMode::Pv).count();
                    let cur_base = promoted.as_ref().map_or(base, |p| &p.base);
                    let n_state = cur_base.npv + 2 * cur_base.npq;
                    if k_loc > options.promote_threshold(n_state) {
                        timings.assemble += t_asm.elapsed();
                        let t_prom = Instant::now();
                        let prev = promoted.take();
                        promoted =
                            Some(self.promote_active_pvs_scaled(base, prev, &mut pv_modes, 1.0));
                        promotions_done += 1;
                        timings.promote += t_prom.elapsed();
                        continue;
                    }
                }
            }

            let (norm_f0, norm_phi, norm_inactive_viol) = self.build_border_and_residuals_scaled(
                base,
                promoted.as_mut(),
                1.0,
                &pv_modes,
                &lambdas,
                &mut remote_modes,
                &mut border,
                options.enable_local_qlim && qlim_active,
                options.gamma_scale,
            );
            let k_total = border.k_local() + border.k_rel() + n_remote;
            max_border_size = max_border_size.max(k_total);

            last_residual = norm_f0.max(norm_phi).max(norm_inactive_viol);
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

            if let Err(err) =
                self.factor_and_solve_host(base, promoted.as_mut(), None, t_asm, &mut timings)
            {
                last_error = Some(format!("base J0 linear solve failed at iter {iter}: {err}"));
                iters_done = iter;
                break;
            }
            factorizations += 1;

            let delta_u = if k_total > 0 {
                match self.solve_schur_border(
                    base,
                    promoted.as_mut(),
                    &border,
                    &lambdas,
                    &remote_modes,
                    &mut remote_conflicting,
                    options,
                    &mut extra_resolves,
                    &mut timings,
                ) {
                    Ok(du) => du,
                    Err(err) => {
                        last_error = Some(format!("{err} at iter {iter} (k={k_total})"));
                        iters_done = iter;
                        break;
                    }
                }
            } else {
                Vec::new()
            };

            self.apply_damped_step_scaled(
                base,
                promoted.as_mut(),
                &border,
                &delta_u,
                &mut lambdas,
            );
            iter += 1;
            iters_done = iter;
        }

        self.build_report(
            base,
            promoted.as_ref(),
            &pv_modes,
            &lambdas,
            &remote_modes,
            &remote_conflicting,
            converged,
            iters_done,
            factorizations,
            extra_resolves,
            last_residual,
            max_border_size,
            timings,
            started.elapsed(),
            last_error,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn build_report(
        &self,
        base: &SharedQlimBaseline,
        promoted: Option<&PromotedState>,
        pv_modes: &[LocalPvMode],
        lambdas: &[f64],
        remote_modes: &[RemoteMode],
        remote_conflicting: &[bool],
        converged: bool,
        iterations: usize,
        factorizations: usize,
        extra_resolves: usize,
        max_residual: f64,
        max_border_size: usize,
        timings: QlimTimings,
        elapsed: std::time::Duration,
        error: Option<String>,
    ) -> QlimReport {
        let final_base = promoted.map_or(base, |p| &p.base);
        let n_bus = final_base.y_bus.ncols();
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

        let mut write_local_specs = |specs: &[LocalPvSpec], modes: &[LocalPvMode]| {
            for (idx, spec) in specs.iter().enumerate() {
                bus_status[spec.orig_bus] = match modes[idx] {
                    LocalPvMode::Pv => BusQStatus::Pv,
                    LocalPvMode::QMin => BusQStatus::QMin,
                    LocalPvMode::QMax => BusQStatus::QMax,
                };
                bus_q_gen_mvar[spec.orig_bus] =
                    (self.s_calc[spec.perm_bus].im - spec.q_fixed_pu) * base.sbase;
            }
        };
        write_local_specs(&final_base.local_pv, pv_modes);
        if let Some(p) = promoted {
            write_local_specs(&p.specs, &p.modes);
        }

        let remote_groups = final_base
            .remote_groups
            .iter()
            .enumerate()
            .map(|(g_idx, grp)| {
                let lam = lambdas[g_idx];
                let member_q_pu = grp
                    .members
                    .iter()
                    .map(|m| {
                        let q = m.q_at(lam);
                        bus_status[m.orig_bus] = BusQStatus::RemoteControlledGen;
                        bus_q_gen_mvar[m.orig_bus] = q * base.sbase;
                        (m.orig_bus, q)
                    })
                    .collect();
                let status = if remote_conflicting[g_idx] && !converged {
                    RemoteGroupStatus::Conflicting
                } else {
                    match remote_modes[g_idx] {
                        RemoteMode::Regulating => RemoteGroupStatus::Regulating,
                        RemoteMode::AtMin => RemoteGroupStatus::AllAtQMin,
                        RemoteMode::AtMax => RemoteGroupStatus::AllAtQMax,
                    }
                };
                RemoteGroupResult {
                    target_bus_index: grp.target_orig_bus,
                    v_set_pu: grp.v_set_pu,
                    v_actual_pu: self.v_m[grp.target_perm_bus],
                    lambda: lam,
                    status,
                    member_q_pu,
                }
            })
            .collect();

        QlimReport {
            converged,
            iterations,
            factorizations,
            extra_resolves,
            max_residual,
            max_border_size,
            promoted_buses: promoted.map_or(0, |p| p.specs.len()),
            voltage,
            bus_status,
            bus_q_gen_mvar,
            remote_groups,
            timings,
            elapsed,
            error,
        }
    }
}
