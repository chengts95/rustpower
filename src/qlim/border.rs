//! Fixed-pattern bordered Schur-complement Semismooth Newton solver.
//!
//! Keeps the base reduced Jacobian `J0` (`(2*npq + npv) x (2*npq + npv)`)
//! unchanged across iterations and PV<->PQ / remote-voltage switches.
//! Active local Q-limited PV buses and configured remote voltage control groups
//! enter the `k x k` Schur-complement border:
//!
//!   [ J0   U ] [ delta_0 ]   [ -F0  ]
//!   [ W^T  C ] [ delta_u ] = [ -Phi ]
//!
//! When `enable_adaptive_promotion` is set and the active local border exceeds
//! `k*(n0)`, persistently saturated PV buses are absorbed once into a private
//! PQ partition while any subsequent PV release is handled by a 1-nonzero
//! RVC-style border port without another symbolic rebuild.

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

use super::{
    kernels::{
        LocalPvMode, RemoteMode, classify_local_pv, classify_remote_group, fill_local_pv_u_col,
        fill_local_pv_u_col_sparse, fill_local_pv_w_and_c_row, fill_remote_u_col,
        fill_remote_u_col_sparse, solve_dense_schur,
    },
    model::{
        BusQStatus, LocalPvSpec, QlimOptions, QlimReport, QlimTimings, RemoteGroupResult,
        RemoteGroupStatus, SharedQlimBaseline,
    },
};

/// Private numerical workspace owned by the QLim SubApp.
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
    promoted_solver: S,
    // Reusable column-major scratch for multi-RHS Schur solves (`n_state * nrhs`).
    pub(crate) z_buf: Vec<f64>,
    pub(crate) u_cols: Vec<Vec<(usize, f64)>>,
    pub(crate) w_rows: Vec<Vec<(usize, f64)>>,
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

/// Active partition dimensions and mutable linear-system buffers (base or promoted).
struct ActiveStep<'a, S: Solve> {
    base: &'a SharedQlimBaseline,
    j_pattern: &'a JacobianCache,
    j_values: &'a mut [f64],
    f0: &'a mut [f64],
    solver: &'a mut S,
}

impl<S: Solve> ActiveStep<'_, S> {
    #[inline]
    fn npq(&self) -> usize {
        self.base.npq
    }
    #[inline]
    fn npv(&self) -> usize {
        self.base.npv
    }
    #[inline]
    fn n_state(&self) -> usize {
        self.base.npv + 2 * self.base.npq
    }
}

/// Per-iteration active border index lists and residuals.
struct BorderState {
    active_local_pv: Vec<usize>,
    released_promoted: Vec<usize>,
    perm_to_local_border: Vec<usize>,
    phi: Vec<f64>,
}

impl BorderState {
    fn new(n_bus: usize) -> Self {
        Self {
            active_local_pv: Vec::new(),
            released_promoted: Vec::new(),
            perm_to_local_border: vec![usize::MAX; n_bus],
            phi: Vec::new(),
        }
    }
    #[inline]
    fn k_local(&self) -> usize {
        self.active_local_pv.len()
    }
    #[inline]
    fn k_rel(&self) -> usize {
        self.released_promoted.len()
    }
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
            self.apply_pq_injections(base, promoted.as_ref(), &lambdas);
            let pre_norm_f0 = self.eval_scalc_and_base_f0(base, promoted.as_mut());

            if options.enable_local_qlim && !qlim_active && pre_norm_f0 < options.qlim_activation_tol
            {
                qlim_active = true;
            }
            if options.enable_local_qlim && qlim_active {
                self.classify_local_pvs(base, promoted.as_mut(), &mut pv_modes, options);
                if options.enable_adaptive_promotion && promotions_done < options.max_promotions {
                    let k_loc = pv_modes.iter().filter(|&&m| m != LocalPvMode::Pv).count();
                    let cur_base = promoted.as_ref().map_or(base, |p| &p.base);
                    let n_state = cur_base.npv + 2 * cur_base.npq;
                    if k_loc > options.promote_threshold(n_state) {
                        timings.assemble += t_asm.elapsed();
                        let t_prom = Instant::now();
                        let prev = promoted.take();
                        promoted = Some(self.promote_active_pvs(base, prev, &mut pv_modes));
                        promotions_done += 1;
                        timings.promote += t_prom.elapsed();
                        continue;
                    }
                }
            }

            let (norm_f0, norm_phi, norm_inactive_viol) = self.build_border_and_residuals(
                base,
                promoted.as_mut(),
                &pv_modes,
                &lambdas,
                &mut remote_modes,
                &mut border,
                options,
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

            if let Err(err) = self.solve_base_step(base, promoted.as_mut(), t_asm, &mut timings) {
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

            self.apply_damped_step(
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

    fn init_state(&mut self, base: &SharedQlimBaseline) {
        for i in 0..base.y_bus.ncols() {
            let vi = base.v_bus_init[i];
            let vm = vi.norm();
            let va = vi.arg();
            self.v[i] = vi;
            self.v_m[i] = vm;
            self.v_a[i] = va;
            self.v_norm[i] = Complex64::from_polar(1.0, va);
            self.inv_vmag[i] = 1.0 / vm;
            self.s_eff[i] = base.s_bus[i];
        }
    }

    fn apply_pq_injections(
        &mut self,
        base: &SharedQlimBaseline,
        promoted: Option<&PromotedState>,
        lambdas: &[f64],
    ) {
        let cur_base = promoted.map_or(base, |p| &p.base);
        for (g_idx, grp) in cur_base.remote_groups.iter().enumerate() {
            let lam = lambdas[g_idx];
            for m in &grp.members {
                self.s_eff[m.perm_bus].im = cur_base.s_bus[m.perm_bus].im + m.q_at(lam);
            }
        }
        if let Some(p) = promoted {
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

    fn eval_scalc_and_base_f0(
        &mut self,
        base: &SharedQlimBaseline,
        promoted: Option<&mut PromotedState>,
    ) -> f64 {
        let (cur_base, cur_f0) = match promoted {
            Some(p) => (&p.base, p.f0.as_mut_slice()),
            None => (base, self.f0.as_mut_slice()),
        };
        csc_matvec_and_scalc(
            cur_base.y_bus.col_offsets(),
            cur_base.y_bus.row_indices(),
            cur_base.y_bus.values(),
            &self.v,
            &mut self.ibus,
            &mut self.s_calc,
        );
        fill_f_from_scalc::<false>(
            &self.s_calc,
            &self.s_eff,
            cur_base.npq,
            cur_base.npq + cur_base.npv,
            cur_f0,
        )
    }

    fn classify_local_pvs(
        &mut self,
        base: &SharedQlimBaseline,
        promoted: Option<&mut PromotedState>,
        pv_modes: &mut [LocalPvMode],
        options: &QlimOptions,
    ) {
        let mut any_released_snap = false;
        {
            let cur_base = promoted.as_deref().map_or(base, |p| &p.base);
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
            let cur_base = promoted.as_deref().map_or(base, |p| &p.base);
            csc_matvec_and_scalc(
                cur_base.y_bus.col_offsets(),
                cur_base.y_bus.row_indices(),
                cur_base.y_bus.values(),
                &self.v,
                &mut self.ibus,
                &mut self.s_calc,
            );
        }

        if let Some(p) = promoted {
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

    fn promote_active_pvs(
        &mut self,
        base: &SharedQlimBaseline,
        prev: Option<PromotedState>,
        pv_modes: &mut Vec<LocalPvMode>,
    ) -> PromotedState {
        let cur_base = prev.as_ref().map_or(base, |p| &p.base);
        let promote_mask: Vec<bool> = pv_modes.iter().map(|&m| m != LocalPvMode::Pv).collect();
        let mut new_modes = Vec::new();
        let mut new_q_rel = Vec::new();
        for (local_idx, &m) in pv_modes.iter().enumerate() {
            if m != LocalPvMode::Pv {
                new_modes.push(m);
                let spec = &cur_base.local_pv[local_idx];
                new_q_rel.push(if m == LocalPvMode::QMax {
                    spec.q_max_pu
                } else {
                    spec.q_min_pu
                });
            }
        }
        let (p_base, new_specs, rel_from) = cur_base.with_promoted_local_pvs(&promote_mask);
        let mut rel_to = vec![0usize; rel_from.len()];
        for (new_p, &old_p) in rel_from.iter().enumerate() {
            rel_to[old_p] = new_p;
        }

        let (mut p_specs, mut p_modes, mut p_q_rel) = match prev {
            Some(mut p) => {
                for spec in &mut p.specs {
                    spec.perm_bus = rel_to[spec.perm_bus];
                }
                (p.specs, p.modes, p.q_rel)
            }
            None => (Vec::new(), Vec::new(), Vec::new()),
        };
        p_specs.extend(new_specs);
        p_modes.extend(new_modes);
        p_q_rel.extend(new_q_rel);

        let p_j_pattern = JacobianCache::build_from_permuted(
            p_base.y_bus.col_offsets(),
            p_base.y_bus.row_indices(),
            p_base.npv,
            p_base.npq,
        );
        let p_nnz = p_j_pattern.j_row_indices.len();
        let p_n_state = p_base.npv + 2 * p_base.npq;

        // Permute current iterate vectors into the promoted bus ordering.
        let (old_v, old_vm, old_va, old_vnorm, old_inv) = (
            self.v.clone(),
            self.v_m.clone(),
            self.v_a.clone(),
            self.v_norm.clone(),
            self.inv_vmag.clone(),
        );
        for (new_p, &old_p) in rel_from.iter().enumerate() {
            self.v[new_p] = old_v[old_p];
            self.v_m[new_p] = old_vm[old_p];
            self.v_a[new_p] = old_va[old_p];
            self.v_norm[new_p] = old_vnorm[old_p];
            self.inv_vmag[new_p] = old_inv[old_p];
            self.s_eff[new_p] = p_base.s_bus[new_p];
        }

        *pv_modes = vec![LocalPvMode::Pv; p_base.npv];
        self.promoted_solver.reset();
        PromotedState {
            base: p_base,
            j_pattern: p_j_pattern,
            j_values: vec![0.0; p_nnz],
            f0: vec![0.0; p_n_state],
            specs: p_specs,
            modes: p_modes,
            q_rel: p_q_rel,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_border_and_residuals(
        &mut self,
        base: &SharedQlimBaseline,
        mut promoted: Option<&mut PromotedState>,
        pv_modes: &[LocalPvMode],
        lambdas: &[f64],
        remote_modes: &mut [RemoteMode],
        border: &mut BorderState,
        options: &QlimOptions,
    ) -> (f64, f64, f64) {
        border.active_local_pv.clear();
        border.released_promoted.clear();
        border.perm_to_local_border.fill(usize::MAX);

        let cur_base = promoted.as_deref().map_or(base, |p| &p.base);
        for (local_idx, &mode) in pv_modes.iter().enumerate() {
            if mode != LocalPvMode::Pv {
                let b_idx = border.active_local_pv.len();
                border.perm_to_local_border[cur_base.local_pv[local_idx].perm_bus] = b_idx;
                border.active_local_pv.push(local_idx);
            }
        }
        if let Some(p) = promoted.as_deref() {
            for (p_idx, &mode) in p.modes.iter().enumerate() {
                if mode == LocalPvMode::Pv {
                    border.released_promoted.push(p_idx);
                }
            }
        }

        let k_local = border.k_local();
        let k_rel = border.k_rel();
        let k_total = k_local + k_rel + cur_base.remote_groups.len();
        border.phi.clear();
        border.phi.resize(k_total, 0.0);

        let norm_f0 = match promoted.as_deref_mut() {
            Some(p) => fill_f_from_scalc::<false>(
                &self.s_calc,
                &self.s_eff,
                p.base.npq,
                p.base.npq + p.base.npv,
                &mut p.f0,
            ),
            None => fill_f_from_scalc::<false>(
                &self.s_calc,
                &self.s_eff,
                base.npq,
                base.npq + base.npv,
                &mut self.f0,
            ),
        };

        let cur_base = promoted.as_deref().map_or(base, |p| &p.base);
        let mut norm_phi = 0.0_f64;
        for (b_idx, &local_idx) in border.active_local_pv.iter().enumerate() {
            let spec = &cur_base.local_pv[local_idx];
            let q_gen = self.s_calc[spec.perm_bus].im - spec.q_fixed_pu;
            let res = match pv_modes[local_idx] {
                LocalPvMode::QMax => q_gen - spec.q_max_pu,
                LocalPvMode::QMin => q_gen - spec.q_min_pu,
                LocalPvMode::Pv => 0.0,
            };
            border.phi[b_idx] = res;
            norm_phi = norm_phi.max(res.abs());
        }
        if let Some(p) = promoted.as_deref() {
            for (r_idx, &p_idx) in border.released_promoted.iter().enumerate() {
                let spec = &p.specs[p_idx];
                let dv = self.v_m[spec.perm_bus] - spec.v_set_pu;
                let res = options.gamma_scale * spec.b_scale * dv;
                border.phi[k_local + r_idx] = res;
                norm_phi = norm_phi.max(dv.abs()).max(res.abs());
            }
        }
        for (g_idx, grp) in cur_base.remote_groups.iter().enumerate() {
            let v_t = self.v_m[grp.target_perm_bus];
            let gamma = options.gamma_scale * grp.b_scale;
            let (mode, res) = classify_remote_group(lambdas[g_idx], v_t, grp, gamma);
            remote_modes[g_idx] = mode;
            border.phi[k_local + k_rel + g_idx] = res;
            let err = match mode {
                RemoteMode::Regulating => (v_t - grp.v_set_pu).abs().max(res.abs()),
                RemoteMode::AtMin | RemoteMode::AtMax => res.abs(),
            };
            norm_phi = norm_phi.max(err);
        }

        // Guard against any inactive/released PV bus violating its reactive capability.
        let mut norm_inactive = 0.0_f64;
        if options.enable_local_qlim {
            let check_specs = |specs: &[LocalPvSpec], modes: &[LocalPvMode]| -> f64 {
                let mut worst = 0.0_f64;
                for (idx, spec) in specs.iter().enumerate() {
                    if modes[idx] == LocalPvMode::Pv {
                        let q_gen = self.s_calc[spec.perm_bus].im - spec.q_fixed_pu;
                        worst = worst
                            .max(q_gen - spec.q_max_pu)
                            .max(spec.q_min_pu - q_gen);
                    }
                }
                worst
            };
            norm_inactive = norm_inactive.max(check_specs(&cur_base.local_pv, pv_modes));
            if let Some(p) = promoted.as_deref() {
                norm_inactive = norm_inactive.max(check_specs(&p.specs, &p.modes));
            }
        }

        (norm_f0, norm_phi, norm_inactive)
    }

    fn solve_base_step(
        &mut self,
        base: &SharedQlimBaseline,
        promoted: Option<&mut PromotedState>,
        t_asm: Instant,
        timings: &mut QlimTimings,
    ) -> Result<(), &'static str> {
        let step = match promoted {
            Some(p) => ActiveStep {
                base: &p.base,
                j_pattern: &p.j_pattern,
                j_values: &mut p.j_values,
                f0: &mut p.f0,
                solver: &mut self.promoted_solver,
            },
            None => ActiveStep {
                base,
                j_pattern: &self.j_pattern,
                j_values: &mut self.j_values,
                f0: &mut self.f0,
                solver: &mut self.solver,
            },
        };
        let n_state = step.n_state();
        fill_jacobian_v4::<false>(
            &step.base.y_bus,
            &self.v,
            &self.v_norm,
            &self.s_calc,
            &step.j_pattern.j_col_ptrs,
            &step.j_pattern.pq_ends,
            &step.j_pattern.active_ends,
            &step.j_pattern.diag_ptrs,
            step.npv(),
            step.npq(),
            step.j_values,
        );
        for x in step.f0.iter_mut() {
            *x = -*x;
        }
        timings.assemble += t_asm.elapsed();

        let t_fac = Instant::now();
        let ap_ptr = step.j_pattern.j_col_ptrs.as_ptr() as *mut usize;
        let ai_ptr = step.j_pattern.j_row_indices.as_ptr() as *mut usize;
        let ap = unsafe { std::slice::from_raw_parts_mut(ap_ptr, step.j_pattern.j_col_ptrs.len()) };
        let ai =
            unsafe { std::slice::from_raw_parts_mut(ai_ptr, step.j_pattern.j_row_indices.len()) };
        let res = step.solver.solve(ap, ai, step.j_values, step.f0, n_state);
        timings.factor += t_fac.elapsed();
        res
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_schur_border(
        &mut self,
        base: &SharedQlimBaseline,
        promoted: Option<&mut PromotedState>,
        border: &BorderState,
        lambdas: &[f64],
        remote_modes: &[RemoteMode],
        remote_conflicting: &mut [bool],
        options: &QlimOptions,
        extra_resolves: &mut usize,
        timings: &mut QlimTimings,
    ) -> Result<Vec<f64>, String> {
        let (cur_base, cur_pat, cur_f0, active_solver, prom_specs) = match promoted {
            Some(p) => (
                &p.base,
                &p.j_pattern,
                p.f0.as_mut_slice(),
                &mut self.promoted_solver,
                Some(p.specs.as_slice()),
            ),
            None => (
                base,
                &self.j_pattern,
                self.f0.as_mut_slice(),
                &mut self.solver,
                None,
            ),
        };
        let npq = cur_base.npq;
        let n_active = cur_base.npq + cur_base.npv;
        let n_state = cur_base.npv + 2 * cur_base.npq;
        let k_local = border.k_local();
        let k_rel = border.k_rel();
        let k_total = border.phi.len();

        // 8a. Assemble sparse W^T rows and dense C block first (needed in both paths).
        let t_w = Instant::now();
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
                        } else if border.perm_to_local_border[target_perm] != usize::MAX {
                            c_mat[(i, border.perm_to_local_border[target_perm])] = gamma;
                        }
                    }
                    RemoteMode::AtMin | RemoteMode::AtMax => c_mat[(i, i)] = 1.0,
                }
            }
        }
        timings.assemble += t_w.elapsed();

        // 8b. Fast Path: Zero-Copy Wavefront Masked Fused Dual-Sparse Schur (0 promotion!).
        if options.use_fused_schur && options.use_multi_rhs && n_state >= 300 && k_total >= 4 {
            let t_u = Instant::now();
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
                    let g_perm =
                        prom_specs.unwrap()[border.released_promoted[j - k_local]].perm_bus;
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
            timings.assemble += t_u.elapsed();

            let t_res = Instant::now();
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
                active_solver.backsolve_schur_fused(n_state, du.as_slice(), cur_f0);
                timings.schur += t_sch.elapsed();
                return Ok(du.iter().copied().collect());
            }
        }

        // 8c. Fallback Path (small grids / k <= 3 / backends without factor extraction):
        // Assemble non-zero U columns into column-major `z_buf` and run multi-RHS.
        let t_u = Instant::now();
        let needed = n_state * k_total;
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
        timings.assemble += t_u.elapsed();

        if n_nz_cols > 0 {
            let t_res = Instant::now();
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

        // 8d. Form S = C - W^T Z, solve S * delta_u = -Phi - W^T delta_0, and recover delta_0.
        let t_sch = Instant::now();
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

    fn apply_damped_step(
        &mut self,
        base: &SharedQlimBaseline,
        promoted: Option<&mut PromotedState>,
        border: &BorderState,
        delta_u: &[f64],
        lambdas: &mut [f64],
    ) {
        let (npq, n_active) = match promoted.as_deref() {
            Some(p) => (p.base.npq, p.base.npq + p.base.npv),
            None => (base.npq, base.npq + base.npv),
        };
        let k_local = border.k_local();
        let k_rel = border.k_rel();

        // Positivity guard (`|V| > 0.1` p.u.).
        let mut step_alpha = 1.0_f64;
        {
            let (cur_base, cur_f0) = match promoted.as_deref() {
                Some(p) => (&p.base, p.f0.as_slice()),
                None => (base, self.f0.as_slice()),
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
            for (b_idx, &local_idx) in border.active_local_pv.iter().enumerate() {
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

        let cur_f0 = match promoted.as_deref() {
            Some(p) => p.f0.as_slice(),
            None => self.f0.as_slice(),
        };
        for (va, &dva) in self.v_a[..n_active].iter_mut().zip(&cur_f0[..n_active]) {
            *va += step_alpha * dva;
        }
        for (vm, &dvm) in self.v_m[..npq]
            .iter_mut()
            .zip(&cur_f0[n_active..n_active + npq])
        {
            *vm += step_alpha * dvm;
        }
        {
            let cur_base = promoted.as_deref().map_or(base, |p| &p.base);
            for (b_idx, &local_idx) in border.active_local_pv.iter().enumerate() {
                let g_perm = cur_base.local_pv[local_idx].perm_bus;
                self.v_m[g_perm] += step_alpha * delta_u[b_idx];
            }
            for (g_idx, grp) in cur_base.remote_groups.iter().enumerate() {
                let next_lam = lambdas[g_idx] + step_alpha * delta_u[k_local + k_rel + g_idx];
                lambdas[g_idx] = next_lam.clamp(grp.lambda_min, grp.lambda_max);
            }
        }
        if let Some(p) = promoted {
            for (r_idx, &p_idx) in border.released_promoted.iter().enumerate() {
                p.q_rel[p_idx] += step_alpha * delta_u[k_local + r_idx];
            }
        }

        for i in 0..n_active {
            let vm = self.v_m[i];
            let unit = Complex64::from_polar(1.0, self.v_a[i]);
            self.v_norm[i] = unit;
            self.v[i] = vm * unit;
            self.inv_vmag[i] = 1.0 / vm;
        }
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
