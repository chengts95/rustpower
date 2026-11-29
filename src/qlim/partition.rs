//! Sparse host partition, adaptive promotion, and scaled physics evaluation
//! shared by both single-point QLim/RVC power flow and continuation power flow.
//!
//! Manages the active sparse partition (either the invariant reduced base `J0`
//! or a one-shot privately promoted PQ partition `PromotedState`), keeping bus
//! coordinate permutations, reactive injection updates, Box-MCP classification,
//! and host Jacobian assembly in one reusable layer.

use std::time::Instant;

use num_complex::Complex64;

use crate::basic::{
    jacobian_cache::JacobianCache,
    new_dsdvbus4::fill_jacobian_v4,
    newtonpf::{csc_matvec_and_scalc, fill_f_from_scalc},
    solver::Solve,
};

use super::{
    border::QlimWorkspace,
    kernels::{LocalPvMode, RemoteMode, classify_local_pv, classify_remote_group},
    model::{LocalPvSpec, QlimTimings, SharedQlimBaseline},
};

/// Privately promoted sparse partition absorbing persistently Q-limited PV buses
/// into the PQ block while leaving the base symbolic cache untouched.
pub(crate) struct PromotedState {
    pub(crate) base: SharedQlimBaseline,
    pub(crate) j_pattern: JacobianCache,
    pub(crate) j_values: Vec<f64>,
    pub(crate) f0: Vec<f64>,
    pub(crate) specs: Vec<LocalPvSpec>,
    pub(crate) modes: Vec<LocalPvMode>,
    pub(crate) q_rel: Vec<f64>,
    /// Mapping `cur_perm -> base_perm` for `0..n_bus`, enabling O(n) canonical coordinate conversion.
    pub(crate) cur_to_base_perm: Vec<usize>,
    /// Loading-direction vector `b_dir` in the promoted `[P(0..n_active); Q(0..npq)]` order.
    pub(crate) b_dir: Vec<f64>,
}

/// Active partition dimensions and mutable linear-system buffers (base or promoted).
pub(crate) struct ActiveStep<'a, S: Solve> {
    pub(crate) base: &'a SharedQlimBaseline,
    pub(crate) j_pattern: &'a JacobianCache,
    pub(crate) j_values: &'a mut [f64],
    pub(crate) f0: &'a mut [f64],
    pub(crate) solver: &'a mut S,
}

impl<S: Solve> ActiveStep<'_, S> {
    #[inline]
    pub(crate) fn npq(&self) -> usize {
        self.base.npq
    }
    #[inline]
    pub(crate) fn npv(&self) -> usize {
        self.base.npv
    }
    #[inline]
    pub(crate) fn n_state(&self) -> usize {
        self.base.npv + 2 * self.base.npq
    }
}

/// Per-iteration active border index lists, residuals, and explicit loading derivatives.
pub(crate) struct BorderState {
    pub(crate) active_local_pv: Vec<usize>,
    pub(crate) released_promoted: Vec<usize>,
    pub(crate) perm_to_local_border: Vec<usize>,
    pub(crate) phi: Vec<f64>,
    pub(crate) c_alpha: Vec<f64>,
}

impl BorderState {
    pub(crate) fn new(n_bus: usize) -> Self {
        Self {
            active_local_pv: Vec::new(),
            released_promoted: Vec::new(),
            perm_to_local_border: vec![usize::MAX; n_bus],
            phi: Vec::new(),
            c_alpha: Vec::new(),
        }
    }

    #[inline]
    pub(crate) fn k_local(&self) -> usize {
        self.active_local_pv.len()
    }

    #[inline]
    pub(crate) fn k_rel(&self) -> usize {
        self.released_promoted.len()
    }
}

/// Build the loading-direction vector `b_dir` (`[P(0..n_active); Q(0..npq)]`) for any partition.
pub(crate) fn build_loading_dir(base: &SharedQlimBaseline) -> Vec<f64> {
    let n_active = base.npq + base.npv;
    let n_state = base.npv + 2 * base.npq;
    let mut b_dir = vec![0.0; n_state];
    for i in 0..n_active {
        b_dir[i] = base.s_bus[i].re;
    }
    for i in 0..base.npq {
        b_dir[n_active + i] = base.s_bus[i].im;
    }
    b_dir
}

impl<S: Solve> QlimWorkspace<S> {
    pub(crate) fn init_state(&mut self, base: &SharedQlimBaseline) {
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

    pub(crate) fn refresh_v(&mut self, count: usize) {
        for i in 0..count {
            let vm = self.v_m[i];
            let unit = Complex64::from_polar(1.0, self.v_a[i]);
            self.v_norm[i] = unit;
            self.v[i] = vm * unit;
            self.inv_vmag[i] = 1.0 / vm;
        }
    }

    /// Populate `s_eff` for a given loading multiplier `loading` (`1.0` for single-point PF),
    /// RVC participation factors `lambdas`, and any promoted PV reactive injections.
    pub(crate) fn apply_pq_injections_scaled(
        &mut self,
        base: &SharedQlimBaseline,
        promoted: Option<&PromotedState>,
        loading: f64,
        lambdas: &[f64],
    ) {
        let cur_base = promoted.map_or(base, |p| &p.base);
        let n_bus = cur_base.y_bus.ncols();
        if (loading - 1.0).abs() == 0.0 {
            for i in 0..n_bus {
                self.s_eff[i] = cur_base.s_bus[i];
            }
        } else {
            for i in 0..n_bus {
                self.s_eff[i] = cur_base.s_bus[i] * loading;
            }
        }
        for (g_idx, grp) in cur_base.remote_groups.iter().enumerate() {
            let lam = lambdas[g_idx];
            for m in &grp.members {
                self.s_eff[m.perm_bus].im =
                    cur_base.s_bus[m.perm_bus].im * loading + m.q_at(lam);
            }
        }
        if let Some(p) = promoted {
            for (p_idx, spec) in p.specs.iter().enumerate() {
                let q_inj = match p.modes[p_idx] {
                    LocalPvMode::QMax => spec.q_max_pu,
                    LocalPvMode::QMin => spec.q_min_pu,
                    LocalPvMode::Pv => p.q_rel[p_idx],
                };
                self.s_eff[spec.perm_bus].im = spec.q_fixed_pu * loading + q_inj;
            }
        }
    }

    pub(crate) fn eval_scalc_and_base_f0(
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

    /// Classify all unpromoted and promoted local PV buses at scaled fixed injection `loading * q_fixed_pu`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn classify_local_pvs_scaled(
        &mut self,
        base: &SharedQlimBaseline,
        promoted: Option<&mut PromotedState>,
        loading: f64,
        pv_modes: &mut [LocalPvMode],
        gamma_scale: f64,
        allow_pv_release: bool,
    ) {
        let mut any_released_snap = false;
        {
            let cur_base = promoted.as_deref().map_or(base, |p| &p.base);
            for (local_idx, spec) in cur_base.local_pv.iter().enumerate() {
                let q_gen = self.s_calc[spec.perm_bus].im - loading * spec.q_fixed_pu;
                let gamma = gamma_scale * spec.b_scale;
                let new_mode = classify_local_pv(
                    q_gen,
                    self.v_m[spec.perm_bus],
                    spec,
                    gamma,
                    pv_modes[local_idx],
                    allow_pv_release,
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
                    self.s_calc[spec.perm_bus].im - loading * spec.q_fixed_pu
                };
                let gamma = gamma_scale * spec.b_scale;
                let new_mode = classify_local_pv(
                    q_check,
                    self.v_m[spec.perm_bus],
                    spec,
                    gamma,
                    prev,
                    allow_pv_release,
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
                    self.s_eff[spec.perm_bus].im = loading * spec.q_fixed_pu + q_inj;
                }
                p.modes[p_idx] = new_mode;
            }
        }
    }

    /// Promote all currently active (Q-limited) unpromoted local PV buses into `PromotedState`.
    pub(crate) fn promote_active_pvs_scaled(
        &mut self,
        base: &SharedQlimBaseline,
        prev: Option<PromotedState>,
        pv_modes: &mut Vec<LocalPvMode>,
        loading: f64,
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
            self.s_eff[new_p] = p_base.s_bus[new_p] * loading;
        }

        let cur_to_base_perm: Vec<usize> = p_base
            .from_perm
            .iter()
            .map(|&orig| base.to_perm[orig])
            .collect();
        let b_dir = build_loading_dir(&p_base);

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
            cur_to_base_perm,
            b_dir,
        }
    }

    /// Build active border lists (`active_local_pv`, `released_promoted`), residuals `(norm_f0, norm_phi, norm_inactive)`,
    /// and explicit loading derivatives `border.c_alpha`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build_border_and_residuals_scaled(
        &mut self,
        base: &SharedQlimBaseline,
        mut promoted: Option<&mut PromotedState>,
        loading: f64,
        pv_modes: &[LocalPvMode],
        lambdas: &[f64],
        remote_modes: &mut [RemoteMode],
        border: &mut BorderState,
        enable_local_qlim: bool,
        gamma_scale: f64,
    ) -> (f64, f64, f64) {
        border.active_local_pv.clear();
        border.released_promoted.clear();
        border.perm_to_local_border.fill(usize::MAX);

        let cur_base = promoted.as_deref().map_or(base, |p| &p.base);
        if enable_local_qlim {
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
        }

        let k_local = border.k_local();
        let k_rel = border.k_rel();
        let k_total = k_local + k_rel + cur_base.remote_groups.len();
        border.phi.clear();
        border.phi.resize(k_total, 0.0);
        border.c_alpha.clear();
        border.c_alpha.resize(k_total, 0.0);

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
            let q_gen = self.s_calc[spec.perm_bus].im - loading * spec.q_fixed_pu;
            let res = match pv_modes[local_idx] {
                LocalPvMode::QMax => q_gen - spec.q_max_pu,
                LocalPvMode::QMin => q_gen - spec.q_min_pu,
                LocalPvMode::Pv => 0.0,
            };
            border.phi[b_idx] = res;
            border.c_alpha[b_idx] = -spec.q_fixed_pu;
            norm_phi = norm_phi.max(res.abs());
        }
        if let Some(p) = promoted.as_deref() {
            for (r_idx, &p_idx) in border.released_promoted.iter().enumerate() {
                let spec = &p.specs[p_idx];
                let dv = self.v_m[spec.perm_bus] - spec.v_set_pu;
                let res = gamma_scale * spec.b_scale * dv;
                border.phi[k_local + r_idx] = res;
                border.c_alpha[k_local + r_idx] = 0.0;
                norm_phi = norm_phi.max(dv.abs()).max(res.abs());
            }
        }
        for (g_idx, grp) in cur_base.remote_groups.iter().enumerate() {
            let v_t = self.v_m[grp.target_perm_bus];
            let gamma = gamma_scale * grp.b_scale;
            let (mode, res) = classify_remote_group(lambdas[g_idx], v_t, grp, gamma);
            remote_modes[g_idx] = mode;
            border.phi[k_local + k_rel + g_idx] = res;
            border.c_alpha[k_local + k_rel + g_idx] = 0.0;
            let err = match mode {
                RemoteMode::Regulating => (v_t - grp.v_set_pu).abs().max(res.abs()),
                RemoteMode::AtMin | RemoteMode::AtMax => res.abs(),
            };
            norm_phi = norm_phi.max(err);
        }

        // Guard against any inactive/released PV bus violating its reactive capability.
        let mut norm_inactive = 0.0_f64;
        if enable_local_qlim {
            let check_specs = |specs: &[LocalPvSpec], modes: &[LocalPvMode]| -> f64 {
                let mut worst = 0.0_f64;
                for (idx, spec) in specs.iter().enumerate() {
                    if modes[idx] == LocalPvMode::Pv {
                        let q_gen = self.s_calc[spec.perm_bus].im - loading * spec.q_fixed_pu;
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

    /// Assemble and factor the active host Jacobian (`J0` or promoted `J0`), solving
    /// either `-cur_f0` in-place (when `rhs_override` is `None`) or `rhs_override` in-place.
    pub(crate) fn factor_and_solve_host(
        &mut self,
        base: &SharedQlimBaseline,
        promoted: Option<&mut PromotedState>,
        rhs_override: Option<&mut [f64]>,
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
        let rhs: &mut [f64] = match rhs_override {
            Some(r) => r,
            None => {
                for x in step.f0.iter_mut() {
                    *x = -*x;
                }
                step.f0
            }
        };
        timings.assemble += t_asm.elapsed();

        let t_fac = Instant::now();
        let ap_ptr = step.j_pattern.j_col_ptrs.as_ptr() as *mut usize;
        let ai_ptr = step.j_pattern.j_row_indices.as_ptr() as *mut usize;
        let ap = unsafe { std::slice::from_raw_parts_mut(ap_ptr, step.j_pattern.j_col_ptrs.len()) };
        let ai =
            unsafe { std::slice::from_raw_parts_mut(ai_ptr, step.j_pattern.j_row_indices.len()) };
        let res = step.solver.solve(ap, ai, step.j_values, rhs, n_state);
        timings.factor += t_fac.elapsed();
        res
    }

    /// Apply a positivity-guarded damped Newton update across base/promoted host states,
    /// active local PV border voltages, RVC lambdas, and released promoted reactive injections.
    /// Returns the applied damping factor `step_alpha`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn apply_damped_step_scaled(
        &mut self,
        base: &SharedQlimBaseline,
        promoted: Option<&mut PromotedState>,
        border: &BorderState,
        delta_u: &[f64],
        lambdas: &mut [f64],
    ) -> f64 {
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

        self.refresh_v(n_active);
        step_alpha
    }
}
