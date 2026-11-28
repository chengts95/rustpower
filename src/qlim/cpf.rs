//! Unified `(k + 1) x (k + 1)` Partial Dynamic Jacobian Kron-Reduced Continuation
//! Power Flow (CPF) with bidirectional local Q-limits and coordinated multi-generator
//! remote voltage control (RVC).
//!
//! Extends the fixed-pattern `J0` bordered Box-MCP solver by appending one loading
//! column `-b_dir` and one pseudo-arclength hyperplane row `[t_x0^T, t_u^T, t_alpha]`
//! directly into the small dense Schur complement `S_cpf in R^{(k+1) x (k+1)}`:
//!
//! ```text
//!   [ J0    U    -b_dir ] [ delta_0     ]     [ F0    ]
//!   [ W^T   C    c_alp  ] [ delta_u     ] = - [ Phi   ]
//!   [ t_x0^T t_u^T t_a  ] [ delta_alpha ]     [ g_arc ]
//! ```
//!
//! - When `enable_local_qlim = false` and no RVC groups are configured (`k = 0`),
//!   this reduces algebraically to classic perpendicular-intersection CPF.
//! - When `k > 0`, `J0` stays strictly nonsingular through both smooth saddle-node
//!   bifurcations (SNBs) and sharp limit-induced bifurcations (LIBs), while the
//!   bifurcation singularity concentrates strictly inside `S = C - W^T J0^{-1} U`.

use std::time::Instant;

use nalgebra::{DMatrix, DVector};
use num_complex::Complex64;

use crate::basic::{
    new_dsdvbus4::fill_jacobian_v4,
    newtonpf::{csc_matvec_and_scalc, fill_f_from_scalc},
    solver::Solve,
};
use crate::cpf::{CpfNose, CpfOptions, CpfPoint, CpfReport, CpfStats, CpfTermination};

use super::{
    border::QlimWorkspace,
    kernels::{
        LocalPvMode, RemoteMode, classify_local_pv, classify_remote_group, fill_local_pv_u_col,
        fill_local_pv_w_and_c_row, fill_remote_u_col, solve_dense_schur,
    },
    model::{QlimOptions, RemoteGroupStatus, SharedQlimBaseline},
};

/// Classification of the bifurcation detected at the maximum-loading nose point.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum BifurcationType {
    /// No nose point was passed before termination.
    #[default]
    None,
    /// Smooth saddle-node bifurcation (`t_lambda` crossed zero with unchanged active set).
    SaddleNode,
    /// Sharp limit-induced bifurcation triggered when generator bus(es) hit reactive limits.
    LimitInduced { trigger_buses: Vec<usize> },
}

/// Configuration for unified Box-MCP Continuation Power Flow with Q-limits and RVC.
#[derive(Clone, Copy, Debug)]
pub struct CpfQlimOptions {
    /// Underlying predictor-corrector settings (step bounds, tolerance, max points).
    pub cpf: CpfOptions,
    /// Enforce local PV generator reactive-power limits (`Qmin <= Q <= Qmax`).
    pub enable_local_qlim: bool,
    /// Allow clamped PV buses to release back to PV mode (exact bidirectional Box-MCP).
    pub allow_pv_release: bool,
    /// Multiplier on natural susceptance scaling `gamma_g = gamma_scale * max(1, |B_gg|)`.
    pub gamma_scale: f64,
    /// Use cache-aware strip-blocked multi-RHS triangular solves for `J0 * Z = U`.
    pub use_multi_rhs: bool,
    /// Initial loading multiplier `lambda_0` at which continuation starts (default `1.0`).
    /// Setting `< 1.0` (e.g. `0.5`) allows tracing stressed cases whose LIB occurs below `1.0`.
    pub base_lambda: f64,
    /// Number of additional points to trace along the lower branch after passing the nose.
    /// Set `0` to stop immediately after nose passage (matching classic `CpfSolver`).
    pub trace_lower_branch_points: usize,
    /// If `true`, compute and record `sigma_min(J0)` and `sigma_min(S)` at every accepted point
    /// (for spectral SNB/LIB diagnostics; defaults to `false` for zero runtime overhead).
    pub track_spectral: bool,
}

impl Default for CpfQlimOptions {
    fn default() -> Self {
        Self {
            cpf: CpfOptions::default(),
            enable_local_qlim: true,
            allow_pv_release: true,
            gamma_scale: 1.0,
            use_multi_rhs: true,
            base_lambda: 1.0,
            trace_lower_branch_points: 0,
            track_spectral: false,
        }
    }
}

impl CpfQlimOptions {
    pub fn validate(&self) -> Result<(), String> {
        self.cpf.validate()?;
        if !self.gamma_scale.is_finite() || self.gamma_scale <= 0.0 {
            return Err("CpfQlimOptions.gamma_scale must be finite and positive".into());
        }
        if !self.base_lambda.is_finite() || self.base_lambda <= 0.0 {
            return Err("CpfQlimOptions.base_lambda must be finite and positive".into());
        }
        Ok(())
    }
}

/// One accepted operating point along the Q-limited / RVC-regulated PV curve.
#[derive(Clone, Debug)]
pub struct CpfQlimPoint {
    pub lambda: f64,
    /// Converged bus voltages in **original** (physical) bus ordering.
    pub voltage: DVector<Complex64>,
    pub corrector_iterations: usize,
    pub clamped_qmax: usize,
    pub clamped_qmin: usize,
    /// Active Schur border dimension `k = k_loc + k_rvc`.
    pub active_border_k: usize,
    /// Loading component `t_lambda` of the unit manifold tangent at this point.
    pub t_lambda: f64,
    /// Smallest singular value of the invariant bulk Jacobian `J0` (when `track_spectral`).
    pub sigma_min_j0: Option<f64>,
    /// Smallest singular value of the `k x k` Schur port matrix `S` (when `track_spectral && k > 0`).
    pub sigma_min_s: Option<f64>,
    /// Actual remote-bus voltage magnitudes for configured RVC groups.
    pub rvc_v_actual: Vec<f64>,
    /// Control status of each configured RVC group.
    pub rvc_status: Vec<RemoteGroupStatus>,
}

/// Full report returned by unified Box-MCP CPF (`PreparedQlim::run_cpf`).
#[derive(Clone, Debug)]
pub struct CpfQlimReport {
    pub points: Vec<CpfQlimPoint>,
    pub nose: Option<CpfNose>,
    pub bifurcation: BifurcationType,
    pub termination: CpfTermination,
    pub stats: CpfStats,
}

impl Default for CpfQlimReport {
    fn default() -> Self {
        Self {
            points: Vec::new(),
            nose: None,
            bifurcation: BifurcationType::None,
            termination: CpfTermination::MaxPointsReached,
            stats: CpfStats::default(),
        }
    }
}

impl CpfQlimReport {
    pub fn passed_nose(&self) -> bool {
        self.nose.is_some()
    }

    pub fn lambda_max(&self) -> f64 {
        self.points
            .iter()
            .map(|p| p.lambda)
            .fold(f64::NEG_INFINITY, f64::max)
    }

    pub fn stop_reason(&self) -> &'static str {
        self.termination.as_str()
    }

    /// Project down to the standard [`CpfReport`] type for drop-in compatibility.
    pub fn to_cpf_report(&self) -> CpfReport {
        CpfReport {
            points: self
                .points
                .iter()
                .map(|p| CpfPoint {
                    lambda: p.lambda,
                    voltage: p.voltage.clone(),
                    corrector_iterations: p.corrector_iterations,
                })
                .collect(),
            nose: self.nose.clone(),
            termination: self.termination,
            stats: self.stats,
        }
    }
}

/// Canonical fixed-dimension continuation coordinates / unit tangent across active-set switches.
#[derive(Clone)]
struct CanonicalState {
    x0: Vec<f64>,        // [theta(0..n_active); |V|(0..npq)]
    v_pv: Vec<f64>,      // |V_g| for all local PV buses (0..npv)
    rvc_lam: Vec<f64>,   // lambda_m for all RVC groups
    loading: f64,        // loading factor alpha
}

impl CanonicalState {
    fn dot(&self, other: &Self) -> f64 {
        let mut s = self.loading * other.loading;
        for (a, b) in self.x0.iter().zip(&other.x0) {
            s += a * b;
        }
        for (a, b) in self.v_pv.iter().zip(&other.v_pv) {
            s += a * b;
        }
        for (a, b) in self.rvc_lam.iter().zip(&other.rvc_lam) {
            s += a * b;
        }
        s
    }

    fn norm(&self) -> f64 {
        self.dot(self).sqrt()
    }

    fn scale(&mut self, factor: f64) {
        for v in &mut self.x0 {
            *v *= factor;
        }
        for v in &mut self.v_pv {
            *v *= factor;
        }
        for v in &mut self.rvc_lam {
            *v *= factor;
        }
        self.loading *= factor;
    }

    fn plane_residual(&self, pred: &Self, tangent: &Self) -> f64 {
        let mut r = tangent.loading * (self.loading - pred.loading);
        for ((&c, &p), &t) in self.x0.iter().zip(&pred.x0).zip(&tangent.x0) {
            r += t * (c - p);
        }
        for ((&c, &p), &t) in self.v_pv.iter().zip(&pred.v_pv).zip(&tangent.v_pv) {
            r += t * (c - p);
        }
        for ((&c, &p), &t) in self.rvc_lam.iter().zip(&pred.rvc_lam).zip(&tangent.rvc_lam) {
            r += t * (c - p);
        }
        r
    }
}

/// Snapshot of solver state for rollback on step rejection.
#[derive(Clone)]
struct CpfSnapshot {
    v_a: Vec<f64>,
    v_m: Vec<f64>,
    pv_modes: Vec<LocalPvMode>,
    rvc_lam: Vec<f64>,
    rvc_modes: Vec<RemoteMode>,
    loading: f64,
}

/// Border system assembled at one CPF Newton iteration or tangent evaluation.
struct AssembledCpfBorder {
    active_local_pv: Vec<usize>,
    phi: Vec<f64>,
    schur_s: DMatrix<f64>,
    s_col_alpha: Vec<f64>,
    /// Column slot inside `self.z_buf` for each active port `0..k_total`, plus `z_b_slot`.
    col_slot: Vec<Option<usize>>,
    z_b_slot: usize,
}

impl<S: Solve> QlimWorkspace<S> {
    /// Trace a Q-limited and/or RVC-regulated PV curve via the unified `(k+1) x (k+1)`
    /// Partial Dynamic Jacobian Kron reduction.
    pub fn solve_cpf(
        &mut self,
        base: &SharedQlimBaseline,
        opts: &CpfQlimOptions,
    ) -> Result<CpfQlimReport, String> {
        opts.validate()?;
        let started = Instant::now();
        let n_bus = base.y_bus.ncols();
        let n_active = base.npq + base.npv;
        let n_state = base.npv + 2 * base.npq;
        let k_rvc = base.remote_groups.len();
        let qlim_strip_opts = QlimOptions {
            use_multi_rhs: opts.use_multi_rhs,
            ..Default::default()
        };

        // Constant loading-direction vector b_dir in [P(0..n_active); Q(0..npq)].
        let mut b_dir = vec![0.0; n_state];
        for (dst, s) in b_dir[..n_active].iter_mut().zip(base.s_bus.iter()) {
            *dst = s.re;
        }
        for (dst, s) in b_dir[n_active..].iter_mut().zip(base.s_bus.iter()) {
            *dst = s.im;
        }

        // Initialize voltages at flat/spec start and solve the base point `alpha = base_lambda`.
        self.cpf_init_voltages(base);
        let mut pv_modes = vec![LocalPvMode::Pv; base.local_pv.len()];
        let mut rvc_lam = vec![0.0; k_rvc];
        let mut rvc_modes = vec![RemoteMode::Regulating; k_rvc];
        let mut loading = opts.base_lambda;
        let mut factorizations = 0usize;
        let mut resolves = 0usize;

        let base_iters = self.cpf_solve_fixed_loading(
            base,
            &b_dir,
            loading,
            &mut pv_modes,
            &mut rvc_lam,
            &mut rvc_modes,
            opts,
            &qlim_strip_opts,
            &mut factorizations,
            &mut resolves,
        )?;

        let mut tangent_prev: Option<CanonicalState> = None;
        let (mut tangent, sig_j0, sig_s) = self.cpf_compute_tangent(
            base,
            &b_dir,
            loading,
            &pv_modes,
            &rvc_lam,
            &rvc_modes,
            tangent_prev.as_ref(),
            opts,
            &qlim_strip_opts,
            &mut factorizations,
            &mut resolves,
        )?;
        let t_lambda0 = tangent.loading.abs().max(1e-12);

        let mut points = vec![self.cpf_make_point(
            base,
            loading,
            base_iters,
            &pv_modes,
            &rvc_modes,
            tangent.loading,
            sig_j0,
            sig_s,
        )];
        let mut prev_pv_modes = pv_modes.clone();
        let mut sigma = opts.cpf.step0;
        let mut termination = CpfTermination::MaxPointsReached;
        let mut bifurcation = BifurcationType::None;
        let mut nose: Option<CpfNose> = None;
        let mut nose_point_idx: Option<usize> = None;
        let mut lower_points_remaining = opts.trace_lower_branch_points;

        loop {
            if points.len() >= opts.cpf.max_points {
                break;
            }
            let snap = CpfSnapshot {
                v_a: self.v_a.clone(),
                v_m: self.v_m.clone(),
                pv_modes: pv_modes.clone(),
                rvc_lam: rvc_lam.clone(),
                rvc_modes: rvc_modes.clone(),
                loading,
            };

            let cur_state = self.cpf_capture_canonical(base, &rvc_lam, loading);
            let sigma_eff = sigma * (tangent.loading.abs() / t_lambda0).clamp(0.08, 1.0);
            let pred = CanonicalState {
                x0: cur_state
                    .x0
                    .iter()
                    .zip(&tangent.x0)
                    .map(|(&c, &t)| c + sigma_eff * t)
                    .collect(),
                v_pv: cur_state
                    .v_pv
                    .iter()
                    .zip(&tangent.v_pv)
                    .map(|(&c, &t)| (c + sigma_eff * t).max(0.15))
                    .collect(),
                rvc_lam: cur_state
                    .rvc_lam
                    .iter()
                    .zip(&tangent.rvc_lam)
                    .enumerate()
                    .map(|(g, (&c, &t))| {
                        let grp = &base.remote_groups[g];
                        (c + sigma_eff * t).clamp(grp.lambda_min, grp.lambda_max)
                    })
                    .collect(),
                loading: cur_state.loading + sigma_eff * tangent.loading,
            };

            // Apply predictor into solver state.
            self.v_a[..n_active].copy_from_slice(&pred.x0[..n_active]);
            self.v_m[..base.npq].copy_from_slice(&pred.x0[n_active..]);
            for (idx, spec) in base.local_pv.iter().enumerate() {
                if pv_modes[idx] != LocalPvMode::Pv {
                    self.v_m[spec.perm_bus] = pred.v_pv[idx];
                } else {
                    self.v_m[spec.perm_bus] = spec.v_set_pu;
                }
            }
            self.cpf_refresh_v(n_bus);
            rvc_lam.copy_from_slice(&pred.rvc_lam);
            let mut loading_corr = pred.loading;

            match self.cpf_corrector(
                base,
                &b_dir,
                &pred,
                &tangent,
                &mut loading_corr,
                &mut pv_modes,
                &mut rvc_lam,
                &mut rvc_modes,
                opts,
                &qlim_strip_opts,
                &mut factorizations,
                &mut resolves,
            ) {
                Ok(corr_iters) => {
                    loading = loading_corr;
                    sigma = (sigma * opts.cpf.step_grow).min(opts.cpf.step_max);
                    tangent_prev = Some(tangent.clone());

                    let (next_t, sj0, ss) = match self.cpf_compute_tangent(
                        base,
                        &b_dir,
                        loading,
                        &pv_modes,
                        &rvc_lam,
                        &rvc_modes,
                        tangent_prev.as_ref(),
                        opts,
                        &qlim_strip_opts,
                        &mut factorizations,
                        &mut resolves,
                    ) {
                        Ok(res) => res,
                        Err(_) => {
                            // Step landed too close to a singular point; shrink and retry.
                            self.cpf_restore_snapshot(&snap, &mut pv_modes, &mut rvc_lam, &mut rvc_modes, &mut loading);
                            sigma *= opts.cpf.step_shrink;
                            if sigma < opts.cpf.step_min {
                                termination = CpfTermination::StepBelowMinimum;
                                break;
                            }
                            continue;
                        }
                    };

                    points.push(self.cpf_make_point(
                        base,
                        loading,
                        corr_iters,
                        &pv_modes,
                        &rvc_modes,
                        next_t.loading,
                        sj0,
                        ss,
                    ));

                    if nose.is_none() && next_t.loading < 0.0 && tangent.loading >= 0.0 {
                        // Nose passed! Classify SNB vs. LIB.
                        let newly_clamped: Vec<usize> = base
                            .local_pv
                            .iter()
                            .enumerate()
                            .filter(|&(i, _)| {
                                prev_pv_modes[i] == LocalPvMode::Pv && pv_modes[i] != LocalPvMode::Pv
                            })
                            .map(|(_, spec)| spec.orig_bus)
                            .collect();
                        bifurcation = if newly_clamped.is_empty() {
                            BifurcationType::SaddleNode
                        } else {
                            BifurcationType::LimitInduced {
                                trigger_buses: newly_clamped,
                            }
                        };
                        nose_point_idx = Some(points.len() - 1);
                        nose = Some(compute_nose_estimate(&points, &bifurcation));
                        termination = CpfTermination::NosePassed;
                        if lower_points_remaining == 0 {
                            break;
                        }
                    } else if nose.is_some() {
                        if lower_points_remaining == 0 || loading <= 0.1 * opts.base_lambda {
                            break;
                        }
                        lower_points_remaining -= 1;
                    }

                    prev_pv_modes.copy_from_slice(&pv_modes);
                    tangent = next_t;
                }
                Err(()) => {
                    self.cpf_restore_snapshot(
                        &snap,
                        &mut pv_modes,
                        &mut rvc_lam,
                        &mut rvc_modes,
                        &mut loading,
                    );
                    sigma *= opts.cpf.step_shrink;
                    if sigma < opts.cpf.step_min {
                        // Before terminating at `step_min`, test whether we have zoomed right
                        // against a sharp Limit-Induced Bifurcation (LIB) corner where clamping
                        // the critical PV bus(es) immediately flips `t_lambda` negative.
                        if nose.is_none()
                            && opts.enable_local_qlim
                            && tangent.loading > 0.0
                            && let Some((post_modes, trigger_buses, post_t, sj0_post, ss_post)) =
                                self.cpf_try_turn_lib_corner(
                                    base,
                                    &b_dir,
                                    loading,
                                    &pv_modes,
                                    &rvc_lam,
                                    &rvc_modes,
                                    &tangent,
                                    opts,
                                    &qlim_strip_opts,
                                    &mut factorizations,
                                    &mut resolves,
                                )
                        {
                            pv_modes = post_modes;
                            prev_pv_modes.copy_from_slice(&pv_modes);
                            bifurcation = BifurcationType::LimitInduced { trigger_buses };
                            points.push(self.cpf_make_point(
                                base,
                                loading,
                                0,
                                &pv_modes,
                                &rvc_modes,
                                post_t.loading,
                                sj0_post,
                                ss_post,
                            ));
                            nose_point_idx = Some(points.len() - 1);
                            nose = Some(compute_nose_estimate(&points, &bifurcation));
                            termination = CpfTermination::NosePassed;
                            if lower_points_remaining == 0 {
                                break;
                            }
                            tangent = post_t;
                            sigma = (opts.cpf.step0 * 0.5).max(opts.cpf.step_min * 8.0);
                            continue;
                        }
                        if nose.is_none() {
                            termination = CpfTermination::StepBelowMinimum;
                        }
                        break;
                    }
                }
            }
        }

        // If we traced past the nose, refine nose from the exact window around nose_point_idx.
        if let Some(idx) = nose_point_idx {
            let end = (idx + 1).min(points.len());
            nose = Some(compute_nose_estimate(&points[..end], &bifurcation));
        }

        Ok(CpfQlimReport {
            points,
            nose,
            bifurcation,
            termination,
            stats: CpfStats {
                factorizations,
                resolves,
                elapsed: started.elapsed(),
            },
        })
    }

    fn cpf_init_voltages(&mut self, base: &SharedQlimBaseline) {
        let n_bus = base.y_bus.ncols();
        for i in 0..n_bus {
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

    fn cpf_refresh_v(&mut self, n_bus: usize) {
        for i in 0..n_bus {
            let vm = self.v_m[i];
            let unit = Complex64::from_polar(1.0, self.v_a[i]);
            self.v_norm[i] = unit;
            self.v[i] = vm * unit;
            self.inv_vmag[i] = 1.0 / vm;
        }
    }

    fn cpf_restore_snapshot(
        &mut self,
        snap: &CpfSnapshot,
        pv_modes: &mut [LocalPvMode],
        rvc_lam: &mut [f64],
        rvc_modes: &mut [RemoteMode],
        loading: &mut f64,
    ) {
        self.v_a.copy_from_slice(&snap.v_a);
        self.v_m.copy_from_slice(&snap.v_m);
        self.cpf_refresh_v(self.v.len());
        pv_modes.copy_from_slice(&snap.pv_modes);
        rvc_lam.copy_from_slice(&snap.rvc_lam);
        rvc_modes.copy_from_slice(&snap.rvc_modes);
        *loading = snap.loading;
    }

    fn cpf_capture_canonical(
        &self,
        base: &SharedQlimBaseline,
        rvc_lam: &[f64],
        loading: f64,
    ) -> CanonicalState {
        let n_active = base.npq + base.npv;
        let mut x0 = Vec::with_capacity(base.npv + 2 * base.npq);
        x0.extend_from_slice(&self.v_a[..n_active]);
        x0.extend_from_slice(&self.v_m[..base.npq]);
        let v_pv = base.local_pv.iter().map(|s| self.v_m[s.perm_bus]).collect();
        CanonicalState {
            x0,
            v_pv,
            rvc_lam: rvc_lam.to_vec(),
            loading,
        }
    }

    /// Evaluate `s_eff(alpha, rvc_lam)`, `s_calc`, and `f0 = s_calc - s_eff`.
    fn cpf_eval_f0(
        &mut self,
        base: &SharedQlimBaseline,
        loading: f64,
        rvc_lam: &[f64],
    ) -> f64 {
        let n_bus = base.y_bus.ncols();
        let n_active = base.npq + base.npv;
        for i in 0..n_bus {
            self.s_eff[i] = base.s_bus[i] * loading;
        }
        for (g_idx, grp) in base.remote_groups.iter().enumerate() {
            let lam = rvc_lam[g_idx];
            for m in &grp.members {
                self.s_eff[m.perm_bus].im = base.s_bus[m.perm_bus].im * loading + m.q_at(lam);
            }
        }
        csc_matvec_and_scalc(
            base.y_bus.col_offsets(),
            base.y_bus.row_indices(),
            base.y_bus.values(),
            &self.v,
            &mut self.ibus,
            &mut self.s_calc,
        );
        fill_f_from_scalc::<false>(
            &self.s_calc,
            &self.s_eff,
            base.npq,
            n_active,
            &mut self.f0,
        )
    }

    /// Classify local PV modes (with scaled fixed Q `alpha * q_fixed_pu`) and RVC group modes.
    #[allow(clippy::too_many_arguments)]
    fn cpf_classify_modes(
        &mut self,
        base: &SharedQlimBaseline,
        loading: f64,
        pv_modes: &mut [LocalPvMode],
        rvc_lam: &[f64],
        rvc_modes: &mut [RemoteMode],
        opts: &CpfQlimOptions,
        allow_local_switch: bool,
    ) {
        if opts.enable_local_qlim && allow_local_switch {
            let mut any_snap = false;
            for (idx, spec) in base.local_pv.iter().enumerate() {
                let q_gen = self.s_calc[spec.perm_bus].im - loading * spec.q_fixed_pu;
                let gamma = opts.gamma_scale * spec.b_scale;
                let new_mode = classify_local_pv(
                    q_gen,
                    self.v_m[spec.perm_bus],
                    spec,
                    gamma,
                    pv_modes[idx],
                    opts.allow_pv_release,
                );
                if new_mode == LocalPvMode::Pv && pv_modes[idx] != LocalPvMode::Pv {
                    self.v_m[spec.perm_bus] = spec.v_set_pu;
                    self.inv_vmag[spec.perm_bus] = 1.0 / spec.v_set_pu;
                    self.v[spec.perm_bus] = spec.v_set_pu * self.v_norm[spec.perm_bus];
                    any_snap = true;
                }
                pv_modes[idx] = new_mode;
            }
            if any_snap {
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
        for (g_idx, grp) in base.remote_groups.iter().enumerate() {
            let gamma = opts.gamma_scale * grp.b_scale;
            let (mode, _) = classify_remote_group(
                rvc_lam[g_idx],
                self.v_m[grp.target_perm_bus],
                grp,
                gamma,
            );
            rvc_modes[g_idx] = mode;
        }
    }

    /// Factor `J0` once, solve `[Z, z_b] = J0^{-1} [U, b_dir]`, and form `S = C - W^T Z`
    /// and `s_col_alpha = c_alpha + W^T z_b`.
    ///
    /// Note: assumes `self.f0` contains `-F0` (for corrector/fixed-alpha) OR zeros (for tangent)
    /// when `solve_base_rhs` is true, overwriting `self.f0` with `delta_0^(0) = J0^{-1} (-F0)`.
    #[allow(clippy::too_many_arguments)]
    fn cpf_factor_and_assemble_border(
        &mut self,
        base: &SharedQlimBaseline,
        b_dir: &[f64],
        loading: f64,
        pv_modes: &[LocalPvMode],
        rvc_lam: &[f64],
        rvc_modes: &[RemoteMode],
        opts: &CpfQlimOptions,
        strip_opts: &QlimOptions,
        solve_base_rhs: bool,
        factorizations: &mut usize,
        resolves: &mut usize,
    ) -> Result<AssembledCpfBorder, ()> {
        let n_bus = base.y_bus.ncols();
        let n_active = base.npq + base.npv;
        let n_state = base.npv + 2 * base.npq;

        // 1. Assemble active local PV list & border residuals.
        let mut active_local_pv = Vec::new();
        let mut perm_to_local = vec![usize::MAX; n_bus];
        if opts.enable_local_qlim {
            for (idx, spec) in base.local_pv.iter().enumerate() {
                if pv_modes[idx] != LocalPvMode::Pv {
                    perm_to_local[spec.perm_bus] = active_local_pv.len();
                    active_local_pv.push(idx);
                }
            }
        }
        let k_loc = active_local_pv.len();
        let k_rvc = base.remote_groups.len();
        let k_total = k_loc + k_rvc;

        let mut phi = vec![0.0; k_total];
        let mut c_alpha = vec![0.0; k_total];
        let mut c_mat = DMatrix::<f64>::zeros(k_total, k_total);
        if self.w_rows.len() < k_total {
            self.w_rows.resize_with(k_total, Vec::new);
        }

        for (row, &local_idx) in active_local_pv.iter().enumerate() {
            let spec = &base.local_pv[local_idx];
            let q_gen = self.s_calc[spec.perm_bus].im - loading * spec.q_fixed_pu;
            phi[row] = match pv_modes[local_idx] {
                LocalPvMode::QMax => q_gen - spec.q_max_pu,
                LocalPvMode::QMin => q_gen - spec.q_min_pu,
                LocalPvMode::Pv => 0.0,
            };
            c_alpha[row] = -spec.q_fixed_pu;
            let w_row = &mut self.w_rows[row];
            w_row.clear();
            fill_local_pv_w_and_c_row(
                base,
                &self.j_pattern.pq_ends,
                &self.j_pattern.active_ends,
                &self.v,
                &self.inv_vmag,
                &self.s_calc,
                spec.perm_bus,
                row,
                &perm_to_local,
                w_row,
                &mut c_mat,
            );
        }

        for (g_idx, grp) in base.remote_groups.iter().enumerate() {
            let row = k_loc + g_idx;
            let gamma = opts.gamma_scale * grp.b_scale;
            let (mode, res_g) = classify_remote_group(
                rvc_lam[g_idx],
                self.v_m[grp.target_perm_bus],
                grp,
                gamma,
            );
            phi[row] = res_g;
            let w_row = &mut self.w_rows[row];
            w_row.clear();
            match mode {
                RemoteMode::Regulating => {
                    let t_perm = grp.target_perm_bus;
                    if t_perm < base.npq {
                        w_row.push((n_active + t_perm, gamma));
                    } else if let Some(&b_col) = perm_to_local.get(t_perm)
                        && b_col != usize::MAX
                    {
                        c_mat[(row, b_col)] = gamma;
                    }
                }
                RemoteMode::AtMin | RemoteMode::AtMax => {
                    c_mat[(row, row)] = 1.0;
                }
            }
        }

        // 2. Fill invariant J0 values & factor once.
        fill_jacobian_v4::<false>(
            &base.y_bus,
            &self.v,
            &self.v_norm,
            &self.s_calc,
            &self.j_pattern.j_col_ptrs,
            &self.j_pattern.pq_ends,
            &self.j_pattern.active_ends,
            &self.j_pattern.diag_ptrs,
            base.npv,
            base.npq,
            &mut self.j_values,
        );

        // Prepare dense RHS buffer for `[U_nonzero..., b_dir]` (at most k_total + 1 columns).
        let max_cols = k_total + 1;
        if self.z_buf.len() < n_state * max_cols {
            self.z_buf.resize(n_state * max_cols, 0.0);
        }
        let mut col_slot: Vec<Option<usize>> = vec![None; k_total];
        let mut n_nz_cols = 0usize;
        for (j, slot) in col_slot.iter_mut().enumerate() {
            let off = n_nz_cols * n_state;
            let col_slice = &mut self.z_buf[off..off + n_state];
            col_slice.fill(0.0);
            let u_nz = if j < k_loc {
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
                let g_idx = j - k_loc;
                fill_remote_u_col(
                    &base.remote_groups[g_idx],
                    rvc_modes[g_idx],
                    rvc_lam[g_idx],
                    n_active,
                    col_slice,
                )
            };
            if u_nz {
                *slot = Some(n_nz_cols);
                n_nz_cols += 1;
            }
        }
        // Always append `b_dir` as the last column so we get `z_b = J0^{-1} b_dir`.
        let z_b_slot = n_nz_cols;
        let zb_off = z_b_slot * n_state;
        self.z_buf[zb_off..zb_off + n_state].copy_from_slice(b_dir);
        let total_rhs = n_nz_cols + 1;

        if solve_base_rhs {
            for v in &mut self.f0[..n_state] {
                *v = -*v;
            }
            self.solver
                .solve(
                    &mut self.j_pattern.j_col_ptrs,
                    &mut self.j_pattern.j_row_indices,
                    &mut self.j_values,
                    &mut self.f0[..n_state],
                    n_state,
                )
                .map_err(|_| ())?;
            *factorizations += 1;
            self.cpf_resolve_batch(n_state, total_rhs, strip_opts)?;
            *resolves += total_rhs;
        } else {
            // Tangent mode: factor directly with `z_b` (first or last column) to save 1 resolve!
            let zb_slice = &mut self.z_buf[zb_off..zb_off + n_state];
            self.solver
                .solve(
                    &mut self.j_pattern.j_col_ptrs,
                    &mut self.j_pattern.j_row_indices,
                    &mut self.j_values,
                    zb_slice,
                    n_state,
                )
                .map_err(|_| ())?;
            *factorizations += 1;
            if n_nz_cols > 0 {
                self.cpf_resolve_batch(n_state, n_nz_cols, strip_opts)?;
                *resolves += n_nz_cols;
            }
        }

        // 3. Assemble `S = C - W^T Z` and `s_col_alpha = c_alpha + W^T z_b`.
        let mut schur_s = c_mat.clone();
        for (j, slot) in col_slot.iter().enumerate() {
            if let Some(s_idx) = *slot {
                let z_col = &self.z_buf[s_idx * n_state..(s_idx + 1) * n_state];
                for i in 0..k_total {
                    let mut dot = 0.0;
                    for &(idx, val) in &self.w_rows[i] {
                        dot += val * z_col[idx];
                    }
                    schur_s[(i, j)] -= dot;
                }
            }
        }
        let z_b = &self.z_buf[zb_off..zb_off + n_state];
        let mut s_col_alpha = c_alpha.clone();
        for (dst, w_row) in s_col_alpha.iter_mut().zip(&self.w_rows[..k_total]) {
            let mut dot = 0.0;
            for &(idx, val) in w_row {
                dot += val * z_b[idx];
            }
            *dst += dot;
        }

        Ok(AssembledCpfBorder {
            active_local_pv,
            phi,
            schur_s,
            s_col_alpha,
            col_slot,
            z_b_slot,
        })
    }

    fn cpf_resolve_batch(
        &mut self,
        n_state: usize,
        n_cols: usize,
        strip_opts: &QlimOptions,
    ) -> Result<(), ()> {
        let batch = &mut self.z_buf[..n_state * n_cols];
        if strip_opts.use_multi_rhs {
            let strip_b = strip_opts.strip_width(n_state);
            for chunk in batch.chunks_mut(n_state * strip_b) {
                self.solver
                    .resolve_multi(chunk, chunk.len() / n_state)
                    .map_err(|_| ())?;
            }
        } else {
            for col in batch.chunks_exact_mut(n_state) {
                self.solver.resolve(col).map_err(|_| ())?;
            }
        }
        Ok(())
    }

    /// Solve the initial base operating point at fixed `loading = opts.base_lambda`.
    #[allow(clippy::too_many_arguments)]
    fn cpf_solve_fixed_loading(
        &mut self,
        base: &SharedQlimBaseline,
        b_dir: &[f64],
        loading: f64,
        pv_modes: &mut [LocalPvMode],
        rvc_lam: &mut [f64],
        rvc_modes: &mut [RemoteMode],
        opts: &CpfQlimOptions,
        strip_opts: &QlimOptions,
        factorizations: &mut usize,
        resolves: &mut usize,
    ) -> Result<usize, String> {
        let n_bus = base.y_bus.ncols();
        let n_active = base.npq + base.npv;
        let n_state = base.npv + 2 * base.npq;
        let mut local_activated = false;

        for iter in 0..opts.cpf.base_max_iter {
            let f0_inf = self.cpf_eval_f0(base, loading, rvc_lam);
            if !f0_inf.is_finite() {
                return Err(format!(
                    "CPF base solve at lambda={loading} produced non-finite mismatch"
                ));
            }
            if opts.enable_local_qlim && (local_activated || f0_inf < 0.5) {
                local_activated = true;
            }
            self.cpf_classify_modes(
                base,
                loading,
                pv_modes,
                rvc_lam,
                rvc_modes,
                opts,
                local_activated,
            );
            let f0_inf = self.cpf_eval_f0(base, loading, rvc_lam);

            // Compute border residuals before factoring so we can check convergence early.
            let max_phi = self.cpf_max_phi(base, loading, pv_modes, rvc_lam, opts, local_activated);
            if f0_inf.max(max_phi) < opts.cpf.tol
                && (!opts.enable_local_qlim || local_activated || iter > 0)
            {
                return Ok(iter);
            }

            let assembled = self
                .cpf_factor_and_assemble_border(
                    base,
                    b_dir,
                    loading,
                    pv_modes,
                    rvc_lam,
                    rvc_modes,
                    opts,
                    strip_opts,
                    true,
                    factorizations,
                    resolves,
                )
                .map_err(|_| format!("CPF base linear solve failed at iter {iter}"))?;

            let k_loc = assembled.active_local_pv.len();
            let k_total = assembled.phi.len();
            let mut delta_u = DVector::<f64>::zeros(k_total);
            if k_total > 0 {
                let mut rhs = DVector::<f64>::zeros(k_total);
                for i in 0..k_total {
                    let mut dot = 0.0;
                    for &(idx, val) in &self.w_rows[i] {
                        dot += val * self.f0[idx];
                    }
                    rhs[i] = -assembled.phi[i] - dot;
                }
                let (du, _) = solve_dense_schur(&assembled.schur_s, &rhs, 1e-8)
                    .ok_or_else(|| format!("CPF base Schur solve failed at iter {iter}"))?;
                delta_u = du;
                for (j, slot) in assembled.col_slot.iter().enumerate() {
                    if let Some(s_idx) = *slot {
                        let du_j = delta_u[j];
                        if du_j != 0.0 {
                            let z_col = &self.z_buf[s_idx * n_state..(s_idx + 1) * n_state];
                            for (dst, &z) in self.f0[..n_state].iter_mut().zip(z_col) {
                                *dst -= z * du_j;
                            }
                        }
                    }
                }
            }

            self.cpf_apply_damped_update(
                base,
                &assembled.active_local_pv,
                &delta_u,
                k_loc,
                rvc_lam,
                n_active,
                n_bus,
            );
        }

        Err(format!(
            "CPF base point lambda={loading} did not converge in {} iterations",
            opts.cpf.base_max_iter
        ))
    }

    fn cpf_max_phi(
        &self,
        base: &SharedQlimBaseline,
        loading: f64,
        pv_modes: &[LocalPvMode],
        rvc_lam: &[f64],
        opts: &CpfQlimOptions,
        local_active: bool,
    ) -> f64 {
        let mut max_phi = 0.0_f64;
        if opts.enable_local_qlim && local_active {
            for (idx, spec) in base.local_pv.iter().enumerate() {
                let res = match pv_modes[idx] {
                    LocalPvMode::QMax => {
                        (self.s_calc[spec.perm_bus].im - loading * spec.q_fixed_pu) - spec.q_max_pu
                    }
                    LocalPvMode::QMin => {
                        (self.s_calc[spec.perm_bus].im - loading * spec.q_fixed_pu) - spec.q_min_pu
                    }
                    LocalPvMode::Pv => self.v_m[spec.perm_bus] - spec.v_set_pu,
                };
                max_phi = max_phi.max(res.abs());
            }
        }
        for (g_idx, grp) in base.remote_groups.iter().enumerate() {
            let gamma = opts.gamma_scale * grp.b_scale;
            let (_, res) = classify_remote_group(
                rvc_lam[g_idx],
                self.v_m[grp.target_perm_bus],
                grp,
                gamma,
            );
            max_phi = max_phi.max(res.abs());
        }
        max_phi
    }

    /// Compute the unit tangent `(t_x0, t_vpv, t_rvc, t_alpha)` using the `(k+1) x (k+1)`
    /// bordered Schur system `S_cpf` (nonsingular through both SNBs and LIBs!).
    #[allow(clippy::too_many_arguments)]
    fn cpf_compute_tangent(
        &mut self,
        base: &SharedQlimBaseline,
        b_dir: &[f64],
        loading: f64,
        pv_modes: &[LocalPvMode],
        rvc_lam: &[f64],
        rvc_modes: &[RemoteMode],
        prev_tangent: Option<&CanonicalState>,
        opts: &CpfQlimOptions,
        strip_opts: &QlimOptions,
        factorizations: &mut usize,
        resolves: &mut usize,
    ) -> Result<(CanonicalState, Option<f64>, Option<f64>), String> {
        let n_state = base.npv + 2 * base.npq;
        let _ = self.cpf_eval_f0(base, loading, rvc_lam);
        let assembled = self
            .cpf_factor_and_assemble_border(
                base,
                b_dir,
                loading,
                pv_modes,
                rvc_lam,
                rvc_modes,
                opts,
                strip_opts,
                false,
                factorizations,
                resolves,
            )
            .map_err(|_| "CPF tangent J0 factorization failed".to_string())?;

        let k_loc = assembled.active_local_pv.len();
        let k_total = assembled.phi.len();

        // Optional exact spectral diagnostics: sigma_min(J0) and sigma_min(S).
        let (sig_j0, sig_s) = if opts.track_spectral {
            let sj0 = Some(self.cpf_compute_sigma_min_j0(n_state));
            let ss = if k_total > 0 {
                let svd = assembled.schur_s.clone().svd(false, false);
                Some(svd.singular_values.min())
            } else {
                None
            };
            (sj0, ss)
        } else {
            (None, None)
        };

        let z_b = &self.z_buf[assembled.z_b_slot * n_state..(assembled.z_b_slot + 1) * n_state];

        // Build (k + 1) x (k + 1) tangent system:
        //   [ S              c_alpha + W^T z_b   ] [ t_u ]   [ 0 ]
        //   [ t_u_p^T - t_x0_p^T Z   t_a_p + t_x0_p^T z_b ] [ t_a ] = [ 1 ]
        let mut s_cpf = DMatrix::<f64>::zeros(k_total + 1, k_total + 1);
        for i in 0..k_total {
            for j in 0..k_total {
                s_cpf[(i, j)] = assembled.schur_s[(i, j)];
            }
            s_cpf[(i, k_total)] = assembled.s_col_alpha[i];
        }
        if let Some(prev) = prev_tangent {
            for j in 0..k_total {
                let tu_j = if j < k_loc {
                    prev.v_pv[assembled.active_local_pv[j]]
                } else {
                    prev.rvc_lam[j - k_loc]
                };
                let mut tx_z = 0.0;
                if let Some(s_idx) = assembled.col_slot[j] {
                    let z_col = &self.z_buf[s_idx * n_state..(s_idx + 1) * n_state];
                    for (&tx, &z) in prev.x0.iter().zip(z_col) {
                        tx_z += tx * z;
                    }
                }
                s_cpf[(k_total, j)] = tu_j - tx_z;
            }
            let mut tx_zb = 0.0;
            for (&tx, &zb) in prev.x0.iter().zip(z_b) {
                tx_zb += tx * zb;
            }
            s_cpf[(k_total, k_total)] = prev.loading + tx_zb;
        } else {
            // Base point: enforce t_alpha = 1 (strictly climbing in loading).
            s_cpf[(k_total, k_total)] = 1.0;
        }

        let mut rhs = DVector::<f64>::zeros(k_total + 1);
        rhs[k_total] = 1.0;
        let (sol, _) = solve_dense_schur(&s_cpf, &rhs, 1e-12)
            .ok_or_else(|| "CPF (k+1)x(k+1) tangent solve failed".to_string())?;
        let t_alpha = sol[k_total];

        // Back-substitute t_x0 = t_alpha * z_b - Z * t_u.
        let mut t_x0 = vec![0.0; n_state];
        for (dst, &zb) in t_x0.iter_mut().zip(z_b) {
            *dst = t_alpha * zb;
        }
        for (j, slot) in assembled.col_slot.iter().enumerate() {
            if let Some(s_idx) = *slot {
                let tu_j = sol[j];
                if tu_j != 0.0 {
                    let z_col = &self.z_buf[s_idx * n_state..(s_idx + 1) * n_state];
                    for (dst, &z) in t_x0.iter_mut().zip(z_col) {
                        *dst -= z * tu_j;
                    }
                }
            }
        }

        let mut t_vpv = vec![0.0; base.local_pv.len()];
        for (j, &local_idx) in assembled.active_local_pv.iter().enumerate() {
            t_vpv[local_idx] = sol[j];
        }
        let mut t_rvc = vec![0.0; base.remote_groups.len()];
        for g in 0..base.remote_groups.len() {
            t_rvc[g] = sol[k_loc + g];
        }

        let mut tangent = CanonicalState {
            x0: t_x0,
            v_pv: t_vpv,
            rvc_lam: t_rvc,
            loading: t_alpha,
        };
        let norm = tangent.norm();
        if !norm.is_finite() || norm < 1e-14 {
            return Err("CPF tangent norm collapsed".into());
        }
        tangent.scale(1.0 / norm);
        if let Some(prev) = prev_tangent {
            if prev.dot(&tangent) < 0.0 {
                tangent.scale(-1.0);
            }
        } else if tangent.loading < 0.0 {
            tangent.scale(-1.0);
        }

        Ok((tangent, sig_j0, sig_s))
    }

    /// Hyperplane-intersection semismooth Newton corrector on the `(k+1) x (k+1)` Schur border.
    #[allow(clippy::too_many_arguments)]
    fn cpf_corrector(
        &mut self,
        base: &SharedQlimBaseline,
        b_dir: &[f64],
        pred: &CanonicalState,
        tangent: &CanonicalState,
        loading: &mut f64,
        pv_modes: &mut [LocalPvMode],
        rvc_lam: &mut [f64],
        rvc_modes: &mut [RemoteMode],
        opts: &CpfQlimOptions,
        strip_opts: &QlimOptions,
        factorizations: &mut usize,
        resolves: &mut usize,
    ) -> Result<usize, ()> {
        let n_bus = base.y_bus.ncols();
        let n_active = base.npq + base.npv;
        let n_state = base.npv + 2 * base.npq;

        for it in 0..opts.cpf.max_corr_iter {
            let f0_inf = self.cpf_eval_f0(base, *loading, rvc_lam);
            if !f0_inf.is_finite() || *loading < 0.0 {
                return Err(());
            }
            self.cpf_classify_modes(base, *loading, pv_modes, rvc_lam, rvc_modes, opts, true);
            let f0_inf = self.cpf_eval_f0(base, *loading, rvc_lam);
            let max_phi = self.cpf_max_phi(base, *loading, pv_modes, rvc_lam, opts, true);
            let cur = self.cpf_capture_canonical(base, rvc_lam, *loading);
            let g_arc = cur.plane_residual(pred, tangent);
            if f0_inf.max(max_phi).max(g_arc.abs()) < opts.cpf.tol {
                return Ok(it);
            }

            let assembled = self.cpf_factor_and_assemble_border(
                base,
                b_dir,
                *loading,
                pv_modes,
                rvc_lam,
                rvc_modes,
                opts,
                strip_opts,
                true,
                factorizations,
                resolves,
            )?;

            let k_loc = assembled.active_local_pv.len();
            let k_total = assembled.phi.len();
            let z_b = &self.z_buf[assembled.z_b_slot * n_state..(assembled.z_b_slot + 1) * n_state];

            // Assemble (k+1) x (k+1) Schur matrix S_cpf and RHS r_cpf.
            let mut s_cpf = DMatrix::<f64>::zeros(k_total + 1, k_total + 1);
            let mut r_cpf = DVector::<f64>::zeros(k_total + 1);
            for i in 0..k_total {
                for j in 0..k_total {
                    s_cpf[(i, j)] = assembled.schur_s[(i, j)];
                }
                s_cpf[(i, k_total)] = assembled.s_col_alpha[i];
                let mut w_d0 = 0.0;
                for &(idx, val) in &self.w_rows[i] {
                    w_d0 += val * self.f0[idx];
                }
                r_cpf[i] = -assembled.phi[i] - w_d0;
            }
            for j in 0..k_total {
                let tu_j = if j < k_loc {
                    tangent.v_pv[assembled.active_local_pv[j]]
                } else {
                    tangent.rvc_lam[j - k_loc]
                };
                let mut tx_z = 0.0;
                if let Some(s_idx) = assembled.col_slot[j] {
                    let z_col = &self.z_buf[s_idx * n_state..(s_idx + 1) * n_state];
                    for (&tx, &z) in tangent.x0.iter().zip(z_col) {
                        tx_z += tx * z;
                    }
                }
                s_cpf[(k_total, j)] = tu_j - tx_z;
            }
            let mut tx_zb = 0.0;
            let mut tx_d0 = 0.0;
            for ((&tx, &zb), &d0) in tangent.x0.iter().zip(z_b).zip(&self.f0[..n_state]) {
                tx_zb += tx * zb;
                tx_d0 += tx * d0;
            }
            s_cpf[(k_total, k_total)] = tangent.loading + tx_zb;
            r_cpf[k_total] = -g_arc - tx_d0;

            let (sol, _) = solve_dense_schur(&s_cpf, &r_cpf, 1e-10).ok_or(())?;
            let delta_alpha = sol[k_total];
            if !delta_alpha.is_finite() {
                return Err(());
            }

            // Back-substitute delta_0 = delta_0^(0) + z_b * delta_alpha - Z * delta_u.
            for (dst, &zb) in self.f0[..n_state].iter_mut().zip(z_b) {
                *dst += zb * delta_alpha;
            }
            for (j, slot) in assembled.col_slot.iter().enumerate() {
                if let Some(s_idx) = *slot {
                    let du_j = sol[j];
                    if du_j != 0.0 {
                        let z_col = &self.z_buf[s_idx * n_state..(s_idx + 1) * n_state];
                        for (dst, &z) in self.f0[..n_state].iter_mut().zip(z_col) {
                            *dst -= z * du_j;
                        }
                    }
                }
            }

            let delta_u = DVector::from_column_slice(&sol.as_slice()[..k_total]);
            let step_alpha = self.cpf_apply_damped_update(
                base,
                &assembled.active_local_pv,
                &delta_u,
                k_loc,
                rvc_lam,
                n_active,
                n_bus,
            );
            *loading += step_alpha * delta_alpha;
        }

        // Final convergence check after last update.
        let f0_inf = self.cpf_eval_f0(base, *loading, rvc_lam);
        let max_phi = self.cpf_max_phi(base, *loading, pv_modes, rvc_lam, opts, true);
        let cur = self.cpf_capture_canonical(base, rvc_lam, *loading);
        let g_arc = cur.plane_residual(pred, tangent);
        if f0_inf.is_finite()
            && *loading >= 0.0
            && f0_inf.max(max_phi).max(g_arc.abs()) < opts.cpf.tol
        {
            Ok(opts.cpf.max_corr_iter)
        } else {
            Err(())
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn cpf_apply_damped_update(
        &mut self,
        base: &SharedQlimBaseline,
        active_local_pv: &[usize],
        delta_u: &DVector<f64>,
        k_loc: usize,
        rvc_lam: &mut [f64],
        n_active: usize,
        n_bus: usize,
    ) -> f64 {
        let mut step_alpha = 1.0_f64;
        for i in 0..base.npq {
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

        for (va, &dva) in self.v_a[..n_active].iter_mut().zip(&self.f0[..n_active]) {
            *va += step_alpha * dva;
        }
        for (vm, &dvm) in self.v_m[..base.npq]
            .iter_mut()
            .zip(&self.f0[n_active..n_active + base.npq])
        {
            *vm += step_alpha * dvm;
        }
        for (b_idx, &local_idx) in active_local_pv.iter().enumerate() {
            let g_perm = base.local_pv[local_idx].perm_bus;
            self.v_m[g_perm] += step_alpha * delta_u[b_idx];
        }
        for (g_idx, grp) in base.remote_groups.iter().enumerate() {
            let next_lam = rvc_lam[g_idx] + step_alpha * delta_u[k_loc + g_idx];
            rvc_lam[g_idx] = next_lam.clamp(grp.lambda_min, grp.lambda_max);
        }
        self.cpf_refresh_v(n_bus);
        step_alpha
    }

    #[allow(clippy::too_many_arguments)]
    fn cpf_make_point(
        &self,
        base: &SharedQlimBaseline,
        loading: f64,
        corrector_iterations: usize,
        pv_modes: &[LocalPvMode],
        rvc_modes: &[RemoteMode],
        t_lambda: f64,
        sigma_min_j0: Option<f64>,
        sigma_min_s: Option<f64>,
    ) -> CpfQlimPoint {
        let n_bus = base.y_bus.ncols();
        let mut voltage = DVector::zeros(n_bus);
        for (perm, &orig) in base.from_perm.iter().enumerate() {
            voltage[orig] = self.v[perm];
        }
        let clamped_qmax = pv_modes.iter().filter(|&&m| m == LocalPvMode::QMax).count();
        let clamped_qmin = pv_modes.iter().filter(|&&m| m == LocalPvMode::QMin).count();
        let active_border_k = clamped_qmax + clamped_qmin + base.remote_groups.len();
        let rvc_v_actual = base
            .remote_groups
            .iter()
            .map(|g| self.v_m[g.target_perm_bus])
            .collect();
        let rvc_status = rvc_modes
            .iter()
            .map(|&m| match m {
                RemoteMode::Regulating => RemoteGroupStatus::Regulating,
                RemoteMode::AtMin => RemoteGroupStatus::AllAtQMin,
                RemoteMode::AtMax => RemoteGroupStatus::AllAtQMax,
            })
            .collect();
        CpfQlimPoint {
            lambda: loading,
            voltage,
            corrector_iterations,
            clamped_qmax,
            clamped_qmin,
            active_border_k,
            t_lambda,
            sigma_min_j0,
            sigma_min_s,
            rvc_v_actual,
            rvc_status,
        }
    }

    /// Detect and turn a sharp Limit-Induced Bifurcation (LIB) corner.
    ///
    /// Probes slightly forward along `pre_tangent` to identify the local PV bus(es) hitting
    /// their reactive limit at the corner, then evaluates the post-limit `(k + |T| + 1)`
    /// Kron-reduced tangent oriented along the same voltage-dropping state direction
    /// (`pre_state · post_state > 0`). If `t_post.loading < 0.0`, a sharp LIB is confirmed
    /// and the descending post-limit tangent is returned to trace the lower branch.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn cpf_try_turn_lib_corner(
        &mut self,
        base: &SharedQlimBaseline,
        b_dir: &[f64],
        loading: f64,
        pv_modes: &[LocalPvMode],
        rvc_lam: &[f64],
        rvc_modes: &[RemoteMode],
        pre_tangent: &CanonicalState,
        opts: &CpfQlimOptions,
        strip_opts: &QlimOptions,
        factorizations: &mut usize,
        resolves: &mut usize,
    ) -> Option<(
        Vec<LocalPvMode>,
        Vec<usize>,
        CanonicalState,
        Option<f64>,
        Option<f64>,
    )> {
        let n_bus = base.y_bus.ncols();
        let n_active = base.npq + base.npv;

        // Save current corner voltages before probing forward.
        let saved_va = self.v_a.clone();
        let saved_vm = self.v_m.clone();

        // Probe forward slightly along pre_tangent to detect which PV bus(es) hit limits.
        let probe_step = (opts.cpf.step_min * 8.0).max(1e-3);
        let probe_loading = loading + probe_step * pre_tangent.loading;
        for i in 0..n_active {
            self.v_a[i] += probe_step * pre_tangent.x0[i];
        }
        for i in 0..base.npq {
            self.v_m[i] = (self.v_m[i] + probe_step * pre_tangent.x0[n_active + i]).max(0.15);
        }
        for (idx, spec) in base.local_pv.iter().enumerate() {
            if pv_modes[idx] != LocalPvMode::Pv {
                self.v_m[spec.perm_bus] =
                    (self.v_m[spec.perm_bus] + probe_step * pre_tangent.v_pv[idx]).max(0.15);
            }
        }
        self.cpf_refresh_v(n_bus);
        let _ = self.cpf_eval_f0(base, probe_loading, rvc_lam);

        let mut post_modes = pv_modes.to_vec();
        let mut trigger_buses = Vec::new();
        for (idx, spec) in base.local_pv.iter().enumerate() {
            if pv_modes[idx] == LocalPvMode::Pv {
                let q_gen = self.s_calc[spec.perm_bus].im - probe_loading * spec.q_fixed_pu;
                let gamma = opts.gamma_scale * spec.b_scale;
                let cand = classify_local_pv(
                    q_gen,
                    self.v_m[spec.perm_bus],
                    spec,
                    gamma,
                    LocalPvMode::Pv,
                    opts.allow_pv_release,
                );
                if cand != LocalPvMode::Pv {
                    post_modes[idx] = cand;
                    trigger_buses.push(spec.orig_bus);
                }
            }
        }

        // Restore exact corner voltages.
        self.v_a.copy_from_slice(&saved_va);
        self.v_m.copy_from_slice(&saved_vm);
        self.cpf_refresh_v(n_bus);
        let _ = self.cpf_eval_f0(base, loading, rvc_lam);

        // If the small probe didn't cross yet, select the tightest PV bus near its Q-limit.
        if trigger_buses.is_empty() {
            let mut best: Option<(f64, usize, LocalPvMode)> = None;
            for (idx, spec) in base.local_pv.iter().enumerate() {
                if pv_modes[idx] == LocalPvMode::Pv {
                    let q_gen = self.s_calc[spec.perm_bus].im - loading * spec.q_fixed_pu;
                    let m_max = spec.q_max_pu - q_gen;
                    let m_min = q_gen - spec.q_min_pu;
                    if m_max.is_finite() && m_max < 0.08 && best.is_none_or(|b| m_max < b.0) {
                        best = Some((m_max, idx, LocalPvMode::QMax));
                    }
                    if m_min.is_finite() && m_min < 0.08 && best.is_none_or(|b| m_min < b.0) {
                        best = Some((m_min, idx, LocalPvMode::QMin));
                    }
                }
            }
            if let Some((_, idx, mode)) = best {
                post_modes[idx] = mode;
                trigger_buses.push(base.local_pv[idx].orig_bus);
            }
        }
        if trigger_buses.is_empty() {
            return None;
        }

        // Compute the unit post-limit tangent at the corner using `prev_tangent = None`
        // (normalized cleanly through the nonsingular post-limit Schur matrix), then
        // orient it strictly into the KKT-feasible complementarity half-space:
        //   - QMax trigger bus g*: |V_g*| must decrease  (t_post.v_pv[idx] < 0)
        //   - QMin trigger bus g*: |V_g*| must increase  (t_post.v_pv[idx] > 0)
        // Along this unique physically feasible half-space direction, `t_post.loading < 0`
        // is the exact necessary and sufficient condition for a sharp LIB (Venkatasubramanian 1995).
        let (mut post_t, sj0_post, ss_post) = self
            .cpf_compute_tangent(
                base,
                b_dir,
                loading,
                &post_modes,
                rvc_lam,
                rvc_modes,
                None,
                opts,
                strip_opts,
                factorizations,
                resolves,
            )
            .ok()?;

        // Check KKT half-space feasibility sign across the trigger bus(es).
        let mut kkt_feas_score = 0.0;
        for (idx, spec) in base.local_pv.iter().enumerate() {
            if pv_modes[idx] == LocalPvMode::Pv && post_modes[idx] != LocalPvMode::Pv {
                let tv = post_t.v_pv[idx];
                match post_modes[idx] {
                    LocalPvMode::QMax => kkt_feas_score -= tv, // want tv < 0
                    LocalPvMode::QMin => kkt_feas_score += tv, // want tv > 0
                    LocalPvMode::Pv => {}
                }
                let _ = spec;
            }
        }
        if kkt_feas_score < 0.0 {
            post_t.scale(-1.0);
        }

        if post_t.loading < 0.0 {
            Some((post_modes, trigger_buses, post_t, sj0_post, ss_post))
        } else {
            None
        }
    }

    /// Exact smallest singular value of `J0` via dense SVD for `n_state <= 800`,
    /// or inverse-power estimate via the already-factored sparse LU for larger grids.
    fn cpf_compute_sigma_min_j0(&mut self, n_state: usize) -> f64 {
        if n_state <= 800 {
            let mut j0 = DMatrix::<f64>::zeros(n_state, n_state);
            let cp = &self.j_pattern.j_col_ptrs;
            let ri = &self.j_pattern.j_row_indices;
            for col in 0..n_state {
                for p in cp[col]..cp[col + 1] {
                    j0[(ri[p], col)] = self.j_values[p];
                }
            }
            return j0.svd(false, false).singular_values.min();
        }
        // Fallback for very large grids: 10-step inverse power on J0^{-1}.
        let mut vec = vec![1.0 / (n_state as f64).sqrt(); n_state];
        let mut est = f64::NAN;
        for _ in 0..10 {
            if self.solver.resolve(&mut vec).is_err() {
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
}

/// Estimate the nose point from accepted curve points.
/// Uses 3-point chord-length quadratic interpolation for smooth SNBs, and direct
/// maximum-loading selection for sharp LIB corners (where the curve is non-smooth).
fn compute_nose_estimate(points: &[CpfQlimPoint], bif: &BifurcationType) -> CpfNose {
    let max_pt = points
        .iter()
        .max_by(|a, b| a.lambda.partial_cmp(&b.lambda).unwrap())
        .unwrap();
    if matches!(bif, BifurcationType::LimitInduced { .. }) || points.len() < 3 {
        return CpfNose {
            lambda: max_pt.lambda,
            voltage: max_pt.voltage.clone(),
        };
    }
    let n = points.len();
    let (p0, p1, p2) = (&points[n - 3], &points[n - 2], &points[n - 1]);
    let dist = |a: &CpfQlimPoint, b: &CpfQlimPoint| -> f64 {
        let mut s = (b.lambda - a.lambda).powi(2);
        for i in 0..a.voltage.len() {
            s += (b.voltage[i].norm() - a.voltage[i].norm()).powi(2)
                + (b.voltage[i].arg() - a.voltage[i].arg()).powi(2);
        }
        s.sqrt()
    };
    let s1 = dist(p0, p1);
    let s2 = s1 + dist(p1, p2);
    if s1 < 1e-12 || s2 - s1 < 1e-12 {
        return CpfNose {
            lambda: max_pt.lambda,
            voltage: max_pt.voltage.clone(),
        };
    }
    let (l0, l1, l2) = (p0.lambda, p1.lambda, p2.lambda);
    let a = ((l2 - l0) / s2 - (l1 - l0) / s1) / (s2 - s1);
    let b = (l1 - l0) / s1 - a * s1;
    if a >= 0.0 {
        return CpfNose {
            lambda: max_pt.lambda,
            voltage: max_pt.voltage.clone(),
        };
    }
    let s_star = -b / (2.0 * a);
    if !(0.0..=s2).contains(&s_star) {
        return CpfNose {
            lambda: max_pt.lambda,
            voltage: max_pt.voltage.clone(),
        };
    }
    let lambda_nose = a * s_star * s_star + b * s_star + l0;
    let mut v_nose = p0.voltage.clone();
    for i in 0..v_nose.len() {
        let (v0, v1, v2) = (p0.voltage[i], p1.voltage[i], p2.voltage[i]);
        let av = ((v2 - v0) / s2 - (v1 - v0) / s1) / (s2 - s1);
        let bv = (v1 - v0) / s1 - av * s1;
        v_nose[i] = av * s_star * s_star + bv * s_star + v0;
    }
    CpfNose {
        lambda: lambda_nose,
        voltage: v_nose,
    }
}
