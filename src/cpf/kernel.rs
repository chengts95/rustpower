//! Pluggable solver-kernel contract for Continuation Power Flow (`CpfStudy`).
//!
//! Any solver plugin (default unconstrained `StandardCpfPlugin` or the bordered
//! `KronCpfKernel` from `crate::kron_ecs`) installs a [`CpfKernelRes`] into
//! the study's private `SubApp`. The unified continuation driver operates solely
//! through [`CpfKernel`], ensuring zero code duplication and zero legacy-path
//! overhead when an augmented plugin is installed.

use bevy_ecs::prelude::Resource;
use nalgebra::DVector;
use num_complex::Complex64;

use crate::cpf::{CpfNose, CpfOptions, CpfPoint, CpfReport, CpfStats, CpfTermination};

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

/// Canonical fixed-dimension physical coordinates invariant under host partition changes
/// (e.g., adaptive PV->PQ promotion, Schur vs. NativeGlobal permutation, or leaf condensation).
///
/// Layout:
/// - `va`: bus voltage angles in canonical bus order (`0..n_orig_buses` in `KronCpfKernel`,
///   or `0..n_active_base` in `StandardCpfKernel`; pinned angle DOFs have `tangent.va[i] == 0.0`)
/// - `vm`: bus voltage magnitudes in canonical bus order (pinned voltage-magnitude DOFs have
///   `tangent.vm[i] == 0.0`, so their dot-product contribution vanishes)
/// - `aux`: optional plugin scalar variables (e.g., legacy RVC participation factors `lambda_m`)
/// - `lambda`: continuation loading multiplier `lambda_cpf`
#[derive(Clone, Debug)]
pub struct ContinuationCoords {
    pub va: Vec<f64>,
    pub vm: Vec<f64>,
    pub aux: Vec<f64>,
    pub lambda: f64,
}

impl ContinuationCoords {
    pub fn dot(&self, other: &Self) -> f64 {
        let mut s = self.lambda * other.lambda;
        for (a, b) in self.va.iter().zip(&other.va) {
            s += a * b;
        }
        for (a, b) in self.vm.iter().zip(&other.vm) {
            s += a * b;
        }
        for (a, b) in self.aux.iter().zip(&other.aux) {
            s += a * b;
        }
        s
    }

    pub fn norm(&self) -> f64 {
        self.dot(self).sqrt()
    }

    pub fn scale(&mut self, factor: f64) {
        for v in &mut self.va {
            *v *= factor;
        }
        for v in &mut self.vm {
            *v *= factor;
        }
        for v in &mut self.aux {
            *v *= factor;
        }
        self.lambda *= factor;
    }

    pub fn plane_residual(&self, pred: &Self, tangent: &Self) -> f64 {
        let mut r = tangent.lambda * (self.lambda - pred.lambda);
        for ((&c, &p), &t) in self.va.iter().zip(&pred.va).zip(&tangent.va) {
            r += t * (c - p);
        }
        for ((&c, &p), &t) in self.vm.iter().zip(&pred.vm).zip(&tangent.vm) {
            r += t * (c - p);
        }
        for ((&c, &p), &t) in self.aux.iter().zip(&pred.aux).zip(&tangent.aux) {
            r += t * (c - p);
        }
        r
    }
}

/// Output of a tangent evaluation at the current operating point.
pub struct TangentOutput {
    pub tangent: ContinuationCoords,
    pub sigma_min_j0: Option<f64>,
    pub sigma_min_s: Option<f64>,
}

/// Output of a successful corrector solve.
pub struct CorrectorOutcome {
    pub iterations: usize,
    /// Original bus indices of any local PV buses that newly hit reactive limits
    /// compared to the previously accepted point.
    pub newly_clamped_orig_buses: Vec<usize>,
}

/// Output when the kernel confirms and turns a sharp Limit-Induced Bifurcation (LIB) corner.
pub struct LibCornerOutput {
    pub trigger_buses: Vec<usize>,
    pub post_tangent: TangentOutput,
}

/// One accepted operating point along the continuation PV curve.
#[derive(Clone, Debug)]
pub struct CpfPointRecord {
    pub lambda: f64,
    /// Converged bus voltages in **original** (physical) bus ordering.
    pub voltage: DVector<Complex64>,
    pub corrector_iterations: usize,
    pub clamped_qmax: usize,
    pub clamped_qmin: usize,
    /// Active border dimension `k` (0 for unconstrained standard CPF).
    pub active_border_k: usize,
    /// Loading component `t_lambda` of the unit manifold tangent at this point.
    pub t_lambda: f64,
    pub sigma_min_j0: Option<f64>,
    pub sigma_min_s: Option<f64>,
    /// Optional RVC target actual voltage magnitudes (in configured group order).
    pub rvc_v_actual: Vec<f64>,
    /// Optional RVC group status codes (`0=Regulating, 1=AllAtQMin, 2=AllAtQMax, 3=Conflicting`).
    pub rvc_status_code: Vec<u8>,
}

/// Per-run options for [`super::CpfStudy`].
#[derive(Clone, Copy, Debug)]
pub struct CpfRunOptions {
    pub cpf: CpfOptions,
    /// Initial loading multiplier `lambda_0` at which continuation starts (default `1.0`).
    pub base_lambda: f64,
    /// Number of additional points to trace along the lower branch after passing the nose.
    pub trace_lower_branch_points: usize,
    /// Compute and record `sigma_min(J0)` and `sigma_min(S)` at every accepted point.
    pub track_spectral: bool,
}

impl Default for CpfRunOptions {
    fn default() -> Self {
        Self {
            cpf: CpfOptions::default(),
            base_lambda: 1.0,
            trace_lower_branch_points: 0,
            track_spectral: false,
        }
    }
}

impl CpfRunOptions {
    pub fn validate(&self) -> Result<(), String> {
        self.cpf.validate()?;
        if !self.base_lambda.is_finite() || self.base_lambda <= 0.0 {
            return Err("CpfRunOptions.base_lambda must be finite and positive".into());
        }
        Ok(())
    }
}

/// Full result returned by [`super::CpfStudy::run`].
#[derive(Clone, Debug)]
pub struct CpfStudyReport {
    pub points: Vec<CpfPointRecord>,
    pub nose: Option<CpfNose>,
    pub bifurcation: BifurcationType,
    pub termination: CpfTermination,
    pub stats: CpfStats,
}

impl Default for CpfStudyReport {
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

impl CpfStudyReport {
    pub fn passed_nose(&self) -> bool {
        self.termination == CpfTermination::NosePassed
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

/// Object-safe solver kernel trait installed into a `CpfStudy` SubApp by a plugin.
pub trait CpfKernel: Send + Sync {
    /// Solve the initial operating point at fixed `loading = base_lambda`.
    fn solve_base_point(
        &mut self,
        base_lambda: f64,
        tol: f64,
        max_iter: usize,
        factorizations: &mut usize,
        resolves: &mut usize,
    ) -> Result<usize, String>;

    /// Snapshot full internal solver state (voltages, active sets, promotions) for rollback.
    fn save_checkpoint(&mut self);

    /// Restore the last saved checkpoint after step rejection.
    fn rollback_checkpoint(&mut self);

    /// Mark the current active set as the accepted reference (for detecting newly clamped buses).
    fn commit_accepted_point(&mut self);

    /// Read canonical physical coordinates at the current state.
    fn coords(&self) -> ContinuationCoords;

    /// Advance internal state along `tangent` by effective arc-length `step` and return the
    /// predicted canonical coordinates (after any physical box clamping on auxiliary controls).
    fn apply_prediction(&mut self, tangent: &ContinuationCoords, step: f64) -> ContinuationCoords;

    /// Compute the unit manifold tangent at the current operating point.
    fn compute_tangent(
        &mut self,
        prev_tangent: Option<&ContinuationCoords>,
        track_spectral: bool,
        factorizations: &mut usize,
        resolves: &mut usize,
    ) -> Result<TangentOutput, String>;

    /// Run hyperplane-intersection Newton corrector from the current predicted state.
    fn run_corrector(
        &mut self,
        pred: &ContinuationCoords,
        tangent: &ContinuationCoords,
        tol: f64,
        max_iter: usize,
        factorizations: &mut usize,
        resolves: &mut usize,
    ) -> Result<CorrectorOutcome, ()>;

    /// Probe whether the current point sits against a sharp Limit-Induced Bifurcation (LIB) corner
    /// and, if confirmed, switch to the post-limit active set and return the descending tangent.
    fn try_turn_lib_corner(
        &mut self,
        pre_tangent: &ContinuationCoords,
        probe_step: f64,
        track_spectral: bool,
        factorizations: &mut usize,
        resolves: &mut usize,
    ) -> Option<LibCornerOutput> {
        let _ = (
            pre_tangent,
            probe_step,
            track_spectral,
            factorizations,
            resolves,
        );
        None
    }

    /// Export the current accepted state as a [`CpfPointRecord`].
    fn extract_point(
        &self,
        corr_iters: usize,
        t_lambda: f64,
        sigma_min_j0: Option<f64>,
        sigma_min_s: Option<f64>,
    ) -> CpfPointRecord;
}

/// Bevy `Resource` holding the active [`CpfKernel`] inside a `CpfStudy` SubApp.
/// Plugins install or replace this resource in `Plugin::build`.
#[derive(Resource)]
pub struct CpfKernelRes(pub Box<dyn CpfKernel>);
