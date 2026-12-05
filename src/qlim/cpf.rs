//! Options and report types for unified Box-MCP Continuation Power Flow with Q-limits and RVC.
//!
//! Execution is provided by [`crate::kron_ecs::AugmentedStudy::run_cpf`] and
//! [`crate::kron_ecs::KronCpfKernel`].

use nalgebra::DVector;
use num_complex::Complex64;

use crate::cpf::{CpfNose, CpfOptions, CpfPoint, CpfReport, CpfStats, CpfTermination};

pub use crate::cpf::BifurcationType;

use super::model::RemoteGroupStatus;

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
    /// Smallest singular value of the `k x k` Schur complement `S` (when `track_spectral` and `k > 0`).
    pub sigma_min_s: Option<f64>,
    /// Actual voltage magnitudes at each configured RVC target bus (in group order).
    pub rvc_v_actual: Vec<f64>,
    /// Status of each configured RVC group at this operating point.
    pub rvc_status: Vec<RemoteGroupStatus>,
}

/// Full report returned by [`crate::kron_ecs::AugmentedStudy::run_cpf`].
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
