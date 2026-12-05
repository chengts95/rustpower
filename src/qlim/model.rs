//! Shared configuration, limit specifications, and result report types for augmented
//! Q-limit and coordinated remote voltage control studies.

use std::time::Duration;

use bevy_ecs::prelude::*;
use nalgebra::DVector;
use num_complex::Complex64;

/// Reactive-power bounds for a bus or generator, in per-unit on `sbase`.
#[derive(Clone, Copy, Debug)]
pub struct BusQLimits {
    pub min_pu: f64,
    pub max_pu: f64,
}

/// One participating generator in a coordinated remote voltage regulation group.
///
/// The generator reactive output is parameterized as
/// `Q_i(lambda) = clip(q0_pu + alpha * lambda, q_min_pu, q_max_pu)`.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct RemoteVoltageMember {
    /// Physical (original) bus matrix index of the generator bus.
    pub bus_index: usize,
    /// Positive reactive-power participation factor (normalized across the group).
    pub alpha: f64,
    /// Optional reference reactive power in p.u. Clamped into `[q_min_pu, q_max_pu]`.
    pub q0_pu: Option<f64>,
    /// Lower reactive limit in p.u.
    pub q_min_pu: f64,
    /// Upper reactive limit in p.u.
    pub q_max_pu: f64,
}

/// Coordinated remote voltage regulation specification (supports 1 or more generators).
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct RemoteVoltageGroup {
    /// Physical (original) bus matrix index of the regulated remote bus.
    pub target_bus_index: usize,
    /// Desired target voltage magnitude in p.u.
    pub v_set_pu: f64,
    /// Participating generators sharing reactive output for this target bus.
    pub members: Vec<RemoteVoltageMember>,
}

/// ECS resource storing configured or imported remote voltage regulation groups
/// for seamless archival alongside the network topology.
#[derive(Resource, Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct RemoteVoltageGroups(pub Vec<RemoteVoltageGroup>);

/// Solver options for augmented Q-limit and coordinated remote voltage control.
#[derive(Clone, Copy, Debug)]
pub struct QlimOptions {
    /// Infinity-norm convergence tolerance for power balance and complementarity residuals.
    pub tol: f64,
    /// Maximum outer Newton iterations.
    pub max_iter: usize,
    /// Dimensionless scaling factor for the box-MCP `mid` complementarity function.
    /// For local PV buses, `gamma_g = gamma_scale * max(1.0, |B_gg|)`.
    pub gamma_scale: f64,
    /// Enforce local PV generator reactive-power limits (`Qmin <= Q_g <= Qmax`).
    pub enable_local_qlim: bool,
    /// Allow previously clamped local PV buses to release back to PV when reactive demand recedes.
    pub allow_pv_release: bool,
    /// Activate local PV Q-limit switching once base mismatch `||F0||_inf` drops below this threshold
    /// (prevents clamping spurious flat-start reactive spikes before angles settle).
    pub qlim_activation_tol: f64,
    /// Small regularization added to the dense `k x k` Schur complement only if singular.
    pub schur_damping: f64,
    /// Use batched multi-RHS triangular solves (`Solve::resolve_multi`) for `J0 * Z = U`.
    pub use_multi_rhs: bool,
    /// Use the zero-copy wavefront-masked fused dual-sparse Schur kernel (`S = C - X^T Y`)
    /// when supported by the sparse solver backend.
    pub use_fused_schur: bool,
    /// Target L2/L3 cache strip size (bytes) for cache-blocked multi-RHS solves
    /// `b(n0) = clip(floor(M_strip / (8 * n0)), 4, 64)`.
    pub multi_rhs_strip_bytes: usize,
    /// Legacy option retained for API compatibility.
    pub enable_adaptive_promotion: bool,
    /// Legacy option retained for API compatibility.
    pub promote_k_cap: usize,
    /// Legacy option retained for API compatibility.
    pub promote_k_frac: f64,
    /// Legacy option retained for API compatibility.
    pub max_promotions: usize,
    /// Legacy option retained for API compatibility.
    pub promote_z_budget_bytes: usize,
}

impl Default for QlimOptions {
    fn default() -> Self {
        Self {
            tol: 1e-6,
            max_iter: 50,
            gamma_scale: 1.0,
            enable_local_qlim: true,
            allow_pv_release: true,
            qlim_activation_tol: 0.5,
            schur_damping: 1e-10,
            use_multi_rhs: true,
            use_fused_schur: true,
            multi_rhs_strip_bytes: 4 * 1024 * 1024,
            enable_adaptive_promotion: false,
            promote_k_cap: 32,
            promote_k_frac: 0.0625,
            max_promotions: 4,
            promote_z_budget_bytes: 6 * 1024 * 1024,
        }
    }
}

impl QlimOptions {
    /// Cache-aware multi-RHS strip width `b(n0) = clip(floor(M_strip / (8 * n0)), 4, 64)`.
    #[inline]
    pub fn strip_width(&self, n_state: usize) -> usize {
        let col_bytes = (8 * n_state).max(1);
        (self.multi_rhs_strip_bytes / col_bytes).clamp(4, 64)
    }

    /// Adaptive Schur-vs-promotion crossover threshold helper.
    #[inline]
    pub fn promote_threshold(&self, n_state: usize) -> usize {
        let col_bytes = (8 * n_state).max(1);
        let l3_cap = (self.promote_z_budget_bytes / col_bytes).max(8);
        let rel_cap = (((n_state as f64) * self.promote_k_frac).floor() as usize).max(12);
        self.promote_k_cap.min(rel_cap).min(l3_cap)
    }

    pub fn validate(&self) -> Result<(), String> {
        if !self.tol.is_finite() || self.tol <= 0.0 {
            return Err("QlimOptions.tol must be finite and positive".into());
        }
        if self.max_iter == 0 {
            return Err("QlimOptions.max_iter must be positive".into());
        }
        if !self.gamma_scale.is_finite() || self.gamma_scale <= 0.0 {
            return Err("QlimOptions.gamma_scale must be finite and positive".into());
        }
        Ok(())
    }
}

/// Per-PV-bus reactive limit metadata in the private permuted bus ordering.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LocalPvSpec {
    /// Permuted bus index in `npq..n_active`.
    pub perm_bus: usize,
    /// Original (merged) bus index.
    pub orig_bus: usize,
    pub v_set_pu: f64,
    pub q_fixed_pu: f64,
    pub q_min_pu: f64,
    pub q_max_pu: f64,
    /// Natural susceptance scale `max(1.0, |Im(Y_kk)|)` for oscillation-free box-MCP switching.
    pub b_scale: f64,
}

#[derive(Clone, Debug)]
pub(crate) struct PreparedRemoteMember {
    /// Permuted bus index (guaranteed `< npq` in the private baseline).
    pub perm_bus: usize,
    pub orig_bus: usize,
    pub alpha: f64,
    pub q0_pu: f64,
    pub q_min_pu: f64,
    pub q_max_pu: f64,
}

impl PreparedRemoteMember {
    #[inline]
    pub fn q_at(&self, lambda: f64) -> f64 {
        (self.q0_pu + self.alpha * lambda).clamp(self.q_min_pu, self.q_max_pu)
    }

    #[inline]
    pub fn is_unsaturated(&self, lambda: f64, eps: f64) -> bool {
        let raw = self.q0_pu + self.alpha * lambda;
        raw > self.q_min_pu + eps && raw < self.q_max_pu - eps
    }
}

#[derive(Clone, Debug)]
pub(crate) struct PreparedRemoteGroup {
    pub target_perm_bus: usize,
    pub target_orig_bus: usize,
    pub v_set_pu: f64,
    pub members: Vec<PreparedRemoteMember>,
    pub lambda_min: f64,
    pub lambda_max: f64,
    pub b_scale: f64,
}

/// Final per-bus reactive-control status reported after solving.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BusQStatus {
    Pq,
    Pv,
    QMin,
    QMax,
    RemoteControlledGen,
    Slack,
}

/// Final status of a coordinated remote voltage regulation group.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RemoteGroupStatus {
    Regulating,
    AllAtQMin,
    AllAtQMax,
    Conflicting,
}

/// Per-group summary for remote voltage control.
#[derive(Clone, Debug)]
pub struct RemoteGroupResult {
    pub target_bus_index: usize,
    pub v_set_pu: f64,
    pub v_actual_pu: f64,
    pub lambda: f64,
    pub status: RemoteGroupStatus,
    /// `(bus_index, q_gen_pu)` for each participating generator.
    pub member_q_pu: Vec<(usize, f64)>,
}

/// Per-phase wall-clock timing breakdown of one augmented solve.
#[derive(Clone, Copy, Debug, Default)]
pub struct QlimTimings {
    /// Time spent evaluating `S_calc`, `F0`, `J0`, and plugin channels.
    pub assemble: Duration,
    /// Time spent in sparse factorization + base RHS solve (`Solve::solve`).
    pub factor: Duration,
    /// Time spent in bordered multi-RHS / single-RHS solves (`J0 Z = U`).
    pub resolve: Duration,
    /// Time spent assembling `S = C - W^T Z`, dense `k x k` LU, and step recovery.
    pub schur: Duration,
    /// Legacy timing slot (0 in `kron_ecs`).
    pub promote: Duration,
}

/// Result of one augmented Q-limit / remote-voltage solve.
#[derive(Clone, Debug, Default, Resource)]
pub struct QlimReport {
    pub converged: bool,
    pub iterations: usize,
    pub factorizations: usize,
    pub extra_resolves: usize,
    pub max_residual: f64,
    pub max_border_size: usize,
    pub promoted_buses: usize,
    /// Converged complex bus voltages in original (physical) bus order.
    pub voltage: DVector<Complex64>,
    /// Final per-bus status in original bus order.
    pub bus_status: Vec<BusQStatus>,
    /// Final reactive-power injection (`Im(S_calc) - Q_fixed`, in MVar) in original bus order.
    pub bus_q_gen_mvar: Vec<f64>,
    /// Results for every configured remote voltage control group.
    pub remote_groups: Vec<RemoteGroupResult>,
    pub timings: QlimTimings,
    pub elapsed: Duration,
    pub error: Option<String>,
}
