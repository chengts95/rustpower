//! Data structures and source-World extraction for the bordered Schur-complement
//! Q-limit and remote voltage control SubApp solver.

use std::collections::HashSet;
use std::time::Duration;

use bevy_ecs::prelude::*;
use nalgebra::DVector;
use nalgebra_sparse::CscMatrix;
use num_complex::Complex64;

use crate::basic::{
    ecs::{elements::*, powerflow::systems::PowerFlowMat},
    jacobian_cache::mirror_positions,
    sparse::utils::permute_csc_to_csc_local_sort,
};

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

/// Solver options for bordered Schur-complement Q-limit and remote voltage control.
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
    /// Enable adaptive one-shot private re-partitioning when active local Q-limited
    /// PV buses exceed `k*(n0) = min(promote_k_cap, floor(promote_z_budget_bytes / (8 * n0)))`.
    /// Any promoted bus that subsequently releases back to PV is handled seamlessly
    /// via a 1-nonzero RVC-style border port without another symbolic rebuild.
    pub enable_adaptive_promotion: bool,
    /// Upper cap `k_cap` on pure-Schur local Q-limit border size before private promotion.
    pub promote_k_cap: usize,
    /// Small-grid relative state-dimension fraction `rho` (floored at 12) for promotion.
    pub promote_k_frac: f64,
    /// Maximum number of bounded private promotions per solve (for secondary cascades).
    pub max_promotions: usize,
    /// L3 memory budget `M_budget` (bytes) for the dense sensitivity basis `Z`.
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

    /// Adaptive Schur-vs-promotion crossover:
    /// `k*(n0) = min(k_cap, max(12, floor(rho * n0)), max(8, floor(M_budget / (8 * n0))))`.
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

/// Per-phase wall-clock timing breakdown of one bordered Schur-complement solve.
#[derive(Clone, Copy, Debug, Default)]
pub struct QlimTimings {
    /// Time spent evaluating `S_calc`, `F0`, `J0`, and border `(U, W^T, C)`.
    pub assemble: Duration,
    /// Time spent in base `J0` factorization + base RHS solve (`Solve::solve`).
    pub factor: Duration,
    /// Time spent in bordered multi-RHS / single-RHS solves (`J0 Z = U`).
    pub resolve: Duration,
    /// Time spent assembling `S = C - W^T Z`, dense `k x k` LU, and step recovery.
    pub schur: Duration,
    /// Time spent in adaptive private re-partitioning (`permute_csc_to_csc_local_sort`,
    /// `JacobianCache`, `mirror_positions`) when `k_local > k*(n0)`.
    pub promote: Duration,
}

/// Result of one bordered Schur-complement Q-limit / remote-voltage solve.
#[derive(Clone, Debug, Default, Resource)]
pub struct QlimReport {
    pub converged: bool,
    pub iterations: usize,
    pub factorizations: usize,
    pub extra_resolves: usize,
    pub max_residual: f64,
    pub max_border_size: usize,
    /// Number of persistently saturated local PV buses promoted into the private
    /// PQ partition when `k_local > k*(n0)` (0 when pure Schur stays below threshold).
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

/// Immutable baseline snapshot extracted from an initialized source [`World`].
///
/// The source `World` is never mutated. When remote voltage control groups are
/// specified, participating generator buses are placed in the PQ partition of this
/// private baseline so their terminal voltage is free and their reactive injection
/// enters cleanly as a 1-nonzero border column.
#[derive(Clone, Resource)]
pub struct SharedQlimBaseline {
    pub(crate) y_bus: CscMatrix<Complex64>,
    pub(crate) s_bus: DVector<Complex64>,
    pub(crate) v_bus_init: DVector<Complex64>,
    pub(crate) npv: usize,
    pub(crate) npq: usize,
    pub(crate) to_perm: Vec<usize>,
    pub(crate) from_perm: Vec<usize>,
    pub(crate) mirror: Vec<usize>,
    pub(crate) sbase: f64,
    pub(crate) local_pv: Vec<LocalPvSpec>,
    pub(crate) remote_groups: Vec<PreparedRemoteGroup>,
}

impl SharedQlimBaseline {
    /// Build an immutable QLim/RVC baseline directly from a frozen [`crate::cpf::CpfBaseline`]
    /// without re-querying the source `World` (used by `AugmentedBorderPlugin` inside `CpfStudy`).
    pub fn from_cpf_baseline(
        cpf_base: &crate::cpf::CpfBaseline,
        remote_groups: &[RemoteVoltageGroup],
    ) -> Result<Self, String> {
        let base_mat = &cpf_base.mat;
        let sbase = cpf_base.sbase;
        let merged_index = |i: usize| cpf_base.merged_index(i);
        let bus_limits: Vec<Option<BusQLimits>> = cpf_base
            .bus_q_limits
            .iter()
            .map(|opt| {
                opt.map(|l| BusQLimits {
                    min_pu: l.min_pu,
                    max_pu: l.max_pu,
                })
            })
            .collect();
        Self::from_parts(
            base_mat.clone(),
            sbase,
            &bus_limits,
            &cpf_base.q_fixed_orig,
            remote_groups,
            &merged_index,
        )
    }

    /// Extract an immutable numerical baseline from an initialized source `World`.
    pub fn from_world(
        world: &mut World,
        remote_groups: &[RemoteVoltageGroup],
    ) -> Result<Self, String> {
        let base_mat = world
            .get_resource::<PowerFlowMat>()
            .ok_or("initialize the power-flow model before preparing QLim SubApp")?
            .clone();
        let sbase = world
            .get_resource::<PFCommonData>()
            .ok_or("QLim SubApp requires PFCommonData")?
            .sbase;
        let node_agg = world.get_resource::<NodeAggRes>().cloned();
        let merged_index = |i: usize| node_agg.as_ref().map_or(i, |a| a.original_to_merged[i]);
        let n_bus = base_mat.v_bus_init.len();

        let (bus_limits, q_fixed_orig) =
            collect_bus_q_limits_and_fixed(world, n_bus, sbase, &merged_index);
        Self::from_parts(
            base_mat,
            sbase,
            &bus_limits,
            &q_fixed_orig,
            remote_groups,
            &merged_index,
        )
    }

    fn from_parts(
        base_mat: PowerFlowMat,
        sbase: f64,
        bus_limits: &[Option<BusQLimits>],
        q_fixed_orig: &[f64],
        remote_groups: &[RemoteVoltageGroup],
        merged_index: &impl Fn(usize) -> usize,
    ) -> Result<Self, String> {
        let n_bus = base_mat.v_bus_init.len();
        let remote_gen_buses =
            validate_remote_groups(remote_groups, n_bus, &base_mat, merged_index)?;

        let need_repartition = remote_gen_buses
            .iter()
            .any(|&orig| base_mat.to_perm[orig] >= base_mat.npq);

        let (y_bus, s_bus, v_bus_init, npq, npv, to_perm, from_perm) = if !need_repartition {
            (
                base_mat.y_bus,
                base_mat.s_bus,
                base_mat.v_bus_init,
                base_mat.npq,
                base_mat.npv,
                base_mat.to_perm,
                base_mat.from_perm,
            )
        } else {
            let p = repartition_pvs_to_pq(
                &base_mat.y_bus,
                &base_mat.s_bus,
                &base_mat.v_bus_init,
                base_mat.npq,
                base_mat.npv,
                &base_mat.from_perm,
                |perm| remote_gen_buses.contains(&base_mat.from_perm[perm]),
            );
            (
                p.y_bus,
                p.s_bus,
                p.v_bus_init,
                p.npq,
                p.npv,
                p.to_perm,
                p.from_perm,
            )
        };

        for grp in remote_groups {
            let target = merged_index(grp.target_bus_index);
            let target_perm = to_perm[target];
            if target_perm >= npq && target_perm < npq + npv {
                return Err(format!(
                    "remote voltage control target bus {target} is already a local PV bus (conflicting voltage control)"
                ));
            }
        }

        let mirror = mirror_positions(&y_bus);
        let local_pv: Vec<LocalPvSpec> = (npq..npq + npv)
            .map(|perm_bus| {
                let orig_bus = from_perm[perm_bus];
                let lim = bus_limits[orig_bus].unwrap_or(BusQLimits {
                    min_pu: f64::NEG_INFINITY,
                    max_pu: f64::INFINITY,
                });
                LocalPvSpec {
                    perm_bus,
                    orig_bus,
                    v_set_pu: v_bus_init[perm_bus].norm(),
                    q_fixed_pu: q_fixed_orig[orig_bus],
                    q_min_pu: lim.min_pu,
                    q_max_pu: lim.max_pu,
                    b_scale: diag_b_scale(&y_bus, perm_bus),
                }
            })
            .collect();

        let mut s_bus = s_bus;
        let prepared_remote = build_prepared_remote_groups(
            remote_groups,
            &y_bus,
            &to_perm,
            q_fixed_orig,
            &mut s_bus,
            merged_index,
        );

        Ok(Self {
            y_bus,
            s_bus,
            v_bus_init,
            npv,
            npq,
            to_perm,
            from_perm,
            mirror,
            sbase,
            local_pv,
            remote_groups: prepared_remote,
        })
    }

    pub fn num_buses(&self) -> usize {
        self.v_bus_init.len()
    }

    pub fn num_local_pv(&self) -> usize {
        self.local_pv.len()
    }

    pub fn num_remote_groups(&self) -> usize {
        self.remote_groups.len()
    }

    pub fn perm_index(&self, orig_bus: usize) -> usize {
        self.to_perm[orig_bus]
    }

    /// Build a private re-partitioned baseline where the selected local PV buses
    /// (`promote_local[i] == true`) are absorbed into the `PQ` partition so their
    /// voltage magnitudes live directly inside `J0`. Returns the new baseline,
    /// the promoted bus specs (with updated `perm_bus < npq_new`), and the
    /// permutation mapping `rel_from[new_perm] = old_perm`.
    pub(crate) fn with_promoted_local_pvs(
        &self,
        promote_local: &[bool],
    ) -> (SharedQlimBaseline, Vec<LocalPvSpec>, Vec<usize>) {
        let p = repartition_pvs_to_pq(
            &self.y_bus,
            &self.s_bus,
            &self.v_bus_init,
            self.npq,
            self.npv,
            &self.from_perm,
            |perm| promote_local[perm - self.npq],
        );
        let mirror_new = mirror_positions(&p.y_bus);

        let mut remaining_local_pv = Vec::with_capacity(p.npv);
        let mut promoted_specs = Vec::with_capacity(self.npv - p.npv);
        for (local_idx, spec) in self.local_pv.iter().enumerate() {
            let mut updated = *spec;
            updated.perm_bus = p.rel_to[spec.perm_bus];
            if promote_local[local_idx] {
                promoted_specs.push(updated);
            } else {
                remaining_local_pv.push(updated);
            }
        }

        let remote_new = self
            .remote_groups
            .iter()
            .map(|grp| {
                let mut g = grp.clone();
                g.target_perm_bus = p.rel_to[grp.target_perm_bus];
                for m in &mut g.members {
                    m.perm_bus = p.rel_to[m.perm_bus];
                }
                g
            })
            .collect();

        let promoted_base = SharedQlimBaseline {
            y_bus: p.y_bus,
            s_bus: p.s_bus,
            v_bus_init: p.v_bus_init,
            npv: p.npv,
            npq: p.npq,
            to_perm: p.to_perm,
            from_perm: p.from_perm,
            mirror: mirror_new,
            sbase: self.sbase,
            local_pv: remaining_local_pv,
            remote_groups: remote_new,
        };
        (promoted_base, promoted_specs, p.rel_from)
    }
}

struct RepartitionedGrid {
    y_bus: CscMatrix<Complex64>,
    s_bus: DVector<Complex64>,
    v_bus_init: DVector<Complex64>,
    npq: usize,
    npv: usize,
    to_perm: Vec<usize>,
    from_perm: Vec<usize>,
    rel_from: Vec<usize>,
    rel_to: Vec<usize>,
}

/// Move a selected subset of `PV` buses (`perm in npq..npq+npv`) into the `PQ`
/// partition via `permute_csc_to_csc_local_sort`, preserving relative order.
fn repartition_pvs_to_pq(
    y_bus: &CscMatrix<Complex64>,
    s_bus: &DVector<Complex64>,
    v_bus_init: &DVector<Complex64>,
    npq: usize,
    npv: usize,
    from_perm: &[usize],
    move_to_pq: impl Fn(usize) -> bool,
) -> RepartitionedGrid {
    let n_bus = y_bus.ncols();
    let n_active = npq + npv;
    let mut old_pq = Vec::with_capacity(n_active);
    let mut old_pv = Vec::with_capacity(npv);
    old_pq.extend(0..npq);
    for perm in npq..n_active {
        if move_to_pq(perm) {
            old_pq.push(perm);
        } else {
            old_pv.push(perm);
        }
    }
    let new_npq = old_pq.len();
    let new_npv = old_pv.len();
    let mut rel_from = Vec::with_capacity(n_bus);
    rel_from.extend_from_slice(&old_pq);
    rel_from.extend_from_slice(&old_pv);
    rel_from.extend(n_active..n_bus);

    let mut rel_to = vec![0usize; n_bus];
    for (new_p, &old_p) in rel_from.iter().enumerate() {
        rel_to[old_p] = new_p;
    }

    let y_new = permute_csc_to_csc_local_sort(y_bus, &rel_from, &rel_to);
    let mut s_new = DVector::zeros(n_bus);
    let mut v_new = DVector::zeros(n_bus);
    let mut from_new = vec![0usize; n_bus];
    let mut to_new = vec![0usize; n_bus];
    for (new_p, &old_p) in rel_from.iter().enumerate() {
        s_new[new_p] = s_bus[old_p];
        v_new[new_p] = v_bus_init[old_p];
        let orig = from_perm[old_p];
        from_new[new_p] = orig;
        to_new[orig] = new_p;
    }
    RepartitionedGrid {
        y_bus: y_new,
        s_bus: s_new,
        v_bus_init: v_new,
        npq: new_npq,
        npv: new_npv,
        to_perm: to_new,
        from_perm: from_new,
        rel_from,
        rel_to,
    }
}

fn diag_b_scale(y_bus: &CscMatrix<Complex64>, perm_bus: usize) -> f64 {
    let cp = y_bus.col_offsets();
    let ri = y_bus.row_indices();
    let vals = y_bus.values();
    for p in cp[perm_bus]..cp[perm_bus + 1] {
        if ri[p] == perm_bus {
            return vals[p].im.abs().max(1.0);
        }
    }
    1.0
}

fn collect_bus_q_limits_and_fixed(
    world: &mut World,
    n_bus: usize,
    sbase: f64,
    merged_index: &impl Fn(usize) -> usize,
) -> (Vec<Option<BusQLimits>>, Vec<f64>) {
    let mut bus_limits: Vec<Option<BusQLimits>> = vec![None; n_bus];
    let mut q_fixed_orig = vec![0.0; n_bus];
    {
        let mut gen_q = world.query_filtered::<(
            &TargetBusMatrixIndex,
            Option<&PQLim>,
        ), (With<TargetPMW>, With<TargetVmPu>, Without<OutOfService>)>();
        for (bus, lim) in gen_q.iter(world) {
            let idx = merged_index(bus.0);
            if idx >= n_bus {
                continue;
            }
            let (min_mvar, max_mvar) =
                lim.map_or((f64::NEG_INFINITY, f64::INFINITY), |l| (l.q.min, l.q.max));
            let entry = bus_limits[idx].get_or_insert(BusQLimits {
                min_pu: 0.0,
                max_pu: 0.0,
            });
            entry.min_pu += min_mvar / sbase;
            entry.max_pu += max_mvar / sbase;
        }
    }
    {
        let mut inj_q = world.query::<(&BusMatrixIndex, &SBusInjPu)>();
        for (idx, s) in inj_q.iter(world) {
            let b = merged_index(idx.0);
            if b < n_bus {
                q_fixed_orig[b] += s.0.im;
            }
        }
    }
    (bus_limits, q_fixed_orig)
}

fn validate_remote_groups(
    remote_groups: &[RemoteVoltageGroup],
    n_bus: usize,
    base_mat: &PowerFlowMat,
    merged_index: &impl Fn(usize) -> usize,
) -> Result<HashSet<usize>, String> {
    let base_n_active = base_mat.npq + base_mat.npv;
    let mut remote_gen_buses = HashSet::new();
    let mut seen_targets = HashSet::new();
    for (g_idx, grp) in remote_groups.iter().enumerate() {
        if grp.members.is_empty() {
            return Err(format!("remote voltage group {g_idx} has no members"));
        }
        if !grp.v_set_pu.is_finite() || grp.v_set_pu <= 0.0 {
            return Err(format!(
                "remote voltage group {g_idx} has invalid v_set_pu={}",
                grp.v_set_pu
            ));
        }
        let target = merged_index(grp.target_bus_index);
        if target >= n_bus {
            return Err(format!(
                "remote voltage group {g_idx} target bus {target} out of range ({n_bus})"
            ));
        }
        if base_mat.to_perm[target] >= base_n_active {
            return Err(format!(
                "slack bus {target} cannot be regulated by a remote voltage control group"
            ));
        }
        if !seen_targets.insert(target) {
            return Err(format!(
                "conflicting remote voltage control groups regulating the same bus {target}"
            ));
        }
        let alpha_sum: f64 = grp.members.iter().map(|m| m.alpha).sum();
        if !alpha_sum.is_finite() || alpha_sum <= 0.0 {
            return Err(format!(
                "remote voltage group {g_idx} participation factors must sum to a positive value"
            ));
        }
        for m in &grp.members {
            if !m.alpha.is_finite() || m.alpha <= 0.0 {
                return Err(format!(
                    "remote voltage group {g_idx} member {} has non-positive alpha={}",
                    m.bus_index, m.alpha
                ));
            }
            if m.q_min_pu > m.q_max_pu {
                return Err(format!(
                    "remote voltage group {g_idx} member {} has q_min_pu > q_max_pu",
                    m.bus_index
                ));
            }
            let mb = merged_index(m.bus_index);
            if mb >= n_bus {
                return Err(format!(
                    "remote voltage group {g_idx} member bus {mb} out of range ({n_bus})"
                ));
            }
            if base_mat.to_perm[mb] >= base_n_active {
                return Err(format!(
                    "slack bus {mb} cannot be used as a remote voltage control generator"
                ));
            }
            if !remote_gen_buses.insert(mb) {
                return Err(format!(
                    "generator bus {mb} cannot participate in multiple remote voltage groups"
                ));
            }
        }
    }
    Ok(remote_gen_buses)
}

fn build_prepared_remote_groups(
    remote_groups: &[RemoteVoltageGroup],
    y_bus: &CscMatrix<Complex64>,
    to_perm: &[usize],
    q_fixed_orig: &[f64],
    s_bus: &mut DVector<Complex64>,
    merged_index: &impl Fn(usize) -> usize,
) -> Vec<PreparedRemoteGroup> {
    remote_groups
        .iter()
        .map(|grp| {
            let target_orig = merged_index(grp.target_bus_index);
            let target_perm = to_perm[target_orig];
            let alpha_sum: f64 = grp.members.iter().map(|m| m.alpha).sum();
            let mut members = Vec::with_capacity(grp.members.len());
            let mut lambda_min = f64::INFINITY;
            let mut lambda_max = f64::NEG_INFINITY;
            for m in &grp.members {
                let orig = merged_index(m.bus_index);
                let perm = to_perm[orig];
                s_bus[perm].im = q_fixed_orig[orig];
                let alpha = m.alpha / alpha_sum;
                let default_q0 = if m.q_min_pu.is_finite() && m.q_max_pu.is_finite() {
                    0.5 * (m.q_min_pu + m.q_max_pu)
                } else {
                    0.0
                };
                let q0_pu = m.q0_pu.unwrap_or(default_q0).clamp(m.q_min_pu, m.q_max_pu);
                let l_min = if m.q_min_pu.is_finite() {
                    (m.q_min_pu - q0_pu) / alpha
                } else {
                    f64::NEG_INFINITY
                };
                let l_max = if m.q_max_pu.is_finite() {
                    (m.q_max_pu - q0_pu) / alpha
                } else {
                    f64::INFINITY
                };
                lambda_min = lambda_min.min(l_min);
                lambda_max = lambda_max.max(l_max);
                members.push(PreparedRemoteMember {
                    perm_bus: perm,
                    orig_bus: orig,
                    alpha,
                    q0_pu,
                    q_min_pu: m.q_min_pu,
                    q_max_pu: m.q_max_pu,
                });
            }
            PreparedRemoteGroup {
                target_perm_bus: target_perm,
                target_orig_bus: target_orig,
                v_set_pu: grp.v_set_pu,
                members,
                lambda_min,
                lambda_max,
                b_scale: diag_b_scale(y_bus, target_perm),
            }
        })
        .collect()
}
