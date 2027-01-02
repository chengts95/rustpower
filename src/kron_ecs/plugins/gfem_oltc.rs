//! Standalone GFEM Discrete OLTC Transformer plugin (`GfemOltcPlugin`) and unified RVC
//! discrete coordination driver ([`solve_with_gfem_oltc`]).
//!
//! Architecture (`Y_base` in immutable `y_host` + dynamic `Delta_Y(k)` in GFEM):
//! - Regular passive transformers remain untouched in `HostGrid::y_host`.
//! - Every network evaluation uses strictly **real physical integer tap positions**
//!   `k in [tap_min, tap_max]` (zero fictitious continuous tap relaxation).
//! - **Unified RVC Group Model**: OLTC transformers are physical actuators ([`OltcActuator`] +
//!   [`OltcState`]); voltage control targets live strictly on [`OltcGroup`] entities (one target
//!   deadband `[v_min_pu, v_max_pu]` per controlled voltage, shared by `1..m` actuators).
//! - **Rectangular First-Order Sensitivity Predictor**: reuses the already-factored bordered
//!   linear system (`0` symbolic rebuilds, `0` extra factorizations) to compute the rectangular
//!   matrix `H in R^{n_group x n_actuator}` where `H[g, j]` is the linearized closed-loop voltage
//!   response of group `g` to an adjacent physical tap step of actuator `j`.
//!   Note: `H` is strictly a **first-order linear candidate generator**, NOT a nonlinear
//!   feasibility certificate; every chosen integer combination is verified by full nonlinear SSN.
//! - **Joint Integer Feasibility & Minimum-Action Coordination**: directly solves the joint
//!   linearized integer constraint `V_min - V <= H * (k' - k) <= V_max - V`, `k' in A <= Z^m`
//!   (respecting `Synchronized` coupling and `max_tap_spread` rules, minimizing `sum c_j |k'_j - k_j^committed|`)
//!   without square-matrix LU or per-device diagonal rounding.
//! - **Honest Termination Semantics**: distinguishes nonlinear-verified feasible outcomes
//!   (`Hold`, `Stepped`), exhaustively verified infeasibility (`CertifiedInfeasible`), and
//!   unproven termination (`Unresolved`).

use std::collections::{HashMap, HashSet};
use std::time::Instant;

use bevy_app::{App, Plugin};
use bevy_ecs::prelude::*;
use nalgebra::DMatrix;
use num_complex::Complex64;

use crate::basic::ecs::elements::TransformerDevice;
use crate::basic::solver::Solve;

use super::super::{
    contract::{
        BorderTable, DofOwnershipTable, HostCommand, HostGrid, HostSolveOptions, HostState,
        PortStampTable, PreSet, SolverPre, SolverReset, SolverRollback, SolverSaveCheckpoint,
        SolverValidate, ValidateSet,
    },
    host::{HostSolveReport, KronHost},
    kernel::{MatrixWorkspace, assemble_host_jacobian_pure},
    math::{DenseCols, TwoPortAdmittance, TwoPortLinearization},
};
use super::delta_branch::{
    DELTA_BRANCH_EPS, emit_delta_branch_channel_b, max_abs_two_port_y,
    stamp_delta_branch_channel_a, sub_two_port_y, two_port_from_transformer,
};

/// Physical admittance model of an OLTC actuator as a function of real integer tap `k`.
#[derive(Clone, Debug)]
pub enum OltcTapModel {
    /// Standard [`TransformerDevice`] reusing `closed_transformer_patch` (preserves HV/LV tap
    /// side, LV `z_scale = tap_factor^2`, magnetizing branch, parallel count, and `step_degree`).
    Transformer(TransformerDevice),
    /// Ideal voltage-gain tap `t(k)` toward `to_bus` followed by fixed series impedance `r_pu + j x_pu`
    /// (in system per-unit on `sbase`), defined by an explicit `(tap_id, gain)` table.
    /// Admittance matrix: `y11 = t^2 * y_s`, `y12 = y21 = -t * y_s`, `y22 = y_s`.
    SeriesGainTable {
        r_pu: f64,
        x_pu: f64,
        /// Sorted list of `(physical_tap_id, voltage_gain_t)` pairs.
        table: Vec<(i32, f64)>,
    },
}

impl OltcTapModel {
    /// Evaluate exact system per-unit `2 x 2` admittance at physical integer tap `tap`.
    pub fn y_at_tap(&self, tap: i32, sbase: f64) -> TwoPortAdmittance {
        match self {
            Self::Transformer(base) => {
                let mut dev = base.clone();
                if let Some(ref mut tc) = dev.tap {
                    tc.pos = Some(tap as f64);
                }
                two_port_from_transformer(&dev, sbase)
            }
            Self::SeriesGainTable { r_pu, x_pu, table } => {
                let t = table
                    .iter()
                    .find(|&&(k, _)| k == tap)
                    .map(|&(_, g)| g)
                    .unwrap_or(1.0);
                let y_s = Complex64::new(1.0, 0.0) / Complex64::new(*r_pu, *x_pu);
                TwoPortAdmittance {
                    y_gg: y_s * (t * t),
                    y_gs: -y_s * t,
                    y_sg: -y_s * t,
                    y_ss: y_s,
                }
            }
        }
    }

    /// Physical integer tap bounds `(tap_min, tap_max)` inferred from the model.
    pub fn tap_bounds(&self) -> (i32, i32) {
        match self {
            Self::Transformer(dev) => dev.tap.as_ref().map_or((-10, 10), |t| {
                (
                    t.min.unwrap_or(-10.0).round() as i32,
                    t.max.unwrap_or(10.0).round() as i32,
                )
            }),
            Self::SeriesGainTable { table, .. } => {
                let lo = table.iter().map(|&(k, _)| k).min().unwrap_or(0);
                let hi = table.iter().map(|&(k, _)| k).max().unwrap_or(0);
                (lo, hi)
            }
        }
    }
}

/// Coordination policy governing how actuators inside one [`OltcGroup`] may move together.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OltcGroupPolicy {
    /// Actuators may step independently, optionally bounded by `max_tap_spread` (`|k_a - k_b| <= spread`).
    #[default]
    Independent,
    /// Actuators may step independently subject to a maximum pairwise tap difference `max_spread >= 0`.
    IndependentWithSpread { max_spread: i32 },
    /// Operating rule requiring synchronized tap motion: all actuators in the group share a single
    /// integer delta `k_j = k_j^ref + delta` (eliminating unsynchronized combinations from `A`).
    Synchronized,
}

/// Verified outcome status of an [`OltcGroup`] after [`solve_with_gfem_oltc`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum OltcGroupStatus {
    /// Monitored voltage already within `[v_min_pu, v_max_pu]` with zero tap moves.
    #[default]
    Hold,
    /// Nonlinear SSN verified that the group's monitored voltage is inside `[v_min_pu, v_max_pu]`.
    Feasible { v_pu: f64 },
    /// Exhaustively checked every allowed integer combination in `A` on the nonlinear network
    /// and confirmed none satisfies `[v_min_pu, v_max_pu]`.
    CertifiedInfeasible { best_v_pu: f64 },
    /// Search terminated (budget exhausted or cycle hit) without exhaustive infeasibility proof.
    Unresolved { best_v_pu: f64 },
    /// No enabled actuators in the group.
    Locked,
}

/// Static GFEM OLTC physical actuator component (`Case`-side, attached to a transformer entity).
///
/// Notice: this component carries **no voltage target**; targets belong exclusively to [`OltcGroup`].
#[derive(Component, Clone, Debug)]
pub struct OltcActuator {
    /// Original bus index of the HV (`from`) terminal.
    pub from_bus: usize,
    /// Original bus index of the LV (`to`) terminal.
    pub to_bus: usize,
    /// Inclusive minimum physical integer tap position.
    pub tap_min: i32,
    /// Inclusive maximum physical integer tap position.
    pub tap_max: i32,
    /// Positive action cost weight `c_j > 0` per tap step (default `1.0`).
    pub step_cost: f64,
    pub in_service: bool,
    /// When `false`, actuator stays locked at `OltcState::committed_tap` (still stamps `Delta_Y`).
    pub enabled: bool,
    /// Physical admittance model `Y(k)`.
    pub model: OltcTapModel,
    /// Baseline `2 x 2` admittance (p.u. on `grid.sbase`) already baked into `HostGrid::y_host`.
    /// Set to `TwoPortAdmittance::default()` if the transformer is NOT in `y_host`.
    pub y_base_pu: TwoPortAdmittance,
}

impl OltcActuator {
    /// Create an actuator overlaying a baseline [`TransformerDevice`] already in `HostGrid::y_host`.
    pub fn overlaying_host_transformer(
        from_bus: usize,
        to_bus: usize,
        base_device: TransformerDevice,
        sbase: f64,
    ) -> Self {
        let model = OltcTapModel::Transformer(base_device.clone());
        let (tap_min, tap_max) = model.tap_bounds();
        let y_base_pu = two_port_from_transformer(&base_device, sbase);
        Self {
            from_bus,
            to_bus,
            tap_min,
            tap_max,
            step_cost: 1.0,
            in_service: true,
            enabled: true,
            model,
            y_base_pu,
        }
    }

    /// Create an actuator overlaying a baseline `SeriesGainTable` branch already in `HostGrid::y_host`
    /// at `base_tap`.
    pub fn overlaying_gain_table(
        from_bus: usize,
        to_bus: usize,
        r_pu: f64,
        x_pu: f64,
        table: Vec<(i32, f64)>,
        base_tap: i32,
        sbase: f64,
    ) -> Self {
        let model = OltcTapModel::SeriesGainTable { r_pu, x_pu, table };
        let (tap_min, tap_max) = model.tap_bounds();
        let y_base_pu = model.y_at_tap(base_tap, sbase);
        Self {
            from_bus,
            to_bus,
            tap_min,
            tap_max,
            step_cost: 1.0,
            in_service: true,
            enabled: true,
            model,
            y_base_pu,
        }
    }

    #[inline]
    pub fn y_at_tap(&self, tap: i32, sbase: f64) -> TwoPortAdmittance {
        self.model.y_at_tap(tap, sbase)
    }
}

/// Mutable ECS state component (`State`-side memory) attached to each [`OltcActuator`] entity.
#[derive(Component, Clone, Debug, Default)]
pub struct OltcState {
    /// Persisted committed physical integer tap position (memory across solves / time steps).
    pub committed_tap: i32,
    /// Active real physical integer tap position currently evaluated by SSN.
    pub active_tap: i32,

    // Per-iteration cached linearization for Channel B emission.
    last_perm_from: usize,
    last_perm_to: usize,
    last_has_delta: bool,
    last_lin_delta: TwoPortLinearization,
    checkpoint_tap: i32,
}

impl OltcState {
    /// Create a new [`OltcState`] initialized at physical integer tap `initial_tap`.
    pub fn new(initial_tap: i32) -> Self {
        Self {
            committed_tap: initial_tap,
            active_tap: initial_tap,
            checkpoint_tap: initial_tap,
            ..Default::default()
        }
    }
}

/// Unified RVC voltage-control group entity: ONE monitored voltage target + `1..m` OLTC actuators.
#[derive(Component, Clone, Debug)]
pub struct OltcGroup {
    /// Original bus index whose voltage magnitude is regulated (local or remote).
    pub monitored_bus: usize,
    /// Lower deadband voltage bound (p.u.).
    pub v_min_pu: f64,
    /// Upper deadband voltage bound (p.u.).
    pub v_max_pu: f64,
    /// Entities carrying [`OltcActuator`] + [`OltcState`] that share this voltage target.
    pub actuators: Vec<Entity>,
    /// Allowed joint tap coordination policy (`Independent`, `IndependentWithSpread`, `Synchronized`).
    pub policy: OltcGroupPolicy,
    /// Latest monitored bus voltage magnitude (p.u.).
    pub last_v_mon_pu: f64,
    /// Verified outcome status from the latest [`solve_with_gfem_oltc`] call.
    pub status: OltcGroupStatus,
}

impl OltcGroup {
    pub fn new(
        monitored_bus: usize,
        v_min_pu: f64,
        v_max_pu: f64,
        actuators: Vec<Entity>,
        policy: OltcGroupPolicy,
    ) -> Self {
        Self {
            monitored_bus,
            v_min_pu,
            v_max_pu,
            actuators,
            policy,
            last_v_mon_pu: 1.0,
            status: OltcGroupStatus::Hold,
        }
    }

    #[inline]
    pub fn deadband_violation(&self, v_pu: f64) -> f64 {
        if v_pu < self.v_min_pu {
            self.v_min_pu - v_pu
        } else if v_pu > self.v_max_pu {
            v_pu - self.v_max_pu
        } else {
            0.0
        }
    }
}

/// Convenience helper: spawn a single OLTC actuator + its dedicated 1-actuator [`OltcGroup`].
#[allow(clippy::too_many_arguments)]
pub fn spawn_single_oltc(
    world: &mut World,
    from_bus: usize,
    to_bus: usize,
    monitored_bus: usize,
    base_device: TransformerDevice,
    sbase: f64,
    initial_tap: i32,
    v_min_pu: f64,
    v_max_pu: f64,
) -> (Entity, Entity) {
    let act = world
        .spawn((
            OltcActuator::overlaying_host_transformer(from_bus, to_bus, base_device, sbase),
            OltcState::new(initial_tap),
        ))
        .id();
    let grp = world
        .spawn(OltcGroup::new(
            monitored_bus,
            v_min_pu,
            v_max_pu,
            vec![act],
            OltcGroupPolicy::Independent,
        ))
        .id();
    (act, grp)
}

/// Options controlling [`solve_with_gfem_oltc`].
#[derive(Clone, Copy, Debug)]
pub struct OltcSolveOptions {
    /// Continuous residual threshold below which a sensitivity-guided discrete tap jump is triggered.
    /// Default: `1e-2` (typically reached in 2 Newton iterations).
    pub switch_tol: f64,
    /// Maximum discrete candidate trials within one solve.
    pub max_tap_switches: usize,
    /// Numerical tolerance on deadband endpoints `[v_min_pu - tol, v_max_pu + tol]`.
    pub deadband_tol: f64,
    /// Maximum node visits inside the linearized joint integer branch-and-bound candidate generator.
    pub max_branch_and_bound_nodes: usize,
    /// Maximum size of allowed discrete space `|A|` for automatic exhaustive nonlinear certification
    /// when the linearized predictor finds no feasible candidate.
    pub max_exhaustive_certify_size: usize,
}

impl Default for OltcSolveOptions {
    fn default() -> Self {
        Self {
            switch_tol: 1e-2,
            max_tap_switches: 12,
            deadband_tol: 1e-9,
            max_branch_and_bound_nodes: 20_000,
            max_exhaustive_certify_size: 32,
        }
    }
}

/// Overall discrete coordination status returned by [`solve_with_gfem_oltc`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OltcSolveStatus {
    /// All groups satisfied their deadbands at the initial committed taps (0 moves).
    Hold,
    /// Nonlinear SSN verified a feasible real integer tap vector satisfying all groups.
    Feasible,
    /// Exhaustively verified every allowed combination in `A` on the nonlinear network: no feasible solution exists.
    CertifiedInfeasible,
    /// Stopped without finding a feasible solution AND without exhaustive proof of infeasibility.
    Unresolved,
    /// Continuous nonlinear AC solver failed to converge.
    SolverFailed,
}

/// Summary report returned by [`solve_with_gfem_oltc`].
#[derive(Clone, Debug)]
pub struct OltcSolveReport {
    pub host: HostSolveReport,
    pub status: OltcSolveStatus,
    /// Number of discrete integer tap transitions evaluated during the solve.
    pub tap_switches: usize,
    /// Number of batched rectangular sensitivity backsolves executed (`0` extra factorizations each).
    pub sensitivity_solves: usize,
    /// Number of distinct real integer tap combinations evaluated on the nonlinear network.
    pub nonlinear_candidates_tested: usize,
    /// True iff converged AND every active group is within its voltage deadband.
    pub all_in_deadband: bool,
    /// Worst deadband violation across all active groups (0.0 when `all_in_deadband`).
    pub max_deadband_violation: f64,
    /// Best verified real integer tap per actuator (in deterministic actuator order).
    pub final_taps: Vec<(Entity, i32)>,
}

/// Bevy plugin registering standalone GFEM discrete OLTC actuators on [`KronHost`].
#[derive(Default)]
pub struct GfemOltcPlugin;

impl Plugin for GfemOltcPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(
            SolverValidate,
            oltc_claim_dofs_system.in_set(ValidateSet::ClaimDofs),
        )
        .add_systems(SolverReset, oltc_reset_system)
        .add_systems(SolverSaveCheckpoint, oltc_save_checkpoint_system)
        .add_systems(SolverRollback, oltc_rollback_system)
        .add_systems(
            SolverPre,
            (
                oltc_condense_channel_a_system.in_set(PreSet::Condense1Port),
                oltc_emit_channel_b_system.in_set(PreSet::EmitBorders),
            ),
        );
    }
}

fn oltc_claim_dofs_system(mut dofs: ResMut<DofOwnershipTable>, q: Query<&OltcActuator>) {
    for act in q.iter() {
        if !act.in_service {
            continue;
        }
        if act.from_bus < dofs.bits.len() {
            dofs.set(act.from_bus, DofOwnershipTable::EXTERNAL_PORT);
        }
        if act.to_bus < dofs.bits.len() {
            dofs.set(act.to_bus, DofOwnershipTable::EXTERNAL_PORT);
        }
    }
}

fn oltc_reset_system(mut q: Query<(&OltcActuator, &mut OltcState)>) {
    for (act, mut st) in q.iter_mut() {
        st.active_tap = st.committed_tap.clamp(act.tap_min, act.tap_max);
    }
}

fn oltc_save_checkpoint_system(mut q: Query<&mut OltcState>) {
    for mut st in q.iter_mut() {
        st.checkpoint_tap = st.active_tap;
    }
}

fn oltc_rollback_system(mut q: Query<&mut OltcState>) {
    for mut st in q.iter_mut() {
        st.active_tap = st.checkpoint_tap;
    }
}

fn oltc_condense_channel_a_system(
    grid: Res<HostGrid>,
    mut host_state: ResMut<HostState>,
    mut ports: ResMut<PortStampTable>,
    mut q: Query<(&OltcActuator, &mut OltcState)>,
) {
    let sbase = grid.sbase.max(1e-12);
    for (act, mut st) in q.iter_mut() {
        st.last_has_delta = false;
        if !act.in_service {
            continue;
        }
        let p_i = grid
            .orig_to_host_perm
            .get(act.from_bus)
            .copied()
            .unwrap_or(usize::MAX);
        let p_j = grid
            .orig_to_host_perm
            .get(act.to_bus)
            .copied()
            .unwrap_or(usize::MAX);
        if p_i >= grid.n_host || p_j >= grid.n_host {
            host_state.last_error = Some(format!(
                "OltcActuator buses ({}, {}) not found in HostGrid",
                act.from_bus, act.to_bus
            ));
            return;
        }

        st.last_perm_from = p_i;
        st.last_perm_to = p_j;

        let tap = st.active_tap.clamp(act.tap_min, act.tap_max);
        let y_act = act.y_at_tap(tap, sbase);
        let dy = sub_two_port_y(y_act, act.y_base_pu);
        if max_abs_two_port_y(dy) > DELTA_BRANCH_EPS {
            let lin_delta = dy.linearize(
                host_state.v[p_i],
                host_state.v_m[p_i],
                host_state.inv_vmag[p_i],
                host_state.v[p_j],
                host_state.v_m[p_j],
                host_state.inv_vmag[p_j],
            );
            stamp_delta_branch_channel_a(&mut ports, p_i, p_j, &lin_delta);
            st.last_lin_delta = lin_delta;
            st.last_has_delta = true;
        }
    }
}

fn oltc_emit_channel_b_system(
    grid: Res<HostGrid>,
    ports: Res<PortStampTable>,
    mut border: ResMut<BorderTable>,
    q: Query<(&OltcActuator, &OltcState)>,
) {
    for (act, st) in q.iter() {
        if !act.in_service || !st.last_has_delta {
            continue;
        }
        emit_delta_branch_channel_b(
            &grid,
            &ports,
            &mut border,
            st.last_perm_from,
            st.last_perm_to,
            &st.last_lin_delta,
        );
    }
}

// ============================================================================
// Unified RVC Group Coordination Layer (n_group x n_actuator)
// ============================================================================

#[derive(Clone, Debug)]
struct ActuatorSlot {
    entity: Entity,
    p_i: usize,
    p_j: usize,
    tap_min: i32,
    tap_max: i32,
    step_cost: f64,
    committed_tap: i32,
}

#[derive(Clone, Debug)]
struct GroupSlot {
    entity: Entity,
    p_mon: usize,
    v_min: f64,
    v_max: f64,
    policy: OltcGroupPolicy,
    /// Indices into `actuators: &[ActuatorSlot]`.
    member_indices: Vec<usize>,
}

/// Reduced integer decision variable (`1` variable per `Synchronized` group, or `1` per independent actuator).
#[derive(Clone, Debug)]
struct DecisionVar {
    /// Actuator indices controlled by this integer variable (len > 1 for Synchronized group).
    actuator_indices: Vec<usize>,
    /// Reference tap of each controlled actuator at `delta = 0` (taken from `committed_tap`).
    ref_taps: Vec<i32>,
    /// Inclusive allowable integer range `[delta_min, delta_max]` of `delta = k_j - ref_tap_j`.
    delta_min: i32,
    delta_max: i32,
    /// Total cost per unit `|delta|` (`sum_{j in var} c_j`).
    cost_per_step: f64,
}

/// Collect active RVC groups and deduplicated enabled actuators in deterministic order.
fn collect_rvc_problem(world: &mut World) -> (Vec<GroupSlot>, Vec<ActuatorSlot>) {
    let orig_to_perm = world.resource::<HostGrid>().orig_to_host_perm.clone();
    let n_host = world.resource::<HostGrid>().n_host;

    let mut raw_groups: Vec<(Entity, usize, f64, f64, OltcGroupPolicy, Vec<Entity>)> = Vec::new();
    {
        let mut qg = world.query::<(Entity, &OltcGroup)>();
        for (entity, g) in qg.iter(world) {
            let p_mon = orig_to_perm
                .get(g.monitored_bus)
                .copied()
                .unwrap_or(usize::MAX);
            if p_mon < n_host {
                raw_groups.push((
                    entity,
                    p_mon,
                    g.v_min_pu,
                    g.v_max_pu,
                    g.policy,
                    g.actuators.clone(),
                ));
            }
        }
    }
    raw_groups.sort_by_key(|g| g.0);

    let mut act_map: HashMap<Entity, usize> = HashMap::new();
    let mut actuators: Vec<ActuatorSlot> = Vec::new();
    let mut groups: Vec<GroupSlot> = Vec::new();

    for (g_ent, p_mon, v_min, v_max, policy, member_ents) in raw_groups {
        let mut member_indices = Vec::new();
        for a_ent in member_ents {
            let Some(act) = world.get::<OltcActuator>(a_ent) else {
                continue;
            };
            let Some(st) = world.get::<OltcState>(a_ent) else {
                continue;
            };
            if !act.in_service || !act.enabled {
                continue;
            }
            let p_i = orig_to_perm
                .get(act.from_bus)
                .copied()
                .unwrap_or(usize::MAX);
            let p_j = orig_to_perm.get(act.to_bus).copied().unwrap_or(usize::MAX);
            if p_i >= n_host || p_j >= n_host {
                continue;
            }
            let idx = if let Some(&existing) = act_map.get(&a_ent) {
                existing
            } else {
                let new_idx = actuators.len();
                act_map.insert(a_ent, new_idx);
                actuators.push(ActuatorSlot {
                    entity: a_ent,
                    p_i,
                    p_j,
                    tap_min: act.tap_min,
                    tap_max: act.tap_max,
                    step_cost: act.step_cost.max(1e-9),
                    committed_tap: st.committed_tap.clamp(act.tap_min, act.tap_max),
                });
                new_idx
            };
            if !member_indices.contains(&idx) {
                member_indices.push(idx);
            }
        }
        if !member_indices.is_empty() {
            groups.push(GroupSlot {
                entity: g_ent,
                p_mon,
                v_min,
                v_max,
                policy,
                member_indices,
            });
        }
    }

    (groups, actuators)
}

/// Build compressed integer decision variables respecting `Synchronized` and `IndependentWithSpread` rules.
fn build_decision_vars(groups: &[GroupSlot], actuators: &[ActuatorSlot]) -> Vec<DecisionVar> {
    let mut assigned = vec![false; actuators.len()];
    let mut vars = Vec::new();

    // 1. Synchronized groups collapse into one shared integer variable `delta`.
    for g in groups {
        if g.policy != OltcGroupPolicy::Synchronized {
            continue;
        }
        let members: Vec<usize> = g
            .member_indices
            .iter()
            .copied()
            .filter(|&j| !assigned[j])
            .collect();
        if members.is_empty() {
            continue;
        }
        let mut d_min = i32::MIN;
        let mut d_max = i32::MAX;
        let mut ref_taps = Vec::with_capacity(members.len());
        let mut cost = 0.0;
        for &j in &members {
            assigned[j] = true;
            let a = &actuators[j];
            ref_taps.push(a.committed_tap);
            d_min = d_min.max(a.tap_min - a.committed_tap);
            d_max = d_max.min(a.tap_max - a.committed_tap);
            cost += a.step_cost;
        }
        vars.push(DecisionVar {
            actuator_indices: members,
            ref_taps,
            delta_min: d_min,
            delta_max: d_max,
            cost_per_step: cost,
        });
    }

    // 2. Remaining independent actuators each own one integer variable `delta_j = k_j - committed_j`.
    for g in groups {
        for &j in &g.member_indices {
            if assigned[j] {
                continue;
            }
            assigned[j] = true;
            let a = &actuators[j];
            vars.push(DecisionVar {
                actuator_indices: vec![j],
                ref_taps: vec![a.committed_tap],
                delta_min: a.tap_min - a.committed_tap,
                delta_max: a.tap_max - a.committed_tap,
                cost_per_step: a.step_cost,
            });
        }
    }

    vars
}

/// Check whether a candidate actuator tap vector satisfies every group's structural constraints `A`.
fn satisfies_group_rules(groups: &[GroupSlot], actuators: &[ActuatorSlot], taps: &[i32]) -> bool {
    for (j, a) in actuators.iter().enumerate() {
        if taps[j] < a.tap_min || taps[j] > a.tap_max {
            return false;
        }
    }
    for g in groups {
        match g.policy {
            OltcGroupPolicy::Independent => {}
            OltcGroupPolicy::IndependentWithSpread { max_spread } => {
                let lo = g.member_indices.iter().map(|&j| taps[j]).min().unwrap_or(0);
                let hi = g.member_indices.iter().map(|&j| taps[j]).max().unwrap_or(0);
                if hi - lo > max_spread {
                    return false;
                }
            }
            OltcGroupPolicy::Synchronized => {
                if let Some(&first) = g.member_indices.first() {
                    let d0 = taps[first] - actuators[first].committed_tap;
                    for &j in &g.member_indices[1..] {
                        if taps[j] - actuators[j].committed_tap != d0 {
                            return false;
                        }
                    }
                }
            }
        }
    }
    true
}

/// Compute exact total cardinality of the allowed discrete space `|A|` if it does not exceed `cap`.
fn enumerate_allowed_space_if_small(
    groups: &[GroupSlot],
    actuators: &[ActuatorSlot],
    vars: &[DecisionVar],
    cap: usize,
) -> Option<Vec<Vec<i32>>> {
    let mut prod: usize = 1;
    for v in vars {
        if v.delta_max < v.delta_min {
            return Some(Vec::new());
        }
        let span = (v.delta_max - v.delta_min + 1) as usize;
        prod = prod.saturating_mul(span);
        if prod > cap * 4 {
            return None;
        }
    }
    let mut out = Vec::new();
    let mut cur = vec![0_i32; actuators.len()];
    fn dfs(
        idx: usize,
        vars: &[DecisionVar],
        groups: &[GroupSlot],
        actuators: &[ActuatorSlot],
        cur: &mut [i32],
        out: &mut Vec<Vec<i32>>,
        cap: usize,
    ) -> bool {
        if idx == vars.len() {
            if satisfies_group_rules(groups, actuators, cur) {
                if out.len() >= cap {
                    return false;
                }
                out.push(cur.to_vec());
            }
            return true;
        }
        let v = &vars[idx];
        for d in v.delta_min..=v.delta_max {
            for (&a_idx, &ref_t) in v.actuator_indices.iter().zip(v.ref_taps.iter()) {
                cur[a_idx] = ref_t + d;
            }
            if !dfs(idx + 1, vars, groups, actuators, cur, out, cap) {
                return false;
            }
        }
        true
    }
    if dfs(0, vars, groups, actuators, &mut cur, &mut out, cap) {
        Some(out)
    } else {
        None
    }
}

/// Compute the rectangular first-order linearized sensitivity matrix
/// `H in R^{n_group x n_actuator}` (`H[g, j] = d|V_mon_g| / dk_j` from adjacent-tap residual delta
/// `-C J^{-1} [F(x, k_j + s_j) - F(x, k_j)] / s_j`), reusing the factored bordered linear solver.
fn compute_rectangular_sensitivity_predictor<S: Solve + Default + Send + Sync + 'static>(
    host: &mut KronHost<S>,
    groups: &[GroupSlot],
    actuators: &[ActuatorSlot],
    cur_taps: &[i32],
    opts: &HostSolveOptions,
    need_factor: bool,
) -> Result<DMatrix<f64>, String> {
    let n_grp = groups.len();
    let n_act = actuators.len();
    let sbase = host.grid().sbase.max(1e-12);
    let n_state = host.grid().n_state();
    let n_active = host.grid().n_active();
    let npq = host.grid().npq;

    // 1. Exact adjacent-tap branch residual differences at fixed state `x`.
    let mut step_signs = vec![1.0_f64; n_act];
    let mut ds_cols: Vec<((usize, Complex64), (usize, Complex64))> = Vec::with_capacity(n_act);
    for (j, act_slot) in actuators.iter().enumerate() {
        let k_cur = cur_taps[j];
        let k_probe = if k_cur < act_slot.tap_max {
            step_signs[j] = 1.0;
            k_cur + 1
        } else if k_cur > act_slot.tap_min {
            step_signs[j] = -1.0;
            k_cur - 1
        } else {
            step_signs[j] = 1.0;
            k_cur
        };
        let act = host.world().get::<OltcActuator>(act_slot.entity).unwrap();
        let dy_step = sub_two_port_y(act.y_at_tap(k_probe, sbase), act.y_at_tap(k_cur, sbase));
        let st = host.state();
        let lin_step = dy_step.linearize(
            st.v[act_slot.p_i],
            st.v_m[act_slot.p_i],
            st.inv_vmag[act_slot.p_i],
            st.v[act_slot.p_j],
            st.v_m[act_slot.p_j],
            st.inv_vmag[act_slot.p_j],
        );
        ds_cols.push(((act_slot.p_i, lin_step.s_g), (act_slot.p_j, lin_step.s_s)));
    }

    // 2. Single batched multi-RHS backsolve (`n_act` columns, `0` extra factorizations when fresh).
    let k_border = host.world().resource::<BorderTable>().len();
    let mut rhs_0 = DenseCols::default();
    let mut rhs_u = DenseCols::default();
    rhs_0.resize_zero(n_state, n_act);
    rhs_u.resize_zero(k_border, n_act);

    {
        let ports = host.world().resource::<PortStampTable>();
        let border = host.world().resource::<BorderTable>();
        for (j, &((p_i, ds_i), (p_j, ds_j))) in ds_cols.iter().enumerate() {
            let col0 = rhs_0.col_mut(j);
            let colu = rhs_u.col_mut(j);
            for &(p, ds) in &[(p_i, ds_i), (p_j, ds_j)] {
                if p < n_active {
                    let mut dp = ds.re;
                    if let Some(pe) = ports.get_by_host(p)
                        && pe.kappa != 0.0
                    {
                        dp -= pe.kappa * ds.im;
                    }
                    col0[p] -= dp;
                    if p < npq {
                        col0[n_active + p] -= ds.im;
                    } else if let Some(vm_b) = border.vm_border_of(p) {
                        colu[vm_b] -= ds.im;
                    }
                } else if let Some(vm_b) = border.vm_border_of(p) {
                    colu[vm_b] -= ds.im;
                }
            }
        }
    }

    let mut solve_err = None;
    host.world_mut()
        .resource_scope(|world, grid: Mut<HostGrid>| {
            world.resource_scope(|world, ports: Mut<PortStampTable>| {
                world.resource_scope(|world, border: Mut<BorderTable>| {
                    world.resource_scope(|world, state: Mut<HostState>| {
                        let mut ws = world.resource_mut::<MatrixWorkspace<S>>();
                        if need_factor || !ws.symbolic_ready {
                            assemble_host_jacobian_pure(&grid, &ports, &state, &mut ws.j_values);
                            let mut dummy = vec![0.0; n_state];
                            if let Err(e) = ws.factor_and_solve(n_state, &mut dummy) {
                                solve_err = Some(e);
                                return;
                            }
                        }
                        if let Err(e) = ws.solve_bordered_multi_rhs(
                            n_state, &border, opts, false, &mut rhs_0, &mut rhs_u,
                        ) {
                            solve_err = Some(e);
                        }
                    });
                });
            });
        });
    if let Some(err) = solve_err {
        return Err(err);
    }

    // 3. Assemble rectangular `H[g, j]` (`n_group x n_actuator`).
    let border = host.world().resource::<BorderTable>();
    let mut h_mat = DMatrix::<f64>::zeros(n_grp, n_act);
    for j in 0..n_act {
        let col0 = rhs_0.col(j);
        let colu = rhs_u.col(j);
        let inv_s = 1.0 / step_signs[j];
        for (g, g_slot) in groups.iter().enumerate() {
            let dvm = if g_slot.p_mon < npq {
                col0[n_active + g_slot.p_mon]
            } else if let Some(vm_b) = border.vm_border_of(g_slot.p_mon) {
                colu[vm_b]
            } else {
                0.0
            };
            h_mat[(g, j)] = dvm * inv_s;
        }
    }
    Ok(h_mat)
}

/// Exact joint integer candidate generator for the linearized RVC inequality system:
/// ```text
///   min_{k' in A \ excluded}   sum_j c_j * |k'_j - k_j^committed|
///   subject to  V_min_g - V_g <= (H * (k' - k_cur))_g <= V_max_g - V_g   for all g
/// ```
///
/// - Uses direct 1D integer interval projection when the compressed decision space has dimension 1
///   (single actuator or single `Synchronized` group).
/// - Uses suffix-bounded exact branch-and-bound for multi-actuator / multi-group problems
///   (never forms a singular square matrix and never does diagonal divide-by-m rounding).
/// - Returns `Some((candidate_taps, predicted_feasible))`, or `None` if no unvisited candidate
///   remains within the search budget.
#[allow(clippy::too_many_arguments)]
fn select_joint_integer_candidate(
    groups: &[GroupSlot],
    actuators: &[ActuatorSlot],
    vars: &[DecisionVar],
    cur_taps: &[i32],
    v_mons: &[f64],
    h_mat: &DMatrix<f64>,
    excluded: &HashSet<Vec<i32>>,
    deadband_tol: f64,
    max_nodes: usize,
) -> Option<(Vec<i32>, bool)> {
    let n_grp = groups.len();
    let d = vars.len();
    if n_grp == 0 || d == 0 {
        return None;
    }

    // Build reduced sensitivity matrix `H_var in R^{n_grp x d}` and current variable values `cur_u`.
    let mut h_var = DMatrix::<f64>::zeros(n_grp, d);
    let mut cur_u = vec![0_i32; d];
    for (vi, v) in vars.iter().enumerate() {
        cur_u[vi] = cur_taps[v.actuator_indices[0]] - v.ref_taps[0];
        for g in 0..n_grp {
            let sum_h: f64 = v.actuator_indices.iter().map(|&j| h_mat[(g, j)]).sum();
            h_var[(g, vi)] = sum_h;
        }
    }

    // Fast exact 1D integer interval projection when `d == 1` (single actuator or Synchronized group).
    if d == 1 {
        let v0 = &vars[0];
        let mut lo = v0.delta_min;
        let mut hi = v0.delta_max;
        for (g, g_slot) in groups.iter().enumerate() {
            let h = h_var[(g, 0)];
            if h.abs() < 1e-12 {
                if v_mons[g] < g_slot.v_min - deadband_tol
                    || v_mons[g] > g_slot.v_max + deadband_tol
                {
                    lo = 1;
                    hi = 0; // empty
                }
                continue;
            }
            let d1 = (g_slot.v_min - deadband_tol - v_mons[g]) / h + (cur_u[0] as f64);
            let d2 = (g_slot.v_max + deadband_tol - v_mons[g]) / h + (cur_u[0] as f64);
            let (r_lo, r_hi) = if d1 <= d2 { (d1, d2) } else { (d2, d1) };
            lo = lo.max((r_lo - 1e-9).ceil() as i32);
            hi = hi.min((r_hi + 1e-9).floor() as i32);
        }

        // First look for minimum-|u| unvisited integer inside `[lo, hi]`.
        if lo <= hi {
            let mut best: Option<(i32, f64, Vec<i32>)> = None;
            for u in lo..=hi {
                let mut cand = cur_taps.to_vec();
                for (&a_idx, &ref_t) in v0.actuator_indices.iter().zip(v0.ref_taps.iter()) {
                    cand[a_idx] = ref_t + u;
                }
                if excluded.contains(&cand) || !satisfies_group_rules(groups, actuators, &cand) {
                    continue;
                }
                let center_err: f64 = groups
                    .iter()
                    .enumerate()
                    .map(|(g, gs)| {
                        let vp = v_mons[g] + h_var[(g, 0)] * ((u - cur_u[0]) as f64);
                        (vp - 0.5 * (gs.v_min + gs.v_max)).abs()
                    })
                    .fold(0.0_f64, f64::max);
                let replace = match &best {
                    None => true,
                    Some((bu, berr, _)) => {
                        u.abs() < bu.abs() || (u.abs() == bu.abs() && center_err < *berr - 1e-12)
                    }
                };
                if replace {
                    best = Some((u, center_err, cand));
                }
            }
            if let Some((_, _, cand)) = best {
                return Some((cand, true));
            }
        }

        // Otherwise pick the unvisited integer minimizing predicted max deadband violation.
        let mut best_near: Option<(f64, i32, Vec<i32>)> = None;
        for u in v0.delta_min..=v0.delta_max {
            let mut cand = cur_taps.to_vec();
            for (&a_idx, &ref_t) in v0.actuator_indices.iter().zip(v0.ref_taps.iter()) {
                cand[a_idx] = ref_t + u;
            }
            if excluded.contains(&cand) || !satisfies_group_rules(groups, actuators, &cand) {
                continue;
            }
            let viol = groups
                .iter()
                .enumerate()
                .map(|(g, gs)| {
                    let vp = v_mons[g] + h_var[(g, 0)] * ((u - cur_u[0]) as f64);
                    if vp < gs.v_min {
                        gs.v_min - vp
                    } else if vp > gs.v_max {
                        vp - gs.v_max
                    } else {
                        0.0
                    }
                })
                .fold(0.0_f64, f64::max);
            let replace = match &best_near {
                None => true,
                Some((bv, bu, _)) => {
                    viol < *bv - 1e-12 || ((viol - *bv).abs() <= 1e-12 && u.abs() < bu.abs())
                }
            };
            if replace {
                best_near = Some((viol, u, cand));
            }
        }
        return best_near.map(|(_, _, cand)| (cand, false));
    }

    // General multi-variable joint integer search (`d >= 2`) via suffix-bounded branch-and-bound.
    // Precompute suffix min/max attainable voltage shifts `sum_{k >= idx} h_var[g, k] * (u_k - cur_u[k])`.
    let mut suf_min = vec![vec![0.0_f64; n_grp]; d + 1];
    let mut suf_max = vec![vec![0.0_f64; n_grp]; d + 1];
    for idx in (0..d).rev() {
        let lo_du = (vars[idx].delta_min - cur_u[idx]) as f64;
        let hi_du = (vars[idx].delta_max - cur_u[idx]) as f64;
        for g in 0..n_grp {
            let h = h_var[(g, idx)];
            let (e_lo, e_hi) = if h >= 0.0 {
                (h * lo_du, h * hi_du)
            } else {
                (h * hi_du, h * lo_du)
            };
            suf_min[idx][g] = suf_min[idx + 1][g] + e_lo;
            suf_max[idx][g] = suf_max[idx + 1][g] + e_hi;
        }
    }

    // Precompute ordered candidate values per variable (sorted by `|u|` ascending so minimum-cost
    // integer combinations like (1,0) are explored BEFORE higher-cost ones like (1,1)).
    let var_orders: Vec<Vec<i32>> = vars
        .iter()
        .map(|v| {
            let mut vals: Vec<i32> = (v.delta_min..=v.delta_max).collect();
            vals.sort_by_key(|&u| (u.abs(), u));
            vals
        })
        .collect();

    struct BnbState<'a> {
        groups: &'a [GroupSlot],
        actuators: &'a [ActuatorSlot],
        vars: &'a [DecisionVar],
        cur_u: &'a [i32],
        h_var: &'a DMatrix<f64>,
        suf_min: &'a [Vec<f64>],
        suf_max: &'a [Vec<f64>],
        var_orders: &'a [Vec<i32>],
        excluded: &'a HashSet<Vec<i32>>,
        deadband_tol: f64,
        max_nodes: usize,
        nodes: usize,
        // Best feasible: (cost, spread, center_err, taps)
        best_feas: Option<(f64, i32, f64, Vec<i32>)>,
        // Best near-feasible fallback: (max_viol, cost, spread, taps)
        best_near: Option<(f64, f64, i32, Vec<i32>)>,
    }

    fn compute_max_spread(groups: &[GroupSlot], taps: &[i32]) -> i32 {
        groups
            .iter()
            .map(|g| {
                let lo = g.member_indices.iter().map(|&j| taps[j]).min().unwrap_or(0);
                let hi = g.member_indices.iter().map(|&j| taps[j]).max().unwrap_or(0);
                hi - lo
            })
            .max()
            .unwrap_or(0)
    }

    fn dfs_feasible(
        idx: usize,
        cost_so_far: f64,
        v_pred: &mut [f64],
        cand_taps: &mut [i32],
        st: &mut BnbState<'_>,
    ) {
        if st.nodes >= st.max_nodes {
            return;
        }
        st.nodes += 1;

        if let Some((best_c, _, _, _)) = st.best_feas
            && cost_so_far > best_c + 1e-12
        {
            return;
        }

        // Feasibility pruning using exact suffix bounds.
        for (g, gs) in st.groups.iter().enumerate() {
            if v_pred[g] + st.suf_max[idx][g] < gs.v_min - st.deadband_tol
                || v_pred[g] + st.suf_min[idx][g] > gs.v_max + st.deadband_tol
            {
                return;
            }
        }

        if idx == st.vars.len() {
            if !satisfies_group_rules(st.groups, st.actuators, cand_taps) {
                return;
            }
            if st.excluded.contains(cand_taps) {
                return;
            }
            let spread = compute_max_spread(st.groups, cand_taps);
            let center_err = st
                .groups
                .iter()
                .enumerate()
                .map(|(g, gs)| (v_pred[g] - 0.5 * (gs.v_min + gs.v_max)).abs())
                .fold(0.0_f64, f64::max);
            let replace = match &st.best_feas {
                None => true,
                Some((bc, bs, berr, _)) => {
                    cost_so_far < *bc - 1e-12
                        || ((cost_so_far - *bc).abs() <= 1e-12
                            && (spread < *bs || (spread == *bs && center_err < *berr - 1e-12)))
                }
            };
            if replace {
                st.best_feas = Some((cost_so_far, spread, center_err, cand_taps.to_vec()));
            }
            return;
        }

        let v = &st.vars[idx];
        let base_u = st.cur_u[idx];
        for &u in &st.var_orders[idx] {
            let next_cost = cost_so_far + v.cost_per_step * (u.abs() as f64);
            if let Some((best_c, _, _, _)) = st.best_feas
                && next_cost > best_c + 1e-12
            {
                break; // `var_orders` is sorted by |u| ascending!
            }
            let du = (u - base_u) as f64;
            for (&a_idx, &ref_t) in v.actuator_indices.iter().zip(v.ref_taps.iter()) {
                cand_taps[a_idx] = ref_t + u;
            }
            for g in 0..st.groups.len() {
                v_pred[g] += st.h_var[(g, idx)] * du;
            }
            dfs_feasible(idx + 1, next_cost, v_pred, cand_taps, st);
            for g in 0..st.groups.len() {
                v_pred[g] -= st.h_var[(g, idx)] * du;
            }
        }
    }

    fn dfs_min_violation(
        idx: usize,
        cost_so_far: f64,
        v_pred: &mut [f64],
        cand_taps: &mut [i32],
        st: &mut BnbState<'_>,
    ) {
        if st.nodes >= st.max_nodes {
            return;
        }
        st.nodes += 1;

        // Lower bound on final max deadband violation from suffix reachability.
        let mut lb_viol = 0.0_f64;
        for (g, gs) in st.groups.iter().enumerate() {
            let max_reach = v_pred[g] + st.suf_max[idx][g];
            let min_reach = v_pred[g] + st.suf_min[idx][g];
            if max_reach < gs.v_min {
                lb_viol = lb_viol.max(gs.v_min - max_reach);
            } else if min_reach > gs.v_max {
                lb_viol = lb_viol.max(min_reach - gs.v_max);
            }
        }
        if let Some((best_v, best_c, _, _)) = st.best_near
            && (lb_viol > best_v + 1e-12
                || ((lb_viol - best_v).abs() <= 1e-12 && cost_so_far > best_c + 1e-12))
        {
            return;
        }

        if idx == st.vars.len() {
            if !satisfies_group_rules(st.groups, st.actuators, cand_taps) {
                return;
            }
            if st.excluded.contains(cand_taps) {
                return;
            }
            let viol = st
                .groups
                .iter()
                .enumerate()
                .map(|(g, gs)| {
                    if v_pred[g] < gs.v_min {
                        gs.v_min - v_pred[g]
                    } else if v_pred[g] > gs.v_max {
                        v_pred[g] - gs.v_max
                    } else {
                        0.0
                    }
                })
                .fold(0.0_f64, f64::max);
            let spread = compute_max_spread(st.groups, cand_taps);
            let replace = match &st.best_near {
                None => true,
                Some((bv, bc, bs, _)) => {
                    viol < *bv - 1e-12
                        || ((viol - *bv).abs() <= 1e-12
                            && (cost_so_far < *bc - 1e-12
                                || ((cost_so_far - *bc).abs() <= 1e-12 && spread < *bs)))
                }
            };
            if replace {
                st.best_near = Some((viol, cost_so_far, spread, cand_taps.to_vec()));
            }
            return;
        }

        let v = &st.vars[idx];
        let base_u = st.cur_u[idx];
        for &u in &st.var_orders[idx] {
            let next_cost = cost_so_far + v.cost_per_step * (u.abs() as f64);
            let du = (u - base_u) as f64;
            for (&a_idx, &ref_t) in v.actuator_indices.iter().zip(v.ref_taps.iter()) {
                cand_taps[a_idx] = ref_t + u;
            }
            for g in 0..st.groups.len() {
                v_pred[g] += st.h_var[(g, idx)] * du;
            }
            dfs_min_violation(idx + 1, next_cost, v_pred, cand_taps, st);
            for g in 0..st.groups.len() {
                v_pred[g] -= st.h_var[(g, idx)] * du;
            }
        }
    }

    let mut st = BnbState {
        groups,
        actuators,
        vars,
        cur_u: &cur_u,
        h_var: &h_var,
        suf_min: &suf_min,
        suf_max: &suf_max,
        var_orders: &var_orders,
        excluded,
        deadband_tol,
        max_nodes,
        nodes: 0,
        best_feas: None,
        best_near: None,
    };

    let mut v_pred = v_mons.to_vec();
    let mut cand_taps = cur_taps.to_vec();
    dfs_feasible(0, 0.0, &mut v_pred, &mut cand_taps, &mut st);
    if let Some((_, _, _, taps)) = st.best_feas {
        return Some((taps, true));
    }

    // No linearized-feasible integer combination found: search for best unvisited near-feasible
    // candidate to test on the true nonlinear network (in case nonlinear curvature helps or for certification).
    st.nodes = 0;
    v_pred.copy_from_slice(v_mons);
    cand_taps.copy_from_slice(cur_taps);
    dfs_min_violation(0, 0.0, &mut v_pred, &mut cand_taps, &mut st);
    st.best_near.map(|(_, _, _, taps)| (taps, false))
}

/// Solve an AC power flow with standalone GFEM discrete OLTC RVC groups:
/// - Every network evaluation uses strictly real physical integer taps (`OltcState::active_tap`).
/// - Forms the rectangular `n_group x n_actuator` first-order sensitivity predictor by reusing
///   the already-factored bordered linear solver (`0` symbolic rebuilds).
/// - Solves the joint integer constraint `V_min - V <= H * Delta_k <= V_max - V`, `k + Delta_k in A`
///   minimizing action cost, then verifies every chosen integer candidate on the nonlinear AC network.
/// - Commits `OltcState::committed_tap` ONLY when all active groups are nonlinearly verified inside
///   their deadbands (leaves prior `committed_tap` intact on infeasible or unresolved runs).
pub fn solve_with_gfem_oltc<S: Solve + Default + Send + Sync + 'static>(
    host: &mut KronHost<S>,
    opts: &HostSolveOptions,
    oltc_opts: &OltcSolveOptions,
) -> OltcSolveReport {
    let started = Instant::now();
    *host.world_mut().resource_mut::<HostSolveOptions>() = *opts;
    host.world_mut()
        .resource_mut::<MatrixWorkspace<S>>()
        .reset_run_stats();

    if let Err(err) = host.ensure_compiled() {
        let rep = build_host_report(host, started, false, 0, f64::INFINITY, Some(err));
        return OltcSolveReport {
            host: rep,
            status: OltcSolveStatus::SolverFailed,
            tap_switches: 0,
            sensitivity_solves: 0,
            nonlinear_candidates_tested: 0,
            all_in_deadband: false,
            max_deadband_violation: f64::INFINITY,
            final_taps: Vec::new(),
        };
    }

    if opts.reset_voltages_before_solve {
        host.push_command(HostCommand::ResetVoltagesToInit);
    }
    host.flush_commands();
    if opts.reset_voltages_before_solve {
        host.world_mut().run_schedule(SolverReset);
    }
    if opts.init_with_dc
        && let Err(err) = host.dc_initialize()
    {
        let rep = build_host_report(host, started, false, 0, f64::INFINITY, Some(err));
        return OltcSolveReport {
            host: rep,
            status: OltcSolveStatus::SolverFailed,
            tap_switches: 0,
            sensitivity_solves: 0,
            nonlinear_candidates_tested: 0,
            all_in_deadband: false,
            max_deadband_violation: f64::INFINITY,
            final_taps: Vec::new(),
        };
    }

    let (groups, actuators) = collect_rvc_problem(host.world_mut());
    let vars = build_decision_vars(&groups, &actuators);
    let small_allowed_space = enumerate_allowed_space_if_small(
        &groups,
        &actuators,
        &vars,
        oltc_opts.max_exhaustive_certify_size,
    );
    let n_act = actuators.len();
    let n_grp = groups.len();

    let mut cur_taps: Vec<i32> = Vec::with_capacity(n_act);
    for act in &actuators {
        let mut st = host.world_mut().get_mut::<OltcState>(act.entity).unwrap();
        st.active_tap = act.committed_tap;
        cur_taps.push(act.committed_tap);
    }

    // Track candidates evaluated on the true nonlinear network:
    // `tested_nonlinear` maps `tap_vec -> (max_deadband_violation, l1_cost, v_mons)`
    let mut tested_nonlinear: HashMap<Vec<i32>, (f64, f64, Vec<f64>)> = HashMap::new();
    let mut excluded_candidates: HashSet<Vec<i32>> = HashSet::new();

    let mut tap_switches = 0usize;
    let mut sensitivity_solves = 0usize;
    let mut locked_switching = n_grp == 0 || n_act == 0;
    let mut has_fresh_factor = false;

    let mut converged = false;
    let mut iterations = 0usize;
    let mut max_mismatch = f64::INFINITY;
    let mut error = None;

    let max_total_iters = opts.max_iter + oltc_opts.max_tap_switches * 8;
    for iter in 0..max_total_iters {
        host.prepare_iteration(iter);
        host.run_pre();
        if let Some(pre_err) = host.world().resource::<HostState>().last_error.clone() {
            error = Some(pre_err);
            iterations = iter;
            break;
        }
        max_mismatch = host.assemble_residual();

        let v_mons: Vec<f64> = groups.iter().map(|g| host.state().v_m[g.p_mon]).collect();
        let max_viol = groups
            .iter()
            .zip(v_mons.iter())
            .map(|(g, &v)| {
                if v < g.v_min {
                    g.v_min - v
                } else if v > g.v_max {
                    v - g.v_max
                } else {
                    0.0
                }
            })
            .fold(0.0_f64, f64::max);

        let any_violated = max_viol > oltc_opts.deadband_tol;
        let force_continue = host.world().resource::<HostState>().force_continue;

        // Record converged nonlinear evaluation of `cur_taps`.
        if max_mismatch < opts.tol && !force_continue {
            let cost: f64 = actuators
                .iter()
                .zip(cur_taps.iter())
                .map(|(a, &k)| a.step_cost * ((k - a.committed_tap).abs() as f64))
                .sum();
            tested_nonlinear.insert(cur_taps.clone(), (max_viol, cost, v_mons.clone()));
            excluded_candidates.insert(cur_taps.clone());

            if !any_violated || locked_switching {
                converged = true;
                iterations = iter;
                break;
            }
        }

        // Trigger sensitivity-guided joint integer step once residual < switch_tol.
        if !locked_switching
            && any_violated
            && max_mismatch < oltc_opts.switch_tol
            && tap_switches < oltc_opts.max_tap_switches
        {
            // Remember this operating point so candidate generator proposes a NEW integer vector.
            excluded_candidates.insert(cur_taps.clone());
            // Also store an approximate nonlinear score if not yet converged to opts.tol
            tested_nonlinear.entry(cur_taps.clone()).or_insert_with(|| {
                let cost: f64 = actuators
                    .iter()
                    .zip(cur_taps.iter())
                    .map(|(a, &k)| a.step_cost * ((k - a.committed_tap).abs() as f64))
                    .sum();
                (max_viol, cost, v_mons.clone())
            });

            match compute_rectangular_sensitivity_predictor(
                host,
                &groups,
                &actuators,
                &cur_taps,
                opts,
                !has_fresh_factor,
            ) {
                Ok(h_mat) => {
                    sensitivity_solves += 1;
                    let proposed = select_joint_integer_candidate(
                        &groups,
                        &actuators,
                        &vars,
                        &cur_taps,
                        &v_mons,
                        &h_mat,
                        &excluded_candidates,
                        oltc_opts.deadband_tol,
                        oltc_opts.max_branch_and_bound_nodes,
                    );

                    // If linearized predictor proposed a candidate, switch to it and verify nonlinearly.
                    // If `proposed` returned a near-feasible candidate when the space is small, we
                    // still evaluate it on the nonlinear network (both to catch nonlinear feasibility
                    // and to allow exhaustive certification).
                    let next_opt = match proposed {
                        Some((cand, true)) => Some(cand),
                        Some((cand, false)) => {
                            // If space is small enough to certify exhaustively, test all remaining
                            // allowed points; otherwise test at most when violation could improve.
                            if small_allowed_space.is_some() || tap_switches < 2 {
                                Some(cand)
                            } else {
                                None
                            }
                        }
                        None => {
                            // If small allowed space has any untested combination left, test it to certify.
                            small_allowed_space.as_ref().and_then(|all| {
                                all.iter()
                                    .find(|c| !excluded_candidates.contains(*c))
                                    .cloned()
                            })
                        }
                    };

                    if let Some(next_taps) = next_opt {
                        for (j, act) in actuators.iter().enumerate() {
                            host.world_mut()
                                .get_mut::<OltcState>(act.entity)
                                .unwrap()
                                .active_tap = next_taps[j];
                        }
                        cur_taps = next_taps;
                        tap_switches += 1;
                        has_fresh_factor = false;
                        continue;
                    } else {
                        // No more unvisited candidates to try: select best nonlinearly-tested tap,
                        // lock switching, and finish full nonlinear convergence on it.
                        let best_taps = tested_nonlinear
                            .iter()
                            .min_by(|(_, a), (_, b)| {
                                a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1))
                            })
                            .map(|(k, _)| k.clone())
                            .unwrap_or_else(|| cur_taps.clone());
                        locked_switching = true;
                        if best_taps != cur_taps {
                            for (j, act) in actuators.iter().enumerate() {
                                host.world_mut()
                                    .get_mut::<OltcState>(act.entity)
                                    .unwrap()
                                    .active_tap = best_taps[j];
                            }
                            cur_taps = best_taps;
                            has_fresh_factor = false;
                            continue;
                        } else if max_mismatch < opts.tol && !force_continue {
                            converged = true;
                            iterations = iter;
                            break;
                        }
                    }
                }
                Err(err) => {
                    error = Some(err);
                    iterations = iter;
                    break;
                }
            }
        }

        if let Err(err) = host.run_update() {
            error = Some(err);
            iterations = iter + 1;
            break;
        }
        has_fresh_factor = true;
        host.run_post();
        iterations = iter + 1;
    }

    // Finalize group statuses, certification, and entity commitment.
    let mut max_deadband_violation = 0.0_f64;
    let final_v_mons: Vec<f64> = groups.iter().map(|g| host.state().v_m[g.p_mon]).collect();
    for (g_slot, &v_final) in groups.iter().zip(final_v_mons.iter()) {
        let viol = if v_final < g_slot.v_min {
            g_slot.v_min - v_final
        } else if v_final > g_slot.v_max {
            v_final - g_slot.v_max
        } else {
            0.0
        };
        max_deadband_violation = max_deadband_violation.max(viol);
    }

    let all_in_deadband = converged && max_deadband_violation <= oltc_opts.deadband_tol;

    // Exhaustive certification holds ONLY if every single allowed combination in `A` was tested
    // on the nonlinear network and failed to satisfy the deadband.
    let exhaustively_certified_infeasible = converged
        && !all_in_deadband
        && small_allowed_space.as_ref().is_some_and(|all| {
            all.iter().all(|c| {
                tested_nonlinear
                    .get(c)
                    .is_some_and(|(v, _, _)| *v > oltc_opts.deadband_tol)
            })
        });

    let overall_status = if !converged {
        OltcSolveStatus::SolverFailed
    } else if all_in_deadband {
        let any_moved = actuators
            .iter()
            .zip(cur_taps.iter())
            .any(|(a, &k)| k != a.committed_tap);
        if any_moved {
            OltcSolveStatus::Feasible
        } else {
            OltcSolveStatus::Hold
        }
    } else if exhaustively_certified_infeasible {
        OltcSolveStatus::CertifiedInfeasible
    } else {
        OltcSolveStatus::Unresolved
    };

    for (g_slot, &v_final) in groups.iter().zip(final_v_mons.iter()) {
        if let Some(mut g) = host.world_mut().get_mut::<OltcGroup>(g_slot.entity) {
            g.last_v_mon_pu = v_final;
            g.status = match overall_status {
                OltcSolveStatus::Hold => OltcGroupStatus::Hold,
                OltcSolveStatus::Feasible => OltcGroupStatus::Feasible { v_pu: v_final },
                OltcSolveStatus::CertifiedInfeasible => {
                    OltcGroupStatus::CertifiedInfeasible { best_v_pu: v_final }
                }
                OltcSolveStatus::Unresolved | OltcSolveStatus::SolverFailed => {
                    OltcGroupStatus::Unresolved { best_v_pu: v_final }
                }
            };
        }
    }

    // Commit `committed_tap` ONLY when nonlinearly verified feasible; otherwise preserve prior
    // committed memory cleanly.
    let mut final_taps = Vec::with_capacity(n_act);
    for (j, act) in actuators.iter().enumerate() {
        let mut st = host.world_mut().get_mut::<OltcState>(act.entity).unwrap();
        if all_in_deadband {
            st.committed_tap = cur_taps[j];
            st.active_tap = cur_taps[j];
        } else {
            st.active_tap = act.committed_tap;
        }
        final_taps.push((act.entity, cur_taps[j]));
    }

    let rep = build_host_report(host, started, converged, iterations, max_mismatch, error);
    OltcSolveReport {
        host: rep,
        status: overall_status,
        tap_switches,
        sensitivity_solves,
        nonlinear_candidates_tested: tested_nonlinear.len(),
        all_in_deadband,
        max_deadband_violation,
        final_taps,
    }
}

fn build_host_report<S: Solve + Default + Send + Sync + 'static>(
    host: &KronHost<S>,
    started: Instant,
    converged: bool,
    iterations: usize,
    max_mismatch: f64,
    error: Option<String>,
) -> HostSolveReport {
    let grid = host.grid();
    let state = host.state();
    let ws = host.world().resource::<MatrixWorkspace<S>>();
    let mut v_orig = nalgebra::DVector::from_element(grid.n_orig_buses, Complex64::new(1.0, 0.0));
    for (perm, &orig) in grid.perm_to_orig.iter().enumerate() {
        if orig < v_orig.len() {
            v_orig[orig] = state.v[perm];
        }
    }
    HostSolveReport {
        converged,
        iterations,
        max_mismatch,
        v_host: state.v.clone(),
        v_orig,
        factorizations: ws.factorizations,
        resolves: ws.resolves,
        symbolic_builds: ws.symbolic_builds,
        k_max: ws.k_max,
        timings: ws.timings.clone(),
        elapsed: started.elapsed(),
        error,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::basic::ecs::{
        elements::*,
        plugin::BasePFPlugin,
        powerflow::{pf_init::PFInit, structure_update::StructureUpdatePlugin},
    };
    use bevy_app::App;

    fn sample_oltc_trafo(pos: i32, side: &str, step_percent: f64) -> TransformerDevice {
        TransformerDevice {
            df: 1.0,
            i0_percent: 0.0,
            pfe_kw: 0.0,
            vk_percent: 10.0,
            vkr_percent: 0.5,
            shift_degree: 0.0,
            sn_mva: 100.0,
            vn_hv_kv: 110.0,
            vn_lv_kv: 110.0,
            max_loading_percent: None,
            parallel: 1,
            tap: Some(TapChanger {
                side: Some(side.to_string()),
                neutral: Some(0.0),
                min: Some(-8.0),
                max: Some(8.0),
                pos: Some(pos as f64),
                step_degree: Some(0.0),
                step_percent: Some(step_percent),
                is_phase_shifter: false,
            }),
        }
    }

    /// 3-bus radial+remote feeder:
    /// Bus 0 (Slack, 1.00 pu) --[OLTC 0-1]--> Bus 1 (PQ) --[Line 1-2]--> Bus 2 (PQ load)
    fn build_feeder_world(
        base_tap: i32,
        side: &str,
        step_percent: f64,
        p_load_mw: f64,
        q_load_mvar: f64,
    ) -> World {
        let mut app = App::new();
        app.add_plugins((BasePFPlugin, StructureUpdatePlugin));
        let w = app.world_mut();
        w.insert_resource(PFCommonData {
            sbase: 100.0,
            f_hz: 50.0,
            wbase: 100.0 * std::f64::consts::PI,
        });
        for id in [0_i64, 1, 2] {
            let e = w.spawn(BusID(id)).id();
            w.get_mut::<VNominal>(e).unwrap().0.0 = 110.0;
        }
        w.spawn((TargetBus(0), TargetVmPu(1.0), TargetVaDeg(0.0)));
        w.spawn((TargetBus(1), TargetPMW(-10.0), TargetQMVar(-5.0)));
        w.spawn((
            TargetBus(2),
            TargetPMW(-p_load_mw),
            TargetQMVar(-q_load_mvar),
        ));
        w.spawn((
            Transformer,
            FromBus(0),
            ToBus(1),
            sample_oltc_trafo(base_tap, side, step_percent),
        ));
        // Feeder line 1-2: X = 0.05 pu = 6.05 Ohm, R = 0.01 pu = 1.21 Ohm
        w.spawn((
            FromBus(1),
            ToBus(2),
            LineParams {
                r_ohm_per_km: 1.21,
                x_ohm_per_km: 6.05,
                c_nf_per_km: 0.0,
                g_us_per_km: 0.0,
                length_km: 1.0,
                parallel: 1,
                df: 1.0,
                max_i_ka: 1.0,
            },
        ));

        w.run_schedule(PFInit);
        std::mem::take(app.world_mut())
    }

    /// Build the exact 2-bus parallel-transformer benchmark from the discrete OLTC RVC spec:
    /// - Bus 0: Slack `V_s = 1.0 pu`
    /// - Bus 1: PQ bus with inductive load admittance `-j * B` (`B = 0.2 pu` -> `Shunt(q_mvar = +20.0)` at `V_n = 110 kV`, `sbase = 100 MVA`)
    /// - Two parallel transformers with reactances `x1_pu, x2_pu` and tap gains `t_j = 1 + 0.02 * k_j`, `k_j in {0, 1}`.
    /// Analytical steady-state voltage: `V = (t1/x1 + t2/x2) / (B + 1/x1 + 1/x2)`.
    fn build_parallel_rvc_host(
        x1_pu: f64,
        x2_pu: f64,
        b_load_pu: f64,
        policy: OltcGroupPolicy,
    ) -> (KronHost, Entity, Entity, Entity) {
        let sbase = 100.0;
        let vn_kv = 110.0;
        let z_base = vn_kv * vn_kv / sbase;

        let mut app = App::new();
        app.add_plugins((BasePFPlugin, StructureUpdatePlugin));
        let w = app.world_mut();
        w.insert_resource(PFCommonData {
            sbase,
            f_hz: 50.0,
            wbase: 100.0 * std::f64::consts::PI,
        });
        for id in [0_i64, 1] {
            let e = w.spawn(BusID(id)).id();
            w.get_mut::<VNominal>(e).unwrap().0.0 = vn_kv;
        }
        w.spawn((TargetBus(0), TargetVmPu(1.0), TargetVaDeg(0.0)));
        // Inductive shunt load `Y_sh = -j * b_load_pu` -> absorbs `Q = +b_load_pu * sbase` at 1.0 pu
        w.spawn((
            TargetBus(1),
            ShuntDevice {
                p_mw: 0.0,
                q_mvar: b_load_pu * sbase,
                vn_kv,
                step: 1,
                max_step: 1,
            },
        ));
        // Baseline branches at k1 = 0, k2 = 0 (t1 = t2 = 1.0) baked into `y_host`:
        // pure reactances `j * x1_pu` and `j * x2_pu`.
        for x_pu in [x1_pu, x2_pu] {
            w.spawn((
                FromBus(0),
                ToBus(1),
                LineParams {
                    r_ohm_per_km: 0.0,
                    x_ohm_per_km: x_pu * z_base,
                    c_nf_per_km: 0.0,
                    g_us_per_km: 0.0,
                    length_km: 1.0,
                    parallel: 1,
                    df: 1.0,
                    max_i_ka: 10.0,
                },
            ));
        }
        w.run_schedule(PFInit);
        let mut src_world = std::mem::take(app.world_mut());
        let (grid, catalog) = HostGrid::from_world_unconstrained(&mut src_world).unwrap();

        let mut host: KronHost = KronHost::builder(grid, catalog)
            .add_plugin(GfemOltcPlugin)
            .build();
        let table = vec![(0, 1.00), (1, 1.02)];
        let a1 = host
            .world_mut()
            .spawn((
                OltcActuator::overlaying_gain_table(0, 1, 0.0, x1_pu, table.clone(), 0, sbase),
                OltcState::new(0),
            ))
            .id();
        let a2 = host
            .world_mut()
            .spawn((
                OltcActuator::overlaying_gain_table(0, 1, 0.0, x2_pu, table, 0, sbase),
                OltcState::new(0),
            ))
            .id();
        let grp = host
            .world_mut()
            .spawn(OltcGroup::new(1, 0.998, 1.002, vec![a1, a2], policy))
            .id();
        (host, a1, a2, grp)
    }

    #[test]
    fn parallel_oltc_equal_reactance_finds_min_step_feasible_from_zero_zero() {
        // Exact spec case 1: X1 = X2 = 0.1, B = 0.2, band = [0.998, 1.002], start at (0, 0).
        // V(0,0)=0.990099, V(1,0)=V(0,1)=1.000000, V(1,1)=1.009901.
        let (mut host, a1, a2, grp) =
            build_parallel_rvc_host(0.1, 0.1, 0.2, OltcGroupPolicy::Independent);
        let rep = solve_with_gfem_oltc(
            &mut host,
            &HostSolveOptions::default(),
            &OltcSolveOptions::default(),
        );
        assert!(rep.host.converged, "solve failed: {:?}", rep.host.error);
        assert_eq!(rep.status, OltcSolveStatus::Feasible);
        assert!(rep.all_in_deadband);
        assert_eq!(rep.host.symbolic_builds, 1);

        let k1 = host.world().get::<OltcState>(a1).unwrap().committed_tap;
        let k2 = host.world().get::<OltcState>(a2).unwrap().committed_tap;
        assert_eq!(
            k1 + k2,
            1,
            "must find minimum-step feasible tap (1,0) or (0,1), got ({k1},{k2})"
        );
        let v1 = rep.host.v_orig[1].norm();
        assert!(
            (v1 - 1.0).abs() < 1e-12,
            "expected V = 1.000000 pu, got {v1:.9}"
        );
        assert!(matches!(
            host.world().get::<OltcGroup>(grp).unwrap().status,
            OltcGroupStatus::Feasible { .. }
        ));
    }

    #[test]
    fn parallel_oltc_unequal_reactance_finds_unique_feasible_one_zero_from_zero_zero() {
        // Exact spec case 2: X1 = 0.1, X2 = 0.2, B = 0.2, band = [0.998, 1.002], start at (0, 0).
        // V(0,0)=0.986842, V(1,0)=1.000000 (UNIQUE feasible!), V(0,1)=0.993421, V(1,1)=1.006579.
        let (mut host, a1, a2, _) =
            build_parallel_rvc_host(0.1, 0.2, 0.2, OltcGroupPolicy::Independent);
        let rep = solve_with_gfem_oltc(
            &mut host,
            &HostSolveOptions::default(),
            &OltcSolveOptions::default(),
        );
        assert!(rep.host.converged, "solve failed: {:?}", rep.host.error);
        assert_eq!(rep.status, OltcSolveStatus::Feasible);
        assert!(rep.all_in_deadband);
        assert_eq!(rep.host.symbolic_builds, 1);
        assert_eq!(
            rep.tap_switches, 1,
            "should jump directly to (1,0) in 1 switch"
        );

        let k1 = host.world().get::<OltcState>(a1).unwrap().committed_tap;
        let k2 = host.world().get::<OltcState>(a2).unwrap().committed_tap;
        assert_eq!(
            (k1, k2),
            (1, 0),
            "must find unique feasible (1,0), got ({k1},{k2})"
        );
        let v1 = rep.host.v_orig[1].norm();
        assert!(
            (v1 - 1.0).abs() < 1e-12,
            "expected V = 1.000000 pu, got {v1:.9}"
        );
    }

    #[test]
    fn parallel_oltc_synchronized_rule_certifies_infeasibility_on_both_cases() {
        // Exact spec case 3: Synchronized (k1 == k2) allows only (0,0) and (1,1).
        // Neither satisfies [0.998, 1.002] -> must exhaustively verify BOTH and return CertifiedInfeasible.
        for (x1, x2) in [(0.1, 0.1), (0.1, 0.2)] {
            let (mut host, a1, a2, grp) =
                build_parallel_rvc_host(x1, x2, 0.2, OltcGroupPolicy::Synchronized);
            let rep = solve_with_gfem_oltc(
                &mut host,
                &HostSolveOptions::default(),
                &OltcSolveOptions::default(),
            );
            assert!(rep.host.converged);
            assert!(!rep.all_in_deadband);
            assert_eq!(
                rep.status,
                OltcSolveStatus::CertifiedInfeasible,
                "Synchronized ({x1},{x2}) must certify infeasibility, got {:?}",
                rep.status
            );
            assert_eq!(rep.nonlinear_candidates_tested, 2);
            // Committed taps must remain untouched at (0,0) when infeasible
            assert_eq!(host.world().get::<OltcState>(a1).unwrap().committed_tap, 0);
            assert_eq!(host.world().get::<OltcState>(a2).unwrap().committed_tap, 0);
            assert!(matches!(
                host.world().get::<OltcGroup>(grp).unwrap().status,
                OltcGroupStatus::CertifiedInfeasible { .. }
            ));
        }
    }

    #[test]
    fn gfem_oltc_lv_tap_with_z_scale_matches_rebuilt_ybus_and_picks_minimum_step() {
        // LV-side tap: tap_factor = 1 + 0.0125*k, ratio = 1/tap_factor, z_scale = tap_factor^2!
        let side = "lv";
        let step_pct = 1.25;
        let p_load = 60.0;
        let q_load = 35.0;
        let v_min = 0.99;
        let v_max = 1.01;

        // Exhaustive oracle over all physical taps k in [-8..=8] using freshly rebuilt Y_bus
        let mut oracle_v = Vec::new();
        for k in -8..=8 {
            let mut w = build_feeder_world(k, side, step_pct, p_load, q_load);
            let mut h: KronHost = KronHost::from_world_unconstrained(&mut w).unwrap();
            let rep = h.solve(&HostSolveOptions::default());
            assert!(rep.converged);
            oracle_v.push((k, rep.v_orig[2].norm(), rep.v_orig));
        }
        let expected_tap = oracle_v
            .iter()
            .filter(|(_, v, _)| *v >= v_min && *v <= v_max)
            .min_by_key(|(k, _, _)| k.abs())
            .expect("oracle must have at least one feasible tap")
            .0;

        let mut base_world = build_feeder_world(0, side, step_pct, p_load, q_load);
        let (grid, catalog) = HostGrid::from_world_unconstrained(&mut base_world).unwrap();
        let mut host: KronHost = KronHost::builder(grid, catalog)
            .add_plugin(GfemOltcPlugin)
            .build();
        let (act_ent, grp_ent) = spawn_single_oltc(
            host.world_mut(),
            0,
            1,
            2, // remote monitored Bus 2
            sample_oltc_trafo(0, side, step_pct),
            100.0,
            0,
            v_min,
            v_max,
        );

        let rep = solve_with_gfem_oltc(
            &mut host,
            &HostSolveOptions::default(),
            &OltcSolveOptions::default(),
        );
        assert!(rep.host.converged, "GFEM OLTC failed: {:?}", rep.host.error);
        assert_eq!(rep.status, OltcSolveStatus::Feasible);
        assert!(rep.all_in_deadband);
        assert_eq!(rep.host.symbolic_builds, 1);
        assert!(rep.tap_switches <= 2);

        let st = host.world().get::<OltcState>(act_ent).unwrap().clone();
        assert_eq!(st.committed_tap, expected_tap);

        // Exact voltage parity vs rebuilding Y_bus from scratch at `expected_tap` (including LV z_scale!)
        let (_, _, ref oracle_v_vec) = oracle_v[(expected_tap + 8) as usize];
        let max_v_diff = oracle_v_vec
            .iter()
            .zip(rep.host.v_orig.iter())
            .map(|(a, b)| (a - b).norm())
            .fold(0.0_f64, f64::max);
        assert!(
            max_v_diff < 1e-13,
            "GFEM OLTC LV-tap voltage mismatch vs rebuilt Y_bus = {max_v_diff:.3e}"
        );

        // Re-solve from entity memory (`committed_tap`): 0 tap switches, Hold!
        let rep2 = solve_with_gfem_oltc(
            &mut host,
            &HostSolveOptions {
                reset_voltages_before_solve: false,
                ..Default::default()
            },
            &OltcSolveOptions::default(),
        );
        assert!(rep2.host.converged);
        assert_eq!(rep2.status, OltcSolveStatus::Hold);
        assert_eq!(rep2.tap_switches, 0);
        assert_eq!(rep2.sensitivity_solves, 0);
        assert_eq!(
            host.world().get::<OltcGroup>(grp_ent).unwrap().status,
            OltcGroupStatus::Hold
        );
    }

    #[test]
    fn hybrid_continuous_remote_rvc_first_then_oltc_after_q_saturation() {
        use crate::kron_ecs::plugins::remote_rvc::{
            RemoteRvcPlugin, RemoteRvcSpec, RemoteRvcState,
        };
        use crate::qlim::{
            kernels::RemoteMode,
            model::{PreparedRemoteGroup, PreparedRemoteMember},
        };

        let make_hybrid_host =
            |p_load: f64, q_load: f64, q_cap_pu: f64| -> (KronHost, Entity, Entity) {
                let mut w = build_feeder_world(0, "lv", 1.25, p_load, q_load);
                let (grid, catalog) = HostGrid::from_world_unconstrained(&mut w).unwrap();
                let perm1 = grid.orig_to_host_perm[1];
                let perm2 = grid.orig_to_host_perm[2];
                let mut host: KronHost = KronHost::builder(grid, catalog)
                    .add_plugin(RemoteRvcPlugin)
                    .add_plugin(GfemOltcPlugin)
                    .build();

                // Continuous SVG at Bus 1 regulating remote Bus 2 to 1.00 pu, bounded in [-q_cap_pu, +q_cap_pu]
                let rvc_spec = RemoteRvcSpec {
                    rvc_group_idx: 0,
                    group: PreparedRemoteGroup {
                        target_perm_bus: perm2,
                        target_orig_bus: 2,
                        v_set_pu: 1.00,
                        members: vec![PreparedRemoteMember {
                            perm_bus: perm1,
                            orig_bus: 1,
                            alpha: 1.0,
                            q0_pu: 0.0,
                            q_min_pu: -q_cap_pu,
                            q_max_pu: q_cap_pu,
                        }],
                        lambda_min: -q_cap_pu,
                        lambda_max: q_cap_pu,
                        b_scale: 10.0,
                    },
                };
                let rvc_state = RemoteRvcState::from_spec(&rvc_spec);
                let rvc_ent = host.world_mut().spawn((rvc_spec, rvc_state)).id();

                // Discrete OLTC guarding the same Bus 2 with deadband [0.99, 1.01] around V_set = 1.00
                let (oltc_act, _) = spawn_single_oltc(
                    host.world_mut(),
                    0,
                    1,
                    2,
                    sample_oltc_trafo(0, "lv", 1.25),
                    100.0,
                    0,
                    0.99,
                    1.01,
                );
                (host, rvc_ent, oltc_act)
            };

        // Regime A: light load (25 MW + 10 Mvar), SVG (+/-35 Mvar) easily holds Bus 2 = 1.00 pu -> OLTC Holds at 0!
        let (mut host_a, rvc_a, oltc_a) = make_hybrid_host(25.0, 10.0, 0.35);
        let rep_a = solve_with_gfem_oltc(
            &mut host_a,
            &HostSolveOptions {
                tol: 1e-10,
                ..Default::default()
            },
            &OltcSolveOptions::default(),
        );
        assert!(
            rep_a.host.converged,
            "Regime A failed: {:?}",
            rep_a.host.error
        );
        assert_eq!(rep_a.status, OltcSolveStatus::Hold);
        assert_eq!(rep_a.tap_switches, 0);
        assert_eq!(
            host_a
                .world()
                .get::<OltcState>(oltc_a)
                .unwrap()
                .committed_tap,
            0
        );
        assert_eq!(
            host_a.world().get::<RemoteRvcState>(rvc_a).unwrap().mode,
            RemoteMode::Regulating
        );
        assert!((rep_a.host.v_orig[2].norm() - 1.00).abs() < 1e-9);

        // Regime B: heavy load (75 MW + 50 Mvar), SVG saturates at +35 Mvar and Bus 2 drops < 0.99 pu.
        // OLTC steps using post-saturation sensitivity, lifting Bus 2 back into [0.99, 1.01] pu!
        let (mut host_b, rvc_b, oltc_b) = make_hybrid_host(75.0, 50.0, 0.35);
        let rep_b = solve_with_gfem_oltc(
            &mut host_b,
            &HostSolveOptions {
                tol: 1e-10,
                ..Default::default()
            },
            &OltcSolveOptions::default(),
        );
        assert!(
            rep_b.host.converged,
            "Regime B failed: {:?}",
            rep_b.host.error
        );
        assert_eq!(rep_b.status, OltcSolveStatus::Feasible);
        assert!(rep_b.all_in_deadband);
        assert_eq!(rep_b.host.symbolic_builds, 1);
        let k_b = host_b
            .world()
            .get::<OltcState>(oltc_b)
            .unwrap()
            .committed_tap;
        assert!(
            k_b > 0,
            "LV tap must step up to support heavy load, got {k_b}"
        );
        let v2_b = rep_b.host.v_orig[2].norm();
        assert!(
            (0.99 - 1e-9..=1.01 + 1e-9).contains(&v2_b),
            "Bus 2 voltage {v2_b:.6} outside [0.99, 1.01]"
        );
        let rvc_st_b = host_b.world().get::<RemoteRvcState>(rvc_b).unwrap();
        assert!(
            rvc_st_b.lambda >= -0.35 - 1e-9 && rvc_st_b.lambda <= 0.35 + 1e-9,
            "RVC lambda {} out of bounds",
            rvc_st_b.lambda
        );
    }
}
