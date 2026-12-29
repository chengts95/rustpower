//! Pure Data-Oriented & Composable Plugin Subdomain Architecture (`subdomain`).
//!
//! There is **no** monolithic "VPP class". A multi-port electrical subdomain (microgrid, regional
//! subgrid, or Virtual Power Plant) is simply an ordinary [`KronHost`] composed with orthogonal
//! ECS components & plugins:
//! - **Layer 0 (`SubdomainPlugin` + `TieBoundaryPlugin`)**: pure physical `b >= 1` AC tie-line
//!   condensation with arbitrary `D`-level recursive nesting (`Parent -> Child -> Grandchild`).
//!   Parent and child exchange data strictly at explicit Sync Points through three pure-value
//!   frames (`SubdomainInboundFrame`, `SubdomainCondensedFrame`, `SubdomainRecoveryFrame`);
//!   parent never mutates child's `PortStampTable` or `BorderTable`.
//! - **Layer 1 (`TieInterchangePlugin`, optional on child)**: child-localized tie-line active
//!   power schedule / export-cap controller. Parent has zero code coupling to it.
//! - **Layer 2 (`ExternalScalarPlugin` on child + `CrossAreaControlPlugin` on parent, optional)**:
//!   generic scalar sensitivity port supporting cross-area voltage control (RVC), AGC, or dispatch.
//! - **All existing plugins (`ConstraintWorldPlugin`, `VscPlugin`, `StoragePlugin`, `StarPlantPlugin`,
//!   `Trafo3W`, `PiBranch`)**: reused 100% unmodified inside every subdomain level.

use std::collections::{HashMap, HashSet};
use std::marker::PhantomData;

use bevy_app::{App, Plugin};
use bevy_ecs::prelude::*;
use nalgebra::Matrix2;
use num_complex::Complex64;
use serde::{Deserialize, Serialize};

use crate::{
    basic::{
        ecs::elements::*,
        solver::{DefaultSolver, Solve},
    },
    qlim::kernels::RemoteMode,
};

use super::{
    constraint_world::*,
    contract::*,
    host::*,
    kernel::*,
    math::*,
    nonsmooth_cpf::{EventTable, recursive},
    plugins::*,
    v2_model::*,
    vpp::{VppInterchangeKind, VppInterchangeTarget},
};

const MAX_SUBDOMAIN_DVA_RAD: f64 = 0.5;
const MAX_SUBDOMAIN_DVM_PU: f64 = 0.35;

// ============================================================================
// 1. Pure POD Sync Frames & Child Sensitivity Table (Zero Cross-World Intrusion)
// ============================================================================

/// Operating connectivity status of a [`SubdomainHost`] reported on [`SubdomainCondensedFrame`]
/// and [`SimResult::status`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum SubdomainStatus {
    /// Connected to parent host through one or more in-service AC tie-lines.
    #[default]
    Interconnected,
    /// All parent tie-lines are out of service (`b_active == 0`), but an internal angle reference
    /// (e.g., GFM-VSC / droop reference or internal Slack) keeps the island energized and solvable.
    IslandedEnergized,
    /// All parent tie-lines are out of service (`b_active == 0`) with no internal angle reference:
    /// unenergized passive island (`V = 0`, zero parent port stamp).
    IslandedBlackout,
}

/// Cold-path POD command for switching AC tie-lines on/off with **0 `Y_bus` mutations** and
/// **`symbolic_builds == 1`** (zero dirty flags, keyed strictly by `tie_id: u64`).
#[derive(Clone, Copy, Debug)]
pub enum TieLineCommand {
    SetInService { tie_id: u64, in_service: bool },
}

/// Deterministic FIFO command pipe for live AC tie-line `$N-1$` switching / reclosing.
#[derive(Resource, Default, Clone, Debug)]
pub struct TieLineCommandPipe {
    pub queue: Vec<TieLineCommand>,
}

impl TieLineCommandPipe {
    #[inline]
    pub fn push(&mut self, cmd: TieLineCommand) {
        self.queue.push(cmd);
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.queue.is_empty()
    }
}

/// Read-only inbound boundary data pushed from Parent -> Child at the Inbound Sync Point.
#[derive(Resource, Clone, Debug, Default)]
pub struct SubdomainInboundFrame {
    pub parent_v: Vec<Complex64>,
    pub parent_vm: Vec<f64>,
    pub parent_inv_vm: Vec<f64>,
    pub tie_in_service: Vec<bool>,
    pub scalar_lambda: Vec<f64>,
    pub scalar_branch_lambda: Vec<f64>,
    pub scalar_enabled: Vec<bool>,
    pub scalar_regulating: Vec<bool>,
    pub scalar_inward: Vec<bool>,
    pub gamma_scale: f64,
    pub loading_alpha: f64,
    pub track_dalpha: bool,
}

/// Pure numeric sensitivity table populated by child-side plugins during Child's `SolverPre`.
/// Keeps the condensation linear algebra kernel 100% agnostic to business plugins!
#[derive(Resource, Clone, Debug, Default)]
pub struct SubdomainSensitivityTable {
    pub tie_lin: Vec<TwoPortLinearization>,
    pub tie_perm: Vec<usize>,
    /// `(tie_slot, dof_0_or_1, child_border_row, d_phi_d_x_parent)`
    pub tie_border_sens: Vec<(usize, usize, usize, f64)>,
    /// `(scalar_slot, child_perm_bus, d_p_inj_d_lambda, d_q_inj_d_lambda)`
    pub scalar_bus_sens: Vec<(usize, usize, f64, f64)>,
}

impl SubdomainSensitivityTable {
    pub fn clear(&mut self, n_ties: usize) {
        self.tie_lin.clear();
        self.tie_lin.resize(n_ties, TwoPortLinearization::default());
        self.tie_border_sens.clear();
        self.scalar_bus_sens.clear();
    }
}

/// Read-only condensed port response pulled from Child -> Parent at the Outbound Sync Point.
#[derive(Resource, Clone, Debug, Default)]
pub struct SubdomainCondensedFrame {
    pub status: SubdomainStatus,
    pub n_ties: usize,
    pub n_scalars: usize,
    /// Condensed receiving-end port power `s_parent[r]` injected into Parent (`r = 0..n_ties`).
    pub s_parent: Vec<Complex64>,
    /// Condensed `2b x 2b` stiffness blocks stored row-major (`r * n_ties + q`).
    pub dj_ties: Vec<[[f64; 2]; 2]>,
    /// Projected external scalar sensitivity `[u_P, u_Q]` at tie `r` for scalar `j` (`r * n_scalars + j`).
    pub u_scalar: Vec<[f64; 2]>,
    /// Projected loading-factor sensitivity `[db_P, db_Q]` at tie `r` (`0..n_ties`) for CPF / tangent mode.
    pub db_parent: Vec<[f64; 2]>,
    /// Exact receiving-end complex power delivered from Child into Parent on each tie (`-s_s`).
    pub tie_export_pu: Vec<Complex64>,
    pub child_mismatch: f64,
    pub child_force_continue: bool,
}

/// Recovery step pushed from Parent -> Child at the Recovery Sync Point.
#[derive(Resource, Clone, Debug, Default)]
pub struct SubdomainRecoveryFrame {
    pub dv_parent: Vec<[f64; 2]>,
    pub d_scalar: Vec<f64>,
    pub d_alpha: f64,
}

/// Internal zero-allocation multi-RHS scratch owned by Child.
#[derive(Resource, Default)]
pub(super) struct SubdomainCondenseScratch {
    pub(super) n_ties: usize,
    pub(super) n_scalars: usize,
    pub(super) has_dalpha: bool,
    pub(super) alpha_col: usize,
    pub(super) sol_x: DenseCols,
    pub(super) sol_u: DenseCols,
    pub(super) recovered_dx: Vec<f64>,
    pub(super) recovered_du: Vec<f64>,
}

#[derive(Resource, Clone, Default)]
struct SubdomainChildScratchCheckpoint {
    status: SubdomainStatus,
    n_ties: usize,
    n_scalars: usize,
    has_dalpha: bool,
    alpha_col: usize,
    sol_x: DenseCols,
    sol_u: DenseCols,
}

fn save_subdomain_child_scratch_system(
    cf: Res<SubdomainCondensedFrame>,
    sc: Res<SubdomainCondenseScratch>,
    mut ck: ResMut<SubdomainChildScratchCheckpoint>,
) {
    ck.status = cf.status;
    ck.n_ties = sc.n_ties;
    ck.n_scalars = sc.n_scalars;
    ck.has_dalpha = sc.has_dalpha;
    ck.alpha_col = sc.alpha_col;
    ck.sol_x = sc.sol_x.clone();
    ck.sol_u = sc.sol_u.clone();
}

fn rollback_subdomain_child_scratch_system(
    ck: Res<SubdomainChildScratchCheckpoint>,
    mut cf: ResMut<SubdomainCondensedFrame>,
    mut sc: ResMut<SubdomainCondenseScratch>,
) {
    cf.status = ck.status;
    sc.n_ties = ck.n_ties;
    sc.n_scalars = ck.n_scalars;
    sc.has_dalpha = ck.has_dalpha;
    sc.alpha_col = ck.alpha_col;
    sc.sol_x = ck.sol_x.clone();
    sc.sol_u = ck.sol_u.clone();
}

/// Marker resource active while `apply_subdomain_recovery` runs Child's `SolverPost`, pinning
/// Child's `HostState.damping` to the unified global tree-minimum damping scalar `Some(d)`.
#[derive(Resource, Default, Clone, Copy)]
struct SubdomainApplyGuard(Option<f64>);

fn enforce_guarded_subdomain_damping_system(
    guard: Res<SubdomainApplyGuard>,
    mut state: ResMut<HostState>,
) {
    if let Some(d) = guard.0 {
        state.damping = d;
    }
}

// ============================================================================
// 2. Layer 0 — Physical Multi-Port Electrical Subdomain Components & Plugins
// ============================================================================

/// Child-side physical AC tie-line terminal component (1 entity per tie-line port).
///
/// Unbaked convention: `adm` carries the **complete** 2-port tie admittance (`y_gg = y_cc`,
/// `y_gs = y_cp`, `y_sg = y_pc`, `y_ss = y_pp`), completely decoupled from Child's `y_bus_orig`.
/// Switching a tie-line out of service therefore requires **0 `Y_bus` mutations** and **`symbolic_builds == 1`**!
#[derive(Component, Clone, Copy, Debug)]
pub struct TieBoundaryPort {
    pub slot: usize,
    pub tie_id: u64,
    pub child_orig: usize,
    pub child_perm: usize,
    pub adm: TwoPortAdmittance,
}

/// Parent-side record for one physical AC tie-line port attached to a [`SubdomainHost`].
#[derive(Clone, Copy, Debug)]
pub struct ParentTiePort {
    pub slot: usize,
    pub tie_id: u64,
    pub parent_bus_id: i64,
    pub child_bus_id: i64,
    pub parent_orig: usize,
    pub parent_perm: usize,
    pub in_service: bool,
}

/// Parent-side component listing the physical tie-line ports of a [`SubdomainHost`].
#[derive(Component, Clone, Debug, Default)]
pub struct TieLinePorts {
    pub ties: Vec<ParentTiePort>,
}

/// Parent-side component wrapping a standard child [`KronHost`] (zero hardcoded VPP business logic).
#[derive(Component)]
pub struct SubdomainHost<S: Solve + Default + Send + Sync + 'static = DefaultSolver> {
    pub child: KronHost<S>,
}

/// Optional pure-data ECS component attached to a [`SubdomainHost`] entity to freeze the external
/// subdomain at its converged base-case multi-port Schur tangent `(v_ref, s_ref, dj_ref)`
/// (**Tier 1 Generalized Ward / Frozen-Schur Equivalent**).
///
/// While attached, Parent evaluates the exact first-order external grid response in `O(b^2)` with
/// **zero solves on `SubdomainHost.child`**, reducing truncation error from `O(dS * Z_ext)`
/// (Dirichlet frozen-`V`) to `O(||dV_Gamma||^2)`. Removing the component immediately restores
/// exact Tier 2 bidirectional GFEM (`< 1e-13`).
#[derive(Component, Clone, Debug)]
pub struct FrozenExternalEquivalent {
    pub v_ref_va: Vec<f64>,
    pub v_ref_vm: Vec<f64>,
    pub s_ref: Vec<Complex64>,
    pub dj_ref: Vec<[[f64; 2]; 2]>,
}

/// Child-side plugin registering [`TieBoundaryPort`] into Child's standard schedules:
/// - `SolverValidate / ClaimDofs`: claims `ANGLE_REF` so slackless islands pass gatekeepers natively;
/// - `SolverCompile / ReserveBorders`: syncs `child_orig -> child_perm`;
/// - `SolverPre / EvalDevices`: linearizes ties against `SubdomainInboundFrame` and stamps `PortStampTable`.
#[derive(Default)]
pub struct TieBoundaryPlugin;

impl Plugin for TieBoundaryPlugin {
    fn build(&self, app: &mut App) {
        if !app.is_plugin_added::<ConstraintSchedulePlugin>() {
            app.add_plugins(ConstraintSchedulePlugin);
        }
        super::nonsmooth_cpf::install(app);
        app.init_resource::<SubdomainInboundFrame>()
            .init_resource::<SubdomainSensitivityTable>()
            .init_resource::<SubdomainCondensedFrame>()
            .init_resource::<SubdomainRecoveryFrame>()
            .init_resource::<SubdomainCondenseScratch>()
            .init_resource::<SubdomainChildScratchCheckpoint>()
            .init_resource::<SubdomainApplyGuard>();

        app.add_systems(SolverSaveCheckpoint, save_subdomain_child_scratch_system);
        app.add_systems(SolverRollback, rollback_subdomain_child_scratch_system);

        app.add_systems(
            SolverValidate,
            claim_tie_boundary_angle_ref_system.in_set(ValidateSet::ClaimDofs),
        );
        app.add_systems(
            SolverCompile,
            sync_tie_boundary_perm_system.in_set(CompileSet::ReserveBorders),
        );
        app.add_systems(
            SolverPre,
            eval_tie_boundary_ports_system.in_set(PreSet::EvalDevices),
        );
        app.add_systems(
            SolverPost,
            enforce_guarded_subdomain_damping_system
                .after(PostSet::ComputeDamping)
                .before(PostSet::ApplyUpdates),
        );
    }
}

fn claim_tie_boundary_angle_ref_system(
    mut dof: ResMut<DofOwnershipTable>,
    q: Query<&TieBoundaryPort>,
) {
    for port in &q {
        let slot = if dof.subworld_mode {
            port.child_orig
        } else {
            port.child_perm
        };
        if slot < dof.bits.len() {
            dof.set(
                slot,
                DofOwnershipTable::ANGLE_REF | DofOwnershipTable::EXTERNAL_PORT,
            );
        }
    }
}

fn sync_tie_boundary_perm_system(grid: Res<HostGrid>, mut q: Query<&mut TieBoundaryPort>) {
    for mut port in &mut q {
        if port.child_orig < grid.orig_to_host_perm.len() {
            let p = grid.orig_to_host_perm[port.child_orig];
            if p != usize::MAX {
                port.child_perm = p;
            }
        }
    }
}

fn eval_tie_boundary_ports_system(
    inbound: Res<SubdomainInboundFrame>,
    state: Res<HostState>,
    mut ports: ResMut<PortStampTable>,
    mut sens: ResMut<SubdomainSensitivityTable>,
    q: Query<&TieBoundaryPort>,
) {
    let n_ties = inbound.parent_v.len();
    sens.clear(n_ties);
    sens.tie_perm.resize(n_ties, 0);
    for port in &q {
        if port.slot >= n_ties || port.child_perm >= state.v.len() {
            continue;
        }
        if !inbound
            .tie_in_service
            .get(port.slot)
            .copied()
            .unwrap_or(true)
        {
            continue;
        }
        let c = port.child_perm;
        let lin = port.adm.linearize(
            state.v[c],
            state.v_m[c],
            state.inv_vmag[c],
            inbound.parent_v[port.slot],
            inbound.parent_vm[port.slot],
            inbound.parent_inv_vm[port.slot],
        );
        sens.tie_perm[port.slot] = port.child_perm;
        sens.tie_lin[port.slot] = lin;
        ports.accumulate(PortStampEntry {
            host_perm_s: c,
            s_port: lin.s_g,
            dj: lin.j_gg,
            ..Default::default()
        });
    }
}

// ============================================================================
// 3. Layer 1 (Optional on Child) — Tie-Line Active Power Interchange Plugin
// ============================================================================

/// Child-side active-power actuator member for [`TieActiveInterchange`].
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct ChildActiveMember {
    pub child_orig: usize,
    pub child_perm: usize,
    pub alpha: f64,
    pub dp_min_pu: f64,
    pub dp_max_pu: f64,
}

impl ChildActiveMember {
    #[inline]
    pub fn dp_at(&self, lam: f64) -> f64 {
        (self.alpha * lam).clamp(self.dp_min_pu, self.dp_max_pu)
    }

    #[inline]
    pub fn is_unsaturated(&self, lam: f64, eps: f64) -> bool {
        let raw = self.alpha * lam;
        raw > self.dp_min_pu + eps && raw < self.dp_max_pu - eps
    }
}

/// Child-side ECS component regulating tie-line active export (`TotalInterface` or `PerLineMax`).
/// 100% localized inside Child — Parent has zero code coupling to this capability!
#[derive(Component, Clone, Debug)]
pub struct TieActiveInterchange {
    pub id: u64,
    pub enabled: bool,
    pub target: VppInterchangeTarget,
    pub kind: VppInterchangeKind,
    pub gamma: f64,
    pub lambda_min: f64,
    pub lambda_max: f64,
    pub members: Vec<ChildActiveMember>,
}

impl TieActiveInterchange {
    pub fn new(
        id: u64,
        enabled: bool,
        target: VppInterchangeTarget,
        kind: VppInterchangeKind,
        mut members: Vec<ChildActiveMember>,
    ) -> Self {
        let alpha_sum: f64 = members.iter().map(|m| m.alpha).sum();
        assert!(
            alpha_sum > 0.0,
            "TieActiveInterchange requires positive total alpha"
        );
        let mut lambda_min = f64::INFINITY;
        let mut lambda_max = f64::NEG_INFINITY;
        for m in &mut members {
            m.alpha /= alpha_sum;
            if m.dp_min_pu.is_finite() {
                lambda_min = lambda_min.min(m.dp_min_pu / m.alpha);
            } else {
                lambda_min = f64::NEG_INFINITY;
            }
            if m.dp_max_pu.is_finite() {
                lambda_max = lambda_max.max(m.dp_max_pu / m.alpha);
            } else {
                lambda_max = f64::INFINITY;
            }
        }
        match kind {
            VppInterchangeKind::ExportCap => lambda_max = lambda_max.min(0.0),
            VppInterchangeKind::ImportCap => lambda_min = lambda_min.max(0.0),
            VppInterchangeKind::FixedSchedule => {}
        }
        Self {
            id,
            enabled,
            target,
            kind,
            gamma: 1.0,
            lambda_min,
            lambda_max,
            members,
        }
    }

    pub(super) fn evaluate_measurement(
        &self,
        tie_lin: &[TwoPortLinearization],
        fixed: Option<usize>,
    ) -> (f64, f64, usize) {
        match &self.target {
            VppInterchangeTarget::TotalInterface { p_limit_pu } => {
                let p_tot: f64 = tie_lin.iter().map(|l| -l.s_s.re).sum();
                (p_tot, *p_limit_pu, 0)
            }
            VppInterchangeTarget::PerLineMax { p_max_pu } => {
                let mut best_r = 0usize;
                let mut best_excess = f64::NEG_INFINITY;
                for (r, l) in tie_lin.iter().enumerate() {
                    let lim = p_max_pu.get(r).copied().unwrap_or(f64::INFINITY);
                    let ex = (-l.s_s.re) - lim;
                    if ex > best_excess {
                        best_excess = ex;
                        best_r = r;
                    }
                }
                if let Some(r) = fixed {
                    best_r = r;
                }
                let p_r = -tie_lin[best_r].s_s.re;
                let lim_r = p_max_pu.get(best_r).copied().unwrap_or(f64::INFINITY);
                (p_r, lim_r, best_r)
            }
        }
    }

    #[inline]
    pub(super) fn includes_tie(&self, r: usize, active_tie: usize) -> bool {
        match &self.target {
            VppInterchangeTarget::TotalInterface { .. } => true,
            VppInterchangeTarget::PerLineMax { .. } => r == active_tie,
        }
    }
}

/// Mutable runtime state of a [`TieActiveInterchange`] entity.
#[derive(Component, Clone, Copy, Debug)]
pub struct TieActiveInterchangeState {
    pub(crate) branch_lambda: f64,
    pub lambda: f64,
    pub(crate) mode: RemoteMode,
    pub active_tie: usize,
    pub border_handle: Option<BorderHandle>,
}

impl TieActiveInterchangeState {
    #[inline]
    pub fn is_regulating(&self) -> bool {
        self.mode == RemoteMode::Regulating
    }
    pub fn from_spec(spec: &TieActiveInterchange) -> Self {
        let lambda = 0.0_f64.clamp(spec.lambda_min, spec.lambda_max);
        let mode = if spec.lambda_min >= spec.lambda_max {
            RemoteMode::AtMax
        } else {
            match spec.kind {
                VppInterchangeKind::ExportCap => RemoteMode::AtMax,
                VppInterchangeKind::ImportCap => RemoteMode::AtMin,
                VppInterchangeKind::FixedSchedule => RemoteMode::Regulating,
            }
        };
        Self {
            branch_lambda: lambda,
            lambda,
            mode,
            active_tie: 0,
            border_handle: None,
        }
    }
}

/// Cold-path commands targeting [`TieActiveInterchange`] entities by POD `id: u64`.
#[derive(Clone, Debug)]
pub enum TieInterchangeCommand {
    SetEnabled {
        id: u64,
        enabled: bool,
    },
    SetTarget {
        id: u64,
        target: VppInterchangeTarget,
    },
}

#[derive(Resource, Default, Clone, Debug)]
pub struct TieInterchangeCommandPipe {
    pub queue: Vec<TieInterchangeCommand>,
}

/// Optional child-side plugin enabling [`TieActiveInterchange`] entities.
#[derive(Default)]
pub struct TieInterchangePlugin;

impl Plugin for TieInterchangePlugin {
    fn build(&self, app: &mut App) {
        super::nonsmooth_cpf::events::tie_events(app);
        app.init_resource::<TieInterchangeCommandPipe>();
        app.add_systems(SolverReset, reset_tie_interchange_system);
        app.add_systems(
            SolverCompile,
            sync_tie_interchange_perm_system.in_set(CompileSet::ReserveBorders),
        );
        register_checkpoint_component::<TieActiveInterchangeState>(app);
        app.add_systems(
            SolverPre,
            (
                flush_tie_interchange_commands_system.in_set(PreSet::FlushPluginCommands),
                eval_tie_interchange_system
                    .in_set(PreSet::EvalDevices)
                    .after(eval_tie_boundary_ports_system),
                emit_tie_interchange_borders_system.in_set(PreSet::EmitBorders),
            ),
        );
        app.add_systems(
            SolverPost,
            apply_tie_interchange_updates_system.in_set(PostSet::ApplyUpdates),
        );
    }
}

fn reset_tie_interchange_system(
    mut q: Query<(&TieActiveInterchange, &mut TieActiveInterchangeState)>,
) {
    for (spec, mut st) in &mut q {
        *st = TieActiveInterchangeState::from_spec(spec);
    }
}

fn sync_tie_interchange_perm_system(grid: Res<HostGrid>, mut q: Query<&mut TieActiveInterchange>) {
    for mut spec in &mut q {
        for m in &mut spec.members {
            if m.child_orig < grid.orig_to_host_perm.len() {
                let p = grid.orig_to_host_perm[m.child_orig];
                if p != usize::MAX {
                    m.child_perm = p;
                }
            }
        }
    }
}

fn flush_tie_interchange_commands_system(
    mut pipe: ResMut<TieInterchangeCommandPipe>,
    mut q: Query<&mut TieActiveInterchange>,
) {
    if pipe.queue.is_empty() {
        return;
    }
    for cmd in std::mem::take(&mut pipe.queue) {
        match cmd {
            TieInterchangeCommand::SetEnabled { id, enabled } => {
                for mut ic in &mut q {
                    if ic.id == id {
                        ic.enabled = enabled;
                    }
                }
            }
            TieInterchangeCommand::SetTarget { id, target } => {
                for mut ic in &mut q {
                    if ic.id == id {
                        ic.target = target.clone();
                    }
                }
            }
        }
    }
}

fn eval_tie_interchange_system(
    inbound: Res<SubdomainInboundFrame>,
    cfg: Res<QlimControlConfig>,
    sens: Res<SubdomainSensitivityTable>,
    mut ports: ResMut<PortStampTable>,
    mut state: ResMut<HostState>,
    mut q: Query<(&TieActiveInterchange, &mut TieActiveInterchangeState)>,
) {
    if sens.tie_lin.is_empty()
        || (!inbound.tie_in_service.is_empty() && inbound.tie_in_service.iter().all(|&b| !b))
    {
        return;
    }
    for (ic, mut st) in &mut q {
        if !ic.enabled {
            continue;
        }
        let (p_meas, p_set, r_star) = ic.evaluate_measurement(
            &sens.tie_lin,
            cfg.purpose.is_frozen_branch().then_some(st.active_tie),
        );
        let prev_mode = st.mode;
        let prev_tie = st.active_tie;
        let (mode, _) = cfg.remote(
            st.lambda,
            p_meas,
            p_set,
            ic.lambda_min,
            ic.lambda_max,
            ic.gamma,
            st.mode,
        );
        st.mode = mode;
        if cfg.purpose.allows_reclassify() {
            st.active_tie = r_star;
            st.branch_lambda = st.lambda;
        }
        if mode != prev_mode || st.active_tie != prev_tie {
            state.force_continue = true;
        }
        let at = st.branch_lambda;
        let inward = !ic.members.iter().any(|m| m.is_unsaturated(at, 0.));
        for m in &ic.members {
            let dp = if st.is_regulating() && (inward || m.is_unsaturated(at, 0.)) {
                m.alpha * (st.lambda - at)
            } else {
                0.
            };
            ports.accumulate(PortStampEntry {
                host_perm_s: m.child_perm,
                s_port: Complex64::new(-(m.dp_at(at) + dp), 0.0),
                ..Default::default()
            });
        }
    }
}

fn emit_tie_interchange_borders_system(
    inbound: Res<SubdomainInboundFrame>,
    cfg: Res<QlimControlConfig>,
    grid: Res<HostGrid>,
    mut border: ResMut<BorderTable>,
    mut sens: ResMut<SubdomainSensitivityTable>,
    mut state: ResMut<HostState>,
    mut q: Query<(&TieActiveInterchange, &mut TieActiveInterchangeState)>,
) {
    let n_ties = sens.tie_lin.len();
    if n_ties == 0
        || (!inbound.tie_in_service.is_empty() && inbound.tie_in_service.iter().all(|&b| !b))
    {
        for (_, mut st) in &mut q {
            st.border_handle = None;
        }
        return;
    }
    let npq = grid.npq;
    let n_active = grid.n_active();
    let mut extra = 0.0_f64;

    for (ic, mut st) in &mut q {
        if !ic.enabled {
            st.border_handle = None;
            continue;
        }
        let (p_meas, p_set, _) = ic.evaluate_measurement(
            &sens.tie_lin,
            cfg.purpose.is_frozen_branch().then_some(st.active_tie),
        );
        let (_, res) = cfg.remote(
            st.lambda,
            p_meas,
            p_set,
            ic.lambda_min,
            ic.lambda_max,
            ic.gamma,
            st.mode,
        );
        let handle = border.alloc_port(None);
        st.border_handle = Some(handle);

        let (port, perm_to_vm) = border.port_mut_with_vm_map(handle);
        port.u_col.clear();
        port.w_row.clear();
        port.c_row.clear();

        if st.mode == RemoteMode::Regulating {
            extra = extra.max((p_meas - p_set).abs());
            let mut any_unsat = false;
            for m in &ic.members {
                if m.is_unsaturated(st.branch_lambda, 0.) {
                    any_unsat = true;
                    if m.child_perm < n_active {
                        port.u_col.push((m.child_perm, -m.alpha));
                    }
                }
            }
            if !any_unsat {
                for m in &ic.members {
                    if m.child_perm < n_active {
                        port.u_col.push((m.child_perm, -m.alpha));
                    }
                }
            }

            for r in 0..n_ties {
                if !ic.includes_tie(r, st.active_tie) {
                    continue;
                }
                let c_bus = sens.tie_perm[r];
                if c_bus < n_active {
                    let j_sg = sens.tie_lin[r].j_sg;
                    let d_theta = -ic.gamma * j_sg[0][0];
                    let d_vm = -ic.gamma * j_sg[0][1];
                    if d_theta != 0.0 {
                        port.w_row.push((c_bus, d_theta));
                    }
                    if d_vm != 0.0 {
                        if c_bus < npq {
                            port.w_row.push((n_active + c_bus, d_vm));
                        } else if perm_to_vm[c_bus] != usize::MAX {
                            port.c_row.push((perm_to_vm[c_bus], d_vm));
                        }
                    }
                }
                // Direct parent-voltage coupling into this localized border row!
                let j_ss_dir = sens.tie_lin[r].j_ss_dir;
                for dof in 0..2 {
                    let val = -ic.gamma * j_ss_dir[0][dof];
                    if val != 0.0 {
                        sens.tie_border_sens.push((r, dof, handle.0, val));
                    }
                }
            }
            port.phi = ic.gamma * (p_meas - p_set);
        } else {
            port.c_row.push((handle.0, 1.0));
            port.phi = res;
        }
    }
    state.extra_mismatch = state.extra_mismatch.max(extra);
}

fn apply_tie_interchange_updates_system(
    state: Res<HostState>,
    mut q: Query<(&TieActiveInterchange, &mut TieActiveInterchangeState)>,
) {
    if !state.is_step_apply_mode() {
        return;
    }
    let is_tangent = state.mode == SolveMode::Tangent;
    let damp = state.damping;
    for (ic, mut st) in &mut q {
        if !ic.enabled {
            continue;
        }
        if is_tangent || st.is_regulating() {
            if let Some(h) = st.border_handle {
                st.lambda += damp * state.du[h.0];
            }
            continue;
        }
        st.lambda = if st.mode == RemoteMode::AtMax {
            ic.lambda_max
        } else {
            ic.lambda_min
        };
    }
}

// ============================================================================
// 4. Layer 2 (Optional) — Generic External Scalar Port & Cross-Area Control
// ============================================================================

/// Child-side participating bus responding to external scalar `lambda` with `(dP, dQ)` injections.
#[derive(Clone, Copy, Debug)]
pub struct ExternalScalarMember {
    pub child_orig: usize,
    pub child_perm: usize,
    pub p_alpha: f64,
    pub p0_pu: f64,
    pub p_min_pu: f64,
    pub p_max_pu: f64,
    pub q_alpha: f64,
    pub q0_pu: f64,
    pub q_min_pu: f64,
    pub q_max_pu: f64,
}

impl ExternalScalarMember {
    pub fn reactive(
        child_orig: usize,
        alpha: f64,
        q0_pu: f64,
        q_min_pu: f64,
        q_max_pu: f64,
    ) -> Self {
        Self {
            child_orig,
            child_perm: child_orig,
            p_alpha: 0.0,
            p0_pu: 0.0,
            p_min_pu: 0.0,
            p_max_pu: 0.0,
            q_alpha: alpha,
            q0_pu,
            q_min_pu,
            q_max_pu,
        }
    }

    #[inline]
    fn p_at(&self, lam: f64) -> f64 {
        (self.p0_pu + self.p_alpha * lam).clamp(self.p_min_pu, self.p_max_pu)
    }

    #[inline]
    fn q_at(&self, lam: f64) -> f64 {
        (self.q0_pu + self.q_alpha * lam).clamp(self.q_min_pu, self.q_max_pu)
    }

    #[inline]
    fn p_unsat(&self, lam: f64, eps: f64) -> bool {
        if self.p_alpha == 0.0 {
            return false;
        }
        let raw = self.p0_pu + self.p_alpha * lam;
        raw > self.p_min_pu + eps && raw < self.p_max_pu - eps
    }

    #[inline]
    fn q_unsat(&self, lam: f64, eps: f64) -> bool {
        if self.q_alpha == 0.0 {
            return false;
        }
        let raw = self.q0_pu + self.q_alpha * lam;
        raw > self.q_min_pu + eps && raw < self.q_max_pu - eps
    }
}

/// Child-side ECS component exposing one external scalar actuator slot `0..m`.
#[derive(Component, Clone, Debug)]
pub struct ExternalScalarActuator {
    pub slot: usize,
    pub id: u64,
    pub members: Vec<ExternalScalarMember>,
}

/// Optional child-side plugin enabling [`ExternalScalarActuator`] entities.
#[derive(Default)]
pub struct ExternalScalarPlugin;

impl Plugin for ExternalScalarPlugin {
    fn build(&self, app: &mut App) {
        super::nonsmooth_cpf::events::external_events(app);
        app.add_systems(
            SolverCompile,
            sync_external_scalar_perm_system.in_set(CompileSet::ReserveBorders),
        );
        app.add_systems(
            SolverPre,
            eval_external_scalar_actuators_system
                .in_set(PreSet::EvalDevices)
                .after(eval_tie_boundary_ports_system),
        );
    }
}

fn sync_external_scalar_perm_system(
    grid: Res<HostGrid>,
    mut q: Query<&mut ExternalScalarActuator>,
) {
    for mut act in &mut q {
        for m in &mut act.members {
            if m.child_orig < grid.orig_to_host_perm.len() {
                let p = grid.orig_to_host_perm[m.child_orig];
                if p != usize::MAX {
                    m.child_perm = p;
                }
            }
        }
    }
}

fn eval_external_scalar_actuators_system(
    inbound: Res<SubdomainInboundFrame>,
    mut ports: ResMut<PortStampTable>,
    mut sens: ResMut<SubdomainSensitivityTable>,
    q: Query<&ExternalScalarActuator>,
) {
    for act in &q {
        let j = act.slot;
        if j >= inbound.scalar_lambda.len() || !inbound.scalar_enabled[j] {
            continue;
        }
        let lam = inbound
            .scalar_branch_lambda
            .get(j)
            .copied()
            .unwrap_or(inbound.scalar_lambda[j]);
        let delta = inbound.scalar_lambda[j] - lam;
        let any_unsat = act
            .members
            .iter()
            .any(|m| m.p_unsat(lam, 0.) || m.q_unsat(lam, 0.));
        for m in &act.members {
            let dp = if any_unsat {
                if m.p_unsat(lam, 0.) { -m.p_alpha } else { 0.0 }
            } else {
                -m.p_alpha
            };
            let dq = if any_unsat {
                if m.q_unsat(lam, 0.) { -m.q_alpha } else { 0.0 }
            } else {
                -m.q_alpha
            };
            let (dp, dq) = if inbound.scalar_inward.get(j) == Some(&true) {
                let inward = |base: f64, a: f64, lo: f64, hi: f64| {
                    let raw = base + a * lam;
                    if lo < hi && lo <= raw && raw <= hi {
                        -a
                    } else {
                        0.
                    }
                };
                (
                    inward(m.p0_pu, m.p_alpha, m.p_min_pu, m.p_max_pu),
                    inward(m.q0_pu, m.q_alpha, m.q_min_pu, m.q_max_pu),
                )
            } else if inbound.scalar_regulating[j] {
                (dp, dq)
            } else {
                (0., 0.)
            };
            ports.accumulate(PortStampEntry {
                host_perm_s: m.child_perm,
                s_port: Complex64::new(-m.p_at(lam) + delta * dp, -m.q_at(lam) + delta * dq),
                ..Default::default()
            });
            if dp != 0.0 || dq != 0.0 {
                sens.scalar_bus_sens.push((j, m.child_perm, dp, dq));
            }
        }
    }
}

/// Parent-side ECS component regulating a parent bus voltage via a child's external scalar slot.
#[derive(Component, Clone, Copy, Debug)]
pub struct CrossAreaControl {
    pub id: u64,
    pub target_subdomain: u64,
    pub scalar_slot: usize,
    pub enabled: bool,
    pub sensor_orig: usize,
    pub sensor_perm: usize,
    pub target_vm_pu: f64,
    pub b_scale: f64,
    pub lambda_min: f64,
    pub lambda_max: f64,
}

#[derive(Component, Clone, Copy, Debug)]
pub struct CrossAreaControlState {
    pub(crate) branch_lambda: f64,
    pub lambda: f64,
    pub(crate) mode: RemoteMode,
    pub border_handle: Option<BorderHandle>,
}

impl CrossAreaControlState {
    #[inline]
    pub fn is_regulating(&self) -> bool {
        self.mode == RemoteMode::Regulating
    }
    pub fn from_spec(spec: &CrossAreaControl) -> Self {
        let lambda = 0.0_f64.clamp(spec.lambda_min, spec.lambda_max);
        let mode = if spec.lambda_min >= spec.lambda_max {
            RemoteMode::AtMax
        } else {
            RemoteMode::Regulating
        };
        Self {
            branch_lambda: lambda,
            lambda,
            mode,
            border_handle: None,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub enum CrossAreaCommand {
    SetEnabled { id: u64, enabled: bool },
    SetVoltageTarget { id: u64, target_vm_pu: f64 },
}

#[derive(Resource, Default, Clone, Debug)]
pub struct CrossAreaCommandPipe {
    pub queue: Vec<CrossAreaCommand>,
}

/// Optional parent-side plugin enabling [`CrossAreaControl`] entities targeting [`SubdomainHost`]s.
pub struct CrossAreaControlPlugin<S: Solve + Default + Send + Sync + 'static = DefaultSolver> {
    _marker: PhantomData<S>,
}

impl<S: Solve + Default + Send + Sync + 'static> Default for CrossAreaControlPlugin<S> {
    fn default() -> Self {
        Self {
            _marker: PhantomData,
        }
    }
}

impl<S: Solve + Default + Send + Sync + 'static> Plugin for CrossAreaControlPlugin<S> {
    fn build(&self, app: &mut App) {
        super::nonsmooth_cpf::events::cross_events(app);
        app.init_resource::<CrossAreaCommandPipe>();
        register_checkpoint_component::<CrossAreaControlState>(app);
        app.add_systems(SolverReset, reset_cross_area_control_system);
        app.add_systems(
            SolverCompile,
            sync_cross_area_perm_system.in_set(CompileSet::ReserveBorders),
        );
        app.add_systems(
            SolverPre,
            (
                flush_cross_area_commands_system.in_set(PreSet::FlushPluginCommands),
                classify_and_push_cross_area_system::<S>.in_set(PreSet::EvalDevices),
                emit_cross_area_borders_system::<S>.in_set(PreSet::EmitBorders),
            ),
        );
        app.add_systems(
            SolverPost,
            (apply_cross_area_updates_system.in_set(PostSet::ApplyUpdates),),
        );
    }
}

fn reset_cross_area_control_system(mut q: Query<(&CrossAreaControl, &mut CrossAreaControlState)>) {
    for (spec, mut st) in &mut q {
        *st = CrossAreaControlState::from_spec(spec);
    }
}

fn sync_cross_area_perm_system(grid: Res<HostGrid>, mut q: Query<&mut CrossAreaControl>) {
    for mut ctrl in &mut q {
        if ctrl.sensor_orig < grid.orig_to_host_perm.len() {
            let p = grid.orig_to_host_perm[ctrl.sensor_orig];
            if p != usize::MAX {
                ctrl.sensor_perm = p;
                // Compute diagonal susceptance scale from `y_host`
                let cp = grid.y_host.col_offsets();
                let ri = grid.y_host.row_indices();
                let vals = grid.y_host.values();
                let mut b_diag = 1.0_f64;
                for idx in cp[p]..cp[p + 1] {
                    if ri[idx] == p {
                        b_diag = vals[idx].im.abs().max(1.0);
                        break;
                    }
                }
                ctrl.b_scale = b_diag;
            }
        }
    }
}

fn flush_cross_area_commands_system(
    mut pipe: ResMut<CrossAreaCommandPipe>,
    mut q: Query<&mut CrossAreaControl>,
) {
    if pipe.queue.is_empty() {
        return;
    }
    for cmd in std::mem::take(&mut pipe.queue) {
        match cmd {
            CrossAreaCommand::SetEnabled { id, enabled } => {
                for mut ctrl in &mut q {
                    if ctrl.id == id {
                        ctrl.enabled = enabled;
                    }
                }
            }
            CrossAreaCommand::SetVoltageTarget { id, target_vm_pu } => {
                for mut ctrl in &mut q {
                    if ctrl.id == id {
                        ctrl.target_vm_pu = target_vm_pu;
                    }
                }
            }
        }
    }
}

fn classify_and_push_cross_area_system<S: Solve + Default + Send + Sync + 'static>(
    state: Res<HostState>,
    cfg: Res<QlimControlConfig>,
    mut ctrl_q: Query<(&CrossAreaControl, &mut CrossAreaControlState)>,
    mut sub_q: Query<(&ElementId, &mut SubdomainHost<S>)>,
) {
    // Sync Point: classify each CrossAreaControl and write directly into target SubdomainInboundFrame
    for (_, mut sub) in &mut sub_q {
        let mut inbound = sub
            .child
            .world_mut()
            .resource_mut::<SubdomainInboundFrame>();
        inbound.scalar_lambda.clear();
        inbound.scalar_branch_lambda.clear();
        inbound.scalar_enabled.clear();
        inbound.scalar_regulating.clear();
        inbound.scalar_inward.clear();
    }
    for (ctrl, mut st) in &mut ctrl_q {
        if ctrl.enabled && ctrl.sensor_perm < state.v_m.len() {
            let (mode, _) = cfg.remote(
                st.lambda,
                state.v_m[ctrl.sensor_perm],
                ctrl.target_vm_pu,
                ctrl.lambda_min,
                ctrl.lambda_max,
                cfg.gamma(ctrl.b_scale),
                st.mode,
            );
            st.mode = mode;
            if cfg.purpose.allows_reclassify() {
                st.branch_lambda = st.lambda;
            }
        }
        for (eid, mut sub) in &mut sub_q {
            if eid.0 != ctrl.target_subdomain {
                continue;
            }
            let mut inbound = sub
                .child
                .world_mut()
                .resource_mut::<SubdomainInboundFrame>();
            let need = ctrl.scalar_slot + 1;
            if inbound.scalar_lambda.len() < need {
                inbound.scalar_lambda.resize(need, 0.0);
                inbound.scalar_branch_lambda.resize(need, 0.0);
                inbound.scalar_enabled.resize(need, false);
                inbound.scalar_regulating.resize(need, false);
                inbound.scalar_inward.resize(need, false);
            }
            inbound.scalar_lambda[ctrl.scalar_slot] = st.lambda;
            inbound.scalar_branch_lambda[ctrl.scalar_slot] = st.branch_lambda;
            inbound.scalar_enabled[ctrl.scalar_slot] = ctrl.enabled;
            inbound.scalar_regulating[ctrl.scalar_slot] =
                ctrl.enabled && st.mode == RemoteMode::Regulating;
            // At a release, retain the inward actuator derivative in the
            // scalar column. Its identity row fixes d_lambda until eta enters.
            inbound.scalar_inward[ctrl.scalar_slot] =
                ctrl.enabled && !st.is_regulating() && cfg.purpose.is_frozen_branch();
        }
    }
}

fn emit_cross_area_borders_system<S: Solve + Default + Send + Sync + 'static>(
    grid: Res<HostGrid>,
    ports: Res<PortStampTable>,
    cfg: Res<QlimControlConfig>,
    mut border: ResMut<BorderTable>,
    mut state: ResMut<HostState>,
    sub_q: Query<(&ElementId, &TieLinePorts, &SubdomainHost<S>), Without<FrozenExternalEquivalent>>,
    mut ctrl_q: Query<(&CrossAreaControl, &mut CrossAreaControlState)>,
) {
    let npq = grid.npq;
    let n_active = grid.n_active();
    let mut extra = 0.0_f64;

    for (ctrl, mut st) in &mut ctrl_q {
        if !ctrl.enabled {
            st.border_handle = None;
            continue;
        }
        let Some((_, tie_ports, sub)) = sub_q
            .iter()
            .find(|(eid, _, _)| eid.0 == ctrl.target_subdomain)
        else {
            st.border_handle = None;
            continue;
        };
        let condensed = sub.child.world().resource::<SubdomainCondensedFrame>();
        let gamma = cfg.gamma(ctrl.b_scale);
        let v_t = state.v_m[ctrl.sensor_perm];
        let (_, res) = cfg.remote(
            st.lambda,
            v_t,
            ctrl.target_vm_pu,
            ctrl.lambda_min,
            ctrl.lambda_max,
            gamma,
            st.mode,
        );
        let handle = border.alloc_port(None);
        st.border_handle = Some(handle);

        let mut vm_border_couplings: Vec<(usize, f64)> = Vec::new();
        {
            let (port, perm_to_vm) = border.port_mut_with_vm_map(handle);
            port.u_col.clear();
            port.w_row.clear();
            port.c_row.clear();

            if condensed.status != SubdomainStatus::Interconnected {
                port.c_row.push((handle.0, 1.0));
                port.phi = 0.0;
            } else {
                port.scalar_link = Some((ctrl.target_subdomain, ctrl.scalar_slot));

                let m = condensed.n_scalars;
                let j = ctrl.scalar_slot;
                if j < m {
                    for tie in &tie_ports.ties {
                        if !tie.in_service {
                            continue;
                        }
                        let p_bus = tie.parent_perm;
                        if p_bus >= grid.n_host {
                            continue;
                        }
                        let u_ij = condensed.u_scalar[tie.slot * m + j];
                        if p_bus < n_active {
                            let kappa = ports.get_by_host(p_bus).map_or(0.0, |e| e.kappa);
                            let u_p = u_ij[0] - kappa * u_ij[1];
                            if u_p != 0.0 {
                                port.u_col.push((p_bus, u_p));
                            }
                        }
                        if p_bus < npq {
                            if u_ij[1] != 0.0 {
                                port.u_col.push((n_active + p_bus, u_ij[1]));
                            }
                        } else if u_ij[1] != 0.0
                            && p_bus < perm_to_vm.len()
                            && perm_to_vm[p_bus] != usize::MAX
                        {
                            vm_border_couplings.push((perm_to_vm[p_bus], u_ij[1]));
                        }
                    }
                }
                if st.mode == RemoteMode::Regulating {
                    extra = extra.max((v_t - ctrl.target_vm_pu).abs());
                    let t_bus = ctrl.sensor_perm;
                    if t_bus < npq {
                        port.w_row.push((n_active + t_bus, gamma));
                    } else if t_bus < perm_to_vm.len() && perm_to_vm[t_bus] != usize::MAX {
                        port.c_row.push((perm_to_vm[t_bus], gamma));
                    }
                    port.phi = gamma * (v_t - ctrl.target_vm_pu);
                } else {
                    port.c_row.push((handle.0, 1.0));
                    port.phi = res;
                }
            }
        }
        for (vm_b_row, val) in vm_border_couplings {
            border
                .port_mut(BorderHandle(vm_b_row))
                .c_row
                .push((handle.0, val));
        }
    }
    state.extra_mismatch = state.extra_mismatch.max(extra);
}

fn scalar_increments(b: &BorderTable, z: &HostState, id: u64, rec: &mut SubdomainRecoveryFrame) {
    rec.d_scalar.clear();
    for (j, port) in b.ports().iter().enumerate() {
        if let Some((target, slot)) = port.scalar_link
            && target == id
        {
            if rec.d_scalar.len() <= slot {
                rec.d_scalar.resize(slot + 1, 0.);
            }
            rec.d_scalar[slot] = z.du[j];
        }
    }
}

fn apply_cross_area_updates_system(
    state: Res<HostState>,
    mut q: Query<(&CrossAreaControl, &mut CrossAreaControlState)>,
) {
    if !state.is_step_apply_mode() {
        return;
    }
    let is_tangent = state.mode == SolveMode::Tangent;
    let damp = state.damping;
    for (ctrl, mut st) in &mut q {
        if !ctrl.enabled {
            continue;
        }
        if is_tangent || st.is_regulating() {
            if let Some(h) = st.border_handle {
                st.lambda += damp * state.du[h.0];
            }
            continue;
        }
        st.lambda = if st.mode == RemoteMode::AtMax {
            ctrl.lambda_max
        } else {
            ctrl.lambda_min
        };
    }
}

// ============================================================================
// 5. Pure Linear-Algebra Subdomain Condensation & Recursive Recovery Kernel
// ============================================================================

impl<S: Solve + Default + Send + Sync + 'static> KronHost<S> {
    /// Push a cold-path POD tie-line switch command onto this host's [`TieLineCommandPipe`].
    /// Drained automatically on the next `solve()` / `step()` with **0 recompiles** and
    /// **`symbolic_builds == 1`**.
    pub fn push_tie_line_command(&mut self, cmd: TieLineCommand) {
        if !self.world().contains_resource::<TieLineCommandPipe>() {
            self.world_mut()
                .insert_resource(TieLineCommandPipe::default());
        }
        self.world_mut()
            .resource_mut::<TieLineCommandPipe>()
            .push(cmd);
    }

    /// Convenience helper: trip (`false`) or reclose (`true`) AC tie-line `tie_id` across any
    /// subdomain nesting depth with zero `Y_bus` mutation and zero symbolic rebuild.
    pub fn set_tie_in_service(&mut self, tie_id: u64, in_service: bool) {
        self.push_tie_line_command(TieLineCommand::SetInService { tie_id, in_service });
    }

    /// Snapshot the converged base-case multi-port Schur tangent `(V_ref, S_ref, dJ_ref)` of
    /// attached subdomain `subdomain_id` into a [`FrozenExternalEquivalent`] component (**Tier 1**).
    /// Subsequent local solves on this host never factorize or solve that child subdomain!
    pub fn freeze_subdomain_schur(&mut self, subdomain_id: u64) -> Result<(), String> {
        let state_v = self.world().resource::<HostState>().v.clone();
        let target = {
            let mut q = self
                .world_mut()
                .query::<(Entity, &ElementId, &TieLinePorts, &SubdomainHost<S>)>();
            let mut found = None;
            for (ent, eid, ties, sub) in q.iter(self.world()) {
                if eid.0 == subdomain_id {
                    let c = sub.child.world().resource::<SubdomainCondensedFrame>();
                    let b = ties.ties.len();
                    if c.s_parent.len() != b || c.dj_ties.len() != b * b {
                        return Err(format!(
                            "Subdomain {subdomain_id} has not been solved yet (call solve/step before freeze)"
                        ));
                    }
                    let mut v_ref_va = vec![0.0; b];
                    let mut v_ref_vm = vec![1.0; b];
                    for tie in &ties.ties {
                        let v = state_v[tie.parent_perm];
                        v_ref_va[tie.slot] = v.arg();
                        v_ref_vm[tie.slot] = v.norm();
                    }
                    found = Some((
                        ent,
                        FrozenExternalEquivalent {
                            v_ref_va,
                            v_ref_vm,
                            s_ref: c.s_parent.clone(),
                            dj_ref: c.dj_ties.clone(),
                        },
                    ));
                    break;
                }
            }
            found.ok_or_else(|| format!("Subdomain {subdomain_id} not found on host"))?
        };
        self.world_mut().entity_mut(target.0).insert(target.1);
        Ok(())
    }

    /// Remove [`FrozenExternalEquivalent`] from `subdomain_id`, immediately restoring exact
    /// **Tier 2** bidirectional GFEM condensation (`< 1e-13`) with zero recompiles.
    pub fn unfreeze_subdomain(&mut self, subdomain_id: u64) {
        let ent = {
            let mut q = self.world_mut().query::<(Entity, &ElementId)>();
            q.iter(self.world())
                .find(|(_, eid)| eid.0 == subdomain_id)
                .map(|(e, _)| e)
        };
        if let Some(e) = ent {
            self.world_mut()
                .entity_mut(e)
                .remove::<FrozenExternalEquivalent>();
        }
    }

    /// Returns `true` iff this host (or any active attached descendant subdomain) holds an
    /// **internal** angle reference (`PinVa`, `DistributedSlack`, or in-service `GfmAngle` VSC),
    /// excluding inbound parent [`TieBoundaryPort`]s.
    pub fn has_internal_angle_ref_recursive(&mut self) -> bool {
        let w = self.world_mut();
        if w.query::<&PinVa>().iter(w).next().is_some() {
            return true;
        }
        if w.query::<&DistributedSlack>().iter(w).next().is_some() {
            return true;
        }
        {
            let mut q = w.query::<(&VscConverter, &VscControl)>();
            for (conv, ctrl) in q.iter(w) {
                if conv.in_service && matches!(ctrl.active, VscActiveControl::GfmAngle { .. }) {
                    return true;
                }
            }
        }
        let mut q_sub = w.query::<(&TieLinePorts, &mut SubdomainHost<S>)>();
        for (ties, mut sub) in q_sub.iter_mut(w) {
            if ties.ties.iter().any(|t| t.in_service)
                && sub.child.has_internal_angle_ref_recursive()
            {
                return true;
            }
        }
        false
    }

    /// Execute one pure dataflow condensation step on this child subdomain:
    /// runs Child's standard `SolverPre -> assemble_residual -> SolverUpdate(Condense)`,
    /// solves multi-RHS sensitivities using ONLY `SubdomainSensitivityTable`, and writes
    /// `SubdomainCondensedFrame`!
    pub fn condense_subdomain_step(
        &mut self,
        iter: usize,
        opts: &HostSolveOptions,
    ) -> Result<(), String> {
        let (n_ties, n_scalars, active_ties, track_dalpha) = {
            let inbound = self.world().resource::<SubdomainInboundFrame>();
            let nt = inbound.parent_v.len();
            let act = (0..nt)
                .filter(|&r| inbound.tie_in_service.get(r).copied().unwrap_or(true))
                .count();
            (nt, inbound.scalar_lambda.len(), act, inbound.track_dalpha)
        };
        if n_ties == 0 {
            return Ok(());
        }

        let prev_status = self.world().resource::<SubdomainCondensedFrame>().status;

        // Case A: All parent tie-lines are out of service (`b_active == 0`)!
        if active_ties == 0 {
            if !self.has_internal_angle_ref_recursive() {
                // Passive unenergized island -> clean `IslandedBlackout` (no singular KLU call!)
                {
                    let mut st = self.world_mut().resource_mut::<HostState>();
                    st.v.fill(Complex64::new(0.0, 0.0));
                    st.v_m.fill(0.0);
                    st.v_a.fill(0.0);
                    st.inv_vmag.fill(0.0);
                    st.dx_0.fill(0.0);
                    st.du.fill(0.0);
                    st.extra_mismatch = 0.0;
                    st.force_continue = false;
                }
                {
                    let mut sc = self.world_mut().resource_mut::<SubdomainCondenseScratch>();
                    sc.n_ties = 0;
                    sc.n_scalars = 0;
                    sc.has_dalpha = false;
                    sc.alpha_col = 0;
                    sc.recovered_dx.fill(0.0);
                    sc.recovered_du.fill(0.0);
                }
                {
                    let mut out = self.world_mut().resource_mut::<SubdomainCondensedFrame>();
                    out.status = SubdomainStatus::IslandedBlackout;
                    out.n_ties = n_ties;
                    out.n_scalars = n_scalars;
                    out.s_parent.resize(n_ties, Complex64::new(0.0, 0.0));
                    out.s_parent.fill(Complex64::new(0.0, 0.0));
                    out.tie_export_pu.resize(n_ties, Complex64::new(0.0, 0.0));
                    out.tie_export_pu.fill(Complex64::new(0.0, 0.0));
                    out.dj_ties.resize(n_ties * n_ties, [[0.0; 2]; 2]);
                    out.dj_ties.fill([[0.0; 2]; 2]);
                    out.u_scalar.resize(n_ties * n_scalars, [0.0; 2]);
                    out.u_scalar.fill([0.0; 2]);
                    out.db_parent.resize(n_ties, [0.0; 2]);
                    out.db_parent.fill([0.0; 2]);
                    out.child_mismatch = 0.0;
                    out.child_force_continue = false;
                }
                return Ok(());
            }

            // Internal angle reference present (e.g. GFM-VSC / droop source) -> seamless energized island!
            if prev_status == SubdomainStatus::IslandedBlackout {
                let grid = self.world().resource::<HostGrid>().clone();
                self.world_mut()
                    .resource_mut::<HostState>()
                    .reset_to_init(&grid);
            }
            self.prepare_iteration(iter);
            self.run_pre();
            if let Some(err) = self.world().resource::<HostState>().last_error.clone() {
                return Err(err);
            }
            let child_mismatch = self.assemble_residual();
            let child_force_continue = self.world().resource::<HostState>().force_continue;
            self.world_mut().resource_mut::<HostState>().mode = SolveMode::Condense;
            self.run_update()?;

            let mut solve_err: Option<String> = None;
            self.world_mut()
                .resource_scope(|world, grid: Mut<HostGrid>| {
                    world.resource_scope(|world, child_ports: Mut<PortStampTable>| {
                        world.resource_scope(|world, child_border: Mut<BorderTable>| {
                            world.resource_scope(|world, child_state: Mut<HostState>| {
                                world.resource_scope(
                                    |world, mut scratch: Mut<SubdomainCondenseScratch>| {
                                        let scratch = &mut *scratch;
                                        let n_state = grid.n_state();
                                        let n_active = grid.n_active();
                                        let npq = grid.npq;
                                        let k_child = child_border.len();
                                        let isl_cols = 1
                                            + usize::from(track_dalpha)
                                            + world.resource::<EventTable>().selected.len();
                                        scratch.n_ties = 0;
                                        scratch.n_scalars = 0;
                                        scratch.has_dalpha = track_dalpha;
                                        scratch.alpha_col = 1;
                                        scratch.sol_x.resize_zero(n_state, isl_cols);
                                        scratch.sol_u.resize_zero(k_child, isl_cols);
                                        scratch.sol_x.col_mut(0).copy_from_slice(&child_state.dx_0);
                                        let res_u = scratch.sol_u.col_mut(0);
                                        for (i, port) in child_border.ports().iter().enumerate() {
                                            res_u[i] = -port.phi;
                                        }
                                        if track_dalpha {
                                            for i in 0..n_active {
                                                let (dp, dq) =
                                                    super::cpf_adapter::host_bus_dalpha_pq(
                                                        &grid,
                                                        &child_ports,
                                                        i,
                                                        true,
                                                    );
                                                if dp != 0.0 {
                                                    scratch.sol_x.col_mut(1)[i] += dp;
                                                }
                                                if i < npq && dq != 0.0 {
                                                    scratch.sol_x.col_mut(1)[n_active + i] += dq;
                                                }
                                            }
                                            for pv_bus in npq..grid.n_host {
                                                if let Some(b_row) =
                                                    child_border.vm_border_of(pv_bus)
                                                {
                                                    let (_, dq) =
                                                        super::cpf_adapter::host_bus_dalpha_pq(
                                                            &grid,
                                                            &child_ports,
                                                            pv_bus,
                                                            false,
                                                        );
                                                    if dq != 0.0 {
                                                        scratch.sol_u.col_mut(1)[b_row] += dq;
                                                    }
                                                }
                                            }
                                            for (b_row, port) in
                                                child_border.ports().iter().enumerate()
                                            {
                                                if port.b_u != 0.0 {
                                                    scratch.sol_u.col_mut(1)[b_row] += port.b_u;
                                                }
                                            }
                                        }
                                        let events = world.resource::<EventTable>();
                                        recursive::stamp_columns(events, scratch);
                                        let fallback =
                                            (!events.active).then_some(opts.schur_damping);
                                        let mut ws = world.resource_mut::<MatrixWorkspace<S>>();
                                        if let Err(err) = ws.solve_bordered_block(
                                            n_state,
                                            &child_border,
                                            opts,
                                            true,
                                            &mut scratch.sol_x,
                                            &mut scratch.sol_u,
                                            fallback,
                                        ) {
                                            solve_err = Some(err);
                                            return;
                                        }
                                        let mut out =
                                            world.resource_mut::<SubdomainCondensedFrame>();
                                        out.status = SubdomainStatus::IslandedEnergized;
                                        out.n_ties = n_ties;
                                        out.n_scalars = n_scalars;
                                        out.s_parent.resize(n_ties, Complex64::new(0.0, 0.0));
                                        out.s_parent.fill(Complex64::new(0.0, 0.0));
                                        out.tie_export_pu.resize(n_ties, Complex64::new(0.0, 0.0));
                                        out.tie_export_pu.fill(Complex64::new(0.0, 0.0));
                                        out.dj_ties.resize(n_ties * n_ties, [[0.0; 2]; 2]);
                                        out.dj_ties.fill([[0.0; 2]; 2]);
                                        out.u_scalar.resize(n_ties * n_scalars, [0.0; 2]);
                                        out.u_scalar.fill([0.0; 2]);
                                        out.db_parent.resize(n_ties, [0.0; 2]);
                                        out.db_parent.fill([0.0; 2]);
                                        out.child_mismatch = child_mismatch;
                                        out.child_force_continue = child_force_continue;
                                    },
                                );
                            });
                        });
                    });
                });
            if let Some(err) = solve_err {
                return Err(err);
            }
            return Ok(());
        }

        // Re-energizing a previously blacked-out passive island -> restore clean `v_init`
        if prev_status == SubdomainStatus::IslandedBlackout {
            let grid = self.world().resource::<HostGrid>().clone();
            self.world_mut()
                .resource_mut::<HostState>()
                .reset_to_init(&grid);
        }

        self.prepare_iteration(iter);
        self.run_pre();
        if let Some(err) = self.world().resource::<HostState>().last_error.clone() {
            return Err(err);
        }
        let child_mismatch = self.assemble_residual();
        let child_force_continue = self.world().resource::<HostState>().force_continue;

        self.world_mut().resource_mut::<HostState>().mode = SolveMode::Condense;
        self.run_update()?;

        // Pure linear algebra multi-RHS solve (zero business plugin knowledge!)
        let alpha_col = 1 + 2 * n_ties + n_scalars;
        let total_cols = alpha_col
            + usize::from(track_dalpha)
            + self.world().resource::<EventTable>().selected.len();
        let mut solve_err: Option<String> = None;

        self.world_mut()
            .resource_scope(|world, grid: Mut<HostGrid>| {
                world.resource_scope(|world, child_ports: Mut<PortStampTable>| {
                    world.resource_scope(|world, child_border: Mut<BorderTable>| {
                        world.resource_scope(|world, child_state: Mut<HostState>| {
                            world.resource_scope(|world, sens: Mut<SubdomainSensitivityTable>| {
                                world.resource_scope(
                                    |world, mut scratch: Mut<SubdomainCondenseScratch>| {
                                        let scratch = &mut *scratch;
                                        let n_state = grid.n_state();
                                        let n_active = grid.n_active();
                                        let npq = grid.npq;
                                        let k_child = child_border.len();

                                        scratch.n_ties = n_ties;
                                        scratch.n_scalars = n_scalars;
                                        scratch.has_dalpha = track_dalpha;
                                        scratch.alpha_col = alpha_col;
                                        scratch.sol_x.resize_zero(n_state, total_cols);
                                        scratch.sol_u.resize_zero(k_child, total_cols);

                                        // Column 0: residual (-J_AA^{-1} F_A, -phi)
                                        scratch.sol_x.col_mut(0).copy_from_slice(&child_state.dx_0);
                                        let res_u = scratch.sol_u.col_mut(0);
                                        for (i, port) in child_border.ports().iter().enumerate() {
                                            res_u[i] = -port.phi;
                                        }

                                        // Columns 1..1+2b: physical tie-line sensitivities
                                        for r in 0..n_ties {
                                            let c_bus = sens.tie_perm[r];
                                            let j_gs = sens.tie_lin[r].j_gs;
                                            let kappa = if c_bus < n_active {
                                                child_ports
                                                    .get_by_host(c_bus)
                                                    .map_or(0.0, |e| e.kappa)
                                            } else {
                                                0.0
                                            };
                                            for dof in 0..2 {
                                                let col = 1 + 2 * r + dof;
                                                if c_bus < n_active {
                                                    scratch.sol_x.col_mut(col)[c_bus] +=
                                                        j_gs[0][dof] - kappa * j_gs[1][dof];
                                                } else {
                                                    for (b_row, port) in
                                                        child_border.ports().iter().enumerate()
                                                    {
                                                        if port.active_balance == Some(c_bus) {
                                                            scratch.sol_u.col_mut(col)[b_row] +=
                                                                j_gs[0][dof];
                                                        }
                                                    }
                                                }
                                                if c_bus < npq {
                                                    scratch.sol_x.col_mut(col)[n_active + c_bus] +=
                                                        j_gs[1][dof];
                                                } else if c_bus < grid.n_host
                                                    && let Some(b_row) = child_border
                                                        .vm_border_of(c_bus)
                                                        .filter(|&j| {
                                                            !child_border.ports()[j].voltage_pin
                                                        })
                                                {
                                                    scratch.sol_u.col_mut(col)[b_row] +=
                                                        j_gs[1][dof];
                                                }
                                            }
                                        }
                                        // Generic child plugin border sensitivities wrt parent tie DOFs
                                        for &(r, dof, b_row, val) in &sens.tie_border_sens {
                                            if r < n_ties && dof < 2 && b_row < k_child {
                                                scratch.sol_u.col_mut(1 + 2 * r + dof)[b_row] +=
                                                    val;
                                            }
                                        }

                                        // Columns 1+2b..1+2b+m: generic external scalar columns
                                        for &(j, c_bus, dp, dq) in &sens.scalar_bus_sens {
                                            if j >= n_scalars || c_bus >= grid.n_host {
                                                continue;
                                            }
                                            let col = 1 + 2 * n_ties + j;
                                            if c_bus < n_active {
                                                let kappa = child_ports
                                                    .get_by_host(c_bus)
                                                    .map_or(0.0, |e| e.kappa);
                                                scratch.sol_x.col_mut(col)[c_bus] +=
                                                    dp - kappa * dq;
                                            } else if dp != 0.0 {
                                                for (b_row, port) in
                                                    child_border.ports().iter().enumerate()
                                                {
                                                    if port.active_balance == Some(c_bus) {
                                                        scratch.sol_u.col_mut(col)[b_row] += dp;
                                                    }
                                                }
                                            }
                                            if dq != 0.0 {
                                                if c_bus < npq {
                                                    scratch.sol_x.col_mut(col)[n_active + c_bus] +=
                                                        dq;
                                                } else if let Some(b_row) =
                                                    child_border.vm_border_of(c_bus).filter(|&j| {
                                                        !child_border.ports()[j].voltage_pin
                                                    })
                                                {
                                                    scratch.sol_u.col_mut(col)[b_row] += dq;
                                                }
                                            }
                                        }

                                        // Optional column `1+2b+m`: loading-factor sensitivity `dF_child / dalpha`
                                        if track_dalpha {
                                            for i in 0..n_active {
                                                let (dp, dq) =
                                                    super::cpf_adapter::host_bus_dalpha_pq(
                                                        &grid,
                                                        &child_ports,
                                                        i,
                                                        true,
                                                    );
                                                if dp != 0.0 {
                                                    scratch.sol_x.col_mut(alpha_col)[i] += dp;
                                                }
                                                if i < npq && dq != 0.0 {
                                                    scratch.sol_x.col_mut(alpha_col)
                                                        [n_active + i] += dq;
                                                }
                                            }
                                            for pv_bus in npq..grid.n_host {
                                                if let Some(b_row) =
                                                    child_border.vm_border_of(pv_bus)
                                                {
                                                    let (_, dq) =
                                                        super::cpf_adapter::host_bus_dalpha_pq(
                                                            &grid,
                                                            &child_ports,
                                                            pv_bus,
                                                            false,
                                                        );
                                                    if dq != 0.0 {
                                                        scratch.sol_u.col_mut(alpha_col)[b_row] +=
                                                            dq;
                                                    }
                                                }
                                            }
                                            for (b_row, port) in
                                                child_border.ports().iter().enumerate()
                                            {
                                                if port.b_u != 0.0 {
                                                    scratch.sol_u.col_mut(alpha_col)[b_row] +=
                                                        port.b_u;
                                                }
                                            }
                                        }

                                        let events = world.resource::<EventTable>();
                                        recursive::stamp_columns(events, scratch);
                                        let fallback =
                                            (!events.active).then_some(opts.schur_damping);
                                        let mut ws = world.resource_mut::<MatrixWorkspace<S>>();
                                        if let Err(err) = ws.solve_bordered_block(
                                            n_state,
                                            &child_border,
                                            opts,
                                            true,
                                            &mut scratch.sol_x,
                                            &mut scratch.sol_u,
                                            fallback,
                                        ) {
                                            solve_err = Some(err);
                                            return;
                                        }

                                        // Project condensed port responses onto `SubdomainCondensedFrame`
                                        let mut out =
                                            world.resource_mut::<SubdomainCondensedFrame>();
                                        out.status = SubdomainStatus::Interconnected;
                                        out.n_ties = n_ties;
                                        out.n_scalars = n_scalars;
                                        out.s_parent.resize(n_ties, Complex64::new(0.0, 0.0));
                                        out.tie_export_pu.resize(n_ties, Complex64::new(0.0, 0.0));
                                        out.dj_ties.resize(n_ties * n_ties, [[0.0; 2]; 2]);
                                        out.dj_ties.fill([[0.0; 2]; 2]);
                                        out.u_scalar.resize(n_ties * n_scalars, [0.0; 2]);
                                        out.u_scalar.fill([0.0; 2]);
                                        out.db_parent.resize(n_ties, [0.0; 2]);
                                        out.db_parent.fill([0.0; 2]);
                                        out.child_mismatch = child_mismatch;
                                        out.child_force_continue = child_force_continue;

                                        let read_child_dx =
                                            |col: usize, c_bus: usize| -> [f64; 2] {
                                                let d_va = if c_bus < n_active {
                                                    scratch.sol_x.col(col)[c_bus]
                                                } else {
                                                    0.0
                                                };
                                                let d_vm = if c_bus < npq {
                                                    scratch.sol_x.col(col)[n_active + c_bus]
                                                } else if c_bus < grid.n_host
                                                    && let Some(b_row) =
                                                        child_border.vm_border_of(c_bus)
                                                {
                                                    scratch.sol_u.col(col)[b_row]
                                                } else {
                                                    0.0
                                                };
                                                [d_va, d_vm]
                                            };

                                        for r in 0..n_ties {
                                            let c_bus = sens.tie_perm[r];
                                            let lin = sens.tie_lin[r];
                                            out.tie_export_pu[r] = -lin.s_s;
                                            let d0 = read_child_dx(0, c_bus);
                                            let shift = mat2_vec(lin.j_sg, d0);
                                            out.s_parent[r] =
                                                lin.s_s + Complex64::new(shift[0], shift[1]);

                                            for q in 0..n_ties {
                                                let mut blk = if r == q {
                                                    lin.j_ss_dir
                                                } else {
                                                    [[0.0; 2]; 2]
                                                };
                                                for dof in 0..2 {
                                                    let dq_c =
                                                        read_child_dx(1 + 2 * q + dof, c_bus);
                                                    let prod = mat2_vec(lin.j_sg, dq_c);
                                                    blk[0][dof] -= prod[0];
                                                    blk[1][dof] -= prod[1];
                                                }
                                                out.dj_ties[r * n_ties + q] = blk;
                                            }

                                            for j in 0..n_scalars {
                                                let dj_c = read_child_dx(1 + 2 * n_ties + j, c_bus);
                                                let prod = mat2_vec(lin.j_sg, dj_c);
                                                out.u_scalar[r * n_scalars + j] =
                                                    [-prod[0], -prod[1]];
                                            }

                                            if track_dalpha {
                                                let da_c = read_child_dx(alpha_col, c_bus);
                                                let prod = mat2_vec(lin.j_sg, da_c);
                                                out.db_parent[r] = [-prod[0], -prod[1]];
                                            }
                                        }
                                    },
                                );
                            });
                        });
                    });
                });
            });

        if let Some(err) = solve_err {
            return Err(err);
        }
        Ok(())
    }

    /// Combine `(recovered_dx, recovered_du)` from `SubdomainRecoveryFrame` and (in `Newton` mode)
    /// recursively tighten global damping across this child and any nested grandchildren.
    pub fn recover_subdomain_damping(&mut self, parent_damp: f64, mode: SolveMode) -> f64 {
        if self.world().resource::<SubdomainCondensedFrame>().status
            == SubdomainStatus::IslandedBlackout
        {
            return parent_damp;
        }
        let is_tangent = mode == SolveMode::Tangent;
        let mut damp = parent_damp;
        let mut rec_d_alpha = 0.0_f64;
        self.world_mut()
            .resource_scope(|world, grid: Mut<HostGrid>| {
                world.resource_scope(|world, child_border: Mut<BorderTable>| {
                    world.resource_scope(|world, mut child_state: Mut<HostState>| {
                        world.resource_scope(|world, rec: Mut<SubdomainRecoveryFrame>| {
                            world.resource_scope(
                                |world, mut scratch: Mut<SubdomainCondenseScratch>| {
                                    let scratch = &mut *scratch;
                                    let n_state = grid.n_state();
                                    let k_child = child_border.len();
                                    let n_ties = scratch.n_ties;
                                    let n_scalars = scratch.n_scalars;
                                    rec_d_alpha = rec.d_alpha;
                                    child_state.d_alpha = rec_d_alpha;

                                    scratch.recovered_dx.resize(n_state, 0.0);
                                    scratch.recovered_du.resize(k_child, 0.0);
                                    if is_tangent || scratch.sol_x.n_cols() == 0 {
                                        scratch.recovered_dx.fill(0.0);
                                        scratch.recovered_du.fill(0.0);
                                    } else {
                                        scratch.recovered_dx.copy_from_slice(scratch.sol_x.col(0));
                                        scratch.recovered_du.copy_from_slice(scratch.sol_u.col(0));
                                    }

                                    for r in 0..n_ties.min(rec.dv_parent.len()) {
                                        for dof in 0..2 {
                                            let dv = rec.dv_parent[r][dof];
                                            if dv == 0.0 {
                                                continue;
                                            }
                                            let col = 1 + 2 * r + dof;
                                            if col < scratch.sol_x.n_cols() {
                                                let lx = scratch.sol_x.col(col);
                                                for i in 0..n_state {
                                                    scratch.recovered_dx[i] -= lx[i] * dv;
                                                }
                                                let lu = scratch.sol_u.col(col);
                                                for i in 0..k_child {
                                                    scratch.recovered_du[i] -= lu[i] * dv;
                                                }
                                            }
                                        }
                                    }

                                    for j in 0..n_scalars.min(rec.d_scalar.len()) {
                                        let dl = rec.d_scalar[j];
                                        if dl == 0.0 {
                                            continue;
                                        }
                                        let col = 1 + 2 * n_ties + j;
                                        if col < scratch.sol_x.n_cols() {
                                            let lx = scratch.sol_x.col(col);
                                            for i in 0..n_state {
                                                scratch.recovered_dx[i] -= lx[i] * dl;
                                            }
                                            let lu = scratch.sol_u.col(col);
                                            for i in 0..k_child {
                                                scratch.recovered_du[i] -= lu[i] * dl;
                                            }
                                        }
                                    }

                                    if scratch.has_dalpha
                                        && rec_d_alpha != 0.0
                                        && scratch.alpha_col < scratch.sol_x.n_cols()
                                    {
                                        let col = scratch.alpha_col;
                                        let lx = scratch.sol_x.col(col);
                                        for i in 0..n_state {
                                            scratch.recovered_dx[i] -= lx[i] * rec_d_alpha;
                                        }
                                        let lu = scratch.sol_u.col(col);
                                        for i in 0..k_child {
                                            scratch.recovered_du[i] -= lu[i] * rec_d_alpha;
                                        }
                                    }

                                    if is_tangent {
                                        recursive::recover_eta(world.resource(), scratch);
                                    }
                                    if !is_tangent {
                                        let npq = grid.npq;
                                        let n_active = grid.n_active();
                                        for i in 0..n_active {
                                            let dva = scratch.recovered_dx[i].abs();
                                            if damp * dva > MAX_SUBDOMAIN_DVA_RAD {
                                                damp = damp.min(MAX_SUBDOMAIN_DVA_RAD / dva);
                                            }
                                        }
                                        for i in 0..npq {
                                            damp = tighten_vm_damping(
                                                damp,
                                                child_state.v_m[i],
                                                scratch.recovered_dx[n_active + i],
                                                0.1,
                                                Some(MAX_SUBDOMAIN_DVM_PU),
                                            );
                                        }
                                        for (b_idx, port) in child_border.ports().iter().enumerate()
                                        {
                                            if let Some(s) = port.host_pv_bus {
                                                damp = tighten_vm_damping(
                                                    damp,
                                                    child_state.v_m[s],
                                                    scratch.recovered_du[b_idx],
                                                    0.1,
                                                    Some(MAX_SUBDOMAIN_DVM_PU),
                                                );
                                            }
                                        }
                                        damp = tighten_local_damping(
                                            world,
                                            &grid,
                                            &child_border,
                                            &scratch.recovered_dx,
                                            &scratch.recovered_du,
                                            rec_d_alpha,
                                            damp,
                                        );
                                    }
                                },
                            );
                        });
                    });
                });
            });

        // Recursively propagate `(recovered_dx, recovered_du)` into any live nested grandchildren!
        let has_nested = self
            .world_mut()
            .query_filtered::<&SubdomainHost<S>, Without<FrozenExternalEquivalent>>()
            .iter(self.world())
            .next()
            .is_some();
        if has_nested || is_tangent {
            let (rec_dx, rec_du) = {
                let s = self.world().resource::<SubdomainCondenseScratch>();
                (s.recovered_dx.clone(), s.recovered_du.clone())
            };
            {
                let mut st = self.world_mut().resource_mut::<HostState>();
                st.dx_0.copy_from_slice(&rec_dx);
                st.du.clear();
                st.du.extend_from_slice(&rec_du);
                st.d_alpha = rec_d_alpha;
                st.mode = mode;
                st.damping = damp;
            }
            if has_nested {
                damp = self.recover_descendants(damp, mode);
            }
        }
        damp
    }

    pub(super) fn recover_descendants(&mut self, mut damp: f64, mode: SolveMode) -> f64 {
        self.world_mut()
            .resource_scope(|world, grid: Mut<HostGrid>| {
                world.resource_scope(|world, border: Mut<BorderTable>| {
                    world.resource_scope(|world, state: Mut<HostState>| {
                        let mut q_sub = world.query_filtered::<(
                                &ElementId,
                                &TieLinePorts,
                                &mut SubdomainHost<S>,
                            ), Without<FrozenExternalEquivalent>>();
                        for (eid, ties, mut sub) in q_sub.iter_mut(world) {
                            {
                                let mut rec = sub
                                    .child
                                    .world_mut()
                                    .resource_mut::<SubdomainRecoveryFrame>();
                                rec.dv_parent.resize(ties.ties.len(), [0.0; 2]);
                                for tie in &ties.ties {
                                    let (dva, dvm) =
                                        host_bus_increment(&grid, &border, &state, tie.parent_perm);
                                    rec.dv_parent[tie.slot] = [dva, dvm];
                                }
                                scalar_increments(&border, &state, eid.0, &mut rec);
                                rec.d_alpha = state.d_alpha;
                            }
                            damp = sub.child.recover_subdomain_damping(damp, mode);
                        }
                    });
                });
            });
        damp
    }

    /// Apply unified global `damping` by pushing `(recovered_dx, recovered_du)` and executing
    /// Child's standard `SolverPost` (handling both `Newton` recovery and `Tangent` prediction
    /// across all installed plugins and grandchildren with zero manual component enumeration!).
    pub fn apply_subdomain_recovery(&mut self, damping: f64, mode: SolveMode) {
        if self.world().resource::<SubdomainCondensedFrame>().status
            == SubdomainStatus::IslandedBlackout
        {
            return;
        }
        let rec_d_alpha = self.world().resource::<SubdomainRecoveryFrame>().d_alpha;
        let (rec_dx, rec_du) = {
            let s = self.world().resource::<SubdomainCondenseScratch>();
            (s.recovered_dx.clone(), s.recovered_du.clone())
        };
        {
            let mut st = self.world_mut().resource_mut::<HostState>();
            st.dx_0.copy_from_slice(&rec_dx);
            st.du.clear();
            st.du.extend_from_slice(&rec_du);
            st.d_alpha = rec_d_alpha;
            st.mode = mode;
            st.damping = damping;
        }
        self.world_mut().resource_mut::<SubdomainApplyGuard>().0 = Some(damping);
        self.run_post();
        self.world_mut().resource_mut::<SubdomainApplyGuard>().0 = None;
        self.world_mut().resource_mut::<HostState>().mode = SolveMode::Newton;
        if rec_d_alpha != 0.0 {
            self.world_mut().resource_mut::<HostState>().loading_alpha += damping * rec_d_alpha;
        }
    }
}

// ============================================================================
// 6. Parent-Side `SubdomainPlugin<S>` (Pure Sync-Point Data Exchange)
// ============================================================================

/// Parent-side plugin enabling composable, arbitrarily nested [`SubdomainHost`] entities.
pub struct SubdomainPlugin<S: Solve + Default + Send + Sync + 'static = DefaultSolver> {
    _marker: PhantomData<S>,
}

impl<S: Solve + Default + Send + Sync + 'static> Default for SubdomainPlugin<S> {
    fn default() -> Self {
        Self {
            _marker: PhantomData,
        }
    }
}

impl<S: Solve + Default + Send + Sync + 'static> Plugin for SubdomainPlugin<S> {
    fn build(&self, app: &mut App) {
        if !app.is_plugin_added::<ConstraintSchedulePlugin>() {
            app.add_plugins(ConstraintSchedulePlugin);
        }
        recursive::install::<S>(app);
        app.init_resource::<SubdomainApplyGuard>()
            .init_resource::<TieLineCommandPipe>();

        app.add_systems(
            SolverValidate,
            claim_subdomain_angle_ref_system::<S>
                .after(ValidateSet::ClaimDofs)
                .before(ValidateSet::Finalize),
        );
        app.add_systems(
            SolverCompile,
            compile_and_sync_subdomains_system::<S>.in_set(CompileSet::ReserveBorders),
        );
        app.add_systems(SolverReset, reset_subdomains_system::<S>);
        app.add_systems(SolverSaveCheckpoint, save_subdomains_checkpoint_system::<S>);
        app.add_systems(SolverRollback, rollback_subdomains_checkpoint_system::<S>);
        app.add_systems(SolverSyncLoading, sync_subdomains_loading_system::<S>);
        app.add_systems(
            SolverPre,
            (
                drain_tie_line_commands_system::<S>.before(subdomain_condense_sync_system::<S>),
                subdomain_condense_sync_system::<S>,
                frozen_subdomain_eval_system::<S>.after(drain_tie_line_commands_system::<S>),
            )
                .in_set(PreSet::Condense1Port),
        );
        app.add_systems(
            SolverPre,
            subdomain_emit_tie_borders_system::<S>.in_set(PreSet::EmitBorders),
        );
        app.add_systems(
            SolverPost,
            (
                subdomain_compute_damping_system::<S>.in_set(PostSet::ComputeDamping),
                subdomain_apply_recovery_system::<S>.in_set(PostSet::ApplyUpdates),
            ),
        );
    }
}

/// Propagates angle-reference ownership bottom-up from anchored subdomains onto Parent's
/// `DofOwnershipTable` (enabling 0-Slack pure Vertex-Separator Skeletons `Gamma`), while
/// marking all tie-attachment buses with `EXTERNAL_PORT` so they are never leaf-condensed.
fn claim_subdomain_angle_ref_system<S: Solve + Default + Send + Sync + 'static>(
    mut dof: ResMut<DofOwnershipTable>,
    mut q: Query<(&TieLinePorts, &mut SubdomainHost<S>)>,
) {
    let n_slots = dof.bits.len();
    if n_slots == 0 {
        return;
    }
    let subworld = dof.subworld_mode;

    // Tiny Union-Find merging Parent's existing `island_of_slot` with active subdomain tie cliques
    let mut parent: Vec<usize> = (0..n_slots).collect();
    fn find(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    fn union(p: &mut [usize], a: usize, b: usize) {
        let ra = find(p, a);
        let rb = find(p, b);
        if ra != rb {
            p[ra] = rb;
        }
    }

    let mut isl_rep = vec![usize::MAX; dof.n_islands];
    for slot in 0..n_slots {
        let isl = dof.island_of_slot[slot];
        if isl < isl_rep.len() {
            if isl_rep[isl] == usize::MAX {
                isl_rep[isl] = slot;
            } else {
                union(&mut parent, isl_rep[isl], slot);
            }
        }
    }

    let mut comp_anchored = vec![false; n_slots];
    let mask = DofOwnershipTable::VA_ROW | DofOwnershipTable::ANGLE_REF;
    for slot in 0..n_slots {
        if (dof.bits[slot] & mask) != 0 {
            let r = find(&mut parent, slot);
            comp_anchored[r] = true;
        }
    }

    let mut sub_anchored_slots: Vec<usize> = Vec::new();
    for (ties, mut sub) in &mut q {
        let mut first_slot: Option<usize> = None;
        for tie in &ties.ties {
            let slot = if subworld {
                tie.parent_orig
            } else {
                tie.parent_perm
            };
            if slot < n_slots {
                dof.set(slot, DofOwnershipTable::EXTERNAL_PORT);
                if tie.in_service {
                    if let Some(f) = first_slot {
                        union(&mut parent, f, slot);
                    } else {
                        first_slot = Some(slot);
                    }
                }
            }
        }
        if let Some(f) = first_slot
            && sub.child.has_internal_angle_ref_recursive()
        {
            sub_anchored_slots.push(f);
        }
    }

    // Re-propagate anchored flags across merged union-find roots
    for slot in 0..n_slots {
        if (dof.bits[slot] & mask) != 0 {
            let r = find(&mut parent, slot);
            comp_anchored[r] = true;
        }
    }
    for slot in sub_anchored_slots {
        let r = find(&mut parent, slot);
        comp_anchored[r] = true;
    }

    for slot in 0..n_slots {
        let r = find(&mut parent, slot);
        if comp_anchored[r] {
            dof.set(slot, DofOwnershipTable::ANGLE_REF);
        }
    }
}

fn drain_tie_line_commands_system<S: Solve + Default + Send + Sync + 'static>(
    mut pipe: ResMut<TieLineCommandPipe>,
    mut q: Query<(&mut TieLinePorts, &mut SubdomainHost<S>)>,
) {
    if pipe.is_empty() {
        return;
    }
    let cmds: Vec<TieLineCommand> = pipe.queue.drain(..).collect();
    for cmd in cmds {
        match cmd {
            TieLineCommand::SetInService { tie_id, in_service } => {
                let mut matched = false;
                for (mut ties, _) in &mut q {
                    for tie in &mut ties.ties {
                        if tie.tie_id == tie_id {
                            tie.in_service = in_service;
                            matched = true;
                        }
                    }
                }
                if !matched {
                    for (_, mut sub) in &mut q {
                        sub.child.push_tie_line_command(cmd);
                    }
                }
            }
        }
    }
}

fn compile_and_sync_subdomains_system<S: Solve + Default + Send + Sync + 'static>(
    grid: Res<HostGrid>,
    mut state: ResMut<HostState>,
    mut q: Query<(&mut TieLinePorts, &mut SubdomainHost<S>)>,
) {
    if state.last_error.is_some() {
        return;
    }
    for (mut ties, mut sub) in &mut q {
        if let Err(err) = sub.child.ensure_compiled() {
            state.last_error = Some(format!("Subdomain compile error: {err}"));
            return;
        }
        for tie in &mut ties.ties {
            if tie.parent_orig < grid.orig_to_host_perm.len() {
                let p = grid.orig_to_host_perm[tie.parent_orig];
                if p != usize::MAX {
                    tie.parent_perm = p;
                }
            }
        }
    }
}

fn reset_subdomains_system<S: Solve + Default + Send + Sync + 'static>(
    mut q: Query<&mut SubdomainHost<S>, Without<FrozenExternalEquivalent>>,
) {
    for mut sub in &mut q {
        sub.child.push_command(HostCommand::ResetVoltagesToInit);
        sub.child.flush_commands();
        sub.child.world_mut().run_schedule(SolverReset);
    }
}

fn save_subdomains_checkpoint_system<S: Solve + Default + Send + Sync + 'static>(
    mut q: Query<&mut SubdomainHost<S>>,
) {
    for mut sub in &mut q {
        sub.child.save_checkpoint();
    }
}

fn rollback_subdomains_checkpoint_system<S: Solve + Default + Send + Sync + 'static>(
    mut q: Query<&mut SubdomainHost<S>>,
) {
    for mut sub in &mut q {
        sub.child.rollback_checkpoint();
    }
}

fn sync_subdomains_loading_system<S: Solve + Default + Send + Sync + 'static>(
    state: Res<HostState>,
    mut q: Query<&mut SubdomainHost<S>>,
) {
    let alpha = state.loading_alpha;
    for mut sub in &mut q {
        sub.child.push_command(HostCommand::SetLoading(alpha));
        sub.child.flush_commands();
    }
}

fn frozen_subdomain_eval_system<S: Solve + Default + Send + Sync + 'static>(
    mut ports: ResMut<PortStampTable>,
    state: Res<HostState>,
    mut q: Query<(
        &TieLinePorts,
        &FrozenExternalEquivalent,
        &mut SubdomainHost<S>,
    )>,
) {
    if state.last_error.is_some() {
        return;
    }
    for (ties, eq, mut sub) in &mut q {
        let b = ties.ties.len();
        if b == 0 {
            continue;
        }
        let mut dx = vec![[0.0_f64; 2]; b];
        for tie in &ties.ties {
            let p = tie.parent_perm;
            let mut dva = state.v_a[p] - eq.v_ref_va[tie.slot];
            // Wrap angle delta into (-pi, pi]
            while dva > std::f64::consts::PI {
                dva -= 2.0 * std::f64::consts::PI;
            }
            while dva < -std::f64::consts::PI {
                dva += 2.0 * std::f64::consts::PI;
            }
            dx[tie.slot] = [dva, state.v_m[p] - eq.v_ref_vm[tie.slot]];
        }
        let mut condensed = sub
            .child
            .world_mut()
            .resource_mut::<SubdomainCondensedFrame>();
        condensed.status = SubdomainStatus::Interconnected;
        condensed.n_ties = b;
        condensed.n_scalars = 0;
        condensed.s_parent.resize(b, Complex64::new(0.0, 0.0));
        condensed.tie_export_pu.resize(b, Complex64::new(0.0, 0.0));
        condensed.dj_ties.resize(b * b, [[0.0; 2]; 2]);
        condensed.dj_ties.copy_from_slice(&eq.dj_ref);
        condensed.u_scalar.clear();
        condensed.db_parent.resize(b, [0.0; 2]);
        condensed.db_parent.fill([0.0; 2]);
        condensed.child_mismatch = 0.0;
        condensed.child_force_continue = false;

        for tie in &ties.ties {
            if !tie.in_service {
                continue;
            }
            let r = tie.slot;
            let mut dp = 0.0;
            let mut dq = 0.0;
            let mut dj_same_bus = [[0.0; 2]; 2];
            for tie_q in &ties.ties {
                if !tie_q.in_service {
                    continue;
                }
                let q_idx = tie_q.slot;
                let blk = eq.dj_ref[r * b + q_idx];
                dp += blk[0][0] * dx[q_idx][0] + blk[0][1] * dx[q_idx][1];
                dq += blk[1][0] * dx[q_idx][0] + blk[1][1] * dx[q_idx][1];
                // Collapse parallel ties landing on the SAME parent bus into Channel A (zero fill-in!)
                if tie_q.parent_perm == tie.parent_perm {
                    dj_same_bus[0][0] += blk[0][0];
                    dj_same_bus[0][1] += blk[0][1];
                    dj_same_bus[1][0] += blk[1][0];
                    dj_same_bus[1][1] += blk[1][1];
                }
            }
            let s_r = eq.s_ref[r] + Complex64::new(dp, dq);
            condensed.s_parent[r] = s_r;
            condensed.tie_export_pu[r] = -s_r;
            ports.accumulate(PortStampEntry {
                host_perm_s: tie.parent_perm,
                s_port: s_r,
                dj: dj_same_bus,
                ..Default::default()
            });
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn subdomain_condense_sync_system<S: Solve + Default + Send + Sync + 'static>(
    opts: Res<HostSolveOptions>,
    cfg: Res<QlimControlConfig>,
    cpf: Option<Res<super::cpf_adapter::CpfBorderState>>,
    parent_inbound: Option<Res<SubdomainInboundFrame>>,
    events: Option<Res<EventTable>>,
    mut ports: ResMut<PortStampTable>,
    mut state: ResMut<HostState>,
    mut q: Query<(&TieLinePorts, &mut SubdomainHost<S>), Without<FrozenExternalEquivalent>>,
) {
    let s = state.as_mut();
    if s.last_error.is_some() {
        return;
    }
    let track_dalpha = cpf
        .as_ref()
        .is_some_and(|c| !matches!(c.mode, super::cpf_adapter::CpfPortMode::FixedLoading))
        || parent_inbound.as_ref().is_some_and(|ib| ib.track_dalpha);
    let plane = events
        .as_deref()
        .filter(|t| t.active && t.locate.is_none())
        .and_then(|t| t.tree.plane_for_children(cpf.as_deref()));
    for (ties, mut sub) in &mut q {
        let b = ties.ties.len();
        if b == 0 {
            continue;
        }
        // Sync Point 1 (Inbound): copy parent tie voltages, `loading_alpha`, and live `in_service` flags into Child
        sub.child
            .world_mut()
            .resource_mut::<HostState>()
            .loading_alpha = s.loading_alpha;
        if let Some(mut child_cfg) = sub
            .child
            .world_mut()
            .get_resource_mut::<QlimControlConfig>()
        {
            if cfg.qlim_active {
                child_cfg.qlim_active = true;
            }
            child_cfg.purpose = cfg.purpose;
            child_cfg.gamma_scale = cfg.gamma_scale;
            child_cfg.allow_pv_release = cfg.allow_pv_release;
        }
        {
            let mut inbound = sub
                .child
                .world_mut()
                .resource_mut::<SubdomainInboundFrame>();
            inbound.parent_v.resize(b, Complex64::new(1.0, 0.0));
            inbound.parent_vm.resize(b, 1.0);
            inbound.parent_inv_vm.resize(b, 1.0);
            inbound.tie_in_service.resize(b, true);
            inbound.gamma_scale = cfg.gamma_scale;
            inbound.loading_alpha = s.loading_alpha;
            inbound.track_dalpha = track_dalpha;
            for tie in &ties.ties {
                let p = tie.parent_perm;
                inbound.parent_v[tie.slot] = s.v[p];
                inbound.parent_vm[tie.slot] = s.v_m[p];
                inbound.parent_inv_vm[tie.slot] = s.inv_vmag[p];
                inbound.tie_in_service[tie.slot] = tie.in_service;
            }
        }

        if let Some(parent) = events.as_deref().filter(|t| t.active) {
            recursive::sync(
                parent,
                plane.clone(),
                sub.child.world_mut().resource_mut::<EventTable>().as_mut(),
            );
        }
        if let Err(err) = sub.child.condense_subdomain_step(s.iter, &opts) {
            s.last_error = Some(err);
            return;
        }

        // Sync Point 2 (Outbound): read Child's CondensedFrame -> stamp diagonal blocks & `db_parent` into Parent Channel A
        let condensed = sub.child.world().resource::<SubdomainCondensedFrame>();
        s.extra_mismatch = s.extra_mismatch.max(condensed.child_mismatch);
        s.force_continue |= condensed.child_force_continue;
        for tie in &ties.ties {
            if !tie.in_service {
                continue;
            }
            let r = tie.slot;
            let mut dj_same_bus = [[0.0; 2]; 2];
            for tie_q in &ties.ties {
                if !tie_q.in_service || tie_q.parent_perm != tie.parent_perm {
                    continue;
                }
                let blk = condensed.dj_ties[r * b + tie_q.slot];
                dj_same_bus[0][0] += blk[0][0];
                dj_same_bus[0][1] += blk[0][1];
                dj_same_bus[1][0] += blk[1][0];
                dj_same_bus[1][1] += blk[1][1];
            }
            ports.accumulate(PortStampEntry {
                host_perm_s: tie.parent_perm,
                s_port: -condensed.tie_export_pu[r],
                df: {
                    let shift = condensed.s_parent[r] + condensed.tie_export_pu[r];
                    [shift.re, shift.im]
                },
                dj: dj_same_bus,
                db: condensed.db_parent.get(r).copied().unwrap_or([0.0; 2]),
                ..Default::default()
            });
        }
    }
}

fn subdomain_emit_tie_borders_system<S: Solve + Default + Send + Sync + 'static>(
    grid: Res<HostGrid>,
    ports: Res<PortStampTable>,
    mut border: ResMut<BorderTable>,
    q: Query<(&TieLinePorts, &SubdomainHost<S>)>,
) {
    let npq = grid.npq;
    let n_active = grid.n_active();

    for (ties, sub) in &q {
        let b = ties.ties.len();
        if b < 2 {
            continue;
        }
        let condensed = sub.child.world().resource::<SubdomainCondensedFrame>();
        if condensed.status != SubdomainStatus::Interconnected {
            continue;
        }
        for tie_q in &ties.ties {
            if !tie_q.in_service {
                continue;
            }
            let q_idx = tie_q.slot;
            let q_bus = tie_q.parent_perm;
            if q_bus >= grid.n_host {
                continue;
            }
            for dof in 0..2 {
                if dof == 0 && q_bus >= n_active {
                    continue;
                }
                if dof == 1 && q_bus >= npq && border.vm_border_of(q_bus).is_none() {
                    continue;
                }
                let mut u_col = Vec::new();
                let mut vm_border_couplings = Vec::new();
                for tie_r in &ties.ties {
                    if !tie_r.in_service {
                        continue;
                    }
                    let r_idx = tie_r.slot;
                    // Same-parent-bus parallel ties are already collapsed into Channel A above!
                    if r_idx == q_idx || tie_r.parent_perm == q_bus {
                        continue;
                    }
                    let p_bus = tie_r.parent_perm;
                    if p_bus >= grid.n_host {
                        continue;
                    }
                    let blk = condensed.dj_ties[r_idx * b + q_idx];
                    if p_bus < n_active {
                        let kappa = ports.get_by_host(p_bus).map_or(0.0, |e| e.kappa);
                        let u_p = blk[0][dof] - kappa * blk[1][dof];
                        if u_p != 0.0 {
                            u_col.push((p_bus, u_p));
                        }
                    }
                    if p_bus < npq {
                        if blk[1][dof] != 0.0 {
                            u_col.push((n_active + p_bus, blk[1][dof]));
                        }
                    } else if blk[1][dof] != 0.0
                        && let Some(vm_b_row) = border.vm_border_of(p_bus)
                    {
                        vm_border_couplings.push((vm_b_row, blk[1][dof]));
                    }
                }
                if u_col.is_empty() && vm_border_couplings.is_empty() {
                    continue;
                }
                let handle = border.alloc_port(None);
                let (port, perm_to_vm) = border.port_mut_with_vm_map(handle);
                port.u_col = u_col;
                port.w_row.clear();
                port.c_row.clear();
                if dof == 0 {
                    port.w_row.push((q_bus, 1.0));
                } else if q_bus < npq {
                    port.w_row.push((n_active + q_bus, 1.0));
                } else if q_bus < perm_to_vm.len() && perm_to_vm[q_bus] != usize::MAX {
                    port.c_row.push((perm_to_vm[q_bus], 1.0));
                }
                port.c_row.push((handle.0, -1.0));
                port.phi = 0.0;
                for (vm_b_row, val) in vm_border_couplings {
                    border
                        .port_mut(BorderHandle(vm_b_row))
                        .c_row
                        .push((handle.0, val));
                }
            }
        }
    }
}

fn subdomain_compute_damping_system<S: Solve + Default + Send + Sync + 'static>(
    guard: Res<SubdomainApplyGuard>,
    grid: Res<HostGrid>,
    border: Res<BorderTable>,
    mut state: ResMut<HostState>,
    mut q: Query<
        (&ElementId, &TieLinePorts, &mut SubdomainHost<S>),
        Without<FrozenExternalEquivalent>,
    >,
) {
    if guard.0.is_some() || !state.is_step_apply_mode() {
        return;
    }
    let mode = state.mode;
    let mut damp = state.damping;
    for (eid, ties, mut sub) in &mut q {
        if ties.ties.is_empty() {
            continue;
        }
        // Sync Point 3 (Recovery): push parent tie increments directly into Child's RecoveryFrame
        {
            let mut rec = sub
                .child
                .world_mut()
                .resource_mut::<SubdomainRecoveryFrame>();
            rec.dv_parent.resize(ties.ties.len(), [0.0; 2]);
            for tie in &ties.ties {
                let (dva, dvm) = host_bus_increment(&grid, &border, &state, tie.parent_perm);
                rec.dv_parent[tie.slot] = [dva, dvm];
            }
            scalar_increments(&border, &state, eid.0, &mut rec);
            rec.d_alpha = state.d_alpha;
        }
        damp = sub.child.recover_subdomain_damping(damp, mode);
    }
    state.damping = damp;
}

fn subdomain_apply_recovery_system<S: Solve + Default + Send + Sync + 'static>(
    state: Res<HostState>,
    mut q: Query<&mut SubdomainHost<S>, Without<FrozenExternalEquivalent>>,
) {
    if !state.is_step_apply_mode() {
        return;
    }
    let damp = state.damping;
    let mode = state.mode;
    for mut sub in &mut q {
        sub.child.apply_subdomain_recovery(damp, mode);
    }
}

// ============================================================================
// 7. Pure Data `CompositeCase` + `DualKron` & `FlattenAll` Same-Source Compiler
// ============================================================================

/// Pure physical AC tie-line connecting `parent_bus` (Parent `BusID`) to `child_bus` (Child `BusID`).
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct TieBranchCase {
    pub id: u64,
    pub parent_bus: i64,
    pub child_bus: i64,
    pub branch: PiBranch,
}

/// Pure `BusID`-addressed cross-area reactive voltage control (Parent sensor -> Child actuators).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CrossAreaQControlCase {
    pub id: u64,
    pub enabled: bool,
    pub parent_sensor_bus: i64,
    pub target_vm_pu: f64,
    pub members: Vec<CoordMemberCase>,
}

#[derive(Component)]
pub(super) struct FlatInterface(pub Vec<TieBranchCase>);

/// Pure `BusID`-addressed child-localized tie-line active interchange control.
#[derive(Component, Clone, Debug)]
pub struct TieActiveInterchangeCase {
    pub id: u64,
    pub enabled: bool,
    pub target: VppInterchangeTarget,
    pub kind: VppInterchangeKind,
    pub members: Vec<CoordMemberCase>,
}

/// Local EMT-style tie-line metering emitted in [`SimResult::tie_flows`].
#[derive(Component, Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct TieFlowResult {
    pub id: u64,
    pub subdomain_id: u64,
    pub parent_bus: i64,
    pub child_bus: i64,
    pub in_service: bool,
    /// Active power delivered from child subdomain into parent host (MW).
    pub p_export_mw: f64,
    /// Reactive power delivered from child subdomain into parent host (MVAr).
    pub q_export_mvar: f64,
}

/// Recursive attachment of one child [`CompositeCase`] onto its parent via pure data tables.
pub struct SubgridAttachment {
    pub subgrid: CompositeCase,
    pub tie_branches: Vec<TieBranchCase>,
    pub cross_q_controls: Vec<CrossAreaQControlCase>,
    pub active_interchanges: Vec<TieActiveInterchangeCase>,
}

/// Pure solver-agnostic hierarchical v2 `Case` tree (zero `KronHost`, zero `perm_bus`, zero `Y_bus`).
pub struct CompositeCase {
    pub id: u64,
    pub case_world: World,
    pub subgrids: Vec<SubgridAttachment>,
}

/// BusID map returned by [`flatten_composite_case`] mapping `(subdomain_id, local_bus_id) -> flat_bus_id`.
#[derive(Clone, Debug, Default)]
pub struct FlattenedCompositeMap {
    pub bus_map: HashMap<(u64, i64), i64>,
}

impl<S: Solve + Default + Send + Sync + 'static> KronHostBuilder<S> {
    /// Compile a pure hierarchical [`CompositeCase`] directly under [`SubstructurePolicy::DualKron`]
    /// (recursive composable subdomains) or [`SubstructurePolicy::FlattenAll`] (single flat Oracle).
    pub fn from_composite_case(
        composite: &mut CompositeCase,
        policy: SubstructurePolicy,
    ) -> Result<(Self, Option<FlattenedCompositeMap>), String> {
        match policy {
            SubstructurePolicy::DualKron => {
                let builder = build_recursive_dualkron::<S>(composite, &[], &[], &[])?;
                Ok((builder, None))
            }
            SubstructurePolicy::FlattenAll => {
                let (mut flat_world, fmap) = flatten_composite_case(composite)?;
                let builder = Self::from_v2_case(&mut flat_world, SubstructurePolicy::FlattenAll)?;
                Ok((builder, Some(fmap)))
            }
        }
    }
}

fn build_recursive_dualkron<S: Solve + Default + Send + Sync + 'static>(
    composite: &mut CompositeCase,
    incoming_ties: &[TieBranchCase],
    incoming_cross_q: &[CrossAreaQControlCase],
    incoming_interchanges: &[TieActiveInterchangeCase],
) -> Result<KronHostBuilder<S>, String> {
    let mut builder = KronHostBuilder::<S>::from_v2_case(
        &mut composite.case_world,
        SubstructurePolicy::DualKron,
    )?;

    let idx_map = builder.world_mut().resource::<V2HostIndexMap>().clone();

    // 1. If this node is a child subdomain (`!incoming_ties.is_empty()`), attach unbaked
    //    `TieBoundaryPort` entities (carrying full `y_gg = y2[(1,1)]`, zero mutation to
    //    `child.y_bus_orig` so live `$N-1$` tie switching keeps `symbolic_builds == 1`!).
    if !incoming_ties.is_empty() {
        for (slot, t) in incoming_ties.iter().enumerate() {
            let child_orig = *idx_map.bus_id_to_orig.get(&t.child_bus).ok_or_else(|| {
                format!("TieBranchCase {} unknown child BusID {}", t.id, t.child_bus)
            })?;
            let y2 = t.branch.admittance_matrix_pu();
            // Port 0 = parent (s), Port 1 = child (g) => keep full unbaked 2-port admittance!
            builder.world_mut().spawn(TieBoundaryPort {
                slot,
                tie_id: t.id,
                child_orig,
                child_perm: child_orig,
                adm: TwoPortAdmittance {
                    y_gg: y2[(1, 1)],
                    y_gs: y2[(1, 0)],
                    y_sg: y2[(0, 1)],
                    y_ss: y2[(0, 0)],
                },
            });
        }
        builder = builder.add_plugin(TieBoundaryPlugin);
    }

    if !incoming_interchanges.is_empty() {
        for ic in incoming_interchanges {
            let mut members = Vec::with_capacity(ic.members.len());
            for m in &ic.members {
                let c_orig = *idx_map.bus_id_to_orig.get(&m.bus).ok_or_else(|| {
                    format!(
                        "TieActiveInterchangeCase {} unknown child BusID {}",
                        ic.id, m.bus
                    )
                })?;
                members.push(ChildActiveMember {
                    child_orig: c_orig,
                    child_perm: c_orig,
                    alpha: m.weight,
                    dp_min_pu: m.min_pu,
                    dp_max_pu: m.max_pu,
                });
            }
            let spec =
                TieActiveInterchange::new(ic.id, ic.enabled, ic.target.clone(), ic.kind, members);
            let st = TieActiveInterchangeState::from_spec(&spec);
            builder.world_mut().spawn((spec, st));
        }
        builder = builder.add_plugin(TieInterchangePlugin);
    }

    if !incoming_cross_q.is_empty() {
        for (slot, cq) in incoming_cross_q.iter().enumerate() {
            let alpha_sum: f64 = cq.members.iter().map(|m| m.weight).sum();
            let mut members = Vec::with_capacity(cq.members.len());
            for m in &cq.members {
                let c_orig = *idx_map.bus_id_to_orig.get(&m.bus).ok_or_else(|| {
                    format!(
                        "CrossAreaQControlCase {} unknown child BusID {}",
                        cq.id, m.bus
                    )
                })?;
                let alpha = m.weight / alpha_sum;
                let q0 = m.base_pu.clamp(m.min_pu, m.max_pu);
                members.push(ExternalScalarMember::reactive(
                    c_orig, alpha, q0, m.min_pu, m.max_pu,
                ));
            }
            builder.world_mut().spawn(ExternalScalarActuator {
                slot,
                id: cq.id,
                members,
            });
        }
        builder = builder.add_plugin(ExternalScalarPlugin);
    }

    // 2. Recursively compile and attach child subgrids on this host!
    let mut has_subgrids = false;
    let mut has_cross_controls = false;
    let mut child_ids = std::collections::HashSet::new();
    for att in &mut composite.subgrids {
        if !child_ids.insert(att.subgrid.id) {
            return Err(format!(
                "Duplicate subdomain {} under {}",
                att.subgrid.id, composite.id
            ));
        }
        has_subgrids = true;
        let child_id = att.subgrid.id;
        let child_host = build_recursive_dualkron::<S>(
            &mut att.subgrid,
            &att.tie_branches,
            &att.cross_q_controls,
            &att.active_interchanges,
        )?
        .build();

        let mut parent_ties = Vec::with_capacity(att.tie_branches.len());
        for (slot, t) in att.tie_branches.iter().enumerate() {
            let p_orig = *idx_map.bus_id_to_orig.get(&t.parent_bus).ok_or_else(|| {
                format!(
                    "TieBranchCase {} unknown parent BusID {}",
                    t.id, t.parent_bus
                )
            })?;
            parent_ties.push(ParentTiePort {
                slot,
                tie_id: t.id,
                parent_bus_id: t.parent_bus,
                child_bus_id: t.child_bus,
                parent_orig: p_orig,
                parent_perm: p_orig,
                in_service: true,
            });
        }

        builder.world_mut().spawn((
            ElementId(child_id),
            TieLinePorts { ties: parent_ties },
            SubdomainHost { child: child_host },
        ));

        for (slot, cq) in att.cross_q_controls.iter().enumerate() {
            has_cross_controls = true;
            let p_sensor = *idx_map
                .bus_id_to_orig
                .get(&cq.parent_sensor_bus)
                .ok_or_else(|| {
                    format!(
                        "CrossAreaQControlCase {} unknown parent sensor BusID {}",
                        cq.id, cq.parent_sensor_bus
                    )
                })?;
            let alpha_sum: f64 = cq.members.iter().map(|m| m.weight).sum();
            let mut lam_min = f64::INFINITY;
            let mut lam_max = f64::NEG_INFINITY;
            for m in &cq.members {
                let a = m.weight / alpha_sum;
                let q0 = m.base_pu.clamp(m.min_pu, m.max_pu);
                if m.min_pu.is_finite() {
                    lam_min = lam_min.min((m.min_pu - q0) / a);
                } else {
                    lam_min = f64::NEG_INFINITY;
                }
                if m.max_pu.is_finite() {
                    lam_max = lam_max.max((m.max_pu - q0) / a);
                } else {
                    lam_max = f64::INFINITY;
                }
            }
            let spec = CrossAreaControl {
                id: cq.id,
                target_subdomain: child_id,
                scalar_slot: slot,
                enabled: cq.enabled,
                sensor_orig: p_sensor,
                sensor_perm: p_sensor,
                target_vm_pu: cq.target_vm_pu,
                b_scale: 1.0,
                lambda_min: lam_min,
                lambda_max: lam_max,
            };
            let st = CrossAreaControlState::from_spec(&spec);
            builder.world_mut().spawn((spec, st));
        }
    }

    if has_subgrids {
        builder = builder.add_plugin(SubdomainPlugin::<S>::default());
    }
    if has_cross_controls {
        builder = builder.add_plugin(CrossAreaControlPlugin::<S>::default());
    }

    Ok(builder)
}

/// Flatten an entire recursive [`CompositeCase`] tree into ONE flat v2 `Case` `World` for exact
/// `< 1e-12` ground-truth Oracle verification!
pub fn flatten_composite_case(
    composite: &mut CompositeCase,
) -> Result<(World, FlattenedCompositeMap), String> {
    let common = {
        let c = composite
            .case_world
            .get_resource::<PFCommonData>()
            .ok_or("flatten_composite_case requires PFCommonData on root case_world")?;
        PFCommonData {
            wbase: c.wbase,
            f_hz: c.f_hz,
            sbase: c.sbase,
        }
    };
    let mut flat = World::new();
    flat.insert_resource(common);
    let mut map = FlattenedCompositeMap::default();
    let mut next_bus_id = 0i64;
    let mut next_elem_id = 1u64;

    flatten_recursive(
        composite,
        &mut flat,
        &mut map,
        &mut next_bus_id,
        &mut next_elem_id,
    )?;
    Ok((flat, map))
}

fn flatten_recursive(
    node: &mut CompositeCase,
    flat: &mut World,
    map: &mut FlattenedCompositeMap,
    next_bus_id: &mut i64,
    next_elem_id: &mut u64,
) -> Result<(), String> {
    let sub_id = node.id;
    let w = &mut node.case_world;

    // 1. Copy buses with fresh deterministic flat BusIDs
    let mut local_to_flat: HashMap<i64, i64> = HashMap::new();
    {
        let mut bus_rows = Vec::new();
        let mut q = w.query_filtered::<(
            &BusID,
            &VNominal,
            Option<&StaticNode>,
            Option<&DynamicNode>,
            Option<&PinVa>,
            Option<&LocalActiveSlack>,
            Option<&PinVm>,
            Option<&LocalReactiveCtrl>,
            Option<&HardFixedP>,
            Option<&HardFixedQ>,
            Option<&VBusPu>,
        ), Without<OutOfService>>();
        for (bid, vn, sn, dn, va, lp, vm, lq, hp, hq, vpu) in q.iter(w) {
            bus_rows.push((
                bid.0,
                vn.0.0,
                sn.is_some(),
                dn.is_some(),
                va.copied(),
                lp.copied(),
                vm.copied(),
                lq.copied(),
                hp.is_some(),
                hq.is_some(),
                vpu.cloned(),
            ));
        }
        bus_rows.sort_by_key(|r| r.0);
        for (bid, vn_kv, is_s, is_d, va, lp, vm, lq, hp, hq, vpu) in bus_rows {
            let fid = *next_bus_id;
            *next_bus_id += 1;
            local_to_flat.insert(bid, fid);
            map.bus_map.insert((sub_id, bid), fid);
            let mut em = flat.spawn((
                BusID(fid),
                VmLimit::<PerUnit>::new(0.8, 1.2),
                VNominal(Pair(vn_kv, PhantomData::<KV>)),
                Zone(format!("Sub{sub_id}")),
            ));
            if is_d {
                em.insert(DynamicNode);
            } else if is_s {
                em.insert(StaticNode);
            }
            if let Some(v) = va {
                em.insert(v);
            }
            if let Some(p) = lp {
                em.insert(p);
            }
            if let Some(v) = vm {
                em.insert(v);
            }
            if let Some(q_ctrl) = lq {
                em.insert(q_ctrl);
            }
            if hp {
                em.insert(HardFixedP);
            }
            if hq {
                em.insert(HardFixedQ);
            }
            if let Some(v) = vpu {
                em.insert(v);
            }
        }
    }

    // 2. Copy branches (`LineParams`, `TransformerDevice`, `PiBranch`, `Trafo3W`, `ShuntDevice`)
    {
        let mut q = w.query_filtered::<(&FromBus, &ToBus, &LineParams), Without<OutOfService>>();
        for (f, t, lp) in q.iter(w) {
            if let (Some(&ff), Some(&ft)) = (local_to_flat.get(&f.0), local_to_flat.get(&t.0)) {
                flat.spawn((FromBus(ff), ToBus(ft), lp.clone()));
            }
        }
    }
    {
        let mut q =
            w.query_filtered::<(&FromBus, &ToBus, &TransformerDevice), Without<OutOfService>>();
        for (f, t, dev) in q.iter(w) {
            if let (Some(&ff), Some(&ft)) = (local_to_flat.get(&f.0), local_to_flat.get(&t.0)) {
                flat.spawn((FromBus(ff), ToBus(ft), dev.clone()));
            }
        }
    }
    {
        let mut q = w.query_filtered::<(&FromBus, &ToBus, &PiBranch), Without<OutOfService>>();
        for (f, t, br) in q.iter(w) {
            if let (Some(&ff), Some(&ft)) = (local_to_flat.get(&f.0), local_to_flat.get(&t.0)) {
                flat.spawn((FromBus(ff), ToBus(ft), *br));
            }
        }
    }
    {
        let mut q = w.query_filtered::<(&Port3Bus, &Trafo3W), Without<OutOfService>>();
        for (p3, tr) in q.iter(w) {
            if let (Some(&f1), Some(&f2), Some(&f3)) = (
                local_to_flat.get(&p3.bus1),
                local_to_flat.get(&p3.bus2),
                local_to_flat.get(&p3.bus3),
            ) {
                let id = *next_elem_id;
                *next_elem_id += 1;
                flat.spawn((ElementId(id), Port3Bus::new(f1, f2, f3), *tr));
            }
        }
    }
    {
        let mut q = w.query_filtered::<(&TargetBus, &ShuntDevice), Without<OutOfService>>();
        for (tb, sh) in q.iter(w) {
            if let Some(&fb) = local_to_flat.get(&tb.0) {
                flat.spawn((TargetBus(fb), sh.clone()));
            }
        }
    }

    // 3. Copy nodal passive injections, legacy ExtGrid/Gen, 1-port devices, substructures, & cross-bus coords
    {
        let mut q = w.query_filtered::<(
            &TargetBus,
            Option<&TargetPMW>,
            Option<&TargetQMVar>,
            Option<&TargetVmPu>,
            Option<&TargetVaDeg>,
        ), Without<OutOfService>>();
        for (tb, p, qv, vm, va) in q.iter(w) {
            if p.is_none() && qv.is_none() && vm.is_none() && va.is_none() {
                continue;
            }
            if let Some(&fb) = local_to_flat.get(&tb.0) {
                let mut em = flat.spawn(TargetBus(fb));
                if let Some(x) = p {
                    em.insert(TargetPMW(x.0));
                }
                if let Some(x) = qv {
                    em.insert(TargetQMVar(x.0));
                }
                if let Some(x) = vm {
                    em.insert(TargetVmPu(x.0));
                }
                if let Some(x) = va {
                    em.insert(TargetVaDeg(x.0));
                }
            }
        }
    }
    {
        let mut q = w.query_filtered::<(&TargetBus, &GsuPlant), Without<OutOfService>>();
        for (tb, gp) in q.iter(w) {
            if let Some(&fb) = local_to_flat.get(&tb.0) {
                let id = *next_elem_id;
                *next_elem_id += 1;
                flat.spawn((ElementId(id), TargetBus(fb), *gp));
            }
        }
    }
    {
        let mut q = w.query_filtered::<(&TargetBus, &StarPlant), Without<OutOfService>>();
        for (tb, sp) in q.iter(w) {
            if let Some(&fb) = local_to_flat.get(&tb.0) {
                let id = *next_elem_id;
                *next_elem_id += 1;
                flat.spawn((ElementId(id), TargetBus(fb), sp.clone()));
            }
        }
    }
    {
        let mut q = w.query_filtered::<(
            &TargetBus,
            &VscConverter,
            &VscControl,
            Option<&VscValveLimits>,
            Option<&VscDcEnvelope>,
        ), Without<OutOfService>>();
        for (tb, conv, ctrl, valve, dc) in q.iter(w) {
            if let Some(&fb) = local_to_flat.get(&tb.0) {
                let id = *next_elem_id;
                *next_elem_id += 1;
                let mut em = flat.spawn((ElementId(id), TargetBus(fb), *conv, *ctrl));
                if let Some(v) = valve {
                    em.insert(*v);
                }
                if let Some(d) = dc {
                    em.insert(*d);
                }
            }
        }
    }
    {
        let mut q = w.query_filtered::<(&TargetBus, &Storage), Without<OutOfService>>();
        for (tb, st) in q.iter(w) {
            if let Some(&fb) = local_to_flat.get(&tb.0) {
                let id = *next_elem_id;
                *next_elem_id += 1;
                flat.spawn((ElementId(id), TargetBus(fb), *st));
            }
        }
    }
    {
        let mut q = w.query::<&DistributedSlackCase>();
        for ds in q.iter(w) {
            let Some(&sb) = local_to_flat.get(&ds.sensor_bus) else {
                continue;
            };
            let members = ds
                .members
                .iter()
                .filter_map(|m| {
                    local_to_flat
                        .get(&m.bus)
                        .map(|&fb| CoordMemberCase { bus: fb, ..*m })
                })
                .collect();
            let id = *next_elem_id;
            *next_elem_id += 1;
            flat.spawn((
                ElementId(id),
                DistributedSlackCase {
                    sensor_bus: sb,
                    target_va_rad: ds.target_va_rad,
                    enforce_limits: ds.enforce_limits,
                    members,
                },
            ));
        }
    }
    {
        let mut q = w.query::<&CoordinatedRvcCase>();
        for rvc in q.iter(w) {
            let Some(&sb) = local_to_flat.get(&rvc.sensor_bus) else {
                continue;
            };
            let members = rvc
                .members
                .iter()
                .filter_map(|m| {
                    local_to_flat
                        .get(&m.bus)
                        .map(|&fb| CoordMemberCase { bus: fb, ..*m })
                })
                .collect();
            let id = *next_elem_id;
            *next_elem_id += 1;
            flat.spawn((
                ElementId(id),
                CoordinatedRvcCase {
                    sensor_bus: sb,
                    target_vm_pu: rvc.target_vm_pu,
                    enforce_limits: rvc.enforce_limits,
                    members,
                },
            ));
        }
    }

    // 4. Recursively flatten child subgrids and emit cross-boundary `TieBranchCase` + `CrossAreaQControlCase`
    for att in &mut node.subgrids {
        let child_id = att.subgrid.id;
        flatten_recursive(&mut att.subgrid, flat, map, next_bus_id, next_elem_id)?;

        let mut flat_ties = Vec::new();
        for tie in &att.tie_branches {
            let p_flat = *local_to_flat.get(&tie.parent_bus).ok_or_else(|| {
                format!(
                    "flatten TieBranchCase {} missing parent bus {}",
                    tie.id, tie.parent_bus
                )
            })?;
            let c_flat = *map.bus_map.get(&(child_id, tie.child_bus)).ok_or_else(|| {
                format!(
                    "flatten TieBranchCase {} missing child bus {}",
                    tie.id, tie.child_bus
                )
            })?;
            flat.spawn((FromBus(p_flat), ToBus(c_flat), tie.branch));
            flat_ties.push(TieBranchCase {
                parent_bus: p_flat,
                child_bus: c_flat,
                ..*tie
            });
        }
        for ic in &att.active_interchanges {
            let mut mapped = ic.clone();
            for m in &mut mapped.members {
                m.bus = *map.bus_map.get(&(child_id, m.bus)).ok_or_else(|| {
                    format!("flatten interchange {} missing child bus {}", ic.id, m.bus)
                })?;
            }
            // Preserve interface order for PerLineMax targets, including parallel lines.
            flat.spawn((
                ElementId(*next_elem_id),
                mapped,
                FlatInterface(flat_ties.clone()),
            ));
            *next_elem_id += 1;
        }

        for cq in &att.cross_q_controls {
            if !cq.enabled {
                continue;
            }
            let p_flat = *local_to_flat.get(&cq.parent_sensor_bus).ok_or_else(|| {
                format!(
                    "flatten CrossAreaQControlCase {} missing parent bus {}",
                    cq.id, cq.parent_sensor_bus
                )
            })?;
            let mut members = Vec::with_capacity(cq.members.len());
            // Use the same actuator coordinate as the live interface. A
            // different normalization preserves V but rescales delta and eta.
            let weight_sum: f64 = cq.members.iter().map(|m| m.weight).sum();
            for m in &cq.members {
                let c_flat = *map.bus_map.get(&(child_id, m.bus)).ok_or_else(|| {
                    format!(
                        "flatten CrossAreaQControlCase {} missing child bus {}",
                        cq.id, m.bus
                    )
                })?;
                members.push(CoordMemberCase {
                    bus: c_flat,
                    weight: m.weight / weight_sum,
                    base_pu: m.base_pu.clamp(m.min_pu, m.max_pu),
                    ..*m
                });
            }
            let id = *next_elem_id;
            *next_elem_id += 1;
            flat.spawn((
                ElementId(id),
                CoordinatedRvcCase {
                    sensor_bus: p_flat,
                    target_vm_pu: cq.target_vm_pu,
                    enforce_limits: true,
                    members,
                },
            ));
        }
    }

    Ok(())
}

// ============================================================================
// 8. Symmetric Vertex-Separator Network Tearing (`Case World -> CompositeCase`)
// ============================================================================

/// Tear ANY solver-agnostic v2 `Case` `World` (e.g., IEEE 39 / IEEE 118) into a symmetric
/// hierarchical [`CompositeCase`]:
/// - Root (`id = 0`): minimal Vertex-Separator Skeleton `Gamma` (may have `0` internal branches
///   and `0` internal Slacks!);
/// - Children (`id = 1..=M`): `M` mutually disjoint subdomains `Omega_1 .. Omega_M` with zero
///   direct cross-subdomain edges;
/// - Cut branches (`LineParams`, `TransformerDevice`, `PiBranch`) crossing between `Gamma` and
///   each `Omega_m` are converted into exact [`TieBranchCase`]s via
///   [`PiBranch::from_admittance_matrix_pu`] (preserving taps, phase shifts, and shunts to `< 1e-16`).
///
/// `bus_partition` maps each `BusID` to a desired subdomain index `0..M`; any `BusID` omitted from
/// `bus_partition` is placed directly into `Gamma`. Cross-subdomain edges automatically promote one
/// endpoint into `Gamma` to guarantee a valid vertex separator.
pub fn tear_v2_case_into_composite(
    case_world: &mut World,
    bus_partition: &HashMap<i64, usize>,
) -> Result<CompositeCase, String> {
    ensure_pi_model_admittances(case_world)?;

    let common = {
        let c = case_world
            .get_resource::<PFCommonData>()
            .ok_or("tear_v2_case_into_composite requires PFCommonData on case_world")?;
        PFCommonData {
            wbase: c.wbase,
            f_hz: c.f_hz,
            sbase: c.sbase,
        }
    };
    let inv_sbase = 1.0 / common.sbase;

    // 1. Collect all active BusIDs & nominal voltages.
    let mut bus_vnom: HashMap<i64, f64> = HashMap::new();
    let mut owner: HashMap<i64, Option<usize>> = HashMap::new();
    {
        let mut q = case_world.query_filtered::<(&BusID, &VNominal), Without<OutOfService>>();
        for (bid, vn) in q.iter(case_world) {
            bus_vnom.insert(bid.0, vn.0.0);
            owner.insert(bid.0, bus_partition.get(&bid.0).copied());
        }
    }

    // 2. Keep every Trafo3W's 3 buses on the same owner (promote all 3 to Gamma if split).
    {
        let mut q = case_world.query_filtered::<&Port3Bus, Without<OutOfService>>();
        let mut split_triples: Vec<[i64; 3]> = Vec::new();
        for p3 in q.iter(case_world) {
            let o1 = owner.get(&p3.bus1).copied().flatten();
            let o2 = owner.get(&p3.bus2).copied().flatten();
            let o3 = owner.get(&p3.bus3).copied().flatten();
            if o1 != o2 || o2 != o3 {
                split_triples.push([p3.bus1, p3.bus2, p3.bus3]);
            }
        }
        for [b1, b2, b3] in split_triples {
            owner.insert(b1, None);
            owner.insert(b2, None);
            owner.insert(b3, None);
        }
    }

    // 3. Enforce strict vertex-separator property: no 2-port branch directly links `Omega_i != Omega_j`.
    let mut all_edges: Vec<(i64, i64)> = Vec::new();
    {
        let mut q = case_world
            .query_filtered::<(&FromBus, &ToBus), (With<LineParams>, Without<OutOfService>)>();
        for (f, t) in q.iter(case_world) {
            all_edges.push((f.0, t.0));
        }
    }
    {
        let mut q = case_world
            .query_filtered::<(&FromBus, &ToBus), (With<TransformerDevice>, Without<OutOfService>)>(
            );
        for (f, t) in q.iter(case_world) {
            all_edges.push((f.0, t.0));
        }
    }
    {
        let mut q = case_world
            .query_filtered::<(&FromBus, &ToBus), (With<PiBranch>, Without<OutOfService>)>();
        for (f, t) in q.iter(case_world) {
            all_edges.push((f.0, t.0));
        }
    }
    all_edges.sort_unstable();
    for (u, v) in all_edges {
        if let (Some(Some(pu)), Some(Some(pv))) = (owner.get(&u).copied(), owner.get(&v).copied())
            && pu != pv
        {
            // Deterministically promote the lower-partition endpoint into Gamma
            let promote = if pu < pv { u } else { v };
            owner.insert(promote, None);
        }
    }

    // Collect distinct non-empty subdomain keys sorted deterministically.
    let mut sub_keys: Vec<usize> = owner
        .values()
        .filter_map(|&o| o)
        .collect::<HashSet<_>>()
        .into_iter()
        .collect();
    sub_keys.sort_unstable();
    let key_to_slot: HashMap<usize, usize> =
        sub_keys.iter().enumerate().map(|(i, &k)| (k, i)).collect();

    let new_empty_world = || {
        let mut w = World::new();
        w.insert_resource(PFCommonData {
            wbase: common.wbase,
            f_hz: common.f_hz,
            sbase: common.sbase,
        });
        w
    };
    let mut root_world = new_empty_world();
    let mut sub_worlds: Vec<World> = (0..sub_keys.len()).map(|_| new_empty_world()).collect();
    let mut sub_ties: Vec<Vec<TieBranchCase>> = vec![Vec::new(); sub_keys.len()];

    fn target_world_mut<'a>(
        bus: i64,
        owner: &HashMap<i64, Option<usize>>,
        key_to_slot: &HashMap<usize, usize>,
        root: &'a mut World,
        subs: &'a mut [World],
    ) -> Option<&'a mut World> {
        match owner.get(&bus).copied()? {
            None => Some(root),
            Some(k) => Some(&mut subs[key_to_slot[&k]]),
        }
    }

    // 4. Copy Bus entities preserving exact BusIDs & v2 constraint components.
    {
        let mut bus_rows = Vec::new();
        let mut q = case_world.query_filtered::<(
            &BusID,
            &VNominal,
            Option<&StaticNode>,
            Option<&DynamicNode>,
            Option<&PinVa>,
            Option<&LocalActiveSlack>,
            Option<&PinVm>,
            Option<&LocalReactiveCtrl>,
            Option<&HardFixedP>,
            Option<&HardFixedQ>,
            Option<&VBusPu>,
        ), Without<OutOfService>>();
        for (bid, vn, sn, dn, va, lp, vm, lq, hp, hq, vpu) in q.iter(case_world) {
            bus_rows.push((
                bid.0,
                vn.0.0,
                sn.is_some(),
                dn.is_some(),
                va.copied(),
                lp.copied(),
                vm.copied(),
                lq.copied(),
                hp.is_some(),
                hq.is_some(),
                vpu.cloned(),
            ));
        }
        bus_rows.sort_by_key(|r| r.0);
        for (bid, vn_kv, is_s, is_d, va, lp, vm, lq, hp, hq, vpu) in bus_rows {
            if let Some(tw) =
                target_world_mut(bid, &owner, &key_to_slot, &mut root_world, &mut sub_worlds)
            {
                let mut em = tw.spawn((
                    BusID(bid),
                    VmLimit::<PerUnit>::new(0.8, 1.2),
                    VNominal(Pair(vn_kv, PhantomData::<KV>)),
                    Zone("Torn".into()),
                ));
                if is_d {
                    em.insert(DynamicNode);
                } else if is_s {
                    em.insert(StaticNode);
                }
                if let Some(v) = va {
                    em.insert(v);
                }
                if let Some(p) = lp {
                    em.insert(p);
                }
                if let Some(v) = vm {
                    em.insert(v);
                }
                if let Some(q_ctrl) = lq {
                    em.insert(q_ctrl);
                }
                if hp {
                    em.insert(HardFixedP);
                }
                if hq {
                    em.insert(HardFixedQ);
                }
                if let Some(v) = vpu {
                    em.insert(v);
                }
            }
        }
    }

    // 5. Copy nodal elements (`ShuntDevice`, `TargetPMW/Q/Vm/Va`, `GsuPlant`, `StarPlant`, `VSC`, `Storage`, `Trafo3W`).
    {
        let mut q =
            case_world.query_filtered::<(&TargetBus, &ShuntDevice), Without<OutOfService>>();
        for (tb, sh) in q.iter(case_world) {
            if let Some(tw) =
                target_world_mut(tb.0, &owner, &key_to_slot, &mut root_world, &mut sub_worlds)
            {
                tw.spawn((TargetBus(tb.0), sh.clone()));
            }
        }
    }
    {
        let mut q = case_world.query_filtered::<(
            &TargetBus,
            Option<&TargetPMW>,
            Option<&TargetQMVar>,
            Option<&TargetVmPu>,
            Option<&TargetVaDeg>,
        ), Without<OutOfService>>();
        for (tb, p, qv, vm, va) in q.iter(case_world) {
            if p.is_none() && qv.is_none() && vm.is_none() && va.is_none() {
                continue;
            }
            if let Some(tw) =
                target_world_mut(tb.0, &owner, &key_to_slot, &mut root_world, &mut sub_worlds)
            {
                let mut em = tw.spawn(TargetBus(tb.0));
                if let Some(x) = p {
                    em.insert(TargetPMW(x.0));
                }
                if let Some(x) = qv {
                    em.insert(TargetQMVar(x.0));
                }
                if let Some(x) = vm {
                    em.insert(TargetVmPu(x.0));
                }
                if let Some(x) = va {
                    em.insert(TargetVaDeg(x.0));
                }
            }
        }
    }
    {
        let mut q = case_world
            .query_filtered::<(Option<&ElementId>, &TargetBus, &GsuPlant), Without<OutOfService>>();
        for (eid, tb, gp) in q.iter(case_world) {
            if let Some(tw) =
                target_world_mut(tb.0, &owner, &key_to_slot, &mut root_world, &mut sub_worlds)
            {
                let mut em = tw.spawn((TargetBus(tb.0), *gp));
                if let Some(id) = eid {
                    em.insert(*id);
                }
            }
        }
    }
    {
        let mut q = case_world
            .query_filtered::<(Option<&ElementId>, &TargetBus, &StarPlant), Without<OutOfService>>(
            );
        for (eid, tb, sp) in q.iter(case_world) {
            if let Some(tw) =
                target_world_mut(tb.0, &owner, &key_to_slot, &mut root_world, &mut sub_worlds)
            {
                let mut em = tw.spawn((TargetBus(tb.0), sp.clone()));
                if let Some(id) = eid {
                    em.insert(*id);
                }
            }
        }
    }
    {
        let mut q = case_world.query_filtered::<(
            Option<&ElementId>,
            &TargetBus,
            &VscConverter,
            &VscControl,
            Option<&VscValveLimits>,
            Option<&VscDcEnvelope>,
        ), Without<OutOfService>>();
        for (eid, tb, conv, ctrl, valve, dc) in q.iter(case_world) {
            if let Some(tw) =
                target_world_mut(tb.0, &owner, &key_to_slot, &mut root_world, &mut sub_worlds)
            {
                let mut em = tw.spawn((TargetBus(tb.0), *conv, *ctrl));
                if let Some(id) = eid {
                    em.insert(*id);
                }
                if let Some(v) = valve {
                    em.insert(*v);
                }
                if let Some(d) = dc {
                    em.insert(*d);
                }
            }
        }
    }
    {
        let mut q = case_world
            .query_filtered::<(Option<&ElementId>, &TargetBus, &Storage), Without<OutOfService>>();
        for (eid, tb, st) in q.iter(case_world) {
            if let Some(tw) =
                target_world_mut(tb.0, &owner, &key_to_slot, &mut root_world, &mut sub_worlds)
            {
                let mut em = tw.spawn((TargetBus(tb.0), *st));
                if let Some(id) = eid {
                    em.insert(*id);
                }
            }
        }
    }
    {
        let mut q = case_world
            .query_filtered::<(Option<&ElementId>, &Port3Bus, &Trafo3W), Without<OutOfService>>();
        for (eid, p3, tr) in q.iter(case_world) {
            if let Some(tw) = target_world_mut(
                p3.bus1,
                &owner,
                &key_to_slot,
                &mut root_world,
                &mut sub_worlds,
            ) {
                let mut em = tw.spawn((*p3, *tr));
                if let Some(id) = eid {
                    em.insert(*id);
                }
            }
        }
    }

    // 6. Partition 2-port branches into internal branches vs exact `TieBranchCase`s.
    const SQRT3: f64 = 1.7320508075688772;
    let mut next_tie_id = 1u64;
    let push_tie = |from: i64,
                    to: i64,
                    y2: Matrix2<Complex64>,
                    rate_a_mva: f64,
                    owner: &HashMap<i64, Option<usize>>,
                    key_to_slot: &HashMap<usize, usize>,
                    sub_ties: &mut [Vec<TieBranchCase>],
                    next_id: &mut u64| {
        let of = owner.get(&from).copied().flatten();
        let ot = owner.get(&to).copied().flatten();
        match (of, ot) {
            (None, Some(k)) => {
                let id = *next_id;
                *next_id += 1;
                sub_ties[key_to_slot[&k]].push(TieBranchCase {
                    id,
                    parent_bus: from,
                    child_bus: to,
                    branch: PiBranch::from_admittance_matrix_pu(y2, rate_a_mva.max(0.0)),
                });
            }
            (Some(k), None) => {
                // Swap ports so port 0 = parent (`to`), port 1 = child (`from`)
                let y_swapped = Matrix2::new(y2[(1, 1)], y2[(1, 0)], y2[(0, 1)], y2[(0, 0)]);
                let id = *next_id;
                *next_id += 1;
                sub_ties[key_to_slot[&k]].push(TieBranchCase {
                    id,
                    parent_bus: to,
                    child_bus: from,
                    branch: PiBranch::from_admittance_matrix_pu(y_swapped, rate_a_mva.max(0.0)),
                });
            }
            _ => {}
        }
    };

    // 6a. `LineParams`
    {
        let mut q = case_world.query_filtered::<(
            &FromBus,
            &ToBus,
            &LineParams,
            &Port4MatPatch,
        ), (Without<TransformerDevice>, Without<OutOfService>)>();
        for (f, t, lp, patch) in q.iter(case_world) {
            let of = owner.get(&f.0).copied();
            let ot = owner.get(&t.0).copied();
            if of.is_none() || ot.is_none() {
                continue;
            }
            if of == ot {
                if let Some(tw) =
                    target_world_mut(f.0, &owner, &key_to_slot, &mut root_world, &mut sub_worlds)
                {
                    tw.spawn((FromBus(f.0), ToBus(t.0), lp.clone()));
                }
            } else {
                let vn = bus_vnom.get(&f.0).copied().unwrap_or(1.0);
                let y2 = patch.0.scale((vn * vn) * inv_sbase);
                let rate_a_mva = if lp.max_i_ka > 0.0 {
                    SQRT3 * vn * lp.max_i_ka * (lp.parallel.max(1) as f64) * lp.df.max(0.0)
                } else {
                    0.0
                };
                push_tie(
                    f.0,
                    t.0,
                    y2,
                    rate_a_mva,
                    &owner,
                    &key_to_slot,
                    &mut sub_ties,
                    &mut next_tie_id,
                );
            }
        }
    }

    // 6b. `TransformerDevice`
    {
        let mut q = case_world.query_filtered::<(
            &FromBus,
            &ToBus,
            &TransformerDevice,
            &Port4MatPatch,
        ), Without<OutOfService>>();
        for (f, t, dev, patch) in q.iter(case_world) {
            let of = owner.get(&f.0).copied();
            let ot = owner.get(&t.0).copied();
            if of.is_none() || ot.is_none() {
                continue;
            }
            if of == ot {
                if let Some(tw) =
                    target_world_mut(f.0, &owner, &key_to_slot, &mut root_world, &mut sub_worlds)
                {
                    tw.spawn((FromBus(f.0), ToBus(t.0), dev.clone()));
                }
            } else {
                let vn = dev.vn_lv_kv;
                let y2 = patch.0.scale((vn * vn) * inv_sbase);
                let rate_a_mva = if dev.sn_mva > 0.0 {
                    dev.sn_mva * (dev.parallel.max(1) as f64) * dev.df.max(0.0)
                } else {
                    0.0
                };
                push_tie(
                    f.0,
                    t.0,
                    y2,
                    rate_a_mva,
                    &owner,
                    &key_to_slot,
                    &mut sub_ties,
                    &mut next_tie_id,
                );
            }
        }
    }

    // 6c. `PiBranch`
    {
        let mut q =
            case_world.query_filtered::<(&FromBus, &ToBus, &PiBranch), Without<OutOfService>>();
        for (f, t, br) in q.iter(case_world) {
            let of = owner.get(&f.0).copied();
            let ot = owner.get(&t.0).copied();
            if of.is_none() || ot.is_none() {
                continue;
            }
            if of == ot {
                if let Some(tw) =
                    target_world_mut(f.0, &owner, &key_to_slot, &mut root_world, &mut sub_worlds)
                {
                    tw.spawn((FromBus(f.0), ToBus(t.0), *br));
                }
            } else {
                push_tie(
                    f.0,
                    t.0,
                    br.admittance_matrix_pu(),
                    br.rate_a_mva,
                    &owner,
                    &key_to_slot,
                    &mut sub_ties,
                    &mut next_tie_id,
                );
            }
        }
    }

    // 7. Assemble recursive `CompositeCase`!
    let mut subgrids = Vec::with_capacity(sub_keys.len());
    for ((slot, &k), (w, ties)) in sub_keys
        .iter()
        .enumerate()
        .zip(sub_worlds.into_iter().zip(sub_ties.into_iter()))
    {
        let _ = slot;
        subgrids.push(SubgridAttachment {
            subgrid: CompositeCase {
                id: (k as u64) + 1,
                case_world: w,
                subgrids: Vec::new(),
            },
            tie_branches: ties,
            cross_q_controls: Vec::new(),
            active_interchanges: Vec::new(),
        });
    }

    Ok(CompositeCase {
        id: 0,
        case_world: root_world,
        subgrids,
    })
}
