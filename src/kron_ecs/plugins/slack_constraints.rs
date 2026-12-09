//! Modular FEM/MNA Constraint Plugins plugged directly into [`KronHost`].
//!
//! Zero separate solver, zero duplicate Newton loop, zero `Vec` inside components, zero
//! `ControlMode` state-machine enums, and zero `group` fields on local units:
//!
//! 1. [`ConstraintValidationPlugin`]: registers pure Bevy ECS `Query` conflict gatekeeper systems
//!    in [`SolverValidate`] so illegal component combinations on Host Bus entities halt
//!    [`KronHost::solve`] immediately before iteration 0.
//! 2. [`SlackControlPlugin`]: plugs multi-fixed-angle Slack (with optional `P_lim`), multi-unit
//!    distributed active-power sharing (`CoordP` / `rho_P`, with optional `P_lim`), arbitrary PQ
//!    voltage pins (`PinVm`), and symmetric multi-unit RVC (`CoordQ` / `rho_Q`) directly into
//!    `KronHost`'s [`PortStampTable`] and [`BorderTable`] — executing natively on **both**
//!    Wavefront Schur (`HostMatrixPlugin`) and Global (`GlobalAugmentedMatrixPlugin`) backends!

use bevy_app::{App, Plugin};
use bevy_ecs::prelude::*;
use num_complex::Complex64;

use crate::qlim::model::LocalPvSpec;

use super::{
    super::{
        contract::{
            BorderHandle, BorderTable, CustomBorderRegistry, HostGrid, HostState, PortStampEntry,
            PortStampTable, PostSet, PreSet, SolveMode, SolverPost, SolverPre, SolverReset,
            SolverValidate,
        },
        host::KronHost,
    },
    ConstraintSchedulePlugin, MeshedPvPlugin, MeshedPvSpec, MeshedPvState, QlimControlConfig,
};

// ============================================================================
// Flat `Copy` Bus Components (1 Host Bus = 1 Entity, ZERO `Vec`, ZERO `enum` FSM)
// ============================================================================

/// Permuted host bus index (`0..n_host`) on every bus entity in `KronHost`'s `World`.
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct HostBusIndex(pub usize);

/// Original/merged bus index on every bus entity in `KronHost`'s `World`.
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct HostOrigBus(pub usize);

/// Connected synchronous island ID on every bus entity in `KronHost`'s `World`.
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct HostIslandId(pub usize);

/// `O(1)` lookup table mapping host permuted / original bus indices to their ECS `Entity`.
#[derive(Resource, Clone, Debug)]
pub struct HostBusEntities {
    pub perm_to_entity: Vec<Entity>,
    pub orig_to_entity: Vec<Option<Entity>>,
    pub island_of_perm: Vec<usize>,
    pub n_islands: usize,
}

impl HostBusEntities {
    #[inline]
    pub fn by_perm(&self, perm: usize) -> Entity {
        self.perm_to_entity[perm]
    }

    #[inline]
    pub fn by_orig(&self, orig: usize) -> Option<Entity> {
        self.orig_to_entity.get(orig).copied().flatten()
    }
}

/// Pins `theta[bus] = target_va_rad` (`e_r^T` row) on a host bus entity.
///
/// Must pair on the same bus entity with either [`LocalActiveSlack`] (local fixed-angle slack)
/// or [`CoordPAnchor`] (reference bus of a shared [`CoordP`] distributed slack).
#[derive(Component, Clone, Copy, Debug)]
pub struct PinVa {
    pub target_va_rad: f64,
}

/// Local active-power actuator on an active host bus (`perm < n_active`, self-contained, no `group`).
#[derive(Component, Clone, Copy, Debug)]
pub struct LocalActiveSlack {
    /// Incremental base active power offset (p.u.) added on top of `HostGrid.s_base_pu[perm].re`.
    pub base_pu: f64,
    pub min_pu: f64,
    pub max_pu: f64,
    pub enforce_limits: bool,
}

impl LocalActiveSlack {
    pub fn unlimited() -> Self {
        Self {
            base_pu: 0.0,
            min_pu: f64::NEG_INFINITY,
            max_pu: f64::INFINITY,
            enforce_limits: false,
        }
    }

    pub fn bounded(base_pu: f64, min_pu: f64, max_pu: f64) -> Self {
        Self {
            base_pu,
            min_pu,
            max_pu,
            enforce_limits: true,
        }
    }
}

/// Solved local active-power reaction multiplier `rho_i` (p.u.) on a [`LocalActiveSlack`] bus.
#[derive(Component, Clone, Copy, Debug, Default)]
pub struct LocalPReaction {
    pub value: f64,
    pub(crate) border_handle: Option<BorderHandle>,
    pub(crate) custom_slot: Option<usize>,
}

/// Pins `|V[bus]| = target_vm_pu` (`E_c^T` row) on a PQ host bus entity (`perm < npq`).
#[derive(Component, Clone, Copy, Debug)]
pub struct PinVm {
    pub target_vm_pu: f64,
}

/// Local reactive-power actuator on a PQ host bus (`perm < npq`, self-contained, no `group`).
#[derive(Component, Clone, Copy, Debug)]
pub struct LocalReactiveCtrl {
    pub base_pu: f64,
    pub min_pu: f64,
    pub max_pu: f64,
    pub enforce_limits: bool,
}

impl LocalReactiveCtrl {
    pub fn unlimited() -> Self {
        Self {
            base_pu: 0.0,
            min_pu: f64::NEG_INFINITY,
            max_pu: f64::INFINITY,
            enforce_limits: false,
        }
    }

    pub fn bounded(base_pu: f64, min_pu: f64, max_pu: f64) -> Self {
        Self {
            base_pu,
            min_pu,
            max_pu,
            enforce_limits: true,
        }
    }
}

/// Solved local reactive-power reaction multiplier `q_i` (p.u.) on a [`LocalReactiveCtrl`] bus.
#[derive(Component, Clone, Copy, Debug, Default)]
pub struct LocalQReaction {
    pub value: f64,
    pub(crate) border_handle: Option<BorderHandle>,
    pub(crate) custom_slot: Option<usize>,
}

/// Marker forbidding any active-power actuator (`LocalActiveSlack` or `ShareActive`) on this bus.
#[derive(Component, Clone, Copy, Debug, Default)]
pub struct HardFixedP;

/// Marker forbidding any reactive-power actuator (`LocalReactiveCtrl` or `ShareReactive`) on this bus.
#[derive(Component, Clone, Copy, Debug, Default)]
pub struct HardFixedQ;

/// Marks that this base-reference bus's active balance is anchored to the referenced [`CoordP`] entity.
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
pub struct CoordPAnchor(pub Entity);

/// Marks that this bus's [`PinVm`] sensor row is owned by the referenced [`CoordQ`] entity.
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
pub struct CoordQAnchor(pub Entity);

/// Bus participates in a shared [`CoordP`] distributed active-power coordination scalar `rho_P`.
///
/// - On the base reference slack bus (`perm >= n_active`): `base_pu + weight * rho_P` is the
///   total active generation at the reference bus (compared against `s_calc_total[r].re - s_base_pu[r].re`).
/// - On active non-reference buses (`perm < n_active`): `base_pu + weight * rho_P` is injected
///   incrementally on top of `s_base_pu[perm].re`.
#[derive(Component, Clone, Copy, Debug)]
pub struct ShareActive {
    pub coord: Entity,
    pub weight: f64,
    pub base_pu: f64,
    pub min_pu: f64,
    pub max_pu: f64,
}

/// Bus participates in a shared [`CoordQ`] coordinated reactive-power scalar `rho_Q` (RVC).
#[derive(Component, Clone, Copy, Debug)]
pub struct ShareReactive {
    pub coord: Entity,
    pub weight: f64,
    pub base_pu: f64,
    pub min_pu: f64,
    pub max_pu: f64,
}

/// Shared active-power coordination scalar node (`rho_P`) anchored at a base slack bus `sensor_perm >= n_active`.
#[derive(Component, Clone, Copy, Debug)]
pub struct CoordP {
    pub sensor_perm: usize,
    pub enforce_limits: bool,
}

/// Shared reactive-power coordination scalar node (`rho_Q`) anchored at `sensor_perm`.
#[derive(Component, Clone, Copy, Debug)]
pub struct CoordQ {
    pub sensor_perm: usize,
    pub enforce_limits: bool,
}

/// Solved shared coordination scalar value (`rho_P` or `rho_Q`) on a [`CoordP`] or [`CoordQ`] entity.
#[derive(Component, Clone, Copy, Debug, Default)]
pub struct CoordValue {
    pub value: f64,
    pub(crate) border_handle: Option<BorderHandle>,
    pub(crate) custom_slot: Option<usize>,
}

// ============================================================================
// Plugin 1: `ConstraintValidationPlugin` (Pure Bevy ECS Query Gatekeepers)
// ============================================================================

/// Installs `HostBusEntities` and pure Bevy ECS `Query` conflict gatekeepers into [`SolverValidate`].
///
/// Any illegal component combination attached to a Host Bus entity halts [`KronHost::solve`]
/// immediately before iteration 0 with a descriptive error in `HostSolveReport.error`.
#[derive(Default)]
pub struct ConstraintValidationPlugin;

impl Plugin for ConstraintValidationPlugin {
    fn build(&self, app: &mut App) {
        ensure_host_bus_entities(app.world_mut());
        app.add_systems(
            SolverValidate,
            (
                gate_unactuated_pin_va,
                gate_unactuated_pin_vm,
                gate_unpinned_local_actuators,
                gate_conflicting_active_ownership,
                gate_conflicting_reactive_ownership,
                gate_hard_fixed_power_conflicts,
                gate_values_and_coord_bindings,
            )
                .chain(),
        );
    }
}

fn ensure_host_bus_entities(world: &mut World) {
    if world.contains_resource::<HostBusEntities>() {
        return;
    }
    let grid = world.resource::<HostGrid>().clone();
    let (island_of_perm, n_islands) = compute_host_islands(&grid);
    let mut perm_to_entity = Vec::with_capacity(grid.n_host);
    let mut orig_to_entity = vec![None; grid.n_orig_buses];
    for perm in 0..grid.n_host {
        let orig = grid.perm_to_orig[perm];
        let ent = world
            .spawn((
                HostBusIndex(perm),
                HostOrigBus(orig),
                HostIslandId(island_of_perm[perm]),
            ))
            .id();
        perm_to_entity.push(ent);
        if orig < orig_to_entity.len() {
            orig_to_entity[orig] = Some(ent);
        }
    }
    world.insert_resource(HostBusEntities {
        perm_to_entity,
        orig_to_entity,
        island_of_perm,
        n_islands,
    });
}

#[inline]
fn fail_validation(state: &mut HostState, msg: String) {
    if state.last_error.is_none() {
        state.last_error = Some(msg);
    }
}

fn gate_unactuated_pin_va(
    mut state: ResMut<HostState>,
    q: Query<
        &HostOrigBus,
        (
            With<PinVa>,
            Without<LocalActiveSlack>,
            Without<CoordPAnchor>,
        ),
    >,
) {
    if let Some(b) = q.iter().next() {
        fail_validation(
            &mut state,
            format!(
                "UnactuatedPinVa: bus {} has PinVa with neither LocalActiveSlack nor CoordPAnchor",
                b.0
            ),
        );
    }
}

fn gate_unactuated_pin_vm(
    mut state: ResMut<HostState>,
    q: Query<
        &HostOrigBus,
        (
            With<PinVm>,
            Without<LocalReactiveCtrl>,
            Without<CoordQAnchor>,
        ),
    >,
) {
    if let Some(b) = q.iter().next() {
        fail_validation(
            &mut state,
            format!(
                "UnactuatedPinVm: bus {} has PinVm with neither LocalReactiveCtrl nor CoordQAnchor",
                b.0
            ),
        );
    }
}

fn gate_unpinned_local_actuators(
    mut state: ResMut<HostState>,
    q_p: Query<&HostOrigBus, (With<LocalActiveSlack>, Without<PinVa>)>,
    q_q: Query<&HostOrigBus, (With<LocalReactiveCtrl>, Without<PinVm>)>,
) {
    if let Some(b) = q_p.iter().next() {
        fail_validation(
            &mut state,
            format!(
                "UnpinnedLocalActuator: bus {} has LocalActiveSlack without PinVa",
                b.0
            ),
        );
    }
    if let Some(b) = q_q.iter().next() {
        fail_validation(
            &mut state,
            format!(
                "UnpinnedLocalActuator: bus {} has LocalReactiveCtrl without PinVm",
                b.0
            ),
        );
    }
}

fn gate_conflicting_active_ownership(
    mut state: ResMut<HostState>,
    q: Query<
        &HostOrigBus,
        (
            With<LocalActiveSlack>,
            Or<(With<ShareActive>, With<CoordPAnchor>)>,
        ),
    >,
) {
    if let Some(b) = q.iter().next() {
        fail_validation(
            &mut state,
            format!(
                "ConflictingActiveOwnership: bus {} simultaneously carries LocalActiveSlack and shared active coordination",
                b.0
            ),
        );
    }
}

fn gate_conflicting_reactive_ownership(
    mut state: ResMut<HostState>,
    q: Query<
        &HostOrigBus,
        (
            With<LocalReactiveCtrl>,
            Or<(With<ShareReactive>, With<CoordQAnchor>)>,
        ),
    >,
) {
    if let Some(b) = q.iter().next() {
        fail_validation(
            &mut state,
            format!(
                "ConflictingReactiveOwnership: bus {} simultaneously carries LocalReactiveCtrl and shared reactive coordination",
                b.0
            ),
        );
    }
}

fn gate_hard_fixed_power_conflicts(
    mut state: ResMut<HostState>,
    q_p: Query<
        &HostOrigBus,
        (
            With<HardFixedP>,
            Or<(With<LocalActiveSlack>, With<ShareActive>)>,
        ),
    >,
    q_q: Query<
        &HostOrigBus,
        (
            With<HardFixedQ>,
            Or<(With<LocalReactiveCtrl>, With<ShareReactive>)>,
        ),
    >,
) {
    if let Some(b) = q_p.iter().next() {
        fail_validation(
            &mut state,
            format!(
                "HardFixedPConflict: bus {} is marked HardFixedP but carries an active actuator",
                b.0
            ),
        );
    }
    if let Some(b) = q_q.iter().next() {
        fail_validation(
            &mut state,
            format!(
                "HardFixedQConflict: bus {} is marked HardFixedQ but carries a reactive actuator",
                b.0
            ),
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn gate_values_and_coord_bindings(
    grid: Res<HostGrid>,
    buses: Res<HostBusEntities>,
    mut state: ResMut<HostState>,
    q_va: Query<(
        &HostBusIndex,
        &HostOrigBus,
        &PinVa,
        Option<&LocalActiveSlack>,
    )>,
    q_vm: Query<(
        &HostBusIndex,
        &HostOrigBus,
        &PinVm,
        Option<&LocalReactiveCtrl>,
    )>,
    q_cp: Query<(Entity, &CoordP)>,
    q_cq: Query<(Entity, &CoordQ)>,
    q_sp: Query<(&HostBusIndex, &HostOrigBus, &HostIslandId, &ShareActive)>,
    q_sq: Query<(&HostBusIndex, &HostOrigBus, &HostIslandId, &ShareReactive)>,
) {
    let n_active = grid.n_active();
    let npq = grid.npq;

    for (perm, orig, pin, act) in &q_va {
        if !pin.target_va_rad.is_finite() {
            fail_validation(
                &mut state,
                format!("InvalidTarget: non-finite PinVa on bus {}", orig.0),
            );
        }
        if let Some(a) = act {
            if perm.0 >= n_active {
                fail_validation(
                    &mut state,
                    format!(
                        "InvalidLocalActiveSlack: bus {} is already a base reference slack (use CoordP for distributed slack)",
                        orig.0
                    ),
                );
            }
            if !a.base_pu.is_finite() || a.min_pu > a.max_pu {
                fail_validation(
                    &mut state,
                    format!(
                        "InvalidActuator: bad LocalActiveSlack bounds on bus {}",
                        orig.0
                    ),
                );
            }
        }
    }

    for (perm, orig, pin, act) in &q_vm {
        if !pin.target_vm_pu.is_finite() || pin.target_vm_pu <= 0.0 {
            fail_validation(
                &mut state,
                format!("InvalidTarget: invalid PinVm on bus {}", orig.0),
            );
        }
        if let Some(a) = act {
            if perm.0 >= npq {
                fail_validation(
                    &mut state,
                    format!(
                        "InvalidLocalReactiveCtrl: bus {} is already PV/Slack in J0 (use MeshedPvSpec for Q_lim)",
                        orig.0
                    ),
                );
            }
            if !a.base_pu.is_finite() || a.min_pu > a.max_pu {
                fail_validation(
                    &mut state,
                    format!(
                        "InvalidActuator: bad LocalReactiveCtrl bounds on bus {}",
                        orig.0
                    ),
                );
            }
        }
    }

    for (e_cp, cp) in &q_cp {
        if cp.sensor_perm < n_active || cp.sensor_perm >= grid.n_host {
            fail_validation(
                &mut state,
                format!(
                    "InvalidCoordP: sensor_perm {} must be a base reference slack bus (>= {n_active})",
                    cp.sensor_perm
                ),
            );
            continue;
        }
        let s_isl = buses.island_of_perm[cp.sensor_perm];
        let mut count = 0usize;
        for (_, orig, isl, sa) in &q_sp {
            if sa.coord == e_cp {
                count += 1;
                if !sa.weight.is_finite() || sa.weight <= 0.0 || sa.min_pu > sa.max_pu {
                    fail_validation(
                        &mut state,
                        format!("InvalidActuator: bad ShareActive on bus {}", orig.0),
                    );
                }
                if isl.0 != s_isl {
                    fail_validation(
                        &mut state,
                        format!(
                            "CrossIslandCoord: ShareActive bus {} not in same island as sensor bus {}",
                            orig.0, grid.perm_to_orig[cp.sensor_perm]
                        ),
                    );
                }
            }
        }
        if count == 0 {
            fail_validation(
                &mut state,
                format!(
                    "InvalidCoordBinding: CoordP on bus {} has zero ShareActive members",
                    grid.perm_to_orig[cp.sensor_perm]
                ),
            );
        }
    }

    for (_, orig, _, sa) in &q_sp {
        if q_cp.get(sa.coord).is_err() {
            fail_validation(
                &mut state,
                format!(
                    "InvalidCoordBinding: ShareActive on bus {} references missing CoordP",
                    orig.0
                ),
            );
        }
    }

    for (e_cq, cq) in &q_cq {
        if cq.sensor_perm >= grid.n_host {
            fail_validation(
                &mut state,
                format!(
                    "InvalidCoordQ: sensor_perm {} out of bounds",
                    cq.sensor_perm
                ),
            );
            continue;
        }
        let s_isl = buses.island_of_perm[cq.sensor_perm];
        let mut count = 0usize;
        for (perm, orig, isl, sq) in &q_sq {
            if sq.coord == e_cq {
                count += 1;
                if perm.0 >= npq {
                    fail_validation(
                        &mut state,
                        format!(
                            "InvalidShareReactive: bus {} must be in PQ partition for CoordQ RVC",
                            orig.0
                        ),
                    );
                }
                if !sq.weight.is_finite() || sq.weight <= 0.0 || sq.min_pu > sq.max_pu {
                    fail_validation(
                        &mut state,
                        format!("InvalidActuator: bad ShareReactive on bus {}", orig.0),
                    );
                }
                if isl.0 != s_isl {
                    fail_validation(
                        &mut state,
                        format!(
                            "CrossIslandCoord: ShareReactive bus {} not in same island as sensor bus {}",
                            orig.0, grid.perm_to_orig[cq.sensor_perm]
                        ),
                    );
                }
            }
        }
        if count == 0 {
            fail_validation(
                &mut state,
                format!(
                    "InvalidCoordBinding: CoordQ on bus {} has zero ShareReactive members",
                    grid.perm_to_orig[cq.sensor_perm]
                ),
            );
        }
    }

    for (_, orig, _, sq) in &q_sq {
        if q_cq.get(sq.coord).is_err() {
            fail_validation(
                &mut state,
                format!(
                    "InvalidCoordBinding: ShareReactive on bus {} references missing CoordQ",
                    orig.0
                ),
            );
        }
    }
}

// ============================================================================
// Plugin 2: `SlackControlPlugin` (Plugs into KronHost Schur AND Global Backends!)
// ============================================================================

/// Modular Bevy `Plugin` adding multi-fixed-angle Slack, distributed active-power Slack (`CoordP`),
/// arbitrary PQ voltage pins (`PinVm`), and symmetric `CoordQ` RVC directly into [`KronHost`].
///
/// Communicates strictly through `PortStampTable` (Channel A) and `BorderTable` (Channel B) so
/// both `HostMatrixPlugin` (Wavefront Schur) and `GlobalAugmentedMatrixPlugin` execute it natively!
#[derive(Default)]
pub struct SlackControlPlugin;

impl Plugin for SlackControlPlugin {
    fn build(&self, app: &mut App) {
        if !app.is_plugin_added::<ConstraintSchedulePlugin>() {
            app.add_plugins(ConstraintSchedulePlugin);
        }
        if !app.is_plugin_added::<MeshedPvPlugin>() {
            app.add_plugins(MeshedPvPlugin);
        }
        if !app.is_plugin_added::<ConstraintValidationPlugin>() {
            app.add_plugins(ConstraintValidationPlugin);
        }
        app.add_systems(SolverReset, slack_control_reset_system);
        app.add_systems(
            SolverValidate,
            sync_custom_border_reservations_system.after(gate_values_and_coord_bindings),
        );
        app.add_systems(
            SolverPre,
            (
                slack_pre_inject_system.in_set(PreSet::Condense1Port),
                slack_emit_borders_system.in_set(PreSet::EmitBorders),
            ),
        );
        app.add_systems(
            SolverPost,
            slack_post_update_system.in_set(PostSet::ApplyUpdates),
        );
    }
}

fn slack_control_reset_system(
    mut q_lp: Query<&mut LocalPReaction>,
    mut q_lq: Query<&mut LocalQReaction>,
    mut q_cv: Query<&mut CoordValue>,
) {
    for mut r in &mut q_lp {
        r.value = 0.0;
        r.border_handle = None;
    }
    for mut r in &mut q_lq {
        r.value = 0.0;
        r.border_handle = None;
    }
    for mut c in &mut q_cv {
        c.value = 0.0;
        c.border_handle = None;
    }
}

/// Reserve fixed CSC slots in `CustomBorderRegistry` for `GlobalAugmentedMatrixPlugin` (no-op if validation failed).
#[allow(clippy::too_many_arguments)]
fn sync_custom_border_reservations_system(
    grid: Res<HostGrid>,
    state: Res<HostState>,
    mut reg: ResMut<CustomBorderRegistry>,
    mut q_lp: Query<(&HostBusIndex, &mut LocalPReaction), (With<PinVa>, With<LocalActiveSlack>)>,
    mut q_lq: Query<(&HostBusIndex, &mut LocalQReaction), (With<PinVm>, With<LocalReactiveCtrl>)>,
    mut q_cp: Query<(Entity, &CoordP, &mut CoordValue), Without<CoordQ>>,
    mut q_cq: Query<(Entity, &CoordQ, &mut CoordValue), Without<CoordP>>,
    q_sp: Query<(&HostBusIndex, &ShareActive)>,
    q_sq: Query<(&HostBusIndex, &ShareReactive)>,
) {
    if state.last_error.is_some() {
        return;
    }
    let n_active = grid.n_active();
    let npq = grid.npq;

    let mut new_entries = Vec::new();

    // 1. LocalActiveSlack (active bus perm < n_active)
    for (perm, mut react) in &mut q_lp {
        let id = new_entries.len();
        new_entries.push((vec![perm.0], vec![perm.0], Vec::new()));
        react.custom_slot = Some(id);
    }

    // 2. LocalReactiveCtrl (PQ bus perm < npq)
    for (perm, mut react) in &mut q_lq {
        let id = new_entries.len();
        let r = n_active + perm.0;
        new_entries.push((vec![r], vec![r], Vec::new()));
        react.custom_slot = Some(id);
    }

    // 3. CoordP (distributed slack anchored at base slack bus r >= n_active)
    for (e_cp, cp, mut val) in &mut q_cp {
        let r = cp.sensor_perm;
        let mut u_rows = Vec::new();
        for (perm, sa) in &q_sp {
            if sa.coord == e_cp && perm.0 < n_active {
                u_rows.push(perm.0);
            }
        }
        let mut w_cols = Vec::new();
        let mut c_vm_buses = Vec::new();
        let start = grid.y_host.col_offsets()[r];
        let end = grid.y_host.col_offsets()[r + 1];
        for p in start..end {
            let i = grid.y_host.row_indices()[p];
            if i < npq {
                w_cols.push(i);
                w_cols.push(n_active + i);
            } else if i < n_active {
                w_cols.push(i);
                c_vm_buses.push(i);
            } else {
                c_vm_buses.push(i);
            }
        }
        let id = new_entries.len();
        new_entries.push((u_rows, w_cols, c_vm_buses));
        val.custom_slot = Some(id);
    }

    // 4. CoordQ (multi-unit RVC)
    for (e_cq, cq, mut val) in &mut q_cq {
        let t = cq.sensor_perm;
        let mut u_rows = Vec::new();
        for (perm, sq) in &q_sq {
            if sq.coord == e_cq && perm.0 < npq {
                u_rows.push(n_active + perm.0);
            }
        }
        let mut w_cols = Vec::new();
        let mut c_vm_buses = Vec::new();
        if t < npq {
            w_cols.push(n_active + t);
        } else {
            c_vm_buses.push(t);
        }
        let id = new_entries.len();
        new_entries.push((u_rows, w_cols, c_vm_buses));
        val.custom_slot = Some(id);
    }

    // Only mark dirty if reservations actually changed (avoids needless Global symbolic rebuilds!)
    let unchanged = reg.entries.len() == new_entries.len()
        && reg
            .entries
            .iter()
            .zip(new_entries.iter())
            .all(|(old, (u, w, c))| old.u_rows == *u && old.w_cols == *w && old.c_vm_buses == *c);
    if !unchanged {
        reg.clear();
        for (u, w, c) in new_entries {
            reg.push(u, w, c);
        }
    }
}

/// Phase 1a (`PreSet::Condense1Port`): inject current actuator P/Q into `PortStampTable`
/// so `s_calc_total` reflects every active slack, pin, and shared coordination injection.
#[allow(clippy::too_many_arguments)]
fn slack_pre_inject_system(
    grid: Res<HostGrid>,
    state: Res<HostState>,
    mut ports: ResMut<PortStampTable>,
    q_lp: Query<(&HostBusIndex, &LocalActiveSlack, &LocalPReaction), With<PinVa>>,
    q_lq: Query<(&HostBusIndex, &LocalReactiveCtrl, &LocalQReaction), With<PinVm>>,
    q_cp: Query<(&CoordP, &CoordValue), Without<CoordQ>>,
    q_cq: Query<(&CoordQ, &CoordValue), Without<CoordP>>,
    q_sp: Query<(&HostBusIndex, &ShareActive)>,
    q_sq: Query<(&HostBusIndex, &ShareReactive)>,
) {
    let n_active = grid.n_active();
    let iter = state.iter;

    for (perm, act, react) in &q_lp {
        let enforce = act.enforce_limits && iter >= 1;
        let p_inj = if enforce {
            (act.base_pu + react.value).clamp(act.min_pu, act.max_pu)
        } else {
            act.base_pu + react.value
        };
        ports.accumulate(PortStampEntry {
            host_perm_s: perm.0,
            s_port: Complex64::new(-p_inj, 0.0),
            ..Default::default()
        });
    }

    for (perm, act, react) in &q_lq {
        let enforce = act.enforce_limits && iter >= 1;
        let q_inj = if enforce {
            (act.base_pu + react.value).clamp(act.min_pu, act.max_pu)
        } else {
            act.base_pu + react.value
        };
        ports.accumulate(PortStampEntry {
            host_perm_s: perm.0,
            s_port: Complex64::new(0.0, -q_inj),
            ..Default::default()
        });
    }

    for (perm, sa) in &q_sp {
        if perm.0 >= n_active {
            continue; // reference slack bus P balance is emitted as the CoordP border equation
        }
        let Ok((cp, val)) = q_cp.get(sa.coord) else {
            continue;
        };
        let enforce = cp.enforce_limits && iter >= 1;
        let raw = sa.base_pu + sa.weight * val.value;
        let p_inj = if enforce {
            raw.clamp(sa.min_pu, sa.max_pu)
        } else {
            raw
        };
        ports.accumulate(PortStampEntry {
            host_perm_s: perm.0,
            s_port: Complex64::new(-p_inj, 0.0),
            ..Default::default()
        });
    }

    for (perm, sq) in &q_sq {
        let Ok((cq, val)) = q_cq.get(sq.coord) else {
            continue;
        };
        let enforce = cq.enforce_limits && iter >= 1;
        let raw = sq.base_pu + sq.weight * val.value;
        let q_inj = if enforce {
            raw.clamp(sq.min_pu, sq.max_pu)
        } else {
            raw
        };
        ports.accumulate(PortStampEntry {
            host_perm_s: perm.0,
            s_port: Complex64::new(0.0, -q_inj),
            ..Default::default()
        });
    }
}

/// Phase 1b (`PreSet::EmitBorders`): emit sparse `(u_col, w_row, c_row, phi)` into `BorderTable`.
#[allow(clippy::too_many_arguments)]
fn slack_emit_borders_system(
    grid: Res<HostGrid>,
    cfg: Res<QlimControlConfig>,
    ports: Res<PortStampTable>,
    mut border: ResMut<BorderTable>,
    mut state: ResMut<HostState>,
    mut q_lp: Query<(
        &HostBusIndex,
        &PinVa,
        &LocalActiveSlack,
        &mut LocalPReaction,
    )>,
    mut q_lq: Query<(
        &HostBusIndex,
        &PinVm,
        &LocalReactiveCtrl,
        &mut LocalQReaction,
    )>,
    mut q_cp: Query<(Entity, &CoordP, &mut CoordValue), Without<CoordQ>>,
    mut q_cq: Query<(Entity, &CoordQ, &mut CoordValue), Without<CoordP>>,
    q_pin_vm: Query<&PinVm>,
    buses: Res<HostBusEntities>,
    q_sp: Query<(&HostBusIndex, &ShareActive)>,
    q_sq: Query<(&HostBusIndex, &ShareReactive)>,
) {
    let n_active = grid.n_active();
    let npq = grid.npq;
    let iter = state.iter;
    let alpha_load = state.loading_alpha;
    let mut extra = 0.0_f64;

    // 1. LocalActiveSlack (2nd / 3rd fixed-angle Slack on perm < n_active)
    for (perm, pin, act, mut react) in &mut q_lp {
        let p = perm.0;
        if act.enforce_limits && iter == 0 {
            state.force_continue = true;
        }
        let enforce = act.enforce_limits && iter >= 1;
        let m = react.value;
        let m_min = act.min_pu - act.base_pu;
        let m_max = act.max_pu - act.base_pu;
        let gamma = (cfg.gamma_scale * diag_abs_b(&grid, p)).max(1.0);
        let (regulating, m_lim) = eval_box_mcp_stateless(
            m,
            state.v_a[p],
            pin.target_va_rad,
            m_min,
            m_max,
            gamma,
            enforce,
        );

        let handle = border.alloc_custom_port(react.custom_slot.unwrap_or(0));
        react.border_handle = Some(handle);
        let port = border.port_mut(handle);
        if regulating {
            port.u_col.push((p, -1.0));
            port.w_row.push((p, 1.0));
            port.phi = state.v_a[p] - pin.target_va_rad;
        } else {
            port.c_row.push((handle.0, 1.0));
            port.phi = m - m_lim;
        }
        extra = extra.max(port.phi.abs());
    }

    // 2. LocalReactiveCtrl (arbitrary PQ bus voltage pin on perm < npq)
    for (perm, pin, act, mut react) in &mut q_lq {
        let p = perm.0;
        if act.enforce_limits && iter == 0 {
            state.force_continue = true;
        }
        let enforce = act.enforce_limits && iter >= 1;
        let m = react.value;
        let m_min = act.min_pu - act.base_pu;
        let m_max = act.max_pu - act.base_pu;
        let gamma = (cfg.gamma_scale * diag_abs_b(&grid, p)).max(1.0);
        let (regulating, m_lim) = eval_box_mcp_stateless(
            m,
            state.v_m[p],
            pin.target_vm_pu,
            m_min,
            m_max,
            gamma,
            enforce,
        );

        let handle = border.alloc_custom_port(react.custom_slot.unwrap_or(0));
        react.border_handle = Some(handle);
        let port = border.port_mut(handle);
        if regulating {
            port.u_col.push((n_active + p, -1.0));
            port.w_row.push((n_active + p, 1.0));
            port.phi = state.v_m[p] - pin.target_vm_pu;
        } else {
            port.c_row.push((handle.0, 1.0));
            port.phi = m - m_lim;
        }
        extra = extra.max(port.phi.abs());
    }

    // 3. CoordP (1-port Distributed Active-Power Slack anchored at base slack bus r >= n_active)
    for (e_cp, cp, mut val) in &mut q_cp {
        let r = cp.sensor_perm;
        if cp.enforce_limits && iter == 0 {
            state.force_continue = true;
        }
        let enforce = cp.enforce_limits && iter >= 1;
        let rho = val.value;

        let handle = border.alloc_custom_port(val.custom_slot.unwrap_or(0));
        val.border_handle = Some(handle);

        let mut p_act_r = 0.0_f64;
        let mut r_unsat_weight = 0.0_f64;
        let mut any_unsat = false;
        let mut u_entries: Vec<(usize, f64)> = Vec::new();

        for (perm, sa) in &q_sp {
            if sa.coord != e_cp {
                continue;
            }
            let raw = sa.base_pu + sa.weight * rho;
            let (p_val, clamped) = if !enforce {
                (raw, false)
            } else if raw > sa.max_pu {
                (sa.max_pu, true)
            } else if raw < sa.min_pu {
                (sa.min_pu, true)
            } else {
                (raw, false)
            };
            if perm.0 == r {
                p_act_r += p_val;
                if !clamped {
                    r_unsat_weight += sa.weight;
                    any_unsat = true;
                }
            } else if perm.0 < n_active && !clamped {
                u_entries.push((perm.0, -sa.weight));
                any_unsat = true;
            }
        }

        if !any_unsat {
            state.last_error = Some(format!(
                "ActivePowerExhausted: all ShareActive units on island {} saturated simultaneously",
                buses.island_of_perm[r]
            ));
            return;
        }

        let p_fixed_r = grid.effective_s_inj(r, alpha_load).re;
        let phi_r = state.s_calc_total[r].re - p_fixed_r - p_act_r;

        let (port, perm_to_vm) = border.port_mut_with_vm_map(handle);
        port.u_col.extend(u_entries);

        // Emit exact W_row = dP_r / dx_0 and cross-coupling C_row = dP_r / d|V|_j via conjugate mirror
        let vr = state.v[r];
        let start = grid.y_host.col_offsets()[r];
        let end = grid.y_host.col_offsets()[r + 1];
        let ri = grid.y_host.row_indices();
        let y = grid.y_host.values();
        for p in start..end {
            let i = ri[p];
            let y_ri = y[grid.mirror[p]];
            if i == r {
                let b_col = perm_to_vm[r];
                if b_col != usize::MAX {
                    let dj01 = ports.get_by_host(r).map_or(0.0, |e| e.dj[0][1]);
                    let dp_dvr = (state.s_calc_grid[r].re + state.v_m[r] * state.v_m[r] * y_ri.re)
                        * state.inv_vmag[r]
                        + dj01;
                    port.c_row.push((b_col, dp_dvr));
                }
            } else {
                let c_ri = vr * (y_ri * state.v[i]).conj();
                let dp_dtheta = c_ri.im;
                let dp_dv = c_ri.re * state.inv_vmag[i];
                if i < npq {
                    port.w_row.push((i, dp_dtheta));
                    port.w_row.push((n_active + i, dp_dv));
                } else if i < n_active {
                    port.w_row.push((i, dp_dtheta));
                    let b_col = perm_to_vm[i];
                    if b_col != usize::MAX {
                        port.c_row.push((b_col, dp_dv));
                    }
                } else {
                    let b_col = perm_to_vm[i];
                    if b_col != usize::MAX {
                        port.c_row.push((b_col, dp_dv));
                    }
                }
            }
        }
        if r_unsat_weight != 0.0 {
            port.c_row.push((handle.0, -r_unsat_weight));
        }
        port.phi = phi_r;
        extra = extra.max(phi_r.abs());
    }

    // 4. CoordQ (symmetric multi-unit RVC anchored at sensor_perm)
    for (e_cq, cq, mut val) in &mut q_cq {
        let t = cq.sensor_perm;
        if cq.enforce_limits && iter == 0 {
            state.force_continue = true;
        }
        let enforce = cq.enforce_limits && iter >= 1;
        let rho_q = val.value;
        let v_set = q_pin_vm
            .get(buses.by_perm(t))
            .map_or(1.0, |p| p.target_vm_pu);

        let mut m_min = f64::INFINITY;
        let mut m_max = f64::NEG_INFINITY;
        let mut u_entries: Vec<(usize, f64)> = Vec::new();
        for (perm, sq) in &q_sq {
            if sq.coord != e_cq {
                continue;
            }
            m_min = m_min.min((sq.min_pu - sq.base_pu) / sq.weight);
            m_max = m_max.max((sq.max_pu - sq.base_pu) / sq.weight);
            let raw = sq.base_pu + sq.weight * rho_q;
            let clamped = enforce && (raw > sq.max_pu || raw < sq.min_pu);
            if !clamped && perm.0 < npq {
                u_entries.push((n_active + perm.0, -sq.weight));
            }
        }
        let gamma = (cfg.gamma_scale * diag_abs_b(&grid, t)).max(1.0);
        let (regulating, m_lim) =
            eval_box_mcp_stateless(rho_q, state.v_m[t], v_set, m_min, m_max, gamma, enforce);

        let handle = border.alloc_custom_port(val.custom_slot.unwrap_or(0));
        val.border_handle = Some(handle);
        let (port, perm_to_vm) = border.port_mut_with_vm_map(handle);
        if regulating && !u_entries.is_empty() {
            port.u_col.extend(u_entries);
            if t < npq {
                port.w_row.push((n_active + t, 1.0));
            } else if perm_to_vm[t] != usize::MAX {
                port.c_row.push((perm_to_vm[t], 1.0));
            }
            port.phi = state.v_m[t] - v_set;
        } else {
            port.c_row.push((handle.0, 1.0));
            port.phi = rho_q - m_lim;
        }
        extra = extra.max(port.phi.abs());
    }

    state.extra_mismatch = state.extra_mismatch.max(extra);
}

fn slack_post_update_system(
    state: Res<HostState>,
    mut q_lp: Query<&mut LocalPReaction>,
    mut q_lq: Query<&mut LocalQReaction>,
    mut q_cv: Query<&mut CoordValue>,
) {
    if state.mode != SolveMode::Newton || state.last_error.is_some() {
        return;
    }
    let damp = state.damping;
    for mut r in &mut q_lp {
        if let Some(h) = r.border_handle {
            r.value += damp * state.du[h.0];
        }
    }
    for mut r in &mut q_lq {
        if let Some(h) = r.border_handle {
            r.value += damp * state.du[h.0];
        }
    }
    for mut c in &mut q_cv {
        if let Some(h) = c.border_handle {
            c.value += damp * state.du[h.0];
        }
    }
}

// ============================================================================
// Ergonomic Helper API on `KronHost` (Zero Duplication, Works on Schur & Global!)
// ============================================================================

impl<S: crate::basic::solver::Solve + Default + Send + Sync + 'static> KronHost<S> {
    /// Direct `O(1)` lookup of the Bus `Entity` for original/merged bus `orig_bus`.
    pub fn bus_entity(&self, orig_bus: usize) -> Option<Entity> {
        self.world()
            .get_resource::<HostBusEntities>()
            .and_then(|b| b.by_orig(orig_bus))
    }

    /// Direct `O(1)` lookup of the permuted host index for original/merged bus `orig_bus`.
    pub fn bus_perm(&self, orig_bus: usize) -> Option<usize> {
        let ent = self.bus_entity(orig_bus)?;
        self.world().get::<HostBusIndex>(ent).map(|i| i.0)
    }

    /// Pin voltage magnitude on a PQ bus `orig_bus` using a flat `PinVm` + `LocalReactiveCtrl` component.
    pub fn pin_pq_voltage(&mut self, orig_bus: usize, target_vm_pu: f64) {
        self.set_pq_local_reactive(orig_bus, target_vm_pu, LocalReactiveCtrl::unlimited());
    }

    /// Attach a local reactive-voltage constraint on PQ bus `orig_bus`.
    pub fn set_pq_local_reactive(
        &mut self,
        orig_bus: usize,
        target_vm_pu: f64,
        ctrl: LocalReactiveCtrl,
    ) {
        let ent = self
            .bus_entity(orig_bus)
            .expect("SlackControlPlugin / ConstraintValidationPlugin must be installed");
        self.world_mut()
            .entity_mut(ent)
            .remove::<(CoordQAnchor, ShareReactive)>()
            .insert((PinVm { target_vm_pu }, ctrl, LocalQReaction::default()));
    }

    /// Pin phase angle on any active bus `orig_bus` (turns it into a 2nd/3rd fixed-angle Slack!).
    pub fn pin_active_angle(&mut self, orig_bus: usize, target_va_rad: f64) {
        self.set_local_active_slack(orig_bus, target_va_rad, LocalActiveSlack::unlimited());
    }

    /// Attach a local fixed-angle Slack (with optional `P_lim`) on any active bus `orig_bus`.
    pub fn set_local_active_slack(
        &mut self,
        orig_bus: usize,
        target_va_rad: f64,
        ctrl: LocalActiveSlack,
    ) {
        let ent = self
            .bus_entity(orig_bus)
            .expect("SlackControlPlugin / ConstraintValidationPlugin must be installed");
        self.world_mut()
            .entity_mut(ent)
            .remove::<(CoordPAnchor, ShareActive)>()
            .insert((PinVa { target_va_rad }, ctrl, LocalPReaction::default()));
    }

    /// Turn any PQ bus into a full fixed `(theta, |V|)` multi-slack reference boundary!
    pub fn pin_pq_as_slack(&mut self, orig_bus: usize, target_vm_pu: f64, target_va_rad: f64) {
        self.pin_active_angle(orig_bus, target_va_rad);
        self.pin_pq_voltage(orig_bus, target_vm_pu);
    }

    /// Configure a 1-port distributed active-power Slack (`CoordP` / `rho_P`) anchored at the
    /// base reference bus `ref_orig_bus`, shared across `members: &[(orig_bus, weight, base_pu, min_pu, max_pu)]`.
    pub fn set_distributed_slack(
        &mut self,
        ref_orig_bus: usize,
        members: &[(usize, f64, f64, f64, f64)],
        enforce_limits: bool,
    ) -> Entity {
        let ref_ent = self
            .bus_entity(ref_orig_bus)
            .expect("SlackControlPlugin must be installed");
        let ref_perm = self.bus_perm(ref_orig_bus).expect("valid ref bus perm");
        let ref_va = self.grid().v_init[ref_perm].arg();

        let coord_ent = self
            .world_mut()
            .spawn((
                CoordP {
                    sensor_perm: ref_perm,
                    enforce_limits,
                },
                CoordValue::default(),
            ))
            .id();
        self.world_mut()
            .entity_mut(ref_ent)
            .remove::<(LocalActiveSlack, LocalPReaction)>()
            .insert((
                PinVa {
                    target_va_rad: ref_va,
                },
                CoordPAnchor(coord_ent),
            ));

        for &(orig, weight, base_pu, min_pu, max_pu) in members {
            let ent = self
                .bus_entity(orig)
                .expect("valid member bus in HostBusEntities");
            self.world_mut()
                .entity_mut(ent)
                .remove::<(LocalActiveSlack, LocalPReaction)>()
                .insert(ShareActive {
                    coord: coord_ent,
                    weight,
                    base_pu,
                    min_pu,
                    max_pu,
                });
        }
        coord_ent
    }

    /// Configure a symmetric 1-port `CoordQ` RVC group anchored at `target_orig_bus` and actuated
    /// by PQ member buses `members: &[(orig_bus, weight, base_pu, min_pu, max_pu)]`.
    pub fn set_coord_rvc(
        &mut self,
        target_orig_bus: usize,
        target_vm_pu: f64,
        members: &[(usize, f64, f64, f64, f64)],
        enforce_limits: bool,
    ) -> Entity {
        let target_ent = self
            .bus_entity(target_orig_bus)
            .expect("SlackControlPlugin must be installed");
        let target_perm = self
            .bus_perm(target_orig_bus)
            .expect("valid target bus perm");

        let coord_ent = self
            .world_mut()
            .spawn((
                CoordQ {
                    sensor_perm: target_perm,
                    enforce_limits,
                },
                CoordValue::default(),
            ))
            .id();
        self.world_mut()
            .entity_mut(target_ent)
            .remove::<(LocalReactiveCtrl, LocalQReaction)>()
            .insert((PinVm { target_vm_pu }, CoordQAnchor(coord_ent)));

        for &(orig, weight, base_pu, min_pu, max_pu) in members {
            let ent = self
                .bus_entity(orig)
                .expect("valid member bus in HostBusEntities");
            let mut em = self.world_mut().entity_mut(ent);
            em.remove::<(LocalReactiveCtrl, LocalQReaction)>();
            if orig != target_orig_bus {
                em.remove::<PinVm>();
            }
            em.insert(ShareReactive {
                coord: coord_ent,
                weight,
                base_pu,
                min_pu,
                max_pu,
            });
        }
        coord_ent
    }

    /// Enable bidirectional reactive-power limits (`Vtheta <-> Qtheta`) on a base Slack bus
    /// by attaching a standard [`MeshedPvSpec`] (`perm_bus >= n_active`) — zero changes to `J_0`!
    pub fn enable_slack_q_lim(&mut self, slack_orig_bus: usize, q_min_pu: f64, q_max_pu: f64) {
        let perm = self
            .bus_perm(slack_orig_bus)
            .expect("SlackControlPlugin must be installed");
        let v_set_pu = self.grid().v_init[perm].norm();
        let q_fixed_pu = self.grid().s_base_pu[perm].im;
        let b_scale = diag_abs_b(self.grid(), perm).max(1.0);
        let bus_ent = self
            .catalog()
            .orig_bus_entities
            .get(slack_orig_bus)
            .copied()
            .flatten();
        let spec = MeshedPvSpec::new(
            LocalPvSpec {
                perm_bus: perm,
                orig_bus: slack_orig_bus,
                v_set_pu,
                q_fixed_pu,
                q_min_pu,
                q_max_pu,
                b_scale,
            },
            bus_ent,
        );
        self.world_mut().spawn((spec, MeshedPvState::default()));
        self.world_mut()
            .resource_mut::<CustomBorderRegistry>()
            .dirty = true;
    }
}

// ============================================================================
// Pure Math Helpers
// ============================================================================

#[inline]
fn eval_box_mcp_stateless(
    m: f64,
    x: f64,
    x_set: f64,
    m_min: f64,
    m_max: f64,
    gamma: f64,
    enforce_limits: bool,
) -> (bool, f64) {
    if !enforce_limits || (!m_min.is_finite() && !m_max.is_finite()) {
        return (true, 0.0);
    }
    let b = gamma * (x - x_set);
    let a = if m_max.is_finite() {
        m - m_max
    } else {
        f64::NEG_INFINITY
    };
    let c = if m_min.is_finite() {
        m - m_min
    } else {
        f64::INFINITY
    };
    if b <= a {
        (false, m_max)
    } else if b >= c {
        (false, m_min)
    } else {
        (true, 0.0)
    }
}

#[inline]
fn diag_abs_b(grid: &HostGrid, perm: usize) -> f64 {
    let s = grid.y_host.col_offsets()[perm];
    let e = grid.y_host.col_offsets()[perm + 1];
    for p in s..e {
        if grid.y_host.row_indices()[p] == perm {
            return grid.y_host.values()[p].im.abs();
        }
    }
    1.0
}

fn compute_host_islands(grid: &HostGrid) -> (Vec<usize>, usize) {
    let n = grid.n_host;
    let mut island_of = vec![usize::MAX; n];
    let mut queue = std::collections::VecDeque::new();
    let mut n_islands = 0usize;
    for start in 0..n {
        if island_of[start] != usize::MAX {
            continue;
        }
        let isl = n_islands;
        n_islands += 1;
        island_of[start] = isl;
        queue.push_back(start);
        while let Some(u) = queue.pop_front() {
            let s = grid.y_host.col_offsets()[u];
            let e = grid.y_host.col_offsets()[u + 1];
            for p in s..e {
                let v = grid.y_host.row_indices()[p];
                if v != u
                    && island_of[v] == usize::MAX
                    && grid.y_host.values()[p].norm_sqr() > 1e-24
                {
                    island_of[v] = isl;
                    queue.push_back(v);
                }
            }
        }
    }
    (island_of, n_islands)
}
