//! Modular Nodal & Augmented-Node Constraint Plugins plugged directly into [`KronHost`].
//!
//! Strict two-tier ECS ontology (zero second solver, zero duplicate Newton loop):
//!
//! 1. **Bus Entity (1 Host Bus = 1 Entity, purely local `Copy` components, ZERO cross-bus tags)**:
//!    - Local active-power / angle boundary: [`PinVa`] + [`LocalActiveSlack`] (+ [`LocalPReaction`])
//!    - Local reactive-power / voltage boundary: [`PinVm`] + [`LocalReactiveCtrl`] (+ [`LocalQReaction`])
//!    - Hard fixed-injection guards: [`HardFixedP`], [`HardFixedQ`]
//!    - Bus entities NEVER hold `group` / `coord` / cross-bus coordination fields.
//!
//! 2. **Augmented-Node Entity (1 Cross-Bus Constraint = 1 External Entity = 1 Augmented Row/Col)**:
//!    - [`DistributedSlack`] + [`CoordValue`]: multi-unit active-power sharing (`rho_P`) anchored
//!      at a reference Slack bus, completely external to all Bus entities.
//!    - [`CoordinatedRvc`] + [`CoordValue`]: multi-unit remote voltage control (`rho_Q`) anchored
//!      at a target bus, completely external to all Bus entities.
//!
//! Both tiers communicate with `SolverUpdate` strictly through [`PortStampTable`] (Channel A) and
//! [`BorderTable`] (Channel B), so **both** Wavefront Schur (`HostMatrixPlugin`) and Global sparse
//! assembly (`GlobalAugmentedMatrixPlugin`) execute them natively to machine precision.

use bevy_app::{App, Plugin};
use bevy_ecs::prelude::*;
use num_complex::Complex64;

use crate::qlim::{kernels::LocalPvMode, model::LocalPvSpec};

use super::{
    super::{
        constraint_world::{BusNodalBase, ConstraintTopology, DynamicAugmentedBus},
        contract::{
            BorderHandle, BorderTable, CompileSet, CustomBorderRegistry, HostGrid, HostState,
            PortStampEntry, PortStampTable, PostSet, PreSet, SolveMode, SolverCompile, SolverPost,
            SolverPre, SolverReset, SolverValidate,
        },
        host::KronHost,
    },
    ConstraintSchedulePlugin, MeshedPvPlugin, MeshedPvSpec, MeshedPvState, QlimControlConfig,
};

// ============================================================================
// Tier 1: Purely Local `Copy` Bus Components (1 Host Bus = 1 Entity, ZERO group)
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

/// Local phase-angle pin `theta[bus] = target_va_rad` on an active host bus entity.
///
/// Must pair on the same Bus entity with [`LocalActiveSlack`]. Cross-bus angle/power sharing
/// lives on an external [`DistributedSlack`] augmented-node entity instead.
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

/// Local voltage-magnitude pin `|V[bus]| = target_vm_pu` on a PQ host bus entity (`perm < npq`).
///
/// Must pair on the same Bus entity with [`LocalReactiveCtrl`]. Cross-bus remote voltage control
/// lives on an external [`CoordinatedRvc`] augmented-node entity instead.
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

/// Marker forbidding any active-power actuator (local or external augmented node) on this bus.
#[derive(Component, Clone, Copy, Debug, Default)]
pub struct HardFixedP;

/// Marker forbidding any reactive-power actuator (local or external augmented node) on this bus.
#[derive(Component, Clone, Copy, Debug, Default)]
pub struct HardFixedQ;

// ============================================================================
// Tier 2: External Augmented-Node Entities (1 Cross-Bus Constraint = 1 Row/Col)
// ============================================================================

/// One bus port connected to an external augmented-node constraint ([`DistributedSlack`] or [`CoordinatedRvc`]).
#[derive(Clone, Copy, Debug)]
pub struct CoordMember {
    pub perm: usize,
    pub orig: usize,
    pub weight: f64,
    pub base_pu: f64,
    pub min_pu: f64,
    pub max_pu: f64,
}

/// External augmented-node entity for multi-unit distributed active-power sharing (`rho_P`).
///
/// Represents 1 augmented row (reference Slack bus active balance) and 1 augmented column
/// (`-w_i` on each participating bus), touching ZERO components on individual Bus entities.
#[derive(Component, Clone, Debug)]
pub struct DistributedSlack {
    pub sensor_perm: usize,
    pub sensor_orig: usize,
    pub target_va_rad: f64,
    pub enforce_limits: bool,
    pub members: Vec<CoordMember>,
}

/// External augmented-node entity for multi-unit coordinated reactive voltage control (`rho_Q`).
///
/// Represents 1 augmented row (`|V_target| = target_vm_pu`) and 1 augmented column (`-w_i` on each
/// participating PQ actuator bus), touching ZERO components on individual Bus entities.
#[derive(Component, Clone, Debug)]
pub struct CoordinatedRvc {
    pub sensor_perm: usize,
    pub sensor_orig: usize,
    pub target_vm_pu: f64,
    pub enforce_limits: bool,
    pub members: Vec<CoordMember>,
}

/// Solved scalar coordination variable (`rho_P` or `rho_Q`) on an external augmented-node entity.
#[derive(Component, Clone, Copy, Debug, Default)]
pub struct CoordValue {
    pub value: f64,
    pub(crate) border_handle: Option<BorderHandle>,
    pub(crate) custom_slot: Option<usize>,
}

// ============================================================================
// Plugin 1: `ConstraintValidationPlugin` (Local Query + 4-DOF Ownership Gatekeepers)
// ============================================================================

/// Installs `HostBusEntities` and conflict gatekeepers into [`SolverValidate`]:
/// 1. Pure Bevy ECS `Query` gatekeepers for local Bus-entity component conflicts;
/// 2. 4-bit per-bus DOF ownership table (`VA_ROW | VM_ROW | P_COL | Q_COL`) catching any
///    conflict between local Bus components and external augmented-node entities (`DistributedSlack`,
///    `CoordinatedRvc`) or between multiple external augmented-node entities.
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
                gate_hard_fixed_local_conflicts,
                gate_dof_ownership_and_bounds,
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
    q: Query<&HostOrigBus, (With<PinVa>, Without<LocalActiveSlack>)>,
) {
    if let Some(b) = q.iter().next() {
        fail_validation(
            &mut state,
            format!(
                "UnactuatedPinVa: bus {} has PinVa without LocalActiveSlack",
                b.0
            ),
        );
    }
}

fn gate_unactuated_pin_vm(
    mut state: ResMut<HostState>,
    q: Query<&HostOrigBus, (With<PinVm>, Without<LocalReactiveCtrl>)>,
) {
    if let Some(b) = q.iter().next() {
        fail_validation(
            &mut state,
            format!(
                "UnactuatedPinVm: bus {} has PinVm without LocalReactiveCtrl",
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

fn gate_hard_fixed_local_conflicts(
    mut state: ResMut<HostState>,
    q_p: Query<&HostOrigBus, (With<HardFixedP>, With<LocalActiveSlack>)>,
    q_q: Query<&HostOrigBus, (With<HardFixedQ>, With<LocalReactiveCtrl>)>,
) {
    if let Some(b) = q_p.iter().next() {
        fail_validation(
            &mut state,
            format!(
                "HardFixedPConflict: bus {} is marked HardFixedP but carries LocalActiveSlack",
                b.0
            ),
        );
    }
    if let Some(b) = q_q.iter().next() {
        fail_validation(
            &mut state,
            format!(
                "HardFixedQConflict: bus {} is marked HardFixedQ but carries LocalReactiveCtrl",
                b.0
            ),
        );
    }
}

const DOF_VA_ROW: u8 = 1 << 0;
const DOF_VM_ROW: u8 = 1 << 1;
const DOF_P_COL: u8 = 1 << 2;
const DOF_Q_COL: u8 = 1 << 3;
const DOF_HARD_P: u8 = 1 << 4;
const DOF_HARD_Q: u8 = 1 << 5;

#[allow(clippy::too_many_arguments)]
fn gate_dof_ownership_and_bounds(
    grid: Res<HostGrid>,
    topo: Option<Res<ConstraintTopology>>,
    buses: Res<HostBusEntities>,
    mut state: ResMut<HostState>,
    q_va: Query<(&HostBusIndex, &HostOrigBus, &PinVa, &LocalActiveSlack)>,
    q_vm: Query<(&HostBusIndex, &HostOrigBus, &PinVm, &LocalReactiveCtrl)>,
    q_hp: Query<(&HostBusIndex, &HostOrigBus), With<HardFixedP>>,
    q_hq: Query<(&HostBusIndex, &HostOrigBus), With<HardFixedQ>>,
    q_ds: Query<&DistributedSlack>,
    q_rvc: Query<&CoordinatedRvc>,
) {
    let subworld_mode = topo.is_some();
    let n_slots = topo.as_ref().map_or(grid.n_host, |t| t.n_bus);
    let n_active = grid.n_active();
    let npq = grid.npq;
    let island_of = |slot: usize| -> usize {
        if let Some(t) = topo.as_ref() {
            t.island_of_bus[slot]
        } else {
            buses.island_of_perm[slot]
        }
    };
    let mut dof = vec![0u8; n_slots];

    for (perm, orig) in &q_hp {
        let s = if subworld_mode { orig.0 } else { perm.0 };
        if s < n_slots {
            dof[s] |= DOF_HARD_P;
        }
    }
    for (perm, orig) in &q_hq {
        let s = if subworld_mode { orig.0 } else { perm.0 };
        if s < n_slots {
            dof[s] |= DOF_HARD_Q;
        }
    }

    // 1. Local Bus active constraints
    for (perm, orig, pin, act) in &q_va {
        let s = if subworld_mode { orig.0 } else { perm.0 };
        if !pin.target_va_rad.is_finite() {
            fail_validation(
                &mut state,
                format!("InvalidTarget: non-finite PinVa on bus {}", orig.0),
            );
        }
        if !subworld_mode && perm.0 >= n_active {
            fail_validation(
                &mut state,
                format!(
                    "InvalidLocalActiveSlack: bus {} is already a base reference slack (use DistributedSlack)",
                    orig.0
                ),
            );
        }
        if !act.base_pu.is_finite() || act.min_pu > act.max_pu {
            fail_validation(
                &mut state,
                format!(
                    "InvalidActuator: bad LocalActiveSlack bounds on bus {}",
                    orig.0
                ),
            );
        }
        if s < n_slots {
            dof[s] |= DOF_VA_ROW | DOF_P_COL;
        }
    }

    // 2. Local Bus reactive constraints
    for (perm, orig, pin, act) in &q_vm {
        let s = if subworld_mode { orig.0 } else { perm.0 };
        if !pin.target_vm_pu.is_finite() || pin.target_vm_pu <= 0.0 {
            fail_validation(
                &mut state,
                format!("InvalidTarget: invalid PinVm on bus {}", orig.0),
            );
        }
        if !subworld_mode && perm.0 >= npq {
            fail_validation(
                &mut state,
                format!(
                    "InvalidLocalReactiveCtrl: bus {} is already PV/Slack in J0 (use MeshedPvSpec for Q_lim)",
                    orig.0
                ),
            );
        }
        if !act.base_pu.is_finite() || act.min_pu > act.max_pu {
            fail_validation(
                &mut state,
                format!(
                    "InvalidActuator: bad LocalReactiveCtrl bounds on bus {}",
                    orig.0
                ),
            );
        }
        if s < n_slots {
            dof[s] |= DOF_VM_ROW | DOF_Q_COL;
        }
    }

    // 3. External Augmented-Node Entities: DistributedSlack (1 entity = 1 augmented row/col)
    for ds in &q_ds {
        let s_slot = if subworld_mode {
            ds.sensor_orig
        } else {
            ds.sensor_perm
        };
        if s_slot >= n_slots || (!subworld_mode && ds.sensor_perm < n_active) {
            fail_validation(
                &mut state,
                format!(
                    "InvalidDistributedSlack: invalid sensor bus {} (slot {s_slot})",
                    ds.sensor_orig
                ),
            );
            continue;
        }
        if !ds.target_va_rad.is_finite() {
            fail_validation(
                &mut state,
                format!(
                    "InvalidTarget: non-finite target_va_rad on DistributedSlack bus {}",
                    ds.sensor_orig
                ),
            );
        }
        if ds.members.is_empty() {
            fail_validation(
                &mut state,
                format!(
                    "InvalidCoordBinding: DistributedSlack on bus {} has zero members",
                    ds.sensor_orig
                ),
            );
            continue;
        }
        if (dof[s_slot] & DOF_VA_ROW) != 0 {
            fail_validation(
                &mut state,
                format!(
                    "ConflictingActiveOwnership: multiple active constraints claim reference bus {}",
                    ds.sensor_orig
                ),
            );
        }
        dof[s_slot] |= DOF_VA_ROW;

        let s_isl = island_of(s_slot);
        for m in &ds.members {
            let m_slot = if subworld_mode { m.orig } else { m.perm };
            if m_slot >= n_slots {
                fail_validation(
                    &mut state,
                    format!(
                        "InvalidActuator: DistributedSlack member bus {} out of bounds",
                        m.orig
                    ),
                );
                continue;
            }
            if !m.weight.is_finite()
                || m.weight <= 0.0
                || !m.base_pu.is_finite()
                || m.min_pu > m.max_pu
            {
                fail_validation(
                    &mut state,
                    format!(
                        "InvalidActuator: bad DistributedSlack member on bus {}",
                        m.orig
                    ),
                );
            }
            if island_of(m_slot) != s_isl {
                fail_validation(
                    &mut state,
                    format!(
                        "CrossIslandCoord: DistributedSlack member bus {} not in same island as sensor bus {}",
                        m.orig, ds.sensor_orig
                    ),
                );
            }
            if (dof[m_slot] & DOF_HARD_P) != 0 {
                fail_validation(
                    &mut state,
                    format!(
                        "HardFixedPConflict: bus {} is marked HardFixedP but actuated by DistributedSlack",
                        m.orig
                    ),
                );
            }
            if (dof[m_slot] & DOF_P_COL) != 0 {
                fail_validation(
                    &mut state,
                    format!(
                        "ConflictingActiveOwnership: bus {} is claimed by multiple active-power actuators",
                        m.orig
                    ),
                );
            }
            dof[m_slot] |= DOF_P_COL;
        }
    }

    // 4. External Augmented-Node Entities: CoordinatedRvc (1 entity = 1 augmented row/col)
    for rvc in &q_rvc {
        let t_slot = if subworld_mode {
            rvc.sensor_orig
        } else {
            rvc.sensor_perm
        };
        if t_slot >= n_slots {
            fail_validation(
                &mut state,
                format!(
                    "InvalidCoordinatedRvc: target bus {} out of bounds",
                    rvc.sensor_orig
                ),
            );
            continue;
        }
        if !rvc.target_vm_pu.is_finite() || rvc.target_vm_pu <= 0.0 {
            fail_validation(
                &mut state,
                format!(
                    "InvalidTarget: invalid target_vm_pu on CoordinatedRvc bus {}",
                    rvc.sensor_orig
                ),
            );
        }
        if rvc.members.is_empty() {
            fail_validation(
                &mut state,
                format!(
                    "InvalidCoordBinding: CoordinatedRvc on bus {} has zero members",
                    rvc.sensor_orig
                ),
            );
            continue;
        }
        if (dof[t_slot] & DOF_VM_ROW) != 0 {
            fail_validation(
                &mut state,
                format!(
                    "ConflictingReactiveOwnership: multiple voltage constraints pin bus {}",
                    rvc.sensor_orig
                ),
            );
        }
        dof[t_slot] |= DOF_VM_ROW;

        let s_isl = island_of(t_slot);
        for m in &rvc.members {
            let m_slot = if subworld_mode { m.orig } else { m.perm };
            if m_slot >= n_slots || (!subworld_mode && m.perm >= npq) {
                fail_validation(
                    &mut state,
                    format!(
                        "InvalidShareReactive: CoordinatedRvc actuator bus {} invalid for current partition",
                        m.orig
                    ),
                );
                continue;
            }
            if !m.weight.is_finite()
                || m.weight <= 0.0
                || !m.base_pu.is_finite()
                || m.min_pu > m.max_pu
            {
                fail_validation(
                    &mut state,
                    format!(
                        "InvalidActuator: bad CoordinatedRvc member on bus {}",
                        m.orig
                    ),
                );
            }
            if island_of(m_slot) != s_isl {
                fail_validation(
                    &mut state,
                    format!(
                        "CrossIslandCoord: CoordinatedRvc member bus {} not in same island as target bus {}",
                        m.orig, rvc.sensor_orig
                    ),
                );
            }
            if (dof[m_slot] & DOF_HARD_Q) != 0 {
                fail_validation(
                    &mut state,
                    format!(
                        "HardFixedQConflict: bus {} is marked HardFixedQ but actuated by CoordinatedRvc",
                        m.orig
                    ),
                );
            }
            if (dof[m_slot] & DOF_Q_COL) != 0 {
                fail_validation(
                    &mut state,
                    format!(
                        "ConflictingReactiveOwnership: bus {} is claimed by multiple reactive-power actuators",
                        m.orig
                    ),
                );
            }
            dof[m_slot] |= DOF_Q_COL;
        }
    }

    // 5. In Constraint SubWorld mode, every synchronous island must have at least one angle reference (`DOF_VA_ROW`).
    if let Some(t) = topo.as_ref() {
        let mut island_has_va = vec![false; t.n_islands];
        for (b, &bits) in dof.iter().enumerate() {
            if (bits & DOF_VA_ROW) != 0 {
                island_has_va[t.island_of_bus[b]] = true;
            }
        }
        for (isl, &has_va) in island_has_va.iter().enumerate() {
            if !has_va {
                fail_validation(
                    &mut state,
                    format!(
                        "MissingAngleReference: synchronous island {isl} has no PinVa or DistributedSlack"
                    ),
                );
            }
        }
    }
}

// ============================================================================
// Plugin 2: `SlackControlPlugin` (Plugs into KronHost Schur AND Global Backends!)
// ============================================================================

/// Modular Bevy `Plugin` adding local fixed-angle Slack / PQ voltage pins AND external
/// augmented-node entities ([`DistributedSlack`], [`CoordinatedRvc`]) directly into [`KronHost`].
///
/// Communicates strictly through `PortStampTable` (Channel A) and `BorderTable` (Channel B) so
/// both `HostMatrixPlugin` (Wavefront Schur) and `GlobalAugmentedMatrixPlugin` execute it natively.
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
            SolverCompile,
            sync_custom_border_reservations_system.in_set(CompileSet::ReserveBorders),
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
    mut q_dyn: Query<&mut DynamicAugmentedBus>,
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
    for mut d in &mut q_dyn {
        d.va_border_handle = None;
        d.vm_border_handle = None;
        d.q_mode = None;
    }
}

/// Reserve fixed CSC slots in `CustomBorderRegistry` for `GlobalAugmentedMatrixPlugin`.
#[allow(clippy::too_many_arguments)]
fn sync_custom_border_reservations_system(
    grid: Res<HostGrid>,
    state: Res<HostState>,
    mut reg: ResMut<CustomBorderRegistry>,
    mut q_dyn: Query<(&HostBusIndex, &mut DynamicAugmentedBus)>,
    mut q_lp: Query<
        (&HostBusIndex, &mut LocalPReaction),
        (
            With<PinVa>,
            With<LocalActiveSlack>,
            Without<DynamicAugmentedBus>,
        ),
    >,
    mut q_lq: Query<
        (&HostBusIndex, &mut LocalQReaction),
        (
            With<PinVm>,
            With<LocalReactiveCtrl>,
            Without<DynamicAugmentedBus>,
        ),
    >,
    mut q_ds: Query<(&DistributedSlack, &mut CoordValue), Without<CoordinatedRvc>>,
    mut q_rvc: Query<(&CoordinatedRvc, &mut CoordValue), Without<DistributedSlack>>,
) {
    if state.last_error.is_some() {
        return;
    }
    let n_host = grid.n_host;
    let n_active = grid.n_active();
    let npq = grid.npq;

    // Pass 1: assign deterministic custom slot IDs first so cross-slot `c_custom_cols` are known.
    let mut perm_to_va_slot = vec![usize::MAX; n_host];
    let mut perm_to_vm_slot = vec![usize::MAX; n_host];
    let mut next_id = 0usize;

    let mut dyn_buses: Vec<(usize, usize, usize)> = Vec::new();
    for (perm, mut db) in &mut q_dyn {
        let g = perm.0;
        if g < n_active || g >= n_host {
            db.va_custom_slot = None;
            db.vm_custom_slot = None;
            continue;
        }
        let va_id = next_id;
        let vm_id = next_id + 1;
        next_id += 2;
        db.va_custom_slot = Some(va_id);
        db.vm_custom_slot = Some(vm_id);
        perm_to_va_slot[g] = va_id;
        perm_to_vm_slot[g] = vm_id;
        dyn_buses.push((g, va_id, vm_id));
    }

    let mut lp_slots: Vec<(usize, usize)> = Vec::new();
    for (perm, mut react) in &mut q_lp {
        if perm.0 >= n_active {
            react.custom_slot = None;
            continue;
        }
        let id = next_id;
        next_id += 1;
        react.custom_slot = Some(id);
        lp_slots.push((perm.0, id));
    }

    let mut lq_slots: Vec<(usize, usize)> = Vec::new();
    for (perm, mut react) in &mut q_lq {
        if perm.0 >= npq {
            react.custom_slot = None;
            continue;
        }
        let id = next_id;
        next_id += 1;
        react.custom_slot = Some(id);
        lq_slots.push((perm.0, id));
    }

    let mut ds_member_to_slot = vec![usize::MAX; n_host];
    let mut ds_slots: Vec<usize> = Vec::new();
    for (ds, mut val) in &mut q_ds {
        let id = next_id;
        next_id += 1;
        val.custom_slot = Some(id);
        ds_slots.push(id);
        for m in &ds.members {
            if m.perm < n_host {
                ds_member_to_slot[m.perm] = id;
            }
        }
    }

    let mut rvc_member_to_slot = vec![usize::MAX; n_host];
    let mut rvc_slots: Vec<usize> = Vec::new();
    for (rvc, mut val) in &mut q_rvc {
        let id = next_id;
        next_id += 1;
        val.custom_slot = Some(id);
        rvc_slots.push(id);
        for m in &rvc.members {
            if m.perm < n_host {
                rvc_member_to_slot[m.perm] = id;
            }
        }
    }

    // Pass 2: build each custom slot's exact `(u_rows, w_cols, c_vm_buses, c_custom_cols)`.
    let mut new_entries: Vec<(Vec<usize>, Vec<usize>, Vec<usize>, Vec<usize>)> =
        vec![(Vec::new(), Vec::new(), Vec::new(), Vec::new()); next_id];

    for &(g, va_id, vm_id) in &dyn_buses {
        let mut u_rows = Vec::new();
        let mut w_cols = Vec::new();
        let mut c_cols = Vec::new();
        let start = grid.y_host.col_offsets()[g];
        let end = grid.y_host.col_offsets()[g + 1];
        for p in start..end {
            let i = grid.y_host.row_indices()[p];
            if i < npq {
                u_rows.push(i);
                u_rows.push(n_active + i);
                w_cols.push(i);
                w_cols.push(n_active + i);
            } else if i < n_active {
                u_rows.push(i);
                w_cols.push(i);
            } else if perm_to_va_slot[i] != usize::MAX {
                c_cols.push(perm_to_va_slot[i]);
                c_cols.push(perm_to_vm_slot[i]);
            }
        }
        let mut va_c_cols = c_cols.clone();
        if ds_member_to_slot[g] != usize::MAX {
            va_c_cols.push(ds_member_to_slot[g]);
        }
        let mut vm_c_cols = c_cols;
        if rvc_member_to_slot[g] != usize::MAX {
            vm_c_cols.push(rvc_member_to_slot[g]);
        }
        new_entries[va_id] = (u_rows.clone(), w_cols.clone(), Vec::new(), va_c_cols);
        new_entries[vm_id] = (u_rows, w_cols, Vec::new(), vm_c_cols);
    }

    for &(p, id) in &lp_slots {
        new_entries[id] = (vec![p], vec![p], Vec::new(), Vec::new());
    }
    for &(p, id) in &lq_slots {
        let r = n_active + p;
        new_entries[id] = (vec![r], vec![r], Vec::new(), Vec::new());
    }

    for ((ds, _), &id) in q_ds.iter().zip(ds_slots.iter()) {
        let r = ds.sensor_perm;
        let mut u_rows = Vec::new();
        for m in &ds.members {
            if m.perm < n_active {
                u_rows.push(m.perm);
            }
        }
        if r < n_host && perm_to_va_slot[r] != usize::MAX {
            // Global Dynamic mode: DistributedSlack row is pure `e_r^T` reading `va_slot[r]`!
            new_entries[id] = (u_rows, Vec::new(), Vec::new(), vec![perm_to_va_slot[r]]);
        } else {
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
            new_entries[id] = (u_rows, w_cols, c_vm_buses, Vec::new());
        }
    }

    for ((rvc, _), &id) in q_rvc.iter().zip(rvc_slots.iter()) {
        let t = rvc.sensor_perm;
        let mut u_rows = Vec::new();
        for m in &rvc.members {
            if m.perm < npq {
                u_rows.push(n_active + m.perm);
            }
        }
        let mut w_cols = Vec::new();
        let mut c_vm_buses = Vec::new();
        let mut c_cols = Vec::new();
        if t < npq {
            w_cols.push(n_active + t);
        } else if t < n_host && perm_to_vm_slot[t] != usize::MAX {
            c_cols.push(perm_to_vm_slot[t]);
        } else {
            c_vm_buses.push(t);
        }
        new_entries[id] = (u_rows, w_cols, c_vm_buses, c_cols);
    }

    let unchanged = reg.entries.len() == new_entries.len()
        && reg
            .entries
            .iter()
            .zip(new_entries.iter())
            .all(|(old, (u, w, cv, cc))| {
                old.u_rows == *u
                    && old.w_cols == *w
                    && old.c_vm_buses == *cv
                    && old.c_custom_cols == *cc
            });
    if !unchanged {
        reg.clear();
        for (u, w, cv, cc) in new_entries {
            reg.push_with_custom_cols(u, w, cv, cc);
        }
    }
}

/// Phase 1a (`PreSet::Condense1Port`): stamp current P/Q injections from local Bus actuators AND
/// external augmented-node entities into `PortStampTable`.
#[allow(clippy::too_many_arguments)]
fn slack_pre_inject_system(
    grid: Res<HostGrid>,
    state: Res<HostState>,
    mut ports: ResMut<PortStampTable>,
    q_lp: Query<(&HostBusIndex, &LocalActiveSlack, &LocalPReaction), With<PinVa>>,
    q_lq: Query<(&HostBusIndex, &LocalReactiveCtrl, &LocalQReaction), With<PinVm>>,
    q_ds: Query<(&DistributedSlack, &CoordValue), Without<CoordinatedRvc>>,
    q_rvc: Query<(&CoordinatedRvc, &CoordValue), Without<DistributedSlack>>,
) {
    let n_active = grid.n_active();
    let npq = grid.npq;
    let iter = state.iter;

    for (perm, act, react) in &q_lp {
        if perm.0 >= n_active {
            continue; // statically reduced into J_0's Slack partition
        }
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
        if perm.0 >= npq {
            continue; // statically reduced into J_0's PV/Slack partition
        }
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

    for (ds, val) in &q_ds {
        let enforce = ds.enforce_limits && iter >= 1;
        for m in &ds.members {
            if m.perm >= n_active {
                continue; // reference Slack bus P balance is emitted as the augmented row
            }
            let raw = m.base_pu + m.weight * val.value;
            let p_inj = if enforce {
                raw.clamp(m.min_pu, m.max_pu)
            } else {
                raw
            };
            ports.accumulate(PortStampEntry {
                host_perm_s: m.perm,
                s_port: Complex64::new(-p_inj, 0.0),
                ..Default::default()
            });
        }
    }

    for (rvc, val) in &q_rvc {
        let enforce = rvc.enforce_limits && iter >= 1;
        for m in &rvc.members {
            if m.perm >= npq {
                continue; // DynamicAugmentedBus members read RVC injection directly in EmitBorders
            }
            let raw = m.base_pu + m.weight * val.value;
            let q_inj = if enforce {
                raw.clamp(m.min_pu, m.max_pu)
            } else {
                raw
            };
            ports.accumulate(PortStampEntry {
                host_perm_s: m.perm,
                s_port: Complex64::new(0.0, -q_inj),
                ..Default::default()
            });
        }
    }
}

/// Phase 1b (`PreSet::EmitBorders`): emit sparse `(u_col, w_row, c_row, phi)` into `BorderTable`.
#[allow(clippy::too_many_arguments)]
fn slack_emit_borders_system(
    grid: Res<HostGrid>,
    cfg: Res<QlimControlConfig>,
    ports: Res<PortStampTable>,
    buses: Res<HostBusEntities>,
    mut border: ResMut<BorderTable>,
    mut state: ResMut<HostState>,
    mut q_dyn: Query<(
        &HostBusIndex,
        &mut DynamicAugmentedBus,
        Option<&PinVa>,
        Option<&LocalActiveSlack>,
        Option<&mut LocalPReaction>,
        Option<&PinVm>,
        Option<&LocalReactiveCtrl>,
        Option<&mut LocalQReaction>,
    )>,
    mut q_lp: Query<
        (
            &HostBusIndex,
            &PinVa,
            &LocalActiveSlack,
            &mut LocalPReaction,
        ),
        Without<DynamicAugmentedBus>,
    >,
    mut q_lq: Query<
        (
            &HostBusIndex,
            &PinVm,
            &LocalReactiveCtrl,
            &mut LocalQReaction,
        ),
        Without<DynamicAugmentedBus>,
    >,
    mut q_ds: Query<(&DistributedSlack, &mut CoordValue), Without<CoordinatedRvc>>,
    mut q_rvc: Query<(&CoordinatedRvc, &mut CoordValue), Without<DistributedSlack>>,
) {
    let n_host = grid.n_host;
    let n_active = grid.n_active();
    let npq = grid.npq;
    let iter = state.iter;
    let alpha_load = state.loading_alpha;
    let mut extra = 0.0_f64;

    // 0. Global Dynamic Augmented Buses: pre-allocate `(va_handle, vm_handle)` so cross-links know every port ID.
    let mut perm_to_va_handle = vec![usize::MAX; n_host];
    let mut perm_to_vm_handle = vec![usize::MAX; n_host];
    let mut has_dynamic_buses = false;
    for (perm, mut db, ..) in &mut q_dyn {
        let g = perm.0;
        if g < n_active || g >= n_host {
            db.va_border_handle = None;
            db.vm_border_handle = None;
            continue;
        }
        has_dynamic_buses = true;
        let va_h = border.alloc_custom_port(db.va_custom_slot.unwrap_or(0));
        let vm_h = border.alloc_custom_port(db.vm_custom_slot.unwrap_or(0));
        border.port_mut(va_h).dynamic_va_bus = Some(g);
        border.port_mut(vm_h).dynamic_vm_bus = Some(g);
        db.va_border_handle = Some(va_h);
        db.vm_border_handle = Some(vm_h);
        perm_to_va_handle[g] = va_h.0;
        perm_to_vm_handle[g] = vm_h.0;
    }

    // 1. LocalActiveSlack (non-dynamic Schur path)
    for (perm, pin, act, mut react) in &mut q_lp {
        let p = perm.0;
        if p >= n_active {
            react.border_handle = None;
            let p_gen = state.s_calc_total[p].re - grid.effective_s_inj(p, alpha_load).re;
            react.value = p_gen - act.base_pu;
            if act.enforce_limits && (p_gen > act.max_pu + 1e-7 || p_gen < act.min_pu - 1e-7) {
                if iter >= 2 {
                    state.last_error = Some(format!(
                        "ActivePowerExhausted: sole bounded Slack on island {} exceeded P_lim ({p_gen:.4} not in [{:.4}, {:.4}])",
                        buses.island_of_perm[p], act.min_pu, act.max_pu
                    ));
                    return;
                }
                state.force_continue = true;
            }
            continue;
        }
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

    // 2. LocalReactiveCtrl (non-dynamic Schur path)
    for (perm, pin, act, mut react) in &mut q_lq {
        let p = perm.0;
        if p >= npq {
            react.border_handle = None;
            let q_gen = state.s_calc_total[p].im - grid.effective_s_inj(p, alpha_load).im;
            react.value = q_gen - act.base_pu;
            continue;
        }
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

    // Per-bus dynamic coordination injections & unsaturated `(coord_handle, -weight)` links
    let mut dyn_dist_p = if has_dynamic_buses {
        vec![0.0_f64; n_host]
    } else {
        Vec::new()
    };
    let mut dyn_dist_link: Vec<Option<(usize, f64)>> = if has_dynamic_buses {
        vec![None; n_host]
    } else {
        Vec::new()
    };
    let mut dyn_rvc_q = if has_dynamic_buses {
        vec![0.0_f64; n_host]
    } else {
        Vec::new()
    };
    let mut dyn_rvc_link: Vec<Option<(usize, f64)>> = if has_dynamic_buses {
        vec![None; n_host]
    } else {
        Vec::new()
    };

    // 3. External Augmented Node: DistributedSlack (1 row + 1 col in BorderTable)
    for (ds, mut val) in &mut q_ds {
        let r = ds.sensor_perm;
        if ds.enforce_limits && iter == 0 {
            state.force_continue = true;
        }
        let enforce = ds.enforce_limits && iter >= 1;
        let rho = val.value;

        let handle = border.alloc_custom_port(val.custom_slot.unwrap_or(0));
        val.border_handle = Some(handle);

        let r_is_dynamic = r < n_host && perm_to_va_handle[r] != usize::MAX;
        let mut p_act_r = 0.0_f64;
        let mut r_unsat_weight = 0.0_f64;
        let mut any_unsat = false;
        let mut u_entries: Vec<(usize, f64)> = Vec::with_capacity(ds.members.len());

        for m in &ds.members {
            let raw = m.base_pu + m.weight * rho;
            let (p_val, clamped) = if !enforce {
                (raw, false)
            } else if raw > m.max_pu {
                (m.max_pu, true)
            } else if raw < m.min_pu {
                (m.min_pu, true)
            } else {
                (raw, false)
            };
            if r_is_dynamic && m.perm < n_host && perm_to_va_handle[m.perm] != usize::MAX {
                dyn_dist_p[m.perm] += p_val;
                if !clamped {
                    dyn_dist_link[m.perm] = Some((handle.0, -m.weight));
                    any_unsat = true;
                }
            } else if m.perm == r {
                p_act_r += p_val;
                if !clamped {
                    r_unsat_weight += m.weight;
                    any_unsat = true;
                }
            } else if m.perm < n_active && !clamped {
                u_entries.push((m.perm, -m.weight));
                any_unsat = true;
            }
        }

        if !any_unsat {
            state.last_error = Some(format!(
                "ActivePowerExhausted: all DistributedSlack units on island {} saturated simultaneously",
                buses.island_of_perm[r]
            ));
            return;
        }

        if r_is_dynamic {
            // Global Dynamic mode: pure `e_r^T` phase-angle reference row!
            let port = border.port_mut(handle);
            port.u_col.extend(u_entries);
            port.c_row.push((perm_to_va_handle[r], 1.0));
            port.phi = state.v_a[r] - ds.target_va_rad;
            extra = extra.max(port.phi.abs());
        } else {
            let p_fixed_r = grid.effective_s_inj(r, alpha_load).re;
            let phi_r = state.s_calc_total[r].re - p_fixed_r - p_act_r;

            let (port, perm_to_vm) = border.port_mut_with_vm_map(handle);
            port.u_col.extend(u_entries);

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
                        let dp_dvr = (state.s_calc_grid[r].re
                            + state.v_m[r] * state.v_m[r] * y_ri.re)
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
    }

    // 4. External Augmented Node: CoordinatedRvc (1 row + 1 col in BorderTable)
    for (rvc, mut val) in &mut q_rvc {
        let t = rvc.sensor_perm;
        if rvc.enforce_limits && iter == 0 {
            state.force_continue = true;
        }
        let enforce = rvc.enforce_limits && iter >= 1;
        let rho_q = val.value;

        let mut m_min = f64::INFINITY;
        let mut m_max = f64::NEG_INFINITY;
        let mut u_entries: Vec<(usize, f64)> = Vec::with_capacity(rvc.members.len());
        let mut any_unsat = false;
        for m in &rvc.members {
            m_min = m_min.min((m.min_pu - m.base_pu) / m.weight);
            m_max = m_max.max((m.max_pu - m.base_pu) / m.weight);
            let raw = m.base_pu + m.weight * rho_q;
            let clamped = enforce && (raw > m.max_pu || raw < m.min_pu);
            if !clamped {
                any_unsat = true;
                if m.perm < npq {
                    u_entries.push((n_active + m.perm, -m.weight));
                }
            }
        }
        let gamma = (cfg.gamma_scale * diag_abs_b(&grid, t)).max(1.0);
        let (regulating, m_lim) = eval_box_mcp_stateless(
            rho_q,
            state.v_m[t],
            rvc.target_vm_pu,
            m_min,
            m_max,
            gamma,
            enforce,
        );

        let handle = border.alloc_custom_port(val.custom_slot.unwrap_or(0));
        val.border_handle = Some(handle);
        if has_dynamic_buses {
            for m in &rvc.members {
                if m.perm < n_host && perm_to_vm_handle[m.perm] != usize::MAX {
                    let raw = m.base_pu + m.weight * rho_q;
                    let (q_val, clamped) = if !enforce {
                        (raw, false)
                    } else if raw > m.max_pu {
                        (m.max_pu, true)
                    } else if raw < m.min_pu {
                        (m.min_pu, true)
                    } else {
                        (raw, false)
                    };
                    dyn_rvc_q[m.perm] += q_val;
                    if regulating && any_unsat && !clamped {
                        dyn_rvc_link[m.perm] = Some((handle.0, -m.weight));
                    }
                }
            }
        }

        let (port, perm_to_vm) = border.port_mut_with_vm_map(handle);
        if regulating && any_unsat {
            port.u_col.extend(u_entries);
            if t < npq {
                port.w_row.push((n_active + t, 1.0));
            } else if t < n_host && perm_to_vm_handle[t] != usize::MAX {
                port.c_row.push((perm_to_vm_handle[t], 1.0));
            } else if perm_to_vm[t] != usize::MAX {
                port.c_row.push((perm_to_vm[t], 1.0));
            }
            port.phi = state.v_m[t] - rvc.target_vm_pu;
        } else {
            port.c_row.push((handle.0, 1.0));
            port.phi = rho_q - m_lim;
        }
        extra = extra.max(port.phi.abs());
    }

    // 5. Emit all Global Dynamic Augmented Buses (`g >= n_active`): ZERO `dQ/dx` or `dP/dx` when pinned!
    if has_dynamic_buses {
        let cp = grid.y_host.col_offsets();
        let ri = grid.y_host.row_indices();
        let y = grid.y_host.values();

        for (perm, mut db, pin_va, act_p, react_p, pin_vm, act_q, react_q) in &mut q_dyn {
            let g = perm.0;
            let (Some(va_h), Some(vm_h)) = (db.va_border_handle, db.vm_border_handle) else {
                continue;
            };
            let vg = state.v[g];
            let vmg = state.v_m[g];
            let inv_vg = state.inv_vmag[g];
            let s_grid_g = state.s_calc_grid[g];
            let start = cp[g];
            let end = cp[g + 1];

            // 5a. Emit coupling columns `U_va(g)` and `U_vm(g)` into static rows `0..n_active`.
            for p in start..end {
                let i = ri[p];
                if i < n_active {
                    let c_ig = state.v[i] * (y[p] * vg).conj();
                    let va_port = border.port_mut(va_h);
                    va_port.u_col.push((i, c_ig.im));
                    if i < npq {
                        va_port.u_col.push((n_active + i, -c_ig.re));
                    }
                    let vm_port = border.port_mut(vm_h);
                    vm_port.u_col.push((i, c_ig.re * inv_vg));
                    if i < npq {
                        vm_port.u_col.push((n_active + i, c_ig.im * inv_vg));
                    }
                }
            }

            // 5b. Active-power / phase-angle row (`va_h`)
            let p_fixed = grid.effective_s_inj(g, alpha_load).re;
            let p_gen = state.s_calc_total[g].re - p_fixed;
            let mut emit_phys_p = true;
            let mut p_spec_extra = dyn_dist_p[g];
            if let (Some(pin), Some(act)) = (pin_va, act_p) {
                if let Some(mut rp) = react_p {
                    rp.value = p_gen - act.base_pu;
                    rp.border_handle = None;
                }
                if act.enforce_limits && iter == 0 {
                    state.force_continue = true;
                }
                let enforce_p = act.enforce_limits && iter >= 1;
                if db.sole_va_on_island {
                    if act.enforce_limits
                        && (p_gen > act.max_pu + 1e-7 || p_gen < act.min_pu - 1e-7)
                    {
                        if iter >= 2 {
                            state.last_error = Some(format!(
                                "ActivePowerExhausted: sole bounded Slack on island {} exceeded P_lim ({p_gen:.4} not in [{:.4}, {:.4}])",
                                buses.island_of_perm[g], act.min_pu, act.max_pu
                            ));
                            return;
                        }
                        state.force_continue = true;
                    }
                    emit_phys_p = false;
                    let va_port = border.port_mut(va_h);
                    va_port.c_row.push((va_h.0, 1.0));
                    va_port.phi = state.v_a[g] - pin.target_va_rad;
                    extra = extra.max(va_port.phi.abs());
                } else {
                    let gamma = (cfg.gamma_scale * diag_abs_b(&grid, g)).max(1.0);
                    let (reg_p, p_lim) = eval_box_mcp_stateless(
                        p_gen,
                        state.v_a[g],
                        pin.target_va_rad,
                        act.min_pu,
                        act.max_pu,
                        gamma,
                        enforce_p,
                    );
                    if reg_p {
                        emit_phys_p = false;
                        let va_port = border.port_mut(va_h);
                        va_port.c_row.push((va_h.0, 1.0));
                        va_port.phi = state.v_a[g] - pin.target_va_rad;
                        extra = extra.max(va_port.phi.abs());
                    } else {
                        p_spec_extra = p_lim;
                    }
                }
            }
            if emit_phys_p {
                let va_port = border.port_mut(va_h);
                for p in start..end {
                    let j = ri[p];
                    let y_gj = y[grid.mirror[p]];
                    if j == g {
                        let dp_dth = -s_grid_g.im - vmg * vmg * y_gj.im;
                        let dp_dv = (s_grid_g.re + vmg * vmg * y_gj.re) * inv_vg;
                        va_port.c_row.push((va_h.0, dp_dth));
                        va_port.c_row.push((vm_h.0, dp_dv));
                    } else {
                        let c_gj = vg * (y_gj * state.v[j]).conj();
                        let dp_dth = c_gj.im;
                        let dp_dv = c_gj.re * state.inv_vmag[j];
                        if j < npq {
                            va_port.w_row.push((j, dp_dth));
                            va_port.w_row.push((n_active + j, dp_dv));
                        } else if j < n_active {
                            va_port.w_row.push((j, dp_dth));
                        } else if perm_to_va_handle[j] != usize::MAX {
                            va_port.c_row.push((perm_to_va_handle[j], dp_dth));
                            va_port.c_row.push((perm_to_vm_handle[j], dp_dv));
                        }
                    }
                }
                if let Some((ds_h, neg_w)) = dyn_dist_link[g] {
                    va_port.c_row.push((ds_h, neg_w));
                }
                va_port.phi = p_gen - p_spec_extra;
                extra = extra.max(va_port.phi.abs());
            }

            // 5c. Reactive-power / voltage-magnitude row (`vm_h`)
            let q_fixed = grid.effective_s_inj(g, alpha_load).im;
            let q_gen = state.s_calc_total[g].im - q_fixed;
            let mut emit_phys_q = true;
            let mut q_spec_extra = dyn_rvc_q[g];
            if let (Some(pin), Some(act)) = (pin_vm, act_q) {
                if let Some(mut rq) = react_q {
                    rq.value = q_gen - act.base_pu;
                    rq.border_handle = None;
                }
                let enforce_q = act.enforce_limits && cfg.enable_local_qlim && cfg.qlim_active;
                if act.enforce_limits && cfg.enable_local_qlim && !cfg.qlim_active {
                    state.force_continue = true;
                }
                let gamma = (cfg.gamma_scale * diag_abs_b(&grid, g)).max(1.0);
                let (reg_q, q_lim) = eval_box_mcp_stateless(
                    q_gen,
                    vmg,
                    pin.target_vm_pu,
                    act.min_pu,
                    act.max_pu,
                    gamma,
                    enforce_q,
                );
                if reg_q {
                    emit_phys_q = false;
                    db.q_mode = Some(LocalPvMode::Pv);
                    let vm_port = border.port_mut(vm_h);
                    vm_port.c_row.push((vm_h.0, 1.0));
                    vm_port.phi = vmg - pin.target_vm_pu;
                    extra = extra.max(vm_port.phi.abs());
                } else {
                    q_spec_extra = q_lim;
                    db.q_mode = Some(
                        if (q_lim - act.max_pu).abs() <= (q_lim - act.min_pu).abs() {
                            LocalPvMode::QMax
                        } else {
                            LocalPvMode::QMin
                        },
                    );
                }
            } else {
                db.q_mode = None;
            }
            if emit_phys_q {
                let vm_port = border.port_mut(vm_h);
                for p in start..end {
                    let j = ri[p];
                    let y_gj = y[grid.mirror[p]];
                    if j == g {
                        let dq_dth = s_grid_g.re - vmg * vmg * y_gj.re;
                        let dq_dv = (s_grid_g.im - vmg * vmg * y_gj.im) * inv_vg;
                        vm_port.c_row.push((va_h.0, dq_dth));
                        vm_port.c_row.push((vm_h.0, dq_dv));
                    } else {
                        let c_gj = vg * (y_gj * state.v[j]).conj();
                        let dq_dth = -c_gj.re;
                        let dq_dv = c_gj.im * state.inv_vmag[j];
                        if j < npq {
                            vm_port.w_row.push((j, dq_dth));
                            vm_port.w_row.push((n_active + j, dq_dv));
                        } else if j < n_active {
                            vm_port.w_row.push((j, dq_dth));
                        } else if perm_to_va_handle[j] != usize::MAX {
                            vm_port.c_row.push((perm_to_va_handle[j], dq_dth));
                            vm_port.c_row.push((perm_to_vm_handle[j], dq_dv));
                        }
                    }
                }
                if let Some((rvc_h, neg_w)) = dyn_rvc_link[g] {
                    vm_port.c_row.push((rvc_h, neg_w));
                }
                vm_port.phi = q_gen - q_spec_extra;
                extra = extra.max(vm_port.phi.abs());
            }
        }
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
// Ergonomic Helper API on `KronHost` (Zero Bus Pollution for Cross-Bus Entities!)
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

    /// Pin voltage magnitude on a PQ bus `orig_bus` using local `PinVm` + `LocalReactiveCtrl`.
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
        self.world_mut().entity_mut(ent).insert((
            PinVm { target_vm_pu },
            ctrl,
            LocalQReaction::default(),
        ));
    }

    /// Pin phase angle on any active bus `orig_bus` (turns it into a 2nd/3rd fixed-angle Slack).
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
        self.world_mut().entity_mut(ent).insert((
            PinVa { target_va_rad },
            ctrl,
            LocalPReaction::default(),
        ));
    }

    /// Turn any PQ bus into a full fixed `(theta, |V|)` multi-slack reference boundary.
    pub fn pin_pq_as_slack(&mut self, orig_bus: usize, target_vm_pu: f64, target_va_rad: f64) {
        self.pin_active_angle(orig_bus, target_va_rad);
        self.pin_pq_voltage(orig_bus, target_vm_pu);
    }

    /// Spawn a standalone [`DistributedSlack`] augmented-node entity (`1 row + 1 col`), touching
    /// ZERO components on any Bus entity (defaults `target_va_rad` to the reference bus's initial angle).
    pub fn spawn_distributed_slack(
        &mut self,
        ref_orig_bus: usize,
        members: &[(usize, f64, f64, f64, f64)],
        enforce_limits: bool,
    ) -> Entity {
        let default_va = self
            .bus_entity(ref_orig_bus)
            .and_then(|e| self.world().get::<BusNodalBase>(e))
            .map(|b| b.v_init.arg())
            .unwrap_or_else(|| {
                let p = self.bus_perm(ref_orig_bus).expect("valid ref bus");
                self.grid().v_init[p].arg()
            });
        self.spawn_distributed_slack_with_angle(ref_orig_bus, default_va, members, enforce_limits)
    }

    /// Spawn a standalone [`DistributedSlack`] augmented-node entity with an explicit reference angle.
    pub fn spawn_distributed_slack_with_angle(
        &mut self,
        ref_orig_bus: usize,
        target_va_rad: f64,
        members: &[(usize, f64, f64, f64, f64)],
        enforce_limits: bool,
    ) -> Entity {
        let ref_perm = self
            .bus_perm(ref_orig_bus)
            .expect("SlackControlPlugin must be installed");
        let parsed: Vec<CoordMember> = members
            .iter()
            .map(|&(orig, weight, base_pu, min_pu, max_pu)| CoordMember {
                perm: self
                    .bus_perm(orig)
                    .expect("valid member bus in HostBusEntities"),
                orig,
                weight,
                base_pu,
                min_pu,
                max_pu,
            })
            .collect();
        self.world_mut()
            .spawn((
                DistributedSlack {
                    sensor_perm: ref_perm,
                    sensor_orig: ref_orig_bus,
                    target_va_rad,
                    enforce_limits,
                    members: parsed,
                },
                CoordValue::default(),
            ))
            .id()
    }

    /// Spawn a standalone [`CoordinatedRvc`] augmented-node entity (`1 row + 1 col`), touching
    /// ZERO components on any Bus entity.
    pub fn spawn_coordinated_rvc(
        &mut self,
        target_orig_bus: usize,
        target_vm_pu: f64,
        members: &[(usize, f64, f64, f64, f64)],
        enforce_limits: bool,
    ) -> Entity {
        let target_perm = self
            .bus_perm(target_orig_bus)
            .expect("SlackControlPlugin must be installed");
        let parsed: Vec<CoordMember> = members
            .iter()
            .map(|&(orig, weight, base_pu, min_pu, max_pu)| CoordMember {
                perm: self
                    .bus_perm(orig)
                    .expect("valid member bus in HostBusEntities"),
                orig,
                weight,
                base_pu,
                min_pu,
                max_pu,
            })
            .collect();
        self.world_mut()
            .spawn((
                CoordinatedRvc {
                    sensor_perm: target_perm,
                    sensor_orig: target_orig_bus,
                    target_vm_pu,
                    enforce_limits,
                    members: parsed,
                },
                CoordValue::default(),
            ))
            .id()
    }

    /// Enable bidirectional reactive-power limits (`Vtheta <-> Qtheta`) on a base Slack bus
    /// by attaching a standard [`MeshedPvSpec`] (`perm_bus >= n_active`) — zero changes to `J_0`.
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
