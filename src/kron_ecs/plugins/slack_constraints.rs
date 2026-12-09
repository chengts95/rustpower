//! Modular Nodal & Augmented-Node Constraint Plugins plugged directly into [`KronHost`].
//!
//! Strict two-tier ECS ontology (zero second solver, zero duplicate Newton loop, ZERO cross-plugin imports):
//!
//! 1. **Bus Entity (1 Host Bus = 1 Entity, purely local `Copy` components, ZERO cross-bus tags)**:
//!    - Local active-power / angle boundary: [`PinVa`] + [`LocalActiveSlack`] (+ [`LocalPReaction`])
//!    - Local reactive-power / voltage boundary: [`PinVm`] + [`LocalReactiveCtrl`] (+ [`LocalQReaction`])
//!    - Hard fixed-injection guards: [`HardFixedP`], [`HardFixedQ`]
//!
//! 2. **Augmented-Node Entity (1 Cross-Bus Constraint = 1 External Entity = 1 Augmented Row/Col)**:
//!    - [`DistributedSlack`] + [`CoordValue`]: multi-unit active-power sharing (`rho_P`)
//!    - [`CoordinatedRvc`] + [`CoordValue`]: multi-unit remote voltage control (`rho_Q`)
//!
//! Communicates with other plugins strictly through contract resources (`DofOwnershipTable`,
//! `CustomBorderRegistry`, `DynamicBusTable`, `PortStampTable`, `BorderTable`).

use bevy_app::{App, Plugin};
use bevy_ecs::prelude::*;
use num_complex::Complex64;

use crate::qlim::model::LocalPvSpec;

use super::{
    super::{
        constraint_world::{
            BusNodalBase, ConstraintTopology, DynamicAugmentedBus, DynamicNode, StaticNode,
        },
        contract::{
            BorderHandle, BorderTable, CompileSet, CustomBorderRegistry, DofOwnershipTable,
            HostGrid, HostState, PortStampEntry, PortStampTable, PostSet, PreSet, SolveMode,
            SolverCompile, SolverPost, SolverPre, SolverReset, SolverValidate, ValidateSet,
        },
        global_native::is_native_global,
        host::KronHost,
    },
    ConstraintSchedulePlugin, DynamicBusPlugin, DynamicBusTable, MeshedPvPlugin, MeshedPvSpec,
    MeshedPvState, QlimControlConfig,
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

/// Local phase-angle pin `theta[bus] = target_va_rad` on a host bus entity.
#[derive(Component, Clone, Copy, Debug)]
pub struct PinVa {
    pub target_va_rad: f64,
}

/// Local active-power actuator on a host bus (self-contained, no `group`).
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

/// Local voltage-magnitude pin `|V[bus]| = target_vm_pu` on a host bus entity.
#[derive(Component, Clone, Copy, Debug)]
pub struct PinVm {
    pub target_vm_pu: f64,
}

/// Local reactive-power actuator on a host bus (self-contained, no `group`).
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
#[derive(Component, Clone, Debug)]
pub struct DistributedSlack {
    pub sensor_perm: usize,
    pub sensor_orig: usize,
    pub target_va_rad: f64,
    pub enforce_limits: bool,
    pub members: Vec<CoordMember>,
}

/// External augmented-node entity for multi-unit coordinated reactive voltage control (`rho_Q`).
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
// Plugin 1: `ConstraintValidationPlugin` (Local Query + Shared DofOwnershipTable)
// ============================================================================

/// Installs `HostBusEntities` and modular conflict gatekeepers across [`ValidateSet`]:
/// - `LocalGates`: resets [`DofOwnershipTable`] and runs pure single-entity Bus `Query` checks;
/// - `ClaimDofs`: claims local Bus & `DistributedSlack`/`CoordinatedRvc` DOF bits (independent plugins
///   like `VscPlugin` claim their own bits in parallel without cross-plugin imports);
/// - `Finalize`: verifies every synchronous island has at least one angle reference (`VA_ROW | ANGLE_REF`).
#[derive(Default)]
pub struct ConstraintValidationPlugin;

impl Plugin for ConstraintValidationPlugin {
    fn build(&self, app: &mut App) {
        ensure_host_bus_entities(app.world_mut());
        app.add_systems(
            SolverValidate,
            (
                reset_dof_ownership_table,
                gate_conflicting_static_dynamic_tag,
                gate_static_node_dynamic_limits,
                gate_unactuated_pin_va,
                gate_unactuated_pin_vm,
                gate_unpinned_local_actuators,
                gate_hard_fixed_local_conflicts,
            )
                .chain()
                .in_set(ValidateSet::LocalGates),
        );
        app.add_systems(
            SolverValidate,
            claim_slack_and_local_dofs_system.in_set(ValidateSet::ClaimDofs),
        );
        app.add_systems(
            SolverValidate,
            finalize_island_angle_references_system.in_set(ValidateSet::Finalize),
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

fn reset_dof_ownership_table(
    topo: Option<Res<ConstraintTopology>>,
    buses: Res<HostBusEntities>,
    mut dof: ResMut<DofOwnershipTable>,
) {
    if let Some(t) = topo.as_ref() {
        dof.reset(true, t.n_islands, t.island_of_bus.clone());
    } else {
        dof.reset(false, buses.n_islands, buses.island_of_perm.clone());
    }
}

fn gate_conflicting_static_dynamic_tag(
    mut state: ResMut<HostState>,
    q: Query<&HostOrigBus, (With<StaticNode>, With<DynamicNode>)>,
) {
    if let Some(b) = q.iter().next() {
        fail_validation(
            &mut state,
            format!(
                "ConflictingNodeClass: bus {} carries both StaticNode and DynamicNode tags",
                b.0
            ),
        );
    }
}

fn gate_static_node_dynamic_limits(
    mut state: ResMut<HostState>,
    q: Query<
        (
            &HostOrigBus,
            Option<&LocalActiveSlack>,
            Option<&LocalReactiveCtrl>,
        ),
        With<StaticNode>,
    >,
    q_qtheta: Query<&HostOrigBus, (With<StaticNode>, With<PinVa>, Without<PinVm>)>,
) {
    if let Some(b) = q_qtheta.iter().next() {
        fail_validation(
            &mut state,
            format!(
                "StaticNodeAngleWithoutVoltagePin: bus {} is tagged StaticNode with PinVa but no PinVm (tag it DynamicNode)",
                b.0
            ),
        );
        return;
    }
    for (orig, act_p, act_q) in &q {
        if act_p.is_some_and(|a| a.enforce_limits) || act_q.is_some_and(|a| a.enforce_limits) {
            fail_validation(
                &mut state,
                format!(
                    "StaticNodeDynamicLimitConflict: bus {} is tagged StaticNode but has bounded limits (tag it DynamicNode)",
                    orig.0
                ),
            );
            return;
        }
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

#[allow(clippy::too_many_arguments)]
fn claim_slack_and_local_dofs_system(
    grid: Res<HostGrid>,
    mut dof: ResMut<DofOwnershipTable>,
    mut state: ResMut<HostState>,
    q_va: Query<(&HostBusIndex, &HostOrigBus, &PinVa, &LocalActiveSlack)>,
    q_vm: Query<(&HostBusIndex, &HostOrigBus, &PinVm, &LocalReactiveCtrl)>,
    q_hp: Query<(&HostBusIndex, &HostOrigBus), With<HardFixedP>>,
    q_hq: Query<(&HostBusIndex, &HostOrigBus), With<HardFixedQ>>,
    q_ds: Query<&DistributedSlack>,
    q_rvc: Query<&CoordinatedRvc>,
) {
    let subworld = dof.subworld_mode;
    let n_slots = dof.bits.len();
    let n_active = grid.n_active();
    let npq = grid.npq;

    for (perm, orig) in &q_hp {
        let s = if subworld { orig.0 } else { perm.0 };
        dof.set(s, DofOwnershipTable::HARD_P);
    }
    for (perm, orig) in &q_hq {
        let s = if subworld { orig.0 } else { perm.0 };
        dof.set(s, DofOwnershipTable::HARD_Q);
    }

    // 1. Local Bus active constraints
    for (perm, orig, pin, act) in &q_va {
        let s = if subworld { orig.0 } else { perm.0 };
        if !pin.target_va_rad.is_finite() {
            fail_validation(
                &mut state,
                format!("InvalidTarget: non-finite PinVa on bus {}", orig.0),
            );
        }
        if !subworld && perm.0 >= n_active {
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
        if dof.has(s, DofOwnershipTable::VA_ROW) || dof.has(s, DofOwnershipTable::P_COL) {
            fail_validation(
                &mut state,
                format!(
                    "ConflictingActiveOwnership: multiple active constraints claim bus {}",
                    orig.0
                ),
            );
        }
        dof.set(s, DofOwnershipTable::VA_ROW | DofOwnershipTable::P_COL);
    }

    // 2. Local Bus reactive constraints
    for (perm, orig, pin, act) in &q_vm {
        let s = if subworld { orig.0 } else { perm.0 };
        if !pin.target_vm_pu.is_finite() || pin.target_vm_pu <= 0.0 {
            fail_validation(
                &mut state,
                format!("InvalidTarget: invalid PinVm on bus {}", orig.0),
            );
        }
        if !subworld && perm.0 >= npq {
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
        if dof.has(s, DofOwnershipTable::VM_ROW) || dof.has(s, DofOwnershipTable::Q_COL) {
            fail_validation(
                &mut state,
                format!(
                    "ConflictingReactiveOwnership: multiple voltage/reactive constraints claim bus {}",
                    orig.0
                ),
            );
        }
        dof.set(s, DofOwnershipTable::VM_ROW | DofOwnershipTable::Q_COL);
    }

    // 3. External Augmented-Node Entities: DistributedSlack
    for ds in &q_ds {
        let s_slot = if subworld {
            ds.sensor_orig
        } else {
            ds.sensor_perm
        };
        if s_slot >= n_slots || (!subworld && ds.sensor_perm < n_active) {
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
        if dof.has(s_slot, DofOwnershipTable::VA_ROW) {
            fail_validation(
                &mut state,
                format!(
                    "ConflictingActiveOwnership: multiple active constraints claim reference bus {}",
                    ds.sensor_orig
                ),
            );
        }
        dof.set(s_slot, DofOwnershipTable::VA_ROW);

        let s_isl = dof.island_of_slot[s_slot];
        for m in &ds.members {
            let m_slot = if subworld { m.orig } else { m.perm };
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
            if dof.island_of_slot[m_slot] != s_isl {
                fail_validation(
                    &mut state,
                    format!(
                        "CrossIslandCoord: DistributedSlack member bus {} not in same island as sensor bus {}",
                        m.orig, ds.sensor_orig
                    ),
                );
            }
            if dof.has(m_slot, DofOwnershipTable::HARD_P) {
                fail_validation(
                    &mut state,
                    format!(
                        "HardFixedPConflict: bus {} is marked HardFixedP but actuated by DistributedSlack",
                        m.orig
                    ),
                );
            }
            if dof.has(m_slot, DofOwnershipTable::P_COL) {
                fail_validation(
                    &mut state,
                    format!(
                        "ConflictingActiveOwnership: bus {} is claimed by multiple active-power actuators",
                        m.orig
                    ),
                );
            }
            dof.set(m_slot, DofOwnershipTable::P_COL);
        }
    }

    // 4. External Augmented-Node Entities: CoordinatedRvc
    for rvc in &q_rvc {
        let t_slot = if subworld {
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
        if dof.has(t_slot, DofOwnershipTable::VM_ROW) {
            fail_validation(
                &mut state,
                format!(
                    "ConflictingReactiveOwnership: multiple voltage constraints pin bus {}",
                    rvc.sensor_orig
                ),
            );
        }
        dof.set(t_slot, DofOwnershipTable::VM_ROW);

        let s_isl = dof.island_of_slot[t_slot];
        for m in &rvc.members {
            let m_slot = if subworld { m.orig } else { m.perm };
            if m_slot >= n_slots || (!subworld && m.perm >= npq) {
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
            if dof.island_of_slot[m_slot] != s_isl {
                fail_validation(
                    &mut state,
                    format!(
                        "CrossIslandCoord: CoordinatedRvc member bus {} not in same island as target bus {}",
                        m.orig, rvc.sensor_orig
                    ),
                );
            }
            if dof.has(m_slot, DofOwnershipTable::HARD_Q) {
                fail_validation(
                    &mut state,
                    format!(
                        "HardFixedQConflict: bus {} is marked HardFixedQ but actuated by CoordinatedRvc",
                        m.orig
                    ),
                );
            }
            if dof.has(m_slot, DofOwnershipTable::Q_COL) {
                fail_validation(
                    &mut state,
                    format!(
                        "ConflictingReactiveOwnership: bus {} is claimed by multiple reactive-power actuators",
                        m.orig
                    ),
                );
            }
            dof.set(m_slot, DofOwnershipTable::Q_COL);
        }
    }
}

fn finalize_island_angle_references_system(
    dof: Res<DofOwnershipTable>,
    mut state: ResMut<HostState>,
) {
    if !dof.subworld_mode || state.last_error.is_some() {
        return;
    }
    let mut island_has_va = vec![false; dof.n_islands];
    let mask = DofOwnershipTable::VA_ROW | DofOwnershipTable::ANGLE_REF;
    for (slot, &bits) in dof.bits.iter().enumerate() {
        if (bits & mask) != 0 {
            island_has_va[dof.island_of_slot[slot]] = true;
        }
    }
    for (isl, &has_va) in island_has_va.iter().enumerate() {
        if !has_va {
            fail_validation(
                &mut state,
                format!(
                    "MissingAngleReference: synchronous island {isl} has no PinVa, DistributedSlack, or GFM VSC"
                ),
            );
        }
    }
}

// ============================================================================
// Plugin 2: `SlackControlPlugin` (Plugs into KronHost Schur AND Global Backends!)
// ============================================================================

/// Modular Bevy `Plugin` adding local fixed-angle Slack / PQ voltage pins AND external
/// augmented-node entities ([`DistributedSlack`], [`CoordinatedRvc`]) directly into [`KronHost`].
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
        if !app.is_plugin_added::<DynamicBusPlugin>() {
            app.add_plugins(DynamicBusPlugin);
        }
        app.add_systems(SolverReset, slack_control_reset_system);
        app.add_systems(
            SolverCompile,
            reserve_slack_and_coord_borders_system
                .in_set(CompileSet::ReserveBorders)
                .run_if(not(is_native_global)),
        );
        app.add_systems(
            SolverPre,
            (
                slack_pre_inject_system
                    .in_set(PreSet::Condense1Port)
                    .run_if(not(is_native_global)),
                slack_emit_borders_system
                    .in_set(PreSet::EmitBorders)
                    .run_if(not(is_native_global)),
            ),
        );
        app.add_systems(
            SolverPost,
            slack_post_update_system
                .in_set(PostSet::ApplyUpdates)
                .run_if(not(is_native_global)),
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

/// `CompileSet::ReserveBorders`: independently reserve CSC slots for local pins and cross-bus
/// augmented nodes (`DistributedSlack`, `CoordinatedRvc`), linking to `DynamicBusTable` slots when
/// operating in Global-Dynamic mode.
#[allow(clippy::too_many_arguments)]
fn reserve_slack_and_coord_borders_system(
    grid: Res<HostGrid>,
    state: Res<HostState>,
    dyn_table: Res<DynamicBusTable>,
    mut reg: ResMut<CustomBorderRegistry>,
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
    let n_active = grid.n_active();
    let npq = grid.npq;

    // 1. LocalActiveSlack (only active buses `perm < n_active`; statically reduced Slacks need 0 slots)
    for (perm, mut react) in &mut q_lp {
        if perm.0 >= n_active {
            react.custom_slot = None;
            continue;
        }
        let id = reg.push(vec![perm.0], vec![perm.0], Vec::new());
        react.custom_slot = Some(id);
    }

    // 2. LocalReactiveCtrl (only full-DOF buses `perm < npq`; statically reduced PV/Slacks use MeshedPvPlugin)
    for (perm, mut react) in &mut q_lq {
        if perm.0 >= npq {
            react.custom_slot = None;
            continue;
        }
        let r = n_active + perm.0;
        let id = reg.push(vec![r], vec![r], Vec::new());
        react.custom_slot = Some(id);
    }

    // 3. External Augmented Node: DistributedSlack
    for (ds, mut val) in &mut q_ds {
        let r = ds.sensor_perm;
        let mut u_rows = Vec::new();
        for m in &ds.members {
            if m.perm < n_active {
                u_rows.push(m.perm);
            }
        }
        let id = if let Some(va_slot) = dyn_table.va_slot(r) {
            // Global-Dynamic mode: pure `e_r^T` phase-angle reference row!
            reg.push_with_custom_cols(u_rows, Vec::new(), Vec::new(), vec![va_slot])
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
            reg.push(u_rows, w_cols, c_vm_buses)
        };
        val.custom_slot = Some(id);
        // Link any dynamic member bus's `va_slot` to this `DistributedSlack` column `id`.
        for m in &ds.members {
            if let Some(m_va_slot) = dyn_table.va_slot(m.perm) {
                reg.add_custom_col(m_va_slot, id);
            }
        }
    }

    // 4. External Augmented Node: CoordinatedRvc
    for (rvc, mut val) in &mut q_rvc {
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
        } else if let Some(t_vm_slot) = dyn_table.vm_slot(t) {
            c_cols.push(t_vm_slot);
        } else {
            c_vm_buses.push(t);
        }
        let id = reg.push_with_custom_cols(u_rows, w_cols, c_vm_buses, c_cols);
        val.custom_slot = Some(id);
        // Link any dynamic member bus's `vm_slot` to this `CoordinatedRvc` column `id`.
        for m in &rvc.members {
            if let Some(m_vm_slot) = dyn_table.vm_slot(m.perm) {
                reg.add_custom_col(m_vm_slot, id);
            }
        }
    }
}

/// Phase 1a (`PreSet::Condense1Port`): stamp current P/Q injections from active local actuators &
/// cross-bus entities onto non-dynamic host buses in `PortStampTable`.
#[allow(clippy::too_many_arguments)]
fn slack_pre_inject_system(
    grid: Res<HostGrid>,
    state: Res<HostState>,
    mut ports: ResMut<PortStampTable>,
    q_lp: Query<
        (&HostBusIndex, &LocalActiveSlack, &LocalPReaction),
        (With<PinVa>, Without<DynamicAugmentedBus>),
    >,
    q_lq: Query<
        (&HostBusIndex, &LocalReactiveCtrl, &LocalQReaction),
        (With<PinVm>, Without<DynamicAugmentedBus>),
    >,
    q_ds: Query<(&DistributedSlack, &CoordValue), Without<CoordinatedRvc>>,
    q_rvc: Query<(&CoordinatedRvc, &CoordValue), Without<DistributedSlack>>,
) {
    let n_active = grid.n_active();
    let npq = grid.npq;
    let iter = state.iter;

    for (perm, act, react) in &q_lp {
        if perm.0 >= n_active {
            continue;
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
            continue;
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
                continue;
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
                continue;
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

/// Phase 1b (`PreSet::EmitBorders`): emit non-dynamic local pins and cross-bus augmented nodes
/// (`DistributedSlack`, `CoordinatedRvc`), recording any dynamic-bus links into `DynamicBusTable`.
#[allow(clippy::too_many_arguments)]
fn slack_emit_borders_system(
    grid: Res<HostGrid>,
    cfg: Res<QlimControlConfig>,
    ports: Res<PortStampTable>,
    buses: Res<HostBusEntities>,
    mut dyn_table: ResMut<DynamicBusTable>,
    mut border: ResMut<BorderTable>,
    mut state: ResMut<HostState>,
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
    let n_active = grid.n_active();
    let npq = grid.npq;
    let iter = state.iter;
    let alpha_load = state.loading_alpha;
    let mut extra = 0.0_f64;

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
        let gamma = (cfg.gamma_scale * diag_abs_b(&grid, p)).max(1.0);
        let (regulating, m_lim) = eval_box_mcp_stateless(
            m,
            state.v_a[p],
            pin.target_va_rad,
            act.min_pu - act.base_pu,
            act.max_pu - act.base_pu,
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
        let gamma = (cfg.gamma_scale * diag_abs_b(&grid, p)).max(1.0);
        let (regulating, m_lim) = eval_box_mcp_stateless(
            m,
            state.v_m[p],
            pin.target_vm_pu,
            act.min_pu - act.base_pu,
            act.max_pu - act.base_pu,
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

    // 3. External Augmented Node: DistributedSlack
    for (ds, mut val) in &mut q_ds {
        let r = ds.sensor_perm;
        if ds.enforce_limits && iter == 0 {
            state.force_continue = true;
        }
        let enforce = ds.enforce_limits && iter >= 1;
        let rho = val.value;

        let handle = border.alloc_custom_port(val.custom_slot.unwrap_or(0));
        val.border_handle = Some(handle);

        let r_va_handle = dyn_table.va_handle(r);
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
            if r_va_handle.is_some() && dyn_table.va_handle(m.perm).is_some() {
                let link = (!clamped).then_some((handle.0, -m.weight));
                dyn_table.record_active_coord(m.perm, p_val, link);
                if !clamped {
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

        if let Some(va_h) = r_va_handle {
            // Global-Dynamic mode: pure `e_r^T` phase-angle reference row!
            let port = border.port_mut(handle);
            port.u_col.extend(u_entries);
            port.c_row.push((va_h, 1.0));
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

    // 4. External Augmented Node: CoordinatedRvc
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
        if dyn_table.has_dynamic_buses {
            for m in &rvc.members {
                if dyn_table.vm_handle(m.perm).is_some() {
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
                    let link =
                        (regulating && any_unsat && !clamped).then_some((handle.0, -m.weight));
                    dyn_table.record_reactive_coord(m.perm, q_val, link);
                }
            }
        }

        let t_vm_handle = dyn_table.vm_handle(t);
        let (port, perm_to_vm) = border.port_mut_with_vm_map(handle);
        if regulating && any_unsat {
            port.u_col.extend(u_entries);
            if t < npq {
                port.w_row.push((n_active + t, 1.0));
            } else if let Some(vm_h) = t_vm_handle {
                port.c_row.push((vm_h, 1.0));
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

    /// Pin voltage magnitude on a bus using local `PinVm` + `LocalReactiveCtrl`.
    pub fn pin_pq_voltage(&mut self, orig_bus: usize, target_vm_pu: f64) {
        self.set_pq_local_reactive(orig_bus, target_vm_pu, LocalReactiveCtrl::unlimited());
    }

    /// Attach a local reactive-voltage constraint on bus `orig_bus`.
    pub fn set_pq_local_reactive(
        &mut self,
        orig_bus: usize,
        target_vm_pu: f64,
        ctrl: LocalReactiveCtrl,
    ) {
        let ent = self
            .bus_entity(orig_bus)
            .expect("SlackControlPlugin / ConstraintValidationPlugin must be installed");
        let mut em = self.world_mut().entity_mut(ent);
        if em.contains::<StaticNode>() {
            em.remove::<StaticNode>().insert(DynamicNode);
        }
        em.insert((PinVm { target_vm_pu }, ctrl, LocalQReaction::default()));
    }

    /// Pin phase angle on bus `orig_bus` (turns it into a fixed-angle Slack).
    pub fn pin_active_angle(&mut self, orig_bus: usize, target_va_rad: f64) {
        self.set_local_active_slack(orig_bus, target_va_rad, LocalActiveSlack::unlimited());
    }

    /// Attach a local fixed-angle Slack (with optional `P_lim`) on bus `orig_bus`.
    pub fn set_local_active_slack(
        &mut self,
        orig_bus: usize,
        target_va_rad: f64,
        ctrl: LocalActiveSlack,
    ) {
        let ent = self
            .bus_entity(orig_bus)
            .expect("SlackControlPlugin / ConstraintValidationPlugin must be installed");
        let mut em = self.world_mut().entity_mut(ent);
        if em.contains::<StaticNode>() {
            em.remove::<StaticNode>().insert(DynamicNode);
        }
        em.insert((PinVa { target_va_rad }, ctrl, LocalPReaction::default()));
    }

    /// Turn a bus into a full fixed `(theta, |V|)` multi-slack reference boundary.
    pub fn pin_pq_as_slack(&mut self, orig_bus: usize, target_vm_pu: f64, target_va_rad: f64) {
        self.pin_active_angle(orig_bus, target_va_rad);
        self.pin_pq_voltage(orig_bus, target_vm_pu);
    }

    /// Spawn a standalone [`DistributedSlack`] augmented-node entity (`1 row + 1 col`).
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

    /// Spawn a standalone [`CoordinatedRvc`] augmented-node entity (`1 row + 1 col`).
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
// Pure Math Helpers (shared `pub(crate)` with `DynamicBusPlugin`)
// ============================================================================

#[inline]
pub(crate) fn eval_box_mcp_stateless(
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
pub(crate) fn diag_abs_b(grid: &HostGrid, perm: usize) -> f64 {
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
