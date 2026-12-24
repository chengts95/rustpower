//! Pure ECS `Query` Validation Gatekeepers (`gates`).
//!
//! Runs in `SolverValidate` (`ValidateSet::LocalGates -> ClaimDofs -> Finalize`) before Newton
//! starts, rejecting conflicting node classes, unactuated pins, hard-fixed conflicts, DOF double
//! ownership, cross-island coordination, and islands missing angle references at `iter == 0`.

use bevy_app::{App, Plugin};
use bevy_ecs::prelude::*;

use super::{
    super::{
        constraint_world::{ConstraintTopology, DynamicNode, StaticNode},
        contract::*,
    },
    bus_components::*,
    slack_constraints::compute_host_islands,
    vsc::{VscActiveControl, VscControl, VscConverter},
};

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
                PermIdx(perm),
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

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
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
    q_vsc: Query<(&PowerPort, Option<&HostOrigBus>, &VscConverter, &VscControl)>,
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
        let s_isl = dof.island_of_slot[s_slot];
        let has_vsc_droop = q_vsc.iter().any(|(port, orig, conv, ctrl)| {
            if !conv.in_service {
                return false;
            }
            let slot = if subworld {
                orig.map_or(port.bus, |o| o.0)
            } else {
                port.bus
            };
            slot < n_slots
                && dof.island_of_slot[slot] == s_isl
                && matches!(
                    ctrl.active,
                    VscActiveControl::FrequencyDroop { weight, .. } if weight.is_finite() && weight > 0.0
                )
        });
        if ds.members.is_empty() && !has_vsc_droop {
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
