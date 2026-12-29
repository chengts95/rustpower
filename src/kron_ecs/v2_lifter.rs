//! Pluggable Offline `v1 -> v2` Case Migration & Lifting Pipeline (`v2_lifter`).
//!
//! Runs completely **outside** the solver to upgrade legacy pandapower / v1 `World` data into a
//! clean RustPower v2 `Case` + initial [`SimState`]:
//! 1. [`extract_initial_state_pass`]: peels runtime `VBusPu` into a standalone [`SimState`].
//! 2. [`promote_legacy_constraints_pass`]: converts legacy `ExtGrid` / `Gen` / `PQLim` into
//!    explicit v2 nodal constraint components (`DynamicNode`/`StaticNode`, `PinVa`, `PinVm`,
//!    `LocalActiveSlack`, `LocalReactiveCtrl`).
//! 3. [`lift_degree1_gsu_plants_pass`]: pluggable `d = 1` pass that absorbs degree-1 GSU
//!    generator bars and their step-up branches into self-contained [`GsuPlant`] entities on
//!    their POI `TargetBus(i64)`, despawning the fake internal generator buses & branches.

use std::collections::{HashMap, HashSet};

use bevy_ecs::prelude::*;
use num_complex::Complex64;

use crate::basic::ecs::{elements::*, powerflow::systems::*};

use super::{constraint_world::*, plugins::*, v2_model::*};

/// Configuration for the offline `v1 -> v2` lifting pipeline.
#[derive(Clone, Copy, Debug)]
pub struct V1ToV2LiftOptions {
    pub import_q_limits: bool,
    pub lift_degree1_gsu_plants: bool,
    pub mark_unbounded_static: bool,
}

impl Default for V1ToV2LiftOptions {
    fn default() -> Self {
        Self {
            import_q_limits: true,
            lift_degree1_gsu_plants: true,
            mark_unbounded_static: false,
        }
    }
}

/// Summary produced by [`lift_v1_world_to_v2_case`].
#[derive(Clone, Debug, Default)]
pub struct V1ToV2LiftReport {
    pub promoted_slacks: usize,
    pub promoted_gens: usize,
    pub lifted_gsu_plants: usize,
    pub removed_fake_buses: usize,
    pub initial_state: SimState,
}

/// Pass 1: Extract `VBusPu` into a standalone [`SimState`] and strip `VBusPu` from the `Case` World.
pub fn extract_initial_state_pass(world: &mut World) -> SimState {
    let mut state = SimState::default();
    let rows: Vec<(Entity, i64, Complex64)> = {
        let mut q = world.query::<(Entity, &BusID, &VBusPu)>();
        q.iter(world).map(|(e, b, v)| (e, b.0, v.0)).collect()
    };
    for (ent, bus, v_pu) in rows {
        state.bus_voltages.push(VBusState { bus, v_pu });
        world.entity_mut(ent).remove::<VBusPu>();
    }
    state.bus_voltages.sort_by_key(|x| x.bus);
    state
}

/// Pass 2: Promote legacy `ExtGrid` / `Gen` / `PQLim` into explicit v2 nodal constraints on `Bus` entities.
pub fn promote_legacy_constraints_pass(
    world: &mut World,
    import_q_limits: bool,
    mark_unbounded_static: bool,
) -> Result<(usize, usize), String> {
    let sbase = world
        .get_resource::<PFCommonData>()
        .ok_or("promote_legacy_constraints_pass requires PFCommonData")?
        .sbase;
    let inv_sbase = 1.0 / sbase;

    let mut bus_map: HashMap<i64, Entity> = HashMap::new();
    {
        let mut q = world.query_filtered::<(Entity, &BusID), Without<OutOfService>>();
        for (e, b) in q.iter(world) {
            bus_map.insert(b.0, e);
        }
    }

    // Collect legacy ExtGrid (TargetVmPu + TargetVaDeg)
    let ext_rows: Vec<(Entity, i64, f64, f64)> = {
        let mut q = world.query_filtered::<(
            Entity,
            &TargetBus,
            &TargetVmPu,
            &TargetVaDeg,
        ), Without<OutOfService>>();
        q.iter(world)
            .map(|(e, tb, vm, va)| (e, tb.0, vm.0, va.0.to_radians()))
            .collect()
    };

    // Collect legacy Gen (TargetPMW + TargetVmPu + optional PQLim)
    let mut gen_vm: HashMap<i64, f64> = HashMap::new();
    let mut gen_qlim: HashMap<i64, (f64, f64)> = HashMap::new();
    let mut gen_ents_to_strip: Vec<Entity> = Vec::new();
    {
        let mut q = world.query_filtered::<(
            Entity,
            &TargetBus,
            &TargetVmPu,
            Option<&PQLim>,
        ), (With<TargetPMW>, Without<OutOfService>)>();
        for (e, tb, vm, lim) in q.iter(world) {
            gen_vm.insert(tb.0, vm.0);
            if import_q_limits {
                let (lo, hi) = lim.map_or((f64::NEG_INFINITY, f64::INFINITY), |l| {
                    (l.q.min * inv_sbase, l.q.max * inv_sbase)
                });
                let entry = gen_qlim.entry(tb.0).or_insert((0.0, 0.0));
                entry.0 += lo;
                entry.1 += hi;
            }
            gen_ents_to_strip.push(e);
        }
    }

    let mut promoted_slacks = 0usize;
    let mut promoted_gens = 0usize;
    let mut slack_buses: HashSet<i64> = HashSet::new();

    for (ext_ent, bid, vm, va_rad) in ext_rows {
        if let Some(&bus_ent) = bus_map.get(&bid) {
            slack_buses.insert(bid);
            let q_ctrl = match gen_qlim.get(&bid) {
                Some(&(lo, hi)) if lo.is_finite() || hi.is_finite() => {
                    LocalReactiveCtrl::bounded(0.0, lo, hi)
                }
                _ => LocalReactiveCtrl::unlimited(),
            };
            let is_bounded = q_ctrl.enforce_limits;
            let mut em = world.entity_mut(bus_ent);
            em.insert((
                PinVa {
                    target_va_rad: va_rad,
                },
                LocalActiveSlack::unlimited(),
                PinVm { target_vm_pu: vm },
                q_ctrl,
            ));
            if mark_unbounded_static && !is_bounded {
                em.remove::<DynamicNode>().insert(StaticNode);
            } else {
                em.remove::<StaticNode>().insert(DynamicNode);
            }
            promoted_slacks += 1;
        }
        world.despawn(ext_ent);
    }

    for (&bid, &vm) in &gen_vm {
        if slack_buses.contains(&bid) {
            continue;
        }
        if let Some(&bus_ent) = bus_map.get(&bid) {
            let q_ctrl = match gen_qlim.get(&bid) {
                Some(&(lo, hi)) if lo.is_finite() || hi.is_finite() => {
                    LocalReactiveCtrl::bounded(0.0, lo, hi)
                }
                _ => LocalReactiveCtrl::unlimited(),
            };
            let is_bounded = q_ctrl.enforce_limits;
            let mut em = world.entity_mut(bus_ent);
            em.insert((PinVm { target_vm_pu: vm }, q_ctrl));
            if mark_unbounded_static && !is_bounded {
                em.remove::<DynamicNode>().insert(StaticNode);
            } else {
                em.remove::<StaticNode>().insert(DynamicNode);
            }
            promoted_gens += 1;
        }
    }
    // Strip legacy `TargetVmPu` / `PQLim` from Gen entities while keeping their `TargetPMW` fixed P!
    for e in gen_ents_to_strip {
        world.entity_mut(e).remove::<(TargetVmPu, PQLim)>();
    }

    // Ensure every remaining plain bus carries `StaticNode`.
    let plain_buses: Vec<Entity> = {
        let mut q = world.query_filtered::<Entity, (
            With<BusID>,
            Without<StaticNode>,
            Without<DynamicNode>,
            Without<OutOfService>,
        )>();
        q.iter(world).collect()
    };
    for e in plain_buses {
        world.entity_mut(e).insert(StaticNode);
    }

    Ok((promoted_slacks, promoted_gens))
}

/// Pass 3 (Pluggable `d = 1` Lifter): Identify degree-1 GSU generator bars connected via a single
/// branch (`TransformerDevice` or `Line`) to a POI bus, absorb them into self-contained [`GsuPlant`]
/// entities attached to `TargetBus(poi_bus_id)`, and despawn the fake internal bus & branch!
pub fn lift_degree1_gsu_plants_pass(world: &mut World) -> Result<(usize, usize), String> {
    let sbase = world
        .get_resource::<PFCommonData>()
        .ok_or("lift_degree1_gsu_plants_pass requires PFCommonData")?
        .sbase;
    let inv_sbase = 1.0 / sbase;

    ensure_pi_model_admittances(world)?;

    // Build BusID -> (Entity, VNominal) and external-reference protection sets.
    let mut bus_info: HashMap<i64, (Entity, f64)> = HashMap::new();
    let mut eligible_leaf: HashMap<i64, (PinVm, LocalReactiveCtrl)> = HashMap::new();
    {
        let mut q = world.query_filtered::<(
            Entity,
            &BusID,
            &VNominal,
            Option<&PinVa>,
            Option<&PinVm>,
            Option<&LocalReactiveCtrl>,
        ), Without<OutOfService>>();
        for (e, bid, vn, va, vm, lq) in q.iter(world) {
            bus_info.insert(bid.0, (e, vn.0.0));
            if va.is_none()
                && let (Some(pvm), Some(ctrl)) = (vm, lq)
            {
                eligible_leaf.insert(bid.0, (*pvm, *ctrl));
            }
        }
    }

    // Protect any bus referenced by cross-bus constraints, switches, VSCs, Storages, or existing plants.
    let mut protected: HashSet<i64> = HashSet::new();
    {
        let mut q = world.query::<&DistributedSlackCase>();
        for ds in q.iter(world) {
            protected.insert(ds.sensor_bus);
            for m in &ds.members {
                protected.insert(m.bus);
            }
        }
    }
    {
        let mut q = world.query::<&CoordinatedRvcCase>();
        for rvc in q.iter(world) {
            protected.insert(rvc.sensor_bus);
            for m in &rvc.members {
                protected.insert(m.bus);
            }
        }
    }
    {
        let mut q = world.query::<&Switch>();
        for sw in q.iter(world) {
            protected.insert(sw.bus);
            if sw.et == "b".into() {
                protected.insert(sw.element);
            }
        }
    }
    {
        let mut q = world.query_filtered::<&TargetBus, Or<(
            With<VscConverter>,
            With<Storage>,
            With<GsuPlant>,
            With<StarPlant>,
        )>>();
        for tb in q.iter(world) {
            protected.insert(tb.0);
        }
    }
    {
        let mut q = world.query_filtered::<&Port3Bus, Without<OutOfService>>();
        for p3 in q.iter(world) {
            protected.insert(p3.bus1);
            protected.insert(p3.bus2);
            protected.insert(p3.bus3);
        }
    }

    // Collect every in-service 2-port branch (`Port4MatPatch`, `FromBus`, `ToBus`, optional `TransformerDevice`).
    struct BranchRec {
        entity: Entity,
        from: i64,
        to: i64,
        patch_pu: nalgebra::Matrix2<Complex64>,
        sn_mva: f64,
    }
    let mut incident: HashMap<i64, Vec<usize>> = HashMap::new();
    let mut branches: Vec<BranchRec> = Vec::new();
    {
        const SQRT3: f64 = 1.7320508075688772;
        let mut q = world.query_filtered::<(
            Entity,
            &Port4MatPatch,
            &FromBus,
            &ToBus,
            Option<&TransformerDevice>,
            Option<&LineParams>,
            Option<&SnMva>,
        ), Without<OutOfService>>();
        for (ent, patch, from, to, trafo, line, sn) in q.iter(world) {
            let (z_base, sn_mva) = if let Some(dev) = trafo {
                (
                    (dev.vn_lv_kv * dev.vn_lv_kv) * inv_sbase,
                    dev.sn_mva * (dev.parallel.max(1) as f64) * dev.df.max(0.0),
                )
            } else {
                let vn = bus_info.get(&from.0).map_or(110.0, |x| x.1);
                let rated = if let Some(lp) = line.filter(|l| l.max_i_ka > 0.0) {
                    SQRT3 * vn * lp.max_i_ka * (lp.parallel.max(1) as f64) * lp.df.max(0.0)
                } else if let Some(s) = sn.filter(|s| s.0 > 0.0) {
                    s.0
                } else {
                    sbase
                };
                ((vn * vn) * inv_sbase, rated)
            };
            let idx = branches.len();
            branches.push(BranchRec {
                entity: ent,
                from: from.0,
                to: to.0,
                patch_pu: patch.0.scale(z_base),
                sn_mva,
            });
            incident.entry(from.0).or_default().push(idx);
            if to.0 != from.0 {
                incident.entry(to.0).or_default().push(idx);
            }
        }
    }
    {
        let mut q =
            world.query_filtered::<(Entity, &PiBranch, &FromBus, &ToBus), Without<OutOfService>>();
        for (ent, br, from, to) in q.iter(world) {
            let idx = branches.len();
            branches.push(BranchRec {
                entity: ent,
                from: from.0,
                to: to.0,
                patch_pu: br.admittance_matrix_pu(),
                sn_mva: if br.rate_a_mva > 0.0 {
                    br.rate_a_mva
                } else {
                    sbase
                },
            });
            incident.entry(from.0).or_default().push(idx);
            if to.0 != from.0 {
                incident.entry(to.0).or_default().push(idx);
            }
        }
    }

    // Collect shunts & fixed injections attached to buses.
    let mut shunt_y_pu: HashMap<i64, Complex64> = HashMap::new();
    let mut shunt_ents: HashMap<i64, Vec<Entity>> = HashMap::new();
    {
        let mut q =
            world.query_filtered::<(Entity, &TargetBus, &ShuntDevice), Without<OutOfService>>();
        for (e, tb, sh) in q.iter(world) {
            let vn_bus = bus_info.get(&tb.0).map_or(sh.vn_kv, |x| x.1);
            let scale = (sh.step as f64) * (vn_bus / sh.vn_kv).powi(2) * inv_sbase;
            let y = Complex64::new(sh.p_mw * scale, -sh.q_mvar * scale);
            *shunt_y_pu.entry(tb.0).or_insert(Complex64::new(0.0, 0.0)) += y;
            shunt_ents.entry(tb.0).or_default().push(e);
        }
    }

    let mut inj_pu: HashMap<i64, Complex64> = HashMap::new();
    let mut inj_ents: HashMap<i64, Vec<Entity>> = HashMap::new();
    {
        let mut q = world.query_filtered::<(
            Entity,
            &TargetBus,
            Option<&TargetPMW>,
            Option<&TargetQMVar>,
        ), Without<OutOfService>>();
        for (e, tb, p, qv) in q.iter(world) {
            if p.is_none() && qv.is_none() {
                continue;
            }
            let s = Complex64::new(
                p.map_or(0.0, |v| v.0 * inv_sbase),
                qv.map_or(0.0, |v| v.0 * inv_sbase),
            );
            *inj_pu.entry(tb.0).or_insert(Complex64::new(0.0, 0.0)) += s;
            inj_ents.entry(tb.0).or_default().push(e);
        }
    }

    let mut next_elem_id = world
        .query::<&ElementId>()
        .iter(world)
        .map(|e| e.0)
        .max()
        .unwrap_or(0)
        + 1;

    let mut leaf_ids: Vec<i64> = eligible_leaf.keys().copied().collect();
    leaf_ids.sort_unstable();

    let mut lifted_buses: HashSet<i64> = HashSet::new();
    let mut to_despawn: Vec<Entity> = Vec::new();
    let mut to_spawn: Vec<(ElementId, TargetBus, GsuPlant)> = Vec::new();

    for g_bus in leaf_ids {
        if protected.contains(&g_bus) {
            continue;
        }
        let Some(inc) = incident.get(&g_bus) else {
            continue;
        };
        if inc.len() != 1 {
            continue;
        }
        let br = &branches[inc[0]];
        let (poi_bus, g_is_from) = if br.from == g_bus && br.to != g_bus {
            (br.to, true)
        } else if br.to == g_bus && br.from != g_bus {
            (br.from, false)
        } else {
            continue;
        };
        if lifted_buses.contains(&poi_bus) {
            continue;
        }
        let p = br.patch_pu;
        let (mut y_gg, y_gs, y_sg, y_ss) = if g_is_from {
            (p[(0, 0)], p[(0, 1)], p[(1, 0)], p[(1, 1)])
        } else {
            (p[(1, 1)], p[(1, 0)], p[(0, 1)], p[(0, 0)])
        };
        if y_gs.norm_sqr() <= 1e-24 || y_sg.norm_sqr() <= 1e-24 {
            continue;
        }
        if let Some(&y_sh) = shunt_y_pu.get(&g_bus) {
            y_gg += y_sh;
        }

        let (pin_vm, ctrl_q) = eligible_leaf[&g_bus];
        let s_fix = inj_pu
            .get(&g_bus)
            .copied()
            .unwrap_or(Complex64::new(0.0, 0.0));
        let plant = GsuPlant {
            in_service: true,
            branch: GsuBranch {
                y_gg,
                y_gs,
                y_sg,
                y_ss,
                sn_mva: br.sn_mva,
            },
            p_spec_pu: s_fix.re,
            q_fixed_pu: s_fix.im,
            v_set_pu: pin_vm.target_vm_pu,
            q_min_pu: ctrl_q.min_pu,
            q_max_pu: ctrl_q.max_pu,
            enforce_limits: ctrl_q.enforce_limits,
        };
        let eid = ElementId(next_elem_id);
        next_elem_id += 1;
        to_spawn.push((eid, TargetBus(poi_bus), plant));

        lifted_buses.insert(g_bus);
        to_despawn.push(bus_info[&g_bus].0);
        to_despawn.push(br.entity);
        if let Some(es) = inj_ents.get(&g_bus) {
            to_despawn.extend(es.iter().copied());
        }
        if let Some(es) = shunt_ents.get(&g_bus) {
            to_despawn.extend(es.iter().copied());
        }
    }

    // Also despawn derived `EShunt` entities owned by despawned shunts/lines.
    let despawn_set: HashSet<Entity> = to_despawn.iter().copied().collect();
    let derived_eshunts: Vec<Entity> = {
        let mut q = world.query_filtered::<(Entity, &ChildOf), With<EShunt>>();
        q.iter(world)
            .filter(|(_, parent)| despawn_set.contains(&parent.0))
            .map(|(e, _)| e)
            .collect()
    };
    for e in derived_eshunts {
        world.despawn(e);
    }
    for e in to_despawn {
        if world.get_entity(e).is_ok() {
            world.despawn(e);
        }
    }
    let lifted = to_spawn.len();
    for bundle in to_spawn {
        world.spawn(bundle);
    }

    // Clear stale derived runtime topology caches so the upgraded World is a pure v2 Case.
    let all_ents: Vec<Entity> = world
        .query_filtered::<Entity, Or<(
            With<BusMatrixIndex>,
            With<FromBusRef>,
            With<ToBusRef>,
            With<TargetBusRef>,
            With<Port2Ref>,
            With<Port4MatPatch>,
        )>>()
        .iter(world)
        .collect();
    for e in all_ents {
        world.entity_mut(e).remove::<(
            BusMatrixIndex,
            FromBusRef,
            ToBusRef,
            TargetBusRef,
            Port2Ref,
            FromBusMatrixIndex,
            ToBusMatrixIndex,
            TargetBusMatrixIndex,
            Port2MatrixIndex,
            Port4MatPatch,
        )>();
    }
    world.remove_resource::<PowerFlowMat>();
    world.remove_resource::<OriginalYBus>();
    world.remove_resource::<NodeLookup>();
    world.remove_resource::<NodeAggRes>();

    Ok((lifted, lifted_buses.len()))
}

/// Run the full pluggable offline `v1 -> v2` migration pipeline on a `World`.
pub fn lift_v1_world_to_v2_case(
    world: &mut World,
    opts: V1ToV2LiftOptions,
) -> Result<V1ToV2LiftReport, String> {
    let initial_state = extract_initial_state_pass(world);
    let (promoted_slacks, promoted_gens) =
        promote_legacy_constraints_pass(world, opts.import_q_limits, opts.mark_unbounded_static)?;
    let (lifted_gsu_plants, removed_fake_buses) = if opts.lift_degree1_gsu_plants {
        lift_degree1_gsu_plants_pass(world)?
    } else {
        (0, 0)
    };
    Ok(V1ToV2LiftReport {
        promoted_slacks,
        promoted_gens,
        lifted_gsu_plants,
        removed_fake_buses,
        initial_state,
    })
}
