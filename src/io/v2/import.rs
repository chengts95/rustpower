//! Pure one-way importers from RustPower native v2 schema files into solver-agnostic ECS `World`s,
//! [`CompositeCase`] trees, and [`SimState`] time-series frames (zero core solver intrusion!).

use std::collections::HashMap;
use std::marker::PhantomData;

use bevy_ecs::prelude::*;
use num_complex::Complex64;

use crate::basic::ecs::elements::*;
use crate::kron_ecs::*;

use super::schema::*;

/// Materialize a single-grid native [`V2CaseFile`] into a solver-agnostic v2 ECS `World`.
pub fn import_v2_case(case: &V2CaseFile) -> Result<World, String> {
    let mut w = World::new();
    w.insert_resource(PFCommonData {
        wbase: 2.0 * std::f64::consts::PI * case.f_hz,
        f_hz: case.f_hz,
        sbase: case.sbase_mva,
    });

    let mut bus_vn: HashMap<i64, f64> = HashMap::with_capacity(case.buses.len());

    // 1. Buses + local nodal constraints
    for b in &case.buses {
        if !b.in_service {
            continue;
        }
        bus_vn.insert(b.id, b.vn_kv);
        let mut em = w.spawn((
            BusID(b.id),
            VmLimit::<PerUnit>::new(0.8, 1.2),
            VNominal(Pair(b.vn_kv, PhantomData::<KV>)),
            Zone(b.zone.clone().unwrap_or_else(|| "V2".into())),
            VBusPu(Complex64::from_polar(b.v_init_vm_pu, b.v_init_va_rad)),
        ));
        if b.dynamic {
            em.insert(DynamicNode);
        } else {
            em.insert(StaticNode);
        }
        if let (Some(x), Some(y)) = (b.x_geo, b.y_geo)
            && x.is_finite()
            && y.is_finite()
        {
            em.insert(BusGeo { x, y });
        }
        if let Some(va) = b.pin_va_rad {
            em.insert((PinVa { target_va_rad: va }, LocalActiveSlack::unlimited()));
        }
        if let Some(vm) = b.pin_vm_pu {
            let lq = if b.enforce_q_limits {
                LocalReactiveCtrl::bounded(
                    0.0,
                    b.q_min_pu.unwrap_or(f64::NEG_INFINITY),
                    b.q_max_pu.unwrap_or(f64::INFINITY),
                )
            } else {
                LocalReactiveCtrl::unlimited()
            };
            em.insert((PinVm { target_vm_pu: vm }, lq));
        }
    }

    // 2. First-class generalized per-unit `PiBranch` elements
    for br in &case.pi_branches {
        if !br.in_service {
            continue;
        }
        if !bus_vn.contains_key(&br.from_bus) || !bus_vn.contains_key(&br.to_bus) {
            return Err(format!(
                "PiBranch {} references missing bus ({} -> {})",
                br.id, br.from_bus, br.to_bus
            ));
        }
        w.spawn((
            ElementId(br.id),
            FromBus(br.from_bus),
            ToBus(br.to_bus),
            br.branch,
        ));
    }

    // 3. First-class `Trafo3W` elements
    for tr in &case.trafos3w {
        if !tr.in_service {
            continue;
        }
        w.spawn((
            ElementId(tr.id),
            Port3Bus::new(tr.bus1, tr.bus2, tr.bus3),
            tr.trafo,
        ));
    }

    // 4. Shunts
    for sh in &case.shunts {
        if !sh.in_service {
            continue;
        }
        let vn_kv = bus_vn.get(&sh.bus).copied().unwrap_or(1.0);
        w.spawn((
            ElementId(sh.id),
            TargetBus(sh.bus),
            ShuntDevice {
                p_mw: sh.p_mw_at_1pu,
                q_mvar: sh.q_mvar_at_1pu,
                vn_kv,
                step: 1,
                max_step: 1,
            },
        ));
    }

    // 5. Scheduled static injections (loads / fixed DERs)
    for inj in &case.injections {
        if !inj.in_service {
            continue;
        }
        if !bus_vn.contains_key(&inj.bus) {
            return Err(format!(
                "Injection {} references missing bus {}",
                inj.id, inj.bus
            ));
        }
        w.spawn((
            ElementId(inj.id),
            TargetBus(inj.bus),
            TargetPMW(inj.p_mw),
            TargetQMVar(inj.q_mvar),
        ));
    }

    // 6. First-class 1-port VSC converters
    for v in &case.vscs {
        let mut em = w.spawn((ElementId(v.id), TargetBus(v.bus), v.converter, v.control));
        if let Some(vl) = v.valve_limits {
            em.insert(vl);
        }
        if let Some(dc) = v.dc_envelope {
            em.insert(dc);
        }
    }

    // 7. First-class 1-port Storage BESS
    for st in &case.storages {
        w.spawn((ElementId(st.id), TargetBus(st.bus), st.storage));
    }

    // 8. Self-contained 1-port `GsuPlant` and `StarPlant` substructures
    for gp in &case.gsu_plants {
        w.spawn((ElementId(gp.id), TargetBus(gp.poi_bus), gp.plant));
    }
    for sp in &case.star_plants {
        w.spawn((ElementId(sp.id), TargetBus(sp.poi_bus), sp.plant.clone()));
    }

    Ok(w)
}

/// Materialize a recursive [`V2CompositeFile`] into a [`CompositeCase`] plus the list of tie IDs
/// whose initial switch state is open (`in_service == false`, e.g., normally-open ring-tie switches).
pub fn import_v2_composite(file: &V2CompositeFile) -> Result<(CompositeCase, Vec<u64>), String> {
    let mut initial_open_ties = Vec::new();
    let comp = import_v2_composite_rec(file, &mut initial_open_ties)?;
    Ok((comp, initial_open_ties))
}

fn import_v2_composite_rec(
    file: &V2CompositeFile,
    initial_open_ties: &mut Vec<u64>,
) -> Result<CompositeCase, String> {
    let case_world = import_v2_case(&file.grid)?;
    let mut subgrids = Vec::with_capacity(file.subgrids.len());
    for att in &file.subgrids {
        let child = import_v2_composite_rec(&att.subgrid, initial_open_ties)?;
        let mut ties = Vec::with_capacity(att.tie_branches.len());
        for t in &att.tie_branches {
            if !t.in_service {
                initial_open_ties.push(t.id);
            }
            ties.push(TieBranchCase {
                id: t.id,
                parent_bus: t.parent_bus,
                child_bus: t.child_bus,
                branch: t.branch,
            });
        }
        subgrids.push(SubgridAttachment {
            subgrid: child,
            tie_branches: ties,
            cross_q_controls: att.cross_q_controls.clone(),
            active_interchanges: Vec::new(),
        });
    }
    Ok(CompositeCase {
        id: file.id,
        case_world,
        subgrids,
    })
}

impl V2CaseFile {
    /// Compute per-bus base static net injection `(P_mw, Q_mvar)` across all in-service
    /// `InjectionFileRecord`s (used as the baseline for zero-recompile [`V2TimeSeriesProfile`] deltas).
    pub fn base_bus_injections_mw(&self) -> HashMap<i64, (f64, f64)> {
        let mut map = HashMap::new();
        for inj in &self.injections {
            if !inj.in_service {
                continue;
            }
            let entry = map.entry(inj.bus).or_insert((0.0, 0.0));
            entry.0 += inj.p_mw;
            entry.1 += inj.q_mvar;
        }
        map
    }
}

impl V2TimeSeriesProfile {
    /// Populate `state.injection_overrides` for time step `step` relative to `base_mw`, ready for
    /// zero-recompile `KronHost::step(&state, &opts)` (`compile_generation == 1`, `symbolic_builds == 1`).
    pub fn apply_step_to_state(
        &self,
        step: usize,
        base_mw: &HashMap<i64, (f64, f64)>,
        state: &mut SimState,
    ) -> Result<(), String> {
        if step >= self.n_steps {
            return Err(format!(
                "profile step {step} out of bounds (n_steps={})",
                self.n_steps
            ));
        }
        let inv_sbase = 1.0 / self.sbase_mva;
        state.injection_overrides.clear();
        for series in &self.bus_series {
            let (p0, q0) = base_mw.get(&series.bus).copied().unwrap_or((0.0, 0.0));
            let dp_pu = (series.p_mw[step] - p0) * inv_sbase;
            let dq_pu = (series.q_mvar[step] - q0) * inv_sbase;
            if dp_pu.abs() > 1e-15 || dq_pu.abs() > 1e-15 {
                state.set_injection_delta(series.bus, Complex64::new(dp_pu, dq_pu));
            }
        }
        Ok(())
    }
}
