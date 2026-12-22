//! Flat counterpart of the child interchange equation. The physical branches
//! already live in Y. Only the actuator injections and sensor row are added.
use super::{math::TwoPortLinearization, subdomain::FlatInterface, *};
use crate::{basic::solver::Solve, qlim::kernels::RemoteMode};
use bevy_app::{App, Plugin};
use bevy_ecs::prelude::*;
use num_complex::Complex64;

#[derive(Component)]
pub struct FlatControl {
    // Original bus indices survive host permutations.
    ties: Vec<(usize, usize, math::TwoPortAdmittance)>,
    pub(crate) members: Vec<usize>,
    pub(crate) gradient: Vec<(usize, [f64; 2])>,
    pub(crate) weights: Vec<f64>,
    pub(crate) phi: f64,
    pub(crate) measurement: (f64, f64),
}

impl FlatControl {
    pub(crate) fn endpoints(&self) -> impl Iterator<Item = usize> + '_ {
        self.ties.iter().flat_map(|&(s, g, _)| [s, g])
    }
}

pub(super) fn install<S: Solve + Default + Send + Sync + 'static>(
    case: &mut World,
    mut builder: KronHostBuilder<S>,
) -> Result<KronHostBuilder<S>, String> {
    let mut installed = false;
    for (eid, ic, interface) in case
        .query::<(&ElementId, &TieActiveInterchangeCase, &FlatInterface)>()
        .iter(case)
    {
        if !ic.enabled {
            continue;
        }
        let map = &builder
            .world_mut()
            .resource::<V2HostIndexMap>()
            .bus_id_to_orig;
        let orig = |id| {
            map.get(&id)
                .copied()
                .ok_or_else(|| format!("unknown interchange bus {id}"))
        };
        let mut ties = Vec::new();
        for t in &interface.0 {
            let y = t.branch.admittance_matrix_pu();
            ties.push((
                orig(t.parent_bus)?,
                orig(t.child_bus)?,
                math::TwoPortAdmittance {
                    y_gg: y[(1, 1)],
                    y_gs: y[(1, 0)],
                    y_sg: y[(0, 1)],
                    y_ss: y[(0, 0)],
                },
            ));
        }
        if ties.is_empty() {
            return Err(format!("interchange {} has no tie lines", ic.id));
        }
        let mut members = Vec::new();
        for m in &ic.members {
            members.push(ChildActiveMember {
                child_orig: orig(m.bus)?,
                child_perm: 0,
                alpha: m.weight,
                dp_min_pu: m.min_pu,
                dp_max_pu: m.max_pu,
            });
        }
        let spec = TieActiveInterchange::new(ic.id, true, ic.target.clone(), ic.kind, members);
        let flat = FlatControl {
            ties,
            members: spec.members.iter().map(|m| m.child_orig).collect(),
            gradient: Vec::new(),
            weights: Vec::new(),
            phi: 0.,
            measurement: (0., 0.),
        };
        builder.world_mut().spawn((
            *eid,
            flat,
            TieActiveInterchangeState::from_spec(&spec),
            spec,
        ));
        installed = true;
    }
    if installed {
        builder = builder.add_plugin(FlatPlugin);
    }
    Ok(builder)
}

struct FlatPlugin;
impl Plugin for FlatPlugin {
    fn build(&self, app: &mut App) {
        nonsmooth_cpf::events::tie_events(app);
        register_checkpoint_component::<TieActiveInterchangeState>(app);
        app.add_systems(
            SolverReset,
            |mut q: Query<(&TieActiveInterchange, &mut TieActiveInterchangeState)>| {
                for (ic, mut st) in &mut q {
                    *st = TieActiveInterchangeState::from_spec(ic);
                }
            },
        );
        app.add_systems(
            SolverPre,
            (
                evaluate.in_set(PreSet::Condense1Port),
                emit.in_set(PreSet::EmitBorders)
                    .run_if(not(is_native_global)),
            ),
        );
        app.add_systems(SolverPost, update.in_set(PostSet::ApplyUpdates));
    }
}

fn evaluate(
    grid: Res<HostGrid>,
    cfg: Res<QlimControlConfig>,
    mut state: ResMut<HostState>,
    mut ports: ResMut<PortStampTable>,
    mut q: Query<(
        &TieActiveInterchange,
        &mut TieActiveInterchangeState,
        &mut FlatControl,
    )>,
) {
    for (ic, mut st, mut flat) in &mut q {
        let perm = |i: usize| grid.orig_to_host_perm[i];
        if flat
            .endpoints()
            .chain(flat.members.iter().copied())
            .any(|i| perm(i) >= grid.n_host)
        {
            state.last_error = Some(format!("interchange {} requires retained buses", ic.id));
            return;
        }
        let lines: Vec<TwoPortLinearization> = flat
            .ties
            .iter()
            .map(|&(s, g, y)| {
                let (s, g) = (perm(s), perm(g));
                y.linearize(
                    state.v[g],
                    state.v_m[g],
                    state.inv_vmag[g],
                    state.v[s],
                    state.v_m[s],
                    state.inv_vmag[s],
                )
            })
            .collect();
        let (p, target, r) = ic.evaluate_measurement(
            &lines,
            cfg.purpose.is_frozen_branch().then_some(st.active_tie),
        );
        let (mode, phi) = cfg.remote(
            st.lambda,
            p,
            target,
            ic.lambda_min,
            ic.lambda_max,
            ic.gamma,
            st.mode,
        );
        state.force_continue |= mode != st.mode || r != st.active_tie;
        st.mode = mode;
        st.active_tie = r;
        flat.phi = phi;
        flat.measurement = (p, target);
        state.extra_mismatch = state.extra_mismatch.max(phi.abs());
        flat.weights.clear();
        if cfg.purpose.allows_reclassify() {
            st.branch_lambda = st.lambda;
        }
        let at = st.branch_lambda;
        let inward = !ic.members.iter().any(|m| m.is_unsaturated(at, 0.));
        for m in &ic.members {
            let w = if st.is_regulating() && (inward || m.is_unsaturated(at, 0.)) {
                -m.alpha
            } else {
                0.
            };
            ports.accumulate(PortStampEntry {
                host_perm_s: perm(m.child_orig),
                s_port: Complex64::new(-m.dp_at(at) + w * (st.lambda - at), 0.),
                ..Default::default()
            });
            flat.weights.push(w);
        }
        flat.gradient.clear();
        for (j, l) in lines.iter().enumerate() {
            if !ic.includes_tie(j, r) {
                continue;
            }
            let (s, g, _) = flat.ties[j];
            for (i, row) in [(s, l.j_ss_dir[0]), (g, l.j_sg[0])] {
                flat.gradient.push((perm(i), row.map(|x| -ic.gamma * x)));
            }
        }
    }
}

fn emit(
    grid: Res<HostGrid>,
    mut border: ResMut<BorderTable>,
    mut q: Query<(&FlatControl, &mut TieActiveInterchangeState)>,
) {
    for (flat, mut st) in &mut q {
        let h = border.alloc_port(None);
        st.border_handle = Some(h);
        let (port, vm) = border.port_mut_with_vm_map(h);
        port.phi = flat.phi;
        if !st.is_regulating() {
            port.c_row.push((h.0, 1.));
            continue;
        }
        for (&i, &x) in flat.members.iter().zip(&flat.weights) {
            let p = grid.orig_to_host_perm[i];
            if p < grid.n_active() {
                port.u_col.push((p, x));
            }
        }
        for &(p, [a, b]) in &flat.gradient {
            if p < grid.n_active() {
                port.w_row.push((p, a));
            }
            if p < grid.npq {
                port.w_row.push((grid.n_active() + p, b));
            } else if vm[p] != usize::MAX {
                port.c_row.push((vm[p], b));
            }
        }
    }
}

fn update(
    grid: Res<HostGrid>,
    state: Res<HostState>,
    mut q: Query<(
        &PermIdx,
        &TieActiveInterchange,
        &mut TieActiveInterchangeState,
    )>,
) {
    if !state.is_step_apply_mode() {
        return;
    }
    for (perm, ic, mut st) in &mut q {
        let step = st
            .border_handle
            .map_or_else(|| state.dz[perm.0 - grid.n_host], |h| state.du[h.0]);
        st.lambda = match st.mode {
            _ if state.mode == SolveMode::Tangent => st.lambda + state.damping * step,
            RemoteMode::Regulating => st.lambda + state.damping * step,
            RemoteMode::AtMax => ic.lambda_max,
            RemoteMode::AtMin => ic.lambda_min,
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::basic::{ecs::elements::*, solver::DefaultSolver};
    use std::marker::PhantomData;
    #[test]
    fn flatten_recursive_preserves_interchange_and_export() {
        let bus = || {
            let mut w = World::new();
            w.insert_resource(PFCommonData {
                wbase: 100. * std::f64::consts::PI,
                f_hz: 50.,
                sbase: 100.,
            });
            let e = w
                .spawn((
                    BusID(7),
                    VNominal(Pair(110., PhantomData::<KV>)),
                    StaticNode,
                ))
                .id();
            (w, e)
        };
        let (mut root, e) = bus();
        root.entity_mut(e).insert((
            PinVa { target_va_rad: 0. },
            LocalActiveSlack::unlimited(),
            PinVm { target_vm_pu: 1. },
            LocalReactiveCtrl::unlimited(),
        ));
        let (child, _) = bus();
        let mut case = CompositeCase {
            id: 1,
            case_world: root,
            subgrids: vec![SubgridAttachment {
                subgrid: CompositeCase {
                    id: 2,
                    case_world: child,
                    subgrids: vec![],
                },
                cross_q_controls: vec![],
                tie_branches: vec![TieBranchCase {
                    id: 101,
                    parent_bus: 7,
                    child_bus: 7,
                    branch: PiBranch::symmetric(0.01, 0.06, 0., 0., 0., 0., 1., 0., 1., 100.),
                }],
                active_interchanges: vec![TieActiveInterchangeCase {
                    id: 777,
                    enabled: true,
                    target: VppInterchangeTarget::TotalInterface { p_limit_pu: 0.25 },
                    kind: VppInterchangeKind::FixedSchedule,
                    members: vec![CoordMemberCase {
                        bus: 7,
                        weight: 1.,
                        base_pu: 0.,
                        min_pu: -0.5,
                        max_pu: 0.5,
                    }],
                }],
            }],
        };
        let (mut flat, map) = flatten_composite_case(&mut case).unwrap();
        let (ic, ties) = flat
            .query::<(&TieActiveInterchangeCase, &FlatInterface)>()
            .single(&flat)
            .unwrap();
        assert_eq!(ic.id, 777);
        assert_eq!(ic.members[0].bus, map.bus_map[&(2, 7)]);
        assert_eq!(ties.0[0].parent_bus, map.bus_map[&(1, 7)]);
        for native in [false, true] {
            let mut b = KronHostBuilder::<DefaultSolver>::from_v2_case(
                &mut flat,
                SubstructurePolicy::FlattenAll,
            )
            .unwrap();
            if native {
                b = b.add_plugin(GlobalAugmentedMatrixPlugin::<DefaultSolver>::default());
            }
            let mut host = b.build();
            let report = host.solve(&HostSolveOptions::default());
            assert!(report.converged, "{:?}", host.state().last_error);
            let slack = host.grid().orig_to_host_perm[0];
            assert!((host.state().s_calc_grid[slack].re + 0.25).abs() < 1e-7);
        }
    }
}
