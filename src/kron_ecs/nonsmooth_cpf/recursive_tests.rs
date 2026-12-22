use super::*;
use crate::basic::{ecs::elements::*, solver::DefaultSolver};
use bevy_ecs::prelude::*;
use std::marker::PhantomData;

#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) enum Case {
    Fold,
    Pair,
    Tie,
    Cross,
    Boundary,
    Split,
    Rvc,
    CrossMember,
}

fn line(x: f64) -> PiBranch {
    PiBranch::symmetric(0., x, 0., 0., 0., 0., 1., 0., 1., 100.)
}
fn bus(w: &mut World, i: i64) -> Entity {
    w.spawn((
        BusID(i),
        VNominal(Pair(110., PhantomData::<KV>)),
        StaticNode,
    ))
    .id()
}
pub(super) fn network(d: u64, depth: u64, case: Case) -> CompositeCase {
    let mut w = World::new();
    w.insert_resource(PFCommonData {
        wbase: 100. * std::f64::consts::PI,
        f_hz: 50.,
        sbase: 100.,
    });
    if d == 0 {
        let slack = bus(&mut w, 0);
        w.entity_mut(slack).insert((
            PinVa { target_va_rad: 0. },
            PinVm { target_vm_pu: 1. },
            LocalActiveSlack::unlimited(),
            LocalReactiveCtrl::unlimited(),
        ));
        w.spawn((FromBus(0), ToBus(1), line(0.1)));
    }
    let endpoint = bus(&mut w, 1);
    let q = (1. - (1. - 0.42_f64.powi(2)).sqrt()) / 0.7;
    if case == Case::Split && d == 0 {
        let max = q + (1. - (1. - 0.06_f64.powi(2)).sqrt()) / 0.1;
        w.entity_mut(endpoint).remove::<StaticNode>().insert((
            DynamicNode,
            PinVm { target_vm_pu: 1. },
            LocalReactiveCtrl::bounded(0., -1., max),
        ));
    }
    let mut subgrids = vec![];
    if d < depth {
        let mut att = SubgridAttachment {
            subgrid: network(d + 1, depth, case),
            tie_branches: vec![TieBranchCase {
                id: d + 100,
                parent_bus: 1,
                child_bus: 1,
                branch: line(0.4 / depth as f64),
            }],
            active_interchanges: vec![],
            cross_q_controls: vec![],
        };
        let m = CoordMemberCase {
            bus: 1,
            weight: 1.,
            base_pu: 0.,
            min_pu: -1.,
            max_pu: 0.2,
        };
        if d + 1 == depth {
            match case {
                Case::Tie => att.active_interchanges.push(TieActiveInterchangeCase {
                    id: 1010,
                    enabled: true,
                    kind: VppInterchangeKind::ImportCap,
                    target: VppInterchangeTarget::TotalInterface { p_limit_pu: -0.5 },
                    members: vec![m],
                }),
                Case::Cross | Case::CrossMember => {
                    att.cross_q_controls.push(CrossAreaQControlCase {
                        id: 2020,
                        enabled: true,
                        parent_sensor_bus: 1,
                        target_vm_pu: 1.,
                        members: if case == Case::Cross {
                            vec![m]
                        } else {
                            vec![
                                CoordMemberCase { max_pu: 0.06, ..m },
                                CoordMemberCase {
                                    bus: 2,
                                    max_pu: 0.14,
                                    ..m
                                },
                            ]
                        },
                    })
                }
                _ => {}
            }
        }
        subgrids.push(att);
    } else {
        match case {
            Case::Fold | Case::Pair | Case::Split => {
                // X_total = 0.8, V_s = V_g = 1. At Qmax = 0.75, cos(theta) = 0.4,
                // dQ/dV|P = (2 - 1/cos(theta))/X = -0.625.
                let pair = case == Case::Pair;
                for i in 2..=if pair { 3 } else { 2 } {
                    let pv = bus(&mut w, i);
                    w.entity_mut(pv).remove::<StaticNode>().insert((
                        DynamicNode,
                        PinVm { target_vm_pu: 1. },
                        LocalReactiveCtrl::bounded(
                            0.,
                            -1.,
                            if pair {
                                0.1
                            } else if case == Case::Split {
                                q
                            } else {
                                0.75
                            },
                        ),
                    ));
                    w.spawn((FromBus(1), ToBus(i), line(0.3)));
                    w.spawn((
                        TargetBus(i),
                        TargetPMW(if pair { -40. } else { -100. }),
                        TargetQMVar(0.),
                    ));
                }
            }
            Case::Boundary => {
                w.entity_mut(endpoint).remove::<StaticNode>().insert((
                    DynamicNode,
                    PinVm { target_vm_pu: 1. },
                    LocalReactiveCtrl::bounded(0., -1., 0.15),
                ));
                w.spawn((TargetBus(1), TargetPMW(-100.), TargetQMVar(0.)));
            }
            Case::Tie => {
                w.spawn((TargetBus(1), TargetPMW(-100.), TargetQMVar(0.)));
            }
            Case::Rvc | Case::CrossMember => {
                bus(&mut w, 2);
                w.spawn((FromBus(1), ToBus(2), line(0.15)));
                w.spawn((TargetBus(2), TargetPMW(-30.), TargetQMVar(-20.)));
                if case == Case::Rvc {
                    w.spawn((
                        ElementId(900),
                        CoordinatedRvcCase {
                            sensor_bus: 1,
                            target_vm_pu: 1.,
                            enforce_limits: true,
                            members: vec![CoordMemberCase {
                                bus: 2,
                                weight: 1.,
                                base_pu: 0.,
                                min_pu: -1.,
                                max_pu: 0.2,
                            }],
                        },
                    ));
                }
            }
            Case::Cross => {
                w.spawn((TargetBus(1), TargetPMW(-30.), TargetQMVar(-20.)));
            }
        }
    }
    CompositeCase {
        id: d,
        case_world: w,
        subgrids,
    }
}
fn run(depth: u64, case: Case, policy: SubstructurePolicy) -> (CpfStudyReport, EventReport) {
    run_mode(depth, case, policy, EventMode::ExactEvents)
}
fn run_mode(
    depth: u64,
    case: Case,
    policy: SubstructurePolicy,
    mode: EventMode,
) -> (CpfStudyReport, EventReport) {
    let (b, _) =
        KronHostBuilder::<DefaultSolver>::from_composite_case(&mut network(0, depth, case), policy)
            .unwrap();
    let mut k = KronCpfKernel::new(
        b.add_plugin(CpfBorderPlugin).build(),
        0,
        HostSolveOptions::default(),
    );
    let (r, l) = k
        .run_nonsmooth_with_mode(
            &CpfRunOptions {
                track_spectral: mode == EventMode::ExactEvents,
                base_lambda: 0.25,
                cpf: CpfOptions {
                    step0: 0.08,
                    step_max: 0.08,
                    max_points: if case == Case::Fold { 60 } else { 16 },
                    tol: 1e-12,
                    step_min: 1e-6,
                    ..Default::default()
                },
                ..Default::default()
            },
            mode,
        )
        .unwrap();
    fn builds(h: &KronHost<DefaultSolver>, out: &mut Vec<usize>) {
        out.push(
            h.world()
                .resource::<MatrixWorkspace<DefaultSolver>>()
                .symbolic_builds,
        );
        cpf_adapter::for_each_comp::<SubdomainHost<DefaultSolver>>(h.world(), |s| {
            builds(&s.child, out)
        });
    }
    let mut counts = vec![];
    builds(k.host(), &mut counts);
    println!(
        "{case:?} D={depth} {policy:?} sym={counts:?} last={} fail={:?} boundary={:?} events={:?}",
        r.points.last().unwrap().lambda,
        l.failure,
        l.boundary,
        l.events
            .iter()
            .map(|e| (e.lambda, e.kind, e.direction.as_ref().map(|d| d.ratio)))
            .collect::<Vec<_>>()
    );
    assert_eq!(
        counts,
        vec![
            1;
            if policy == SubstructurePolicy::DualKron {
                depth as usize + 1
            } else {
                1
            }
        ]
    );
    assert!(l.failure.is_none() && l.boundary.is_none());
    (r, l)
}

fn compare(depth: u64, case: Case) {
    let (r, l) = run(depth, case, SubstructurePolicy::DualKron);
    let (f, k) = run(depth, case, SubstructurePolicy::FlattenAll);
    assert!(!l.events.is_empty());
    assert_eq!(l.events.len(), k.events.len());
    for (a, b) in l.events.iter().zip(&k.events) {
        assert_eq!(a.kind, b.kind);
        assert!((a.lambda - b.lambda).abs() < 1e-10);
        assert_eq!(a.constraints.len(), b.constraints.len());
        for (local, flat) in a.constraints.iter().zip(&b.constraints) {
            if !matches!(case, Case::Cross | Case::CrossMember) {
                assert_eq!(
                    (local.bus, local.id.channel, local.id.upper, local.release),
                    (flat.bus, flat.id.channel, flat.id.upper, flat.release)
                );
            }
        }
    }
    let (a, b) = (&l.events[0], &k.events[0]);
    assert_eq!(a.kind, b.kind);
    let (x, y) = (a.direction.as_ref().unwrap(), b.direction.as_ref().unwrap());
    let (i, j) = (a.accepted_index.unwrap(), b.accepted_index.unwrap());
    let dl = (a.lambda - b.lambda).abs();
    let dm = (x.ratio - y.ratio).abs();
    let mat = (&x.matrix - &y.matrix).abs().column_sum().max();
    let delta = (&x.delta - &y.delta).amax();
    let u = a.outgoing.as_ref().unwrap();
    let v = b.outgoing.as_ref().unwrap();
    assert_eq!(u.va.len(), v.va.len());
    assert_eq!(u.vm.len(), v.vm.len());
    assert_eq!(u.aux.len(), v.aux.len());
    assert_eq!(u.vm.len(), r.points[i].voltage.len());
    let dt =
        u.va.iter()
            .chain(&u.vm)
            .chain(&u.aux)
            .zip(v.va.iter().chain(&v.vm).chain(&v.aux))
            .map(|(a, b)| (a - b).abs())
            .fold((u.lambda - v.lambda).abs(), f64::max);
    let dv = (&r.points[i].voltage - &f.points[j].voltage)
        .iter()
        .map(|x| x.norm())
        .fold(0., f64::max);
    println!(
        "{case:?} D={depth} lambda={} mu={} dl={dl:e} dm={dm:e} M={mat:e} delta={delta:e} dt={dt:e} dv={dv:e} KKT={:e}",
        a.lambda, x.ratio, l.audits[i].kkt
    );
    assert!(dl < 1e-10 && dm < 1e-9 && mat < 1e-10 && delta < 1e-10);
    assert!(dt < 1e-9 && dv < 1e-9);
    assert!(l.audits[i].free && l.audits[i].kkt < 1e-9);
    assert!((&x.eta - &y.eta).amax() < 1e-10 && (&x.w - &y.w).amax() < 1e-10);
    assert!(k.audits[j].free && k.audits[j].kkt < 1e-9);
    assert_eq!(x.eta.map(|x| x > 0.), y.eta.map(|x| x > 0.));
    match case {
        Case::Fold => {
            assert_eq!(a.constraints[0].id.path, (1..=depth).collect::<Vec<_>>());
            assert_eq!(a.constraints[0].id.channel, "PV");
            assert_eq!(a.kind, EventKind::LimitInducedFold);
            assert!((x.ratio + 0.625).abs() < 1e-9);
            assert!(r.points[i].lambda < a.lambda && r.points[i].t_lambda < 0.);
        }
        Case::Boundary => assert_eq!(a.kind, EventKind::RegularSwitch),
        Case::Split | Case::Pair => {
            assert_eq!(x.eta.len(), 2);
            assert!(x.matrix[(0, 1)] != 0. && x.eta.min() > 0.);
        }
        Case::Tie => {
            assert!(a.constraints[0].release && (a.lambda - 0.5).abs() < 1e-10);
            assert_eq!(a.constraints[0].id.path, vec![1, 2]);
            assert_eq!(a.constraints[0].id.channel, "TieActiveInterchange");
            let cap = &l.events[1];
            assert!(!cap.constraints[0].release && (cap.lambda - 0.7).abs() < 1e-10);
            assert!(cap.accepted_index.is_some());
        }
        Case::Rvc | Case::Cross => assert_eq!(a.kind, EventKind::RegularSwitch),
        Case::CrossMember => {
            assert_eq!(l.events.len(), 2);
            assert_eq!(a.constraints[0].id.member, 1);
            assert_eq!(l.events[1].constraints[0].id.member, 0);
        }
    }
}
#[test]
fn deep_lib() {
    for d in [2, 3] {
        compare(d, Case::Fold)
    }
}
#[test]
fn simultaneous() {
    compare(3, Case::Pair)
}
#[test]
fn interchange() {
    compare(2, Case::Tie)
}
#[test]
fn cross_area() {
    compare(2, Case::Cross)
}

#[test]
fn boundary_pv() {
    compare(1, Case::Boundary)
}
#[test]
fn parent_and_child() {
    compare(2, Case::Split)
}

#[test]
fn deep_rvc() {
    compare(2, Case::Rvc)
}
#[test]
fn cross_member() {
    compare(2, Case::CrossMember)
}

#[test]
fn frozen_and_rollback() {
    let (b, _) = KronHostBuilder::<DefaultSolver>::from_composite_case(
        &mut network(0, 2, Case::Fold),
        SubstructurePolicy::DualKron,
    )
    .unwrap();
    let mut k = KronCpfKernel::new(
        b.add_plugin(CpfBorderPlugin).build(),
        0,
        HostSolveOptions::default(),
    );
    recursive::begin(k.host_mut());
    let (mut f, mut r) = (0, 0);
    k.solve_base_point(0.25, 1e-12, 50, &mut f, &mut r).unwrap();
    let t = k
        .compute_tangent(None, false, &mut f, &mut r)
        .unwrap()
        .tangent;
    let base = k.coords();
    let before = k.table().events[0].clone();
    fn leaf(h: &mut KronHost<DefaultSolver>, d: usize) {
        if d > 0 {
            let w = h.world_mut();
            let mut sub = w
                .query::<&mut SubdomainHost<DefaultSolver>>()
                .single_mut(w)
                .unwrap();
            let s = sub
                .child
                .world()
                .resource::<subdomain::SubdomainCondenseScratch>();
            assert_eq!(s.sol_x.n_cols(), 2 + 2 * s.n_ties + s.n_scalars);
            leaf(&mut sub.child, d - 1);
        } else {
            let p = h.grid().orig_to_host_perm[1];
            let a = h.state().v_a[p];
            h.world_mut()
                .resource_mut::<HostState>()
                .set_bus_polar(p, 1.01, a);
        }
    }
    k.save_checkpoint();
    k.set_purpose(EvaluationPurpose::EventScreen);
    leaf(k.host_mut(), 2);
    k.host_mut().prepare_iteration(1);
    k.host_mut().run_pre();
    assert!((k.table().kkt - 0.01).abs() < 1e-12);
    k.rollback_checkpoint();
    k.set_purpose(EvaluationPurpose::EventScreen);
    k.apply_prediction(&t, 0.1);
    k.host_mut().prepare_iteration(1);
    k.host_mut().run_pre();
    assert_ne!(k.table().events[0].value, before.value);

    k.rollback_checkpoint();
    assert_eq!(k.coords().vm, base.vm);
    assert_eq!(k.coords().va, base.va);
    fn check(h: &KronHost<DefaultSolver>, e: &ConstraintEvent) {
        let t = h.world().resource::<EventTable>();
        assert_eq!(t.get(&e.id).unwrap().value, e.value);
        assert!(t.selected.is_empty() && t.eta.is_empty());
        cpf_adapter::for_each_comp::<SubdomainHost<DefaultSolver>>(h.world(), |s| {
            check(&s.child, e)
        });
    }
    check(k.host(), &before);
    recursive::end(k.host_mut());
    k.host_mut().freeze_subdomain_schur(1).unwrap();
    let (r, l) = k
        .run_nonsmooth_with_mode(
            &CpfRunOptions {
                track_spectral: true,
                base_lambda: 0.25,
                cpf: CpfOptions {
                    max_points: 8,
                    ..Default::default()
                },
                ..Default::default()
            },
            EventMode::ExactEvents,
        )
        .unwrap();
    assert_eq!(r.points.len(), 8);
    assert_eq!(r.points[0].voltage.len(), 2);
    assert!(l.events.is_empty() && l.failure.is_none());
}

#[test]
fn deep_slack_exhaustion() {
    for policy in [SubstructurePolicy::DualKron, SubstructurePolicy::FlattenAll] {
        let mut tree = network(0, 2, Case::Boundary);
        let w = &mut tree.case_world;
        let slack = w.query_filtered::<Entity, With<PinVa>>().single(w).unwrap();
        w.entity_mut(slack)
            .remove::<(PinVa, LocalActiveSlack, PinVm, LocalReactiveCtrl)>();
        w.spawn((TargetBus(0), TargetPMW(-50.), TargetQMVar(0.)));
        let w = &mut tree.subgrids[0].subgrid.subgrids[0].subgrid.case_world;
        let slack = w.query_filtered::<Entity, With<PinVm>>().single(w).unwrap();
        w.entity_mut(slack).insert((
            PinVa { target_va_rad: 0. },
            LocalActiveSlack::bounded(0., -1., 0.75),
            LocalReactiveCtrl::unlimited(),
        ));
        let (b, _) =
            KronHostBuilder::<DefaultSolver>::from_composite_case(&mut tree, policy).unwrap();
        let mut k = KronCpfKernel::new(
            b.add_plugin(CpfBorderPlugin).build(),
            0,
            HostSolveOptions::default(),
        );
        let (_, l) = k
            .run_nonsmooth_with_mode(
                &CpfRunOptions {
                    track_spectral: true,
                    base_lambda: 0.25,
                    ..Default::default()
                },
                EventMode::ExactEvents,
            )
            .unwrap();
        assert_eq!(l.boundary, Some(EventKind::ActivePowerExhausted), "{l:?}");
        let e = l.events.last().unwrap();
        assert!((e.lambda - 0.5).abs() < 1e-10);
        if policy == SubstructurePolicy::DualKron {
            assert_eq!(e.constraints[0].id.path, vec![1, 2])
        }
    }
}

#[test]
fn sibling_paths() {
    let mut tree = network(0, 2, Case::Boundary);
    let mut sibling = network(0, 2, Case::Boundary).subgrids.remove(0);
    sibling.subgrid.id = 3;
    sibling.tie_branches[0].id = 300;
    tree.subgrids.push(sibling);
    let (b, _) = KronHostBuilder::<DefaultSolver>::from_composite_case(
        &mut tree,
        SubstructurePolicy::DualKron,
    )
    .unwrap();
    let mut k = KronCpfKernel::new(
        b.add_plugin(CpfBorderPlugin).build(),
        0,
        HostSolveOptions::default(),
    );
    let (_, l) = k
        .run_nonsmooth_with_mode(
            &CpfRunOptions {
                track_spectral: true,
                base_lambda: 0.25,
                cpf: CpfOptions {
                    max_points: 8,
                    step0: 0.1,
                    step_max: 0.1,
                    ..Default::default()
                },
                ..Default::default()
            },
            EventMode::ExactEvents,
        )
        .unwrap();
    let e = &l.events[0];
    assert_eq!(e.constraints.len(), 2);
    let (a, b) = (&e.constraints[0].id, &e.constraints[1].id);
    assert_eq!(a.entity, b.entity);
    assert_eq!(a.path, vec![1, 2]);
    assert_eq!(b.path, vec![3, 2]);
    assert_ne!(a, b);
    assert!(e.accepted_index.is_some() && e.direction.as_ref().unwrap().eta.min() > 0.);
}

#[test]
fn fast_deep_lib() {
    for depth in [2, 3] {
        for policy in [SubstructurePolicy::DualKron, SubstructurePolicy::FlattenAll] {
            let (r, l) = run_mode(depth, Case::Fold, policy, EventMode::FastBounce);
            super::tests::assert_no_spectra(&r, &l);
            let e = &l.events[0];
            assert_eq!(e.kind, EventKind::LimitInducedFold);
            assert!((e.direction.as_ref().unwrap().ratio + 0.625).abs() < 1e-9);
            let i = e.accepted_index.unwrap();
            assert!(
                r.points[i].lambda < e.lambda
                    && r.points[i].t_lambda < 0.
                    && l.audits[i].kkt < 1e-12
            );
        }
    }
}
