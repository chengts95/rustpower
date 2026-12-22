use super::*;
use crate::{
    basic::{ecs::plugin::default_app, solver::DefaultSolver},
    io::pandapower::load_csv_zip,
    prelude::PPNetwork,
};
fn trace(
    case: &str,
    base: f64,
    lower: usize,
    qlim: bool,
    rvc: bool,
) -> (CpfStudyReport, EventReport) {
    let net = load_csv_zip(&format!("{}/{}", env!("CARGO_MANIFEST_DIR"), case)).unwrap();
    let mut app = default_app();
    app.world_mut().insert_resource(PPNetwork(net));
    app.update();
    use crate::qlim::{RemoteVoltageGroup, RemoteVoltageMember};
    let groups = if rvc {
        vec![RemoteVoltageGroup {
            target_bus_index: 70,
            v_set_pu: 0.98,
            members: vec![
                RemoteVoltageMember {
                    bus_index: 69,
                    alpha: 0.6,
                    q0_pu: Some(0.),
                    q_min_pu: -3.,
                    q_max_pu: 0.32,
                },
                RemoteVoltageMember {
                    bus_index: 71,
                    alpha: 0.4,
                    q0_pu: Some(0.),
                    q_min_pu: -0.5,
                    q_max_pu: 0.9,
                },
            ],
        }]
    } else {
        vec![]
    };
    let bundle =
        ExtractedGridBundle::from_world(app.world_mut(), Some(&groups), None, true).unwrap();
    let host = bundle
        .into_builder::<DefaultSolver>(QlimControlConfig {
            enable_local_qlim: qlim,
            ..Default::default()
        })
        .add_plugin(CpfBorderPlugin)
        .build();
    let mut k = KronCpfKernel::new(host, groups.len(), HostSolveOptions::default());
    let (rep, log) = k
        .run_nonsmooth(&CpfRunOptions {
            cpf: CpfOptions {
                step0: 0.15,
                step_max: 0.4,
                step_min: 1e-6,
                max_points: 500,
                ..Default::default()
            },
            base_lambda: base,
            trace_lower_branch_points: lower,
            track_spectral: false,
        })
        .unwrap();
    for r in &log.events {
        if r.kind == EventKind::RegularSwitch
            && !r.constraints.iter().any(|e| e.id.channel.contains("Rvc"))
        {
            continue;
        }
        println!(
            "{} {:?} {:?} mu={:?} {:?}",
            r.lambda,
            r.kind,
            r.constraints
                .iter()
                .map(|e| (e.id.channel, e.bus, e.release, e.id.upper, e.value))
                .collect::<Vec<_>>(),
            r.direction.as_ref().map(|d| d.ratio),
            r.spectral
        );
    }
    println!(
        "{} {:?} last={} pts={} kkt={} sym={} fail={:?}",
        case,
        rep.bifurcation,
        rep.points.last().unwrap().lambda,
        rep.points.len(),
        log.audits.iter().map(|a| a.kkt).fold(0., f64::max),
        log.symbolic_builds,
        log.failure
    );
    assert!(rep.passed_nose());
    assert!(log.failure.is_none() && log.boundary.is_none());
    assert!(rep.points.iter().all(|p| p.lambda > 0.));
    assert_eq!(log.audits.len(), rep.points.len());
    assert_eq!(log.symbolic_builds, 1);
    assert!(
        log.audits
            .iter()
            .all(|a| a.kkt < 1e-8 && a.residual < 1e-8 && a.arc < 1e-8)
    );
    assert!(log.audits[1..].iter().all(|a| a.free));
    (rep, log)
}
const IEEE118: &str = "cases/IEEE118/data.zip";
#[test]
fn ieee118() {
    let (r, l) = trace(IEEE118, 1., 40, true, false);
    let f = l
        .events
        .iter()
        .find(|e| e.kind == EventKind::LimitInducedFold)
        .unwrap();
    assert!((f.lambda - 2.07814).abs() < 1e-5);
    assert_eq!(f.constraints.len(), 1);
    assert_eq!(f.constraints[0].bus, 9);
    assert!(f.constraints[0].value.abs() < 1e-9);
    assert!(f.direction.as_ref().unwrap().ratio < 0.);
    let i = f.accepted_index.unwrap();
    assert!(r.points[i].lambda < f.lambda && r.points[i].t_lambda < 0.);
    println!("first lower audit {:?}", l.audits[i]);
    assert!(l.audits[i].free && l.audits[i].kkt < 1e-8);
    let lower = || {
        l.events
            .iter()
            .filter(|e| e.accepted_index.is_some_and(|j| j > i))
            .flat_map(|e| &e.constraints)
    };
    println!(
        "lower QMax releases={} QMin entries={}",
        lower().filter(|c| c.release && c.id.upper).count(),
        lower().filter(|c| !c.release && !c.id.upper).count()
    );
    assert!(lower().any(|c| c.release && c.id.upper));
    assert!(lower().any(|c| !c.release && !c.id.upper));
}
#[test]
fn ieee118_unbounded() {
    let (r, l) = trace(IEEE118, 1., 2, false, false);
    assert_eq!(r.bifurcation, BifurcationType::SaddleNode);
    assert!((l.events[0].lambda - 3.18756).abs() < 1e-4);
}
#[test]
fn ieee118_remote() {
    let (r, l) = trace(IEEE118, 1., 30, true, true);
    let i = r.points.iter().position(|p| p.t_lambda < 0.).unwrap();
    let switches: Vec<_> = l
        .events
        .iter()
        .filter(|e| {
            e.constraints
                .iter()
                .any(|c| c.id.channel == "RemoteRvc" && c.id.member == 0)
        })
        .collect();
    assert_eq!(switches.len(), 2);
    assert!(switches[0].accepted_index.unwrap() < i && switches[1].accepted_index.unwrap() > i);
    assert!(switches[1].constraints[0].release && switches[1].lambda > 0.);
    assert!(r.points[..i].iter().any(|p| p.rvc_status_code[0] == 2));
    assert!(r.points[i..].iter().any(|p| p.rvc_status_code[0] == 0));
}
// pandapower 3.4.0 case300.json, 100 MVA, index-sorted CSV tables.
// Ratio taps correspond to tap_phase_shifter=false. All loads are constant PQ.
#[test]
fn ieee300() {
    let (r, l) = trace(
        "src/kron_ecs/nonsmooth_cpf/case300.zip",
        0.7,
        10,
        true,
        false,
    );
    assert_eq!(r.bifurcation, BifurcationType::SaddleNode);
    let snb = l
        .events
        .iter()
        .find(|e| e.kind == EventKind::SaddleNode)
        .unwrap();
    assert!((snb.lambda - 0.98139).abs() < 1e-5);
    assert!(snb.spectral.sigma_min_augmented.unwrap() < 1e-7);
    assert!(snb.spectral.sigma_min_s.unwrap() < 1e-7);
    assert!(snb.spectral.sigma_min_j0.unwrap() > 1e-3);
}
use crate::prelude::ecs::elements::*;
use bevy_ecs::prelude::*;
use std::marker::PhantomData;

fn triangle(distributed: bool, limit: f64, qmax: f64) -> (CpfStudyReport, EventReport) {
    triangle_backend(distributed, limit, qmax, false)
}
pub(super) fn triangle_backend(
    distributed: bool,
    limit: f64,
    qmax: f64,
    native: bool,
) -> (CpfStudyReport, EventReport) {
    let mut w = World::new();
    w.insert_resource(PFCommonData {
        wbase: 100. * std::f64::consts::PI,
        f_hz: 50.,
        sbase: 100.,
    });
    for i in 0..3 {
        let mut bus = w.spawn((
            bevy_ecs::name::Name::new(format!("Bus{i}")),
            BusID(i),
            VmLimit::<PerUnit>::new(0.8, 1.2),
            VNominal(Pair(220., PhantomData::<KV>)),
            Zone("Z1".into()),
            DynamicNode,
            PinVm { target_vm_pu: 1. },
        ));
        if i == 0 {
            bus.insert(LocalReactiveCtrl::unlimited());
            if !distributed {
                bus.insert((
                    PinVa { target_va_rad: 0. },
                    LocalActiveSlack::bounded(0., -10., limit),
                ));
            }
        } else {
            bus.insert(LocalReactiveCtrl::bounded(0., -1., qmax));
            w.spawn((TargetBus(i), TargetPMW(-50.), TargetQMVar(-10.)));
        }
        w.spawn((
            FromBus(i),
            ToBus((i + 1) % 3),
            PiBranch::symmetric(0., 0.1, 0., 0., 0., 0., 1., 0., 1., 300.),
        ));
    }
    if distributed {
        w.spawn((
            ElementId(101),
            DistributedSlackCase {
                sensor_bus: 0,
                target_va_rad: 0.,
                enforce_limits: true,
                members: vec![
                    CoordMemberCase {
                        bus: 0,
                        weight: 0.5,
                        base_pu: 0.,
                        min_pu: -5.,
                        max_pu: limit - 0.25,
                    },
                    CoordMemberCase {
                        bus: 1,
                        weight: 0.5,
                        base_pu: 0.,
                        min_pu: -5.,
                        max_pu: 0.25,
                    },
                ],
            },
        ));
    }
    let host = KronHostBuilder::<DefaultSolver>::from_v2_case(&mut w, SubstructurePolicy::DualKron)
        .unwrap();
    let host = super::backend_and_devices_tests::build(host, native);
    let mut k = KronCpfKernel::new(host, 0, HostSolveOptions::default());
    let (r, l) = k
        .run_nonsmooth(&CpfRunOptions {
            base_lambda: 0.4,
            cpf: CpfOptions {
                max_points: 12,
                step0: 0.2,
                step_max: 0.25,
                ..Default::default()
            },
            ..Default::default()
        })
        .unwrap();
    println!(
        "triangle distributed={distributed} last={} events={:?} failure={:?}",
        r.points.last().unwrap().lambda,
        l.events
            .iter()
            .map(|e| (e.kind, e.lambda, e.constraints.len()))
            .collect::<Vec<_>>(),
        l.failure
    );
    (r, l)
}
#[test]
fn simultaneous() {
    let (_, log) = triangle(false, 10., 0.2);
    let e = &log.events[0];
    assert_eq!(e.constraints.len(), 2);
    assert_eq!(e.kind, EventKind::RegularSwitch);
    let d = e.direction.as_ref().unwrap();
    verify_supports(d);
    assert!(d.eta.min() > 0.);
    assert!((d.loading_rate - d.ratio).abs() < 1e-10);
}
#[test]
fn exhaustion() {
    for ds in [true, false] {
        let (_, log) = triangle(ds, 1.2, 0.145);
        let e = log.events.last().unwrap();
        assert_eq!(e.kind, EventKind::ActivePowerExhausted);
        let gap = e.inactive_margin.unwrap();
        println!("unrelated Q margin={gap}");
        assert!(gap > 0. && gap < 0.02);
        assert!(
            log.events
                .iter()
                .all(|x| x.kind != EventKind::LimitInducedFold)
        );
        assert_eq!(e.constraints.len(), 1);
        assert!(e.constraints[0].exhausted);
        assert_eq!(log.failure, Some(CorrectorFailure::ActivePowerExhausted));
        assert_eq!(log.boundary, Some(EventKind::ActivePowerExhausted));
        assert!((e.lambda - 1.2).abs() < 1e-9);
        assert!(e.constraints[0].value.abs() < 1e-9);
    }
}
#[test]
fn three_constraints() {
    let m = DMatrix::from_row_slice(3, 3, &[-1., -2., 0., -2., -1., 0., -1., -1., 1.]);
    let d = DVector::from_vec(vec![1., 1., 1.]);
    let sol = solve_direction(&m, &d, 1e-10).unwrap();
    verify_supports(&sol);
    // Rows one and two are oriented as clamp and release respectively.
    // The third actuator stays on its incident face (strictly positive slack).
    assert!((&sol.eta - DVector::from_vec(vec![1., 1., 0.])).amax() < 1e-10);
    assert!((sol.w[2] - 1.).abs() < 1e-10);
    assert!((sol.loading_rate + 3.).abs() < 1e-10);
    println!("three {sol:?}");
    assert!(sol.ratio < 0.);
    assert!(sol.eta[0] > 0. && sol.eta[1] > 0. && sol.eta[2] == 0.);
}

// Independent oracle. Solve for all eta and the loading rate together,
// without forming the chart-transformed matrix or taking determinants.
fn verify_supports(d: &Direction) {
    let n = d.eta.len();
    let mut count = 0;
    for mask in 0..1usize << n {
        let mut a = DMatrix::<f64>::identity(n + 1, n + 1);
        let mut rhs = DVector::zeros(n + 1);
        rhs[n] = 1.;
        for i in 0..n {
            for j in 0..n {
                if mask & (1 << i) != 0 {
                    a[(i, j)] = d.matrix[(i, j)]
                }
                a[(n, j)] -= d.chart[i] * (d.matrix[(i, j)] - f64::from(i == j));
            }
            if mask & (1 << i) != 0 {
                a[(i, n)] = -d.delta[i]
            }
        }
        let Some(sol) = a.full_piv_lu().solve(&rhs) else {
            continue;
        };
        let eta = sol.rows(0, n);
        let w = &d.matrix * eta - &d.delta * sol[n];
        if eta.min() < -1e-10 || w.min() < -1e-10 || eta.dot(&w).abs() > 1e-10 {
            continue;
        }
        count += 1;
        assert!((eta - &d.eta).amax() < 1e-10);
        assert!((w - &d.w).amax() < 1e-10);
        assert!((sol[n] - d.ratio).abs() < 1e-10);
    }
    assert_eq!(count, 1);
}
#[test]
fn exceptional_directions() {
    let a = DMatrix::from_row_slice(2, 2, &[0.5, 1.2, 1.2, 0.5]);
    let d = DVector::from_element(2, 1.);
    assert_eq!(
        solve_direction(&a, &d, 1e-10).unwrap_err(),
        EventKind::AmbiguousDirection
    );
    assert_eq!(
        solve_direction(&DMatrix::zeros(2, 2), &d, 1e-10).unwrap_err(),
        EventKind::DegenerateEvent
    );
    for n in 2..=8 {
        let a = DMatrix::from_diagonal(&DVector::from_fn(n, |i, _| 1. + i as f64 / n as f64));
        let d = DVector::from_fn(n, |i, _| (i + 1) as f64);
        verify_supports(&solve_direction(&a, &d, 1e-10).unwrap());
    }
}
