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
    trace_mode(
        case,
        base,
        lower,
        qlim,
        rvc,
        false,
        EventMode::ExactEvents,
        true,
        None,
    )
}

fn trace_mode(
    case: &str,
    base: f64,
    lower: usize,
    qlim: bool,
    rvc: bool,
    native: bool,
    mode: EventMode,
    track_spectral: bool,
    step_max: Option<f64>,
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
    let host = if native {
        super::backend_and_devices_tests::native_host(app.world_mut())
    } else {
        let bundle =
            ExtractedGridBundle::from_world(app.world_mut(), Some(&groups), None, true).unwrap();
        bundle
            .into_builder::<DefaultSolver>(QlimControlConfig {
                enable_local_qlim: qlim,
                ..Default::default()
            })
            .add_plugin(CpfBorderPlugin)
            .build()
    };
    let mut k = KronCpfKernel::new(host, groups.len(), HostSolveOptions::default());
    // Batch switching covers more arc per sample. Keep 40 lower samples
    // in the positive-loading region for both modes in the comparison.
    let opts = CpfRunOptions {
        track_spectral,
        cpf: CpfOptions {
            step0: 0.15,
            step_max: step_max.unwrap_or(if lower >= 30 { 0.15 } else { 0.4 }),
            step_min: 1e-6,
            max_points: 500,
            ..Default::default()
        },
        base_lambda: base,
        trace_lower_branch_points: lower,
    };
    let before = spectral::DENSE_SVDS.get();
    let (rep, log) = match mode {
        EventMode::FastBounce => k.run_nonsmooth(&opts),
        EventMode::ExactEvents => k.run_nonsmooth_with_mode(&opts, mode),
    }
    .unwrap();
    if !track_spectral {
        assert_no_spectra(&rep, &log);
        assert_eq!(spectral::DENSE_SVDS.get(), before);
    } else {
        assert!(spectral::DENSE_SVDS.get() > before);
    }
    let tol = if mode == EventMode::ExactEvents {
        1e-8
    } else {
        opts.cpf.tol
    };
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
            .all(|a| a.kkt < tol && a.residual < tol && a.arc < tol)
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
    assert!(f.spectral.sigma_min_augmented.is_some());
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
    assert!(
        (1..=6).contains(&l.snb_iterations),
        "iterations {:?}",
        l.snb_iterations
    );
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
    assert!(
        (1..=6).contains(&l.snb_iterations),
        "iterations {:?}",
        l.snb_iterations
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
    triangle_backend(distributed, limit, qmax, false, EventMode::ExactEvents)
}
pub(super) fn triangle_backend(
    distributed: bool,
    limit: f64,
    qmax: f64,
    native: bool,
    mode: EventMode,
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
        .run_nonsmooth_with_mode(
            &CpfRunOptions {
                track_spectral: mode == EventMode::ExactEvents,
                base_lambda: 0.4,
                cpf: CpfOptions {
                    max_points: 12,
                    step0: 0.2,
                    step_max: 0.25,
                    ..Default::default()
                },
                ..Default::default()
            },
            mode,
        )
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

pub(super) fn assert_no_spectra(r: &CpfStudyReport, l: &EventReport) {
    assert_eq!(l.symbolic_builds, 1);
    assert!(
        r.points
            .iter()
            .all(|p| p.sigma_min_j0.is_none() && p.sigma_min_s.is_none())
    );
    for e in &l.events {
        let s = e.spectral;
        assert!(
            s.sigma_min_j0.is_none() && s.sigma_min_s.is_none() && s.sigma_min_augmented.is_none()
        );
    }
    assert_eq!(r.points.len(), l.audits.len());
    assert!(
        l.audits[1..]
            .iter()
            .all(|a| a.free && a.kkt < 1e-6 && a.arc < 1e-6)
    );
}

#[test]
fn fast_exhaustion() {
    for native in [false, true] {
        let (r, l) = triangle_backend(true, 1.2, 0.145, native, EventMode::FastBounce);
        assert_no_spectra(&r, &l);
        assert_eq!(l.boundary, Some(EventKind::ActivePowerExhausted));
        assert_eq!(l.failure, Some(CorrectorFailure::ActivePowerExhausted));
        assert!(
            !l.events
                .iter()
                .any(|e| e.kind == EventKind::LimitInducedFold)
        );
        let e = l.events.last().unwrap();
        assert!(
            (e.lambda - 1.2).abs() < 1e-10
                && e.constraints[0].exhausted
                && e.constraints[0].value.abs() < 1e-10
        );
    }
}

const IEEE300: &str = "src/kron_ecs/nonsmooth_cpf/case300.zip";
#[test]
fn ieee300_snb_on_switch_landing() {
    for native in [false, true] {
        for mode in [EventMode::FastBounce, EventMode::ExactEvents] {
            let exact = mode == EventMode::ExactEvents;
            let lower = 2;
            let (r, l) = trace_mode(
                IEEE300,
                0.7,
                lower,
                true,
                false,
                native,
                mode,
                exact,
                Some(0.30),
            );
            assert_eq!(r.bifurcation, BifurcationType::SaddleNode);
            let i = r.points.iter().position(|p| p.t_lambda <= 0.).unwrap();
            assert_eq!(r.points.len(), i + 1 + lower);
            let mut folds = l
                .events
                .iter()
                .enumerate()
                .filter(|(_, e)| e.kind == EventKind::SaddleNode);
            let (j, fold) = folds.next().unwrap();
            assert!(folds.next().is_none());
            let switch = &l.events[j - 1];
            assert_eq!(switch.kind, EventKind::RegularSwitch);
            assert_eq!(switch.constraints[0].bus, 124);
            assert_eq!(switch.accepted_index, Some(i));
            assert!(switch.outgoing.as_ref().unwrap().lambda > 0.);
            assert_eq!(fold.accepted_index, None);
            assert_eq!(r.nose.as_ref().unwrap().lambda, fold.lambda);
            assert!(fold.lambda > switch.lambda && fold.lambda >= r.points[i].lambda);
            assert_eq!(l.snb_iterations > 0, exact);
            if exact {
                assert!((fold.lambda - 0.9813928181).abs() < 1e-8);
                assert!(fold.spectral.sigma_min_augmented.unwrap() < 1e-7);
            }
        }
    }
}

#[test]
fn fast_ieee() {
    for (case, qlim, rvc, native, lower) in [
        (IEEE118, false, false, false, 2),
        (IEEE118, true, false, false, 40),
        (IEEE118, true, true, false, 30),
        (IEEE118, true, false, true, 2),
        (IEEE300, true, false, false, 10),
    ] {
        let (r, l) = trace_mode(
            case,
            if case == IEEE300 { 0.7 } else { 1. },
            lower,
            qlim,
            rvc,
            native,
            EventMode::FastBounce,
            false,
            None,
        );
        assert_eq!(l.snb_iterations, 0);
        let i = r.points.iter().position(|p| p.t_lambda < 0.).unwrap();
        assert_eq!(r.points.len() - i, lower + 1);
        let nose = r.nose.as_ref().unwrap();
        assert!(nose.voltage.iter().all(|v| v.norm().is_finite()));
        if case == IEEE118 && qlim {
            let e = l
                .events
                .iter()
                .find(|e| e.kind == EventKind::LimitInducedFold)
                .unwrap();
            assert_eq!(e.accepted_index, Some(i));
            assert!(
                e.direction.as_ref().unwrap().ratio < 0. && e.constraints[0].value.abs() < 1e-9
            );
            assert!(r.points[i].lambda < e.lambda && l.audits[i].kkt < 1e-10);
            if !rvc {
                assert_eq!(e.constraints[0].bus, 9);
                assert!((e.lambda - 2.078143166).abs() < 1e-8);
            } else {
                assert!(r.points[..i].iter().any(|p| p.rvc_status_code[0] == 2));
                assert!(r.points[i..].iter().any(|p| p.rvc_status_code[0] == 0));
            }
        } else {
            assert_eq!(r.bifurcation, BifurcationType::SaddleNode);
            assert!((nose.lambda - if qlim { 0.98139 } else { 3.18756 }).abs() < 1e-4);
            assert!(
                l.events
                    .iter()
                    .any(|e| e.kind == EventKind::SaddleNode && e.lambda == nose.lambda)
            );
        }
    }
}

#[test]
#[ignore = "release timing, run single-threaded"]
fn benchmark_modes() {
    for (name, case, qlim, native, lower) in [
        ("118", IEEE118, false, false, 2),
        ("118Q", IEEE118, true, false, 40),
        ("118NG", IEEE118, true, true, 2),
        ("300Q", IEEE300, true, false, 10),
    ] {
        for mode in [EventMode::FastBounce, EventMode::ExactEvents] {
            let run = || {
                trace_mode(
                    case,
                    if case == IEEE300 { 0.7 } else { 1. },
                    lower,
                    qlim,
                    false,
                    native,
                    mode,
                    false,
                    None,
                )
            };
            run();
            let mut runs: Vec<_> = (0..5).map(|_| run()).collect();
            runs.sort_by_key(|(r, _)| r.stats.elapsed);
            let (r, l) = &runs[2];
            let ms = r.stats.elapsed.as_secs_f64() * 1000.;
            let steps = r.points.len() - 1;
            println!(
                "M5 {name} {mode:?} {ms:.3} ms {steps} steps {:.4} ms/step {} factors {} SNB iters lambda {:.10}",
                ms / steps as f64,
                r.stats.factorizations,
                l.snb_iterations,
                r.nose.as_ref().unwrap().lambda
            );
        }
    }
}
