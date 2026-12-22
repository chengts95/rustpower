use super::recursive_tests::{Case, network};
use super::*;
use crate::{
    basic::{ecs::plugin::default_app, solver::DefaultSolver},
    io::pandapower::load_csv_zip,
    prelude::PPNetwork,
};
use bevy_ecs::prelude::*;

pub(super) fn build(b: KronHostBuilder<DefaultSolver>, native: bool) -> KronHost<DefaultSolver> {
    let mut b = b.add_plugin(CpfBorderPlugin);
    if native {
        b = b.add_plugin(GlobalAugmentedMatrixPlugin::<DefaultSolver>::default());
        b.world_mut()
            .resource_mut::<Schedules>()
            .get_mut(SolverPre)
            .unwrap()
            .add_systems(
                (|b: Res<BorderTable>, reg: Res<CustomBorderRegistry>| {
                    assert!(b.is_empty() && reg.entries.is_empty());
                })
                .after(PreSet::EmitOuterBorders),
            );
    }
    b.build()
}
fn trace(host: KronHost<DefaultSolver>, base: f64, points: usize) -> (CpfStudyReport, EventReport) {
    let mut k = KronCpfKernel::new(host, 0, HostSolveOptions::default());
    let (r, l) = k
        .run_nonsmooth_with_mode(
            &CpfRunOptions {
                track_spectral: true,
                base_lambda: base,
                cpf: CpfOptions {
                    step0: 0.08,
                    step_max: 0.16,
                    step_min: 1e-6,
                    max_points: points,
                    tol: 1e-11,
                    ..Default::default()
                },
                trace_lower_branch_points: 2,
                ..Default::default()
            },
            EventMode::ExactEvents,
        )
        .unwrap();
    println!(
        "last={} failure={:?} boundary={:?} {:?}",
        r.points.last().unwrap().lambda,
        l.failure,
        l.boundary,
        l.events
            .iter()
            .map(|e| (
                e.kind,
                e.lambda,
                e.constraints
                    .iter()
                    .map(|c| (c.bus, c.id.channel, c.value))
                    .collect::<Vec<_>>(),
                e.direction.as_ref().map(|d| d.ratio)
            ))
            .collect::<Vec<_>>()
    );
    assert_eq!(l.symbolic_builds, 1);
    assert!(l.failure.is_none() && l.boundary.is_none());
    assert!(
        l.audits[1..]
            .iter()
            .all(|a| a.free && a.kkt < 1e-10 && a.arc < 1e-10)
    );
    (r, l)
}
#[test]
fn native_flattened() {
    for case in [Case::Fold, Case::Pair, Case::Rvc, Case::Tie] {
        let run = |native| {
            let (b, _) = KronHostBuilder::<DefaultSolver>::from_composite_case(
                &mut network(0, 2, case),
                SubstructurePolicy::FlattenAll,
            )
            .unwrap();
            trace(
                build(b, native),
                0.25,
                if case == Case::Fold { 40 } else { 13 },
            )
        };
        let (r, l) = run(false);
        let (f, k) = run(true);
        assert_eq!(l.events.len(), k.events.len());
        let (a, b) = (&l.events[0], &k.events[0]);
        assert_eq!(a.kind, b.kind);
        let (x, y) = (a.direction.as_ref().unwrap(), b.direction.as_ref().unwrap());
        let (i, j) = (a.accepted_index.unwrap(), b.accepted_index.unwrap());
        let dl = (a.lambda - b.lambda).abs();
        let dm = (x.ratio - y.ratio).abs();
        let mat = (&x.matrix - &y.matrix).abs().column_sum().max();
        let dv = (&r.points[i].voltage - &f.points[j].voltage)
            .iter()
            .map(|x| x.norm())
            .fold(0., f64::max);
        println!(
            "{case:?} dl={dl:e} dm={dm:e} M={mat:e} dv={dv:e} kkt={:e}",
            k.audits[j].kkt
        );
        assert!(dl < 1e-10 && dm < 1e-9 && mat < 1e-10 && dv < 1e-9);
        if case == Case::Fold {
            assert_eq!(b.kind, EventKind::LimitInducedFold);
            assert!(f.points[j].lambda < b.lambda);
        }
        if case == Case::Pair {
            assert_eq!(x.eta.len(), 2);
        }
    }
}
#[test]
fn native_exhaustion() {
    for native in [false, true] {
        let (_, l) =
            super::tests::triangle_backend(true, 1.2, 0.145, native, EventMode::ExactEvents);
        assert_eq!(l.symbolic_builds, 1);
        assert_eq!(l.boundary, Some(EventKind::ActivePowerExhausted));
        let e = l.events.last().unwrap();
        assert!((e.lambda - 1.2).abs() < 1e-10 && e.inactive_margin.unwrap() < 0.02);
        assert!(
            l.events
                .iter()
                .all(|r| r.kind != EventKind::LimitInducedFold)
        );
    }
}
#[test]
fn native_ieee118() {
    let mut app = default_app();
    app.world_mut().insert_resource(PPNetwork(
        load_csv_zip(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/cases/IEEE118/data.zip"
        ))
        .unwrap(),
    ));
    app.update();
    let (_, l) = trace(native_host(app.world_mut()), 1., 500);
    let f = l
        .events
        .iter()
        .find(|r| r.kind == EventKind::LimitInducedFold)
        .unwrap();
    println!("IEEE118 lower {:?}", l.audits[f.accepted_index.unwrap()]);
    assert_eq!(f.constraints[0].bus, 9);
    assert!((f.lambda - 2.07814).abs() < 1e-5);
    assert!((f.direction.as_ref().unwrap().ratio + 5.401).abs() < 0.001);
}

use crate::basic::ecs::elements::*;
fn feeder() -> World {
    let mut w = World::new();
    w.insert_resource(PFCommonData {
        wbase: 100. * std::f64::consts::PI,
        f_hz: 50.,
        sbase: 100.,
    });
    for i in 0..2 {
        let mut b = w.spawn((
            BusID(i),
            VNominal(Pair(110., std::marker::PhantomData::<KV>)),
            StaticNode,
        ));
        if i == 0 {
            b.insert((
                PinVa { target_va_rad: 0. },
                PinVm { target_vm_pu: 1. },
                LocalActiveSlack::unlimited(),
                LocalReactiveCtrl::unlimited(),
            ));
        }
    }
    w.spawn((
        FromBus(0),
        ToBus(1),
        PiBranch::symmetric(0., 0.2, 0., 0., 0., 0., 1., 0., 1., 100.),
    ));
    w.spawn((TargetBus(1), TargetPMW(-60.), TargetQMVar(-45.)));
    w
}
fn device(w: &mut World, native: bool, mode: VscCondenseMode) -> EventReport {
    let b = KronHostBuilder::<DefaultSolver>::from_v2_case(w, SubstructurePolicy::FlattenAll)
        .unwrap()
        .insert_resource(mode);
    let mut k = KronCpfKernel::new(build(b, native), 0, HostSolveOptions::default());
    let (r, l) = k
        .run_nonsmooth_with_mode(
            &CpfRunOptions {
                track_spectral: true,
                base_lambda: 0.05,
                cpf: CpfOptions {
                    step0: 0.06,
                    step_max: 0.08,
                    step_min: 1e-7,
                    max_points: 17,
                    tol: 1e-12,
                    ..Default::default()
                },
                ..Default::default()
            },
            EventMode::ExactEvents,
        )
        .unwrap();
    println!(
        "{mode:?} ng={native} points={} last={} failure={:?} boundary={:?} kkt={:e} events={:?}",
        r.points.len(),
        r.points.last().unwrap().lambda,
        l.failure,
        l.boundary,
        l.audits.iter().map(|a| a.kkt).fold(0., f64::max),
        l.events
            .iter()
            .map(|e| (
                e.kind,
                e.lambda,
                e.constraints
                    .iter()
                    .map(|c| (c.id.channel, c.value, c.release))
                    .collect::<Vec<_>>(),
                e.direction.as_ref().map(|d| d.ratio)
            ))
            .collect::<Vec<_>>()
    );
    assert_eq!(l.symbolic_builds, 1);
    assert!(l.failure.is_none() && l.boundary.is_none());
    assert!(
        l.audits[1..]
            .iter()
            .all(|a| a.free && a.kkt < 1e-10 && a.arc < 1e-10)
    );
    let w = k.host_mut().world_mut();
    for (s, z) in w.query::<(&Storage, &StorageState)>().iter(w) {
        assert_eq!(s.init_soc, z.soc);
    }
    for e in &l.events {
        assert!(e.constraints.iter().all(|c| c.value.abs() < 1e-10));
        assert!(e.accepted_index.is_some() && e.outgoing.as_ref().unwrap().norm().is_finite());
        assert!(e.direction.as_ref().unwrap().residual < 1e-10);
    }
    l
}
fn compare_devices(a: &EventReport, b: &EventReport, channel: &str) {
    assert_eq!(a.events.len(), b.events.len());
    assert!(
        a.events
            .iter()
            .any(|e| e.constraints.iter().any(|c| c.id.channel == channel))
    );
    for (e, f) in a.events.iter().zip(&b.events) {
        let dl = (e.lambda - f.lambda).abs();
        let dm = (e.direction.as_ref().unwrap().ratio - f.direction.as_ref().unwrap().ratio).abs();
        let (x, y) = (e.outgoing.as_ref().unwrap(), f.outgoing.as_ref().unwrap());
        let dt =
            x.vm.iter()
                .chain(&x.va)
                .zip(y.vm.iter().chain(&y.va))
                .map(|(a, b)| (a - b).abs())
                .fold((x.lambda - y.lambda).abs(), f64::max);
        println!("{channel} dl={dl:e} dm={dm:e} dt={dt:e}");
        assert!(dl < 1e-10 && dm < 1e-9 && dt < 1e-9);
    }
}
#[test]
fn vsc_faces() {
    for channel in [
        "VscI",
        "VscE",
        "VscDC",
        "VscVoltVar",
        "PccVoltage",
        "corner",
    ] {
        let mut w = feeder();
        let reactive = match channel {
            "VscVoltVar" => VscReactiveControl::VoltVar {
                droop: PiecewiseDroop::ieee1547_volt_var(0.8, 0.95, 1.04, 1.2, 0.1, 0.1),
                q0_inj_pu: 0.1,
            },
            "PccVoltage" | "corner" => VscReactiveControl::PccVoltage { v_set_pu: 1. },
            _ => VscReactiveControl::ReactivePower { q_inj_pu: 0.1 },
        };
        let mut v = w.spawn((
            TargetBus(1),
            ElementId(50),
            VscConverter::new(0.01, 0.12),
            VscControl {
                active: VscActiveControl::AcPower { p_inj_pu: 0.24 },
                reactive,
            },
        ));
        let inf = f64::INFINITY;
        match channel {
            "VscDC" => {
                v.insert(VscDcEnvelope::renewable(
                    0.24 + 0.01 * (0.26_f64 / 0.94).powi(2),
                ));
            }
            "VscVoltVar" => {}
            _ => {
                let (i, e) = match channel {
                    "VscI" => (0.26 / 0.94, inf),
                    "VscE" => (inf, 0.985),
                    "corner" => (
                        0.4,
                        (1.0_f64 + 0.01 * 0.24 + 0.12 * 0.32).hypot(0.12 * 0.24 - 0.01 * 0.32),
                    ),
                    _ => (0.4, inf),
                };
                v.insert(VscValveLimits::new(i, e, VscPriority::AnglePreserving));
            }
        }
        let a = device(&mut w, false, VscCondenseMode::LocalSsn);
        let b = device(&mut w, true, VscCondenseMode::NewtonSchur);
        let c = device(&mut w, false, VscCondenseMode::NewtonSchur);
        let d = device(&mut w, true, VscCondenseMode::LocalSsn);
        let expected = if matches!(channel, "PccVoltage" | "corner") {
            "VscI"
        } else {
            channel
        };
        compare_devices(&a, &c, expected);
        compare_devices(&a, &d, expected);
        if channel == "corner" {
            let e = &a.events[0];
            assert_eq!(e.constraints.len(), 2);
            let d = e.direction.as_ref().unwrap();
            assert!(d.eta.min() >= 0. && d.w.min() >= -1e-11);
            assert!(d.eta.dot(&d.w).abs() < 1e-11 && d.matrix[(0, 1)] != 0.);
            println!("corner {d:?}");
        }
        if channel == "VscI" {
            // Angle-preserving current limitation scales both scheduled powers.
            check_feeder_tangent(&a.events[0], 0.94, |v| {
                let scale = (v / 0.94).min(1.);
                [-0.24 * scale, -0.1 * scale]
            });
        }
        compare_devices(&a, &b, expected);
    }
}
#[test]
fn storage_faces() {
    for (channel, priority) in [
        ("StorageS", InverterPriority::ActiveFirst),
        ("StorageS", InverterPriority::ReactiveFirst),
        ("StorageP", InverterPriority::ActiveFirst),
        ("StorageQ", InverterPriority::ActiveFirst),
        ("pole", InverterPriority::ActiveFirst),
    ] {
        let mut w = feeder();
        let mut s = Storage::from_physical(100., 27., 200., 0.25);
        s.priority = priority;
        s.init_soc = 0.64;
        s.volt_var = Some(PiecewiseDroop::ieee1547_volt_var(
            0.8, 0.98, 1.06, 1.2, 0.27, 0.1,
        ));
        match channel {
            "StorageP" => {
                s.volt_watt = Some(PiecewiseDroop::ieee1547_volt_watt(0.91, 1.05, 0.14));
                s.p_min_pu = 0.03;
            }
            "StorageQ" => s.q_min_pu = -0.06,
            "pole" => s.p_set_pu = 0.269999,
            _ => s.p_set_pu = 0.25,
        }
        w.spawn((TargetBus(1), ElementId(80), s));
        let a = device(&mut w, false, VscCondenseMode::LocalSsn);
        let b = device(&mut w, true, VscCondenseMode::LocalSsn);
        let target = if channel == "pole" {
            "StorageS"
        } else {
            channel
        };
        for e in &a.events {
            let v = match e.constraints[0].id.channel {
                "VoltWatt" => 0.91,
                "VoltVar" => 0.98,
                "StorageP" | "StorageQ" => 0.94,
                "StorageS" => 0.98 - (s.s_max_pu.powi(2) - s.p_set_pu.powi(2)).sqrt() / 1.5,
                _ => unreachable!(),
            };
            check_feeder_tangent(e, v, |v| {
                let z = evaluate_storage_point(&s, s.init_soc, v);
                [z.p_abs_pu, z.q_abs_pu]
            });
            if target == "StorageS" && e.constraints[0].id.channel == target {
                let z = evaluate_storage_point(&s, s.init_soc, v - 0.001);
                assert!((z.p_abs_pu.hypot(z.q_abs_pu) - s.s_max_pu).abs() < 1e-12);
                if priority == InverterPriority::ActiveFirst {
                    assert_eq!(z.p_abs_pu, s.p_set_pu);
                } else {
                    assert!((z.q_abs_pu - s.volt_var.unwrap().eval(v - 0.001).0).abs() < 1e-12);
                }
            }
        }
        compare_devices(&a, &b, target);
    }
}

// Independent AC power balances evaluated on z* + sigma t_out. The feeder
// has a unit slack and X=0.2. Halving sigma must quarter the defect.
fn check_feeder_tangent(e: &EventRecord, v: f64, load: impl Fn(f64) -> [f64; 2]) {
    let t = e.outgoing.as_ref().unwrap();
    let angle = ((-0.6 * e.lambda - load(v)[0]) * 0.2 / v).asin();
    let defect = |step: f64| {
        let u = v + step * t.vm[1];
        let a = angle + step * t.va[1];
        let l = e.lambda + step * t.lambda;
        let [p, q] = load(u);
        (5. * u * a.sin() + 0.6 * l + p)
            .abs()
            .max((5. * u * (u - a.cos()) + 0.45 * l + q).abs())
    };
    let err = defect(0.001);
    let ratio = err / defect(0.0005);
    println!(
        "{} root={:e} defect={err:e} ratio={ratio}",
        e.constraints[0].id.channel,
        defect(0.)
    );
    assert!(defect(0.) < 1e-10 && (ratio - 4.).abs() < 0.05);
}
#[test]
fn native_rejects_live() {
    let (b, _) = KronHostBuilder::<DefaultSolver>::from_composite_case(
        &mut network(0, 2, Case::Fold),
        SubstructurePolicy::DualKron,
    )
    .unwrap();
    let mut k = KronCpfKernel::new(build(b, true), 0, HostSolveOptions::default());
    let err = k.run_nonsmooth(&CpfRunOptions::default()).unwrap_err();
    assert!(err.contains("SubdomainHost"));
}

#[test]
fn native_star_members() {
    let mut w = feeder();
    let unit = |q_max_pu| StarPlantUnit {
        branch: GsuBranch::from_series_pu(0., 0.05, 0., 1., 0., 100.),
        p_spec_pu: 0.1,
        q_fixed_pu: 0.,
        alpha: 0.5,
        q0_pu: 0.,
        q_min_pu: -1.,
        q_max_pu,
    };
    w.spawn((
        TargetBus(1),
        ElementId(81),
        StarPlant {
            in_service: true,
            enforce_limits: true,
            v_set_pu: 1.,
            units: vec![unit(0.08), unit(0.28)],
        },
    ));
    let mut run = |native| {
        let b =
            KronHostBuilder::<DefaultSolver>::from_v2_case(&mut w, SubstructurePolicy::DualKron)
                .unwrap();
        trace(build(b, native), 0.05, 11).1
    };
    let a = run(false);
    let b = run(true);
    compare_devices(&a, &b, "StarPlant");
    assert_eq!(a.events.len(), 2);
}

#[test]
fn storage_singular_pole() {
    let mut w = feeder();
    let mut s = Storage::from_physical(100., 27., 200., 0.25);
    s.p_set_pu = 0.24;
    s.q_set_pu = 0.05;
    s.volt_watt = Some(PiecewiseDroop::ieee1547_volt_watt(0.91, 1.05, 0.14));
    w.spawn((TargetBus(1), ElementId(82), s));
    for native in [false, true] {
        let b =
            KronHostBuilder::<DefaultSolver>::from_v2_case(&mut w, SubstructurePolicy::FlattenAll)
                .unwrap();
        let mut k = KronCpfKernel::new(build(b, native), 0, HostSolveOptions::default());
        let (_, log) = k
            .run_nonsmooth_with_mode(
                &CpfRunOptions {
                    track_spectral: true,
                    base_lambda: 0.05,
                    ..Default::default()
                },
                EventMode::ExactEvents,
            )
            .unwrap();
        assert_eq!(log.boundary, Some(EventKind::DegenerateEvent));
        let e = log.events.last().unwrap();
        assert!(e.constraints[0].singular && e.constraints[0].value.abs() < 1e-10);
        assert!(e.direction.is_none() && e.accepted_index.is_none());
    }
}

pub(super) fn native_host(w: &mut World) -> KronHost<DefaultSolver> {
    lift_v1_world_to_v2_case(
        w,
        V1ToV2LiftOptions {
            lift_degree1_gsu_plants: false,
            ..Default::default()
        },
    )
    .unwrap();
    let b =
        KronHostBuilder::<DefaultSolver>::from_v2_case(w, SubstructurePolicy::FlattenAll).unwrap();
    build(b, true)
}

#[test]
fn fast_circles() {
    for native in [false, true] {
        for storage in [false, true] {
            let mut w = feeder();
            let imax = 0.26 / 0.94;
            if storage {
                let mut s = Storage::from_physical(100., 27., 200., 0.25);
                s.init_soc = 0.64;
                s.p_set_pu = 0.25;
                s.volt_var = Some(PiecewiseDroop::ieee1547_volt_var(
                    0.8, 0.98, 1.06, 1.2, 0.27, 0.1,
                ));
                w.spawn((TargetBus(1), ElementId(80), s));
            } else {
                w.spawn((
                    TargetBus(1),
                    ElementId(50),
                    VscConverter::new(0.01, 0.12),
                    VscControl {
                        active: VscActiveControl::AcPower { p_inj_pu: 0.24 },
                        reactive: VscReactiveControl::ReactivePower { q_inj_pu: 0.1 },
                    },
                    VscValveLimits::new(imax, f64::INFINITY, VscPriority::AnglePreserving),
                ));
            }
            let b = KronHostBuilder::<DefaultSolver>::from_v2_case(
                &mut w,
                SubstructurePolicy::FlattenAll,
            )
            .unwrap();
            let mut k = KronCpfKernel::new(build(b, native), 0, HostSolveOptions::default());
            let (r, l) = k
                .run_nonsmooth(&CpfRunOptions {
                    base_lambda: 0.05,
                    cpf: CpfOptions {
                        step0: 0.06,
                        step_max: 0.08,
                        max_points: 17,
                        tol: 1e-10,
                        ..Default::default()
                    },
                    ..Default::default()
                })
                .unwrap();
            super::tests::assert_no_spectra(&r, &l);
            assert_eq!(r.points.len(), 17);
            assert!(l.failure.is_none() && l.events.is_empty());
            assert!(l.audits.iter().all(|a| a.kkt < 1e-10));
            assert!(
                r.points[0].voltage[1].norm() > 0.98
                    && r.points.last().unwrap().voltage[1].norm() < 0.94
            );
            let w = k.host_mut().world_mut();
            if storage {
                let z = w.query::<&StorageState>().single(w).unwrap();
                assert!((z.p_abs_pu.hypot(z.q_abs_pu) - 0.27).abs() < 1e-10);
                assert_eq!(z.soc, 0.64);
            } else {
                let z = w.query::<&VscState>().single(w).unwrap();
                assert!(z.limits.current_circle && (z.i_mag_pu - imax).abs() < 1e-10);
            }
        }
    }
}
