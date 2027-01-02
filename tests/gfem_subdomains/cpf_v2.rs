//! Verification Suite: Unified Predictor-Corrector Arclength CPF on RustPower v2 Models.
//!
//! Proves `DualKron` (On-Demand Schur) == `NativeGlobal` (`GlobalAugmentedMatrixPlugin`, zero `BorderTable`)
//! (and `== FlattenAll` Oracle for multi-level `CompositeCase` subdomains) across the nose point onto
//! the unstable lower branch, with zero manual plugin enumeration (pure ECS schedule dispatch):
//! 1. `DistributedSlack` + PQ Angle Sensor + Unit `P_max` Saturation + Simultaneous `ActivePowerExhausted` Rollback.
//! 2. Zero-Slack Multi-`GfmAngle` Droop (`LocalSsn` == `NewtonSchur` == `NativeGlobal` + per-iter empty border audit).
//! 3. 3-Level Recursive `SubdomainHost` VPP + `CrossAreaQControlCase` penetration & lower-branch 10-bus equivalence.
//! 4. Second-order $O(\sigma^2)$ predictor ratio (`~ 4.0`) & recursive 3-level active-set rejection rollback.

use std::marker::PhantomData;

use bevy_app::{App, Plugin};
use bevy_ecs::name::Name;
use bevy_ecs::prelude::*;
use num_complex::Complex64;

use rustpower::cpf::{
    CpfKernel, CpfOptions, CpfRunOptions, CpfStudyReport, CpfTermination, run_continuation_driver,
};
use rustpower::kron_ecs::*;
use rustpower::prelude::ecs::elements::*;
use rustpower::prelude::solver::DefaultSolver;
use rustpower::prelude::{PPNetwork, default_app};
use rustpower::testcases::case_ieee39::IEEE_39;

#[derive(Resource, Default, Clone, Copy, Debug)]
struct NativeGlobalAuditCounter(usize);

#[derive(Default)]
struct NativeGlobalAuditPlugin;

impl Plugin for NativeGlobalAuditPlugin {
    fn build(&self, app: &mut App) {
        app.insert_resource(NativeGlobalAuditCounter::default());
        app.add_systems(
            SolverPre,
            (|border: Res<BorderTable>,
              reg: Res<CustomBorderRegistry>,
              mut cnt: ResMut<NativeGlobalAuditCounter>| {
                assert!(border.is_empty(), "NativeGlobal BorderTable non-empty");
                assert!(
                    reg.entries.is_empty(),
                    "NativeGlobal CustomBorderRegistry non-empty"
                );
                cnt.0 += 1;
            })
            .after(PreSet::EmitOuterBorders),
        );
    }
}

const fn cm(bus: i64, weight: f64, base_pu: f64, min_pu: f64, max_pu: f64) -> CoordMemberCase {
    CoordMemberCase {
        bus,
        weight,
        base_pu,
        min_pu,
        max_pu,
    }
}

fn star_unit(
    x: f64,
    p_spec_pu: f64,
    q_fixed_pu: f64,
    alpha: f64,
    q_min_pu: f64,
    q_max_pu: f64,
) -> StarPlantUnit {
    StarPlantUnit {
        branch: GsuBranch::from_series_pu(0.002, x, 0.0, 1.0, 0.0, 100.0),
        p_spec_pu,
        q_fixed_pu,
        alpha,
        q0_pu: 0.0,
        q_min_pu,
        q_max_pu,
    }
}

fn cpf_run_opts(step0: f64, step_max: f64, tol: f64, track_spectral: bool) -> CpfRunOptions {
    CpfRunOptions {
        cpf: CpfOptions {
            step0,
            step_max,
            step_min: 1e-4,
            step_grow: 1.2,
            step_shrink: 0.5,
            max_points: 90,
            tol,
            base_max_iter: 30,
            max_corr_iter: 16,
        },
        base_lambda: 1.0,
        trace_lower_branch_points: 4,
        track_spectral,
    }
}

fn build_schur_and_global_kernels(
    w: &mut World,
    opts: HostSolveOptions,
) -> (KronCpfKernel<DefaultSolver>, KronCpfKernel<DefaultSolver>) {
    let ks = KronCpfKernel::new(
        KronHostBuilder::<DefaultSolver>::from_v2_case(w, SubstructurePolicy::DualKron)
            .unwrap()
            .add_plugin(CpfBorderPlugin)
            .build(),
        0,
        opts,
    );
    let kg = KronCpfKernel::new(
        KronHostBuilder::<DefaultSolver>::from_v2_case(w, SubstructurePolicy::DualKron)
            .unwrap()
            .add_plugin(CpfBorderPlugin)
            .add_plugin(GlobalAugmentedMatrixPlugin::<DefaultSolver>::default())
            .add_plugin(NativeGlobalAuditPlugin)
            .build(),
        0,
        opts,
    );
    (ks, kg)
}

fn eval_full_residual_inf(k: &mut KronCpfKernel<DefaultSolver>) -> f64 {
    k.host_mut().prepare_iteration(1);
    k.host_mut()
        .world_mut()
        .resource_mut::<CpfBorderState>()
        .mode = CpfPortMode::FixedLoading;
    k.host_mut().run_pre();
    assert!(k.host().state().last_error.is_none());
    k.host_mut().assemble_residual()
}

fn assert_pointwise_curve_parity(rep_a: &CpfStudyReport, rep_b: &CpfStudyReport, tol: f64) {
    assert_eq!(rep_a.termination, CpfTermination::NosePassed);
    assert_eq!(rep_b.termination, CpfTermination::NosePassed);
    assert!(
        rep_a.points.last().unwrap().t_lambda < 0.0 && rep_b.points.last().unwrap().t_lambda < 0.0
    );
    assert!((rep_a.lambda_max() - rep_b.lambda_max()).abs() < tol);
    assert_eq!(rep_a.points.len(), rep_b.points.len());
    for (pa, pb) in rep_a.points.iter().zip(&rep_b.points) {
        assert!((pa.lambda - pb.lambda).abs() < tol);
        assert!((pa.t_lambda - pb.t_lambda).abs() < tol);
        assert_eq!(
            (pa.clamped_qmax, pa.clamped_qmin),
            (pb.clamped_qmax, pb.clamped_qmin)
        );
        let dv = (&pa.voltage - &pb.voltage)
            .iter()
            .map(|c| c.norm())
            .fold(0.0_f64, f64::max);
        assert!(dv < tol, "curve voltage mismatch dV={dv:.3e}");
    }
}

fn load_ieee39_v2_case() -> (World, i64, f64, f64) {
    let net: rustpower::io::pandapower::Network = serde_json::from_str(IEEE_39).unwrap();
    let mut app = default_app();
    app.world_mut().insert_resource(PPNetwork(net));
    app.update();
    lift_v1_world_to_v2_case(app.world_mut(), V1ToV2LiftOptions::default()).unwrap();
    let mut world = std::mem::take(app.world_mut());
    let (sb, vm, va) = {
        let mut q = world.query::<(&BusID, &PinVa, Option<&PinVm>)>();
        let (bid, va, vm) = q.iter(&world).next().unwrap();
        (bid.0, vm.map_or(1.0, |v| v.target_vm_pu), va.target_va_rad)
    };
    (world, sb, vm, va)
}

fn strip_rigid_slack(world: &mut World, bus_id: i64, keep_vm: Option<f64>) {
    let ent = world
        .query::<(Entity, &BusID)>()
        .iter(world)
        .find(|(_, b)| b.0 == bus_id)
        .unwrap()
        .0;
    world
        .entity_mut(ent)
        .remove::<(
            PinVa,
            LocalActiveSlack,
            PinVm,
            LocalReactiveCtrl,
            DynamicNode,
        )>()
        .insert(StaticNode);
    if let Some(vm) = keep_vm {
        world.entity_mut(ent).remove::<StaticNode>().insert((
            DynamicNode,
            PinVm { target_vm_pu: vm },
            LocalReactiveCtrl {
                base_pu: 0.0,
                min_pu: -4.0,
                max_pu: 5.0,
                enforce_limits: true,
            },
        ));
    }
}

fn pick_pq_buses(world: &mut World, exclude: i64, count: usize) -> Vec<i64> {
    let mut ids: Vec<i64> = world
        .query_filtered::<&BusID, (Without<PinVm>, Without<PinVa>)>()
        .iter(world)
        .map(|b| b.0)
        .filter(|&id| id != exclude)
        .collect();
    ids.sort_unstable();
    ids.into_iter().take(count).collect()
}

fn new_case_world() -> World {
    let mut w = World::new();
    w.insert_resource(PFCommonData {
        wbase: 2.0 * std::f64::consts::PI * 50.0,
        f_hz: 50.0,
        sbase: 100.0,
    });
    w
}

fn add_bus(w: &mut World, id: i64, vn_kv: f64) -> Entity {
    w.spawn((
        Name::new(format!("Bus{id}")),
        BusID(id),
        VmLimit::<PerUnit>::new(0.8, 1.2),
        VNominal(Pair(vn_kv, PhantomData::<KV>)),
        Zone("Z1".into()),
        StaticNode,
    ))
    .id()
}

fn build_3level_composite_case(with_interchange: bool) -> CompositeCase {
    let mut root = new_case_world();
    for b in 0..4 {
        let ent = add_bus(&mut root, b, 220.0);
        if b == 0 || b == 3 {
            root.entity_mut(ent).remove::<StaticNode>().insert((
                DynamicNode,
                PinVm {
                    target_vm_pu: if b == 0 { 1.03 } else { 1.02 },
                },
                LocalReactiveCtrl {
                    base_pu: 0.0,
                    min_pu: -8.0,
                    max_pu: 12.0,
                    enforce_limits: true,
                },
            ));
        }
    }
    root.spawn((
        ElementId(101),
        DistributedSlackCase {
            sensor_bus: 0,
            target_va_rad: 0.0,
            enforce_limits: true,
            members: vec![cm(0, 0.65, 0.50, -5.0, 25.0), cm(3, 0.35, 0.30, -5.0, 25.0)],
        },
    ));
    root.spawn((TargetBus(1), TargetPMW(-45.0), TargetQMVar(-15.0)));
    root.spawn((TargetBus(2), TargetPMW(-50.0), TargetQMVar(-18.0)));
    for (f, t, r, x) in [
        (0, 1, 0.010, 0.075),
        (1, 2, 0.012, 0.085),
        (3, 2, 0.011, 0.080),
        (0, 3, 0.009, 0.065),
    ] {
        root.spawn((
            FromBus(f),
            ToBus(t),
            PiBranch::symmetric(r, x, 0.0, 0.01, 0.0, 0.01, 1.0, 0.0, 1.0, 300.0),
        ));
    }

    let mut region = new_case_world();
    for b in 0..3 {
        add_bus(&mut region, b, 110.0);
    }
    for (b, p, q) in [(0, -25.0, -8.0), (1, -30.0, -10.0), (2, -35.0, -12.0)] {
        region.spawn((TargetBus(b), TargetPMW(p), TargetQMVar(q)));
    }
    for (f, t, r, x) in [(0, 2, 0.012, 0.070), (1, 2, 0.014, 0.075)] {
        region.spawn((
            FromBus(f),
            ToBus(t),
            PiBranch::symmetric(r, x, 0.0, 0.005, 0.0, 0.005, 1.0, 0.0, 1.0, 200.0),
        ));
    }
    region.spawn((
        ElementId(1001),
        TargetBus(2),
        StarPlant {
            in_service: true,
            v_set_pu: 1.01,
            enforce_limits: true,
            units: vec![
                star_unit(0.05, 0.25, -0.02, 0.6, -0.5, 0.6),
                star_unit(0.06, 0.15, -0.01, 0.4, -0.4, 0.5),
            ],
        },
    ));

    let mut campus = new_case_world();
    for (b, kv) in [(0, 35.0), (1, 10.0), (2, 10.0)] {
        add_bus(&mut campus, b, kv);
    }
    campus.spawn((TargetBus(1), TargetPMW(-20.0), TargetQMVar(-7.0)));
    campus.spawn((TargetBus(2), TargetPMW(-18.0), TargetQMVar(-6.0)));
    campus.spawn((
        ElementId(2001),
        Port3Bus::new(0, 1, 2),
        Trafo3W::from_pairwise_pu(
            Complex64::new(0.006, 0.055),
            Complex64::new(0.006, 0.050),
            Complex64::new(0.008, 0.095),
            1.0,
            0.0,
            1.0,
            0.0,
            1.0,
            0.0,
            Complex64::default(),
            Complex64::default(),
            [true; 3],
            [100.0, 80.0, 80.0],
        ),
    ));
    campus.spawn((
        ElementId(2002),
        TargetBus(1),
        VscConverter::new(0.003, 0.05),
        VscControl {
            active: VscActiveControl::GfmAngle {
                p_ref_pu: 0.12,
                k_droop_rad_per_pu: 0.35,
                delta_ref_rad: 0.0,
            },
            reactive: VscReactiveControl::InternalEmf {
                e_set_pu: 1.02,
                k_q_droop: 0.02,
            },
        },
    ));

    let active_interchanges = if with_interchange {
        vec![TieActiveInterchangeCase {
            id: 601,
            enabled: true,
            target: VppInterchangeTarget::TotalInterface { p_limit_pu: -0.75 },
            kind: VppInterchangeKind::FixedSchedule,
            members: vec![cm(0, 0.6, 0.0, -0.60, 0.60), cm(1, 0.4, 0.0, -0.40, 0.40)],
        }]
    } else {
        Vec::new()
    };

    CompositeCase {
        id: 1,
        case_world: root,
        subgrids: vec![SubgridAttachment {
            subgrid: CompositeCase {
                id: 10,
                case_world: region,
                subgrids: vec![SubgridAttachment {
                    subgrid: CompositeCase {
                        id: 20,
                        case_world: campus,
                        subgrids: Vec::new(),
                    },
                    tie_branches: vec![TieBranchCase {
                        id: 201,
                        parent_bus: 2,
                        child_bus: 0,
                        branch: PiBranch::symmetric(
                            0.018, 0.140, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 150.0,
                        ),
                    }],
                    cross_q_controls: Vec::new(),
                    active_interchanges: Vec::new(),
                }],
            },
            tie_branches: vec![
                TieBranchCase {
                    id: 101,
                    parent_bus: 1,
                    child_bus: 0,
                    branch: PiBranch::symmetric(
                        0.016, 0.135, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 200.0,
                    ),
                },
                TieBranchCase {
                    id: 102,
                    parent_bus: 2,
                    child_bus: 1,
                    branch: PiBranch::symmetric(
                        0.018, 0.145, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 200.0,
                    ),
                },
            ],
            cross_q_controls: vec![CrossAreaQControlCase {
                id: 501,
                enabled: true,
                parent_sensor_bus: 1,
                target_vm_pu: 1.005,
                members: vec![cm(0, 0.6, 0.0, -0.50, 0.60), cm(1, 0.4, 0.0, -0.40, 0.50)],
            }],
            active_interchanges,
        }],
    }
}

#[test]
fn cpf_distributed_slack_schur_vs_native_global_nose_and_pmax_saturation() {
    let (mut w, sb, vm_slack, va_slack) = load_ieee39_v2_case();
    strip_rigid_slack(&mut w, sb, Some(vm_slack));
    assert_eq!(w.query::<&PinVa>().iter(&w).count(), 0);

    let pqs = pick_pq_buses(&mut w, sb, 3);
    let sensor_bus = pqs[0];
    w.spawn((
        ElementId(8001),
        DistributedSlackCase {
            sensor_bus,
            target_va_rad: va_slack,
            enforce_limits: true,
            // Unit 0 saturates at rho = (3.50 - 5.0) / 0.50 = -3.0 mid-CPF (rho sweeps -4.28 -> -0.35).
            members: vec![
                cm(sb, 0.50, 5.0, -5.0, 3.50),
                cm(pqs[1], 0.30, 3.0, -5.0, 40.0),
                cm(pqs[2], 0.20, 2.0, -5.0, 40.0),
            ],
        },
    ));

    let solve_opts = HostSolveOptions {
        tol: 1e-9,
        max_iter: 25,
        ..Default::default()
    };
    let cpf_opts = cpf_run_opts(0.12, 0.25, 1e-8, true);
    let (mut k_schur, mut k_global) = build_schur_and_global_kernels(&mut w, solve_opts);

    let (mut f0, mut r0) = (0usize, 0usize);
    k_schur
        .solve_base_point(
            1.0,
            cpf_opts.cpf.tol,
            cpf_opts.cpf.base_max_iter,
            &mut f0,
            &mut r0,
        )
        .unwrap();
    let rho_base = k_schur
        .host()
        .world()
        .iter_entities()
        .find_map(|e| e.get::<CoordValue>().map(|c| c.value))
        .unwrap();
    assert!(
        rho_base < -3.0,
        "Unit 0 must start unsaturated at base loading (rho={rho_base:.6})"
    );

    let rep_s = run_continuation_driver(&mut k_schur, &cpf_opts).unwrap();
    let rep_g = run_continuation_driver(&mut k_global, &cpf_opts).unwrap();
    assert_pointwise_curve_parity(&rep_s, &rep_g, 1e-8);

    // PQ angle sensor pins `va == va_slack` while `|V|` swings freely.
    let sensor_orig = k_schur
        .host()
        .world()
        .resource::<V2HostIndexMap>()
        .bus_id_to_orig[&sensor_bus];
    let v0 = rep_s.points[0].voltage[sensor_orig].norm();
    let mut max_vm_swing = 0.0_f64;
    for pt in &rep_s.points {
        assert!((pt.voltage[sensor_orig].arg() - va_slack).abs() < 1e-10);
        max_vm_swing = max_vm_swing.max((pt.voltage[sensor_orig].norm() - v0).abs());
    }
    assert!(max_vm_swing > 2e-2);

    // Unit 0 saturated at 3.50 while Units 1 & 2 share active increment in exact 0.30/0.20 = 1.5 ratio.
    let (rho_s, p_s) = {
        let ws = k_schur.host().world();
        let (ds, rho) = ws
            .iter_entities()
            .find_map(|e| Some((e.get::<DistributedSlack>()?, e.get::<CoordValue>()?.value)))
            .unwrap();
        let p: [f64; 3] = std::array::from_fn(|i| {
            let m = &ds.members[i];
            (m.base_pu + m.weight * rho).clamp(m.min_pu, m.max_pu)
        });
        (rho, p)
    };
    let rho_g = k_global
        .host()
        .world()
        .iter_entities()
        .find_map(|e| e.get::<CoordValue>().map(|c| c.value))
        .unwrap();
    assert!(rho_s > -3.0 && (rho_s - rho_g).abs() < 1e-8);
    assert!((p_s[0] - 3.50).abs() < 1e-12);
    assert!(((p_s[1] - 3.0) / (p_s[2] - 2.0) - 1.5).abs() < 1e-12);

    assert!(
        k_global
            .host()
            .world()
            .resource::<NativeGlobalAuditCounter>()
            .0
            > 50
    );
    assert_eq!(
        k_schur
            .host()
            .world()
            .resource::<MatrixWorkspace<DefaultSolver>>()
            .symbolic_builds,
        1
    );
    assert_eq!(
        k_global
            .host()
            .world()
            .resource::<MatrixWorkspace<DefaultSolver>>()
            .symbolic_builds,
        1
    );

    // Simultaneous `ActivePowerExhausted` at `rho_* = -2.8` (`[3.60, 2.16, 1.44]`) + exact schedule rollback.
    {
        let mut q = w.query::<&mut DistributedSlackCase>();
        let mut ds = q.single_mut(&mut w).unwrap();
        for (m, max_p) in ds.members.iter_mut().zip([3.60, 2.16, 1.44]) {
            m.max_pu = max_p;
        }
    }
    let (mut k_exh_s, mut k_exh_g) = build_schur_and_global_kernels(&mut w, solve_opts);
    for k_exh in [&mut k_exh_s, &mut k_exh_g] {
        let (mut f, mut r) = (0usize, 0usize);
        k_exh
            .solve_base_point(
                1.0,
                cpf_opts.cpf.tol,
                cpf_opts.cpf.base_max_iter,
                &mut f,
                &mut r,
            )
            .unwrap();
        let t0 = k_exh.compute_tangent(None, false, &mut f, &mut r).unwrap();
        k_exh.save_checkpoint();
        let snap = (
            k_exh.host().state().loading_alpha,
            k_exh.host().state().v.clone(),
            k_exh.host().state().z.clone(),
            k_exh.host().world().resource::<BorderTable>().len(),
            k_exh
                .host()
                .world()
                .iter_entities()
                .find_map(|e| e.get::<CoordValue>().map(|c| c.value))
                .unwrap(),
        );
        let pred = k_exh.apply_prediction(&t0.tangent, 1.5);
        assert!(
            k_exh
                .run_corrector(
                    &pred,
                    &t0.tangent,
                    cpf_opts.cpf.tol,
                    cpf_opts.cpf.max_corr_iter,
                    &mut f,
                    &mut r
                )
                .is_err()
        );
        assert!(
            k_exh
                .host()
                .state()
                .last_error
                .as_deref()
                .unwrap_or("")
                .contains("ActivePowerExhausted")
        );
        k_exh.rollback_checkpoint();
        let after = (
            k_exh.host().state().loading_alpha,
            k_exh.host().state().v.clone(),
            k_exh.host().state().z.clone(),
            k_exh.host().world().resource::<BorderTable>().len(),
            k_exh
                .host()
                .world()
                .iter_entities()
                .find_map(|e| e.get::<CoordValue>().map(|c| c.value))
                .unwrap(),
        );
        assert_eq!(snap, after);
        assert!(k_exh.host().state().last_error.is_none());
    }
    let rep_es = run_continuation_driver(&mut k_exh_s, &cpf_opts).unwrap();
    let rep_eg = run_continuation_driver(&mut k_exh_g, &cpf_opts).unwrap();
    assert_eq!(rep_es.termination, CpfTermination::StepBelowMinimum);
    assert_eq!(rep_eg.termination, CpfTermination::StepBelowMinimum);
    assert!((rep_es.lambda_max() - rep_eg.lambda_max()).abs() < 1e-4);
}

#[test]
fn cpf_zero_slack_multi_gfm_droop_traces_around_pullout_nose_schur_vs_native_global() {
    let (mut w, sb, vm_slack, va_slack) = load_ieee39_v2_case();
    strip_rigid_slack(&mut w, sb, None);
    assert_eq!(w.query::<&PinVa>().iter(&w).count(), 0);
    let pqs = pick_pq_buses(&mut w, sb, 2);

    for (id, bus, x, p_ref, k_p, reactive) in [
        (
            9201,
            sb,
            0.025,
            5.5,
            0.02,
            VscReactiveControl::PccVoltage { v_set_pu: vm_slack },
        ),
        (
            9202,
            pqs[0],
            0.035,
            3.0,
            0.03,
            VscReactiveControl::InternalEmf {
                e_set_pu: 1.05,
                k_q_droop: 0.015,
            },
        ),
        (
            9203,
            pqs[1],
            0.040,
            2.0,
            0.04,
            VscReactiveControl::InternalEmf {
                e_set_pu: 1.04,
                k_q_droop: 0.015,
            },
        ),
    ] {
        w.spawn((
            ElementId(id),
            TargetBus(bus),
            VscConverter::new(0.001, x),
            VscControl {
                active: VscActiveControl::GfmAngle {
                    p_ref_pu: p_ref,
                    k_droop_rad_per_pu: k_p,
                    delta_ref_rad: va_slack,
                },
                reactive,
            },
        ));
    }

    let solve_opts = HostSolveOptions {
        tol: 1e-9,
        max_iter: 25,
        ..Default::default()
    };
    let cpf_opts = cpf_run_opts(0.10, 0.22, 1e-8, false);
    let (mut k_schur, mut k_global) = build_schur_and_global_kernels(&mut w, solve_opts);
    let mut h_ns =
        KronHostBuilder::<DefaultSolver>::from_v2_case(&mut w, SubstructurePolicy::DualKron)
            .unwrap()
            .add_plugin(CpfBorderPlugin)
            .build();
    h_ns.world_mut()
        .insert_resource(VscCondenseMode::NewtonSchur);
    let mut k_ns = KronCpfKernel::new(h_ns, 0, solve_opts);

    let rep_s = run_continuation_driver(&mut k_schur, &cpf_opts).unwrap();
    let rep_ns = run_continuation_driver(&mut k_ns, &cpf_opts).unwrap();
    let rep_g = run_continuation_driver(&mut k_global, &cpf_opts).unwrap();
    assert_pointwise_curve_parity(&rep_s, &rep_g, 1e-8);
    assert_pointwise_curve_parity(&rep_s, &rep_ns, 1e-8);

    let collect_vscs = |world: &World| {
        let mut v: Vec<(u64, VscState, Option<usize>)> = world
            .iter_entities()
            .filter_map(|e| {
                Some((
                    e.get::<ElementId>()?.0,
                    *e.get::<VscState>()?,
                    e.get::<PermIdx>().map(|p| p.0),
                ))
            })
            .collect();
        v.sort_by_key(|x| x.0);
        v
    };
    let n_host_g = k_global.host().grid().n_host;
    let z_g = &k_global.host().state().z;
    for ((id_s, st_s, _), (id_g, st_g, perm_g)) in collect_vscs(k_schur.host().world())
        .iter()
        .zip(&collect_vscs(k_global.host().world()))
    {
        assert_eq!(id_s, id_g);
        assert!(
            (st_s.p_ac_inj_pu - st_g.p_ac_inj_pu).abs() < 1e-8
                && (st_s.q_ac_inj_pu - st_g.q_ac_inj_pu).abs() < 1e-8
        );
        assert!(
            (st_s.lambda_q - st_g.lambda_q).abs() < 1e-8 && (st_s.v_c - st_g.v_c).norm() < 1e-8
        );
        if let Some(p) = perm_g
            && *p >= n_host_g
        {
            assert!((z_g[*p - n_host_g] - st_g.lambda_q).abs() < 1e-12);
        }
    }
    assert!(
        k_global
            .host()
            .world()
            .resource::<NativeGlobalAuditCounter>()
            .0
            > 50
    );
    assert_eq!(
        k_global
            .host()
            .world()
            .resource::<MatrixWorkspace<DefaultSolver>>()
            .symbolic_builds,
        1
    );
}

#[test]
fn cpf_recursive_3level_subdomain_vpp_penetration_matches_flatten_and_native_global() {
    let mut composite = build_3level_composite_case(false);
    let (b_dk, _) = KronHostBuilder::<DefaultSolver>::from_composite_case(
        &mut composite,
        SubstructurePolicy::DualKron,
    )
    .unwrap();
    let (b_fs, fmap) = KronHostBuilder::<DefaultSolver>::from_composite_case(
        &mut composite,
        SubstructurePolicy::FlattenAll,
    )
    .unwrap();
    let fmap = fmap.unwrap();
    let (b_fg, _) = KronHostBuilder::<DefaultSolver>::from_composite_case(
        &mut composite,
        SubstructurePolicy::FlattenAll,
    )
    .unwrap();

    let solve_opts = HostSolveOptions {
        tol: 1e-10,
        max_iter: 30,
        ..Default::default()
    };
    let cpf_opts = cpf_run_opts(0.20, 0.35, 1e-9, false);

    let mut k_dk = KronCpfKernel::new(b_dk.add_plugin(CpfBorderPlugin).build(), 0, solve_opts);
    let mut k_fs = KronCpfKernel::new(b_fs.add_plugin(CpfBorderPlugin).build(), 0, solve_opts);
    let mut k_fg = KronCpfKernel::new(
        b_fg.add_plugin(CpfBorderPlugin)
            .add_plugin(GlobalAugmentedMatrixPlugin::<DefaultSolver>::default())
            .add_plugin(NativeGlobalAuditPlugin)
            .build(),
        0,
        solve_opts,
    );

    let rep_dk = run_continuation_driver(&mut k_dk, &cpf_opts).unwrap();
    let rep_fs = run_continuation_driver(&mut k_fs, &cpf_opts).unwrap();
    let rep_fg = run_continuation_driver(&mut k_fg, &cpf_opts).unwrap();
    assert_pointwise_curve_parity(&rep_fs, &rep_fg, 1e-9);
    assert_eq!(rep_dk.termination, CpfTermination::NosePassed);
    assert!(rep_dk.points.last().unwrap().t_lambda < 0.0);
    assert!(
        (rep_dk.nose.as_ref().unwrap().lambda - rep_fg.nose.as_ref().unwrap().lambda).abs() < 5e-3
    );
    for b in 0..4 {
        assert!((rep_dk.points[0].voltage[b] - rep_fg.points[0].voltage[b]).norm() < 1e-11);
    }

    // Verify all 10 physical bus voltages across 3 levels on the unstable lower branch against FlattenAll!
    let final_lambda = rep_dk.points.last().unwrap().lambda;
    assert!(eval_full_residual_inf(&mut k_dk) < 1e-9);
    let read_bus_v = |w: &World, bus_id: i64| {
        let orig = w.resource::<V2HostIndexMap>().bus_id_to_orig[&bus_id];
        w.resource::<HostState>().v[w.resource::<HostGrid>().orig_to_host_perm[orig]]
    };
    let mut dk_v = Vec::new();
    {
        let w0 = k_dk.host().world();
        for b in 0..4 {
            dk_v.push(((1, b), read_bus_v(w0, b)));
        }
        let w1 = w0
            .iter_entities()
            .find_map(|e| e.get::<SubdomainHost<DefaultSolver>>())
            .unwrap()
            .child
            .world();
        assert!((w1.resource::<HostState>().loading_alpha - final_lambda).abs() < 1e-14);
        for b in 0..3 {
            dk_v.push(((10, b), read_bus_v(w1, b)));
        }
        let w2 = w1
            .iter_entities()
            .find_map(|e| e.get::<SubdomainHost<DefaultSolver>>())
            .unwrap()
            .child
            .world();
        assert!((w2.resource::<HostState>().loading_alpha - final_lambda).abs() < 1e-14);
        for b in 0..3 {
            dk_v.push(((20, b), read_bus_v(w2, b)));
        }
    }

    let mut t_fix = k_fs.coords();
    t_fix.va.fill(0.0);
    t_fix.vm.fill(0.0);
    t_fix.aux.fill(0.0);
    t_fix.lambda = 1.0;
    let mut pred_fix = k_fs.coords();
    pred_fix.lambda = final_lambda;
    k_fs.host_mut()
        .push_command(HostCommand::SetLoading(final_lambda));
    k_fs.host_mut().flush_commands();
    let (mut f_fs, mut r_fs) = (0usize, 0usize);
    k_fs.run_corrector(
        &pred_fix,
        &t_fix,
        cpf_opts.cpf.tol,
        cpf_opts.cpf.max_corr_iter,
        &mut f_fs,
        &mut r_fs,
    )
    .unwrap();
    for ((sub_id, local_bus), v_dk) in &dk_v {
        assert!(
            (*v_dk - read_bus_v(k_fs.host().world(), fmap.bus_map[&(*sub_id, *local_bus)])).norm()
                < 1e-8
        );
    }

    let host_unit = k_dk.into_host_at_unit_loading();
    assert_eq!(host_unit.state().loading_alpha, 1.0);
    let s1 = host_unit
        .world()
        .iter_entities()
        .find_map(|e| e.get::<SubdomainHost<DefaultSolver>>())
        .unwrap();
    assert_eq!(s1.child.state().loading_alpha, 1.0);
    let s2 = s1
        .child
        .world()
        .iter_entities()
        .find_map(|e| e.get::<SubdomainHost<DefaultSolver>>())
        .unwrap();
    assert_eq!(s2.child.state().loading_alpha, 1.0);
    assert!(k_fg.host().world().resource::<NativeGlobalAuditCounter>().0 > 50);
    assert_eq!(
        k_fg.host()
            .world()
            .resource::<MatrixWorkspace<DefaultSolver>>()
            .symbolic_builds,
        1
    );
}

#[test]
fn cpf_v2_tangent_second_order_predictor_and_recursive_rejection_rollback() {
    let solve_opts = HostSolveOptions {
        tol: 1e-10,
        max_iter: 30,
        ..Default::default()
    };
    let cpf_cfg = cpf_run_opts(0.10, 0.25, 1e-9, false).cpf;
    let sigma = 0.04;

    // Part A: Second-order O(sigma^2) predictor ratio ~ 4.0 on NativeGlobal (`DistributedSlack` + `PccVoltage` VSC + `StarPlant`)
    let mut w_ng = new_case_world();
    for b in 0..4 {
        add_bus(&mut w_ng, b, 220.0);
    }
    w_ng.spawn((
        ElementId(1),
        DistributedSlackCase {
            sensor_bus: 0,
            target_va_rad: 0.0,
            enforce_limits: true,
            members: vec![cm(0, 0.6, 0.5, -5.0, 10.0), cm(3, 0.4, 0.3, -5.0, 10.0)],
        },
    ));
    w_ng.spawn((
        ElementId(2),
        TargetBus(0),
        VscConverter::new(0.002, 0.04),
        VscControl {
            active: VscActiveControl::GfmAngle {
                p_ref_pu: 0.25,
                k_droop_rad_per_pu: 0.05,
                delta_ref_rad: 0.0,
            },
            reactive: VscReactiveControl::PccVoltage { v_set_pu: 1.02 },
        },
    ));
    w_ng.spawn((
        ElementId(3),
        TargetBus(3),
        StarPlant {
            in_service: true,
            v_set_pu: 1.01,
            enforce_limits: true,
            units: vec![
                star_unit(0.05, 0.20, -0.01, 0.6, -2.0, 2.0),
                star_unit(0.06, 0.15, -0.01, 0.4, -2.0, 2.0),
            ],
        },
    ));
    w_ng.spawn((TargetBus(1), TargetPMW(-55.0), TargetQMVar(-20.0)));
    w_ng.spawn((TargetBus(2), TargetPMW(-60.0), TargetQMVar(-22.0)));
    for (f, t, r, x) in [
        (0, 1, 0.010, 0.070),
        (1, 2, 0.012, 0.080),
        (3, 2, 0.011, 0.075),
        (0, 3, 0.009, 0.065),
    ] {
        w_ng.spawn((
            FromBus(f),
            ToBus(t),
            PiBranch::symmetric(r, x, 0.0, 0.01, 0.0, 0.01, 1.0, 0.0, 1.0, 300.0),
        ));
    }
    let (_, mut k_ng) = build_schur_and_global_kernels(&mut w_ng, solve_opts);
    let (mut f_ng, mut r_ng) = (0usize, 0usize);
    k_ng.solve_base_point(
        1.0,
        cpf_cfg.tol,
        cpf_cfg.base_max_iter,
        &mut f_ng,
        &mut r_ng,
    )
    .unwrap();
    let t_ng = k_ng
        .compute_tangent(None, false, &mut f_ng, &mut r_ng)
        .unwrap();
    k_ng.save_checkpoint();

    k_ng.apply_prediction(&t_ng.tangent, sigma);
    let n_host = k_ng.host().grid().n_host;
    for e in k_ng.host().world().iter_entities() {
        if let (Some(st), Some(perm)) = (e.get::<VscState>(), e.get::<PermIdx>())
            && perm.0 >= n_host
        {
            assert!((k_ng.host().state().z[perm.0 - n_host] - st.lambda_q).abs() < 1e-12);
        }
    }
    let r_full_ng = eval_full_residual_inf(&mut k_ng);
    k_ng.rollback_checkpoint();
    k_ng.apply_prediction(&t_ng.tangent, 0.5 * sigma);
    let ratio_ng = r_full_ng / eval_full_residual_inf(&mut k_ng);
    assert!(
        ratio_ng > 3.7 && ratio_ng < 4.3,
        "NativeGlobal O(sigma^2) ratio={ratio_ng:.4}"
    );

    // Part B: Second-order O(sigma^2) predictor + forced recursive active-set rejection rollback on 3-Level DualKron
    let mut comp = build_3level_composite_case(true);
    let (b_dk, _) = KronHostBuilder::<DefaultSolver>::from_composite_case(
        &mut comp,
        SubstructurePolicy::DualKron,
    )
    .unwrap();
    let mut k_dk = KronCpfKernel::new(b_dk.add_plugin(CpfBorderPlugin).build(), 0, solve_opts);
    let (mut f_dk, mut r_dk) = (0usize, 0usize);
    k_dk.solve_base_point(
        1.0,
        cpf_cfg.tol,
        cpf_cfg.base_max_iter,
        &mut f_dk,
        &mut r_dk,
    )
    .unwrap();
    let t_dk = k_dk
        .compute_tangent(None, false, &mut f_dk, &mut r_dk)
        .unwrap();
    k_dk.save_checkpoint();

    k_dk.apply_prediction(&t_dk.tangent, sigma);
    let r_full_dk = eval_full_residual_inf(&mut k_dk);
    k_dk.rollback_checkpoint();
    k_dk.apply_prediction(&t_dk.tangent, 0.5 * sigma);
    let ratio_dk = r_full_dk / eval_full_residual_inf(&mut k_dk);
    k_dk.rollback_checkpoint();
    assert!(
        ratio_dk > 3.7 && ratio_dk < 4.3,
        "3-Level DualKron O(sigma^2) ratio={ratio_dk:.4}"
    );

    let snap_recursive = |w0: &World| {
        let w1 = w0
            .iter_entities()
            .find_map(|e| e.get::<SubdomainHost<DefaultSolver>>())
            .unwrap()
            .child
            .world();
        let w2 = w1
            .iter_entities()
            .find_map(|e| e.get::<SubdomainHost<DefaultSolver>>())
            .unwrap()
            .child
            .world();
        (
            w0.resource::<HostState>().v.clone(),
            w0.resource::<HostState>().loading_alpha,
            w0.resource::<BorderTable>().len(),
            w0.iter_entities()
                .filter_map(|e| e.get::<CrossAreaControlState>().map(|s| s.lambda))
                .collect::<Vec<_>>(),
            w1.resource::<HostState>().v.clone(),
            w1.resource::<HostState>().loading_alpha,
            w1.resource::<BorderTable>().len(),
            w1.iter_entities()
                .filter_map(|e| e.get::<TieActiveInterchangeState>().map(|s| s.lambda))
                .collect::<Vec<_>>(),
            w2.resource::<HostState>().v.clone(),
            w2.resource::<HostState>().loading_alpha,
            w2.resource::<BorderTable>().len(),
        )
    };
    let before = snap_recursive(k_dk.host().world());
    let pred_rej = k_dk.apply_prediction(&t_dk.tangent, 12.0);
    assert!(
        k_dk.run_corrector(
            &pred_rej,
            &t_dk.tangent,
            cpf_cfg.tol,
            cpf_cfg.max_corr_iter,
            &mut f_dk,
            &mut r_dk
        )
        .is_err()
    );
    k_dk.rollback_checkpoint();
    assert_eq!(before, snap_recursive(k_dk.host().world()));

    let pred_ok = k_dk.apply_prediction(&t_dk.tangent, 0.15);
    assert!(
        k_dk.run_corrector(
            &pred_ok,
            &t_dk.tangent,
            cpf_cfg.tol,
            cpf_cfg.max_corr_iter,
            &mut f_dk,
            &mut r_dk
        )
        .is_ok()
    );
}
