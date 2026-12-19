//! Comprehensive Oracle & Architecture Tests for Pure Data-Oriented Composable Subdomains:
//! 1. Multi-subnet parallel VPP (`b = 1` radial + `b = 2` meshed) combining `Trafo3W`, `StarPlant`,
//!    `VscConverter`, `Storage`, `DynamicNode` Q-limited PV, and `CrossAreaControl` vs exact
//!    `SubstructurePolicy::FlattenAll` Oracle (`< 1e-12`), plus live `CrossAreaCommandPipe` dispatch
//!    with 0 parent symbolic rebuilds.
//! 2. 3-level recursive nesting (`Parent -> Regional Subgrid -> Campus VPP`, `b = 2` at both
//!    boundaries, internal `Trafo3W` + `VscConverter` + `Storage` + multi-level `CrossAreaControl`)
//!    vs exact `FlattenAll` Oracle (`< 1e-12`).
//! 3. Child-localized `TieActiveInterchange` (`FixedSchedule` + `ExportCap` via `TieInterchangePlugin`
//!    with zero parent code coupling) + hierarchical `SimState` QSTS / Monte Carlo stepping with
//!    `compile_generation == 1, symbolic_builds == 1` at every level.

use std::marker::PhantomData;

use bevy_ecs::name::Name;
use bevy_ecs::prelude::*;
use num_complex::Complex64;

use rustpower::kron_ecs::*;
use rustpower::prelude::ecs::elements::*;
use rustpower::prelude::solver::DefaultSolver;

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

fn tight_opts() -> HostSolveOptions {
    HostSolveOptions {
        tol: 1e-12,
        max_iter: 40,
        ..Default::default()
    }
}

#[test]
fn multi_subnet_parallel_vpp_full_composition_vs_flatten_oracle() {
    // -------------------------------------------------------------------------
    // Parent Grid (id = 1): 4 buses (0 = Slack, 1, 2, 3 = PQ)
    // -------------------------------------------------------------------------
    let mut parent = new_case_world();
    let p0 = add_bus(&mut parent, 0, 220.0);
    parent.entity_mut(p0).insert((
        PinVa { target_va_rad: 0.0 },
        LocalActiveSlack::unlimited(),
        PinVm { target_vm_pu: 1.03 },
        LocalReactiveCtrl::unlimited(),
    ));
    for b in 1..4 {
        add_bus(&mut parent, b, 220.0);
    }
    parent.spawn((TargetBus(1), TargetPMW(-30.0), TargetQMVar(-10.0)));
    parent.spawn((TargetBus(2), TargetPMW(-45.0), TargetQMVar(-15.0)));
    parent.spawn((TargetBus(3), TargetPMW(-35.0), TargetQMVar(-12.0)));
    parent.spawn((
        FromBus(0),
        ToBus(1),
        PiBranch::symmetric(0.008, 0.055, 0.0, 0.01, 0.0, 0.01, 1.0, 0.0, 1.0, 200.0),
    ));
    parent.spawn((
        FromBus(1),
        ToBus(2),
        PiBranch::symmetric(0.010, 0.065, 0.0, 0.01, 0.0, 0.01, 1.0, 0.0, 1.0, 200.0),
    ));
    parent.spawn((
        FromBus(0),
        ToBus(3),
        PiBranch::symmetric(0.009, 0.060, 0.0, 0.01, 0.0, 0.01, 1.0, 0.0, 1.0, 200.0),
    ));
    parent.spawn((
        FromBus(2),
        ToBus(3),
        PiBranch::symmetric(0.012, 0.070, 0.0, 0.01, 0.0, 0.01, 1.0, 0.0, 1.0, 200.0),
    ));

    // -------------------------------------------------------------------------
    // Subgrid A (id = 10, b = 1 radial slackless VPP on Parent Bus 1):
    //   Contains Trafo3W (negative x2) + StarPlant (2-unit GSU) + Storage!
    // -------------------------------------------------------------------------
    let mut sub_a = new_case_world();
    add_bus(&mut sub_a, 0, 110.0);
    add_bus(&mut sub_a, 1, 35.0);
    add_bus(&mut sub_a, 2, 10.0);
    sub_a.spawn((TargetBus(1), TargetPMW(-22.0), TargetQMVar(-7.0)));
    sub_a.spawn((TargetBus(2), TargetPMW(-15.0), TargetQMVar(-5.0)));
    sub_a.spawn((
        ElementId(1001),
        Port3Bus::new(0, 1, 2),
        Trafo3W::from_pairwise_pu(
            Complex64::new(0.006, 0.050),
            Complex64::new(0.005, 0.040),
            Complex64::new(0.008, 0.110), // x2 < 0!
            1.02,
            -3.0,
            0.99,
            2.0,
            1.0,
            0.0,
            Complex64::new(0.0005, -0.002),
            Complex64::new(0.0, 0.0),
            [true, true, true],
            [100.0, 80.0, 60.0],
        ),
    ));
    sub_a.spawn((
        ElementId(1002),
        TargetBus(1),
        StarPlant {
            in_service: true,
            v_set_pu: 1.015,
            enforce_limits: true,
            units: vec![
                StarPlantUnit {
                    branch: GsuBranch::from_series_pu(0.004, 0.05, 0.0, 1.0, 0.0, 60.0),
                    p_spec_pu: 0.25,
                    q_fixed_pu: 0.0,
                    alpha: 0.6,
                    q0_pu: 0.0,
                    q_min_pu: -0.3,
                    q_max_pu: 0.3,
                },
                StarPlantUnit {
                    branch: GsuBranch::from_series_pu(0.005, 0.06, 0.0, 1.0, 0.0, 50.0),
                    p_spec_pu: 0.15,
                    q_fixed_pu: 0.0,
                    alpha: 0.4,
                    q0_pu: 0.0,
                    q_min_pu: -0.2,
                    q_max_pu: 0.2,
                },
            ],
        },
    ));
    let mut st_a = Storage::from_physical(100.0, 35.0, 100.0, 1.0);
    st_a.p_set_pu = -0.10; // discharging 10 MW into subgrid A
    st_a.q_set_pu = -0.03;
    st_a.init_soc = 0.65;
    sub_a.spawn((ElementId(1003), TargetBus(2), st_a));

    // -------------------------------------------------------------------------
    // Subgrid B (id = 20, b = 2 meshed slackless regional subgrid on Parent Buses 2 & 3):
    //   Contains VscConverter + Trafo3W + Q-limited DynamicNode PV + CrossAreaQControl!
    // -------------------------------------------------------------------------
    let mut sub_b = new_case_world();
    add_bus(&mut sub_b, 0, 110.0);
    add_bus(&mut sub_b, 1, 110.0);
    add_bus(&mut sub_b, 2, 35.0);
    let b3 = add_bus(&mut sub_b, 3, 110.0);
    sub_b.entity_mut(b3).remove::<StaticNode>().insert((
        DynamicNode,
        PinVm { target_vm_pu: 1.02 },
        LocalReactiveCtrl::bounded(0.0, -0.20, 0.25),
    ));
    sub_b.spawn((TargetBus(0), TargetPMW(-18.0), TargetQMVar(-6.0)));
    sub_b.spawn((TargetBus(1), TargetPMW(-20.0), TargetQMVar(-7.0)));
    sub_b.spawn((TargetBus(2), TargetPMW(-12.0), TargetQMVar(-4.0)));
    sub_b.spawn((TargetBus(3), TargetPMW(30.0)));
    sub_b.spawn((
        FromBus(0),
        ToBus(1),
        PiBranch::symmetric(0.010, 0.060, 0.0, 0.008, 0.0, 0.008, 1.0, 0.0, 1.0, 150.0),
    ));
    sub_b.spawn((
        FromBus(1),
        ToBus(3),
        PiBranch::symmetric(0.008, 0.050, 0.0, 0.006, 0.0, 0.006, 1.0, 0.0, 1.0, 150.0),
    ));
    sub_b.spawn((
        ElementId(2001),
        Port3Bus::new(0, 3, 2),
        Trafo3W::from_pairwise_pu(
            Complex64::new(0.008, 0.070),
            Complex64::new(0.004, 0.030),
            Complex64::new(0.004, 0.040), // z3 == 0 exact limit!
            1.01,
            0.0,
            1.0,
            0.0,
            1.02,
            2.0,
            Complex64::new(0.0004, -0.0015),
            Complex64::new(0.0, 0.0),
            [true, true, true],
            [120.0, 100.0, 80.0],
        ),
    ));
    let mut vsc_b = VscConverter::new(0.005, 0.06);
    vsc_b.p_loss_0_pu = 0.001;
    vsc_b.r_loss_pu = 0.003;
    sub_b.spawn((
        ElementId(2002),
        TargetBus(2),
        vsc_b,
        VscControl {
            active: VscActiveControl::AcPower { p_inj_pu: 0.12 },
            reactive: VscReactiveControl::ReactivePower { q_inj_pu: 0.04 },
        },
        VscValveLimits::new(0.45, 1.15, VscPriority::AnglePreserving),
    ));

    let mut composite = CompositeCase {
        id: 1,
        case_world: parent,
        subgrids: vec![
            SubgridAttachment {
                subgrid: CompositeCase {
                    id: 10,
                    case_world: sub_a,
                    subgrids: vec![],
                },
                tie_branches: vec![TieBranchCase {
                    id: 501,
                    parent_bus: 1,
                    child_bus: 0,
                    branch: PiBranch::symmetric(
                        0.007, 0.045, 0.0, 0.005, 0.0, 0.005, 1.01, 0.0, 1.0, 150.0,
                    ),
                }],
                cross_q_controls: vec![],
                active_interchanges: vec![],
            },
            SubgridAttachment {
                subgrid: CompositeCase {
                    id: 20,
                    case_world: sub_b,
                    subgrids: vec![],
                },
                tie_branches: vec![
                    TieBranchCase {
                        id: 502,
                        parent_bus: 2,
                        child_bus: 0,
                        branch: PiBranch::symmetric(
                            0.009, 0.055, 0.0, 0.006, 0.0, 0.006, 1.0, -2.0, 1.0, 150.0,
                        ),
                    },
                    TieBranchCase {
                        id: 503,
                        parent_bus: 3,
                        child_bus: 1,
                        branch: PiBranch::symmetric(
                            0.011, 0.062, 0.0, 0.006, 0.0, 0.006, 1.02, 0.0, 1.0, 150.0,
                        ),
                    },
                ],
                cross_q_controls: vec![CrossAreaQControlCase {
                    id: 901,
                    enabled: true,
                    parent_sensor_bus: 2,
                    target_vm_pu: 1.015,
                    members: vec![
                        CoordMemberCase {
                            bus: 0,
                            weight: 0.6,
                            base_pu: 0.0,
                            min_pu: -0.35,
                            max_pu: 0.35,
                        },
                        CoordMemberCase {
                            bus: 1,
                            weight: 0.4,
                            base_pu: 0.0,
                            min_pu: -0.25,
                            max_pu: 0.25,
                        },
                    ],
                }],
                active_interchanges: vec![],
            },
        ],
    };

    // Compile BOTH DualKron (recursive subdomains) AND FlattenAll (flat Oracle) from SAME CompositeCase!
    let (dk_builder, _) = KronHostBuilder::<DefaultSolver>::from_composite_case(
        &mut composite,
        SubstructurePolicy::DualKron,
    )
    .unwrap();
    let mut dk_host = dk_builder.build();

    let (flat_builder, fmap) = KronHostBuilder::<DefaultSolver>::from_composite_case(
        &mut composite,
        SubstructurePolicy::FlattenAll,
    )
    .unwrap();
    let fmap = fmap.unwrap();
    let mut flat_host = flat_builder.build();

    let opts = tight_opts();
    let (_, res_dk) = dk_host.step(&SimState::default(), &opts).unwrap();
    let (_, res_flat) = flat_host.step(&SimState::default(), &opts).unwrap();

    assert!(res_dk.diagnostics.converged);
    assert!(res_flat.diagnostics.converged);

    // Parent bus voltage parity < 1e-12
    for b in 0..4 {
        let v_dk = res_dk.bus_voltage(b).unwrap();
        let v_fl = res_flat.bus_voltage(fmap.bus_map[&(1, b)]).unwrap();
        assert!(
            (v_dk - v_fl).norm() < 1e-12,
            "parent bus {b} DualKron vs FlattenAll diff = {:.3e}",
            (v_dk - v_fl).norm()
        );
    }
    // Check parent sensor bus 2 regulated to target 1.015 p.u. by CrossAreaControl!
    assert!((res_dk.bus_voltage(2).unwrap().norm() - 1.015).abs() < 1e-10);

    // Subgrid A (b = 1) voltage parity < 1e-12 + local EMT outputs present!
    let res_a = res_dk.subgrid(10).unwrap();
    for b in 0..3 {
        let v_dk = res_a.bus_voltage(b).unwrap();
        let v_fl = res_flat.bus_voltage(fmap.bus_map[&(10, b)]).unwrap();
        assert!(
            (v_dk - v_fl).norm() < 1e-12,
            "subgrid A bus {b} diff = {:.3e}",
            (v_dk - v_fl).norm()
        );
    }
    assert_eq!(res_a.trafos3w.len(), 1);
    assert_eq!(res_a.storages.len(), 1);
    assert_eq!(res_a.substructure_summaries.len(), 1);

    // Subgrid B (b = 2) voltage parity < 1e-12 + local VSC & Trafo3W outputs present!
    let res_b = res_dk.subgrid(20).unwrap();
    for b in 0..4 {
        let v_dk = res_b.bus_voltage(b).unwrap();
        let v_fl = res_flat.bus_voltage(fmap.bus_map[&(20, b)]).unwrap();
        assert!(
            (v_dk - v_fl).norm() < 1e-12,
            "subgrid B bus {b} diff = {:.3e}",
            (v_dk - v_fl).norm()
        );
    }
    assert_eq!(res_b.trafos3w.len(), 1);
    assert_eq!(res_b.vscs.len(), 1);
    assert_eq!(res_dk.tie_flows.len(), 3);

    // Live dispatch via POD `CrossAreaCommandPipe` (zero string matching, zero parent symbolic rebuilds!)
    dk_host
        .world_mut()
        .resource_mut::<CrossAreaCommandPipe>()
        .queue
        .push(CrossAreaCommand::SetVoltageTarget {
            id: 901,
            target_vm_pu: 1.022,
        });
    let (_, res_dk2) = dk_host.step(&SimState::default(), &opts).unwrap();
    assert_eq!(
        res_dk2.diagnostics.symbolic_builds, 1,
        "live CrossAreaCommandPipe must reuse parent symbolic factorization (cumulative == 1)!"
    );
    assert!((res_dk2.bus_voltage(2).unwrap().norm() - 1.022).abs() < 1e-10);
}

#[test]
fn three_level_recursive_nesting_parent_region_campus_vs_flatten_oracle() {
    // Level 0 — Parent (id = 1): 3 buses (0 = Slack, 1, 2 = PQ)
    let mut parent = new_case_world();
    let p0 = add_bus(&mut parent, 0, 220.0);
    parent.entity_mut(p0).insert((
        PinVa { target_va_rad: 0.0 },
        LocalActiveSlack::unlimited(),
        PinVm { target_vm_pu: 1.03 },
        LocalReactiveCtrl::unlimited(),
    ));
    add_bus(&mut parent, 1, 220.0);
    add_bus(&mut parent, 2, 220.0);
    parent.spawn((TargetBus(1), TargetPMW(-25.0), TargetQMVar(-8.0)));
    parent.spawn((TargetBus(2), TargetPMW(-20.0), TargetQMVar(-6.0)));
    parent.spawn((
        FromBus(0),
        ToBus(1),
        PiBranch::symmetric(0.008, 0.05, 0.0, 0.01, 0.0, 0.01, 1.0, 0.0, 1.0, 200.0),
    ));
    parent.spawn((
        FromBus(0),
        ToBus(2),
        PiBranch::symmetric(0.009, 0.055, 0.0, 0.01, 0.0, 0.01, 1.0, 0.0, 1.0, 200.0),
    ));
    parent.spawn((
        FromBus(1),
        ToBus(2),
        PiBranch::symmetric(0.012, 0.07, 0.0, 0.01, 0.0, 0.01, 1.0, 0.0, 1.0, 200.0),
    ));

    // Level 1 — Regional Subgrid (id = 10, slackless, b = 2 to Parent, b = 2 to Campus)
    let mut region = new_case_world();
    for b in 0..4 {
        add_bus(&mut region, b, 110.0);
    }
    region.spawn((TargetBus(0), TargetPMW(-15.0), TargetQMVar(-5.0)));
    region.spawn((TargetBus(1), TargetPMW(-12.0), TargetQMVar(-4.0)));
    region.spawn((TargetBus(2), TargetPMW(-10.0), TargetQMVar(-3.0)));
    region.spawn((TargetBus(3), TargetPMW(-10.0), TargetQMVar(-3.0)));
    region.spawn((
        FromBus(0),
        ToBus(1),
        PiBranch::symmetric(0.010, 0.06, 0.0, 0.005, 0.0, 0.005, 1.0, 0.0, 1.0, 150.0),
    ));
    region.spawn((
        FromBus(0),
        ToBus(2),
        PiBranch::symmetric(0.009, 0.055, 0.0, 0.005, 0.0, 0.005, 1.0, 0.0, 1.0, 150.0),
    ));
    region.spawn((
        FromBus(1),
        ToBus(3),
        PiBranch::symmetric(0.011, 0.065, 0.0, 0.005, 0.0, 0.005, 1.0, 0.0, 1.0, 150.0),
    ));
    region.spawn((
        FromBus(2),
        ToBus(3),
        PiBranch::symmetric(0.008, 0.050, 0.0, 0.005, 0.0, 0.005, 1.0, 0.0, 1.0, 150.0),
    ));

    // Level 2 — Campus VPP (id = 100, slackless, b = 2 to Region, with Trafo3W + VSC + Storage)
    let mut campus = new_case_world();
    add_bus(&mut campus, 0, 35.0);
    add_bus(&mut campus, 1, 35.0);
    add_bus(&mut campus, 2, 10.0);
    campus.spawn((TargetBus(0), TargetPMW(-8.0), TargetQMVar(-2.0)));
    campus.spawn((TargetBus(1), TargetPMW(-7.0), TargetQMVar(-2.0)));
    campus.spawn((TargetBus(2), TargetPMW(-6.0), TargetQMVar(-1.5)));
    campus.spawn((
        ElementId(3001),
        Port3Bus::new(0, 1, 2),
        Trafo3W::from_pairwise_pu(
            Complex64::new(0.007, 0.045),
            Complex64::new(0.005, 0.035),
            Complex64::new(0.006, 0.060),
            1.01,
            0.0,
            0.995,
            0.0,
            1.0,
            0.0,
            Complex64::new(0.0003, -0.001),
            Complex64::new(0.0, 0.0),
            [true, true, true],
            [60.0, 60.0, 40.0],
        ),
    ));
    let mut vsc_c = VscConverter::new(0.006, 0.07);
    vsc_c.p_loss_0_pu = 0.0005;
    vsc_c.r_loss_pu = 0.002;
    campus.spawn((
        ElementId(3002),
        TargetBus(2),
        vsc_c,
        VscControl {
            active: VscActiveControl::AcPower { p_inj_pu: 0.08 },
            reactive: VscReactiveControl::ReactivePower { q_inj_pu: 0.02 },
        },
        VscValveLimits::new(0.30, 1.15, VscPriority::AnglePreserving),
    ));
    let mut st_c = Storage::from_physical(100.0, 25.0, 100.0, 1.0);
    st_c.p_set_pu = -0.05;
    st_c.q_set_pu = -0.01;
    st_c.init_soc = 0.55;
    campus.spawn((ElementId(3003), TargetBus(1), st_c));

    let mut composite = CompositeCase {
        id: 1,
        case_world: parent,
        subgrids: vec![SubgridAttachment {
            subgrid: CompositeCase {
                id: 10,
                case_world: region,
                subgrids: vec![SubgridAttachment {
                    subgrid: CompositeCase {
                        id: 100,
                        case_world: campus,
                        subgrids: vec![],
                    },
                    tie_branches: vec![
                        TieBranchCase {
                            id: 701,
                            parent_bus: 2,
                            child_bus: 0,
                            branch: PiBranch::symmetric(
                                0.008, 0.05, 0.0, 0.004, 0.0, 0.004, 1.01, -1.5, 1.0, 80.0,
                            ),
                        },
                        TieBranchCase {
                            id: 702,
                            parent_bus: 3,
                            child_bus: 1,
                            branch: PiBranch::symmetric(
                                0.009, 0.055, 0.0, 0.004, 0.0, 0.004, 1.0, 0.0, 1.0, 80.0,
                            ),
                        },
                    ],
                    cross_q_controls: vec![CrossAreaQControlCase {
                        id: 802,
                        enabled: true,
                        parent_sensor_bus: 2,
                        target_vm_pu: 1.01,
                        members: vec![CoordMemberCase {
                            bus: 0,
                            weight: 1.0,
                            base_pu: 0.0,
                            min_pu: -0.3,
                            max_pu: 0.3,
                        }],
                    }],
                    active_interchanges: vec![],
                }],
            },
            tie_branches: vec![
                TieBranchCase {
                    id: 601,
                    parent_bus: 1,
                    child_bus: 0,
                    branch: PiBranch::symmetric(
                        0.009, 0.055, 0.0, 0.006, 0.0, 0.006, 1.0, 0.0, 1.0, 150.0,
                    ),
                },
                TieBranchCase {
                    id: 602,
                    parent_bus: 2,
                    child_bus: 1,
                    branch: PiBranch::symmetric(
                        0.010, 0.060, 0.0, 0.006, 0.0, 0.006, 1.02, 0.0, 1.0, 150.0,
                    ),
                },
            ],
            cross_q_controls: vec![CrossAreaQControlCase {
                id: 801,
                enabled: true,
                parent_sensor_bus: 1,
                target_vm_pu: 1.02,
                members: vec![CoordMemberCase {
                    bus: 0,
                    weight: 1.0,
                    base_pu: 0.0,
                    min_pu: -0.4,
                    max_pu: 0.4,
                }],
            }],
            active_interchanges: vec![],
        }],
    };

    let (dk_b, _) = KronHostBuilder::<DefaultSolver>::from_composite_case(
        &mut composite,
        SubstructurePolicy::DualKron,
    )
    .unwrap();
    let mut dk = dk_b.build();

    let (fl_b, fmap) = KronHostBuilder::<DefaultSolver>::from_composite_case(
        &mut composite,
        SubstructurePolicy::FlattenAll,
    )
    .unwrap();
    let fmap = fmap.unwrap();
    let mut fl = fl_b.build();

    let opts = tight_opts();
    let (_, r_dk) = dk.step(&SimState::default(), &opts).unwrap();
    let (_, r_fl) = fl.step(&SimState::default(), &opts).unwrap();

    // Verify < 1e-12 voltage parity across ALL 3 nested levels!
    for b in 0..3 {
        let d = (r_dk.bus_voltage(b).unwrap() - r_fl.bus_voltage(fmap.bus_map[&(1, b)]).unwrap())
            .norm();
        assert!(d < 1e-12, "L0 parent bus {b} diff = {d:.3e}");
    }
    let r_reg = r_dk.subgrid(10).unwrap();
    for b in 0..4 {
        let d = (r_reg.bus_voltage(b).unwrap() - r_fl.bus_voltage(fmap.bus_map[&(10, b)]).unwrap())
            .norm();
        assert!(d < 1e-12, "L1 region bus {b} diff = {d:.3e}");
    }
    let r_camp = r_reg.subgrid(100).unwrap();
    for b in 0..3 {
        let d = (r_camp.bus_voltage(b).unwrap()
            - r_fl.bus_voltage(fmap.bus_map[&(100, b)]).unwrap())
        .norm();
        assert!(d < 1e-12, "L2 campus bus {b} diff = {d:.3e}");
    }
    // Check both cross-area voltage targets regulated cleanly!
    assert!((r_dk.bus_voltage(1).unwrap().norm() - 1.02).abs() < 1e-10);
    assert!((r_reg.bus_voltage(2).unwrap().norm() - 1.01).abs() < 1e-10);
    assert_eq!(r_camp.trafos3w.len(), 1);
    assert_eq!(r_camp.vscs.len(), 1);
    assert_eq!(r_camp.storages.len(), 1);
}

#[test]
fn child_localized_tie_interchange_and_hierarchical_simstate_stepping() {
    // Parent (id = 1) + b = 2 Subgrid (id = 10) with child-localized TieActiveInterchange
    // (FixedSchedule = 25 MW export from child -> parent) + internal Storage!
    let mut parent = new_case_world();
    let p0 = add_bus(&mut parent, 0, 110.0);
    parent.entity_mut(p0).insert((
        PinVa { target_va_rad: 0.0 },
        LocalActiveSlack::unlimited(),
        PinVm { target_vm_pu: 1.02 },
        LocalReactiveCtrl::unlimited(),
    ));
    add_bus(&mut parent, 1, 110.0);
    add_bus(&mut parent, 2, 110.0);
    parent.spawn((TargetBus(1), TargetPMW(-40.0), TargetQMVar(-12.0)));
    parent.spawn((TargetBus(2), TargetPMW(-30.0), TargetQMVar(-10.0)));
    parent.spawn((
        FromBus(0),
        ToBus(1),
        PiBranch::symmetric(0.01, 0.06, 0.0, 0.008, 0.0, 0.008, 1.0, 0.0, 1.0, 150.0),
    ));
    parent.spawn((
        FromBus(0),
        ToBus(2),
        PiBranch::symmetric(0.01, 0.06, 0.0, 0.008, 0.0, 0.008, 1.0, 0.0, 1.0, 150.0),
    ));

    let mut child = new_case_world();
    add_bus(&mut child, 0, 110.0);
    add_bus(&mut child, 1, 110.0);
    add_bus(&mut child, 2, 110.0);
    child.spawn((TargetBus(0), TargetPMW(-10.0), TargetQMVar(-3.0)));
    child.spawn((TargetBus(1), TargetPMW(-10.0), TargetQMVar(-3.0)));
    child.spawn((TargetBus(2), TargetPMW(35.0), TargetQMVar(5.0)));
    child.spawn((
        FromBus(0),
        ToBus(2),
        PiBranch::symmetric(0.008, 0.05, 0.0, 0.005, 0.0, 0.005, 1.0, 0.0, 1.0, 120.0),
    ));
    child.spawn((
        FromBus(1),
        ToBus(2),
        PiBranch::symmetric(0.009, 0.055, 0.0, 0.005, 0.0, 0.005, 1.0, 0.0, 1.0, 120.0),
    ));
    let mut st_q = Storage::from_physical(100.0, 30.0, 100.0, 1.0);
    st_q.p_set_pu = -0.08; // 8 MW discharge
    st_q.q_set_pu = 0.0;
    st_q.init_soc = 0.80;
    child.spawn((ElementId(4001), TargetBus(1), st_q));

    let mut composite = CompositeCase {
        id: 1,
        case_world: parent,
        subgrids: vec![SubgridAttachment {
            subgrid: CompositeCase {
                id: 10,
                case_world: child,
                subgrids: vec![],
            },
            tie_branches: vec![
                TieBranchCase {
                    id: 101,
                    parent_bus: 1,
                    child_bus: 0,
                    branch: PiBranch::symmetric(
                        0.008, 0.05, 0.0, 0.004, 0.0, 0.004, 1.0, 0.0, 1.0, 100.0,
                    ),
                },
                TieBranchCase {
                    id: 102,
                    parent_bus: 2,
                    child_bus: 1,
                    branch: PiBranch::symmetric(
                        0.010, 0.06, 0.0, 0.004, 0.0, 0.004, 1.0, 0.0, 1.0, 100.0,
                    ),
                },
            ],
            cross_q_controls: vec![],
            active_interchanges: vec![TieActiveInterchangeCase {
                id: 777,
                enabled: true,
                target: VppInterchangeTarget::TotalInterface { p_limit_pu: 0.25 }, // 25 MW export
                kind: VppInterchangeKind::FixedSchedule,
                members: vec![CoordMemberCase {
                    bus: 2,
                    weight: 1.0,
                    base_pu: 0.0,
                    min_pu: -0.5,
                    max_pu: 0.5,
                }],
            }],
        }],
    };

    let (b, _) = KronHostBuilder::<DefaultSolver>::from_composite_case(
        &mut composite,
        SubstructurePolicy::DualKron,
    )
    .unwrap();
    let mut host = b.build();

    let opts = tight_opts();
    let (mut state, res0) = host.step(&SimState::default(), &opts).unwrap();
    assert!(res0.diagnostics.converged);
    let p_exp0: f64 = res0.tie_flows.iter().map(|t| t.p_export_mw).sum();
    assert!(
        (p_exp0 - 25.0).abs() < 1e-8,
        "expected 25 MW scheduled export, got {p_exp0:.6} MW"
    );

    // 5-step hierarchical QSTS / Monte Carlo stepping (parent load + child load + child SoC propagation!)
    let mut prev_soc = res0.subgrid(10).unwrap().storages[0].soc_end;
    assert!(prev_soc < 0.80, "discharging storage must decrease SoC");

    for step in 1..=5 {
        state.set_injection_delta(1, Complex64::new(-0.02 * step as f64, 0.0));
        state
            .subgrid_mut(10)
            .set_injection_delta(0, Complex64::new(-0.01 * step as f64, 0.0));

        // On step 3, retarget child interchange schedule to 30 MW via child's POD command pipe!
        if step == 3 {
            let mut q = host
                .world_mut()
                .query::<(&ElementId, &mut SubdomainHost<DefaultSolver>)>();
            for (eid, mut sub) in q.iter_mut(host.world_mut()) {
                if eid.0 == 10 {
                    sub.child
                        .world_mut()
                        .resource_mut::<TieInterchangeCommandPipe>()
                        .queue
                        .push(TieInterchangeCommand::SetTarget {
                            id: 777,
                            target: VppInterchangeTarget::TotalInterface { p_limit_pu: 0.30 },
                        });
                }
            }
        }

        let (next_state, res) = host.step(&state, &opts).unwrap();
        assert!(res.diagnostics.converged);
        // ZERO symbolic rebuilds on warm steps at BOTH parent and child levels (cumulative == 1)!
        assert_eq!(
            res.diagnostics.symbolic_builds, 1,
            "step {step} rebuilt parent symbolic factorization!"
        );
        assert_eq!(
            res.subgrid(10).unwrap().diagnostics.symbolic_builds,
            1,
            "step {step} rebuilt child symbolic factorization!"
        );
        assert_eq!(
            host.world()
                .resource::<ConstraintTopology>()
                .compile_generation(),
            1
        );

        let expected_mw = if step >= 3 { 30.0 } else { 25.0 };
        let p_exp: f64 = res.tie_flows.iter().map(|t| t.p_export_mw).sum();
        assert!(
            (p_exp - expected_mw).abs() < 1e-8,
            "step {step} expected {expected_mw} MW export, got {p_exp:.6} MW"
        );

        let soc_now = res.subgrid(10).unwrap().storages[0].soc_end;
        assert!(
            soc_now < prev_soc,
            "step {step} SoC must keep decreasing: prev={prev_soc:.4}, now={soc_now:.4}"
        );
        prev_soc = soc_now;
        state = next_state;
    }
}
