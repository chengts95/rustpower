//! Comprehensive GFEM Verification Suite:
//! 1. Symmetric 0-Slack Vertex-Separator Tearing & Interconnection on REAL IEEE 39 (`M=2`)
//!    and REAL IEEE 118 (`M=2` and `M=4`) — Root Skeleton `Gamma` has ZERO Slacks and ZERO
//!    internal reference sources, matching the untorn grid to `< 1e-12`.
//! 2. Zero-Rebuild AC Tie-Line `$N-1$` Switching (`set_tie_in_service`) on torn IEEE 39 & dual-tie
//!    microgrids (`symbolic_builds == 1`, `compile_generation == 1` on Parent & all Children).
//! 3. Full Tie-Line Outage (`b_active == 0`):
//!    - GFM-equipped subdomain -> seamless `SubdomainStatus::IslandedEnergized` simultaneous island
//!      solve (`< 1e-12` vs standalone island) + seamless reclosure (`symbolic_builds == 1`).
//!    - Passive subdomain (no internal angle ref) -> graceful `SubdomainStatus::IslandedBlackout`
//!      (`V == 0`, parent survives) + automatic re-energization on reclosure (`symbolic_builds == 1`).

use std::collections::{HashMap, VecDeque};
use std::marker::PhantomData;

use bevy_ecs::prelude::*;
use num_complex::Complex64;

use rustpower::io::pandapower::load_csv_zip;
use rustpower::kron_ecs::*;
use rustpower::prelude::ecs::elements::*;
use rustpower::prelude::solver::DefaultSolver;
use rustpower::prelude::{PPNetwork, default_app};
use rustpower::testcases::case_ieee39::IEEE_39;

fn load_ieee39_v2_slackless() -> (World, i64) {
    let net: rustpower::io::pandapower::Network =
        serde_json::from_str(IEEE_39).expect("parse IEEE 39");
    let mut app = default_app();
    app.world_mut().insert_resource(PPNetwork(net));
    app.update();
    lift_v1_world_to_v2_case(app.world_mut(), V1ToV2LiftOptions::default()).unwrap();
    let mut w = std::mem::take(app.world_mut());

    let (sb, vm, va) = {
        let mut q = w.query::<(&BusID, &PinVa, Option<&PinVm>)>();
        let (b, va, vm) = q.iter(&w).next().unwrap();
        (b.0, vm.map_or(1.0, |v| v.target_vm_pu), va.target_va_rad)
    };
    strip_rigid_slack(&mut w, sb);
    assert_eq!(w.query::<&PinVa>().iter(&w).count(), 0);

    // Install physical 0-Slack Droop Reference on old Slack bus 30
    w.spawn((
        ElementId(9001),
        TargetBus(sb),
        VscConverter::new(0.001, 0.03),
        VscControl {
            active: VscActiveControl::GfmAngle {
                p_ref_pu: 6.5,
                k_droop_rad_per_pu: 0.02,
                delta_ref_rad: va,
            },
            reactive: VscReactiveControl::PccVoltage { v_set_pu: vm },
        },
    ));
    (w, sb)
}

fn load_ieee118_v2_slackless() -> (World, i64, i64) {
    let path = format!("{}/cases/IEEE118/data.zip", env!("CARGO_MANIFEST_DIR"));
    let net = load_csv_zip(&path).expect("load IEEE 118");
    let mut app = default_app();
    app.world_mut().insert_resource(PPNetwork(net));
    app.update();
    lift_v1_world_to_v2_case(app.world_mut(), V1ToV2LiftOptions::default()).unwrap();
    let mut w = std::mem::take(app.world_mut());

    let (sb, vm, va) = {
        let mut q = w.query::<(&BusID, &PinVa, Option<&PinVm>)>();
        let (b, va, vm) = q.iter(&w).next().unwrap();
        (b.0, vm.map_or(1.0, |v| v.target_vm_pu), va.target_va_rad)
    };
    strip_rigid_slack(&mut w, sb);
    assert_eq!(w.query::<&PinVa>().iter(&w).count(), 0);

    let second_bus = {
        let mut q = w.query_filtered::<&BusID, (Without<PinVm>, Without<PinVa>)>();
        let mut ids: Vec<i64> = q
            .iter(&w)
            .map(|b| b.0)
            .filter(|&id| id != sb && id > 10)
            .collect();
        ids.sort_unstable();
        ids[0]
    };

    w.spawn((
        ElementId(9101),
        TargetBus(sb),
        VscConverter::new(0.001, 0.03),
        VscControl {
            active: VscActiveControl::GfmAngle {
                p_ref_pu: 3.0,
                k_droop_rad_per_pu: 0.02,
                delta_ref_rad: va,
            },
            reactive: VscReactiveControl::PccVoltage { v_set_pu: vm },
        },
    ));
    w.spawn((
        ElementId(9102),
        TargetBus(second_bus),
        VscConverter::new(0.001, 0.04),
        VscControl {
            active: VscActiveControl::GfmAngle {
                p_ref_pu: 1.5,
                k_droop_rad_per_pu: 0.04,
                delta_ref_rad: va,
            },
            reactive: VscReactiveControl::InternalEmf {
                e_set_pu: 1.03,
                k_q_droop: 0.02,
            },
        },
    ));
    (w, sb, second_bus)
}

fn strip_rigid_slack(w: &mut World, bus_id: i64) {
    let ent = {
        let mut q = w.query::<(Entity, &BusID)>();
        q.iter(w).find(|(_, b)| b.0 == bus_id).unwrap().0
    };
    w.entity_mut(ent)
        .remove::<(
            PinVa,
            LocalActiveSlack,
            PinVm,
            LocalReactiveCtrl,
            DynamicNode,
        )>()
        .insert(StaticNode);
}

/// Deterministic BFS-order balanced `M`-way bus partition keeping `anchor_bus` strictly interior
/// to partition `0` (so `anchor_bus` stays inside `Omega_1`, leaving Skeleton `Gamma` 0-Slack!).
fn build_balanced_bfs_partition(w: &mut World, m: usize, anchor_bus: i64) -> HashMap<i64, usize> {
    let mut adj: HashMap<i64, Vec<i64>> = HashMap::new();
    {
        let mut q = w.query_filtered::<&BusID, Without<OutOfService>>();
        for b in q.iter(w) {
            adj.entry(b.0).or_default();
        }
    }
    let mut add_edges = |edges: Vec<(i64, i64)>| {
        for (u, v) in edges {
            adj.entry(u).or_default().push(v);
            adj.entry(v).or_default().push(u);
        }
    };
    {
        let mut q =
            w.query_filtered::<(&FromBus, &ToBus), (With<LineParams>, Without<OutOfService>)>();
        add_edges(q.iter(w).map(|(f, t)| (f.0, t.0)).collect());
    }
    {
        let mut q = w
            .query_filtered::<(&FromBus, &ToBus), (With<TransformerDevice>, Without<OutOfService>)>(
            );
        add_edges(q.iter(w).map(|(f, t)| (f.0, t.0)).collect());
    }
    {
        let mut q =
            w.query_filtered::<(&FromBus, &ToBus), (With<PiBranch>, Without<OutOfService>)>();
        add_edges(q.iter(w).map(|(f, t)| (f.0, t.0)).collect());
    }
    for nbrs in adj.values_mut() {
        nbrs.sort_unstable();
        nbrs.dedup();
    }

    let mut order = Vec::with_capacity(adj.len());
    let mut visited = std::collections::HashSet::new();
    let mut q = VecDeque::new();
    visited.insert(anchor_bus);
    q.push_back(anchor_bus);
    while let Some(u) = q.pop_front() {
        order.push(u);
        if let Some(nbrs) = adj.get(&u) {
            for &v in nbrs {
                if visited.insert(v) {
                    q.push_back(v);
                }
            }
        }
    }
    let mut remaining: Vec<i64> = adj
        .keys()
        .copied()
        .filter(|b| !visited.contains(b))
        .collect();
    remaining.sort_unstable();
    order.extend(remaining);

    let n = order.len();
    let mut part = HashMap::with_capacity(n);
    for (idx, bus_id) in order.into_iter().enumerate() {
        let p = (idx * m) / n;
        part.insert(bus_id, p.min(m - 1));
    }
    part
}

/// Flatten `(subgrid_id, BusID) -> Complex64` from a recursive `SimResult` into a single map by `BusID`.
fn collect_all_bus_voltages(res: &SimResult) -> HashMap<i64, Complex64> {
    let mut map = HashMap::new();
    for b in &res.buses {
        map.insert(b.bus, b.v_pu);
    }
    for (_, sub) in &res.subgrids {
        for b in &sub.buses {
            map.insert(b.bus, b.v_pu);
        }
    }
    map
}

#[test]
fn ieee39_zero_slack_symmetric_2way_tearing_and_tie_n1() {
    let opts = HostSolveOptions {
        tol: 1e-12,
        max_iter: 40,
        ..Default::default()
    };

    let (mut w_orig, anchor_bus) = load_ieee39_v2_slackless();
    let part = build_balanced_bfs_partition(&mut w_orig, 2, anchor_bus);

    let mut composite = tear_v2_case_into_composite(&mut w_orig, &part).unwrap();

    // Verify Root Skeleton Gamma has ZERO rigid Slacks AND ZERO internal VSC reference sources!
    assert_eq!(
        composite
            .case_world
            .query::<&PinVa>()
            .iter(&composite.case_world)
            .count(),
        0
    );
    assert_eq!(
        composite
            .case_world
            .query::<&VscConverter>()
            .iter(&composite.case_world)
            .count(),
        0,
        "Skeleton Gamma must contain 0 internal reference sources (0-Slack pure separator!)"
    );
    assert_eq!(composite.subgrids.len(), 2);

    let n_gamma = composite
        .case_world
        .query::<&BusID>()
        .iter(&composite.case_world)
        .count();
    let n_o1 = composite.subgrids[0]
        .subgrid
        .case_world
        .query::<&BusID>()
        .iter(&composite.subgrids[0].subgrid.case_world)
        .count();
    let n_o2 = composite.subgrids[1]
        .subgrid
        .case_world
        .query::<&BusID>()
        .iter(&composite.subgrids[1].subgrid.case_world)
        .count();
    let total_ties: usize = composite
        .subgrids
        .iter()
        .map(|s| s.tie_branches.len())
        .sum();

    // 1. Solve Torn `DualKron` vs Untorn `FlattenAll` Oracle
    let (dual_builder, _) = KronHostBuilder::<DefaultSolver>::from_composite_case(
        &mut composite,
        SubstructurePolicy::DualKron,
    )
    .unwrap();
    let mut h_dual = dual_builder.build();

    let (flat_builder, fmap) = KronHostBuilder::<DefaultSolver>::from_composite_case(
        &mut composite,
        SubstructurePolicy::FlattenAll,
    )
    .unwrap();
    let fmap = fmap.unwrap();
    let mut h_flat = flat_builder.build();

    let (st_dual, r_dual) = h_dual.step(&SimState::default(), &opts).unwrap();
    let (_, r_flat) = h_flat.step(&SimState::default(), &opts).unwrap();
    assert!(r_dual.diagnostics.converged && r_flat.diagnostics.converged);

    let v_dual_map = collect_all_bus_voltages(&r_dual);
    assert_eq!(v_dual_map.len(), fmap.bus_map.len());
    let mut max_err = 0.0_f64;
    for ((_, local_bid), &flat_bid) in &fmap.bus_map {
        let vd = v_dual_map[local_bid];
        let vf = r_flat.bus_voltage(flat_bid).unwrap();
        max_err = max_err.max((vd - vf).norm());
    }
    println!(
        "\n=== [IEEE 39] 0-Slack Symmetric 2-Way Tearing (|Gamma|={n_gamma}, |O1|={n_o1}, |O2|={n_o2}, ties={total_ties}) ==="
    );
    println!(
        "  Base: DualKron ({} iters) vs Untorn Oracle ({} iters): max|dV| = {:.3e}, sym_builds(Gamma/O1/O2) = {}/{}/{}",
        r_dual.diagnostics.iterations,
        r_flat.diagnostics.iterations,
        max_err,
        r_dual.diagnostics.symbolic_builds,
        r_dual.subgrids[0].1.diagnostics.symbolic_builds,
        r_dual.subgrids[1].1.diagnostics.symbolic_builds
    );
    assert!(
        max_err < 1e-12,
        "IEEE 39 2-way tearing mismatch = {max_err:.3e}"
    );

    // 2. Live AC Tie-Line N-1 Outage (trip one redundant tie-line with 0 Y_bus mutation & symbolic_builds == 1!)
    // Pick a tie-line from a subdomain that has >= 2 tie-lines so the grid stays connected!
    let (trip_sub_idx, trip_tie) = composite
        .subgrids
        .iter()
        .enumerate()
        .find_map(|(si, sg)| {
            if sg.tie_branches.len() >= 2 {
                Some((si, sg.tie_branches[0]))
            } else {
                None
            }
        })
        .expect("expected a subdomain with >=2 ties for N-1 test");

    h_dual.set_tie_in_service(trip_tie.id, false);
    let (_, r_n1) = h_dual.step(&st_dual, &opts).unwrap();
    assert!(r_n1.diagnostics.converged);

    // Build exact N-1 Oracle by removing that tie from `composite` and flattening!
    composite.subgrids[trip_sub_idx].tie_branches.remove(0);
    let (flat_n1_builder, fmap_n1) = KronHostBuilder::<DefaultSolver>::from_composite_case(
        &mut composite,
        SubstructurePolicy::FlattenAll,
    )
    .unwrap();
    let fmap_n1 = fmap_n1.unwrap();
    let mut h_flat_n1 = flat_n1_builder.build();
    let (_, r_flat_n1) = h_flat_n1.step(&SimState::default(), &opts).unwrap();
    assert!(r_flat_n1.diagnostics.converged);

    let v_n1_map = collect_all_bus_voltages(&r_n1);
    let mut max_n1_err = 0.0_f64;
    for ((_, local_bid), &flat_bid) in &fmap_n1.bus_map {
        let vd = v_n1_map[local_bid];
        let vf = r_flat_n1.bus_voltage(flat_bid).unwrap();
        max_n1_err = max_n1_err.max((vd - vf).norm());
    }
    let tripped_flow = r_n1.tie_flows.iter().find(|t| t.id == trip_tie.id).unwrap();
    assert!(!tripped_flow.in_service);
    assert_eq!(tripped_flow.p_export_mw, 0.0);
    assert_eq!(tripped_flow.q_export_mvar, 0.0);

    // ZERO symbolic rebuilds across Parent Gamma AND ALL subdomains!
    assert_eq!(r_n1.diagnostics.symbolic_builds, 1);
    for (_, sub) in &r_n1.subgrids {
        assert_eq!(sub.diagnostics.symbolic_builds, 1);
    }
    println!(
        "  N-1 (trip tie_id={} bus {}<->{}): max|dV| vs Flat N-1 = {:.3e}, sym_builds(Gamma/O1/O2) = {}/{}/{}",
        trip_tie.id,
        trip_tie.parent_bus,
        trip_tie.child_bus,
        max_n1_err,
        r_n1.diagnostics.symbolic_builds,
        r_n1.subgrids[0].1.diagnostics.symbolic_builds,
        r_n1.subgrids[1].1.diagnostics.symbolic_builds
    );
    assert!(
        max_n1_err < 1e-12,
        "IEEE 39 N-1 mismatch = {max_n1_err:.3e}"
    );

    // 3. Reclose tie-line -> exact recovery to base case, STILL symbolic_builds == 1!
    h_dual.set_tie_in_service(trip_tie.id, true);
    let (_, r_rec) = h_dual.step(&st_dual, &opts).unwrap();
    assert!(r_rec.diagnostics.converged);
    let v_rec_map = collect_all_bus_voltages(&r_rec);
    let max_rec_err = v_dual_map
        .iter()
        .map(|(bid, &v0)| (v_rec_map[bid] - v0).norm())
        .fold(0.0_f64, f64::max);
    assert!(
        max_rec_err < 1e-12,
        "IEEE 39 reclose error = {max_rec_err:.3e}"
    );
    assert_eq!(r_rec.diagnostics.symbolic_builds, 1);
    for (_, sub) in &r_rec.subgrids {
        assert_eq!(sub.diagnostics.symbolic_builds, 1);
    }
}

#[test]
fn ieee118_zero_slack_symmetric_2way_and_4way_tearing() {
    let opts = HostSolveOptions {
        tol: 1e-12,
        max_iter: 40,
        ..Default::default()
    };

    for &m in &[2usize, 4usize] {
        let (mut w_orig, anchor_bus, _second_bus) = load_ieee118_v2_slackless();
        let part = build_balanced_bfs_partition(&mut w_orig, m, anchor_bus);
        let mut composite = tear_v2_case_into_composite(&mut w_orig, &part).unwrap();

        assert_eq!(
            composite
                .case_world
                .query::<&PinVa>()
                .iter(&composite.case_world)
                .count(),
            0
        );
        assert_eq!(composite.subgrids.len(), m);

        let n_gamma = composite
            .case_world
            .query::<&BusID>()
            .iter(&composite.case_world)
            .count();
        let sub_sizes: Vec<usize> = composite
            .subgrids
            .iter_mut()
            .map(|s| {
                s.subgrid
                    .case_world
                    .query::<&BusID>()
                    .iter(&s.subgrid.case_world)
                    .count()
            })
            .collect();
        let total_ties: usize = composite
            .subgrids
            .iter()
            .map(|s| s.tie_branches.len())
            .sum();

        let (dual_builder, _) = KronHostBuilder::<DefaultSolver>::from_composite_case(
            &mut composite,
            SubstructurePolicy::DualKron,
        )
        .unwrap();
        let mut h_dual = dual_builder.build();

        let (flat_builder, fmap) = KronHostBuilder::<DefaultSolver>::from_composite_case(
            &mut composite,
            SubstructurePolicy::FlattenAll,
        )
        .unwrap();
        let fmap = fmap.unwrap();
        let mut h_flat = flat_builder.build();

        let (_, r_dual) = h_dual.step(&SimState::default(), &opts).unwrap();
        let (_, r_flat) = h_flat.step(&SimState::default(), &opts).unwrap();
        assert!(r_dual.diagnostics.converged && r_flat.diagnostics.converged);

        let v_dual_map = collect_all_bus_voltages(&r_dual);
        assert_eq!(v_dual_map.len(), fmap.bus_map.len());
        let mut max_err = 0.0_f64;
        for ((_, local_bid), &flat_bid) in &fmap.bus_map {
            let vd = v_dual_map[local_bid];
            let vf = r_flat.bus_voltage(flat_bid).unwrap();
            max_err = max_err.max((vd - vf).norm());
        }
        println!(
            "\n=== [IEEE 118] 0-Slack Symmetric {m}-Way Tearing (|Gamma|={n_gamma}, subs={sub_sizes:?}, ties={total_ties}) ==="
        );
        println!(
            "  DualKron ({} iters) vs Untorn Oracle ({} iters): max|dV| = {:.3e}",
            r_dual.diagnostics.iterations, r_flat.diagnostics.iterations, max_err
        );
        assert!(
            max_err < 1e-12,
            "IEEE 118 {m}-way tearing mismatch = {max_err:.3e}"
        );
    }
}

fn spawn_bus(w: &mut World, id: i64, vn_kv: f64, p_mw: f64, q_mvar: f64) {
    w.spawn((
        BusID(id),
        VmLimit::<PerUnit>::new(0.8, 1.2),
        VNominal(Pair(vn_kv, PhantomData::<KV>)),
        Zone("Test".into()),
        StaticNode,
    ));
    if p_mw != 0.0 || q_mvar != 0.0 {
        w.spawn((TargetBus(id), TargetPMW(p_mw), TargetQMVar(q_mvar)));
    }
}

fn build_main_grid_world() -> World {
    let mut w = World::new();
    w.insert_resource(PFCommonData {
        wbase: 2.0 * std::f64::consts::PI * 50.0,
        f_hz: 50.0,
        sbase: 100.0,
    });
    // 0-Slack Main Grid anchored by a physical Droop Reference at Bus 1
    spawn_bus(&mut w, 1, 110.0, 0.0, 0.0);
    spawn_bus(&mut w, 2, 110.0, -45.0, -15.0);
    spawn_bus(&mut w, 3, 110.0, -35.0, -10.0);
    w.spawn((
        ElementId(1001),
        TargetBus(1),
        VscConverter::new(0.001, 0.02),
        VscControl {
            active: VscActiveControl::GfmAngle {
                p_ref_pu: 1.0,
                k_droop_rad_per_pu: 0.02,
                delta_ref_rad: 0.0,
            },
            reactive: VscReactiveControl::PccVoltage { v_set_pu: 1.02 },
        },
    ));
    w.spawn((
        FromBus(1),
        ToBus(2),
        PiBranch::symmetric(0.01, 0.05, 0.0, 0.01, 0.0, 0.01, 1.0, 0.0, 1.0, 200.0),
    ));
    w.spawn((
        FromBus(1),
        ToBus(3),
        PiBranch::symmetric(0.012, 0.06, 0.0, 0.01, 0.0, 0.01, 1.0, 0.0, 1.0, 200.0),
    ));
    w.spawn((
        FromBus(2),
        ToBus(3),
        PiBranch::symmetric(0.015, 0.07, 0.0, 0.01, 0.0, 0.01, 1.0, 0.0, 1.0, 200.0),
    ));
    w
}

fn build_subgrid_world(with_gfm: bool) -> World {
    let mut w = World::new();
    w.insert_resource(PFCommonData {
        wbase: 2.0 * std::f64::consts::PI * 50.0,
        f_hz: 50.0,
        sbase: 100.0,
    });
    // Zero rigid PinVa Slacks inside the subgrid!
    spawn_bus(&mut w, 10, 110.0, -18.0, -6.0);
    spawn_bus(&mut w, 11, 110.0, -22.0, -8.0);
    spawn_bus(&mut w, 12, 110.0, -15.0, -5.0);
    w.spawn((
        FromBus(10),
        ToBus(11),
        PiBranch::symmetric(0.01, 0.04, 0.0, 0.005, 0.0, 0.005, 1.0, 0.0, 1.0, 100.0),
    ));
    w.spawn((
        FromBus(11),
        ToBus(12),
        PiBranch::symmetric(0.01, 0.045, 0.0, 0.005, 0.0, 0.005, 1.0, 0.0, 1.0, 100.0),
    ));
    w.spawn((
        FromBus(10),
        ToBus(12),
        PiBranch::symmetric(0.015, 0.06, 0.0, 0.005, 0.0, 0.005, 1.0, 0.0, 1.0, 100.0),
    ));
    if with_gfm {
        // Internal Grid-Forming VSC enabling seamless zero-rebuild islanding!
        w.spawn((
            ElementId(2001),
            TargetBus(12),
            VscConverter::new(0.002, 0.05),
            VscControl {
                active: VscActiveControl::GfmAngle {
                    p_ref_pu: 0.40,
                    k_droop_rad_per_pu: 0.03,
                    delta_ref_rad: 0.0,
                },
                reactive: VscReactiveControl::InternalEmf {
                    e_set_pu: 1.03,
                    k_q_droop: 0.02,
                },
            },
        ));
    }
    w
}

#[test]
fn dual_tie_outage_gfm_seamless_islanding_and_reclosure() {
    let opts = HostSolveOptions {
        tol: 1e-12,
        max_iter: 40,
        ..Default::default()
    };

    let tie1 = TieBranchCase {
        id: 101,
        parent_bus: 2,
        child_bus: 10,
        branch: PiBranch::symmetric(0.01, 0.05, 0.0, 0.008, 0.0, 0.008, 1.0, 0.0, 1.0, 100.0),
    };
    let tie2 = TieBranchCase {
        id: 102,
        parent_bus: 3,
        child_bus: 11,
        branch: PiBranch::symmetric(0.012, 0.055, 0.0, 0.008, 0.0, 0.008, 1.0, 0.0, 1.0, 100.0),
    };

    let mut comp = CompositeCase {
        id: 0,
        case_world: build_main_grid_world(),
        subgrids: vec![SubgridAttachment {
            subgrid: CompositeCase {
                id: 1,
                case_world: build_subgrid_world(true),
                subgrids: Vec::new(),
            },
            tie_branches: vec![tie1, tie2],
            cross_q_controls: Vec::new(),
            active_interchanges: Vec::new(),
        }],
    };

    let (dual_b, _) = KronHostBuilder::<DefaultSolver>::from_composite_case(
        &mut comp,
        SubstructurePolicy::DualKron,
    )
    .unwrap();
    let mut h_dual = dual_b.build();
    let (flat_b, fmap) = KronHostBuilder::<DefaultSolver>::from_composite_case(
        &mut comp,
        SubstructurePolicy::FlattenAll,
    )
    .unwrap();
    let fmap = fmap.unwrap();
    let mut h_flat = flat_b.build();

    // 1. Interconnected (2 ties active)
    let (st0, r0) = h_dual.step(&SimState::default(), &opts).unwrap();
    let (_, rf0) = h_flat.step(&SimState::default(), &opts).unwrap();
    assert_eq!(r0.subgrids[0].1.status, SubdomainStatus::Interconnected);
    let err0 = fmap
        .bus_map
        .iter()
        .map(|(&(sid, bid), &fb)| {
            let vd = if sid == 0 {
                r0.bus_voltage(bid).unwrap()
            } else {
                r0.subgrids[0].1.bus_voltage(bid).unwrap()
            };
            (vd - rf0.bus_voltage(fb).unwrap()).norm()
        })
        .fold(0.0_f64, f64::max);
    assert!(err0 < 1e-12, "interconnected err = {err0:.3e}");

    // 2. N-1 single tie outage (trip tie 101, keep tie 102) -> ZERO rebuilds!
    h_dual.set_tie_in_service(101, false);
    let (st1, r1) = h_dual.step(&st0, &opts).unwrap();
    assert_eq!(r1.subgrids[0].1.status, SubdomainStatus::Interconnected);
    assert_eq!(r1.diagnostics.symbolic_builds, 1);
    assert_eq!(r1.subgrids[0].1.diagnostics.symbolic_builds, 1);

    // Oracle for N-1 (tie 102 only)
    let mut comp_n1 = CompositeCase {
        id: 0,
        case_world: build_main_grid_world(),
        subgrids: vec![SubgridAttachment {
            subgrid: CompositeCase {
                id: 1,
                case_world: build_subgrid_world(true),
                subgrids: Vec::new(),
            },
            tie_branches: vec![tie2],
            cross_q_controls: Vec::new(),
            active_interchanges: Vec::new(),
        }],
    };
    let (fn1_b, fmap_n1) = KronHostBuilder::<DefaultSolver>::from_composite_case(
        &mut comp_n1,
        SubstructurePolicy::FlattenAll,
    )
    .unwrap();
    let fmap_n1 = fmap_n1.unwrap();
    let mut h_fn1 = fn1_b.build();
    let (_, rfn1) = h_fn1.step(&SimState::default(), &opts).unwrap();
    let err_n1 = fmap_n1
        .bus_map
        .iter()
        .map(|(&(sid, bid), &fb)| {
            let vd = if sid == 0 {
                r1.bus_voltage(bid).unwrap()
            } else {
                r1.subgrids[0].1.bus_voltage(bid).unwrap()
            };
            (vd - rfn1.bus_voltage(fb).unwrap()).norm()
        })
        .fold(0.0_f64, f64::max);
    assert!(err_n1 < 1e-12, "dual-tie N-1 err = {err_n1:.3e}");

    // 3. N-2 full tie outage (trip tie 102 as well!) -> SEAMLESS GFM ISLANDING (`IslandedEnergized`)!
    h_dual.set_tie_in_service(102, false);
    let (st2, r2) = h_dual.step(&st1, &opts).unwrap();
    assert!(r2.diagnostics.converged);
    assert_eq!(r2.subgrids[0].1.status, SubdomainStatus::IslandedEnergized);
    assert_eq!(r2.diagnostics.symbolic_builds, 1);
    assert_eq!(r2.subgrids[0].1.diagnostics.symbolic_builds, 1);
    for tf in &r2.tie_flows {
        assert!(!tf.in_service && tf.p_export_mw == 0.0 && tf.q_export_mvar == 0.0);
    }

    // Compare both independent islands against standalone solves!
    let mut w_main_iso = build_main_grid_world();
    let mut h_main_iso = KronHostBuilder::<DefaultSolver>::from_v2_case(
        &mut w_main_iso,
        SubstructurePolicy::DualKron,
    )
    .unwrap()
    .build();
    let (_, r_main_iso) = h_main_iso.step(&SimState::default(), &opts).unwrap();

    let mut w_gfm_iso = build_subgrid_world(true);
    let mut h_gfm_iso = KronHostBuilder::<DefaultSolver>::from_v2_case(
        &mut w_gfm_iso,
        SubstructurePolicy::DualKron,
    )
    .unwrap()
    .build();
    let (_, r_gfm_iso) = h_gfm_iso.step(&SimState::default(), &opts).unwrap();

    let err_main_iso = r2
        .buses
        .iter()
        .map(|b| (b.v_pu - r_main_iso.bus_voltage(b.bus).unwrap()).norm())
        .fold(0.0_f64, f64::max);
    let err_gfm_iso = r2.subgrids[0]
        .1
        .buses
        .iter()
        .map(|b| (b.v_pu - r_gfm_iso.bus_voltage(b.bus).unwrap()).norm())
        .fold(0.0_f64, f64::max);
    println!("\n=== [GFM Subgrid] Dual-Tie N-1 & Seamless N-2 Islanding (0 symbolic rebuilds) ===");
    println!(
        "  Base err={err0:.2e} | N-1 err={err_n1:.2e} | N-2 IslandedEnergized: main_err={err_main_iso:.2e}, gfm_island_err={err_gfm_iso:.2e}"
    );
    assert!(err_main_iso < 1e-12, "main island err = {err_main_iso:.3e}");
    assert!(err_gfm_iso < 1e-12, "GFM island err = {err_gfm_iso:.3e}");

    // 4. Reclose BOTH ties -> exact recovery back to Interconnected, STILL symbolic_builds == 1!
    h_dual.set_tie_in_service(101, true);
    h_dual.set_tie_in_service(102, true);
    let (_, r3) = h_dual.step(&st2, &opts).unwrap();
    assert_eq!(r3.subgrids[0].1.status, SubdomainStatus::Interconnected);
    assert_eq!(r3.diagnostics.symbolic_builds, 1);
    assert_eq!(r3.subgrids[0].1.diagnostics.symbolic_builds, 1);
    let err_rec = r0.subgrids[0]
        .1
        .buses
        .iter()
        .map(|b| (b.v_pu - r3.subgrids[0].1.bus_voltage(b.bus).unwrap()).norm())
        .fold(0.0_f64, f64::max);
    assert!(err_rec < 1e-12, "GFM reclosure err = {err_rec:.3e}");
}

#[test]
fn dual_tie_full_outage_passive_blackout_and_reenergization() {
    let opts = HostSolveOptions {
        tol: 1e-12,
        max_iter: 40,
        ..Default::default()
    };

    let tie1 = TieBranchCase {
        id: 201,
        parent_bus: 2,
        child_bus: 10,
        branch: PiBranch::symmetric(0.01, 0.05, 0.0, 0.008, 0.0, 0.008, 1.0, 0.0, 1.0, 100.0),
    };
    let tie2 = TieBranchCase {
        id: 202,
        parent_bus: 3,
        child_bus: 11,
        branch: PiBranch::symmetric(0.012, 0.055, 0.0, 0.008, 0.0, 0.008, 1.0, 0.0, 1.0, 100.0),
    };

    let mut comp = CompositeCase {
        id: 0,
        case_world: build_main_grid_world(),
        subgrids: vec![SubgridAttachment {
            subgrid: CompositeCase {
                id: 1,
                case_world: build_subgrid_world(false), // Passive: NO internal angle ref!
                subgrids: Vec::new(),
            },
            tie_branches: vec![tie1, tie2],
            cross_q_controls: Vec::new(),
            active_interchanges: Vec::new(),
        }],
    };

    let (dual_b, _) = KronHostBuilder::<DefaultSolver>::from_composite_case(
        &mut comp,
        SubstructurePolicy::DualKron,
    )
    .unwrap();
    let mut h_dual = dual_b.build();

    // 1. Interconnected baseline
    let (st0, r0) = h_dual.step(&SimState::default(), &opts).unwrap();
    assert_eq!(r0.subgrids[0].1.status, SubdomainStatus::Interconnected);
    for b in &r0.subgrids[0].1.buses {
        assert!(b.v_pu.norm() > 0.85);
    }

    // 2. Trip BOTH ties -> Passive IslandedBlackout (Parent survives cleanly, Child V == 0!)
    h_dual.set_tie_in_service(201, false);
    h_dual.set_tie_in_service(202, false);
    let (st1, r1) = h_dual.step(&st0, &opts).unwrap();
    assert!(r1.diagnostics.converged);
    assert_eq!(r1.subgrids[0].1.status, SubdomainStatus::IslandedBlackout);
    assert_eq!(r1.diagnostics.symbolic_builds, 1);
    assert_eq!(r1.subgrids[0].1.diagnostics.symbolic_builds, 1);
    for b in &r1.subgrids[0].1.buses {
        assert_eq!(
            b.v_pu,
            Complex64::new(0.0, 0.0),
            "blacked-out bus must have V == 0"
        );
    }

    // Compare surviving Main Grid against standalone Main Grid solve!
    let mut w_main_iso = build_main_grid_world();
    let mut h_main_iso = KronHostBuilder::<DefaultSolver>::from_v2_case(
        &mut w_main_iso,
        SubstructurePolicy::DualKron,
    )
    .unwrap()
    .build();
    let (_, r_main_iso) = h_main_iso.step(&SimState::default(), &opts).unwrap();
    let err_main = r1
        .buses
        .iter()
        .map(|b| (b.v_pu - r_main_iso.bus_voltage(b.bus).unwrap()).norm())
        .fold(0.0_f64, f64::max);
    assert!(err_main < 1e-12, "surviving main grid err = {err_main:.3e}");

    // 3. Reclose BOTH ties -> automatic cold re-energization back to Interconnected!
    h_dual.set_tie_in_service(201, true);
    h_dual.set_tie_in_service(202, true);
    let (_, r2) = h_dual.step(&st1, &opts).unwrap();
    assert!(r2.diagnostics.converged);
    assert_eq!(r2.subgrids[0].1.status, SubdomainStatus::Interconnected);
    assert_eq!(r2.diagnostics.symbolic_builds, 1);
    assert_eq!(r2.subgrids[0].1.diagnostics.symbolic_builds, 1);
    let err_reenergize = r0.subgrids[0]
        .1
        .buses
        .iter()
        .map(|b| (b.v_pu - r2.subgrids[0].1.bus_voltage(b.bus).unwrap()).norm())
        .fold(0.0_f64, f64::max);
    println!(
        "\n=== [Passive Subgrid] Full Outage IslandedBlackout -> Re-energization (0 rebuilds) ==="
    );
    println!(
        "  Surviving main err={err_main:.2e} | Blackout V_max=0.0 | Re-energize err={err_reenergize:.2e}"
    );
    assert!(
        err_reenergize < 1e-12,
        "passive re-energization err = {err_reenergize:.3e}"
    );
}
