//! Localized Recalculation Hierarchy Benchmark on Real IEEE 118 (0-Slack):
//!
//! Compares all three unified GFEM boundary tiers after solving the base case once:
//! - **Tier 0 (`Frozen final V`, Dirichlet)**: Pin boundary buses `Gamma` to base-case converged
//!   voltages `V_Gamma^(0)` (`Z_ext = 0`, infinite-stiffness external grid).
//! - **Tier 1 (`FrozenExternalEquivalent`, Robin/Ward)**: Freeze the 90+-bus external grid's
//!   condensed multi-port Schur tangent `(V_ref, S_ref, dJ_ref)` ONCE via `freeze_subdomain_schur`,
//!   then solve ONLY the ~20-bus local pocket with **0 external KLU factorizations**.
//! - **Tier 2 (`Exact Bidirectional GFEM`)**: Full coupled IEEE 118 solution (`< 1e-12` exact).
//!
//! Also verifies seamless Tier 1 -> Tier 2 adaptive thawing (`unfreeze_subdomain`) back to `< 1e-12`
//! and measures 200-scenario local Monte Carlo throughput (Tier 1 vs Tier 2).

use std::collections::{HashMap, HashSet, VecDeque};
use std::time::Instant;

use bevy_ecs::prelude::*;
use num_complex::Complex64;

use rustpower::io::pandapower::load_csv_zip;
use rustpower::kron_ecs::*;
use rustpower::prelude::ecs::elements::*;
use rustpower::prelude::solver::DefaultSolver;
use rustpower::prelude::{PPNetwork, default_app};

fn load_ieee118_v2_slackless() -> (World, i64) {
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
    let ent = {
        let mut q = w.query::<(Entity, &BusID)>();
        q.iter(&w).find(|(_, b)| b.0 == sb).unwrap().0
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
    assert_eq!(w.query::<&PinVa>().iter(&w).count(), 0);

    // Physical 0-Slack Droop Reference on old Slack bus 68 (inside external grid Omega_ext)
    w.spawn((
        ElementId(9101),
        TargetBus(sb),
        VscConverter::new(0.001, 0.03),
        VscControl {
            active: VscActiveControl::GfmAngle {
                p_ref_pu: 5.0,
                k_droop_rad_per_pu: 0.02,
                delta_ref_rad: va,
            },
            reactive: VscReactiveControl::PccVoltage { v_set_pu: vm },
        },
    ));
    (w, sb)
}

/// Select a compact BFS local study pocket of `local_size` buses starting from `seed_bus`
/// (far from `external_anchor`), returning `bus_partition` where:
/// - local pocket buses are OMITTED (so they stay in Root `Omega_local`),
/// - all remaining external buses are assigned to `0` (Child `id = 1`, `Omega_ext`).
fn build_local_pocket_partition(
    w: &mut World,
    seed_bus: i64,
    local_size: usize,
    external_anchor: i64,
) -> (HashMap<i64, usize>, HashSet<i64>) {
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

    let mut local_set = HashSet::new();
    let mut q = VecDeque::new();
    local_set.insert(seed_bus);
    q.push_back(seed_bus);
    while let Some(u) = q.pop_front() {
        if local_set.len() >= local_size {
            break;
        }
        if let Some(nbrs) = adj.get(&u) {
            for &v in nbrs {
                if v != external_anchor && local_set.len() < local_size && local_set.insert(v) {
                    q.push_back(v);
                }
            }
        }
    }

    let mut part = HashMap::new();
    for &b in adj.keys() {
        if !local_set.contains(&b) {
            part.insert(b, 0usize);
        }
    }
    (part, local_set)
}

#[test]
fn ieee118_tier0_dirichlet_vs_tier1_frozen_schur_vs_tier2_exact() {
    let opts = HostSolveOptions {
        tol: 1e-11,
        max_iter: 40,
        ..Default::default()
    };

    // 1. Tear IEEE 118 into: Root = 20-bus Local Pocket (0 Slacks), Child 1 = 92-bus External Grid!
    let (mut w_orig, anchor_bus) = load_ieee118_v2_slackless();
    let (part, local_set) = build_local_pocket_partition(&mut w_orig, 1, 20, anchor_bus);
    let mut comp_t2 = tear_v2_case_into_composite(&mut w_orig, &part).unwrap();

    // Clone exact same tearing for Tier 1 host & Tier 0 Dirichlet host
    let (mut w_orig_t1, _) = load_ieee118_v2_slackless();
    let mut comp_t1 = tear_v2_case_into_composite(&mut w_orig_t1, &part).unwrap();

    let (mut w_orig_t0, _) = load_ieee118_v2_slackless();
    let mut comp_t0 = tear_v2_case_into_composite(&mut w_orig_t0, &part).unwrap();

    let boundary_buses: HashSet<i64> = comp_t2.subgrids[0]
        .tie_branches
        .iter()
        .map(|t| t.parent_bus)
        .collect();
    let n_local = comp_t2
        .case_world
        .query::<&BusID>()
        .iter(&comp_t2.case_world)
        .count();
    let n_ext = comp_t2.subgrids[0]
        .subgrid
        .case_world
        .query::<&BusID>()
        .iter(&comp_t2.subgrids[0].subgrid.case_world)
        .count();
    let n_ties = comp_t2.subgrids[0].tie_branches.len();

    // Collect purely interior PQ loads inside the 20-bus local pocket (not on pinned boundary buses)
    let interior_loads: Vec<(i64, Complex64)> = {
        let mut map = HashMap::<i64, Complex64>::new();
        let mut q = comp_t2
            .case_world
            .query::<(&TargetBus, Option<&TargetPMW>, Option<&TargetQMVar>)>();
        for (tb, p, qv) in q.iter(&comp_t2.case_world) {
            if boundary_buses.contains(&tb.0) {
                continue;
            }
            let dp = p.map_or(0.0, |v| v.0);
            let dq = qv.map_or(0.0, |v| v.0);
            if dp < 0.0 || dq < 0.0 {
                *map.entry(tb.0).or_insert(Complex64::new(0.0, 0.0)) +=
                    Complex64::new(dp / 100.0, dq / 100.0);
            }
        }
        let mut v: Vec<_> = map.into_iter().collect();
        v.sort_by_key(|x| x.0);
        v
    };
    assert!(!interior_loads.is_empty());

    // Build Tier 2 (Exact) & Tier 1 (will freeze after base case)
    let (b_t2, _) = KronHostBuilder::<DefaultSolver>::from_composite_case(
        &mut comp_t2,
        SubstructurePolicy::DualKron,
    )
    .unwrap();
    let mut h_t2 = b_t2.build();

    let (b_t1, _) = KronHostBuilder::<DefaultSolver>::from_composite_case(
        &mut comp_t1,
        SubstructurePolicy::DualKron,
    )
    .unwrap();
    let mut h_t1 = b_t1.build();

    // Base-case solve (ONCE!)
    let (st_base_t2, r_base_t2) = h_t2.step(&SimState::default(), &opts).unwrap();
    let (st_base_t1, _) = h_t1.step(&SimState::default(), &opts).unwrap();
    assert!(r_base_t2.diagnostics.converged);

    // Freeze external 92-bus grid in Tier 1 ONCE!
    h_t1.freeze_subdomain_schur(1).unwrap();

    // Build Tier 0 (Dirichlet): take ONLY Root `comp_t0.case_world` (no external grid!) and pin
    // every boundary bus `b in Gamma` to its exact converged base-case `final` voltage `V_Gamma^(0)`!
    {
        let w0 = &mut comp_t0.case_world;
        let mut targets = Vec::new();
        {
            let mut q = w0.query::<(Entity, &BusID)>();
            for (ent, bid) in q.iter(w0) {
                if boundary_buses.contains(&bid.0) {
                    let v0 = r_base_t2.bus_voltage(bid.0).unwrap();
                    targets.push((ent, v0));
                }
            }
        }
        for (ent, v0) in targets {
            w0.entity_mut(ent)
                .remove::<(
                    StaticNode,
                    DynamicNode,
                    PinVa,
                    LocalActiveSlack,
                    PinVm,
                    LocalReactiveCtrl,
                )>()
                .insert((
                    StaticNode,
                    PinVa {
                        target_va_rad: v0.arg(),
                    },
                    LocalActiveSlack::unlimited(),
                    PinVm {
                        target_vm_pu: v0.norm(),
                    },
                    LocalReactiveCtrl::unlimited(),
                ));
        }
    }
    let mut h_t0 = KronHostBuilder::<DefaultSolver>::from_v2_case(
        &mut comp_t0.case_world,
        SubstructurePolicy::DualKron,
    )
    .unwrap()
    .build();
    let (st_base_t0, r_base_t0) = h_t0.step(&SimState::default(), &opts).unwrap();
    let base_t0_err = r_base_t2
        .buses
        .iter()
        .map(|b| (b.v_pu - r_base_t0.bus_voltage(b.bus).unwrap()).norm())
        .fold(0.0_f64, f64::max);
    assert!(
        base_t0_err < 1e-11,
        "Dirichlet base-case consistency check failed: {base_t0_err:.3e}"
    );

    println!(
        "\n=== [IEEE 118] Localized Recalculation Tiers (Local={n_local} buses, Ext={n_ext} buses, |Gamma|={}, ties={n_ties}) ===",
        boundary_buses.len()
    );
    println!(
        "  {:>9} | {:>11} | {:>12} | {:>12} | {:>11}",
        "Local ΔP", "max|dV_Γ|", "Tier 0 Err", "Tier 1 Err", "Improvement"
    );

    for &scale in &[0.05_f64, 0.10, 0.25, 0.50, 1.00] {
        let mut s2 = st_base_t2.clone();
        let mut s1 = st_base_t1.clone();
        let mut s0 = st_base_t0.clone();
        let mut total_dp_mw = 0.0;
        for &(bid, s_load) in &interior_loads {
            let delta = s_load * scale;
            total_dp_mw += -delta.re * 100.0;
            s2.set_injection_delta(bid, delta);
            s1.set_injection_delta(bid, delta);
            s0.set_injection_delta(bid, delta);
        }

        let (_, r2) = h_t2.step(&s2, &opts).unwrap();
        let (_, r1) = h_t1.step(&s1, &opts).unwrap();
        let (_, r0) = h_t0.step(&s0, &opts).unwrap();

        let max_dv_gamma = boundary_buses
            .iter()
            .map(|&bid| (r2.bus_voltage(bid).unwrap() - r_base_t2.bus_voltage(bid).unwrap()).norm())
            .fold(0.0_f64, f64::max);
        let err_t0 = r2
            .buses
            .iter()
            .map(|b| (b.v_pu - r0.bus_voltage(b.bus).unwrap()).norm())
            .fold(0.0_f64, f64::max);
        let err_t1 = r2
            .buses
            .iter()
            .map(|b| (b.v_pu - r1.bus_voltage(b.bus).unwrap()).norm())
            .fold(0.0_f64, f64::max);
        let ratio = err_t0 / err_t1.max(1e-16);

        println!(
            "  +{:>6.1}MW | {:>11.3e} | {:>12.3e} | {:>12.3e} | {:>9.1}x",
            total_dp_mw, max_dv_gamma, err_t0, err_t1, ratio
        );

        // Tier 1 (Frozen Schur, O(||dV_Gamma||^2)) MUST crush Tier 0 (Dirichlet, O(||dV_Gamma||))!
        let min_ratio = if scale <= 0.10 { 100.0 } else { 5.0 };
        assert!(
            ratio > min_ratio,
            "scale={scale}: Tier 1 should drastically beat Tier 0 (ratio={ratio:.1}x, min={min_ratio:.1}x)"
        );
        // Zero external symbolic rebuilds!
        assert_eq!(r1.diagnostics.symbolic_builds, 1);
        assert_eq!(r1.subgrids[0].1.diagnostics.symbolic_builds, 1);
    }

    // Verify seamless adaptive thawing (Tier 1 -> Tier 2 exact `< 1e-11`!)
    h_t1.unfreeze_subdomain(1);
    let mut s_big_t2 = st_base_t2.clone();
    let mut s_big_t1 = st_base_t1.clone();
    for &(bid, s_load) in &interior_loads {
        s_big_t2.set_injection_delta(bid, s_load * 1.00);
        s_big_t1.set_injection_delta(bid, s_load * 1.00);
    }
    let (_, r2_big) = h_t2.step(&s_big_t2, &opts).unwrap();
    let (_, r1_thawed) = h_t1.step(&s_big_t1, &opts).unwrap();
    let thawed_err = r2_big
        .buses
        .iter()
        .map(|b| (b.v_pu - r1_thawed.bus_voltage(b.bus).unwrap()).norm())
        .fold(0.0_f64, f64::max);
    assert!(
        thawed_err < 1e-11,
        "adaptive thaw back to Tier 2 must match exact solution (got {thawed_err:.3e})"
    );

    // 200-Scenario Local Monte Carlo Throughput Benchmark: Tier 1 (0 external solves) vs Tier 2 (Full)
    h_t1.freeze_subdomain_schur(1).unwrap();
    let n_scen = 200usize;
    let t_start_t1 = Instant::now();
    for k in 0..n_scen {
        let scale = 0.05 + 0.45 * ((k % 20) as f64 / 19.0);
        let mut s = st_base_t1.clone();
        for &(bid, s_load) in &interior_loads {
            s.set_injection_delta(bid, s_load * scale);
        }
        let (_, r) = h_t1.step(&s, &opts).unwrap();
        assert!(r.diagnostics.converged);
    }
    let ms_t1 = t_start_t1.elapsed().as_secs_f64() * 1e3;

    let t_start_t2 = Instant::now();
    for k in 0..n_scen {
        let scale = 0.05 + 0.45 * ((k % 20) as f64 / 19.0);
        let mut s = st_base_t2.clone();
        for &(bid, s_load) in &interior_loads {
            s.set_injection_delta(bid, s_load * scale);
        }
        let (_, r) = h_t2.step(&s, &opts).unwrap();
        assert!(r.diagnostics.converged);
    }
    let ms_t2 = t_start_t2.elapsed().as_secs_f64() * 1e3;
    let _ = local_set;
    println!(
        "  [Adaptive Thaw Tier 1->2] max|dV| = {thawed_err:.3e} | [200-Scenario MC] Tier 1 = {ms_t1:.2} ms vs Tier 2 = {ms_t2:.2} ms ({:.2}x faster!)",
        ms_t2 / ms_t1
    );
    assert!(ms_t1 < ms_t2, "Tier 1 must be faster than full Tier 2!");
}
