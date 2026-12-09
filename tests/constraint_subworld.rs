use bevy_ecs::prelude::{With, Without};
use nalgebra::DVector;
use num_complex::Complex64;

use rustpower::io::pandapower::load_csv_zip;
use rustpower::kron_ecs::*;
use rustpower::prelude::solver::DefaultSolver;
use rustpower::prelude::{PPNetwork, PowerFlowResult, default_app};
use rustpower::qlim::model::BusQStatus;
use rustpower::testcases::case_ieee39::IEEE_39;

fn load_ieee39_app() -> bevy_app::App {
    let net: rustpower::io::pandapower::Network =
        serde_json::from_str(IEEE_39).expect("parse IEEE 39");
    let mut app = default_app();
    app.world_mut().insert_resource(PPNetwork(net));
    app.update();
    app
}

fn reference_unpermuted_v(app: &bevy_app::App) -> Vec<Complex64> {
    let pf = app.world().resource::<PowerFlowResult>();
    assert!(pf.converged, "reference AC PF must converge");
    pf.v.as_slice().to_vec()
}

/// Build a matched `(Schur, Global)` pair of Constraint-SubWorld `KronHost` instances imported
/// directly from a pandapower `App` (treated strictly as an input DataFrame).
fn build_subworld_pair(
    app: &mut bevy_app::App,
    opts: PandapowerImportOptions,
) -> (KronHost<DefaultSolver>, KronHost<DefaultSolver>) {
    let schur = KronHostBuilder::<DefaultSolver>::from_pandapower_world(app.world_mut(), opts)
        .expect("import Schur ConstraintSubWorld")
        .build();
    let global = KronHostBuilder::<DefaultSolver>::from_pandapower_world(app.world_mut(), opts)
        .expect("import Global ConstraintSubWorld")
        .add_plugin(GlobalAugmentedMatrixPlugin::<DefaultSolver>::default())
        .build();
    (schur, global)
}

fn max_v_diff(a: &DVector<Complex64>, b: &DVector<Complex64>) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).norm())
        .fold(0.0_f64, f64::max)
}

fn solve_pair_and_assert_parity(
    label: &str,
    schur: &mut KronHost<DefaultSolver>,
    global: &mut KronHost<DefaultSolver>,
) -> (HostSolveReport, HostSolveReport) {
    let opts = HostSolveOptions {
        tol: 1e-11,
        max_iter: 30,
        ..Default::default()
    };
    let rs = schur.solve(&opts);
    let rg = global.solve(&opts);
    assert!(
        rs.converged,
        "{label} Schur failed (iter={}, mis={:.3e}): {:?}",
        rs.iterations, rs.max_mismatch, rs.error
    );
    assert!(
        rg.converged,
        "{label} Global failed (iter={}, mis={:.3e}): {:?}",
        rg.iterations, rg.max_mismatch, rg.error
    );
    assert!(
        global.world().resource::<BorderTable>().is_empty(),
        "{label}: Native Global must NEVER route through BorderTable!"
    );
    assert!(
        global
            .world()
            .resource::<CustomBorderRegistry>()
            .entries
            .is_empty(),
        "{label}: Native Global must NEVER reserve CustomBorderRegistry slots!"
    );

    let dv = max_v_diff(&rs.v_orig, &rg.v_orig);
    assert!(
        dv < 1e-11,
        "{label}: Schur vs Global voltage mismatch {dv:.3e}"
    );
    println!(
        "[{label}] Schur(iter={}, k={}, npq={}, npv={}) vs Global-Dyn(iter={}, k={}, npq={}, npv={}) -> max|dV|={dv:.3e}",
        rs.iterations,
        rs.k_max,
        schur.grid().npq,
        schur.grid().npv,
        rg.iterations,
        rg.k_max,
        global.grid().npq,
        global.grid().npv,
    );
    (rs, rg)
}

/// 1. Zero-override Pandapower DataFrame -> Constraint SubWorld -> MatrixCompile parity on IEEE 39 & IEEE 118.
#[test]
fn subworld_dataframe_parity_ieee39_and_ieee118() {
    let mut app39 = load_ieee39_app();
    let v_ref39 = reference_unpermuted_v(&app39);
    let (mut schur39, mut global39) =
        build_subworld_pair(&mut app39, PandapowerImportOptions::default());
    let (rs39, rg39) = solve_pair_and_assert_parity("SubWorld-IEEE39", &mut schur39, &mut global39);
    assert_eq!(
        rs39.k_max, 0,
        "Schur path must keep baseline static pins reduced in J0 (k=0)"
    );
    assert_eq!(
        global39.grid().npv,
        0,
        "Global Dynamic path must put ALL generators into Augmented Region (npv=0)"
    );
    assert_eq!(
        rg39.k_max, 20,
        "IEEE 39 has 10 generator/Slack buses -> 20 augmented (va, vm) ports in Global"
    );
    let dv39 = rs39
        .v_orig
        .iter()
        .zip(v_ref39.iter())
        .map(|(a, b)| (a - b).norm())
        .fold(0.0_f64, f64::max);
    assert!(dv39 < 1e-10, "IEEE 39 ref diff: {dv39:.3e}");

    let zip118 = std::path::Path::new("cases/IEEE118/data.zip");
    if zip118.exists() {
        let net118 = load_csv_zip(zip118.to_str().unwrap()).expect("load IEEE118");
        let mut app118 = default_app();
        app118.world_mut().insert_resource(PPNetwork(net118));
        app118.update();
        let v_ref118 = reference_unpermuted_v(&app118);
        let (mut schur118, mut global118) =
            build_subworld_pair(&mut app118, PandapowerImportOptions::default());
        let (rs118, _) =
            solve_pair_and_assert_parity("SubWorld-IEEE118", &mut schur118, &mut global118);
        assert_eq!(rs118.k_max, 0);
        let dv118 = rs118
            .v_orig
            .iter()
            .zip(v_ref118.iter())
            .map(|(a, b)| (a - b).norm())
            .fold(0.0_f64, f64::max);
        assert!(dv118 < 1e-10, "IEEE 118 ref diff: {dv118:.3e}");
    }
}

/// 2. Legacy PV buses (IEEE 39 Buses 31 & 32) stripped of `PinVm` and driven by ONE external
/// `CoordinatedRvc` augmented-node entity targeting Bus 15 — MatrixCompile automatically moves
/// Buses 31 & 32 into the full-DOF partition without ANY legacy PQ/PV restriction!
#[test]
fn subworld_convert_legacy_pv_buses_to_coordinated_rvc_augmented_node() {
    let mut app = load_ieee39_app();
    let v_target = 1.05;

    // Regulating 70/30 sharing using legacy PV generator buses 31 & 32!
    let (mut schur, mut global) = build_subworld_pair(&mut app, PandapowerImportOptions::default());
    let mut cqs = Vec::new();
    for host in [&mut schur, &mut global] {
        host.clear_bus_voltage_pin(31);
        host.clear_bus_voltage_pin(32);
        let cq = host.spawn_coordinated_rvc(
            15,
            v_target,
            &[(31, 0.70, 0.0, -5.0, 5.0), (32, 0.30, 0.0, -5.0, 5.0)],
            true,
        );
        cqs.push(cq);
    }
    let (rs, _) = solve_pair_and_assert_parity("SubWorld-PV31_32->RVC", &mut schur, &mut global);
    assert_eq!(rs.k_max, 1);
    assert!((rs.v_orig[15].norm() - v_target).abs() < 1e-11);
    let rho_un = schur.world().get::<CoordValue>(cqs[0]).unwrap().value;
    assert!(rho_un > 0.1, "expected positive RVC dispatch, got {rho_un}");

    // Full saturation release on buses 31 & 32
    let q_cap = (0.30 * rho_un) * 0.5;
    let (mut schur_s, mut global_s) =
        build_subworld_pair(&mut app, PandapowerImportOptions::default());
    let mut cqs_s = Vec::new();
    for host in [&mut schur_s, &mut global_s] {
        host.clear_bus_voltage_pin(31);
        host.clear_bus_voltage_pin(32);
        let cq = host.spawn_coordinated_rvc(
            15,
            v_target,
            &[(31, 0.70, 0.0, -5.0, q_cap), (32, 0.30, 0.0, -5.0, q_cap)],
            true,
        );
        cqs_s.push(cq);
    }
    let (rs_sat, _) =
        solve_pair_and_assert_parity("SubWorld-PV31_32->RVC-Sat", &mut schur_s, &mut global_s);
    assert!(rs_sat.v_orig[15].norm() < v_target - 1e-4);
    for (host, cq) in [(&schur_s, cqs_s[0]), (&global_s, cqs_s[1])] {
        let rho = host.world().get::<CoordValue>(cq).unwrap().value;
        assert!((rho - q_cap / 0.30).abs() < 1e-10);
    }
}

/// 3. Completely DELETE legacy Slack Bus 30 and promote PQ Bus 15 to the brand-new sole Slack Bus
/// (and verify that removing ALL angle references triggers `MissingAngleReference` at iter 0!).
#[test]
fn subworld_replace_slack_bus_and_missing_angle_gatekeeper() {
    let mut app = load_ieee39_app();
    let (mut base_s, mut base_g) =
        build_subworld_pair(&mut app, PandapowerImportOptions::default());
    let (base_rep, _) = solve_pair_and_assert_parity("ReplaceSlack-base", &mut base_s, &mut base_g);

    // 3a. Remove Slack 30 completely WITHOUT adding a new angle reference -> MissingAngleReference
    {
        let (mut schur, _) = build_subworld_pair(&mut app, PandapowerImportOptions::default());
        schur.clear_bus_constraints(30);
        let rep = schur.solve(&HostSolveOptions::default());
        assert!(!rep.converged);
        assert_eq!(rep.iterations, 0);
        assert!(
            rep.error
                .as_deref()
                .unwrap_or("")
                .contains("MissingAngleReference"),
            "unexpected error: {:?}",
            rep.error
        );
    }

    // 3b. Delete Slack 30 (injecting its exact baseline P, Q as fixed PQ!), promote PQ Bus 15 to sole Slack!
    let p30_base = base_s
        .world()
        .get::<LocalPReaction>(base_s.bus_entity(30).unwrap())
        .unwrap()
        .value;
    let q30_base = base_s
        .world()
        .get::<LocalQReaction>(base_s.bus_entity(30).unwrap())
        .unwrap()
        .value;

    let (mut schur, mut global) = build_subworld_pair(&mut app, PandapowerImportOptions::default());
    for host in [&mut schur, &mut global] {
        host.clear_bus_constraints(30);
        host.bus_nodal_base_mut(30).s_fixed_pu += Complex64::new(p30_base, q30_base);
        host.pin_bus_slack(15, base_rep.v_orig[15].norm(), base_rep.v_orig[15].arg());
    }
    let (rs, _) = solve_pair_and_assert_parity("SubWorld-Slack30->15", &mut schur, &mut global);
    assert_eq!(rs.k_max, 0);
    // Exact same physical operating point recovered with Bus 15 as sole Slack!
    let dv = max_v_diff(&rs.v_orig, &base_rep.v_orig);
    assert!(
        dv < 1e-11,
        "replacing Slack 30 -> 15 must recover exact voltages, got max|dV|={dv:.3e}"
    );
    for host in [&schur, &global] {
        let p15 = host
            .world()
            .get::<LocalPReaction>(host.bus_entity(15).unwrap())
            .unwrap()
            .value;
        let q15 = host
            .world()
            .get::<LocalQReaction>(host.bus_entity(15).unwrap())
            .unwrap()
            .value;
        assert!(p15.abs() < 1e-10, "p15={p15:.3e}");
        assert!(q15.abs() < 1e-10, "q15={q15:.3e}");
    }
}

/// 4. 3-Slack solution-reinjection oracle with automatic static dimension reduction (`k_max == 0`!)
/// plus exact zero incremental `LocalPReaction` / `LocalQReaction` on every statically reduced Slack!
#[test]
fn subworld_multi_slack_static_dimension_reduction_zero_border() {
    let mut app = load_ieee39_app();
    let (mut base_s, mut base_g) =
        build_subworld_pair(&mut app, PandapowerImportOptions::default());
    let (base_rep, _) = solve_pair_and_assert_parity("MultiSlack-base", &mut base_s, &mut base_g);

    let (mut schur, mut global) = build_subworld_pair(&mut app, PandapowerImportOptions::default());
    for host in [&mut schur, &mut global] {
        host.pin_bus_slack(3, base_rep.v_orig[3].norm(), base_rep.v_orig[3].arg());
        host.pin_bus_slack(15, base_rep.v_orig[15].norm(), base_rep.v_orig[15].arg());
        host.pin_pq_voltage(22, base_rep.v_orig[22].norm());
    }
    let (rs, rg) = solve_pair_and_assert_parity("SubWorld-3Slack-Reduced", &mut schur, &mut global);
    // Schur: all 3 unbounded fixed-angle Slacks + Bus 22 voltage pin reduced statically into J_0!
    // Global Dynamic: npv == 0, all 13 controlled/generator buses live cleanly in Augmented Region!
    assert_eq!(rs.k_max, 0);
    assert_eq!(schur.grid().n_host - schur.grid().n_active(), 3);
    assert_eq!(global.grid().npv, 0);
    assert_eq!(rg.k_max, 26);

    let dv = max_v_diff(&rs.v_orig, &base_rep.v_orig);
    assert!(dv < 1e-11, "3-slack static reduction max|dV|={dv:.3e}");

    for host in [&schur, &global] {
        for b in [3usize, 15] {
            let e = host.bus_entity(b).unwrap();
            assert!(host.world().get::<LocalPReaction>(e).unwrap().value.abs() < 1e-10);
            assert!(host.world().get::<LocalQReaction>(e).unwrap().value.abs() < 1e-10);
        }
        let e22 = host.bus_entity(22).unwrap();
        assert!(host.world().get::<LocalQReaction>(e22).unwrap().value.abs() < 1e-10);
    }
}

/// 5. Bounded Slack Bus 30 `Q_lim` (`Vtheta -> Qtheta`) AND bounded 2nd Slack Bus 15 `P_lim`
/// configured purely via local Bus components (`LocalReactiveCtrl::bounded` / `LocalActiveSlack::bounded`).
#[test]
fn subworld_bounded_slack_q_lim_and_second_slack_p_lim() {
    let mut app = load_ieee39_app();
    let (mut base_s, mut base_g) =
        build_subworld_pair(&mut app, PandapowerImportOptions::default());
    let (base_rep, _) = solve_pair_and_assert_parity("Bounded-base", &mut base_s, &mut base_g);
    let q30_un = base_s
        .world()
        .get::<LocalQReaction>(base_s.bus_entity(30).unwrap())
        .unwrap()
        .value;
    assert!(q30_un > 0.5);

    // 5a. Slack Bus 30 hits Q_max via LocalReactiveCtrl::bounded -> MatrixCompile auto-spawns MeshedPvSpec!
    let q_cap = q30_un * 0.5;
    let (mut schur_q, mut global_q) =
        build_subworld_pair(&mut app, PandapowerImportOptions::default());
    for host in [&mut schur_q, &mut global_q] {
        host.set_pq_local_reactive(30, 0.982, LocalReactiveCtrl::bounded(0.0, -5.0, q_cap));
    }
    let (rq, _) = solve_pair_and_assert_parity("SubWorld-Slack30Qlim", &mut schur_q, &mut global_q);
    assert!(rq.v_orig[30].norm() < 0.982 - 1e-4);
    assert!(rq.v_orig[30].arg().abs() < 1e-12);
    for host in [&mut schur_q, &mut global_q] {
        let q30 = host
            .world()
            .get::<LocalQReaction>(host.bus_entity(30).unwrap())
            .unwrap()
            .value;
        assert!((q30 - q_cap).abs() < 1e-10, "q30={q30}, cap={q_cap}");
        assert_eq!(collect_bus_status(host.world_mut())[30], BusQStatus::QMax);
    }

    // 5b. 2nd Slack Bus 15 hits P_max via LocalActiveSlack::bounded (while Bus 30 holds theta_30 == 0)
    let target_va_15 = base_rep.v_orig[15].arg() + 3.0_f64.to_radians();
    let p_cap = 0.50;
    let (mut schur_p, mut global_p) =
        build_subworld_pair(&mut app, PandapowerImportOptions::default());
    for host in [&mut schur_p, &mut global_p] {
        host.set_local_active_slack(
            15,
            target_va_15,
            LocalActiveSlack::bounded(0.0, -5.0, p_cap),
        );
        host.pin_pq_voltage(15, 1.03);
    }
    let (rp, _) = solve_pair_and_assert_parity("SubWorld-Slack15Plim", &mut schur_p, &mut global_p);
    assert!(rp.v_orig[15].arg() < target_va_15 - 1e-4);
    assert!(rp.v_orig[30].arg().abs() < 1e-12);
    for host in [&schur_p, &global_p] {
        let p15 = host
            .world()
            .get::<LocalPReaction>(host.bus_entity(15).unwrap())
            .unwrap()
            .value;
        assert!((p15 - p_cap).abs() < 1e-10);
    }
}

/// 6. Replace Bus 30's local `PinVa` with ONE external `DistributedSlack` augmented-node entity
/// + ref-bus `P_max` redistribution + simultaneous Slack 30 `Q_lim` via `LocalReactiveCtrl::bounded`,
/// AND test live consecutive re-compilation across mutations on the SAME `KronHost`!
#[test]
fn subworld_distributed_slack_coupled_q_lim_and_live_recompilation() {
    let mut app = load_ieee39_app();
    let (mut schur, mut global) = build_subworld_pair(&mut app, PandapowerImportOptions::default());

    // Solve 1: baseline
    solve_pair_and_assert_parity("Live-Step1-Base", &mut schur, &mut global);
    let p30_0 = schur
        .world()
        .get::<LocalPReaction>(schur.bus_entity(30).unwrap())
        .unwrap()
        .value;
    let q30_0 = schur
        .world()
        .get::<LocalQReaction>(schur.bus_entity(30).unwrap())
        .unwrap()
        .value;
    let fp_after_1 = schur
        .world()
        .resource::<ConstraintTopology>()
        .last_fingerprint();

    // Solve 2: unchanged re-solve skips recompilation (identical fingerprint!)
    solve_pair_and_assert_parity("Live-Step2-Unchanged", &mut schur, &mut global);
    assert_eq!(
        schur
            .world()
            .resource::<ConstraintTopology>()
            .last_fingerprint(),
        fp_after_1
    );

    // Solve 3: mutate IN-PLACE on the SAME hosts -> +1.5 p.u. load at Bus 3, replace Bus 30 local
    // PinVa with external DistributedSlack (50/30/20, ref capped at +0.30) + Slack 30 Q_lim!
    let q_cap = q30_0 * 0.5;
    let mut coords = Vec::new();
    for host in [&mut schur, &mut global] {
        host.bus_nodal_base_mut(3).s_fixed_pu.re -= 1.5;
        host.clear_bus_angle_pin(30);
        host.set_pq_local_reactive(30, 0.982, LocalReactiveCtrl::bounded(0.0, -5.0, q_cap));
        let ds = host.spawn_distributed_slack_with_angle(
            30,
            0.0,
            &[
                (30, 0.50, p30_0, -10.0, p30_0 + 0.30),
                (31, 0.30, 0.0, -10.0, 10.0),
                (32, 0.20, 0.0, -10.0, 10.0),
            ],
            true,
        );
        coords.push(ds);
    }
    let (r3, _) =
        solve_pair_and_assert_parity("Live-Step3-DistSlack+Qlim", &mut schur, &mut global);
    assert!(r3.v_orig[30].arg().abs() < 1e-12);
    assert!(r3.v_orig[30].norm() < 0.982 - 1e-4);

    for (host, ds) in [(&schur, coords[0]), (&global, coords[1])] {
        let rho = host.world().get::<CoordValue>(ds).unwrap().value;
        let dp30 = (0.50 * rho).min(0.30);
        let dp31 = 0.30 * rho;
        let dp32 = 0.20 * rho;
        assert!((dp30 - 0.30).abs() < 1e-11);
        assert!((dp31 / (dp31 + dp32) - 0.60).abs() < 1e-11);
        assert!((dp32 / (dp31 + dp32) - 0.40).abs() < 1e-11);

        let q30 = host
            .world()
            .get::<LocalQReaction>(host.bus_entity(30).unwrap())
            .unwrap()
            .value;
        assert!((q30 - q_cap).abs() < 1e-10);
    }
}

/// 7. Per-entity `StaticNode` vs `DynamicNode` ECS Archetype tags (zero global policy enum!):
/// Freeze 7 unbounded generator buses (`29, 33..=38`) with `mark_bus_static` so they land in the
/// real `StaticPv` table (`npv = 7`), while Buses 30, 31, 32 remain `DynamicNode`s in the Global
/// Augmented Region — plus verify pure `Query` gatekeepers reject conflicting tags & static limits!
#[test]
fn subworld_static_and_dynamic_node_archetype_tags_preserve_static_pv() {
    let mut app = load_ieee39_app();
    let (mut base_s, mut base_g) =
        build_subworld_pair(&mut app, PandapowerImportOptions::default());
    solve_pair_and_assert_parity("StaticTag-base", &mut base_s, &mut base_g);
    let q30_un = base_s
        .world()
        .get::<LocalQReaction>(base_s.bus_entity(30).unwrap())
        .unwrap()
        .value;
    let q_cap = q30_un * 0.5;

    let mut schur = KronHostBuilder::<DefaultSolver>::from_pandapower_world(
        app.world_mut(),
        PandapowerImportOptions::default(),
    )
    .unwrap()
    .build();
    let mut global_all_dyn = KronHostBuilder::<DefaultSolver>::from_pandapower_world(
        app.world_mut(),
        PandapowerImportOptions::default(),
    )
    .unwrap()
    .add_plugin(GlobalAugmentedMatrixPlugin::<DefaultSolver>::default())
    .build();
    let mut global_mixed = KronHostBuilder::<DefaultSolver>::from_pandapower_world(
        app.world_mut(),
        PandapowerImportOptions::default(),
    )
    .unwrap()
    .add_plugin(GlobalAugmentedMatrixPlugin::<DefaultSolver>::default())
    .build();

    for host in [&mut schur, &mut global_all_dyn, &mut global_mixed] {
        host.set_pq_local_reactive(30, 0.982, LocalReactiveCtrl::bounded(0.0, -5.0, q_cap));
        host.clear_bus_voltage_pin(31);
        host.clear_bus_voltage_pin(32);
        host.spawn_coordinated_rvc(
            15,
            1.05,
            &[(31, 0.70, 0.0, -5.0, 5.0), (32, 0.30, 0.0, -5.0, 5.0)],
            true,
        );
    }

    // Freeze the other 7 unbounded generator buses directly via the `StaticNode` ECS Tag!
    let other_gens: Vec<usize> = {
        let mut q = global_mixed
            .world_mut()
            .query_filtered::<&HostOrigBus, (With<PinVm>, Without<PinVa>)>();
        q.iter(global_mixed.world()).map(|b| b.0).collect()
    };
    assert_eq!(other_gens.len(), 7);
    for b in other_gens {
        global_mixed.mark_bus_static(b);
    }

    let (rs, _) =
        solve_pair_and_assert_parity("StaticTag-vs-AllDyn", &mut schur, &mut global_all_dyn);
    let (_, rg_mix) =
        solve_pair_and_assert_parity("StaticTag-vs-Schur", &mut schur, &mut global_mixed);

    // 7 `StaticNode` generators compile into real `StaticPv` (`npv == 7`), while only `DynamicNode`s 30/31/32 are augmented!
    assert_eq!(global_mixed.grid().npv, 7);
    assert_eq!(global_all_dyn.grid().npv, 0);
    assert_eq!(rg_mix.k_max, 7); // 3 DynamicNode buses * 2 + 1 CoordinatedRvc = 7
    assert!(max_v_diff(&rs.v_orig, &rg_mix.v_orig) < 1e-12);

    // Verify pure ECS `Query` gatekeepers reject:
    // (a) simultaneous `StaticNode` + `DynamicNode` on one bus -> `ConflictingNodeClass`
    // (b) bounded `LocalReactiveCtrl` on a `StaticNode` -> `StaticNodeDynamicLimitConflict`
    let e30 = global_mixed.bus_entity(30).unwrap();
    global_mixed.world_mut().entity_mut(e30).insert(StaticNode);
    let bad1 = global_mixed.solve(&HostSolveOptions::default());
    assert!(!bad1.converged && bad1.iterations == 0);
    assert!(
        bad1.error
            .as_deref()
            .unwrap_or("")
            .contains("ConflictingNodeClass")
    );

    global_mixed.mark_bus_static(30); // removes DynamicNode, leaving bounded Q_lim on StaticNode
    let bad2 = global_mixed.solve(&HostSolveOptions::default());
    assert!(!bad2.converged && bad2.iterations == 0);
    assert!(
        bad2.error
            .as_deref()
            .unwrap_or("")
            .contains("StaticNodeDynamicLimitConflict")
    );
}

/// 8. Unified EMT-style zero-Slack-bus case in ONE `ConstraintSubWorld`:
/// - Legacy Slack Bus 30 DELETED (zero synchronous Slack bus anywhere!)
/// - Grid-Forming (GFM) VSC at Bus 30 stabilizes the 100% slackless grid
/// - Grid-Following (GFL) VSC at Bus 5 regulates PCC voltage `|V_5| = 1.02 p.u.` (with hardware circle + DC envelope)
/// - BESS Storage element at Bus 12 runs IEEE 1547 Volt-VAR droop
/// - External `CoordinatedRvc` augmented node drives former PV buses 31 & 32 to hold `|V_15| = 1.04 p.u.`
/// Verified to machine precision across On-Demand Schur and Global-Dynamic (`npv = 0`)!
#[test]
fn subworld_emt_unified_gfm_slackless_vsc_storage_and_rvc() {
    let mut app = load_ieee39_app();

    let mut schur = KronHostBuilder::<DefaultSolver>::from_pandapower_world(
        app.world_mut(),
        PandapowerImportOptions::default(),
    )
    .unwrap()
    .add_plugin(VscPlugin::default())
    .add_plugin(StoragePlugin)
    .build();
    let mut global = KronHostBuilder::<DefaultSolver>::from_pandapower_world(
        app.world_mut(),
        PandapowerImportOptions::default(),
    )
    .unwrap()
    .add_plugin(VscPlugin::default())
    .add_plugin(StoragePlugin)
    .add_plugin(GlobalAugmentedMatrixPlugin::<DefaultSolver>::default())
    .build();

    // 600 MVA utility-scale GFM station on 100 MVA system base (X_f ~ 0.10 * 100/600 ~ 0.015 p.u.)
    let gfm_conv = VscConverter {
        in_service: true,
        r_pu: 0.001,
        x_pu: 0.015,
        b_filter_pu: 0.0,
        r_loss_pu: 0.0,
        p_loss_0_pu: 0.0,
        v_dc_pu: 1.0,
    };
    let gfm_ctrl = VscControl {
        active: VscActiveControl::GfmAngle {
            p_ref_pu: 5.2,
            k_droop_rad_per_pu: 0.01,
            delta_ref_rad: 0.0,
        },
        reactive: VscReactiveControl::InternalEmf {
            e_set_pu: 1.06,
            k_q_droop: 0.005,
        },
    };
    let gfl_conv = VscConverter {
        in_service: true,
        r_pu: 0.005,
        x_pu: 0.08,
        b_filter_pu: 0.0,
        r_loss_pu: 0.002,
        p_loss_0_pu: 0.001,
        v_dc_pu: 1.0,
    };
    let gfl_ctrl = VscControl {
        active: VscActiveControl::AcPower { p_inj_pu: 0.5 },
        reactive: VscReactiveControl::PccVoltage { v_set_pu: 1.015 },
    };
    let gfl_valve = VscValveLimits {
        i_max_pu: 2.5,
        e_max_pu: f64::INFINITY,
        priority: VscPriority::ActiveFirst,
    };
    let gfl_dc = VscDcEnvelope {
        p_dc_min_pu: -2.5,
        p_dc_max_pu: 2.5,
    };
    let mut bess = Storage::from_physical(100.0, 100.0, 100.0, 1.0);
    bess.p_set_pu = -0.3;
    bess.volt_var = Some(PiecewiseDroop::ieee1547_volt_var(
        0.92, 0.98, 1.02, 1.08, 0.44, 0.44,
    ));

    let mut gfm_ents = Vec::new();
    for host in [&mut schur, &mut global] {
        // Delete legacy Slack Bus 30 completely -> 0 synchronous Slack buses in the entire grid!
        host.clear_bus_constraints(30);
        let gfm_e = host.spawn_vsc_on_bus(30, gfm_conv, gfm_ctrl, None, None);
        gfm_ents.push(gfm_e);
        host.spawn_vsc_on_bus(5, gfl_conv, gfl_ctrl, Some(gfl_valve), Some(gfl_dc));
        host.spawn_storage_on_bus(12, bess, StorageState::with_soc(0.5));
        host.clear_bus_voltage_pin(31);
        host.clear_bus_voltage_pin(32);
        host.spawn_coordinated_rvc(
            15,
            1.04,
            &[(31, 0.70, 0.0, -5.0, 5.0), (32, 0.30, 0.0, -5.0, 5.0)],
            true,
        );
    }

    let (rs, _) = solve_pair_and_assert_parity("EMT-Unified-SlacklessGFM", &mut schur, &mut global);
    assert_eq!(schur.grid().n_host - schur.grid().n_active(), 0); // ZERO synchronous Slack bus!
    assert_eq!(global.grid().npv, 0);
    assert!((rs.v_orig[5].norm() - 1.015).abs() < 1e-11);
    assert!((rs.v_orig[15].norm() - 1.04).abs() < 1e-11);
    let gfm_p = schur
        .world()
        .get::<VscState>(gfm_ents[0])
        .unwrap()
        .p_ac_inj_pu;
    assert!(
        gfm_p > 1.0,
        "GFM VSC must pick up system slack, got {gfm_p}"
    );

    // Verify SolverValidate catches VSC PccVoltage colliding with a local PinVm on the same bus!
    let mut bad = KronHostBuilder::<DefaultSolver>::from_pandapower_world(
        app.world_mut(),
        PandapowerImportOptions::default(),
    )
    .unwrap()
    .add_plugin(VscPlugin::default())
    .build();
    bad.pin_pq_voltage(5, 1.01);
    bad.spawn_vsc_on_bus(5, gfl_conv, gfl_ctrl, Some(gfl_valve), Some(gfl_dc));
    let bad_rep = bad.solve(&HostSolveOptions::default());
    assert!(!bad_rep.converged);
    assert_eq!(bad_rep.iterations, 0);
    assert!(
        bad_rep
            .error
            .as_deref()
            .unwrap_or("")
            .contains("ConflictingReactiveOwnership")
    );
}

/// 9. Pure unconstrained AC power flow (`all StaticNode`: `n_dyn == 0, n_aux == 0`, `k_max == 0`)
///    + strict 5-segment contiguous `PermIdx` layout (`[PQ | PV | StaticSlack | Dynamic | Aux]`)!
#[test]
fn subworld_unconstrained_all_static_and_5segment_perm_idx_layout() {
    // (a) IEEE 39 pure unconstrained AC PF: all buses StaticNode -> n_dyn=0, n_aux=0, k=0!
    let mut app39 = load_ieee39_app();
    let v_ref39 = reference_unpermuted_v(&app39);
    let (mut schur39, mut global39) =
        build_subworld_pair(&mut app39, PandapowerImportOptions::default());
    schur39.mark_all_unbounded_buses_static();
    global39.mark_all_unbounded_buses_static();
    let (rs39, rg39) =
        solve_pair_and_assert_parity("Unconstrained-Static-IEEE39", &mut schur39, &mut global39);
    assert_eq!(global39.grid().npq, 29);
    assert_eq!(global39.grid().npv, 9);
    assert_eq!(global39.grid().n_static_slack, 1);
    assert_eq!(global39.grid().n_dyn, 0);
    assert_eq!(global39.grid().n_aux, 0);
    assert_eq!(global39.grid().n_static_buses(), 39);
    assert_eq!(rg39.k_max, 0);
    assert_eq!(rs39.k_max, 0);
    let ref39_dv = max_v_diff(&rg39.v_orig, &DVector::from_vec(v_ref39));
    assert!(ref39_dv < 1e-10, "IEEE39 static PF diff {ref39_dv:.3e}");

    // (b) IEEE 118 pure unconstrained AC PF: all buses StaticNode -> n_dyn=0, n_aux=0, k=0!
    let net118 = load_csv_zip("cases/IEEE118/data.zip").expect("load IEEE 118");
    let mut app118 = default_app();
    app118.world_mut().insert_resource(PPNetwork(net118));
    app118.update();
    let v_ref118 = reference_unpermuted_v(&app118);
    let (mut schur118, mut global118) =
        build_subworld_pair(&mut app118, PandapowerImportOptions::default());
    schur118.mark_all_unbounded_buses_static();
    global118.mark_all_unbounded_buses_static();
    let (rs118, rg118) = solve_pair_and_assert_parity(
        "Unconstrained-Static-IEEE118",
        &mut schur118,
        &mut global118,
    );
    assert_eq!(global118.grid().n_dyn, 0);
    assert_eq!(global118.grid().n_aux, 0);
    assert_eq!(global118.grid().n_static_buses(), 118);
    assert_eq!(rg118.k_max, 0);
    assert_eq!(rs118.k_max, 0);
    let ref118_dv = max_v_diff(&rg118.v_orig, &DVector::from_vec(v_ref118));
    assert!(ref118_dv < 1e-10, "IEEE118 static PF diff {ref118_dv:.3e}");

    // (c) Verify strict 5-segment contiguous layout `[PQ | PV | StaticSlack | Dynamic | Aux]`
    //     on IEEE 39: Bus 30 = StaticSlack, 7 gens = StaticPV, Buses 31 & 32 = DynamicNode + 1 CoordinatedRvc Aux!
    let mut g5 = KronHostBuilder::<DefaultSolver>::from_pandapower_world(
        app39.world_mut(),
        PandapowerImportOptions::default(),
    )
    .unwrap()
    .add_plugin(GlobalAugmentedMatrixPlugin::<DefaultSolver>::default())
    .build();
    g5.mark_all_unbounded_buses_static(); // Bus 30 -> StaticSlack, 9 gens -> StaticPV
    g5.mark_bus_dynamic(31);
    g5.mark_bus_dynamic(32);
    g5.clear_bus_voltage_pin(31);
    g5.clear_bus_voltage_pin(32);
    let rvc_ent = g5.spawn_coordinated_rvc(
        15,
        1.04,
        &[(31, 0.70, 0.0, -5.0, 5.0), (32, 0.30, 0.0, -5.0, 5.0)],
        true,
    );
    let rep = g5.solve(&HostSolveOptions {
        tol: 1e-11,
        max_iter: 30,
        ..Default::default()
    });
    assert!(
        rep.converged,
        "5-segment mixed Global solve failed: {:?}",
        rep.error
    );

    let grid = g5.grid();
    assert_eq!(grid.npq, 29);
    assert_eq!(grid.npv, 7);
    assert_eq!(grid.n_static_slack, 1);
    assert_eq!(grid.n_static_buses(), 37); // [0..29 PQ | 29..36 PV | 36..37 StaticSlack]
    assert_eq!(grid.n_dyn, 2); // [37..39 DynamicNode: buses 31 & 32]
    assert_eq!(grid.n_aux, 1); // [39..40 Aux: CoordinatedRvc]
    assert_eq!(grid.global_mat_dim(), 2 * 29 + 7 + 2 * 2 + 1);

    // StaticSlack (Bus 30) MUST precede DynamicNode (Buses 31, 32) so static & dynamic regions are 100% contiguous!
    let p30 = g5
        .world()
        .get::<PermIdx>(g5.bus_entity(30).unwrap())
        .unwrap()
        .0;
    let p31 = g5
        .world()
        .get::<PermIdx>(g5.bus_entity(31).unwrap())
        .unwrap()
        .0;
    let p32 = g5
        .world()
        .get::<PermIdx>(g5.bus_entity(32).unwrap())
        .unwrap()
        .0;
    let p_rvc = g5.world().get::<PermIdx>(rvc_ent).unwrap().0;
    assert_eq!(p30, 36);
    assert!(grid.is_static_bus(p30));
    assert_eq!(grid.global_va_idx(p30), usize::MAX);
    assert_eq!(grid.global_vm_idx(p30), usize::MAX);
    assert!(grid.is_dynamic_bus(p31) && grid.is_dynamic_bus(p32));
    assert_eq!(p_rvc, 39);
    assert!(grid.is_aux_perm(p_rvc));
    assert_eq!(grid.global_aux_idx(p_rvc), grid.global_mat_dim() - 1);
    assert_eq!(g5.world().resource::<HostState>().z.len(), 1);
}
