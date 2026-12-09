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
    assert!(rs.converged, "{label} Schur failed: {:?}", rs.error);
    assert!(rg.converged, "{label} Global failed: {:?}", rg.error);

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
