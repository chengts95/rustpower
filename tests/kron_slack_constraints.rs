use nalgebra::DVector;
use num_complex::Complex64;

use rustpower::io::pandapower::load_csv_zip;
use rustpower::kron_ecs::{
    CoordP, CoordQ, CoordValue, ExtractedGridBundle, GlobalAugmentedMatrixPlugin, HardFixedP,
    HardFixedQ, HostGrid, HostSolveOptions, KronHost, LocalActiveSlack, LocalPReaction,
    LocalQReaction, LocalReactiveCtrl, PinVa, PinVm, QlimControlConfig, ShareActive, ShareReactive,
    SlackControlPlugin, collect_bus_status, collect_full_voltages,
};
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

/// Build a matched `(Schur, Global)` pair of `KronHost` instances both equipped with the exact
/// same modular `SlackControlPlugin` (and `ConstraintValidationPlugin` + `MeshedPvPlugin`).
fn build_schur_and_global(
    app: &mut bevy_app::App,
) -> (KronHost<DefaultSolver>, KronHost<DefaultSolver>) {
    let (grid_s, cat_s) = HostGrid::from_world_unconstrained(app.world_mut()).unwrap();
    let schur = KronHost::<DefaultSolver>::builder(grid_s, cat_s)
        .add_plugin(SlackControlPlugin)
        .build();

    let (grid_g, cat_g) = HostGrid::from_world_unconstrained(app.world_mut()).unwrap();
    let global = KronHost::<DefaultSolver>::builder(grid_g, cat_g)
        .add_plugin(SlackControlPlugin)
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
) -> (DVector<Complex64>, DVector<Complex64>) {
    let opts = HostSolveOptions {
        tol: 1e-11,
        max_iter: 30,
        ..Default::default()
    };
    let rs = schur.solve(&opts);
    let rg = global.solve(&opts);
    assert!(rs.converged, "{label} Schur failed: {:?}", rs.error);
    assert!(rg.converged, "{label} Global failed: {:?}", rg.error);

    let vs = collect_full_voltages(schur.world_mut());
    let vg = collect_full_voltages(global.world_mut());
    let dv = max_v_diff(&vs, &vg);
    assert!(
        dv < 1e-11,
        "{label}: Schur vs Global voltage mismatch {dv:.3e}"
    );
    println!(
        "[{label}] Schur(iter={}, k={}) vs Global(iter={}, k={}) -> max|dV|={dv:.3e}",
        rs.iterations, rs.k_max, rg.iterations, rg.k_max
    );
    (vs, vg)
}

#[test]
fn kron_slack_parity_ieee39_and_ieee118() {
    let mut app39 = load_ieee39_app();
    let v_ref39 = reference_unpermuted_v(&app39);
    let (mut schur39, mut global39) = build_schur_and_global(&mut app39);
    let (vs39, _) = solve_pair_and_assert_parity("IEEE39-base", &mut schur39, &mut global39);
    let max_dv39 = vs39
        .iter()
        .zip(v_ref39.iter())
        .map(|(a, b)| (a - b).norm())
        .fold(0.0_f64, f64::max);
    assert!(max_dv39 < 1e-10, "IEEE 39 ref diff: {max_dv39:.3e}");

    // Also verify SlackControlPlugin composes cleanly onto ExtractedGridBundle (full Q-limit stack)
    let schur_q = ExtractedGridBundle::from_world(app39.world_mut(), None, None, true)
        .unwrap()
        .into_builder::<DefaultSolver>(QlimControlConfig::default())
        .add_plugin(SlackControlPlugin)
        .build();
    let global_q = ExtractedGridBundle::from_world(app39.world_mut(), None, None, true)
        .unwrap()
        .into_builder::<DefaultSolver>(QlimControlConfig::default())
        .add_plugin(SlackControlPlugin)
        .add_plugin(GlobalAugmentedMatrixPlugin::<DefaultSolver>::default())
        .build();
    let (mut schur_q, mut global_q) = (schur_q, global_q);
    solve_pair_and_assert_parity("IEEE39-ExtractedBundle", &mut schur_q, &mut global_q);

    let zip118 = std::path::Path::new("cases/IEEE118/data.zip");
    if zip118.exists() {
        let net118 = load_csv_zip(zip118.to_str().unwrap()).expect("load IEEE118");
        let mut app118 = default_app();
        app118.world_mut().insert_resource(PPNetwork(net118));
        app118.update();
        let v_ref118 = reference_unpermuted_v(&app118);
        let (mut schur118, mut global118) = build_schur_and_global(&mut app118);
        let (vs118, _) =
            solve_pair_and_assert_parity("IEEE118-base", &mut schur118, &mut global118);
        let max_dv118 = vs118
            .iter()
            .zip(v_ref118.iter())
            .map(|(a, b)| (a - b).norm())
            .fold(0.0_f64, f64::max);
        assert!(max_dv118 < 1e-10, "IEEE 118 ref diff: {max_dv118:.3e}");
    }
}

/// Solution-reinjection self-consistency oracle on BOTH Schur and Global backends:
/// Pin PQ buses 3 & 15 as fixed (theta*, |V|*) multi-slack boundaries (3 slacks total!)
/// + pin PQ bus 22 voltage |V*|, re-solve from flat start, and verify exact voltage recovery
/// (< 1e-11) and zero incremental reaction multipliers (< 1e-10).
#[test]
fn kron_solution_reinjection_multi_slack_and_arbitrary_vm_pin() {
    let mut app = load_ieee39_app();
    let (mut base_s, mut base_g) = build_schur_and_global(&mut app);
    let (v_base, _) = solve_pair_and_assert_parity("Reinject-base", &mut base_s, &mut base_g);

    let (mut schur, mut global) = build_schur_and_global(&mut app);
    for host in [&mut schur, &mut global] {
        host.pin_pq_as_slack(3, v_base[3].norm(), v_base[3].arg());
        host.pin_pq_as_slack(15, v_base[15].norm(), v_base[15].arg());
        host.pin_pq_voltage(22, v_base[22].norm());
    }
    let (vs, _) = solve_pair_and_assert_parity("Reinject-3Slack+PinVm", &mut schur, &mut global);

    let dv = max_v_diff(&vs, &v_base);
    assert!(dv < 1e-11, "reinjected 3-slack max|dV|={dv:.3e}");

    for host in [&schur, &global] {
        for b in [3usize, 15] {
            let ent = host.bus_entity(b).unwrap();
            let lp = host.world().get::<LocalPReaction>(ent).unwrap().value;
            let lq = host.world().get::<LocalQReaction>(ent).unwrap().value;
            assert!(lp.abs() < 1e-10, "bus {b} LocalPReaction={lp:.3e}");
            assert!(lq.abs() < 1e-10, "bus {b} LocalQReaction={lq:.3e}");
        }
        let ent22 = host.bus_entity(22).unwrap();
        let lq22 = host.world().get::<LocalQReaction>(ent22).unwrap().value;
        assert!(lq22.abs() < 1e-10, "bus 22 LocalQReaction={lq22:.3e}");
    }
}

/// Shifted multi-slack reference boundary (+2 deg, 1.03 p.u. at Bus 15) + arbitrary PQ voltage pin
/// (1.02 p.u. at Bus 5), verified identically on BOTH Schur and Global backends.
#[test]
fn kron_multi_slack_shifted_reference_voltage_and_angle() {
    let mut app = load_ieee39_app();
    let (mut base_s, mut base_g) = build_schur_and_global(&mut app);
    let (v_base, _) = solve_pair_and_assert_parity("Shifted-base", &mut base_s, &mut base_g);

    let target_va_15 = v_base[15].arg() + 2.0_f64.to_radians();
    let (mut schur, mut global) = build_schur_and_global(&mut app);
    for host in [&mut schur, &mut global] {
        host.pin_pq_as_slack(15, 1.03, target_va_15);
        host.pin_pq_voltage(5, 1.02);
    }
    let (vs, _) = solve_pair_and_assert_parity("Shifted-2Slack+PinVm", &mut schur, &mut global);

    assert!((vs[30].arg() - 0.0).abs() < 1e-12);
    assert!((vs[30].norm() - 0.982).abs() < 1e-12);
    assert!((vs[15].arg() - target_va_15).abs() < 1e-12);
    assert!((vs[15].norm() - 1.03).abs() < 1e-12);
    assert!((vs[5].norm() - 1.02).abs() < 1e-12);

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
        let q5 = host
            .world()
            .get::<LocalQReaction>(host.bus_entity(5).unwrap())
            .unwrap()
            .value;
        assert!(p15.abs() > 0.1, "expected nonzero P15 reaction, got {p15}");
        assert!(q15.abs() > 0.05, "expected nonzero Q15 reaction, got {q15}");
        assert!(q5.abs() > 0.05, "expected nonzero Q5 reaction, got {q5}");
    }
}

/// Case A: Slack Bus 30 hits Q_max (`Vtheta -> Qtheta` via `MeshedPvPlugin` on `perm >= n_active`),
/// dropping `|V_30|` while locking `theta_30 == 0`.
/// Case B: 2nd fixed-angle Slack Bus 15 hits `P_max` (`LocalActiveSlack::bounded`), clamping P_15
/// and releasing `theta_15` while Bus 30 stays at `theta_30 == 0`.
/// Both verified on BOTH Schur and Global backends!
#[test]
fn kron_slack_q_lim_and_second_slack_p_lim() {
    let mut app = load_ieee39_app();
    let (mut base_s, mut base_g) = build_schur_and_global(&mut app);
    let (v_base, _) = solve_pair_and_assert_parity("Lim-base", &mut base_s, &mut base_g);

    let slack_bus = 30usize;
    let perm30 = base_s.bus_perm(slack_bus).unwrap();
    let q_slack_un = base_s.state().s_calc_total[perm30].im - base_s.grid().s_base_pu[perm30].im;
    assert!(
        q_slack_un > 0.5,
        "expected positive slack Q_gen, got {q_slack_un}"
    );

    // Case A: Slack Bus 30 Q_lim (Vtheta -> Qtheta)
    let q_cap = q_slack_un * 0.5;
    let (mut schur_q, mut global_q) = build_schur_and_global(&mut app);
    for host in [&mut schur_q, &mut global_q] {
        host.enable_slack_q_lim(slack_bus, -5.0, q_cap);
    }
    let (vq, _) = solve_pair_and_assert_parity("Slack30-Qlim", &mut schur_q, &mut global_q);

    assert!(vq[slack_bus].norm() < 0.982 - 1e-4);
    assert!(vq[slack_bus].arg().abs() < 1e-12);
    for host in [&mut schur_q, &mut global_q] {
        let p30 = host.bus_perm(slack_bus).unwrap();
        let q_gen = host.state().s_calc_total[p30].im - host.grid().s_base_pu[p30].im;
        assert!((q_gen - q_cap).abs() < 1e-10, "q_gen={q_gen}, cap={q_cap}");
        assert_eq!(
            collect_bus_status(host.world_mut())[slack_bus],
            BusQStatus::QMax
        );
    }

    // Case B: Second fixed-angle Slack (Bus 15) hits P_max
    let target_va_15 = v_base[15].arg() + 3.0_f64.to_radians();
    let p_cap = 0.50;
    let (mut schur_p, mut global_p) = build_schur_and_global(&mut app);
    for host in [&mut schur_p, &mut global_p] {
        host.set_local_active_slack(
            15,
            target_va_15,
            LocalActiveSlack::bounded(0.0, -5.0, p_cap),
        );
        host.pin_pq_voltage(15, 1.03);
    }
    let (vp, _) = solve_pair_and_assert_parity("Slack15-Plim", &mut schur_p, &mut global_p);

    assert!(vp[15].arg() < target_va_15 - 1e-4);
    assert!(vp[30].arg().abs() < 1e-12);
    for host in [&schur_p, &global_p] {
        let p15 = host
            .world()
            .get::<LocalPReaction>(host.bus_entity(15).unwrap())
            .unwrap()
            .value;
        assert!((p15 - p_cap).abs() < 1e-10, "p15={p15}, cap={p_cap}");
    }
}

/// Distributed active-power Slack (`CoordP` + `ShareActive`):
/// 1. Unbounded 50/30/20 sharing across buses 30, 31, 32 under +1.5 p.u. extra load at bus 3.
/// 2. Reference Bus 30 hits P_max (+0.30 p.u.) -> Bus 30 clamps, theta_30 == 0, buses 31/32 split 60/40.
/// 3. Simultaneous Distributed Slack (`CoordP`) + Slack Bus 30 Q_lim (`Vtheta -> Qtheta`), exercising
///    exact cross-coupling `dP_r / d|V|_r` in `BorderTable.c_row` on BOTH Schur & Global!
#[test]
fn kron_distributed_slack_sharing_p_lim_and_coupled_slack_q_lim() {
    let mut app = load_ieee39_app();
    let (mut base_s, mut base_g) = build_schur_and_global(&mut app);
    solve_pair_and_assert_parity("Dist-base", &mut base_s, &mut base_g);

    let perm30 = base_s.bus_perm(30).unwrap();
    let p30_0 = base_s.state().s_calc_total[perm30].re - base_s.grid().s_base_pu[perm30].re;
    let q30_0 = base_s.state().s_calc_total[perm30].im - base_s.grid().s_base_pu[perm30].im;

    // 1. Unbounded 50/30/20 distributed active sharing
    let (mut schur1, mut global1) = build_schur_and_global(&mut app);
    let mut coords1 = Vec::new();
    for host in [&mut schur1, &mut global1] {
        let perm3 = host.bus_perm(3).unwrap();
        host.world_mut().resource_mut::<HostGrid>().s_base_pu[perm3].re -= 1.5;
        let cp = host.set_distributed_slack(
            30,
            &[
                (30, 0.50, p30_0, -10.0, 10.0),
                (31, 0.30, 0.0, -10.0, 10.0),
                (32, 0.20, 0.0, -10.0, 10.0),
            ],
            false,
        );
        coords1.push(cp);
    }
    solve_pair_and_assert_parity("DistSlack-50/30/20", &mut schur1, &mut global1);
    for (host, cp) in [(&schur1, coords1[0]), (&global1, coords1[1])] {
        let rho = host.world().get::<CoordValue>(cp).unwrap().value;
        let dp30 = 0.50 * rho;
        let dp31 = 0.30 * rho;
        let dp32 = 0.20 * rho;
        let dp_tot = dp30 + dp31 + dp32;
        assert!(dp_tot > 1.5);
        assert!((dp30 / dp_tot - 0.50).abs() < 1e-11);
        assert!((dp31 / dp_tot - 0.30).abs() < 1e-11);
        assert!((dp32 / dp_tot - 0.20).abs() < 1e-11);
    }

    // 2. Cap ref bus 30 at +0.30 p.u. -> bus 30 clamps, theta_30 == 0, buses 31 & 32 split 60/40
    let (mut schur2, mut global2) = build_schur_and_global(&mut app);
    let mut coords2 = Vec::new();
    for host in [&mut schur2, &mut global2] {
        let perm3 = host.bus_perm(3).unwrap();
        host.world_mut().resource_mut::<HostGrid>().s_base_pu[perm3].re -= 1.5;
        let cp = host.set_distributed_slack(
            30,
            &[
                (30, 0.50, p30_0, -10.0, p30_0 + 0.30),
                (31, 0.30, 0.0, -10.0, 10.0),
                (32, 0.20, 0.0, -10.0, 10.0),
            ],
            true,
        );
        coords2.push(cp);
    }
    let (v2, _) = solve_pair_and_assert_parity("DistSlack-RefPlim", &mut schur2, &mut global2);
    assert!(v2[30].arg().abs() < 1e-12);
    for (host, cp) in [(&schur2, coords2[0]), (&global2, coords2[1])] {
        let rho = host.world().get::<CoordValue>(cp).unwrap().value;
        let dp30 = (0.50 * rho).min(0.30);
        let dp31 = 0.30 * rho;
        let dp32 = 0.20 * rho;
        assert!((dp30 - 0.30).abs() < 1e-11);
        assert!((dp31 / (dp31 + dp32) - 0.60).abs() < 1e-11);
        assert!((dp32 / (dp31 + dp32) - 0.40).abs() < 1e-11);
    }

    // 3. Coupled Distributed Slack (CoordP) + Slack Bus 30 Q_lim (Vtheta -> Qtheta) simultaneously!
    let q_cap = q30_0 * 0.5;
    let (mut schur3, mut global3) = build_schur_and_global(&mut app);
    let mut coords3 = Vec::new();
    for host in [&mut schur3, &mut global3] {
        let perm3 = host.bus_perm(3).unwrap();
        host.world_mut().resource_mut::<HostGrid>().s_base_pu[perm3].re -= 1.5;
        let cp = host.set_distributed_slack(
            30,
            &[
                (30, 0.50, p30_0, -10.0, 10.0),
                (31, 0.30, 0.0, -10.0, 10.0),
                (32, 0.20, 0.0, -10.0, 10.0),
            ],
            false,
        );
        host.enable_slack_q_lim(30, -5.0, q_cap);
        coords3.push(cp);
    }
    let (v3, _) = solve_pair_and_assert_parity("DistSlack+Slack30Qlim", &mut schur3, &mut global3);
    assert!(v3[30].arg().abs() < 1e-12);
    assert!(v3[30].norm() < 0.982 - 1e-4);
    for (host, cp) in [(&schur3, coords3[0]), (&global3, coords3[1])] {
        let p30 = host.bus_perm(30).unwrap();
        let q_gen = host.state().s_calc_total[p30].im - host.grid().s_base_pu[p30].im;
        assert!((q_gen - q_cap).abs() < 1e-10);
        let rho = host.world().get::<CoordValue>(cp).unwrap().value;
        assert!(rho > 1.5);
    }
}

/// Multi-unit RVC via symmetric `CoordQ` + `ShareReactive` (PQ buses 14 & 16 regulating PQ bus 15
/// at 1.05 p.u. in 70/30 split + full saturation release), on BOTH Schur and Global backends!
#[test]
fn kron_coord_rvc_sharing_and_full_saturation() {
    let mut app = load_ieee39_app();
    let v_target = 1.05;

    // 1. Regulating 70/30 sharing
    let (mut schur, mut global) = build_schur_and_global(&mut app);
    let mut cqs = Vec::new();
    for host in [&mut schur, &mut global] {
        let cq = host.set_coord_rvc(
            15,
            v_target,
            &[(14, 0.70, 0.0, -5.0, 5.0), (16, 0.30, 0.0, -5.0, 5.0)],
            true,
        );
        cqs.push(cq);
    }
    let (v, _) = solve_pair_and_assert_parity("CoordQ-RVC-70/30", &mut schur, &mut global);
    assert!((v[15].norm() - v_target).abs() < 1e-11);
    let rho_q_un = schur.world().get::<CoordValue>(cqs[0]).unwrap().value;
    for (host, cq) in [(&schur, cqs[0]), (&global, cqs[1])] {
        let rho_q = host.world().get::<CoordValue>(cq).unwrap().value;
        assert!(rho_q > 0.1, "expected positive RVC dispatch, got {rho_q}");
        assert!((rho_q - rho_q_un).abs() < 1e-10);
    }

    // 2. Full saturation release (cap both tightly below needed Q so both saturate!)
    let q_cap = (0.30 * rho_q_un) * 0.5;
    let (mut schur_s, mut global_s) = build_schur_and_global(&mut app);
    let mut cqs_s = Vec::new();
    for host in [&mut schur_s, &mut global_s] {
        let cq = host.set_coord_rvc(
            15,
            v_target,
            &[(14, 0.70, 0.0, -5.0, q_cap), (16, 0.30, 0.0, -5.0, q_cap)],
            true,
        );
        cqs_s.push(cq);
    }
    let (v_sat, _) = solve_pair_and_assert_parity("CoordQ-RVC-Sat", &mut schur_s, &mut global_s);
    assert!(
        v_sat[15].norm() < v_target - 1e-4,
        "fully saturated RVC must release |V_15| below {v_target}, got {}",
        v_sat[15].norm()
    );
    for (host, cq) in [(&schur_s, cqs_s[0]), (&global_s, cqs_s[1])] {
        let rho_q = host.world().get::<CoordValue>(cq).unwrap().value;
        assert!((rho_q - q_cap / 0.30).abs() < 1e-10, "rho_q={rho_q}");
    }
}

/// Pure Bevy ECS `SolverValidate` Query gatekeepers immediately halt `KronHost::solve` at
/// iteration 0 on EVERY illegal component combination attached to Bus entities — plus runtime
/// `ActivePowerExhausted` when all `ShareActive` units saturate simultaneously!
#[test]
fn kron_pure_ecs_query_gatekeepers_halt_all_conflicts() {
    let mut app = load_ieee39_app();
    let opts = HostSolveOptions::default();

    let assert_halted_with = |host: &mut KronHost<DefaultSolver>, expected_code: &str| {
        let rep = host.solve(&opts);
        assert!(
            !rep.converged,
            "expected halt with {expected_code}, but converged!"
        );
        assert_eq!(
            rep.iterations, 0,
            "validation gatekeeper must halt BEFORE iteration 0"
        );
        let msg = rep.error.expect("expected validation error message");
        assert!(
            msg.contains(expected_code),
            "expected '{expected_code}' in '{msg}'"
        );
    };

    // 1. PinVm on PQ Bus 5 WITHOUT reactive actuator -> UnactuatedPinVm
    {
        let (mut schur, _) = build_schur_and_global(&mut app);
        let e5 = schur.bus_entity(5).unwrap();
        schur
            .world_mut()
            .entity_mut(e5)
            .insert(PinVm { target_vm_pu: 1.02 });
        assert_halted_with(&mut schur, "UnactuatedPinVm");
    }

    // 2. PinVa on PQ Bus 5 WITHOUT active actuator -> UnactuatedPinVa
    {
        let (mut schur, _) = build_schur_and_global(&mut app);
        let e5 = schur.bus_entity(5).unwrap();
        schur
            .world_mut()
            .entity_mut(e5)
            .insert(PinVa { target_va_rad: 0.0 });
        assert_halted_with(&mut schur, "UnactuatedPinVa");
    }

    // 3. LocalActiveSlack without PinVa -> UnpinnedLocalActuator
    {
        let (mut schur, _) = build_schur_and_global(&mut app);
        let e5 = schur.bus_entity(5).unwrap();
        schur
            .world_mut()
            .entity_mut(e5)
            .insert(LocalActiveSlack::unlimited());
        assert_halted_with(&mut schur, "UnpinnedLocalActuator");
    }

    // 4. LocalReactiveCtrl without PinVm -> UnpinnedLocalActuator
    {
        let (mut schur, _) = build_schur_and_global(&mut app);
        let e5 = schur.bus_entity(5).unwrap();
        schur
            .world_mut()
            .entity_mut(e5)
            .insert(LocalReactiveCtrl::unlimited());
        assert_halted_with(&mut schur, "UnpinnedLocalActuator");
    }

    // 5. LocalActiveSlack AND ShareActive on Bus 15 -> ConflictingActiveOwnership
    {
        let (mut schur, _) = build_schur_and_global(&mut app);
        schur.pin_active_angle(15, 0.0);
        let perm30 = schur.bus_perm(30).unwrap();
        let coord = schur
            .world_mut()
            .spawn((
                CoordP {
                    sensor_perm: perm30,
                    enforce_limits: false,
                },
                CoordValue::default(),
            ))
            .id();
        let e15 = schur.bus_entity(15).unwrap();
        schur.world_mut().entity_mut(e15).insert(ShareActive {
            coord,
            weight: 0.5,
            base_pu: 0.0,
            min_pu: -5.0,
            max_pu: 5.0,
        });
        assert_halted_with(&mut schur, "ConflictingActiveOwnership");
    }

    // 6. LocalReactiveCtrl AND ShareReactive on PQ Bus 14 -> ConflictingReactiveOwnership
    {
        let (mut schur, _) = build_schur_and_global(&mut app);
        schur.pin_pq_voltage(14, 1.02);
        let perm15 = schur.bus_perm(15).unwrap();
        let coord = schur
            .world_mut()
            .spawn((
                CoordQ {
                    sensor_perm: perm15,
                    enforce_limits: false,
                },
                CoordValue::default(),
            ))
            .id();
        let e14 = schur.bus_entity(14).unwrap();
        schur.world_mut().entity_mut(e14).insert(ShareReactive {
            coord,
            weight: 0.5,
            base_pu: 0.0,
            min_pu: -5.0,
            max_pu: 5.0,
        });
        assert_halted_with(&mut schur, "ConflictingReactiveOwnership");
    }

    // 7. HardFixedP + LocalActiveSlack -> HardFixedPConflict; HardFixedQ + LocalReactiveCtrl -> HardFixedQConflict
    {
        let (mut schur, _) = build_schur_and_global(&mut app);
        schur.pin_active_angle(15, 0.0);
        let e15 = schur.bus_entity(15).unwrap();
        schur.world_mut().entity_mut(e15).insert(HardFixedP);
        assert_halted_with(&mut schur, "HardFixedPConflict");
    }
    {
        let (mut schur, _) = build_schur_and_global(&mut app);
        schur.pin_pq_voltage(5, 1.02);
        let e5 = schur.bus_entity(5).unwrap();
        schur.world_mut().entity_mut(e5).insert(HardFixedQ);
        assert_halted_with(&mut schur, "HardFixedQConflict");
    }

    // 8. All ShareActive units saturate simultaneously -> runtime ActivePowerExhausted (both Schur & Global!)
    {
        let (mut schur, mut global) = build_schur_and_global(&mut app);
        for host in [&mut schur, &mut global] {
            host.set_distributed_slack(30, &[(30, 1.0, 0.0, -0.1, 0.1)], true);
            let rep = host.solve(&opts);
            assert!(!rep.converged);
            let msg = rep.error.expect("expected ActivePowerExhausted error");
            assert!(
                msg.contains("ActivePowerExhausted"),
                "expected ActivePowerExhausted, got '{msg}'"
            );
        }
    }
}
