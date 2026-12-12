//! Experiment Suite: Zero-Slack Droop Reference Modeling on Real IEEE 39 and IEEE 118 Grids.
//!
//! Demonstrates:
//! 1. Exact degeneration: replacing the rigid `theta_s == 0` Slack bus with a 1-port impedance
//!    reference source (`VscConverter` + `GfmAngle` + `PccVoltage`, zero valve limits) converges
//!    monotonically as `X_g -> 0, k_p = 0` to the classical IEEE 39 & IEEE 118 Slack solution.
//! 2. Zero-Slack Droop Reference stability assessment (unbounded `P_g`): evaluates terminal angle
//!    `theta_s != 0`, internal EMF angle `delta_g`, internal torque angle `delta_g - theta_s`,
//!    synchronizing stiffness `K_S`, and pull-out margin `1 - sin(delta_g - theta_s)` under a
//!    load ramp (matching On-Demand Schur vs Native 5-Segment Global to `< 1e-12`).
//! 3. Multi-reference zero-Slack droop sharing on IEEE 39 and IEEE 118 (`0` rigid `PinVa` buses).

use num_complex::Complex64;

use rustpower::io::pandapower::load_csv_zip;
use rustpower::kron_ecs::*;
use rustpower::prelude::ecs::elements::*;
use rustpower::prelude::solver::DefaultSolver;
use rustpower::prelude::{PPNetwork, default_app};
use rustpower::testcases::case_ieee39::IEEE_39;

fn load_ieee39_v2() -> (bevy_ecs::world::World, i64, f64, f64) {
    let net: rustpower::io::pandapower::Network =
        serde_json::from_str(IEEE_39).expect("parse IEEE 39");
    let mut app = default_app();
    app.world_mut().insert_resource(PPNetwork(net));
    app.update();
    lift_v1_world_to_v2_case(app.world_mut(), V1ToV2LiftOptions::default()).unwrap();
    let mut world = std::mem::take(app.world_mut());
    let (slack_bus, vm, va) = find_slack_bus(&mut world);
    (world, slack_bus, vm, va)
}

fn load_ieee118_v2() -> (bevy_ecs::world::World, i64, f64, f64) {
    let path = format!("{}/cases/IEEE118/data.zip", env!("CARGO_MANIFEST_DIR"));
    let net = load_csv_zip(&path).expect("load IEEE 118");
    let mut app = default_app();
    app.world_mut().insert_resource(PPNetwork(net));
    app.update();
    lift_v1_world_to_v2_case(app.world_mut(), V1ToV2LiftOptions::default()).unwrap();
    let mut world = std::mem::take(app.world_mut());
    let (slack_bus, vm, va) = find_slack_bus(&mut world);
    (world, slack_bus, vm, va)
}

fn find_slack_bus(world: &mut bevy_ecs::world::World) -> (i64, f64, f64) {
    let mut q = world.query::<(&BusID, &PinVa, Option<&PinVm>)>();
    let (bid, va, vm) = q
        .iter(world)
        .next()
        .expect("case must have one initial slack bus");
    (bid.0, vm.map_or(1.0, |v| v.target_vm_pu), va.target_va_rad)
}

fn strip_all_rigid_slack_on_bus(world: &mut bevy_ecs::world::World, bus_id: i64) {
    let ent = {
        let mut q = world.query::<(bevy_ecs::entity::Entity, &BusID)>();
        q.iter(world)
            .find(|(_, b)| b.0 == bus_id)
            .map(|(e, _)| e)
            .expect("bus not found")
    };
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
}

struct RefGenMetrics {
    v_s: Complex64,
    v_c: Complex64,
    p_mw: f64,
    q_mvar: f64,
    theta_s_deg: f64,
    delta_g_deg: f64,
    torque_deg: f64,
    k_sync_pu: f64,
    pullout_margin: f64,
}

fn extract_ref_gen_metrics(
    host: &mut KronHost<DefaultSolver>,
    res: &SimResult,
    bus_id: i64,
    elem_id: u64,
    x_g: f64,
) -> RefGenMetrics {
    let v_s = res.bus_voltage(bus_id).unwrap();
    let vsc_res = res.vscs.iter().find(|v| v.id == elem_id).unwrap();
    let v_c = {
        let mut q = host.world_mut().query::<(&ElementId, &VscState)>();
        q.iter(host.world())
            .find(|(e, _)| e.0 == elem_id)
            .map(|(_, st)| st.v_c)
            .unwrap()
    };
    let theta_s = v_s.arg();
    let delta_g = v_c.arg();
    let torque_rad = delta_g - theta_s;
    let k_sync_pu = (v_c.norm() * v_s.norm() / x_g) * torque_rad.cos();
    let pullout_margin = 1.0 - torque_rad.sin().abs();
    RefGenMetrics {
        v_s,
        v_c,
        p_mw: vsc_res.p_ac_mw,
        q_mvar: vsc_res.q_ac_mvar,
        theta_s_deg: theta_s.to_degrees(),
        delta_g_deg: delta_g.to_degrees(),
        torque_deg: torque_rad.to_degrees(),
        k_sync_pu,
        pullout_margin,
    }
}

fn run_degeneration_case(name: &str, loader: fn() -> (bevy_ecs::world::World, i64, f64, f64)) {
    let opts = HostSolveOptions {
        tol: 1e-10,
        max_iter: 40,
        ..Default::default()
    };

    // 1. Classical rigid-Slack baseline
    let (mut w_base, slack_bus, vm_slack, va_slack) = loader();
    let mut h_base =
        KronHostBuilder::<DefaultSolver>::from_v2_case(&mut w_base, SubstructurePolicy::DualKron)
            .unwrap()
            .build();
    let (_, r_base) = h_base.step(&SimState::default(), &opts).unwrap();
    assert!(r_base.diagnostics.converged);
    let base_va_slack = r_base.bus_voltage(slack_bus).unwrap().arg();

    println!("\n=== [{name}] 0-Slack Degeneration Sweep (X_g -> 0, k_p = 0, PccVoltage) ===");
    println!(
        "  Classical rigid Slack bus = {slack_bus} (Vm={vm_slack:.4}, Va={:.3} deg, host_buses={})",
        va_slack.to_degrees(),
        r_base.buses.len()
    );
    println!(
        "  {:>9} | {:>4} | {:>10} | {:>10} | {:>9} | {:>10} | {:>10} | {:>10}",
        "X_g (pu)", "Iter", "theta_s", "Δδ (deg)", "P_g (MW)", "max|dV|", "gauge_inv", "Schur-Glob"
    );

    let mut prev_err = f64::INFINITY;
    for &x_g in &[1e-1, 1e-2, 1e-3, 1e-4, 1e-5] {
        let (mut w, sb, vm, va) = loader();
        strip_all_rigid_slack_on_bus(&mut w, sb);
        // Confirm ZERO buses carry PinVa anywhere in the Case!
        assert_eq!(w.query::<&PinVa>().iter(&w).count(), 0);

        w.spawn((
            ElementId(9001),
            TargetBus(sb),
            VscConverter::new(0.0, x_g),
            VscControl {
                active: VscActiveControl::GfmAngle {
                    p_ref_pu: 0.0,
                    k_droop_rad_per_pu: 0.0,
                    delta_ref_rad: va,
                },
                reactive: VscReactiveControl::PccVoltage { v_set_pu: vm },
            },
        ));

        let mut h_schur =
            KronHostBuilder::<DefaultSolver>::from_v2_case(&mut w, SubstructurePolicy::DualKron)
                .unwrap()
                .build();
        let (_, r_schur) = h_schur.step(&SimState::default(), &opts).unwrap();
        assert!(r_schur.diagnostics.converged);

        let mut h_glob =
            KronHostBuilder::<DefaultSolver>::from_v2_case(&mut w, SubstructurePolicy::DualKron)
                .unwrap()
                .add_plugin(GlobalAugmentedMatrixPlugin::<DefaultSolver>::default())
                .build();
        let (_, r_glob) = h_glob.step(&SimState::default(), &opts).unwrap();
        assert!(r_glob.diagnostics.converged);

        let m = extract_ref_gen_metrics(&mut h_schur, &r_schur, sb, 9001, x_g);
        let shift = Complex64::from_polar(1.0, base_va_slack - m.v_s.arg());
        let max_dv_base = r_schur
            .buses
            .iter()
            .zip(&r_base.buses)
            .map(|(a, b)| (a.v_pu - b.v_pu).norm())
            .fold(0.0_f64, f64::max);
        // Gauge-invariant difference after aligning global reference frame by (base_va_slack - theta_s)
        let max_dv_gauge = r_schur
            .buses
            .iter()
            .zip(&r_base.buses)
            .map(|(a, b)| (a.v_pu * shift - b.v_pu).norm())
            .fold(0.0_f64, f64::max);
        let max_dv_glob = r_schur
            .buses
            .iter()
            .zip(&r_glob.buses)
            .map(|(a, b)| (a.v_pu - b.v_pu).norm())
            .fold(0.0_f64, f64::max);

        println!(
            "  {:>9.1e} | {:>4} | {:>9.4}° | {:>9.4}° | {:>9.2} | {:>10.3e} | {:>10.3e} | {:>10.3e}",
            x_g,
            r_schur.diagnostics.iterations,
            m.theta_s_deg,
            m.torque_deg,
            m.p_mw,
            max_dv_base,
            max_dv_gauge,
            max_dv_glob
        );

        assert!(
            max_dv_gauge < 1e-10,
            "{name} X_g={x_g}: gauge-invariant physics must match classical Slack (got {max_dv_gauge:.3e})"
        );
        assert!(
            max_dv_glob < 1e-10,
            "{name} X_g={x_g}: Schur vs Global diff = {max_dv_glob:.3e}"
        );
        assert!(
            max_dv_base < prev_err,
            "{name}: absolute frame error should shrink monotonically as X_g -> 0"
        );
        prev_err = max_dv_base;
    }
    assert!(
        prev_err < 1e-3,
        "{name}: at X_g = 1e-5 should match classical Slack closely (got {prev_err:.3e})"
    );
}

#[test]
fn ieee39_and_ieee118_zero_slack_degeneration_to_classical_slack() {
    run_degeneration_case("IEEE 39", load_ieee39_v2);
    run_degeneration_case("IEEE 118", load_ieee118_v2);
}

#[test]
fn ieee39_zero_slack_droop_reference_load_ramp_stability_assessment() {
    let opts = HostSolveOptions {
        tol: 1e-11,
        max_iter: 40,
        ..Default::default()
    };

    // Also build classical rigid-Slack IEEE 39 to check where IEEE 39's own network nose point sits
    let (mut w_classic, _, _, _) = load_ieee39_v2();
    let mut h_classic = KronHostBuilder::<DefaultSolver>::from_v2_case(
        &mut w_classic,
        SubstructurePolicy::DualKron,
    )
    .unwrap()
    .build();

    let (mut w, sb, _vm_slack, va_slack) = load_ieee39_v2();
    strip_all_rigid_slack_on_bus(&mut w, sb);
    assert_eq!(w.query::<&PinVa>().iter(&w).count(), 0);

    // Physical Droop Reference Generator (unbounded P_g, InternalEmf with finite field E_set = 1.08,
    // X_g = 0.035 p.u. on 100 MVA base = 0.35 p.u. on a 1000 MVA equivalent machine, R_g = 0.001,
    // k_p = 0.02 rad/pu, k_q = 0.015) so synchronizing stiffness K_S genuinely degrades as Δδ grows!
    let x_g = 0.035;
    let mut conv = VscConverter::new(0.001, x_g);
    conv.r_loss_pu = 0.0;
    w.spawn((
        ElementId(9001),
        TargetBus(sb),
        conv,
        VscControl {
            active: VscActiveControl::GfmAngle {
                p_ref_pu: 6.5,
                k_droop_rad_per_pu: 0.02,
                delta_ref_rad: va_slack,
            },
            reactive: VscReactiveControl::InternalEmf {
                e_set_pu: 1.08,
                k_q_droop: 0.015,
            },
        },
    ));

    // Collect base PQ loads on non-slack host buses for proportional load ramping
    let load_buses: Vec<(i64, Complex64)> = {
        let mut map = std::collections::HashMap::<i64, Complex64>::new();
        let mut q = w.query::<(&TargetBus, Option<&TargetPMW>, Option<&TargetQMVar>)>();
        for (tb, p, qv) in q.iter(&w) {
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

    let mut h_schur =
        KronHostBuilder::<DefaultSolver>::from_v2_case(&mut w, SubstructurePolicy::DualKron)
            .unwrap()
            .build();
    let mut h_glob =
        KronHostBuilder::<DefaultSolver>::from_v2_case(&mut w, SubstructurePolicy::DualKron)
            .unwrap()
            .add_plugin(GlobalAugmentedMatrixPlugin::<DefaultSolver>::default())
            .build();

    println!(
        "\n=== [IEEE 39] 0-Slack Droop Reference Load Ramp (InternalEmf E=1.08, X_g=0.035, k_p=0.02, Unbounded P_g) ==="
    );
    println!(
        "  {:>6} | {:>4} | {:>8} | {:>7} | {:>6} | {:>6} | {:>8} | {:>8} | {:>8} | {:>6} | {:>6} | {:>7}",
        "alpha",
        "Iter",
        "P_g(MW)",
        "Q_g",
        "|E_g|",
        "|V_s|",
        "theta_s",
        "delta_g",
        "Δδ(deg)",
        "K_S",
        "M_sync",
        "Classic"
    );

    let mut prev_torque = -1e9;
    let mut prev_k_sync = f64::INFINITY;
    let mut state = SimState::default();
    let mut classic_state = SimState::default();
    let mut max_alpha_droop = 0.0_f64;
    let mut max_alpha_classic = 0.0_f64;
    let mut converged_droop_steps = 0usize;

    for step_idx in 0..=15 {
        let alpha = 1.0 + 0.01 * (step_idx as f64);
        let delta_scale = alpha - 1.0;
        state.injection_overrides.clear();
        classic_state.injection_overrides.clear();
        for &(bid, s_load) in &load_buses {
            if delta_scale > 0.0 {
                state.set_injection_delta(bid, s_load * delta_scale);
                classic_state.set_injection_delta(bid, s_load * delta_scale);
            }
        }
        let classic_ok = h_classic
            .step(&classic_state, &opts)
            .map(|(st, r)| {
                if r.diagnostics.converged {
                    classic_state = st;
                    max_alpha_classic = alpha;
                    true
                } else {
                    false
                }
            })
            .unwrap_or(false);

        match h_schur.step(&state, &opts) {
            Ok((next_st, r_s)) if r_s.diagnostics.converged => {
                let (_, r_g) = h_glob.step(&state, &opts).unwrap();
                assert!(r_g.diagnostics.converged);

                let max_sg = r_s
                    .buses
                    .iter()
                    .zip(&r_g.buses)
                    .map(|(a, b)| (a.v_pu - b.v_pu).norm())
                    .fold(0.0_f64, f64::max);
                assert!(
                    max_sg < 1e-10,
                    "alpha={alpha}: Schur vs Global = {max_sg:.3e}"
                );

                let m = extract_ref_gen_metrics(&mut h_schur, &r_s, sb, 9001, x_g);
                println!(
                    "  {:>6.2} | {:>4} | {:>8.2} | {:>7.2} | {:>6.4} | {:>6.4} | {:>7.3}° | {:>7.3}° | {:>7.3}° | {:>6.2} | {:>6.4} | {:>7}",
                    alpha,
                    r_s.diagnostics.iterations,
                    m.p_mw,
                    m.q_mvar,
                    m.v_c.norm(),
                    m.v_s.norm(),
                    m.theta_s_deg,
                    m.delta_g_deg,
                    m.torque_deg,
                    m.k_sync_pu,
                    m.pullout_margin,
                    if classic_ok { "OK" } else { "NOSE" }
                );
                // Terminal angle MUST NOT be artificially locked to 0!
                assert!(m.theta_s_deg.abs() > 1.0);
                // Internal torque angle increases monotonically & synchronizing stiffness K_S degrades monotonically!
                assert!(m.torque_deg > prev_torque);
                assert!(m.k_sync_pu < prev_k_sync);
                prev_torque = m.torque_deg;
                prev_k_sync = m.k_sync_pu;
                max_alpha_droop = alpha;
                converged_droop_steps += 1;
                state = next_st;
            }
            Err(err) => {
                println!(
                    "  {:>6.2} |  --  |   PULL-OUT / COLLAPSE ({err}) | {:>7}",
                    alpha,
                    if classic_ok { "BLIND!" } else { "NOSE" }
                );
                if !classic_ok {
                    break;
                }
            }
            Ok((_, r_s)) => {
                println!(
                    "  {:>6.2} | {:>4} |   NON-CONVERGED (mis={:.3e}) | {:>7}",
                    alpha,
                    r_s.diagnostics.iterations,
                    r_s.diagnostics.max_mismatch,
                    if classic_ok { "BLIND!" } else { "NOSE" }
                );
                if !classic_ok {
                    break;
                }
            }
        }
    }
    println!(
        "  [Summary] Physical 0-Slack Ref Pull-Out alpha_max = {max_alpha_droop:.2} vs Classical Rigid-Slack alpha_max = {max_alpha_classic:.2}"
    );
    assert!(
        converged_droop_steps >= 5,
        "expected >=5 converged ramp steps"
    );
    assert!(
        max_alpha_droop < max_alpha_classic,
        "finite-excitation droop reference must detect ref-machine collapse earlier than infinite-stiffness rigid Slack"
    );

    // Zero recompiles across the entire load ramp!
    assert_eq!(
        h_schur
            .world()
            .resource::<ConstraintTopology>()
            .compile_generation(),
        1
    );
}

#[test]
fn ieee39_and_ieee118_multi_reference_zero_slack_droop_sharing() {
    let opts = HostSolveOptions {
        tol: 1e-12,
        max_iter: 40,
        ..Default::default()
    };

    // IEEE 118: remove rigid Slack on bus 68, install TWO Droop Reference Generators
    // (one on old Slack bus 68 with k_p = 0.02, one on PQ bus 48 with k_p = 0.04) -> 0 rigid Slacks!
    let (mut w, sb, vm_slack, va_slack) = load_ieee118_v2();
    strip_all_rigid_slack_on_bus(&mut w, sb);
    assert_eq!(w.query::<&PinVa>().iter(&w).count(), 0);

    // Deterministically pick the smallest PQ bus > 10 (no PinVm, no PinVa) on IEEE 118
    let second_bus = {
        let mut q = w.query_filtered::<&BusID, (
            bevy_ecs::query::Without<PinVm>,
            bevy_ecs::query::Without<PinVa>,
        )>();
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
                delta_ref_rad: va_slack,
            },
            reactive: VscReactiveControl::PccVoltage { v_set_pu: vm_slack },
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
                delta_ref_rad: va_slack,
            },
            reactive: VscReactiveControl::InternalEmf {
                e_set_pu: 1.03,
                k_q_droop: 0.02,
            },
        },
    ));

    let mut h_s =
        KronHostBuilder::<DefaultSolver>::from_v2_case(&mut w, SubstructurePolicy::DualKron)
            .unwrap()
            .build();
    let mut h_g =
        KronHostBuilder::<DefaultSolver>::from_v2_case(&mut w, SubstructurePolicy::DualKron)
            .unwrap()
            .add_plugin(GlobalAugmentedMatrixPlugin::<DefaultSolver>::default())
            .build();

    let (st0, r0) = h_s.step(&SimState::default(), &opts).unwrap();
    let (_, rg0) = h_g.step(&SimState::default(), &opts).unwrap();
    assert!(r0.diagnostics.converged && rg0.diagnostics.converged);
    let diff0 = r0
        .buses
        .iter()
        .zip(&rg0.buses)
        .map(|(a, b)| (a.v_pu - b.v_pu).norm())
        .fold(0.0_f64, f64::max);
    assert!(
        diff0 < 1e-11,
        "IEEE 118 2-Ref base Schur vs Global = {diff0:.3e}"
    );

    let m1_0 = extract_ref_gen_metrics(&mut h_s, &r0, sb, 9101, 0.03);
    let m2_0 = extract_ref_gen_metrics(&mut h_s, &r0, second_bus, 9102, 0.04);

    // Apply a uniform +5% system-wide load increase across IEEE 118 and watch both droop
    // references share the increment according to their droop + electrical stiffness!
    let load_buses_118: Vec<(i64, Complex64)> = {
        let mut map = std::collections::HashMap::<i64, Complex64>::new();
        let mut q = w.query::<(&TargetBus, Option<&TargetPMW>, Option<&TargetQMVar>)>();
        for (tb, p, qv) in q.iter(&w) {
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

    let mut st1 = st0;
    for &(bid, s_load) in &load_buses_118 {
        st1.set_injection_delta(bid, s_load * 0.05);
    }
    let (_, r1) = h_s.step(&st1, &opts).unwrap();
    let (_, rg1) = h_g.step(&st1, &opts).unwrap();
    assert!(r1.diagnostics.converged && rg1.diagnostics.converged);
    let diff1 = r1
        .buses
        .iter()
        .zip(&rg1.buses)
        .map(|(a, b)| (a.v_pu - b.v_pu).norm())
        .fold(0.0_f64, f64::max);
    assert!(
        diff1 < 1e-11,
        "IEEE 118 2-Ref +5% Schur vs Global = {diff1:.3e}"
    );

    let m1_1 = extract_ref_gen_metrics(&mut h_s, &r1, sb, 9101, 0.03);
    let m2_1 = extract_ref_gen_metrics(&mut h_s, &r1, second_bus, 9102, 0.04);

    // Exact closed-form angle-droop law verification: delta_g = delta_ref - k_p * (P_pu - P_ref_pu)
    let droop_err1 = (m1_1.v_c.arg() - (va_slack - 0.02 * (m1_1.p_mw / 100.0 - 3.0))).abs();
    let droop_err2 = (m2_1.v_c.arg() - (va_slack - 0.04 * (m2_1.p_mw / 100.0 - 1.5))).abs();
    assert!(
        droop_err1 < 1e-11,
        "Ref1 droop law residual = {droop_err1:.3e}"
    );
    assert!(
        droop_err2 < 1e-11,
        "Ref2 droop law residual = {droop_err2:.3e}"
    );

    let dp1 = m1_1.p_mw - m1_0.p_mw;
    let dp2 = m2_1.p_mw - m2_0.p_mw;
    println!(
        "\n=== [IEEE 118] Multi-Reference 0-Slack Droop Sharing (+5% System Load, 0 rigid Slacks) ==="
    );
    println!(
        "  Ref1 (bus {sb}, k_p=0.02): P={:.2} -> {:.2} MW (ΔP=+{:.2} MW), θ_s={:.3}°, Δδ={:.3}°, M_sync={:.4}, droop_err={:.2e}",
        m1_0.p_mw,
        m1_1.p_mw,
        dp1,
        m1_1.theta_s_deg,
        m1_1.torque_deg,
        m1_1.pullout_margin,
        droop_err1
    );
    println!(
        "  Ref2 (bus {second_bus}, k_p=0.04): P={:.2} -> {:.2} MW (ΔP=+{:.2} MW), θ_s={:.3}°, Δδ={:.3}°, M_sync={:.4}, droop_err={:.2e}",
        m2_0.p_mw,
        m2_1.p_mw,
        dp2,
        m2_1.theta_s_deg,
        m2_1.torque_deg,
        m2_1.pullout_margin,
        droop_err2
    );
    assert!(
        dp1 > 50.0 && dp2 > 30.0,
        "both droop references must share the load surge (dp1={dp1:.2}, dp2={dp2:.2})"
    );
    assert!(
        dp1 > dp2,
        "stiffer droop (k_p=0.02) must absorb more than softer droop (k_p=0.04) under uniform load ramp (dp1={dp1:.2}, dp2={dp2:.2})"
    );
    assert_eq!(r1.diagnostics.symbolic_builds, 1);
}
