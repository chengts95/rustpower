//! Integration & mathematical oracle tests for:
//! 1. First-class generalized per-unit `PiBranch` (dual-side taps, phase shift, negative reactance,
//!    and asymmetric Pandapower `impedance` table support).
//! 2. First-class 3-winding transformer `Trafo3W` + `Port3Bus` (exact 3x3 linear Schur star-point
//!    elimination, negative reactance, zero-impedance leg limit, out-of-service winding, local
//!    EMT-style `Trafo3WResult` recovery).
//! 3. De-hacked PSS/E v33 `.raw` loader (zero ghost `Port4MatPatch`, zero fake global `Star_*`
//!    buses, `v1 -> v2` GSU lifting across `PiBranch` + `Port3Bus` protection, and 3-tier disk
//!    archive roundtrip).

use std::collections::HashMap;
use std::marker::PhantomData;

use bevy_ecs::name::Name;
use bevy_ecs::prelude::*;
use num_complex::Complex64;

use rustpower::io::pandapower::ecs_net_conv::LoadPandapowerNet;
use rustpower::io::pandapower::*;
use rustpower::io::psse::*;
use rustpower::kron_ecs::*;
use rustpower::prelude::default_app;
use rustpower::prelude::ecs::{elements::*, powerflow::prelude::*};
use rustpower::prelude::solver::DefaultSolver;

fn spawn_bus(world: &mut World, id: i64, vn_kv: f64) -> Entity {
    world
        .spawn((
            Name::new(format!("B{id}")),
            BusID(id),
            VmLimit::<PerUnit>::new(0.8, 1.2),
            VNominal(Pair(vn_kv, PhantomData::<KV>)),
            Zone("Z1".into()),
        ))
        .id()
}

fn temp_path(name: &str) -> std::path::PathBuf {
    let mut p = std::env::temp_dir();
    p.push(format!("rustpower_test_{}_{}", std::process::id(), name));
    p
}

#[test]
fn pi_branch_tap_shift_and_pandapower_impedance_oracle() {
    // 1. Verify Pandapower JSON deserialization of `impedance` (both with & without optional shunts)
    let imp_full: Impedance = serde_json::from_str(
        r#"{
            "index": 7,
            "name": "AsymImp",
            "from_bus": 10,
            "to_bus": 20,
            "rft_pu": 0.015,
            "xft_pu": 0.08,
            "rtf_pu": 0.020,
            "xtf_pu": 0.095,
            "gf_pu": 0.002,
            "bf_pu": 0.01,
            "gt_pu": 0.003,
            "bt_pu": -0.005,
            "sn_mva": 50.0,
            "in_service": true
        }"#,
    )
    .unwrap();
    assert_eq!(imp_full.name.as_deref(), Some("AsymImp"));
    assert_eq!(imp_full.gf_pu, Some(0.002));
    assert_eq!(imp_full.bt_pu, Some(-0.005));

    let imp_legacy: Impedance = serde_json::from_str(
        r#"{
            "from_bus": 10,
            "to_bus": 20,
            "rft_pu": 0.01,
            "xft_pu": 0.05,
            "rtf_pu": 0.01,
            "xtf_pu": 0.05,
            "sn_mva": 100.0,
            "in_service": true
        }"#,
    )
    .unwrap();
    assert_eq!(imp_legacy.gf_pu, None);
    assert_eq!(imp_legacy.bt_pu, None);

    // 2. Build a 4-bus Pandapower network containing an asymmetric `impedance` element (`sn_mva = 50`
    //    on `sbase = 100`), plus attach a generalized tap/phase-shift negative-reactance `PiBranch`.
    let mut net = Network {
        f_hz: 50.0,
        sn_mva: 100.0,
        ..Default::default()
    };
    net.bus = vec![
        Bus {
            index: 10,
            in_service: true,
            vn_kv: 110.0,
            ..Default::default()
        },
        Bus {
            index: 20,
            in_service: true,
            vn_kv: 110.0,
            ..Default::default()
        },
        Bus {
            index: 30,
            in_service: true,
            vn_kv: 110.0,
            ..Default::default()
        },
        Bus {
            index: 40,
            in_service: true,
            vn_kv: 220.0,
            ..Default::default()
        },
    ];
    net.ext_grid = Some(vec![ExtGrid {
        bus: 10,
        in_service: true,
        vm_pu: 1.03,
        va_degree: 0.0,
        ..Default::default()
    }]);
    net.load = Some(vec![
        Load {
            bus: 20,
            in_service: true,
            p_mw: 42.0,
            q_mvar: 14.0,
            scaling: 1.0,
            ..Default::default()
        },
        Load {
            bus: 30,
            in_service: true,
            p_mw: 35.0,
            q_mvar: 11.0,
            scaling: 1.0,
            ..Default::default()
        },
        Load {
            bus: 40,
            in_service: true,
            p_mw: 28.0,
            q_mvar: 9.0,
            scaling: 1.0,
            ..Default::default()
        },
    ]);
    net.impedance = Some(vec![imp_full.clone()]);

    let mut world = World::new();
    world.try_load_pandapower_net(&net).unwrap();

    // Add a series-compensated negative-reactance phase-shifting PiBranch (bus 1 -> bus 2)
    // and an internal-pi dual-tap branch (bus 2 -> bus 3) and tie (bus 0 -> bus 3).
    let br_neg_x = PiBranch::symmetric(
        0.008, -0.025, 0.001, 0.015, 0.001, 0.012, 1.04, -8.5, 0.98, 120.0,
    );
    let br_int_pi = PiBranch::from_internal_pi(
        0.012, 0.065, 0.0005, 0.02, 0.0005, 0.02, 1.02, 6.0, 0.99, 100.0,
    );
    let br_tie = PiBranch::symmetric(0.01, 0.09, 0.0, 0.01, 0.0, 0.01, 1.0, 0.0, 1.0, 150.0);
    world.spawn((FromBus(1), ToBus(2), br_neg_x));
    world.spawn((FromBus(2), ToBus(3), br_int_pi));
    world.spawn((FromBus(0), ToBus(3), br_tie));

    // Verify `from_internal_pi` algebraic exactness: `(y_s + y_sh1) / |a1|^2 == y_s/|a1|^2 + y_sh1/|a1|^2`.
    let y_int = br_int_pi.admittance_matrix_pu();
    let ys = Complex64::new(1.0, 0.0) / Complex64::new(0.012, 0.065);
    let a1 = Complex64::from_polar(1.02, 6.0_f64.to_radians());
    let a2 = Complex64::new(0.99, 0.0);
    assert!((y_int[(0, 0)] - (ys + Complex64::new(0.0005, 0.02)) / a1.norm_sqr()).norm() < 1e-14);
    assert!((y_int[(1, 1)] - (ys + Complex64::new(0.0005, 0.02)) / a2.norm_sqr()).norm() < 1e-14);
    assert!((y_int[(0, 1)] - (-ys / (a1.conj() * a2))).norm() < 1e-14);
    assert!((y_int[(1, 0)] - (-ys / (a1 * a2.conj()))).norm() < 1e-14);

    // 3. Solve with legacy `default_app()` (`PowerFlowMat` + `init_states`)
    let mut legacy_app = default_app();
    legacy_app.world_mut().insert_resource(PowerFlowConfig {
        max_it: Some(30),
        tol: Some(1e-13),
    });
    legacy_app
        .world_mut()
        .try_load_pandapower_net(&net)
        .unwrap();
    legacy_app
        .world_mut()
        .spawn((FromBus(1), ToBus(2), br_neg_x));
    legacy_app
        .world_mut()
        .spawn((FromBus(2), ToBus(3), br_int_pi));
    legacy_app.world_mut().spawn((FromBus(0), ToBus(3), br_tie));
    legacy_app.update();
    let pf_res = legacy_app
        .world()
        .get_resource::<PowerFlowResult>()
        .unwrap();
    assert!(pf_res.converged, "legacy solver failed to converge");
    let v_legacy: Vec<Complex64> = pf_res.v.iter().copied().collect();

    // 4. Lift to v2 Case and solve with both On-Demand Schur and Native Global
    lift_v1_world_to_v2_case(&mut world, V1ToV2LiftOptions::default()).unwrap();
    let mut host_schur =
        KronHostBuilder::<DefaultSolver>::from_v2_case(&mut world, SubstructurePolicy::DualKron)
            .unwrap()
            .build();
    let (_, res_schur) = host_schur
        .step(
            &SimState::default(),
            &HostSolveOptions {
                tol: 1e-13,
                max_iter: 30,
                ..Default::default()
            },
        )
        .unwrap();

    let mut host_global =
        KronHostBuilder::<DefaultSolver>::from_v2_case(&mut world, SubstructurePolicy::DualKron)
            .unwrap()
            .add_plugin(GlobalAugmentedMatrixPlugin::<DefaultSolver>::default())
            .build();
    let (_, res_global) = host_global
        .step(
            &SimState::default(),
            &HostSolveOptions {
                tol: 1e-13,
                max_iter: 30,
                ..Default::default()
            },
        )
        .unwrap();

    assert!(res_schur.diagnostics.converged);
    assert!(res_global.diagnostics.converged);

    for i in 0..4 {
        let vs = res_schur.bus_voltage(i as i64).unwrap();
        let vg = res_global.bus_voltage(i as i64).unwrap();
        assert!(
            (vs - v_legacy[i]).norm() < 1e-12,
            "bus {i} Schur vs legacy diff = {:.3e}",
            (vs - v_legacy[i]).norm()
        );
        assert!(
            (vg - v_legacy[i]).norm() < 1e-12,
            "bus {i} Global vs legacy diff = {:.3e}",
            (vg - v_legacy[i]).norm()
        );
    }

    // 5. Independent exact KCL oracle check on the converged voltages (including asymmetric impedance!)
    let mut y_oracle = [[Complex64::new(0.0, 0.0); 4]; 4];
    let imp_br = PiBranch::from_pandapower_impedance(
        imp_full.rft_pu,
        imp_full.xft_pu,
        imp_full.rtf_pu,
        imp_full.xtf_pu,
        imp_full.gf_pu.unwrap(),
        imp_full.bf_pu.unwrap(),
        imp_full.gt_pu.unwrap(),
        imp_full.bt_pu.unwrap(),
        imp_full.sn_mva,
        100.0,
    );
    // Confirm asymmetry of Pandapower impedance matrix!
    let y_imp = imp_br.admittance_matrix_pu();
    assert!((y_imp[(0, 1)] - y_imp[(1, 0)]).norm() > 1e-3);

    for (f, t, br) in [
        (0usize, 1usize, imp_br),
        (1, 2, br_neg_x),
        (2, 3, br_int_pi),
        (0, 3, br_tie),
    ] {
        let y = br.admittance_matrix_pu();
        y_oracle[f][f] += y[(0, 0)];
        y_oracle[f][t] += y[(0, 1)];
        y_oracle[t][f] += y[(1, 0)];
        y_oracle[t][t] += y[(1, 1)];
    }
    let s_spec = [
        Complex64::new(0.0, 0.0),
        Complex64::new(-0.42, -0.14),
        Complex64::new(-0.35, -0.11),
        Complex64::new(-0.28, -0.09),
    ];
    for i in 1..4 {
        let mut i_inj = Complex64::new(0.0, 0.0);
        for j in 0..4 {
            i_inj += y_oracle[i][j] * v_legacy[j];
        }
        let s_calc = v_legacy[i] * i_inj.conj();
        assert!(
            (s_calc - s_spec[i]).norm() < 1e-11,
            "KCL mismatch on bus {i}: {:.3e}",
            (s_calc - s_spec[i]).norm()
        );
    }

    // Check local `PiBranch::compute_line_result` power conservation
    let lr = br_neg_x.compute_line_result(v_legacy[1], v_legacy[2], 110.0, 110.0, 100.0);
    assert!((lr.p_from_mw + lr.p_to_mw - lr.pl_mw).abs() < 1e-12);
    assert!((lr.q_from_mvar + lr.q_to_mvar - lr.ql_mvar).abs() < 1e-12);
    assert!(lr.loading_percent > 0.0);

    // 6. 3-tier Archive roundtrip (TOML + MsgPack + ArrowZip)
    let p_toml = temp_path("pi_branch_case.toml");
    let p_mp = temp_path("pi_branch_case.msgpack");
    save_v2_case_toml(&world, &p_toml).unwrap();
    save_v2_case_msgpack(&world, &p_mp).unwrap();

    for mut reloaded in [
        load_v2_case_toml(&p_toml).unwrap(),
        load_v2_case_msgpack(&p_mp).unwrap(),
    ] {
        let mut h = KronHostBuilder::<DefaultSolver>::from_v2_case(
            &mut reloaded,
            SubstructurePolicy::DualKron,
        )
        .unwrap()
        .build();
        let (_, r) = h
            .step(
                &SimState::default(),
                &HostSolveOptions {
                    tol: 1e-13,
                    max_iter: 30,
                    ..Default::default()
                },
            )
            .unwrap();
        for i in 0..4 {
            assert!((r.bus_voltage(i as i64).unwrap() - v_legacy[i]).norm() < 1e-12);
        }
    }
    let _ = std::fs::remove_file(&p_toml);
    let _ = std::fs::remove_file(&p_mp);

    #[cfg(feature = "arrow")]
    {
        let p_zip = temp_path("pi_branch_case.zip");
        save_v2_case_arrow_zip(&world, &p_zip).unwrap();
        let mut reloaded = load_v2_case_arrow_zip(&p_zip).unwrap();
        let mut h = KronHostBuilder::<DefaultSolver>::from_v2_case(
            &mut reloaded,
            SubstructurePolicy::DualKron,
        )
        .unwrap()
        .build();
        let (_, r) = h
            .step(
                &SimState::default(),
                &HostSolveOptions {
                    tol: 1e-13,
                    max_iter: 30,
                    ..Default::default()
                },
            )
            .unwrap();
        for i in 0..4 {
            assert!((r.bus_voltage(i as i64).unwrap() - v_legacy[i]).norm() < 1e-12);
        }
        let _ = std::fs::remove_file(&p_zip);
    }
}

#[test]
fn trafo3w_exact_schur_vs_explicit_star_bus_oracle() {
    // T3W-1: non-unity taps, phase shifts, negative reactance on leg 2 (`x2 < 0`),
    //        magnetizing shunt on winding 1 AND star-point shunt!
    let t3w_1 = Trafo3W::from_pairwise_pu(
        Complex64::new(0.008, 0.060),
        Complex64::new(0.006, 0.045),
        Complex64::new(0.010, 0.135), // => x2 = (0.060 + 0.045 - 0.135)/2 = -0.015 < 0!
        1.025,
        -5.0,
        0.985,
        5.0,
        1.01,
        2.5,
        Complex64::new(0.001, -0.004),
        Complex64::new(0.0005, -0.002),
        [true, true, true],
        [150.0, 100.0, 80.0],
    );
    assert!(t3w_1.x2_pu < 0.0, "expected negative reactance on leg 2");

    // T3W-2: exact zero-impedance leg 3 (`z3 == 0`) with off-nominal tap & phase shift!
    let t3w_2 = Trafo3W::from_pairwise_pu(
        Complex64::new(0.010, 0.080),
        Complex64::new(0.004, 0.030),
        Complex64::new(0.006, 0.050), // => z3 = (z23 + z31 - z12)/2 == 0 identically!
        1.015,
        -3.0,
        0.99,
        4.0,
        1.04,
        7.5,
        Complex64::new(0.0008, -0.003),
        Complex64::new(0.0002, -0.001),
        [true, true, true],
        [120.0, 90.0, 90.0],
    );
    assert!(Complex64::new(t3w_2.r3_pu, t3w_2.x3_pu).norm() < 1e-15);

    // -------------------------------------------------------------------------
    // A. Build zero-star-bus Case with first-class `Trafo3W` + `Port3Bus`
    //    Buses 0 (Slack), 1 (PQ), 2 (PQ), 3 (PQ), 4 (PQ)
    //    T3W-1 connects (0, 1, 2); T3W-2 connects (1, 3, 4); tie line (0, 3)
    // -------------------------------------------------------------------------
    let mut case_t3w = World::new();
    case_t3w.insert_resource(PFCommonData {
        wbase: 2.0 * std::f64::consts::PI * 50.0,
        f_hz: 50.0,
        sbase: 100.0,
    });
    let b0 = spawn_bus(&mut case_t3w, 0, 220.0);
    case_t3w.entity_mut(b0).insert((
        StaticNode,
        PinVa { target_va_rad: 0.0 },
        LocalActiveSlack::unlimited(),
        PinVm { target_vm_pu: 1.04 },
        LocalReactiveCtrl::unlimited(),
    ));
    for (bid, vn) in [(1, 110.0), (2, 35.0), (3, 110.0), (4, 20.0)] {
        let e = spawn_bus(&mut case_t3w, bid, vn);
        case_t3w.entity_mut(e).insert(StaticNode);
    }
    let loads = [
        (1, 32.0, 11.0),
        (2, 24.0, 8.0),
        (3, 27.0, 9.0),
        (4, 19.0, 6.0),
    ];
    for (bid, p, q) in loads {
        case_t3w.spawn((TargetBus(bid), TargetPMW(-p), TargetQMVar(-q)));
    }
    let tie = PiBranch::symmetric(0.012, 0.075, 0.0, 0.01, 0.0, 0.01, 1.0, 0.0, 1.0, 150.0);
    case_t3w.spawn((FromBus(0), ToBus(3), tie));
    case_t3w.spawn((ElementId(101), Port3Bus::new(0, 1, 2), t3w_1));
    case_t3w.spawn((ElementId(102), Port3Bus::new(1, 3, 4), t3w_2));

    let mut host_schur =
        KronHostBuilder::<DefaultSolver>::from_v2_case(&mut case_t3w, SubstructurePolicy::DualKron)
            .unwrap()
            .build();
    let (_, res_schur) = host_schur
        .step(
            &SimState::default(),
            &HostSolveOptions {
                tol: 1e-13,
                max_iter: 30,
                ..Default::default()
            },
        )
        .unwrap();

    let mut host_global =
        KronHostBuilder::<DefaultSolver>::from_v2_case(&mut case_t3w, SubstructurePolicy::DualKron)
            .unwrap()
            .add_plugin(GlobalAugmentedMatrixPlugin::<DefaultSolver>::default())
            .build();
    let (_, res_global) = host_global
        .step(
            &SimState::default(),
            &HostSolveOptions {
                tol: 1e-13,
                max_iter: 30,
                ..Default::default()
            },
        )
        .unwrap();

    assert_eq!(res_schur.buses.len(), 5, "zero fake star buses in host!");
    assert_eq!(res_schur.trafos3w.len(), 2);

    // -------------------------------------------------------------------------
    // B. Build Explicit Ground-Truth Star-Bus Oracle Network
    //    - Bus 5 = explicit star bus for T3W-1 (3 PiBranch legs + star shunt)
    //    - T3W-2 has z3 == 0 => exact direct 2-leg equivalent with `V_star2 = V_4 / a_3`
    //      (verified by direct tiny-z3 = 1e-9 star bus AND exact analytical limit)
    // -------------------------------------------------------------------------
    let mut case_oracle = World::new();
    case_oracle.insert_resource(PFCommonData {
        wbase: 2.0 * std::f64::consts::PI * 50.0,
        f_hz: 50.0,
        sbase: 100.0,
    });
    let ob0 = spawn_bus(&mut case_oracle, 0, 220.0);
    case_oracle.entity_mut(ob0).insert((
        StaticNode,
        PinVa { target_va_rad: 0.0 },
        LocalActiveSlack::unlimited(),
        PinVm { target_vm_pu: 1.04 },
        LocalReactiveCtrl::unlimited(),
    ));
    for (bid, vn) in [(1, 110.0), (2, 35.0), (3, 110.0), (4, 20.0), (5, 100.0)] {
        let e = spawn_bus(&mut case_oracle, bid, vn);
        case_oracle.entity_mut(e).insert(StaticNode);
    }
    for (bid, p, q) in loads {
        case_oracle.spawn((TargetBus(bid), TargetPMW(-p), TargetQMVar(-q)));
    }
    case_oracle.spawn((FromBus(0), ToBus(3), tie));

    // Explicit 3 legs for T3W-1 around explicit Star bus 5 + star shunt on bus 5
    case_oracle.spawn((
        FromBus(0),
        ToBus(5),
        PiBranch::symmetric(
            t3w_1.r1_pu,
            t3w_1.x1_pu,
            t3w_1.g_mag1_pu,
            t3w_1.b_mag1_pu,
            t3w_1.g_star_pu,
            t3w_1.b_star_pu,
            t3w_1.tap1,
            t3w_1.shift1_deg,
            1.0,
            150.0,
        ),
    ));
    case_oracle.spawn((
        FromBus(1),
        ToBus(5),
        PiBranch::symmetric(
            t3w_1.r2_pu,
            t3w_1.x2_pu,
            0.0,
            0.0,
            0.0,
            0.0,
            t3w_1.tap2,
            t3w_1.shift2_deg,
            1.0,
            100.0,
        ),
    ));
    case_oracle.spawn((
        FromBus(2),
        ToBus(5),
        PiBranch::symmetric(
            t3w_1.r3_pu,
            t3w_1.x3_pu,
            0.0,
            0.0,
            0.0,
            0.0,
            t3w_1.tap3,
            t3w_1.shift3_deg,
            1.0,
            80.0,
        ),
    ));

    // Explicit exact zero-z3 limit for T3W-2 (bus 1 -> bus 4 with complex ratio a1/a3,
    // bus 3 -> bus 4 with complex ratio a2/a3, plus y_star / |a3|^2 on bus 4):
    // Note: `a1 = t1 e^{j phi1}`, `a3 = t3 e^{j phi3}` => `a1 / a3 = (t1/t3) e^{j(phi1 - phi3)}`,
    // and scaling by `1/|a3|^2` on port 2 is identical to `(tap_from = t1, shift = phi1 - phi3, tap_to = t3)`!
    let inv_t3_sq = 1.0 / (t3w_2.tap3 * t3w_2.tap3);
    case_oracle.spawn((
        FromBus(1),
        ToBus(4),
        PiBranch::symmetric(
            t3w_2.r1_pu,
            t3w_2.x1_pu,
            t3w_2.g_mag1_pu,
            t3w_2.b_mag1_pu,
            t3w_2.g_star_pu * inv_t3_sq,
            t3w_2.b_star_pu * inv_t3_sq,
            t3w_2.tap1,
            t3w_2.shift1_deg - t3w_2.shift3_deg,
            t3w_2.tap3,
            120.0,
        ),
    ));
    case_oracle.spawn((
        FromBus(3),
        ToBus(4),
        PiBranch::symmetric(
            t3w_2.r2_pu,
            t3w_2.x2_pu,
            0.0,
            0.0,
            0.0,
            0.0,
            t3w_2.tap2,
            t3w_2.shift2_deg - t3w_2.shift3_deg,
            t3w_2.tap3,
            90.0,
        ),
    ));

    let mut host_oracle = KronHostBuilder::<DefaultSolver>::from_v2_case(
        &mut case_oracle,
        SubstructurePolicy::DualKron,
    )
    .unwrap()
    .build();
    let (_, res_oracle) = host_oracle
        .step(
            &SimState::default(),
            &HostSolveOptions {
                tol: 1e-13,
                max_iter: 30,
                ..Default::default()
            },
        )
        .unwrap();

    // 1. Host bus voltage parity < 1e-13 across Schur, Global, and explicit Star-bus Oracle
    for bid in 0..5 {
        let v_s = res_schur.bus_voltage(bid).unwrap();
        let v_g = res_global.bus_voltage(bid).unwrap();
        let v_o = res_oracle.bus_voltage(bid).unwrap();
        assert!(
            (v_s - v_o).norm() < 1e-13,
            "bus {bid} Trafo3W vs Star-bus Oracle diff = {:.3e}",
            (v_s - v_o).norm()
        );
        assert!(
            (v_g - v_o).norm() < 1e-13,
            "bus {bid} Global Trafo3W vs Star-bus Oracle diff = {:.3e}",
            (v_g - v_o).norm()
        );
    }

    // 2. Exact recovered internal star-point voltage `V_star` parity < 1e-13!
    let r1 = res_schur.trafos3w.iter().find(|r| r.id == 101).unwrap();
    let r2 = res_schur.trafos3w.iter().find(|r| r.id == 102).unwrap();
    let v_star1_oracle = res_oracle.bus_voltage(5).unwrap();
    assert!(
        (r1.v_star_pu - v_star1_oracle).norm() < 1e-13,
        "T3W-1 V_star recovery diff = {:.3e}",
        (r1.v_star_pu - v_star1_oracle).norm()
    );
    let a3_2 = Complex64::from_polar(t3w_2.tap3, t3w_2.shift3_deg.to_radians());
    let v_star2_exact = res_schur.bus_voltage(4).unwrap() / a3_2;
    assert!(
        (r2.v_star_pu - v_star2_exact).norm() < 1e-13,
        "T3W-2 zero-z3 V_star recovery diff = {:.3e}",
        (r2.v_star_pu - v_star2_exact).norm()
    );

    // 3. Winding power conservation & non-zero loading percentages
    for r in [r1, r2] {
        assert!((r.p1_mw + r.p2_mw + r.p3_mw - r.pl_mw).abs() < 1e-11);
        assert!((r.q1_mvar + r.q2_mvar + r.q3_mvar - r.ql_mvar).abs() < 1e-11);
        assert!(r.loading1_pct > 0.0 && r.loading2_pct > 0.0 && r.loading3_pct > 0.0);
    }

    // 4. Verify out-of-service winding 3 (`wdg3_in_service = false`) matches 2-leg matrix identically
    let mut t3w_open3 = t3w_1;
    t3w_open3.wdg3_in_service = false;
    let y_open3 = t3w_open3.admittance_matrix_pu();
    for k in 0..3 {
        assert_eq!(y_open3[(2, k)], Complex64::new(0.0, 0.0));
        assert_eq!(y_open3[(k, 2)], Complex64::new(0.0, 0.0));
    }

    // 5. Full 3-tier Case + Result archive roundtrip (TOML + MsgPack + ArrowZip)
    let p_case_toml = temp_path("t3w_case.toml");
    let p_res_toml = temp_path("t3w_res.toml");
    let p_case_mp = temp_path("t3w_case.msgpack");
    let p_res_mp = temp_path("t3w_res.msgpack");
    save_v2_case_toml(&case_t3w, &p_case_toml).unwrap();
    res_schur.save_toml(&p_res_toml).unwrap();
    save_v2_case_msgpack(&case_t3w, &p_case_mp).unwrap();
    res_schur.save_msgpack(&p_res_mp).unwrap();

    for r_back in [
        SimResult::load_toml(&p_res_toml).unwrap(),
        SimResult::load_msgpack(&p_res_mp).unwrap(),
    ] {
        assert_eq!(r_back.trafos3w.len(), 2);
        assert!((r_back.trafos3w[0].v_star_pu - r1.v_star_pu).norm() < 1e-13);
        assert!((r_back.trafos3w[1].p3_mw - r2.p3_mw).abs() < 1e-12);
    }
    let _ = std::fs::remove_file(&p_case_toml);
    let _ = std::fs::remove_file(&p_res_toml);
    let _ = std::fs::remove_file(&p_case_mp);
    let _ = std::fs::remove_file(&p_res_mp);

    #[cfg(feature = "arrow")]
    {
        let p_case_zip = temp_path("t3w_case.zip");
        let p_res_zip = temp_path("t3w_res.zip");
        save_v2_case_arrow_zip(&case_t3w, &p_case_zip).unwrap();
        res_schur.save_arrow_zip(&p_res_zip).unwrap();
        let mut reloaded_case = load_v2_case_arrow_zip(&p_case_zip).unwrap();
        let reloaded_res = SimResult::load_arrow_zip(&p_res_zip).unwrap();
        assert_eq!(reloaded_res.trafos3w.len(), 2);
        assert!((reloaded_res.trafos3w[0].v_star_pu - r1.v_star_pu).norm() < 1e-13);

        let mut h = KronHostBuilder::<DefaultSolver>::from_v2_case(
            &mut reloaded_case,
            SubstructurePolicy::DualKron,
        )
        .unwrap()
        .build();
        let (_, r_new) = h
            .step(
                &SimState::default(),
                &HostSolveOptions {
                    tol: 1e-13,
                    max_iter: 30,
                    ..Default::default()
                },
            )
            .unwrap();
        for bid in 0..5 {
            assert!(
                (r_new.bus_voltage(bid).unwrap() - res_schur.bus_voltage(bid).unwrap()).norm()
                    < 1e-13
            );
        }
        let _ = std::fs::remove_file(&p_case_zip);
        let _ = std::fs::remove_file(&p_res_zip);
    }
}

#[test]
fn psse_raw_dehacked_first_class_elements_and_v2_archive() {
    // Synthetic PSS/E v33 `.raw` case with:
    // - 5 real buses: 101 (Slack), 102 (PQ), 103 (PQ), 104 (PQ), 105 (degree-1 GSU PV leaf -> 102)
    // - AC transmission line (101 - 102) with line charging & port shunts
    // - 2W phase-shifting GSU transformer (105 - 102) with magnetizing shunt
    // - 3W negative-reactance transformer (101 - 102 - 103)
    // - 3W zero-impedance-leg transformer (102 - 103 - 104) where z3 == 0!
    let raw = r#"0, 100.00, 33, 0, 1, 60.00
SYNTHETIC PSSE V33 TEST
DEHACKED FIRST CLASS ELEMENTS
101,'SLACK   ', 230.000,3, 1, 1, 1,1.03000,  0.0000,1.10,0.90,1.10,0.90
102,'HV_HUB  ', 230.000,1, 1, 1, 1,1.00000,  0.0000,1.10,0.90,1.10,0.90
103,'MV_BUS  ', 115.000,1, 1, 1, 1,1.00000,  0.0000,1.10,0.90,1.10,0.90
104,'TERT_BUS',  34.500,1, 1, 1, 1,1.00000,  0.0000,1.10,0.90,1.10,0.90
105,'GEN_LEAF',  18.000,2, 1, 1, 1,1.02000,  0.0000,1.10,0.90,1.10,0.90
0 / END OF BUS DATA, BEGIN LOAD DATA
102,'1 ',1,1,1,  45.0,  15.0, 0.0, 0.0, 0.0, 0.0, 1, 1, 0
103,'1 ',1,1,1,  35.0,  12.0, 0.0, 0.0, 0.0, 0.0, 1, 1, 0
104,'1 ',1,1,1,  20.0,   6.0, 0.0, 0.0, 0.0, 0.0, 1, 1, 0
0 / END OF LOAD DATA, BEGIN FIXED SHUNT DATA
0 / END OF FIXED SHUNT DATA, BEGIN GENERATOR DATA
101,'1 ',   0.0,   0.0, 300.0,-300.0,1.0300,   0, 100.0,0,1,0,0,1,1,100.0, 300.0, -50.0,1,1.0
105,'1 ',  50.0,   0.0,  60.0, -40.0,1.0200,   0, 100.0,0,1,0,0,1,1,100.0, 100.0,   0.0,1,1.0
0 / END OF GENERATOR DATA, BEGIN BRANCH DATA
101, 102,'1 ', 0.0100, 0.0600, 0.0400, 200.0, 200.0, 200.0, 0.001, 0.005, 0.001, 0.005, 1, 1, 0.0
0 / END OF BRANCH DATA, BEGIN TRANSFORMER DATA
105, 102,   0,'1 ',1,1,1, 0.0005,-0.0020,2,'GSU2W       ',1,1,1.0
 0.0040, 0.0550, 100.0
 1.0200,  18.0, -4.5, 100.0, 100.0, 100.0, 0, 0, 1.1, 0.9, 1.1, 0.9, 33, 0, 0.0, 0.0, 0.0
 1.0000, 230.0
101, 102, 103,'1 ',1,1,1, 0.0008,-0.0030,2,'T3W_NEGX    ',1,1,1.0
 0.0080, 0.0600, 100.0, 0.0060, 0.0450, 100.0, 0.0100, 0.1350, 100.0, 1.0, 0.0
 1.0150, 230.0, -10.0, 150.0, 150.0, 150.0, 0, 0, 1.1, 0.9, 1.1, 0.9, 33, 0, 0.0, 0.0, 0.0
 0.9900, 230.0,  15.0, 150.0, 150.0, 150.0, 0, 0, 1.1, 0.9, 1.1, 0.9, 33, 0, 0.0, 0.0, 0.0
 1.0050, 115.0,   0.0, 100.0, 100.0, 100.0, 0, 0, 1.1, 0.9, 1.1, 0.9, 33, 0, 0.0, 0.0, 0.0
102, 103, 104,'1 ',1,1,1, 0.0004,-0.0015,2,'T3W_ZEROZ3  ',1,1,1.0
 0.0100, 0.0800, 100.0, 0.0040, 0.0300, 100.0, 0.0060, 0.0500, 100.0, 1.0, 0.0
 1.0100, 230.0,   0.0, 120.0, 120.0, 120.0, 0, 0, 1.1, 0.9, 1.1, 0.9, 33, 0, 0.0, 0.0, 0.0
 0.9950, 115.0,   5.0, 100.0, 100.0, 100.0, 0, 0, 1.1, 0.9, 1.1, 0.9, 33, 0, 0.0, 0.0, 0.0
 1.0200,  34.5,  -5.0,  80.0,  80.0,  80.0, 0, 0, 1.1, 0.9, 1.1, 0.9, 33, 0, 0.0, 0.0, 0.0
0 / END OF TRANSFORMER DATA, BEGIN AREA DATA
0 / END OF AREA DATA
Q
"#;

    let case = PsseRawCase::parse_str(raw).unwrap();
    let mut world = World::new();
    let summary = world.try_load_psse_case(&case).unwrap();

    // Zero fake star buses, zero ghost Port4MatPatch!
    assert_eq!(summary.star_buses, 0);
    assert_eq!(summary.total_buses, 5);
    assert_eq!(summary.v_init.len(), 5);
    assert_eq!(world.query::<&Port4MatPatch>().iter(&world).count(), 0);
    assert_eq!(world.query::<&PiBranch>().iter(&world).count(), 2);
    assert_eq!(
        world.query::<(&Trafo3W, &Port3Bus)>().iter(&world).count(),
        2
    );

    // Solve flat unlifted reference first via v2 Case (no lifting)
    let mut world_flat = World::new();
    world_flat.try_load_psse_case(&case).unwrap();
    lift_v1_world_to_v2_case(
        &mut world_flat,
        V1ToV2LiftOptions {
            import_q_limits: true,
            lift_degree1_gsu_plants: false,
            mark_unbounded_static: false,
        },
    )
    .unwrap();
    let mut host_flat = KronHostBuilder::<DefaultSolver>::from_v2_case(
        &mut world_flat,
        SubstructurePolicy::DualKron,
    )
    .unwrap()
    .build();
    let (_, res_flat) = host_flat
        .step(
            &SimState::default(),
            &HostSolveOptions {
                tol: 1e-13,
                max_iter: 30,
                ..Default::default()
            },
        )
        .unwrap();
    assert!(res_flat.diagnostics.converged);
    assert_eq!(res_flat.trafos3w.len(), 2);

    // Lift degree-1 PiBranch GSU generator (bus 105 -> dense 4) into GsuPlant!
    // Meanwhile buses 0,1,2,3 are protected by Port3Bus / network mesh.
    let lift_rep = lift_v1_world_to_v2_case(&mut world, V1ToV2LiftOptions::default()).unwrap();
    assert_eq!(lift_rep.lifted_gsu_plants, 1);
    assert_eq!(lift_rep.removed_fake_buses, 1);
    assert_eq!(world.query::<&BusID>().iter(&world).count(), 4);

    // Solve lifted Case under BOTH DualKron and FlattenAll, and BOTH Schur and Native Global!
    let mut h_dual_schur =
        KronHostBuilder::<DefaultSolver>::from_v2_case(&mut world, SubstructurePolicy::DualKron)
            .unwrap()
            .build();
    let (_, r_dual_schur) = h_dual_schur
        .step(
            &SimState::default(),
            &HostSolveOptions {
                tol: 1e-13,
                max_iter: 30,
                ..Default::default()
            },
        )
        .unwrap();

    let mut h_dual_global =
        KronHostBuilder::<DefaultSolver>::from_v2_case(&mut world, SubstructurePolicy::DualKron)
            .unwrap()
            .add_plugin(GlobalAugmentedMatrixPlugin::<DefaultSolver>::default())
            .build();
    let (_, r_dual_global) = h_dual_global
        .step(
            &SimState::default(),
            &HostSolveOptions {
                tol: 1e-13,
                max_iter: 30,
                ..Default::default()
            },
        )
        .unwrap();

    let mut h_flatten =
        KronHostBuilder::<DefaultSolver>::from_v2_case(&mut world, SubstructurePolicy::FlattenAll)
            .unwrap()
            .build();
    let (_, r_flatten) = h_flatten
        .step(
            &SimState::default(),
            &HostSolveOptions {
                tol: 1e-13,
                max_iter: 30,
                ..Default::default()
            },
        )
        .unwrap();

    let flat_v: HashMap<i64, Complex64> = res_flat.buses.iter().map(|b| (b.bus, b.v_pu)).collect();
    for b in &r_dual_schur.buses {
        let vf = flat_v[&b.bus];
        assert!((b.v_pu - vf).norm() < 1e-12);
        assert!((r_dual_global.bus_voltage(b.bus).unwrap() - vf).norm() < 1e-12);
        assert!((r_flatten.bus_voltage(b.bus).unwrap() - vf).norm() < 1e-12);
    }
    assert_eq!(r_dual_schur.trafos3w.len(), 2);
    for (a, b) in r_dual_schur.trafos3w.iter().zip(&res_flat.trafos3w) {
        assert!((a.v_star_pu - b.v_star_pu).norm() < 1e-12);
        assert!((a.p1_mw - b.p1_mw).abs() < 1e-11);
    }

    // Roundtrip the lifted PSS/E v2 Case through TOML & MsgPack (and ArrowZip)
    let p_toml = temp_path("psse_v2_case.toml");
    let p_mp = temp_path("psse_v2_case.msgpack");
    save_v2_case_toml(&world, &p_toml).unwrap();
    save_v2_case_msgpack(&world, &p_mp).unwrap();
    for mut w_reloaded in [
        load_v2_case_toml(&p_toml).unwrap(),
        load_v2_case_msgpack(&p_mp).unwrap(),
    ] {
        let mut h = KronHostBuilder::<DefaultSolver>::from_v2_case(
            &mut w_reloaded,
            SubstructurePolicy::DualKron,
        )
        .unwrap()
        .build();
        let (_, r) = h
            .step(
                &SimState::default(),
                &HostSolveOptions {
                    tol: 1e-13,
                    max_iter: 30,
                    ..Default::default()
                },
            )
            .unwrap();
        for b in &r.buses {
            assert!((b.v_pu - flat_v[&b.bus]).norm() < 1e-12);
        }
    }
    let _ = std::fs::remove_file(&p_toml);
    let _ = std::fs::remove_file(&p_mp);

    #[cfg(feature = "arrow")]
    {
        let p_zip = temp_path("psse_v2_case.zip");
        save_v2_case_arrow_zip(&world, &p_zip).unwrap();
        let mut w_reloaded = load_v2_case_arrow_zip(&p_zip).unwrap();
        let mut h = KronHostBuilder::<DefaultSolver>::from_v2_case(
            &mut w_reloaded,
            SubstructurePolicy::DualKron,
        )
        .unwrap()
        .build();
        let (_, r) = h
            .step(
                &SimState::default(),
                &HostSolveOptions {
                    tol: 1e-13,
                    max_iter: 30,
                    ..Default::default()
                },
            )
            .unwrap();
        for b in &r.buses {
            assert!((b.v_pu - flat_v[&b.bus]).norm() < 1e-12);
        }
        let _ = std::fs::remove_file(&p_zip);
    }
}
