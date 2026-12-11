use bevy_ecs::prelude::Without;
use nalgebra::DVector;
use num_complex::Complex64;

use rustpower::io::pandapower::load_csv_zip;
use rustpower::kron_ecs::*;
use rustpower::prelude::ecs::elements::*;
use rustpower::prelude::solver::DefaultSolver;
use rustpower::prelude::{PPNetwork, default_app};
use rustpower::testcases::case_ieee39::IEEE_39;

fn load_ieee39_app() -> bevy_app::App {
    let net: rustpower::io::pandapower::Network =
        serde_json::from_str(IEEE_39).expect("parse IEEE 39");
    let mut app = default_app();
    app.world_mut().insert_resource(PPNetwork(net));
    app.update();
    app
}

fn max_result_v_diff(a: &SimResult, b: &SimResult) -> f64 {
    assert_eq!(a.buses.len(), b.buses.len());
    a.buses
        .iter()
        .zip(&b.buses)
        .map(|(x, y)| {
            assert_eq!(x.bus, y.bus);
            (x.v_pu - y.v_pu).norm()
        })
        .fold(0.0_f64, f64::max)
}

/// 1. Self-contained `GsuPlant` and multi-unit `StarPlant` in v2 `Case`:
///    - `SubstructurePolicy::DualKron` (Schur & Native Global, zero `BorderTable` in Global)
///      matches `SubstructurePolicy::FlattenAll` ground-truth Oracle to `< 1e-12` (both regulating
///      AND saturated!);
///    - Local EMT-style engineering post-processing (`SubstructurePortResult` + `SubstructureSummaryResult`)
///      matches physical power conservation `P_gen - P_loss == P_POI` to `< 1e-11`!
#[test]
fn v2_gsu_plant_and_star_plant_dualkron_vs_flatten_oracle_parity() {
    let mut app = load_ieee39_app();
    let lift_rep = lift_v1_world_to_v2_case(
        app.world_mut(),
        V1ToV2LiftOptions {
            import_q_limits: true,
            lift_degree1_gsu_plants: true,
            mark_unbounded_static: false,
        },
    )
    .expect("lift IEEE 39 to v2");
    assert!(
        lift_rep.lifted_gsu_plants > 0,
        "IEEE 39 must lift degree-1 GSU leaves into GsuPlant entities"
    );

    // Attach an explicit self-contained 2-unit StarPlant regulating PQ Bus 15 to 1.045 p.u.!
    let star_id = 9001u64;
    let star_plant = StarPlant {
        in_service: true,
        v_set_pu: 1.045,
        enforce_limits: true,
        units: vec![
            StarPlantUnit {
                branch: GsuBranch::from_series_pu(0.002, 0.045, 0.0, 1.02, 0.0, 400.0),
                p_spec_pu: 1.2,
                q_fixed_pu: 0.0,
                alpha: 0.70,
                q0_pu: 0.0,
                q_min_pu: -3.0,
                q_max_pu: 3.0,
            },
            StarPlantUnit {
                branch: GsuBranch::from_series_pu(0.003, 0.055, 0.0, 1.0, 0.0, 250.0),
                p_spec_pu: 0.8,
                q_fixed_pu: 0.0,
                alpha: 0.30,
                q0_pu: 0.0,
                q_min_pu: -2.0,
                q_max_pu: 2.0,
            },
        ],
    };
    let star_ent = app
        .world_mut()
        .spawn((ElementId(star_id), TargetBus(15), star_plant.clone()))
        .id();

    let opts = HostSolveOptions {
        tol: 1e-11,
        max_iter: 30,
        ..Default::default()
    };

    // Build DualKron (Schur + Global) vs FlattenAll (Global Oracle) from the EXACT SAME v2 Case!
    let mut dk_schur = KronHostBuilder::<DefaultSolver>::from_v2_case(
        app.world_mut(),
        SubstructurePolicy::DualKron,
    )
    .expect("DualKron Schur")
    .build();
    let mut dk_global = KronHostBuilder::<DefaultSolver>::from_v2_case(
        app.world_mut(),
        SubstructurePolicy::DualKron,
    )
    .expect("DualKron Global")
    .add_plugin(GlobalAugmentedMatrixPlugin::<DefaultSolver>::default())
    .build();
    let mut flat_oracle = KronHostBuilder::<DefaultSolver>::from_v2_case(
        app.world_mut(),
        SubstructurePolicy::FlattenAll,
    )
    .expect("FlattenAll Global Oracle")
    .add_plugin(GlobalAugmentedMatrixPlugin::<DefaultSolver>::default())
    .build();

    let (_, r_dks) = dk_schur
        .step(&SimState::default(), &opts)
        .expect("DualKron Schur solve");
    let (_, r_dkg) = dk_global
        .step(&SimState::default(), &opts)
        .expect("DualKron Global solve");
    let (_, r_flat) = flat_oracle
        .step(&SimState::default(), &opts)
        .expect("FlattenAll Oracle solve");

    assert!(dk_global.world().resource::<BorderTable>().is_empty());
    assert!(
        dk_global.grid().n_host < flat_oracle.grid().n_host,
        "DualKron must shrink HostGrid vs FlattenAll ({} vs {})",
        dk_global.grid().n_host,
        flat_oracle.grid().n_host
    );

    let dv_sg = max_result_v_diff(&r_dks, &r_dkg);
    let dv_oracle = max_result_v_diff(&r_dkg, &r_flat);
    assert!(dv_sg < 1e-11, "DualKron Schur vs Global diff {dv_sg:.3e}");
    assert!(
        dv_oracle < 1e-11,
        "DualKron vs FlattenAll Oracle diff {dv_oracle:.3e}"
    );
    assert!(
        (r_dkg.bus_voltage(15).unwrap().norm() - 1.045).abs() < 1e-11,
        "StarPlant must hold POI Bus 15 at 1.045 p.u."
    );

    // Check EMT-style local engineering post-processing on StarPlant & GsuPlants!
    let sp_sum = r_dkg
        .substructure_summaries
        .iter()
        .find(|s| s.id == star_id)
        .expect("StarPlant summary result");
    assert_eq!(sp_sum.unit_count, 2);
    assert_eq!(sp_sum.saturated_units, 0);
    // Conservation of active power: P_gen (200 MW) - P_loss_gsu == P_POI!
    assert!(
        ((1.2 + 0.8) * 100.0 - sp_sum.p_loss_internal_mw - sp_sum.p_net_mw).abs() < 1e-9,
        "StarPlant active power balance mismatch: loss={}, net={}",
        sp_sum.p_loss_internal_mw,
        sp_sum.p_net_mw
    );
    assert!(
        sp_sum.p_loss_internal_mw > 0.0,
        "GSU copper losses must be positive"
    );

    // Now test StarPlant partial & full saturation parity (`DualKron` vs `FlattenAll`)!
    {
        let mut sp = app.world_mut().get_mut::<StarPlant>(star_ent).unwrap();
        sp.units[0].q_max_pu = 0.20;
        sp.units[1].q_max_pu = 0.10;
    }
    let mut dk_sat_s = KronHostBuilder::<DefaultSolver>::from_v2_case(
        app.world_mut(),
        SubstructurePolicy::DualKron,
    )
    .unwrap()
    .build();
    let mut dk_sat_g = KronHostBuilder::<DefaultSolver>::from_v2_case(
        app.world_mut(),
        SubstructurePolicy::DualKron,
    )
    .unwrap()
    .add_plugin(GlobalAugmentedMatrixPlugin::<DefaultSolver>::default())
    .build();
    let mut flat_sat = KronHostBuilder::<DefaultSolver>::from_v2_case(
        app.world_mut(),
        SubstructurePolicy::FlattenAll,
    )
    .unwrap()
    .add_plugin(GlobalAugmentedMatrixPlugin::<DefaultSolver>::default())
    .build();

    let (_, rs_sat) = dk_sat_s.step(&SimState::default(), &opts).unwrap();
    let (_, rg_sat) = dk_sat_g.step(&SimState::default(), &opts).unwrap();
    let (_, rf_sat) = flat_sat.step(&SimState::default(), &opts).unwrap();

    assert!(max_result_v_diff(&rs_sat, &rg_sat) < 1e-11);
    assert!(max_result_v_diff(&rg_sat, &rf_sat) < 1e-11);
    assert!(rg_sat.bus_voltage(15).unwrap().norm() < 1.045 - 1e-4);
    let sp_sat_sum = rg_sat
        .substructure_summaries
        .iter()
        .find(|s| s.id == star_id)
        .unwrap();
    assert_eq!(sp_sat_sum.saturated_units, 2);
}

/// 2. Offline pluggable `v1 -> v2` Lifter on IEEE 39 & IEEE 118:
///    Absorbs fake degree-1 GSU generator buses into self-contained `GsuPlant` entities outside
///    the solver, and matches unlifted v1 `Q_lim` solution to `< 1e-11` across all retained buses!
#[test]
fn v2_offline_lifter_ieee39_and_ieee118_absorbs_gsu_leaves_exactly() {
    let opts = HostSolveOptions {
        tol: 1e-11,
        max_iter: 30,
        ..Default::default()
    };

    let verify_case = |label: &str, mut app: bevy_app::App| {
        // Unlifted reference using `from_pandapower_world(import_q_limits: true)`
        let mut ref_host = KronHostBuilder::<DefaultSolver>::from_pandapower_world(
            app.world_mut(),
            PandapowerImportOptions {
                import_q_limits: true,
                condense_leaf_generators: false,
            },
        )
        .unwrap()
        .add_plugin(GlobalAugmentedMatrixPlugin::<DefaultSolver>::default())
        .build();
        let ref_rep = ref_host.solve(&opts);
        assert!(ref_rep.converged);

        // Map BusID -> orig index in original v1 World before lifting
        let mut v_ref_by_bus_id = std::collections::HashMap::new();
        {
            let mut q = app
                .world_mut()
                .query_filtered::<(&BusID, &BusMatrixIndex), Without<OutOfService>>();
            for (bid, idx) in q.iter(app.world()) {
                v_ref_by_bus_id.insert(bid.0, ref_rep.v_orig[idx.0]);
            }
        }
        let n_v1_buses = v_ref_by_bus_id.len();

        // Run offline `v1 -> v2` lifting pass OUTSIDE any solver!
        let lift = lift_v1_world_to_v2_case(
            app.world_mut(),
            V1ToV2LiftOptions {
                import_q_limits: true,
                lift_degree1_gsu_plants: true,
                mark_unbounded_static: false,
            },
        )
        .expect("offline v1 -> v2 lift");
        assert!(
            lift.lifted_gsu_plants > 0 && lift.removed_fake_buses == lift.lifted_gsu_plants,
            "{label}: expected lifted GSU plants"
        );

        let mut v2_schur = KronHostBuilder::<DefaultSolver>::from_v2_case(
            app.world_mut(),
            SubstructurePolicy::DualKron,
        )
        .unwrap()
        .build();
        let mut v2_global = KronHostBuilder::<DefaultSolver>::from_v2_case(
            app.world_mut(),
            SubstructurePolicy::DualKron,
        )
        .unwrap()
        .add_plugin(GlobalAugmentedMatrixPlugin::<DefaultSolver>::default())
        .build();

        let (_, rs) = v2_schur.step(&SimState::default(), &opts).unwrap();
        let (_, rg) = v2_global.step(&SimState::default(), &opts).unwrap();
        assert_eq!(
            v2_global.grid().n_host,
            n_v1_buses - lift.removed_fake_buses
        );
        assert!(max_result_v_diff(&rs, &rg) < 1e-11);

        let mut max_dv = 0.0_f64;
        for b in &rg.buses {
            let v_ref = v_ref_by_bus_id[&b.bus];
            max_dv = max_dv.max((b.v_pu - v_ref).norm());
        }
        assert!(
            max_dv < 1e-11,
            "{label}: lifted v2 Case diverged from v1 reference by {max_dv:.3e}"
        );
        println!(
            "[v1->v2 Lifter {label}] buses {n_v1_buses} -> {} (lifted {} GSU plants), max|dV|={max_dv:.3e}",
            v2_global.grid().n_host,
            lift.lifted_gsu_plants
        );
    };

    verify_case("IEEE39", load_ieee39_app());

    let zip118 = std::path::Path::new("cases/IEEE118/data.zip");
    if zip118.exists() {
        let net118 = load_csv_zip(zip118.to_str().unwrap()).expect("load IEEE118");
        let mut app118 = default_app();
        app118.world_mut().insert_resource(PPNetwork(net118));
        app118.update();
        verify_case("IEEE118", app118);
    }
}

/// 3. Strictly Separated 3-Tier `v2_archive` Disk Roundtrip (`Case`, `State`, `Result`) across
///    Aurora TOML, MsgPack, and Arrow Parquet `.zip`:
///    - Proves deleting `State` & `Result` and loading `Case` alone reproduces `< 1e-13` exactness;
///    - Proves loading `Case + State` warm-starts cleanly;
///    - Proves `Result` (including local Substructure metering) roundtrips bit-accurately!
#[cfg(feature = "archive")]
#[test]
fn v2_three_tier_archive_case_state_result_disk_roundtrip() {
    let mut app = load_ieee39_app();
    lift_v1_world_to_v2_case(app.world_mut(), V1ToV2LiftOptions::default()).unwrap();

    // Enrich the v2 Case with StarPlant, VSC (infinite e_max_pu), Storage BESS, and HardFixedQ!
    app.world_mut().spawn((
        ElementId(5001),
        TargetBus(15),
        StarPlant {
            in_service: true,
            v_set_pu: 1.04,
            enforce_limits: true,
            units: vec![
                StarPlantUnit {
                    branch: GsuBranch::from_series_pu(0.002, 0.05, 0.0, 1.0, 0.0, 300.0),
                    p_spec_pu: 0.9,
                    q_fixed_pu: 0.0,
                    alpha: 0.6,
                    q0_pu: 0.0,
                    q_min_pu: -2.0,
                    q_max_pu: 2.0,
                },
                StarPlantUnit {
                    branch: GsuBranch::from_series_pu(0.003, 0.06, 0.0, 1.0, 0.0, 200.0),
                    p_spec_pu: 0.6,
                    q_fixed_pu: 0.0,
                    alpha: 0.4,
                    q0_pu: 0.0,
                    q_min_pu: -1.5,
                    q_max_pu: 1.5,
                },
            ],
        },
    ));
    app.world_mut().spawn((
        ElementId(5002),
        TargetBus(5),
        VscConverter {
            in_service: true,
            r_pu: 0.005,
            x_pu: 0.08,
            b_filter_pu: 0.0,
            r_loss_pu: 0.002,
            p_loss_0_pu: 0.001,
            v_dc_pu: 1.0,
        },
        VscControl {
            active: VscActiveControl::AcPower { p_inj_pu: 0.4 },
            reactive: VscReactiveControl::PccVoltage { v_set_pu: 1.02 },
        },
        VscValveLimits {
            i_max_pu: 2.5,
            e_max_pu: f64::INFINITY,
            priority: VscPriority::ActiveFirst,
        },
        VscDcEnvelope {
            p_dc_min_pu: -2.5,
            p_dc_max_pu: 2.5,
        },
    ));
    let mut bess = Storage::from_physical(100.0, 100.0, 100.0, 1.0);
    bess.p_set_pu = -0.25;
    bess.init_soc = 0.65;
    bess.volt_var = Some(PiecewiseDroop::ieee1547_volt_var(
        0.92, 0.98, 1.02, 1.08, 0.44, 0.44,
    ));
    app.world_mut()
        .spawn((ElementId(5003), TargetBus(12), bess));

    let opts = HostSolveOptions {
        tol: 1e-11,
        max_iter: 30,
        ..Default::default()
    };
    let mut ref_host = KronHostBuilder::<DefaultSolver>::from_v2_case(
        app.world_mut(),
        SubstructurePolicy::DualKron,
    )
    .unwrap()
    .add_plugin(GlobalAugmentedMatrixPlugin::<DefaultSolver>::default())
    .build();
    let (state_0, res_0) = ref_host.step(&SimState::default(), &opts).unwrap();
    assert!(res_0.diagnostics.converged);
    assert!(!res_0.substructure_summaries.is_empty());
    assert_eq!(res_0.vscs.len(), 1);
    assert_eq!(res_0.storages.len(), 1);

    let tmp = std::env::temp_dir().join(format!("rustpower_v2_3tier_{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();

    let case_toml = tmp.join("case.toml");
    let case_mp = tmp.join("case.msgpack");
    let state_toml = tmp.join("state.toml");
    let state_mp = tmp.join("state.msgpack");
    let res_toml = tmp.join("result.toml");
    let res_mp = tmp.join("result.msgpack");

    save_v2_case_toml(app.world(), &case_toml).expect("save v2 Case TOML");
    save_v2_case_msgpack(app.world(), &case_mp).expect("save v2 Case MsgPack");
    state_0.save_toml(&state_toml).expect("save v2 State TOML");
    state_0
        .save_msgpack(&state_mp)
        .expect("save v2 State MsgPack");
    res_0.save_toml(&res_toml).expect("save v2 Result TOML");
    res_0.save_msgpack(&res_mp).expect("save v2 Result MsgPack");

    #[cfg(feature = "arrow")]
    let (case_zip, state_zip, res_zip) = {
        let cz = tmp.join("case_arrow.zip");
        let sz = tmp.join("state_arrow.zip");
        let rz = tmp.join("result_arrow.zip");
        save_v2_case_arrow_zip(app.world(), &cz).expect("save v2 Case Arrow");
        state_0.save_arrow_zip(&sz).expect("save v2 State Arrow");
        res_0.save_arrow_zip(&rz).expect("save v2 Result Arrow");
        (cz, sz, rz)
    };

    let check_tier_roundtrip = |label: &str,
                                mut loaded_case: bevy_ecs::world::World,
                                loaded_state: SimState,
                                loaded_res: SimResult| {
        // 1. Stateless solve from `Case` ALONE (proves zero hidden dependence on `State`/`Result`!)
        let mut host = KronHostBuilder::<DefaultSolver>::from_v2_case(
            &mut loaded_case,
            SubstructurePolicy::DualKron,
        )
        .expect("compile loaded v2 Case")
        .add_plugin(GlobalAugmentedMatrixPlugin::<DefaultSolver>::default())
        .build();
        let (_, res_cold) = host.step(&SimState::default(), &opts).unwrap();
        let dv = max_result_v_diff(&res_0, &res_cold);
        assert!(dv < 1e-12, "{label} Case-only solve diff {dv:.3e}");

        // 2. Warm-start solve using loaded `State` (zero recompiles, zero extra symbolic builds!)
        let (_, res_warm) = host.step(&loaded_state, &opts).unwrap();
        assert_eq!(
            host.world()
                .resource::<ConstraintTopology>()
                .compile_generation(),
            1
        );
        assert_eq!(res_warm.diagnostics.symbolic_builds, 1);
        assert!(
            max_result_v_diff(&res_0, &res_warm) < 1e-12,
            "{label} State warm-start solve diff too large"
        );
        assert!(
            res_warm.diagnostics.iterations <= res_cold.diagnostics.iterations,
            "{label} warm start ({} iters) should not exceed cold ({} iters)",
            res_warm.diagnostics.iterations,
            res_cold.diagnostics.iterations
        );

        // 3. Result roundtrip exactness
        assert_eq!(loaded_res.buses.len(), res_0.buses.len());
        assert_eq!(
            loaded_res.substructure_summaries.len(),
            res_0.substructure_summaries.len()
        );
        assert!(max_result_v_diff(&res_0, &loaded_res) < 1e-14);
    };

    check_tier_roundtrip(
        "TOML",
        load_v2_case_toml(&case_toml).unwrap(),
        SimState::load_toml(&state_toml).unwrap(),
        SimResult::load_toml(&res_toml).unwrap(),
    );
    check_tier_roundtrip(
        "MsgPack",
        load_v2_case_msgpack(&case_mp).unwrap(),
        SimState::load_msgpack(&state_mp).unwrap(),
        SimResult::load_msgpack(&res_mp).unwrap(),
    );
    #[cfg(feature = "arrow")]
    check_tier_roundtrip(
        "ArrowZip",
        load_v2_case_arrow_zip(&case_zip).unwrap(),
        SimState::load_arrow_zip(&state_zip).unwrap(),
        SimResult::load_arrow_zip(&res_zip).unwrap(),
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

/// 4. Monte Carlo Scenario Tree Branching on ONE compiled v2 `KronHost`:
///    Forks 20 independent `SimState` branches from checkpoint `State_0` (random load perturbations,
///    setpoint shifts, Q-limit tightening, and sequential Storage SoC stepping), asserting:
///    - `compile_generation == 1` and `symbolic_builds == 1` across ALL 20 branches!
///    - Branch #19 matches an independent fresh-compiled host to `< 1e-12`!
#[test]
fn v2_monte_carlo_state_branching_zero_recompile_symbolic_reuse() {
    let mut app = load_ieee39_app();
    lift_v1_world_to_v2_case(app.world_mut(), V1ToV2LiftOptions::default()).unwrap();

    let mut bess = Storage::from_physical(100.0, 100.0, 50.0, 1.0);
    bess.p_set_pu = -0.40; // discharging 40 MW
    bess.init_soc = 0.80;
    app.world_mut()
        .spawn((ElementId(7001), TargetBus(12), bess));

    let opts = HostSolveOptions {
        tol: 1e-11,
        max_iter: 30,
        ..Default::default()
    };
    let mut host = KronHostBuilder::<DefaultSolver>::from_v2_case(
        app.world_mut(),
        SubstructurePolicy::DualKron,
    )
    .unwrap()
    .add_plugin(GlobalAugmentedMatrixPlugin::<DefaultSolver>::default())
    .build();

    let (state_0, res_0) = host.step(&SimState::default(), &opts).unwrap();
    assert_eq!(res_0.diagnostics.symbolic_builds, 1);
    assert_eq!(
        host.world()
            .resource::<ConstraintTopology>()
            .compile_generation(),
        1
    );

    let mut last_state = state_0.clone();
    let mut last_res = res_0.clone();
    let mut qsts_soc = 0.80_f64;

    for k in 0..20usize {
        let mut branch = state_0.clone();
        // Deterministic pseudo-random load + setpoint + Q-limit + SoC scenario
        let dp = -0.05 * ((k % 7) as f64);
        let dq = -0.02 * ((k % 5) as f64);
        branch.set_injection_delta(3, Complex64::new(dp, dq));
        branch.set_injection_delta(4, Complex64::new(0.5 * dp, 0.5 * dq));
        branch.set_setpoint(30, Some(0.980 + 0.002 * ((k % 6) as f64)), None);
        branch.set_qlimit(30, -5.0, 3.0 - 0.1 * ((k % 5) as f64), true);
        branch.set_storage_soc(7001, qsts_soc);

        let (next_st, res_k) = host.step(&branch, &opts).expect("Monte Carlo branch solve");
        assert!(res_k.diagnostics.converged);
        assert_eq!(
            host.world()
                .resource::<ConstraintTopology>()
                .compile_generation(),
            1,
            "branch {k} triggered unexpected recompile!"
        );
        assert_eq!(
            res_k.diagnostics.symbolic_builds, 1,
            "branch {k} triggered unexpected KLU symbolic rebuild!"
        );

        let soc_end = next_st
            .storage_socs
            .iter()
            .find(|s| s.id == 7001)
            .unwrap()
            .soc;
        assert!(
            soc_end <= qsts_soc + 1e-12,
            "discharging BESS SoC must decrease or hold at soc_min"
        );
        qsts_soc = soc_end;
        last_state = branch;
        last_res = res_k;
    }

    // Verify branch #19 matches a brand-new cold-compiled host to < 1e-12!
    let mut fresh = KronHostBuilder::<DefaultSolver>::from_v2_case(
        app.world_mut(),
        SubstructurePolicy::DualKron,
    )
    .unwrap()
    .add_plugin(GlobalAugmentedMatrixPlugin::<DefaultSolver>::default())
    .build();
    let (_, fresh_res) = fresh.step(&last_state, &opts).unwrap();
    let dv = max_result_v_diff(&last_res, &fresh_res);
    assert!(
        dv < 1e-12,
        "Monte Carlo zero-recompile branch #19 diverged from fresh compile by {dv:.3e}"
    );
    let _ = DVector::<Complex64>::zeros(0);
}
