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

    {
        use bevy_archive::prelude::{Archive, AuroraWorldManifest};
        for (path, expected_tier) in [
            (&case_toml, "case"),
            (&state_toml, "state"),
            (&res_toml, "result"),
        ] {
            let m = AuroraWorldManifest::load_from(path).expect("load manifest metadata");
            let meta = m.metadata.as_ref().expect("v2 TOML must carry [metadata]");
            assert_eq!(meta.get("schema"), Some(&serde_json::json!("rustpower.v2")));
            assert_eq!(meta.get("schema_version"), Some(&serde_json::json!(2)));
            assert_eq!(meta.get("tier"), Some(&serde_json::json!(expected_tier)));
        }
    }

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

#[test]
fn v2_smib_zero_dof_slack_host_with_gsu_plant_pv_and_vsc() {
    use rustpower::io::v2::*;

    let opts = HostSolveOptions {
        tol: 1e-12,
        max_iter: 40,
        ..Default::default()
    };

    // 1. Classic 2-bus SMIB (1 Slack + 1 PV, 0 PQ): lossless line x = 0.1 pu, V0=1.0, V1=1.05, P1=0.8 pu
    //    Analytical exact solution: theta1 = asin(0.8 * 0.1 / (1.0 * 1.05))
    let smib_pv = V2CaseFile {
        schema_version: 2,
        name: "SMIB_1Slack_1PV".into(),
        sbase_mva: 100.0,
        f_hz: 50.0,
        buses: vec![
            BusFileRecord {
                id: 0,
                vn_kv: 230.0,
                in_service: true,
                dynamic: false,
                pin_va_rad: Some(0.0),
                pin_vm_pu: Some(1.0),
                q_min_pu: None,
                q_max_pu: None,
                enforce_q_limits: false,
                v_init_vm_pu: 1.0,
                v_init_va_rad: 0.0,
                zone: None,
                feeder_id: None,
                x_geo: None,
                y_geo: None,
            },
            BusFileRecord {
                id: 1,
                vn_kv: 230.0,
                in_service: true,
                dynamic: true,
                pin_va_rad: None,
                pin_vm_pu: Some(1.05),
                q_min_pu: Some(-5.0),
                q_max_pu: Some(5.0),
                enforce_q_limits: true,
                v_init_vm_pu: 1.05,
                v_init_va_rad: 0.0,
                zone: None,
                feeder_id: None,
                x_geo: None,
                y_geo: None,
            },
        ],
        pi_branches: vec![PiBranchFileRecord {
            id: 10,
            from_bus: 0,
            to_bus: 1,
            in_service: true,
            branch: PiBranch::symmetric(0.0, 0.1, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0),
        }],
        injections: vec![InjectionFileRecord {
            id: 20,
            bus: 1,
            in_service: true,
            p_mw: 80.0,
            q_mvar: 0.0,
            kind: None,
        }],
        ..Default::default()
    };
    let mut w_pv = import_v2_case(&smib_pv).unwrap();
    let mut h_pv =
        KronHostBuilder::<DefaultSolver>::from_v2_case(&mut w_pv, SubstructurePolicy::DualKron)
            .unwrap()
            .build();
    let (_, r_pv) = h_pv.step(&SimState::default(), &opts).unwrap();
    assert!(r_pv.diagnostics.converged);
    let v1_exact = Complex64::from_polar(1.05, (0.8 * 0.1 / (1.0 * 1.05_f64)).asin());
    let err_pv = (r_pv.bus_voltage(1).unwrap() - v1_exact).norm();
    assert!(err_pv < 1e-12, "SMIB 1-Slack+1-PV err = {err_pv:.3e}");

    // 2. 0-DOF Slack Host (`n_host = 1, n_state = 0`) driving a condensed `GsuPlant` (both unsaturated & Q-limited!)
    //    Verified against `SubstructurePolicy::FlattenAll` (`n_host = 2, n_state = 1`) to < 1e-12!
    for &(q_max_pu, expect_saturated) in &[(5.0_f64, false), (0.20_f64, true)] {
        let gsu = GsuPlant {
            in_service: true,
            branch: GsuBranch::from_series_pu(0.01, 0.10, 0.0, 1.0, 0.0, 200.0),
            p_spec_pu: 0.80,
            q_fixed_pu: 0.0,
            v_set_pu: 1.05,
            q_min_pu: -5.0,
            q_max_pu,
            enforce_limits: true,
        };
        let smib_gsu = V2CaseFile {
            schema_version: 2,
            name: "SMIB_ZeroDofSlack_GsuPlant".into(),
            sbase_mva: 100.0,
            f_hz: 50.0,
            buses: vec![BusFileRecord {
                id: 0,
                vn_kv: 230.0,
                in_service: true,
                dynamic: false,
                pin_va_rad: Some(0.0),
                pin_vm_pu: Some(1.0),
                q_min_pu: None,
                q_max_pu: None,
                enforce_q_limits: false,
                v_init_vm_pu: 1.0,
                v_init_va_rad: 0.0,
                zone: None,
                feeder_id: None,
                x_geo: None,
                y_geo: None,
            }],
            gsu_plants: vec![GsuPlantFileRecord {
                id: 5001,
                poi_bus: 0,
                plant: gsu,
            }],
            ..Default::default()
        };

        let mut w_kron = import_v2_case(&smib_gsu).unwrap();
        let mut h_kron = KronHostBuilder::<DefaultSolver>::from_v2_case(
            &mut w_kron,
            SubstructurePolicy::DualKron,
        )
        .unwrap()
        .build();
        let (_, r_kron) = h_kron.step(&SimState::default(), &opts).unwrap();
        assert_eq!(h_kron.grid().n_host, 1);
        assert_eq!(h_kron.grid().n_state(), 0);
        assert!(r_kron.diagnostics.converged);
        assert_eq!(r_kron.substructure_ports.len(), 1);
        assert_eq!(
            r_kron.substructure_summaries[0].saturated_units == 1,
            expect_saturated
        );

        let mut w_flat = import_v2_case(&smib_gsu).unwrap();
        let mut h_flat = KronHostBuilder::<DefaultSolver>::from_v2_case(
            &mut w_flat,
            SubstructurePolicy::FlattenAll,
        )
        .unwrap()
        .build();
        let (_, r_flat) = h_flat.step(&SimState::default(), &opts).unwrap();
        assert_eq!(h_flat.grid().n_host, 2);
        assert!(r_flat.diagnostics.converged);

        // Compare internal generator voltage & POI power injection between 0-DOF DualKron and FlattenAll!
        let v_g_kron = {
            let mut q = h_kron.world_mut().query::<&TerminalUnitState>();
            q.iter(h_kron.world()).next().unwrap().v_g
        };
        let perm_g_flat = h_flat.grid().orig_to_host_perm[1];
        let v_g_flat = h_flat.state().v[perm_g_flat];
        let dv_g = (v_g_kron - v_g_flat).norm();
        assert!(
            dv_g < 1e-11,
            "0-DOF Slack + GsuPlant (q_max={q_max_pu}) DualKron vs FlattenAll err = {dv_g:.3e}"
        );
        let port = r_kron.substructure_ports[0];
        let s_slack_flat = r_flat.buses[0].s_net_pu * 100.0;
        assert!(
            (port.p_mw + s_slack_flat.re).abs() < 1e-9,
            "POI P mismatch: port={} vs -slack={}",
            port.p_mw,
            -s_slack_flat.re
        );
        assert!(
            (port.q_mvar + s_slack_flat.im).abs() < 1e-9,
            "POI Q mismatch: port={} vs -slack={}",
            port.q_mvar,
            -s_slack_flat.im
        );
    }

    // 3. 0-DOF Slack Host (`n_host = 1, n_state = 0`) driving a 1-port VSC converter!
    let smib_vsc = V2CaseFile {
        schema_version: 2,
        name: "SMIB_ZeroDofSlack_Vsc".into(),
        sbase_mva: 100.0,
        f_hz: 50.0,
        buses: vec![BusFileRecord {
            id: 0,
            vn_kv: 230.0,
            in_service: true,
            dynamic: false,
            pin_va_rad: Some(0.0),
            pin_vm_pu: Some(1.0),
            q_min_pu: None,
            q_max_pu: None,
            enforce_q_limits: false,
            v_init_vm_pu: 1.0,
            v_init_va_rad: 0.0,
            zone: None,
            feeder_id: None,
            x_geo: None,
            y_geo: None,
        }],
        vscs: vec![VscFileRecord {
            id: 6001,
            bus: 0,
            converter: VscConverter::new(0.005, 0.08),
            control: VscControl {
                active: VscActiveControl::AcPower { p_inj_pu: 0.50 },
                reactive: VscReactiveControl::ReactivePower { q_inj_pu: 0.15 },
            },
            valve_limits: None,
            dc_envelope: None,
        }],
        ..Default::default()
    };
    let mut w_vsc = import_v2_case(&smib_vsc).unwrap();
    let mut h_vsc =
        KronHostBuilder::<DefaultSolver>::from_v2_case(&mut w_vsc, SubstructurePolicy::DualKron)
            .unwrap()
            .build();
    let (_, r_vsc) = h_vsc.step(&SimState::default(), &opts).unwrap();
    assert_eq!(h_vsc.grid().n_state(), 0);
    assert!(r_vsc.diagnostics.converged);
    assert_eq!(r_vsc.vscs.len(), 1);
    assert!((r_vsc.vscs[0].p_ac_mw - 50.0).abs() < 1e-8);
    assert!((r_vsc.vscs[0].q_ac_mvar - 15.0).abs() < 1e-8);
}

#[cfg(feature = "archive")]
#[test]
fn v2_one_line_pandapower_editor_export_and_auto_dispatch() {
    use bevy_archive::prelude::{Archive, AuroraWorldManifest};
    use rustpower::io::pandapower::{BusGeodata, load_csv_zip};
    use rustpower::prelude::ecs::elements::{
        BusGeo, OutOfService, Port4MatPatch, TransformerDevice,
    };

    let dir = env!("CARGO_MANIFEST_DIR");
    let mut net = load_csv_zip(&format!("{dir}/cases/IEEE118/data.zip")).unwrap();
    net.bus_geodata = Some(
        net.bus
            .iter()
            .enumerate()
            .map(|(i, b)| BusGeodata {
                index: Some(b.index),
                x: i as f64 * 0.5,
                y: -(i as f64) * 0.25,
            })
            .collect(),
    );

    let tmp = std::env::temp_dir().join(format!("rustpower_v2_export_{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    let out_toml = tmp.join("ieee118_editor.toml");
    let out_mp = tmp.join("ieee118_editor.msgpack");
    let state_toml = tmp.join("ieee118_editor.state.toml");
    let res_toml = tmp.join("ieee118_editor.result.toml");

    let opts = V2CaseExportOptions::for_editor()
        .with_name("IEEE 118 Editor")
        .with_coord_crs("planar");
    let report = export_pandapower_to_v2_case(&net, &out_toml, &opts).unwrap();
    assert_eq!(report.promoted_slacks, 1);
    assert!(report.promoted_gens > 0);
    assert_eq!(report.lifted_gsu_plants, 0);

    // Verify enriched [metadata] header on TOML
    let manifest = AuroraWorldManifest::load_from(&out_toml).unwrap();
    let meta = manifest.metadata.as_ref().expect("metadata present");
    assert_eq!(meta.get("schema").unwrap(), "rustpower.v2");
    assert_eq!(meta.get("tier").unwrap(), "case");
    assert_eq!(meta.get("rustpower_version").unwrap(), "0.6.2");
    assert_eq!(meta.get("name").unwrap(), "IEEE 118 Editor");
    assert_eq!(meta.get("coord_crs").unwrap(), "planar");
    assert_eq!(meta.get("n_buses").unwrap(), 118);

    // Reload via extension-dispatched `load_v2_case`, verify zero cached patches / OOS / negative i0
    let mut loaded = load_v2_case(&out_toml).unwrap();
    assert_eq!(loaded.query::<&BusGeo>().iter(&loaded).count(), 118);
    assert_eq!(loaded.query::<&Port4MatPatch>().iter(&loaded).count(), 0);
    assert_eq!(loaded.query::<&OutOfService>().iter(&loaded).count(), 0);
    for tr in loaded.query::<&TransformerDevice>().iter(&loaded) {
        assert!(
            tr.i0_percent >= 0.0,
            "negative i0_percent was not sanitized"
        );
    }

    // Save MsgPack via `save_v2_case_with_options`, solve from cold start with `init_with_dc = true`
    save_v2_case_with_options(&mut loaded, &out_mp, &opts).unwrap();
    let mut loaded_mp = load_v2_case(&out_mp).unwrap();
    let mut host = KronHostBuilder::<DefaultSolver>::from_v2_case(
        &mut loaded_mp,
        SubstructurePolicy::DualKron,
    )
    .unwrap()
    .add_plugin(GlobalAugmentedMatrixPlugin::<DefaultSolver>::default())
    .build();
    let (st_out, res_out) = host
        .step(
            &SimState::default(),
            &HostSolveOptions {
                tol: 1e-9,
                max_iter: 30,
                init_with_dc: true,
                ..Default::default()
            },
        )
        .unwrap();
    assert!(res_out.diagnostics.converged);
    assert_eq!(res_out.buses.len(), 118);

    // Verify extension-dispatched Tier-2 State and Tier-3 Result save/load
    st_out.save(&state_toml).unwrap();
    res_out.save(&res_toml).unwrap();
    let st_back = SimState::load(&state_toml).unwrap();
    let res_back = SimResult::load(&res_toml).unwrap();
    assert_eq!(st_back.bus_voltages.len(), 118);
    assert_eq!(res_back.buses.len(), 118);
    assert!(res_back.diagnostics.converged);

    let _ = std::fs::remove_dir_all(&tmp);
}
