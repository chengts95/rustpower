use std::env;

use crate::{
    basic::ecs::{plugin::default_app, powerflow::systems::PowerFlowResult},
    io::pandapower::load_csv_zip,
    prelude::PPNetwork,
};

use super::*;

fn load_case_app(rel_zip: &str) -> bevy_app::App {
    let dir = env::var("CARGO_MANIFEST_DIR").unwrap();
    let path = format!("{dir}/{rel_zip}");
    let net = load_csv_zip(&path).unwrap();
    let mut app = default_app();
    app.world_mut().insert_resource(PPNetwork(net));
    app.update();
    app
}

#[test]
fn stage1_unconstrained_passthrough_ieee118_and_pegase9241() {
    for (name, rel_zip) in [
        ("IEEE 118", "cases/IEEE118/data.zip"),
        ("PEGASE 9241", "cases/pegase9241/data.zip"),
    ] {
        let mut app = load_case_app(rel_zip);
        let ref_res = app.world().resource::<PowerFlowResult>().clone();
        assert!(ref_res.converged, "{name} baseline must converge");

        let mut host = KronHost::<crate::basic::solver::DefaultSolver>::from_world_unconstrained(
            app.world_mut(),
        )
        .expect("from_world_unconstrained");

        // Verify source Entity catalog was populated without mutating source World.
        let mapped_entities = host
            .catalog()
            .host_bus_entities
            .iter()
            .filter(|e| e.is_some())
            .count();
        assert_eq!(
            mapped_entities,
            host.grid().n_host,
            "{name} entity catalog mismatch"
        );

        // Cold solve (1 symbolic build).
        let opts = HostSolveOptions {
            tol: 1e-10,
            max_iter: 25,
            ..Default::default()
        };
        let rep_cold = host.solve(&opts);
        assert!(
            rep_cold.converged,
            "{name} cold failed: {:?}",
            rep_cold.error
        );
        assert_eq!(rep_cold.symbolic_builds, 1);
        assert_eq!(rep_cold.k_max, 0);

        // Warm re-solve (0 new symbolic builds, still 1 total).
        let rep_warm = host.solve(&opts);
        assert!(
            rep_warm.converged,
            "{name} warm failed: {:?}",
            rep_warm.error
        );
        assert_eq!(rep_warm.symbolic_builds, 1);
        assert_eq!(rep_warm.k_max, 0);

        let max_dv = ref_res
            .v
            .iter()
            .zip(rep_warm.v_orig.iter())
            .map(|(a, b)| (a - b).norm())
            .fold(0.0_f64, f64::max);
        println!(
            "[Stage 1 {name}] it={} mis={:.2e} max|dV|={max_dv:.3e} cold={:.2}ms warm={:.2}ms (asm={:.2} fac={:.2} res={:.2})",
            rep_warm.iterations,
            rep_warm.max_mismatch,
            rep_cold.elapsed.as_secs_f64() * 1e3,
            rep_warm.elapsed.as_secs_f64() * 1e3,
            rep_warm.timings.assemble.as_secs_f64() * 1e3,
            rep_warm.timings.factor.as_secs_f64() * 1e3,
            rep_warm.timings.resolve.as_secs_f64() * 1e3,
        );
        assert!(rep_warm.max_mismatch < 1e-10, "{name} residual too large");
        assert!(max_dv < 1e-10, "{name} voltage mismatch {max_dv:.3e}");
    }
}

#[test]
fn stage2_archetypes_ieee118_and_pegase9241_parity() {
    use crate::basic::solver::DefaultSolver;
    use crate::qlim::{RemoteVoltageGroup, RemoteVoltageMember};

    // 1. IEEE 118 local Q_lim + multi-gen cross-grid RVC + dynamic RemoteRvcCommandPipe.
    // Compare condensed `KronHost` (Schur + TerminalPlant/PoiRvcStar) against uncondensed `Global` reference.
    let mut app118 = load_case_app("cases/IEEE118/data.zip");
    let h_opts = HostSolveOptions {
        tol: 1e-10,
        max_iter: 25,
        ..Default::default()
    };
    let mut ref_host118 =
        ExtractedGridBundle::from_world(app118.world_mut(), Some(&[]), None, false)
            .unwrap()
            .into_builder::<DefaultSolver>(QlimControlConfig::default())
            .add_plugin(GlobalAugmentedMatrixPlugin::<DefaultSolver>::default())
            .build();
    let ref_rep118 = ref_host118.solve(&h_opts);
    assert!(
        ref_rep118.converged,
        "IEEE 118 uncondensed Global ref failed: {:?}",
        ref_rep118.error
    );
    let ref_v118 = collect_full_voltages(ref_host118.world_mut());
    let ref_st118 = collect_bus_status(ref_host118.world_mut());

    let (mut host118, _) = build_constrained_host(
        app118.world_mut(),
        Some(&[]),
        None,
        QlimControlConfig::default(),
    )
    .unwrap();
    let rep118 = host118.solve(&h_opts);
    assert!(
        rep118.converged,
        "IEEE 118 Stage 2 failed: {:?}",
        rep118.error
    );
    let v118 = collect_full_voltages(host118.world_mut());
    let st118 = collect_bus_status(host118.world_mut());
    let dv118 = ref_v118
        .iter()
        .zip(v118.iter())
        .map(|(a, b)| (a - b).norm())
        .fold(0.0_f64, f64::max);
    println!(
        "[Stage 2 IEEE 118 local Qlim] it={} k_max={} max|dV|={dv118:.3e} sym={}",
        rep118.iterations, rep118.k_max, rep118.symbolic_builds
    );
    assert!(dv118 < 1e-12, "IEEE 118 Qlim mismatch {dv118:.3e}");
    assert_eq!(ref_st118, st118);

    // Multi-gen cross-grid RVC on IEEE 118 + dynamic setpoint command via RemoteRvcCommandPipe (0 symbolic rebuilds!).
    let rvc_groups = vec![RemoteVoltageGroup {
        target_bus_index: 4,
        v_set_pu: 1.015,
        members: vec![
            RemoteVoltageMember {
                bus_index: 3,
                alpha: 0.6,
                q_min_pu: -3.0,
                q_max_pu: 3.0,
                q0_pu: Some(0.0),
            },
            RemoteVoltageMember {
                bus_index: 5,
                alpha: 0.4,
                q_min_pu: -0.5,
                q_max_pu: 0.5,
                q0_pu: Some(0.0),
            },
        ],
    }];
    let mut ref_rvc =
        ExtractedGridBundle::from_world(app118.world_mut(), Some(&rvc_groups), None, false)
            .unwrap()
            .into_builder::<DefaultSolver>(QlimControlConfig::default())
            .add_plugin(GlobalAugmentedMatrixPlugin::<DefaultSolver>::default())
            .build();
    let ref_rvc_rep = ref_rvc.solve(&h_opts);
    assert!(ref_rvc_rep.converged);
    let ref_v_rvc = collect_full_voltages(ref_rvc.world_mut());

    let (mut host_rvc, n_rvc) = build_constrained_host(
        app118.world_mut(),
        Some(&rvc_groups),
        None,
        QlimControlConfig::default(),
    )
    .unwrap();
    let rep_rvc1 = host_rvc.solve(&h_opts);
    assert!(rep_rvc1.converged);
    assert_eq!(rep_rvc1.symbolic_builds, 1);
    let v_rvc1 = collect_full_voltages(host_rvc.world_mut());
    let dv_rvc1 = ref_v_rvc
        .iter()
        .zip(v_rvc1.iter())
        .map(|(a, b)| (a - b).norm())
        .fold(0.0_f64, f64::max);
    assert!(dv_rvc1 < 1e-12, "IEEE 118 RVC mismatch {dv_rvc1:.3e}");

    // Dynamically change remote setpoint through explicit CommandPipe -> 0 symbolic rebuilds!
    host_rvc
        .world_mut()
        .resource_mut::<RemoteRvcCommandPipe>()
        .queue
        .push(RemoteRvcCommand::SetSetpoint {
            rvc_group_idx: 0,
            v_set_pu: 1.022,
        });
    let rep_rvc2 = host_rvc.solve(&h_opts);
    assert!(rep_rvc2.converged);
    assert_eq!(
        rep_rvc2.symbolic_builds, 1,
        "Remote command must NOT rebuild symbolic!"
    );
    let rvc_res2 = collect_remote_results(host_rvc.world_mut(), n_rvc);
    assert!((rvc_res2[0].v_actual_pu - 1.022).abs() < 1e-9);
    println!(
        "[Stage 2 IEEE 118 RVC + CmdPipe] dv={dv_rvc1:.3e} dynamic_v_target={:.6} sym={}",
        rvc_res2[0].v_actual_pu, rep_rvc2.symbolic_builds
    );

    // 2. PEGASE 9241 full parity & speed (condensed Schur vs uncondensed Global).
    let mut app9 = load_case_app("cases/pegase9241/data.zip");
    let mut ref_k9 = ExtractedGridBundle::from_world(app9.world_mut(), Some(&[]), None, false)
        .unwrap()
        .into_builder::<DefaultSolver>(QlimControlConfig::default())
        .add_plugin(GlobalAugmentedMatrixPlugin::<DefaultSolver>::default())
        .build();
    let _ = ref_k9.solve(&h_opts);
    let ref_r9 = ref_k9.solve(&h_opts);
    assert!(ref_r9.converged);
    let ref_v9 = collect_full_voltages(ref_k9.world_mut());
    let ref_st9 = collect_bus_status(ref_k9.world_mut());

    let (mut host9, _) = build_constrained_host(
        app9.world_mut(),
        Some(&[]),
        None,
        QlimControlConfig::default(),
    )
    .unwrap();
    let _ = host9.solve(&h_opts);
    let rep9 = host9.solve(&h_opts);
    assert!(
        rep9.converged,
        "PEGASE 9241 Stage 2 failed: {:?}",
        rep9.error
    );
    assert_eq!(rep9.symbolic_builds, 1);
    let v9 = collect_full_voltages(host9.world_mut());
    let st9 = collect_bus_status(host9.world_mut());
    let dv9 = ref_v9
        .iter()
        .zip(v9.iter())
        .map(|(a, b)| (a - b).norm())
        .fold(0.0_f64, f64::max);
    println!(
        "[Stage 2 PEGASE 9241] global_uncond={:.1}ms schur_cond={:.1}ms (pre={:.1} asm={:.1} fac={:.1} res={:.1} sch={:.1} post={:.1}) it={} k_max={} max|dV|={dv9:.3e}",
        ref_r9.elapsed.as_secs_f64() * 1e3,
        rep9.elapsed.as_secs_f64() * 1e3,
        rep9.timings.pre_update.as_secs_f64() * 1e3,
        rep9.timings.assemble.as_secs_f64() * 1e3,
        rep9.timings.factor.as_secs_f64() * 1e3,
        rep9.timings.resolve.as_secs_f64() * 1e3,
        rep9.timings.schur.as_secs_f64() * 1e3,
        rep9.timings.post_update.as_secs_f64() * 1e3,
        rep9.iterations,
        rep9.k_max,
    );
    assert!(dv9 < 1e-11, "PEGASE 9241 mismatch {dv9:.3e}");
    assert_eq!(ref_st9, st9);
}

#[test]
fn stage4_outer_cpf_integration_ieee118_unconstrained_and_qlim() {
    use crate::{
        basic::solver::DefaultSolver,
        cpf::{CpfOptions, CpfRunOptions, prepare_cpf_for, run_continuation_driver},
    };

    let mut app118 = load_case_app("cases/IEEE118/data.zip");
    let cpf_opts = CpfRunOptions {
        cpf: CpfOptions {
            step0: 0.15,
            step_max: 0.4,
            step_min: 1e-4,
            max_points: 250,
            tol: 1e-6,
            ..Default::default()
        },
        base_lambda: 1.0,
        trace_lower_branch_points: 4,
        track_spectral: false,
    };

    // 1. Unconstrained CPF: KronHost (ZERO constraint plugins + CpfBorderPlugin) vs StandardCpfKernel!
    let prep_cpf = prepare_cpf_for(app118.world_mut()).unwrap();
    let ref_std = prep_cpf.study().run(cpf_opts).unwrap();
    assert!(ref_std.passed_nose(), "Standard CPF must pass nose");

    let (grid, catalog) = HostGrid::from_world_unconstrained(app118.world_mut()).unwrap();
    let host_uncon = KronHost::<DefaultSolver>::builder(grid, catalog)
        .add_plugin(CpfBorderPlugin)
        .build();
    let mut kernel_uncon = KronCpfKernel::new(host_uncon, 0, HostSolveOptions::default());
    let rep_uncon = run_continuation_driver(&mut kernel_uncon, &cpf_opts).unwrap();
    assert!(
        rep_uncon.passed_nose(),
        "Stage 4 unconstrained CPF must pass nose (term={:?})",
        rep_uncon.termination
    );
    let dl_uncon = (rep_uncon.lambda_max() - ref_std.lambda_max()).abs();
    println!(
        "[Stage 4 IEEE 118 Unconstrained CPF] std_lmax={:.5} kron_ecs_lmax={:.5} diff={dl_uncon:.2e} pts={} sym={}",
        ref_std.lambda_max(),
        rep_uncon.lambda_max(),
        rep_uncon.points.len(),
        kernel_uncon
            .host()
            .world()
            .resource::<MatrixWorkspace<DefaultSolver>>()
            .symbolic_builds,
    );
    assert!(
        dl_uncon < 5e-3,
        "Unconstrained CPF lambda_max diff {dl_uncon:.3e}"
    );
    assert_eq!(
        kernel_uncon
            .host()
            .world()
            .resource::<MatrixWorkspace<DefaultSolver>>()
            .symbolic_builds,
        1
    );

    // 2. Constrained Q-limit CPF: KronHost (Schur condensed) vs GlobalAugmentedMatrixPlugin (uncondensed)!
    let ref_bundle =
        ExtractedGridBundle::from_world(app118.world_mut(), Some(&[]), None, false).unwrap();
    let ref_host_qlim = ref_bundle
        .into_builder::<DefaultSolver>(QlimControlConfig::default())
        .add_plugin(GlobalAugmentedMatrixPlugin::<DefaultSolver>::default())
        .add_plugin(CpfBorderPlugin)
        .build();
    let mut ref_kernel = KronCpfKernel::new(ref_host_qlim, 0, HostSolveOptions::default());
    let ref_qlim = run_continuation_driver(&mut ref_kernel, &cpf_opts).unwrap();
    assert!(
        ref_qlim.passed_nose(),
        "Global uncondensed Qlim reference CPF must pass nose"
    );

    let bundle =
        ExtractedGridBundle::from_world(app118.world_mut(), Some(&[]), None, true).unwrap();
    let host_qlim = bundle
        .into_builder::<DefaultSolver>(QlimControlConfig::default())
        .add_plugin(CpfBorderPlugin)
        .build();
    let mut kernel_qlim = KronCpfKernel::new(host_qlim, 0, HostSolveOptions::default());
    let rep_qlim = run_continuation_driver(&mut kernel_qlim, &cpf_opts).unwrap();
    assert!(
        rep_qlim.passed_nose(),
        "Stage 4 constrained QLim CPF must pass nose (term={:?})",
        rep_qlim.termination
    );
    let dl_qlim = (rep_qlim.lambda_max() - ref_qlim.lambda_max()).abs();
    println!(
        "[Stage 4 IEEE 118 QLim CPF] qlim_lmax={:.5} ({:?}) kron_ecs_lmax={:.5} ({:?}) diff={dl_qlim:.2e} pts={} sym={}",
        ref_qlim.lambda_max(),
        ref_qlim.bifurcation,
        rep_qlim.lambda_max(),
        rep_qlim.bifurcation,
        rep_qlim.points.len(),
        kernel_qlim
            .host()
            .world()
            .resource::<MatrixWorkspace<DefaultSolver>>()
            .symbolic_builds,
    );
    assert!(
        dl_qlim < 1e-2,
        "Constrained QLim CPF lambda_max diff {dl_qlim:.3e}"
    );
    assert_eq!(
        kernel_qlim
            .host()
            .world()
            .resource::<MatrixWorkspace<DefaultSolver>>()
            .symbolic_builds,
        1
    );
}

#[test]
fn study_api_global_schur_pf_cpf_base_ac_and_entity_rvc() {
    use crate::{
        basic::ecs::{
            elements::{
                BusMatrixIndex, OutOfService, PPNetwork, TargetBusMatrixIndex, TargetPMW,
                TargetVmPu,
            },
            network::{DataOps, PowerFlow, PowerGrid},
            post_processing::{PostProcessing, SBusResult, VBusResult},
        },
        cpf::CpfOptions,
        io::pandapower::load_csv_zip,
        qlim::{CpfQlimOptions, QlimOptions},
    };
    use bevy_ecs::prelude::*;

    let dir = env::var("CARGO_MANIFEST_DIR").unwrap();
    let net = load_csv_zip(&format!("{dir}/cases/IEEE118/data.zip")).unwrap();
    let mut grid = PowerGrid::default();
    grid.world_mut().insert_resource(PPNetwork(net));
    grid.init_pf_net();
    // Deliberately do NOT call `grid.run_pf()` yet: verify `AugmentedInit::BaseAc` + `EntityRemoteGroup`!

    let target_bus_entity = {
        let w = grid.world_mut();
        w.query::<(Entity, &BusMatrixIndex)>()
            .iter(w)
            .find(|(_, idx)| idx.0 == 4)
            .unwrap()
            .0
    };
    let (gen3_entity, gen5_entity) = {
        let w = grid.world_mut();
        let mut e3 = None;
        let mut e5 = None;
        for (e, tb) in w
            .query_filtered::<(Entity, &TargetBusMatrixIndex), (With<TargetPMW>, With<TargetVmPu>)>(
            )
            .iter(w)
        {
            if tb.0 == 3 {
                e3 = Some(e);
            } else if tb.0 == 5 {
                e5 = Some(e);
            }
        }
        (e3.unwrap(), e5.unwrap())
    };

    // Error handling: non-existent entity & OutOfService entity.
    let bogus = Entity::from_bits(u64::MAX - 7);
    let err_unknown = prepare_augmented_for_entities(
        grid.world_mut(),
        &[EntityRemoteGroup {
            target_bus: bogus,
            v_set_pu: 1.01,
            members: vec![EntityRemoteMember {
                entity: gen3_entity,
                alpha: 1.0,
                q_min_pu: -3.0,
                q_max_pu: 3.0,
                q0_pu: Some(0.0),
            }],
        }],
        AugmentedInit::Source,
    );
    assert!(matches!(
        err_unknown,
        Err(AugmentedStudyError::UnknownEntity(_))
    ));

    grid.world_mut()
        .entity_mut(gen5_entity)
        .insert(OutOfService);
    let err_oos = prepare_augmented_for_entities(
        grid.world_mut(),
        &[EntityRemoteGroup {
            target_bus: target_bus_entity,
            v_set_pu: 1.01,
            members: vec![EntityRemoteMember {
                entity: gen5_entity,
                alpha: 1.0,
                q_min_pu: -0.5,
                q_max_pu: 0.5,
                q0_pu: Some(0.0),
            }],
        }],
        AugmentedInit::Source,
    );
    assert!(matches!(err_oos, Err(AugmentedStudyError::OutOfService(_))));
    grid.world_mut()
        .entity_mut(gen5_entity)
        .remove::<OutOfService>();

    let entity_groups = vec![EntityRemoteGroup {
        target_bus: target_bus_entity,
        v_set_pu: 1.015,
        members: vec![
            EntityRemoteMember {
                entity: gen3_entity,
                alpha: 0.6,
                q_min_pu: -3.0,
                q_max_pu: 3.0,
                q0_pu: Some(0.0),
            },
            EntityRemoteMember {
                entity: gen5_entity,
                alpha: 0.4,
                q_min_pu: -0.5,
                q_max_pu: 0.5,
                q0_pu: Some(0.0),
            },
        ],
    }];

    // Single immutable `PreparedAugmented` shared across both `Global` and `Schur` studies!
    let prepared =
        prepare_augmented_for_entities(grid.world_mut(), &entity_groups, AugmentedInit::BaseAc)
            .unwrap();
    assert_eq!(prepared.num_buses(), 118);
    assert_eq!(prepared.num_remote_groups(), 1);
    assert_eq!(prepared.initialization(), AugmentedInit::BaseAc);

    let mut study_global = prepared.study(AugmentedBackend::Global);
    let mut study_schur = prepared.study(AugmentedBackend::Schur);

    let pf_opts = QlimOptions {
        tol: 1e-10,
        max_iter: 25,
        ..Default::default()
    };
    let rep_g = study_global.run_pf(pf_opts).unwrap();
    let rep_s = study_schur.run_pf(pf_opts).unwrap();
    assert!(rep_g.converged && rep_s.converged);
    let dv = rep_g
        .voltage
        .iter()
        .zip(rep_s.voltage.iter())
        .map(|(a, b)| (a - b).norm())
        .fold(0.0_f64, f64::max);
    assert!(dv < 1e-12, "Global vs Schur Study PF mismatch {dv:.3e}");
    assert_eq!(rep_g.bus_status, rep_s.bus_status);
    assert!((rep_g.remote_groups[0].v_actual_pu - 1.015).abs() < 1e-9);

    // Dynamic remote setpoint update on both backends without re-extracting!
    study_global.set_remote_setpoint(0, 1.021);
    study_schur.set_remote_setpoint(0, 1.021);
    let rep_g2 = study_global.run_pf(pf_opts).unwrap();
    let rep_s2 = study_schur.run_pf(pf_opts).unwrap();
    assert!(rep_g2.converged && rep_s2.converged);
    assert!((rep_g2.remote_groups[0].v_actual_pu - 1.021).abs() < 1e-9);
    assert!((rep_s2.remote_groups[0].v_actual_pu - 1.021).abs() < 1e-9);

    // Verify `apply_to_world` invalidates stale `CachedNewtonResult` before `post_process`.
    grid.run_pf(); // populates unconstrained `CachedNewtonResult`
    assert!(study_global.apply_to_world(grid.world_mut()));
    grid.post_process();
    let v_bus4 = {
        let w = grid.world_mut();
        w.get::<VBusResult>(target_bus_entity).unwrap().0.norm()
    };
    let _s_bus4 = grid.world().get::<SBusResult>(target_bus_entity).unwrap().0;
    assert!(
        (v_bus4 - 1.021).abs() < 1e-9,
        "post_process VBusResult did not reflect applied QlimReport: {v_bus4}"
    );

    // Verify `run_cpf` parity between `Global` and `Schur` on the same reusable studies.
    let cpf_opts = CpfQlimOptions {
        cpf: CpfOptions {
            tol: 1e-6,
            step0: 0.25,
            step_max: 0.6,
            step_min: 1e-3,
            max_points: 60,
            ..Default::default()
        },
        enable_local_qlim: true,
        allow_pv_release: true,
        ..Default::default()
    };
    let cpf_g = study_global.run_cpf(cpf_opts).unwrap();
    let cpf_s = study_schur.run_cpf(cpf_opts).unwrap();
    assert!(cpf_g.passed_nose() && cpf_s.passed_nose());
    assert!(
        (cpf_g.lambda_max() - cpf_s.lambda_max()).abs() < 1e-6,
        "Global vs Schur Study CPF nose mismatch: {} vs {}",
        cpf_g.lambda_max(),
        cpf_s.lambda_max()
    );
}

#[test]
fn extract_honors_switch_type_a_merge_and_pending_param_diff_without_run_pf() {
    use crate::{
        basic::ecs::{
            elements::*,
            plugin::{BasePFPlugin, SwitchPluginTypeA, SwitchPluginTypeB},
            powerflow::{
                mutation::set_load_p, pf_init::PFInit, result_extract::VBusUpdatePlugin,
                structure_update::StructureUpdatePlugin,
            },
        },
        io::pandapower::SwitchType,
        qlim::{BusQStatus, QlimOptions},
    };
    use bevy_app::App;
    use bevy_ecs::prelude::*;

    // Build 3 equivalent networks:
    //  (a) Reference 3-bus network (no switch): Slack(10) -- PQ+PV(20) -- PQ(90)
    //  (b) 4-bus `SwitchPluginTypeA` (node merge): bus 20 (load) merged with bus 50 (Q-limited gen) via closed z=0 switch
    //  (c) 4-bus `SwitchPluginTypeB` (admittance): closed switch modeled via finite admittance
    let build = |mode: u8, load_20_mw: f64| -> (App, Entity) {
        let mut app = App::new();
        app.add_plugins((BasePFPlugin, StructureUpdatePlugin, VBusUpdatePlugin));
        if mode == 1 {
            app.add_plugins(SwitchPluginTypeA);
        } else if mode == 2 {
            app.add_plugins(SwitchPluginTypeB);
        }
        let w = app.world_mut();
        w.insert_resource(PFCommonData {
            sbase: 100.0,
            f_hz: 50.0,
            wbase: 100.0 * std::f64::consts::PI,
        });
        let buses = if mode == 0 {
            vec![10, 20, 90]
        } else {
            vec![10, 20, 50, 90]
        };
        for label in buses {
            let e = w.spawn(BusID(label)).id();
            w.get_mut::<VNominal>(e).unwrap().0.0 = 10.0;
        }
        w.spawn((TargetBus(10), TargetVmPu(1.0), TargetVaDeg(0.0)));
        let load = w
            .spawn((TargetBus(20), TargetPMW(load_20_mw), TargetQMVar(-6.0)))
            .id();
        w.spawn((TargetBus(90), TargetPMW(-18.0), TargetQMVar(-12.0)));
        // Tight Q_max (+5 MVar) forces the generator into Q_max saturation!
        let gen_bus = if mode == 0 { 20 } else { 50 };
        w.spawn((
            TargetBus(gen_bus),
            TargetPMW(8.0),
            TargetVmPu(1.03),
            PQLim::new(0.0, 20.0, -5.0, 5.0),
        ));
        for (f, t, x) in [(10, 20, 0.1), (gen_bus, 90, 0.125)] {
            w.spawn((
                FromBus(f),
                ToBus(t),
                LineParams {
                    r_ohm_per_km: 0.02,
                    x_ohm_per_km: x,
                    g_us_per_km: 0.0,
                    c_nf_per_km: 0.0,
                    length_km: 1.0,
                    df: 1.0,
                    parallel: 1,
                    max_i_ka: 1.0,
                },
            ));
        }
        if mode != 0 {
            w.spawn((
                Switch {
                    bus: 20,
                    element: 50,
                    et: SwitchType::SwitchTwoBuses,
                    z_ohm: if mode == 1 { 0.0 } else { 0.01 },
                },
                SwitchState(true),
            ));
        }
        w.run_schedule(PFInit);
        (app, load)
    };

    let opts = QlimOptions {
        tol: 1e-10,
        max_iter: 30,
        ..Default::default()
    };

    // Part 1: Prepare & solve WITHOUT ever calling `app.update()` (`run_pf()`) on source World!
    let (mut app_ref, _) = build(0, -10.0);
    let (mut app_merge, load_merge) = build(1, -10.0);
    let (mut app_adm, _) = build(2, -10.0);

    let prep_ref = prepare_augmented(app_ref.world_mut()).unwrap();
    let prep_merge = prepare_augmented(app_merge.world_mut()).unwrap();
    let prep_adm = prepare_augmented(app_adm.world_mut()).unwrap();

    let r_ref = prep_ref
        .study(AugmentedBackend::Global)
        .run_pf(opts)
        .unwrap();
    let r_merge_g = prep_merge
        .study(AugmentedBackend::Global)
        .run_pf(opts)
        .unwrap();
    let r_merge_s = prep_merge
        .study(AugmentedBackend::Schur)
        .run_pf(opts)
        .unwrap();
    let r_adm_g = prep_adm
        .study(AugmentedBackend::Global)
        .run_pf(opts)
        .unwrap();

    assert!(
        r_ref.converged && r_merge_g.converged && r_merge_s.converged && r_adm_g.converged,
        "converged: ref={} merge_g={} merge_s={} adm_g={}",
        r_ref.converged,
        r_merge_g.converged,
        r_merge_s.converged,
        r_adm_g.converged,
    );
    assert_eq!(
        r_merge_g.bus_status,
        vec![BusQStatus::Slack, BusQStatus::QMax, BusQStatus::Pq]
    );
    let dv_merge_ref = (&r_ref.voltage - &r_merge_g.voltage).norm();
    let dv_merge_gs = (&r_merge_g.voltage - &r_merge_s.voltage).norm();
    assert!(
        dv_merge_ref < 1e-12,
        "SwitchPluginTypeA merged augmented solve disagreed with 3-bus reference: {dv_merge_ref:.3e}"
    );
    assert!(dv_merge_gs < 1e-13);
    assert!((r_adm_g.voltage[0] - r_ref.voltage[0]).norm() < 1e-12);
    assert!((r_adm_g.voltage[3] - r_ref.voltage[2]).norm() < 5e-3);

    // Part 2: Run unconstrained `app_merge.update()` once, then mutate `load_merge` via `set_load_p`
    // (positive consumption = 28.0 MW -> TargetPMW = -28.0, posting an incremental `ParamDiff`
    // WITHOUT updating `PowerFlowMat.s_bus` yet!), and call `prepare_augmented` WITHOUT `app.update()`!
    app_merge.update();
    assert!(set_load_p(app_merge.world_mut(), load_merge, 28.0));

    let prep_after_diff = prepare_augmented(app_merge.world_mut()).unwrap();
    let r_diff = prep_after_diff
        .study(AugmentedBackend::Global)
        .run_pf(opts)
        .unwrap();

    let (mut app_fresh, _) = build(0, -28.0);
    let r_fresh = prepare_augmented(app_fresh.world_mut())
        .unwrap()
        .study(AugmentedBackend::Global)
        .run_pf(opts)
        .unwrap();

    let dv_diff = (&r_diff.voltage - &r_fresh.voltage).norm();
    assert!(
        dv_diff < 1e-12,
        "prepare_augmented missed pending SBusChangeEvent / ParamDiff: {dv_diff:.3e}"
    );
}

#[test]
fn box_mcp_identity_and_legacy_modes() {
    use super::math::{classify_local_box_mcp, classify_scalar_rvc};
    use crate::qlim::{kernels::*, model::LocalPvSpec};
    let spec = LocalPvSpec {
        perm_bus: 0,
        orig_bus: 0,
        v_set_pu: 1.,
        q_fixed_pu: 0.,
        q_min_pu: -1.,
        q_max_pu: 1.,
        b_scale: 2.,
    };
    for m in [-2., -1., 0., 1., 2.] {
        for x in [0.5, 1., 1.5] {
            let b = 2. * (x - 1.);
            let ev = evaluate_box_mcp(m, x, 1., -1., 1., 2.);
            assert_eq!(ev.upper_gap, m - 1. - b);
            assert_eq!(ev.lower_gap, b - m - 1.);
            assert_eq!(ev.phi, b + ev.upper_gap.max(0.) - ev.lower_gap.max(0.));
            let (l, r, lim, d) = if b <= m - 1. {
                (LocalPvMode::QMax, RemoteMode::AtMax, (false, 1.), (1., 0.))
            } else if b >= m + 1. {
                (LocalPvMode::QMin, RemoteMode::AtMin, (false, -1.), (1., 0.))
            } else {
                (
                    LocalPvMode::Pv,
                    RemoteMode::Regulating,
                    (true, 0.),
                    (0., 2.),
                )
            };
            assert_eq!((ev.d_actuator, ev.d_sensor), d);
            assert_eq!(classify_local_pv(m, x, &spec, 2., LocalPvMode::Pv, true), l);
            assert_eq!(
                classify_local_box_mcp(m, x, 1., -1., 1., 2., LocalPvMode::Pv, true),
                l
            );
            assert_eq!(
                classify_scalar_rvc(m, x, 1., -1., 1., 2., RemoteMode::Regulating, true),
                (r, ev.phi)
            );
            assert_eq!(eval_box_mcp_stateless(m, x, 1., -1., 1., 2., true), lim);
        }
    }
    assert_eq!(
        evaluate_box_mcp(0., 1., 1., f64::NEG_INFINITY, f64::INFINITY, 2.).phi,
        0.
    );
    assert_eq!(
        classify_scalar_rvc(0., 2., 1., 0., 0., 2., RemoteMode::Regulating, true),
        (RemoteMode::AtMax, 0.)
    );
}

#[test]
fn frozen_branch_preserves_residual_even_when_no_release_would_switch() {
    use crate::qlim::kernels::{BoxBranch, RemoteMode::*};
    use EvaluationPurpose::*;
    let mut cfg = QlimControlConfig::default();
    assert_eq!(cfg.gamma(0.5), 1.);
    cfg.gamma_scale = 0.25;
    assert_eq!(cfg.gamma(0.5), 1.);
    assert_eq!(cfg.gamma(2.0), 1.);
    assert_eq!(cfg.gamma(20.0), 5.);
    cfg.allow_pv_release = false;
    for purpose in [FrozenTangent, EventScreen, LocateEvent, Directional] {
        cfg.purpose = purpose;
        assert_eq!(
            cfg.remote(2., 0.5, 1., -1., 1., 2., Regulating),
            (Regulating, -1.)
        );
        let mut branch = BoxBranch::Interior;
        assert_eq!(
            cfg.select_box(&mut branch, 2., 0.5, 1., -1., 1., 2., true),
            (true, 0.)
        );
        assert_eq!(cfg.remote(0., 1., 1., -1., 1., 2., AtMax), (AtMax, -1.));
    }
    let m = CoordMember {
        perm: 0,
        orig: 0,
        weight: 1.,
        base_pu: 0.,
        min_pu: -1.,
        max_pu: 1.,
    };
    let mut coord = CoordValue::default();
    coord.branch_rho = Some(0.);
    assert_eq!(coord.member(&m, 2., true, true), (2., false));
    assert_eq!(coord.member(&m, 2., true, false), (1., true));
    for purpose in [BaseSolve, FreeCorrector, Commit] {
        cfg.purpose = purpose;
        assert_eq!(
            cfg.remote(2., 0.5, 1., -1., 1., 2., Regulating),
            (AtMax, 1.)
        );
        assert_eq!(cfg.remote(0., 1., 1., -1., 1., 2., AtMax), (AtMax, -1.));
    }
}

#[test]
fn bordered_batch_matches_columns_and_damped_fallback() {
    use super::math::DenseCols;
    let mut ws = MatrixWorkspace::<crate::basic::solver::DefaultSolver>::from_grid(
        &HostGrid::empty(0, 100.),
    );
    ws.col_ptrs = vec![0, 1, 2];
    ws.row_indices = vec![0, 1];
    ws.j_values = vec![2., 4.];
    ws.factor_and_solve(2, &mut [0.; 2]).unwrap();
    for pivot in [3., 0., f64::EPSILON] {
        let mut border = BorderTable::new(2);
        for i in 0..2 {
            let h = border.alloc_port(None);
            let p = border.port_mut(h);
            p.u_col.push((i, 1.));
            p.w_row.push((i, 1.));
            p.c_row.push((i, if i == 0 { 2.5 } else { 0.25 + pivot }));
        }
        let mut x = DenseCols::default();
        let mut u = DenseCols::default();
        x.resize_zero(2, 3);
        u.resize_zero(2, 3);
        let opts = HostSolveOptions::default();
        let mut expected = Vec::new();
        for j in 0..3 {
            x.col_mut(j).copy_from_slice(&[1. + j as f64, 2.]);
            u.col_mut(j).copy_from_slice(&[3., j as f64]);
            let mut dx = x.col(j).to_vec();
            ws.resolve_single(&mut dx).unwrap();
            let (du, fallback) = ws
                .solve_border_schur(2, &border, u.col(j), &opts, &mut dx)
                .unwrap();
            assert_eq!(fallback, pivot < 1.);
            expected.push((dx, du));
        }
        ws.solve_bordered_multi_rhs(2, &border, &opts, false, &mut x, &mut u)
            .unwrap();
        for (j, (dx, du)) in expected.iter().enumerate() {
            assert_eq!(x.col(j), dx);
            assert_eq!(u.col(j), du);
        }
    }
}

#[test]
fn box_mcp_adjacent_face_transition_prevents_lower_upper_leap() {
    use super::math::{classify_local_box_mcp, classify_scalar_rvc};
    use crate::qlim::kernels::{BoxBranch, LocalPvMode, RemoteMode, classify_local_pv};
    use crate::qlim::model::LocalPvSpec;

    let cfg = QlimControlConfig::default();

    // High gamma (e.g. GSU leaf |B_ii| >> S_true) at Lower with V < V_set must step to Interior,
    // never leap straight from Lower to Upper across a non-empty [lo, hi] interval.
    let mut b = BoxBranch::Lower;
    assert_eq!(
        cfg.select_box(&mut b, -0.03, 1.00, 1.04, -0.03, 0.23, 900.0, true),
        (true, 0.0)
    );
    assert_eq!(b, BoxBranch::Interior);

    // Symmetric Upper -> Interior check when V > V_set.
    let mut b = BoxBranch::Upper;
    assert_eq!(
        cfg.select_box(&mut b, 0.23, 1.07, 1.04, -0.03, 0.23, 900.0, true),
        (true, 0.0)
    );
    assert_eq!(b, BoxBranch::Interior);

    // Degenerate zero-width box (lo == hi): stays clamped without forcing Interior.
    let mut b = BoxBranch::Lower;
    assert_eq!(
        cfg.select_box(&mut b, 0.0, 1.00, 1.04, 0.0, 0.0, 900.0, true),
        (false, 0.0)
    );
    assert_eq!(b, BoxBranch::Upper);

    // Matching behavior on local_box_mcp, classify_local_pv, and classify_scalar_rvc.
    assert_eq!(
        classify_local_box_mcp(
            -0.03,
            1.00,
            1.04,
            -0.03,
            0.23,
            900.0,
            LocalPvMode::QMin,
            true
        ),
        LocalPvMode::Pv
    );
    let spec = LocalPvSpec {
        perm_bus: 0,
        orig_bus: 0,
        v_set_pu: 1.04,
        q_fixed_pu: 0.0,
        q_min_pu: -0.03,
        q_max_pu: 0.23,
        b_scale: 900.0,
    };
    assert_eq!(
        classify_local_pv(0.23, 1.07, &spec, 900.0, LocalPvMode::QMax, true),
        LocalPvMode::Pv
    );
    let (rm, rphi) = classify_scalar_rvc(
        -0.03,
        1.00,
        1.04,
        -0.03,
        0.23,
        900.0,
        RemoteMode::AtMin,
        true,
    );
    assert_eq!(rm, RemoteMode::Regulating);
    assert!((rphi - 900.0 * (1.00 - 1.04)).abs() < 1e-12);

    // One-way mode (allow_pv_release = false) preserves the bound instead of releasing.
    let mut one_way = cfg;
    one_way.allow_pv_release = false;
    let mut b = BoxBranch::Lower;
    assert_eq!(
        one_way.select_box(&mut b, -0.03, 1.00, 1.04, -0.03, 0.23, 900.0, true),
        (false, -0.03)
    );
    assert_eq!(b, BoxBranch::Lower);
}
