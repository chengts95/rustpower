#![cfg(feature = "experimental_n1")]

use std::collections::BTreeSet;

use bevy_ecs::prelude::*;
use rustpower::{
    io::pandapower::{Network, load_csv_zip},
    n1::{
        outage::{OutageTask, WorkerPatchState},
        *,
    },
    prelude::*,
};

fn load_network(rel_zip: &str) -> Network {
    let dir = env!("CARGO_MANIFEST_DIR");
    load_csv_zip(&format!("{dir}/{rel_zip}")).expect("load testcase zip")
}

fn init_grid(net: Network) -> PowerGrid {
    let mut grid = PowerGrid::default();
    grid.world_mut().insert_resource(PPNetwork(net));
    grid.init_pf_net();
    grid
}

fn bus_entity_by_matrix_index(world: &mut World, matrix_idx: usize) -> Entity {
    world
        .query::<(Entity, &ecs::elements::BusMatrixIndex)>()
        .iter(world)
        .find(|(_, idx)| idx.0 == matrix_idx)
        .map(|(e, _)| e)
        .expect("bus entity exists")
}

fn ieee118_rvc_groups_index() -> Vec<RemoteVoltageGroup> {
    // IEEE 118: buses 3 and 5 are generator buses adjacent to PQ bus 4 (0-based matrix indices).
    vec![RemoteVoltageGroup {
        target_bus_index: 4,
        v_set_pu: 1.01,
        members: vec![
            RemoteVoltageMember {
                bus_index: 3,
                alpha: 0.5,
                q0_pu: Some(0.0),
                q_min_pu: -0.5,
                q_max_pu: 1.5,
            },
            RemoteVoltageMember {
                bus_index: 5,
                alpha: 0.5,
                q0_pu: Some(0.0),
                q_min_pu: -0.5,
                q_max_pu: 1.5,
            },
        ],
    }]
}

fn ieee118_rvc_groups_entity(world: &mut World) -> Vec<EntityRemoteGroup> {
    vec![EntityRemoteGroup {
        target_bus: bus_entity_by_matrix_index(world, 4),
        v_set_pu: 1.01,
        members: vec![
            EntityRemoteMember {
                entity: bus_entity_by_matrix_index(world, 3),
                alpha: 0.5,
                q0_pu: Some(0.0),
                q_min_pu: -0.5,
                q_max_pu: 1.5,
            },
            EntityRemoteMember {
                entity: bus_entity_by_matrix_index(world, 5),
                alpha: 0.5,
                q0_pu: Some(0.0),
                q_min_pu: -0.5,
                q_max_pu: 1.5,
            },
        ],
    }]
}

fn independent_rebuild_qlim(
    mut net: Network,
    outage: BranchIdentity,
    rvc: &[RemoteVoltageGroup],
    opts: QlimOptions,
) -> QlimReport {
    match outage.kind {
        BranchKind::Line => {
            let line = net
                .line
                .as_mut()
                .expect("lines")
                .iter_mut()
                .enumerate()
                .find(|(pos, l)| l.index.unwrap_or(*pos as i64) == outage.id)
                .map(|(_, l)| l)
                .expect("line id");
            line.in_service = false;
        }
        BranchKind::Transformer => {
            let trafo = net
                .trafo
                .as_mut()
                .expect("trafos")
                .iter_mut()
                .enumerate()
                .find(|(pos, t)| t.index.unwrap_or(*pos as i64) == outage.id)
                .map(|(_, t)| t)
                .expect("trafo id");
            trafo.in_service = false;
        }
    }
    let mut grid = init_grid(net);
    let prepared = grid
        .prepare_augmented_with(rvc, AugmentedInit::Source)
        .expect("prepare independent augmented");
    let mut study = prepared.study(AugmentedBackend::Schur);
    study.run_pf(opts).expect("run independent augmented pf")
}

#[test]
fn ieee118_qlim_and_rvc_status_only_matches_detailed_and_dc_retry() {
    let net = load_network("cases/IEEE118/data.zip");
    let mut grid = init_grid(net);

    // Attach N1Watch rules on buses and lines to exercise SoA WatchPlan under Qlim + RVC.
    let bus_entities: Vec<Entity> = grid
        .world_mut()
        .query_filtered::<Entity, With<ecs::elements::bus::VmLimit<ecs::elements::units::PerUnit>>>(
        )
        .iter(grid.world())
        .collect();
    assert!(!bus_entities.is_empty());
    for e in bus_entities {
        grid.world_mut().entity_mut(e).insert(N1Watch {
            rules: vec![WatchRule {
                rule_id: 1,
                condition: WatchCondition::BusVoltageOutsideLimits,
            }],
        });
    }
    let line_entities: Vec<Entity> = grid
        .world_mut()
        .query::<(Entity, &ecs::elements::line::LineID)>()
        .iter(grid.world())
        .map(|(e, _)| e)
        .collect();
    for &e in &line_entities {
        grid.world_mut().entity_mut(e).insert(N1Watch {
            rules: vec![WatchRule {
                rule_id: 2,
                condition: WatchCondition::BranchLoadingAbove(85.0),
            }],
        });
    }

    let rvc_entities = ieee118_rvc_groups_entity(grid.world_mut());
    let qlim_opts = QlimOptions {
        tol: 1e-10,
        max_iter: 50,
        gamma_scale: 0.05,
        qlim_activation_tol: 1e-4,
        ..Default::default()
    };
    let faults = N1FaultSet::out_of_service(line_entities);
    let prepared = prepare_n1_qlim_for_entities(grid.world_mut(), faults, &rvc_entities, qlim_opts)
        .expect("prepare_n1_qlim_for_entities");
    assert!(prepared.base().baseline().has_qlim());

    let symbols_before = prepared.base().baseline().symbolic_ids();
    let patterns_before = prepared.base().baseline().pattern_ids();

    let study = prepared.study().expect("base passes watch constraints");

    // 1. StatusOnly screening (4 workers): short-circuits on first violation, drops all Passed.
    let mut status_events = Vec::new();
    let status_report = study
        .execute(
            N1RunOptions {
                config: N1Config {
                    workers: 4,
                    batch_size: 8,
                    max_iter: 50,
                    tolerance: 1e-10,
                    reporting: N1Reporting::StatusOnly,
                    ..Default::default()
                },
                ..Default::default()
            },
            |batch| status_events.extend(batch.events),
        )
        .expect("StatusOnly run");

    assert_eq!(status_report.solve.violation_hits, 0);
    assert!(status_events.iter().all(|e| e.outcome != N1Outcome::Passed));
    assert!(status_events.iter().all(|e| e.hits.is_empty()));
    assert_eq!(status_events.len(), status_report.solve.rejected());
    let base_net_check = load_network("cases/IEEE118/data.zip");
    let rvc_idx_check = ieee118_rvc_groups_index();
    for ev in &status_events {
        if ev.outcome == N1Outcome::NumericalFailure {
            let indep = independent_rebuild_qlim(
                base_net_check.clone(),
                ev.outage,
                &rvc_idx_check,
                qlim_opts,
            );
            assert!(
                !indep.converged,
                "IEEE118 RVC outage {:?} failed in N-1 ({:?}) but converged on independent rebuild",
                ev.outage, ev.error
            );
        }
    }

    // 2. Detailed reporting (4 workers): exact agreement on counts and rejected outages.
    let mut detail_events = Vec::new();
    let detail_report = study
        .execute(
            N1RunOptions {
                config: N1Config {
                    workers: 4,
                    batch_size: 8,
                    max_iter: 50,
                    tolerance: 1e-10,
                    reporting: N1Reporting::Detailed,
                    ..Default::default()
                },
                ..Default::default()
            },
            |batch| detail_events.extend(batch.events),
        )
        .expect("Detailed run");

    assert_eq!(status_report.processed(), detail_report.processed());
    assert_eq!(status_report.passed(), detail_report.passed());
    assert_eq!(status_report.violated(), detail_report.violated());
    assert_eq!(
        status_report.numerical_failed(),
        detail_report.numerical_failed()
    );
    assert_eq!(status_report.islanded(), detail_report.islanded());

    let status_rejected: BTreeSet<BranchIdentity> =
        status_events.iter().map(|e| e.outage).collect();
    let detail_rejected: BTreeSet<BranchIdentity> =
        detail_events.iter().map(|e| e.outage).collect();
    assert_eq!(status_rejected, detail_rejected);

    // 3. DcPerCase initialization retry on the exact same immutable PreparedN1.
    let mut dc_events = Vec::new();
    let dc_report = study
        .execute(
            N1RunOptions {
                config: N1Config {
                    workers: 4,
                    batch_size: 8,
                    max_iter: 50,
                    tolerance: 1e-10,
                    reporting: N1Reporting::StatusOnly,
                    ..Default::default()
                },
                initialization: Some(N1Initialization::DcPerCase),
                emit_all: false,
            },
            |batch| dc_events.extend(batch.events),
        )
        .expect("DcPerCase run");

    assert_eq!(dc_report.processed(), status_report.processed());
    assert_eq!(dc_report.violated(), status_report.violated());
    assert_eq!(
        dc_report.numerical_failed(),
        status_report.numerical_failed()
    );
    let dc_rejected: BTreeSet<BranchIdentity> = dc_events.iter().map(|e| e.outage).collect();
    assert_eq!(dc_rejected, status_rejected);

    // Shared symbolic and sparse patterns never changed.
    assert_eq!(prepared.base().baseline().symbolic_ids(), symbols_before);
    assert_eq!(prepared.base().baseline().pattern_ids(), patterns_before);
}

#[test]
fn ieee118_qlim_and_rvc_machine_precision_parity_with_independent_rebuild() {
    let base_net = load_network("cases/IEEE118/data.zip");
    let opts = QlimOptions {
        tol: 1e-11,
        max_iter: 50,
        qlim_activation_tol: 1e-4,
        ..Default::default()
    };

    for (label, rvc) in [
        ("local_qlim_only", Vec::new()),
        ("local_qlim_plus_rvc", ieee118_rvc_groups_index()),
    ] {
        let mut grid = init_grid(base_net.clone());
        let prepared =
            prepare_n1_with_qlim(grid.world_mut(), Some(&rvc), opts, N1Initialization::BaseAc)
                .expect("prepare_n1_with_qlim");

        let base = prepared.base().baseline();
        let catalog = prepared.base().catalog();
        let topology = prepared.topology();

        // Pick 8 non-islanded lines + 2 non-islanded transformers.
        let mut selected = Vec::new();
        for kind in [BranchKind::Line, BranchKind::Transformer] {
            let want = if kind == BranchKind::Line { 8 } else { 2 };
            let mut taken = 0;
            for idx in prepared.active_branches() {
                if catalog.identities()[idx].kind != kind {
                    continue;
                }
                if topology
                    .bridge_cut(idx)
                    .is_some_and(|c| c.slackless_bus_count() > 0)
                {
                    continue;
                }
                selected.push(idx);
                taken += 1;
                if taken == want {
                    break;
                }
            }
        }
        assert_eq!(selected.len(), 10);

        let mut worker = N1Worker::new_ac(base);
        let mut patches = WorkerPatchState::default();
        let from_perm = base.from_perm();

        for (case_id, &branch_idx) in selected.iter().enumerate() {
            let task =
                OutageTask::for_ac_branch(base, catalog, branch_idx, case_id).expect("OutageTask");
            patches
                .apply(&mut worker, base, &task)
                .expect("apply patch");
            let sol = worker.solve_ac_current(base, 50, 1e-11);
            assert!(
                sol.converged,
                "{label} outage {:?} failed: {:?}",
                catalog.identities()[branch_idx],
                sol.error
            );

            let indep = independent_rebuild_qlim(
                base_net.clone(),
                catalog.identities()[branch_idx],
                &rvc,
                opts,
            );
            assert!(
                indep.converged,
                "{label} independent rebuild failed for {:?}",
                catalog.identities()[branch_idx]
            );

            let mut max_dv = 0.0_f64;
            for (perm, &orig) in from_perm.iter().enumerate() {
                let dv = (sol.voltage[perm] - indep.voltage[orig]).norm();
                max_dv = max_dv.max(dv);
            }
            assert!(
                max_dv < 1e-10,
                "{label} outage {:?} max|dV| = {max_dv:.3e} >= 1e-10",
                catalog.identities()[branch_idx]
            );
        }
    }
}

#[test]
fn pegase9241_qlim_wavefront_schur_parity_and_infeasible_match() {
    let base_net = load_network("cases/pegase9241/data.zip");
    let opts = QlimOptions {
        tol: 1e-10,
        max_iter: 50,
        qlim_activation_tol: 1e-4,
        use_fused_schur: true,
        use_multi_rhs: true,
        ..Default::default()
    };
    let mut grid = init_grid(base_net.clone());
    let prepared =
        prepare_n1_with_qlim(grid.world_mut(), Some(&[]), opts, N1Initialization::BaseAc)
            .expect("prepare PEGASE 9241 Qlim N-1");

    let base = prepared.base().baseline();
    let catalog = prepared.base().catalog();
    let topology = prepared.topology();
    let symbols_before = base.symbolic_ids();
    let patterns_before = base.pattern_ids();

    // Run 40 non-islanded outages across 4 parallel workers sharing one KLU Symbolic.
    let candidates: Vec<Entity> = prepared
        .active_branches()
        .filter(|&i| {
            !topology
                .bridge_cut(i)
                .is_some_and(|c| c.slackless_bus_count() > 0)
        })
        .take(40)
        .map(|i| catalog.source_entities()[i])
        .collect();
    assert_eq!(candidates.len(), 40);

    let study = prepared.study().expect("PEGASE 9241 base ok");
    let mut events = Vec::new();
    let report = study
        .run(
            &N1FaultSet::out_of_service(candidates),
            N1RunOptions {
                config: N1Config {
                    workers: 4,
                    batch_size: 4,
                    max_iter: 50,
                    tolerance: 1e-10,
                    reporting: N1Reporting::StatusOnly,
                    ..Default::default()
                },
                ..Default::default()
            },
            |batch| events.extend(batch.events),
        )
        .expect("PEGASE 9241 4-worker run");

    assert_eq!(report.processed(), 40);
    assert_eq!(report.islanded(), 0);
    assert_eq!(base.symbolic_ids(), symbols_before);
    assert_eq!(base.pattern_ids(), patterns_before);

    // Every numerically failed case in the 40-case batch MUST also fail on independent rebuild.
    for ev in &events {
        if ev.outcome == N1Outcome::NumericalFailure {
            let indep = independent_rebuild_qlim(base_net.clone(), ev.outage, &[], opts);
            assert!(
                !indep.converged,
                "PEGASE 9241 outage {:?} failed in N-1 ({:?}) but converged on independent rebuild!",
                ev.outage, ev.error
            );
        }
    }

    // Verify machine-precision parity on 4 converged outages using fused Wavefront Schur.
    let mut worker = N1Worker::new_ac(base);
    let mut patches = WorkerPatchState::default();
    let from_perm = base.from_perm();
    let mut verified = 0usize;
    for branch_idx in prepared.active_branches() {
        if topology
            .bridge_cut(branch_idx)
            .is_some_and(|c| c.slackless_bus_count() > 0)
        {
            continue;
        }
        let task =
            OutageTask::for_ac_branch(base, catalog, branch_idx, verified).expect("OutageTask");
        patches.apply(&mut worker, base, &task).expect("patch");
        let sol = worker.solve_ac_current(base, 50, 1e-10);
        if !sol.converged {
            continue;
        }
        let indep = independent_rebuild_qlim(
            base_net.clone(),
            catalog.identities()[branch_idx],
            &[],
            opts,
        );
        assert!(indep.converged);
        let mut max_dv = 0.0_f64;
        for (perm, &orig) in from_perm.iter().enumerate() {
            max_dv = max_dv.max((sol.voltage[perm] - indep.voltage[orig]).norm());
        }
        assert!(
            max_dv < 1e-9,
            "PEGASE 9241 outage {:?} max|dV| = {max_dv:.3e} >= 1e-9",
            catalog.identities()[branch_idx]
        );
        verified += 1;
        if verified == 4 {
            break;
        }
    }
    assert_eq!(verified, 4);
}

#[test]
fn unconstrained_and_qlim_allocation_stats_invariants() {
    let net = load_network("cases/IEEE118/data.zip");
    let mut grid_unc = init_grid(net.clone());
    let prep_unc = prepare_n1(grid_unc.world_mut()).expect("unconstrained prepare");
    let base_unc = prep_unc.base().baseline();
    assert!(!base_unc.has_qlim());
    let worker_unc = N1Worker::new_ac(base_unc);
    assert_eq!(worker_unc.allocation_stats().dc.current_bytes, 0);

    let mut grid_qlim = init_grid(net);
    let prep_qlim = prepare_n1_with_qlim(
        grid_qlim.world_mut(),
        Some(&[]),
        QlimOptions::default(),
        N1Initialization::BaseAc,
    )
    .expect("qlim prepare");
    let base_qlim = prep_qlim.base().baseline();
    assert!(base_qlim.has_qlim());
    let worker_qlim = N1Worker::new_ac(base_qlim);
    assert_eq!(worker_qlim.allocation_stats().dc.current_bytes, 0);

    // Qlim baseline and worker explicitly account for SharedQlimSpec / WorkerQlimState bytes.
    assert!(base_qlim.allocation_stats().pattern_bytes > base_unc.allocation_stats().pattern_bytes);
    assert!(
        base_qlim.allocation_stats().baseline_value_bytes
            > base_unc.allocation_stats().baseline_value_bytes
    );
    assert!(
        worker_qlim.allocation_stats().vector_bytes > worker_unc.allocation_stats().vector_bytes
    );
}

#[test]
fn delta_schur_and_global_backends_agree_to_machine_precision() {
    let base_net = load_network("cases/IEEE118/data.zip");
    let rvc = ieee118_rvc_groups_index();
    let opts = QlimOptions {
        tol: 1e-11,
        max_iter: 50,
        gamma_scale: 0.05,
        qlim_activation_tol: 1e-4,
        ..Default::default()
    };

    let mut grid_d = init_grid(base_net.clone());
    let prep_d = prepare_n1_with_qlim_backend(
        grid_d.world_mut(),
        Some(&rvc),
        opts,
        N1Initialization::BaseAc,
        N1QlimBackend::DeltaSchur,
    )
    .expect("prepare DeltaSchur");
    assert_eq!(
        prep_d.base().baseline().qlim_backend(),
        Some(N1QlimBackend::DeltaSchur)
    );

    let mut grid_g = init_grid(base_net.clone());
    let prep_g = prepare_n1_with_qlim_backend(
        grid_g.world_mut(),
        Some(&rvc),
        opts,
        N1Initialization::BaseAc,
        N1QlimBackend::Global,
    )
    .expect("prepare Global");
    assert_eq!(
        prep_g.base().baseline().qlim_backend(),
        Some(N1QlimBackend::Global)
    );

    // 1. 4-worker StatusOnly full N-1 agreement (both BaseAc and DcPerCase).
    for init in [N1Initialization::BaseAc, N1Initialization::DcPerCase] {
        let mut ev_d = Vec::new();
        let rep_d = prep_d
            .study()
            .unwrap()
            .execute(
                N1RunOptions {
                    config: N1Config {
                        workers: 4,
                        batch_size: 8,
                        max_iter: 50,
                        tolerance: 1e-10,
                        reporting: N1Reporting::StatusOnly,
                        ..Default::default()
                    },
                    initialization: Some(init),
                    emit_all: false,
                },
                |b| ev_d.extend(b.events),
            )
            .expect("DeltaSchur run");
        let mut ev_g = Vec::new();
        let rep_g = prep_g
            .study()
            .unwrap()
            .execute(
                N1RunOptions {
                    config: N1Config {
                        workers: 4,
                        batch_size: 8,
                        max_iter: 50,
                        tolerance: 1e-10,
                        reporting: N1Reporting::StatusOnly,
                        ..Default::default()
                    },
                    initialization: Some(init),
                    emit_all: false,
                },
                |b| ev_g.extend(b.events),
            )
            .expect("Global run");
        assert_eq!(rep_d.processed(), rep_g.processed());
        assert_eq!(rep_d.passed(), rep_g.passed());
        assert_eq!(rep_d.violated(), rep_g.violated());
        assert_eq!(rep_d.numerical_failed(), rep_g.numerical_failed());
        assert_eq!(rep_d.islanded(), rep_g.islanded());
        let rej_d: BTreeSet<_> = ev_d.iter().map(|e| e.outage).collect();
        let rej_g: BTreeSet<_> = ev_g.iter().map(|e| e.outage).collect();
        assert_eq!(rej_d, rej_g);
    }

    // 2. Machine-precision voltage parity (< 1e-10) on 10 non-islanded outages (lines + trafos).
    let base_d = prep_d.base().baseline();
    let cat_d = prep_d.base().catalog();
    let base_g = prep_g.base().baseline();
    let cat_g = prep_g.base().catalog();
    let topo = prep_d.topology();
    let mut w_d = N1Worker::new_ac(base_d);
    let mut p_d = WorkerPatchState::default();
    let mut w_g = N1Worker::new_ac(base_g);
    let mut p_g = WorkerPatchState::default();

    let mut checked = 0usize;
    for idx_d in prep_d.active_branches() {
        if topo
            .bridge_cut(idx_d)
            .is_some_and(|c| c.slackless_bus_count() > 0)
        {
            continue;
        }
        let id = cat_d.identities()[idx_d];
        let idx_g = cat_g
            .identities()
            .iter()
            .position(|&x| x == id)
            .expect("matching branch id");
        let t_d = OutageTask::for_ac_branch(base_d, cat_d, idx_d, checked).unwrap();
        let t_g = OutageTask::for_ac_branch(base_g, cat_g, idx_g, checked).unwrap();
        p_d.apply(&mut w_d, base_d, &t_d).unwrap();
        p_g.apply(&mut w_g, base_g, &t_g).unwrap();
        let sol_d = w_d.solve_ac_current(base_d, 50, 1e-11);
        let sol_g = w_g.solve_ac_current(base_g, 50, 1e-11);
        assert!(sol_d.converged, "DeltaSchur failed on {id:?}");
        assert!(sol_g.converged, "Global failed on {id:?}");

        let mut max_dv = 0.0_f64;
        for (perm_d, &orig) in base_d.from_perm().iter().enumerate() {
            let perm_g = base_g.to_perm()[orig];
            max_dv = max_dv.max((sol_d.voltage[perm_d] - sol_g.voltage[perm_g]).norm());
        }
        assert!(
            max_dv < 1e-10,
            "DeltaSchur vs Global max|dV| = {max_dv:.3e} >= 1e-10 on {id:?}"
        );
        checked += 1;
        if checked == 10 {
            break;
        }
    }
    assert_eq!(checked, 10);
}

#[test]
#[ignore]
fn bench_4workers_qlim_vs_unconstrained() {
    use std::time::Instant;

    for (name, rel_zip, max_cases) in [
        ("IEEE118", "cases/IEEE118/data.zip", usize::MAX),
        ("PEGASE9241", "cases/pegase9241/data.zip", 400),
    ] {
        let net = load_network(rel_zip);
        let opts = QlimOptions {
            tol: 1e-10,
            max_iter: 50,
            gamma_scale: 0.05,
            qlim_activation_tol: 1e-4,
            ..Default::default()
        };

        // Unconstrained 4-worker run
        let mut grid_u = init_grid(net.clone());
        let prep_u = prepare_n1(grid_u.world_mut()).expect("prep unconstrained");
        let study_u = prep_u.study().expect("study unconstrained");
        let faults_u: Vec<Entity> = study_u
            .all_branch_outages()
            .entities()
            .iter()
            .copied()
            .take(max_cases)
            .collect();
        let fault_set_u = N1FaultSet::out_of_service(faults_u);
        let t0 = Instant::now();
        let rep_u = study_u
            .run(
                &fault_set_u,
                N1RunOptions {
                    config: N1Config {
                        workers: 4,
                        batch_size: 8,
                        max_iter: 50,
                        tolerance: 1e-10,
                        reporting: N1Reporting::StatusOnly,
                        ..Default::default()
                    },
                    ..Default::default()
                },
                |_| {},
            )
            .expect("run unconstrained");
        let dt_u = t0.elapsed().as_secs_f64();

        // Box-MCP Q-limit 4-worker run
        let mut grid_q = init_grid(net);
        let prep_q = prepare_n1_with_qlim(
            grid_q.world_mut(),
            Some(&[]),
            opts,
            N1Initialization::BaseAc,
        )
        .expect("prep qlim");
        let study_q = prep_q.study().expect("study qlim");
        let faults_q: Vec<Entity> = study_q
            .all_branch_outages()
            .entities()
            .iter()
            .copied()
            .take(max_cases)
            .collect();
        let fault_set_q = N1FaultSet::out_of_service(faults_q);
        let t1 = Instant::now();
        let rep_q = study_q
            .run(
                &fault_set_q,
                N1RunOptions {
                    config: N1Config {
                        workers: 4,
                        batch_size: 8,
                        max_iter: 50,
                        tolerance: 1e-10,
                        reporting: N1Reporting::StatusOnly,
                        ..Default::default()
                    },
                    ..Default::default()
                },
                |_| {},
            )
            .expect("run qlim");
        let dt_q = t1.elapsed().as_secs_f64();

        let shared_u = prep_u.base().baseline().allocation_stats();
        let shared_q = prep_q.base().baseline().allocation_stats();
        let worker_u = N1Worker::new_ac(prep_u.base().baseline()).allocation_stats();
        let worker_q = N1Worker::new_ac(prep_q.base().baseline()).allocation_stats();

        println!(
            "[{name}] Unconstrained (4T): solved={} islands={} failed={} wall={:.4}s ({:.1} cases/s) factor={} refactor={} shared_kb={:.1} worker_vec_kb={:.1}",
            rep_u.solve.processed,
            rep_u.islanded(),
            rep_u.numerical_failed(),
            dt_u,
            rep_u.solve.processed as f64 / dt_u.max(1e-9),
            rep_u.solve.linear.factor_calls,
            rep_u.solve.linear.refactor_calls,
            (shared_u.pattern_bytes + shared_u.baseline_value_bytes + shared_u.symbolic_bytes)
                as f64
                / 1024.0,
            worker_u.vector_bytes as f64 / 1024.0,
        );
        println!(
            "[{name}] Box-MCP Qlim  (4T): solved={} islands={} failed={} wall={:.4}s ({:.1} cases/s) factor={} refactor={} shared_kb={:.1} worker_vec_kb={:.1} overhead={:.2}x",
            rep_q.solve.processed,
            rep_q.islanded(),
            rep_q.numerical_failed(),
            dt_q,
            rep_q.solve.processed as f64 / dt_q.max(1e-9),
            rep_q.solve.linear.factor_calls,
            rep_q.solve.linear.refactor_calls,
            (shared_q.pattern_bytes + shared_q.baseline_value_bytes + shared_q.symbolic_bytes)
                as f64
                / 1024.0,
            worker_q.vector_bytes as f64 / 1024.0,
            dt_q / dt_u.max(1e-9),
        );
    }
}
