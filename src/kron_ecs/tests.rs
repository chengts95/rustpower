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

#[cfg(feature = "arrow")]
fn find_activsg70k_arrow() -> Option<String> {
    let dir = env::var("CARGO_MANIFEST_DIR").unwrap();
    [
        env::var("RUSTPOWER_70K_ARROW").ok(),
        Some(format!("{dir}/cases/activsg70k_arrow.zip")),
        Some(format!(
            "{dir}/paper/qlim_rvc/benchmarks/cases/activsg70k_arrow.zip"
        )),
    ]
    .into_iter()
    .flatten()
    .find(|p| std::path::Path::new(p).exists())
}

#[cfg(feature = "arrow")]
#[test]
#[ignore = "ACTIVSg70k large-scale test; run with --release -- --ignored"]
fn stage1_unconstrained_passthrough_activsg70k() {
    use crate::basic::ecs::elements::{VBusPu, bus::BusID};
    use crate::basic::ecs::powerflow::systems::PowerFlowMat;
    use crate::basic::newtonpf::newton_pf;
    use crate::basic::solver::DefaultSolver;
    use crate::io::archive::aurora_format::ArchiveSnapshotRes;
    use bevy_archive::binary_archive::WorldArrowSnapshot;
    use nalgebra::DVector;
    use num_complex::Complex64;
    use std::fs;

    let Some(arrow_path) = find_activsg70k_arrow() else {
        println!("Skipping 70k Stage 1 test: activsg70k_arrow.zip not present");
        return;
    };
    let raw = fs::read(&arrow_path).unwrap();
    let snap = WorldArrowSnapshot::from_zip(&raw).unwrap();
    let mut app = default_app();
    let reg = app
        .world()
        .get_resource::<ArchiveSnapshotRes>()
        .unwrap()
        .0
        .case_file_reg
        .clone();
    snap.to_world_reg(app.world_mut(), &reg).unwrap();
    let mut v_init_pairs: Vec<(usize, Complex64)> = {
        let mut q = app.world_mut().query::<(&BusID, &VBusPu)>();
        q.iter(app.world())
            .map(|(id, v)| (id.0 as usize, v.0))
            .collect()
    };
    v_init_pairs.sort_by_key(|&(id, _)| id);
    let v_init_orig: Vec<Complex64> = v_init_pairs.into_iter().map(|(_, v)| v).collect();

    // Build PowerFlowMat, then install the Arrow warm-start voltages.
    app.update();
    {
        let mut mat = app.world_mut().resource_mut::<PowerFlowMat>();
        let n = mat.v_bus_init.len();
        mat.v_bus_init = DVector::from_fn(n, |p, _| v_init_orig[mat.from_perm[p]]);
    }

    // Unconstrained reference via standard `newton_pf` on the exact same `PowerFlowMat`.
    let ref_v_orig = {
        let mat = app.world().resource::<PowerFlowMat>();
        let mut solver = DefaultSolver::default();
        let (v_perm, _) = newton_pf(
            &mat.y_bus,
            &mat.s_bus,
            &mat.v_bus_init,
            mat.npv,
            mat.npq,
            Some(1e-10),
            Some(25),
            &mut solver,
            None,
        )
        .expect("70k unconstrained newton_pf reference must converge");
        let mut v_orig = vec![Complex64::new(0.0, 0.0); v_perm.len()];
        for (p, &v) in v_perm.iter().enumerate() {
            v_orig[mat.from_perm[p]] = v;
        }
        v_orig
    };

    let mut host =
        KronHost::<crate::basic::solver::DefaultSolver>::from_world_unconstrained(app.world_mut())
            .expect("70k from_world_unconstrained");

    let opts = HostSolveOptions {
        tol: 1e-10,
        max_iter: 25,
        ..Default::default()
    };
    let rep_cold = host.solve(&opts);
    assert!(rep_cold.converged, "70k cold failed: {:?}", rep_cold.error);
    assert_eq!(rep_cold.symbolic_builds, 1);

    let rep_warm = host.solve(&opts);
    assert!(rep_warm.converged, "70k warm failed: {:?}", rep_warm.error);
    assert_eq!(rep_warm.symbolic_builds, 1);

    let max_dv = ref_v_orig
        .iter()
        .zip(rep_warm.v_orig.iter())
        .map(|(a, b)| (a - b).norm())
        .fold(0.0_f64, f64::max);
    println!(
        "[Stage 1 ACTIVSg 70k] it={} mis={:.2e} max|dV|={max_dv:.3e} cold={:.1}ms warm={:.1}ms (asm={:.1} fac={:.1} res={:.1})",
        rep_warm.iterations,
        rep_warm.max_mismatch,
        rep_cold.elapsed.as_secs_f64() * 1e3,
        rep_warm.elapsed.as_secs_f64() * 1e3,
        rep_warm.timings.assemble.as_secs_f64() * 1e3,
        rep_warm.timings.factor.as_secs_f64() * 1e3,
        rep_warm.timings.resolve.as_secs_f64() * 1e3,
    );
    assert!(rep_warm.max_mismatch < 1e-10, "70k residual too large");
    assert!(max_dv < 1e-12, "70k voltage mismatch {max_dv:.3e}");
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

#[cfg(feature = "arrow")]
#[test]
#[ignore = "ACTIVSg70k large-scale test; run with --release -- --ignored"]
fn stage2_archetypes_activsg70k_0rvc_and_565rvc_parity() {
    use crate::basic::ecs::elements::{VBusPu, bus::BusID};
    use crate::basic::solver::DefaultSolver;
    use crate::io::archive::aurora_format::ArchiveSnapshotRes;
    use crate::qlim::model::RemoteVoltageGroups;
    use bevy_archive::binary_archive::WorldArrowSnapshot;
    use num_complex::Complex64;
    use std::fs;

    let Some(arrow_path) = find_activsg70k_arrow() else {
        println!("Skipping 70k Stage 2 test: activsg70k_arrow.zip not present");
        return;
    };
    let raw = fs::read(&arrow_path).unwrap();
    let snap = WorldArrowSnapshot::from_zip(&raw).unwrap();
    let mut app = default_app();
    let reg = app
        .world()
        .get_resource::<ArchiveSnapshotRes>()
        .unwrap()
        .0
        .case_file_reg
        .clone();
    snap.to_world_reg(app.world_mut(), &reg).unwrap();
    let mut v_init_pairs: Vec<(usize, Complex64)> = {
        let mut q = app.world_mut().query::<(&BusID, &VBusPu)>();
        q.iter(app.world())
            .map(|(id, v)| (id.0 as usize, v.0))
            .collect()
    };
    v_init_pairs.sort_by_key(|&(id, _)| id);
    let v_init_orig: Vec<Complex64> = v_init_pairs.into_iter().map(|(_, v)| v).collect();
    let all_rvc = app
        .world()
        .get_resource::<RemoteVoltageGroups>()
        .unwrap()
        .0
        .clone();
    app.update();

    let h_opts = HostSolveOptions {
        tol: 1e-8,
        max_iter: 25,
        ..Default::default()
    };

    for (label, rvc_slice) in [("0-RVC", &[][..]), ("565-RVC", &all_rvc[..])] {
        // Full 70k uncondensed reference (`enable_plant_condensation = false`).
        let uncondensed_bundle = ExtractedGridBundle::from_world(
            app.world_mut(),
            Some(rvc_slice),
            Some(&v_init_orig),
            false,
        )
        .unwrap();
        let mut ref_host =
            uncondensed_bundle.into_host::<DefaultSolver>(QlimControlConfig::default());
        let _ = ref_host.solve(&h_opts);
        let ref_rep = ref_host.solve(&h_opts);
        assert!(
            ref_rep.converged,
            "70k {label} uncondensed ref failed: {:?}",
            ref_rep.error
        );
        let ref_v = collect_full_voltages(ref_host.world_mut());
        let ref_st = collect_bus_status(ref_host.world_mut());
        let ref_rvc = collect_remote_results(ref_host.world_mut(), rvc_slice.len());

        let (mut host, n_rvc) = build_constrained_host(
            app.world_mut(),
            Some(rvc_slice),
            Some(&v_init_orig),
            QlimControlConfig::default(),
        )
        .unwrap();
        let _ = host.solve(&h_opts);
        let rep = host.solve(&h_opts);
        assert!(rep.converged, "70k {label} Stage 2 failed: {:?}", rep.error);
        assert_eq!(rep.symbolic_builds, 1);

        let v_full = collect_full_voltages(host.world_mut());
        let bus_st = collect_bus_status(host.world_mut());
        let max_dv = ref_v
            .iter()
            .zip(v_full.iter())
            .map(|(a, b)| (a - b).norm())
            .fold(0.0_f64, f64::max);
        println!(
            "[Stage 2 ACTIVSg 70k {label}] uncond={:.1}ms cond={:.1}ms (pre={:.1} asm={:.1} fac={:.1} res={:.1} sch={:.1} post={:.1}) it={} k_max={} resolves={} max|dV|={max_dv:.3e}",
            ref_rep.elapsed.as_secs_f64() * 1e3,
            rep.elapsed.as_secs_f64() * 1e3,
            rep.timings.pre_update.as_secs_f64() * 1e3,
            rep.timings.assemble.as_secs_f64() * 1e3,
            rep.timings.factor.as_secs_f64() * 1e3,
            rep.timings.resolve.as_secs_f64() * 1e3,
            rep.timings.schur.as_secs_f64() * 1e3,
            rep.timings.post_update.as_secs_f64() * 1e3,
            rep.iterations,
            rep.k_max,
            rep.resolves,
        );
        assert!(max_dv < 1e-10, "70k {label} voltage mismatch {max_dv:.3e}");
        assert_eq!(ref_st, bus_st, "70k {label} bus_status mismatch");
        if n_rvc > 0 {
            let rvc_res = collect_remote_results(host.world_mut(), n_rvc);
            assert_eq!(rvc_res.len(), ref_rvc.len());
            for (a, b) in ref_rvc.iter().zip(rvc_res.iter()) {
                assert_eq!(a.status, b.status);
                assert!((a.v_actual_pu - b.v_actual_pu).abs() < 1e-10);
            }
        }
    }
}

/// Helper to build a minimal `HostGrid` from raw branch admittances and bus partition `[PQ | PV | Slack]`.
fn build_synthetic_host_grid(
    n_host: usize,
    npq: usize,
    npv: usize,
    branches: &[(usize, usize, num_complex::Complex64)],
    extra_shunts: &[(usize, num_complex::Complex64)],
    s_base_pu: Vec<num_complex::Complex64>,
    v_init: Vec<num_complex::Complex64>,
) -> HostGrid {
    use crate::basic::jacobian_cache::{JacobianCache, mirror_positions};
    use nalgebra_sparse::{CooMatrix, CscMatrix};
    use num_complex::Complex64;

    let mut coo = CooMatrix::new(n_host, n_host);
    for i in 0..n_host {
        coo.push(i, i, Complex64::new(0.0, 0.0));
    }
    for &(u, v, y) in branches {
        coo.push(u, u, y);
        coo.push(v, v, y);
        coo.push(u, v, -y);
        coo.push(v, u, -y);
    }
    for &(u, y_sh) in extra_shunts {
        coo.push(u, u, y_sh);
    }
    let y_host = CscMatrix::from(&coo);
    let mirror = mirror_positions(&y_host);
    let j_pat =
        JacobianCache::build_from_permuted(y_host.col_offsets(), y_host.row_indices(), npv, npq);
    let perm_to_orig: Vec<usize> = (0..n_host).collect();
    let orig_to_host_perm: Vec<usize> = (0..n_host).collect();
    let s_dir_pu = s_base_pu.clone();
    HostGrid {
        n_host,
        npq,
        npv,
        n_static_slack: n_host - npq - npv,
        n_dyn: 0,
        n_aux: 0,
        sbase: 100.0,
        y_host,
        mirror,
        j_pat,
        s_base_pu,
        s_dir_pu,
        v_init,
        perm_to_orig,
        orig_to_host_perm,
        n_orig_buses: n_host,
    }
}

#[test]
fn stage3_vpp_recursive_b1_b2_bess_and_cross_area_cyber_command() {
    use crate::basic::solver::DefaultSolver;
    use crate::qlim::model::{LocalPvSpec, PreparedRemoteGroup, PreparedRemoteMember};
    use num_complex::Complex64;

    // 6-bus meshed AC system split into:
    //   Parent Host (3 buses): perm 0 = PQ(bus1), perm 1 = PQ(bus2), perm 2 = Slack(bus0)
    //   Child VPP   (3 buses): perm 0 = PQ(bus3), perm 1 = PQ(bus5), perm 2 = PV/BESS(bus4) (0 slack inside child!)
    let y_line = |r: f64, x: f64| Complex64::new(1.0, 0.0) / Complex64::new(r, x);
    let y_p01 = y_line(0.02, 0.08); // parent slack(2) <-> parent bus 0
    let y_p02 = y_line(0.025, 0.10); // parent slack(2) <-> parent bus 1
    let y_p12 = y_line(0.03, 0.12); // parent bus 0 <-> parent bus 1
    let y_c01 = y_line(0.02, 0.09); // child bus 0 <-> child bus 1
    let y_c02 = y_line(0.015, 0.07); // child bus 0 <-> child BESS(2)
    let y_c12 = y_line(0.02, 0.08); // child bus 1 <-> child BESS(2)
    let y_tie1 = y_line(0.018, 0.075); // parent bus 0 <-> child bus 0
    let y_tie2 = y_line(0.022, 0.095); // parent bus 1 <-> child bus 1

    let s_parent = vec![
        Complex64::new(-0.55, -0.20), // parent perm 0
        Complex64::new(-0.70, -0.35), // parent perm 1
        Complex64::new(0.0, 0.0),     // parent slack 2
    ];
    let s_child = vec![
        Complex64::new(-0.45, -0.18), // child perm 0
        Complex64::new(-0.40, -0.22), // child perm 1
        Complex64::new(0.30, -0.05),  // child BESS perm 2 (P_net=0.30, Q_fixed=-0.05)
    ];

    // --- Sub-test A: b = 1 tie-line AND b = 2 tie-lines with Child BESS hitting local Q-limit ---
    for n_ties in [1usize, 2usize] {
        // 1. Monolithic 6-bus reference:
        //    [PQ: p0(0), p1(1), c0(2), c1(3) | PV: c_bess(4) | Slack: p_slack(5)]
        let mut mono_branches = vec![
            (5, 0, y_p01),
            (5, 1, y_p02),
            (0, 1, y_p12),
            (2, 3, y_c01),
            (2, 4, y_c02),
            (3, 4, y_c12),
            (0, 2, y_tie1),
        ];
        if n_ties == 2 {
            mono_branches.push((1, 3, y_tie2));
        }
        let mono_s = vec![
            s_parent[0],
            s_parent[1],
            s_child[0],
            s_child[1],
            s_child[2],
            s_parent[2],
        ];
        let mono_v_init = vec![
            Complex64::new(1.0, 0.0),
            Complex64::new(1.0, 0.0),
            Complex64::new(1.0, 0.0),
            Complex64::new(1.0, 0.0),
            Complex64::new(1.03, 0.0), // BESS v_set = 1.03 (will hit Q_max = 0.15!)
            Complex64::new(1.02, 0.0), // Slack
        ];
        let mono_grid =
            build_synthetic_host_grid(6, 4, 1, &mono_branches, &[], mono_s, mono_v_init);
        let mut mono_b =
            KronHost::<DefaultSolver>::builder(mono_grid, HostEntityCatalog::default())
                .insert_resource(QlimControlConfig::default())
                .add_plugin(MeshedPvPlugin);
        mono_b.world_mut().spawn((
            MeshedPvSpec {
                local: LocalPvSpec {
                    perm_bus: 4,
                    orig_bus: 4,
                    v_set_pu: 1.03,
                    q_fixed_pu: -0.05,
                    q_min_pu: -0.15,
                    q_max_pu: 0.15,
                    b_scale: 15.0,
                },
                bus_entity: None,
            },
            MeshedPvState::default(),
        ));
        let mut mono_host = mono_b.build();
        let h_opts = HostSolveOptions {
            tol: 1e-11,
            max_iter: 30,
            ..Default::default()
        };
        let mono_rep = mono_host.solve(&h_opts);
        assert!(
            mono_rep.converged,
            "mono b={n_ties} failed: {:?}",
            mono_rep.error
        );

        // 2. Recursive Parent KronHost + Child VirtualPowerPlantMesh (with its own MeshedPvPlugin!)
        let mut child_shunts = vec![(0, y_tie1)];
        let mut ties = vec![VppTieLine {
            parent_perm_bus: 0,
            child_perm_bus: 0,
            y_pp: y_tie1,
            y_pc: -y_tie1,
            y_cp: -y_tie1,
            y_cc: y_tie1,
        }];
        if n_ties == 2 {
            child_shunts.push((1, y_tie2));
            ties.push(VppTieLine {
                parent_perm_bus: 1,
                child_perm_bus: 1,
                y_pp: y_tie2,
                y_pc: -y_tie2,
                y_cp: -y_tie2,
                y_cc: y_tie2,
            });
        }
        let child_grid = build_synthetic_host_grid(
            3,
            2,
            1,
            &[(0, 1, y_c01), (0, 2, y_c02), (1, 2, y_c12)],
            &child_shunts,
            s_child.clone(),
            vec![
                Complex64::new(1.0, 0.0),
                Complex64::new(1.0, 0.0),
                Complex64::new(1.03, 0.0),
            ],
        );
        let mut child_b =
            KronHost::<DefaultSolver>::builder(child_grid, HostEntityCatalog::default())
                .insert_resource(QlimControlConfig::default())
                .add_plugin(MeshedPvPlugin);
        child_b.world_mut().spawn((
            MeshedPvSpec {
                local: LocalPvSpec {
                    perm_bus: 2,
                    orig_bus: 2,
                    v_set_pu: 1.03,
                    q_fixed_pu: -0.05,
                    q_min_pu: -0.15,
                    q_max_pu: 0.15,
                    b_scale: 15.0,
                },
                bus_entity: None,
            },
            MeshedPvState::default(),
        ));
        let child_host = child_b.build();

        let parent_grid = build_synthetic_host_grid(
            3,
            2,
            0,
            &[(2, 0, y_p01), (2, 1, y_p02), (0, 1, y_p12)],
            &[],
            s_parent.clone(),
            vec![
                Complex64::new(1.0, 0.0),
                Complex64::new(1.0, 0.0),
                Complex64::new(1.02, 0.0),
            ],
        );
        let mut parent_b =
            KronHost::<DefaultSolver>::builder(parent_grid, HostEntityCatalog::default())
                .insert_resource(QlimControlConfig::default())
                .add_plugin(VirtualPowerPlantPlugin::<DefaultSolver>::default());
        parent_b.world_mut().spawn(VirtualPowerPlantMesh::new(
            "vpp_118",
            child_host,
            ties,
            vec![],
        ));
        let mut parent_host = parent_b.build();
        let rep = parent_host.solve(&h_opts);
        assert!(rep.converged, "VPP b={n_ties} failed: {:?}", rep.error);
        if n_ties == 1 {
            assert_eq!(
                rep.k_max, 0,
                "b=1 VPP must require ZERO Schur ports on parent!"
            );
        }

        // Compare all 6 voltages against monolithic solve!
        let pv = &rep.v_host;
        let cv = {
            let mut q = parent_host
                .world_mut()
                .query::<&VirtualPowerPlantMesh<DefaultSolver>>();
            q.iter(parent_host.world())
                .next()
                .unwrap()
                .child
                .state()
                .v
                .clone()
        };
        let v_rec = [pv[0], pv[1], cv[0], cv[1], cv[2], pv[2]];
        let max_dv = mono_rep
            .v_host
            .iter()
            .zip(v_rec.iter())
            .map(|(a, b)| (a - b).norm())
            .fold(0.0_f64, f64::max);
        println!(
            "[Stage 3 VPP b={n_ties} w/ internal BESS Q-limit] it={} parent_k_max={} max|dV|={max_dv:.3e} sym={}",
            rep.iterations, rep.k_max, rep.symbolic_builds
        );
        assert!(
            max_dv < 1e-11,
            "VPP b={n_ties} voltage mismatch {max_dv:.3e}"
        );
    }

    // --- Sub-test B: b = 2 tie-lines + Parent Cyber Command -> Child BESS + Dynamic Command Toggle ---
    let h_opts = HostSolveOptions {
        tol: 1e-11,
        max_iter: 30,
        ..Default::default()
    };
    let target_v1 = 1.010;
    let target_v2 = 1.020;

    // Monolithic 6-bus reference with RemoteRvc regulating parent bus 1 via child BESS bus 4 (PQ in base!).
    let mono_branches = vec![
        (5, 0, y_p01),
        (5, 1, y_p02),
        (0, 1, y_p12),
        (2, 3, y_c01),
        (2, 4, y_c02),
        (3, 4, y_c12),
        (0, 2, y_tie1),
        (1, 3, y_tie2),
    ];
    let mono_grid = build_synthetic_host_grid(
        6,
        5,
        0,
        &mono_branches,
        &[],
        vec![
            s_parent[0],
            s_parent[1],
            s_child[0],
            s_child[1],
            s_child[2],
            s_parent[2],
        ],
        vec![
            Complex64::new(1.0, 0.0),
            Complex64::new(1.0, 0.0),
            Complex64::new(1.0, 0.0),
            Complex64::new(1.0, 0.0),
            Complex64::new(1.0, 0.0),
            Complex64::new(1.02, 0.0),
        ],
    );
    let mut mono_b = KronHost::<DefaultSolver>::builder(mono_grid, HostEntityCatalog::default())
        .insert_resource(QlimControlConfig::default())
        .add_plugin(RemoteRvcPlugin);
    let rvc_spec = RemoteRvcSpec {
        rvc_group_idx: 0,
        group: PreparedRemoteGroup {
            target_perm_bus: 1,
            target_orig_bus: 1,
            v_set_pu: target_v1,
            members: vec![PreparedRemoteMember {
                perm_bus: 4,
                orig_bus: 4,
                alpha: 1.0,
                q0_pu: 0.0,
                q_min_pu: -2.0,
                q_max_pu: 2.0,
            }],
            lambda_min: -2.0,
            lambda_max: 2.0,
            b_scale: 15.0,
        },
    };
    let rvc_st = RemoteRvcState::from_spec(&rvc_spec);
    mono_b.world_mut().spawn((rvc_spec, rvc_st));
    let mut mono_host = mono_b.build();
    let mono_rep = mono_host.solve(&h_opts);
    assert!(mono_rep.converged, "mono cyber ref failed");

    // Recursive Parent + Child VPP with VppCyberCommand targeting parent bus 1 using child BESS bus 2!
    let child_grid = build_synthetic_host_grid(
        3,
        3,
        0,
        &[(0, 1, y_c01), (0, 2, y_c02), (1, 2, y_c12)],
        &[(0, y_tie1), (1, y_tie2)],
        s_child.clone(),
        vec![Complex64::new(1.0, 0.0); 3],
    );
    let child_host =
        KronHost::<DefaultSolver>::builder(child_grid, HostEntityCatalog::default()).build();
    let parent_grid = build_synthetic_host_grid(
        3,
        2,
        0,
        &[(2, 0, y_p01), (2, 1, y_p02), (0, 1, y_p12)],
        &[],
        s_parent.clone(),
        vec![
            Complex64::new(1.0, 0.0),
            Complex64::new(1.0, 0.0),
            Complex64::new(1.02, 0.0),
        ],
    );
    let mut parent_b =
        KronHost::<DefaultSolver>::builder(parent_grid, HostEntityCatalog::default())
            .insert_resource(QlimControlConfig::default())
            .add_plugin(VirtualPowerPlantPlugin::<DefaultSolver>::default());
    parent_b.world_mut().spawn(VirtualPowerPlantMesh::new(
        "vpp_bess",
        child_host,
        vec![
            VppTieLine {
                parent_perm_bus: 0,
                child_perm_bus: 0,
                y_pp: y_tie1,
                y_pc: -y_tie1,
                y_cp: -y_tie1,
                y_cc: y_tie1,
            },
            VppTieLine {
                parent_perm_bus: 1,
                child_perm_bus: 1,
                y_pp: y_tie2,
                y_pc: -y_tie2,
                y_cp: -y_tie2,
                y_cc: y_tie2,
            },
        ],
        vec![VppCyberCommand::new(
            1,
            target_v1,
            15.0,
            vec![VppCyberMember {
                child_perm_bus: 2,
                alpha: 1.0,
                q0_pu: 0.0,
                q_min_pu: -2.0,
                q_max_pu: 2.0,
            }],
        )],
    ));
    let mut parent_host = parent_b.build();

    // Solve 1: Cyber command ON at target_v1 -> exact match to monolithic 6-bus RVC!
    let r1 = parent_host.solve(&h_opts);
    assert!(r1.converged, "VPP cyber solve 1 failed: {:?}", r1.error);
    assert_eq!(r1.symbolic_builds, 1);
    let cv1 = {
        let mut q = parent_host
            .world_mut()
            .query::<&VirtualPowerPlantMesh<DefaultSolver>>();
        q.iter(parent_host.world())
            .next()
            .unwrap()
            .child
            .state()
            .v
            .clone()
    };
    let v_rec1 = [
        r1.v_host[0],
        r1.v_host[1],
        cv1[0],
        cv1[1],
        cv1[2],
        r1.v_host[2],
    ];
    let max_dv1 = mono_rep
        .v_host
        .iter()
        .zip(v_rec1.iter())
        .map(|(a, b)| (a - b).norm())
        .fold(0.0_f64, f64::max);
    assert!((r1.v_host[1].norm() - target_v1).abs() < 1e-10);
    assert!(max_dv1 < 1e-11, "VPP cyber mismatch {max_dv1:.3e}");

    // Solve 2: Dynamically retarget setpoint via VppCommandPipe -> 0 parent symbolic rebuilds!
    parent_host
        .world_mut()
        .resource_mut::<VppCommandPipe>()
        .queue
        .push(VppCommand::SetCyberSetpoint {
            vpp_name: "vpp_bess".into(),
            cmd_idx: 0,
            v_set_pu: target_v2,
        });
    let r2 = parent_host.solve(&h_opts);
    assert!(r2.converged);
    assert_eq!(
        r2.symbolic_builds, 1,
        "Dynamic VPP command must NEVER rebuild parent KLU!"
    );
    assert!((r2.v_host[1].norm() - target_v2).abs() < 1e-10);

    // Solve 3: Dynamically disable cyber command via VppCommandPipe -> 0 parent symbolic rebuilds!
    parent_host
        .world_mut()
        .resource_mut::<VppCommandPipe>()
        .queue
        .push(VppCommand::SetCyberEnabled {
            vpp_name: "vpp_bess".into(),
            cmd_idx: 0,
            enabled: false,
        });
    let r3 = parent_host.solve(&h_opts);
    assert!(r3.converged);
    assert_eq!(
        r3.symbolic_builds, 1,
        "Disabling VPP command must NEVER rebuild parent KLU!"
    );
    println!(
        "[Stage 3 VPP b=2 + Cross-Area Cyber Cmd] dv={max_dv1:.3e} v_t1={:.6} v_t2={:.6} v_off={:.6} parent_sym={}",
        r1.v_host[1].norm(),
        r2.v_host[1].norm(),
        r3.v_host[1].norm(),
        r3.symbolic_builds
    );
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

#[cfg(feature = "arrow")]
#[test]
#[ignore]
fn stage4_activsg70k_cpf_curve_demo() {
    use crate::basic::ecs::elements::{VBusPu, bus::BusID};
    use crate::basic::solver::DefaultSolver;
    use crate::cpf::{CpfOptions, CpfRunOptions, run_continuation_driver};
    use crate::io::archive::aurora_format::ArchiveSnapshotRes;
    use bevy_archive::binary_archive::WorldArrowSnapshot;
    use num_complex::Complex64;
    use std::fs;
    use std::time::Instant;

    let Some(arrow_path) = find_activsg70k_arrow() else {
        println!("Skipping 70k CPF demo: activsg70k_arrow.zip not present");
        return;
    };
    let raw = fs::read(&arrow_path).unwrap();
    let snap = WorldArrowSnapshot::from_zip(&raw).unwrap();
    let mut app = default_app();
    let reg = app
        .world()
        .get_resource::<ArchiveSnapshotRes>()
        .unwrap()
        .0
        .case_file_reg
        .clone();
    snap.to_world_reg(app.world_mut(), &reg).unwrap();
    let mut v_init_pairs: Vec<(usize, Complex64)> = {
        let mut q = app.world_mut().query::<(&BusID, &VBusPu)>();
        q.iter(app.world())
            .map(|(id, v)| (id.0 as usize, v.0))
            .collect()
    };
    v_init_pairs.sort_by_key(|&(id, _)| id);
    let v_init_orig: Vec<Complex64> = v_init_pairs.into_iter().map(|(_, v)| v).collect();
    app.update();

    let bundle =
        ExtractedGridBundle::from_world(app.world_mut(), Some(&[]), Some(&v_init_orig), true)
            .unwrap();
    println!(
        "[70k CPF Setup] host_buses={} (npq={}, npv={}) term_plants={} meshed_pv={}",
        bundle.grid.n_host,
        bundle.grid.npq,
        bundle.grid.npv,
        bundle.terminal_units.len(),
        bundle.meshed_pvs.len(),
    );
    let host = bundle
        .into_builder::<DefaultSolver>(QlimControlConfig {
            gamma_scale: 0.05,
            qlim_activation_tol: 1e-4,
            enable_local_qlim: true,
            allow_pv_release: true,
            ..Default::default()
        })
        .add_plugin(CpfBorderPlugin)
        .build();

    let mut kernel = KronCpfKernel::new(
        host,
        0,
        HostSolveOptions {
            tol: 1e-6,
            max_iter: 20,
            use_fused_schur: true,
            ..Default::default()
        },
    );

    let cpf_opts = CpfRunOptions {
        cpf: CpfOptions {
            step0: 2.0,
            step_max: 6.0,
            step_min: 5e-3,
            step_grow: 1.25,
            step_shrink: 0.5,
            max_points: 50,
            tol: 1e-6,
            base_max_iter: 25,
            max_corr_iter: 15,
        },
        base_lambda: 1.0,
        trace_lower_branch_points: 4,
        track_spectral: false,
    };

    let t0 = Instant::now();
    let rep = run_continuation_driver(&mut kernel, &cpf_opts).expect("70k CPF failed");
    let elapsed = t0.elapsed();
    let sym_builds = kernel
        .host()
        .world()
        .resource::<MatrixWorkspace<DefaultSolver>>()
        .symbolic_builds;

    // Identify the weakest bus at the nose / last point for PV curve display.
    let ref_pt = rep.points.last().unwrap();
    let (weak_bus, _) = ref_pt
        .voltage
        .iter()
        .enumerate()
        .map(|(i, v)| (i, v.norm()))
        .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
        .unwrap();

    println!(
        "\n=== ACTIVSg 70k Q-Limited CPF Trace (kron_ecs) ===\n\
         termination={:?}  bifurcation={:?}  lambda_max={:.6}  points={}  fac={}  res={}  sym={}  elapsed={:.2}s\n\
         weakest_bus={weak_bus}",
        rep.termination,
        rep.bifurcation,
        rep.lambda_max(),
        rep.points.len(),
        rep.stats.factorizations,
        rep.stats.resolves,
        sym_builds,
        elapsed.as_secs_f64(),
    );
    println!(
        "{:>4} {:>10} {:>10} {:>10} {:>8} {:>8} {:>6} {:>11} {:>4}",
        "pt", "lambda", "V(weak)", "V_min", "Qmax", "Qmin", "k_brd", "t_lambda", "it"
    );
    for (idx, pt) in rep.points.iter().enumerate() {
        let vmin = pt
            .voltage
            .iter()
            .map(|v| v.norm())
            .fold(f64::INFINITY, f64::min);
        let vw = pt.voltage[weak_bus].norm();
        println!(
            "{:>4} {:>10.6} {:>10.5} {:>10.5} {:>8} {:>8} {:>6} {:>11.5e} {:>4}",
            idx,
            pt.lambda,
            vw,
            vmin,
            pt.clamped_qmax,
            pt.clamped_qmin,
            pt.active_border_k,
            pt.t_lambda,
            pt.corrector_iterations,
        );
    }
    assert_eq!(
        sym_builds, 1,
        "70k CPF must keep KLU symbolic invariant (sym == 1)!"
    );
    assert!(
        rep.points.len() >= 3,
        "70k CPF must trace multiple continuation points"
    );
}

#[test]
#[ignore]
fn stage3_real_pegase9241_plus_ieee118_vpp_live_dispatch_demo() {
    use crate::basic::jacobian_cache::{JacobianCache, mirror_positions};
    use crate::basic::solver::DefaultSolver;
    use crate::qlim::model::BusQStatus;
    use nalgebra_sparse::{CooMatrix, CscMatrix};
    use num_complex::Complex64;

    // 1. Load real PEGASE 9241 (Parent) and real IEEE 118 (Child VPP).
    let mut app9241 = load_case_app("cases/pegase9241/data.zip");
    let mut app118 = load_case_app("cases/IEEE118/data.zip");

    // Solve IEEE 118 standalone first to get its balanced slack injection so it starts near 0 MW tie shock.
    let mut b118 =
        ExtractedGridBundle::from_world(app118.world_mut(), Some(&[]), None, true).unwrap();
    let n118_host = b118.grid.n_host;
    let npq118 = b118.grid.npq;
    let npv118 = b118.grid.npv;
    let n118_slack = n118_host - (npq118 + npv118);
    assert_eq!(n118_slack, 1, "IEEE 118 has 1 slack bus");

    let v118_base_host = {
        let mut tmp_host =
            ExtractedGridBundle::from_world(app118.world_mut(), Some(&[]), None, true)
                .unwrap()
                .into_host::<DefaultSolver>(QlimControlConfig::default());
        let r = tmp_host.solve(&HostSolveOptions {
            tol: 1e-10,
            max_iter: 25,
            ..Default::default()
        });
        assert!(r.converged);
        r.v_host
    };
    // Compute IEEE 118's base slack power injection S_slack = V_slack * (Y_118 * V_118)^* so converting
    // slack -> PQ preserves IEEE 118's internal generation/load balance!
    let slack_perm_old = npq118 + npv118;
    let s_slack_base = {
        let cp = b118.grid.y_host.col_offsets();
        let ri = b118.grid.y_host.row_indices();
        let yv = b118.grid.y_host.values();
        let mut i_slack = Complex64::new(0.0, 0.0);
        for col in 0..n118_host {
            for p in cp[col]..cp[col + 1] {
                if ri[p] == slack_perm_old {
                    i_slack += yv[p] * v118_base_host[col];
                }
            }
        }
        v118_base_host[slack_perm_old] * i_slack.conj()
    };

    // Pick two ADJACENT PQ buses on PEGASE 9241 (same substation area, close voltage angles!)
    // and solve PEGASE 9241 base once to read their converged phase angle for synchroscope alignment.
    let b9241 =
        ExtractedGridBundle::from_world(app9241.world_mut(), Some(&[]), None, true).unwrap();
    let n9241_host = b9241.grid.n_host;
    let n9241_term = b9241.terminal_units.len();
    let n9241_mpv = b9241.meshed_pvs.len();
    let v9241_base_host = {
        let mut tmp9 = ExtractedGridBundle::from_world(app9241.world_mut(), Some(&[]), None, true)
            .unwrap()
            .into_host::<DefaultSolver>(QlimControlConfig::default());
        let r = tmp9.solve(&HostSolveOptions {
            tol: 1e-8,
            max_iter: 25,
            ..Default::default()
        });
        assert!(r.converged);
        r.v_host
    };
    let (p_tie0, p_tie1, p_target_bscale) = {
        let cp = b9241.grid.y_host.col_offsets();
        let ri = b9241.grid.y_host.row_indices();
        let yv = b9241.grid.y_host.values();
        let npq9 = b9241.grid.npq;
        let diag_b = |u: usize| -> f64 {
            for p in cp[u]..cp[u + 1] {
                if ri[p] == u {
                    return yv[p].im.abs();
                }
            }
            100.0
        };
        let mut found = None;
        'outer: for u in 0..npq9 {
            let vu = v9241_base_host[u];
            if !(0.97..=1.03).contains(&vu.norm()) || diag_b(u) > 40.0 {
                continue;
            }
            for p in cp[u]..cp[u + 1] {
                let v = ri[p];
                let bv = diag_b(v);
                if v != u && v < npq9 && bv <= 40.0 {
                    let vv = v9241_base_host[v];
                    if (0.97..=1.03).contains(&vv.norm()) && (vu.arg() - vv.arg()).abs() < 0.05 {
                        found = Some((u, v, bv.max(1.0)));
                        break 'outer;
                    }
                }
            }
        }
        found.expect("must find two adjacent regional PQ buses on PEGASE 9241")
    };
    let p_target = p_tie1; // PEGASE 9241 dispatch target bus regulated by IEEE 118's internal BESS!

    // Convert IEEE 118 into a SLACKLESS VPP child host:
    // Pick two adjacent PQ buses on IEEE 118 as tie-line terminals, plus a third PQ bus inside IEEE 118
    // adjacent to `c_tie1_new` as the controllable BESS (electrically visible through the tie-line!).
    let (c_tie0_new, c_tie1_new, c_bess_ctrl) = {
        let cp = b118.grid.y_host.col_offsets();
        let ri = b118.grid.y_host.row_indices();
        let mut found = None;
        'outer118: for u in 0..npq118 {
            for p in cp[u]..cp[u + 1] {
                let v = ri[p];
                if v != u && v < npq118 {
                    for p2 in cp[v]..cp[v + 1] {
                        let w = ri[p2];
                        if w != u && w != v && w < npq118 {
                            found = Some((u, v, w));
                            break 'outer118;
                        }
                    }
                }
            }
        }
        found.expect("must find 3-bus PQ path inside IEEE 118")
    };
    let y_tie1 = Complex64::new(1.0, 0.0) / Complex64::new(0.02, 0.08);
    let y_tie2 = Complex64::new(1.0, 0.0) / Complex64::new(0.025, 0.10);
    let c_bess_new = npq118; // Former IEEE 118 slack bus (converted to fixed-injection PQ bus)
    let sync_angle = v9241_base_host[p_tie0].arg() - v118_base_host[c_tie0_new].arg();
    let sync_rot = Complex64::from_polar(1.0, sync_angle);

    // Permutation: old -> new:
    //   old 0..npq118          -> new 0..npq118
    //   old slack (npq+npv)    -> new npq118 (BESS / former slack, PQ)
    //   old npq118..npq+npv    -> new (npq118+1)..(npq118+1+npv118) (all IEEE 118 meshed PVs!)
    let mut old_to_new = vec![0usize; n118_host];
    for i in 0..npq118 {
        old_to_new[i] = i;
    }
    old_to_new[slack_perm_old] = npq118;
    for i in npq118..(npq118 + npv118) {
        old_to_new[i] = i + 1;
    }

    let new_npq118 = npq118 + 1;
    let new_npv118 = npv118;
    let mut coo = CooMatrix::new(n118_host, n118_host);
    {
        let cp = b118.grid.y_host.col_offsets();
        let ri = b118.grid.y_host.row_indices();
        let yv = b118.grid.y_host.values();
        for old_col in 0..n118_host {
            let nc = old_to_new[old_col];
            for p in cp[old_col]..cp[old_col + 1] {
                let nr = old_to_new[ri[p]];
                coo.push(nr, nc, yv[p]);
            }
        }
    }
    // Ground IEEE 118 through the 2 tie-lines to PEGASE 9241 (`y_cc` on child tie buses).
    coo.push(c_tie0_new, c_tie0_new, y_tie1);
    coo.push(c_tie1_new, c_tie1_new, y_tie2);
    let y_child = CscMatrix::from(&coo);
    let mirror_child = mirror_positions(&y_child);
    let j_pat_child = JacobianCache::build_from_permuted(
        y_child.col_offsets(),
        y_child.row_indices(),
        new_npv118,
        new_npq118,
    );

    let mut s_base_child = vec![Complex64::new(0.0, 0.0); n118_host];
    let mut v_init_child = vec![Complex64::new(1.0, 0.0); n118_host];
    let mut perm_to_orig_child = vec![0usize; n118_host];
    for old_i in 0..n118_host {
        let ni = old_to_new[old_i];
        s_base_child[ni] = b118.grid.s_base_pu[old_i];
        v_init_child[ni] = v118_base_host[old_i] * sync_rot;
        perm_to_orig_child[ni] = b118.grid.perm_to_orig[old_i];
    }
    s_base_child[c_bess_new] = s_slack_base;
    let mut orig_to_perm_child = vec![usize::MAX; b118.grid.n_orig_buses];
    for (p, &o) in perm_to_orig_child.iter().enumerate() {
        orig_to_perm_child[o] = p;
    }
    for u in &mut b118.terminal_units {
        u.host_perm_s = old_to_new[u.host_perm_s];
        u.v_init *= sync_rot;
    }
    for pv in &mut b118.meshed_pvs {
        pv.local.perm_bus = old_to_new[pv.local.perm_bus];
    }

    b118.grid = HostGrid {
        n_host: n118_host,
        npq: new_npq118,
        npv: new_npv118,
        n_static_slack: n118_host - new_npq118 - new_npv118,
        n_dyn: 0,
        n_aux: 0,
        sbase: b118.grid.sbase,
        y_host: y_child,
        mirror: mirror_child,
        j_pat: j_pat_child,
        s_base_pu: s_base_child.clone(),
        s_dir_pu: s_base_child,
        v_init: v_init_child,
        perm_to_orig: perm_to_orig_child,
        orig_to_host_perm: orig_to_perm_child,
        n_orig_buses: b118.grid.n_orig_buses,
    };
    let n118_term = b118.terminal_units.len();
    let n118_mpv = b118.meshed_pvs.len();
    let child_118_host = b118.into_host::<DefaultSolver>(QlimControlConfig::default());

    // 2. Attach IEEE 118 VPP to real PEGASE 9241 Parent Host.
    //    BESS sits at IEEE 118's tie-substation bus `c_tie1_new` (direct electrical leverage
    //    across the tie-line while still coupled to all 118 internal buses & Q-limits!).
    let _ = c_bess_ctrl;
    let mut cyber_cmd = VppCyberCommand::new(
        p_target,
        1.02, // will be set dynamically after measuring baseline free voltage
        p_target_bscale,
        vec![VppCyberMember {
            child_perm_bus: c_tie1_new,
            alpha: 1.0,
            q0_pu: 0.0,
            q_min_pu: -4.0, // +-400 MVar BESS reactive capability inside IEEE 118!
            q_max_pu: 4.0,
        }],
    );
    cyber_cmd.enabled = false; // Start Run 1 with remote command OFF.

    let mut parent_builder = b9241
        .into_builder::<DefaultSolver>(QlimControlConfig::default())
        .add_plugin(VirtualPowerPlantPlugin::<DefaultSolver>::default());
    parent_builder.world_mut().spawn(VirtualPowerPlantMesh::new(
        "ieee118_vpp",
        child_118_host,
        vec![
            VppTieLine {
                parent_perm_bus: p_tie0,
                child_perm_bus: c_tie0_new,
                y_pp: y_tie1,
                y_pc: -y_tie1,
                y_cp: -y_tie1,
                y_cc: y_tie1,
            },
            VppTieLine {
                parent_perm_bus: p_tie1,
                child_perm_bus: c_tie1_new,
                y_pp: y_tie2,
                y_pc: -y_tie2,
                y_cp: -y_tie2,
                y_cc: y_tie2,
            },
        ],
        vec![cyber_cmd],
    ));
    let mut parent_host = parent_builder.build();
    let opts = HostSolveOptions {
        tol: 1e-8,
        max_iter: 30,
        ..Default::default()
    };

    // --- Run 1: Coupled PEGASE 9241 + IEEE 118 (b=2 tie-lines, BOTH enforcing local Q-limits, cyber OFF) ---
    let r1 = parent_host.solve(&opts);
    assert!(
        r1.converged,
        "Run 1 (coupled free) failed: err={:?} mis={:.3e} it={}",
        r1.error, r1.max_mismatch, r1.iterations
    );
    let v_free = r1.v_host[p_target].norm();
    let st9241_1 = collect_bus_status(parent_host.world_mut());
    let q9241_lim_1 = st9241_1
        .iter()
        .filter(|&&s| s == BusQStatus::QMax || s == BusQStatus::QMin)
        .count();
    let (q118_lim_1, bess_q_1) = {
        let mut q = parent_host
            .world_mut()
            .query::<&mut VirtualPowerPlantMesh<DefaultSolver>>();
        let mut vpp = q.iter_mut(parent_host.world_mut()).next().unwrap();
        let st118 = collect_bus_status(vpp.child.world_mut());
        let cnt = st118
            .iter()
            .filter(|&&s| s == BusQStatus::QMax || s == BusQStatus::QMin)
            .count();
        (
            cnt,
            vpp.cyber_commands[0].members[0].q_at(vpp.cyber_commands[0].lambda),
        )
    };

    // --- Run 2: PEGASE 9241 sends LIVE remote cyber command to IEEE 118 BESS: V(p_target) = v_free + 0.004 (Regulating) ---
    let v_set_2 = v_free + 0.004;
    {
        let mut pipe = parent_host.world_mut().resource_mut::<VppCommandPipe>();
        pipe.queue.push(VppCommand::SetCyberSetpoint {
            vpp_name: "ieee118_vpp".into(),
            cmd_idx: 0,
            v_set_pu: v_set_2,
        });
        pipe.queue.push(VppCommand::SetCyberEnabled {
            vpp_name: "ieee118_vpp".into(),
            cmd_idx: 0,
            enabled: true,
        });
    }
    let r2 = parent_host.solve(&opts);
    assert!(
        r2.converged,
        "Run 2 (cyber ON) failed: err={:?} mis={:.3e} it={}",
        r2.error, r2.max_mismatch, r2.iterations
    );
    assert_eq!(
        r2.symbolic_builds, 1,
        "PEGASE 9241 must have 0 KLU symbolic rebuilds!"
    );
    let v_2 = r2.v_host[p_target].norm();
    assert!(
        (v_2 - v_set_2).abs() < 1e-7,
        "PEGASE 9241 target bus must lock onto v_set_2={v_set_2:.6}, got {v_2:.6}"
    );
    let (q118_lim_2, bess_q_2) = {
        let mut q = parent_host
            .world_mut()
            .query::<&mut VirtualPowerPlantMesh<DefaultSolver>>();
        let mut vpp = q.iter_mut(parent_host.world_mut()).next().unwrap();
        let st118 = collect_bus_status(vpp.child.world_mut());
        let cnt = st118
            .iter()
            .filter(|&&s| s == BusQStatus::QMax || s == BusQStatus::QMin)
            .count();
        (
            cnt,
            vpp.cyber_commands[0].members[0].q_at(vpp.cyber_commands[0].lambda),
        )
    };

    // --- Run 3: Retarget V(p_target) = v_free + 0.012 (pushes IEEE 118 BESS cleanly into +400 MVar saturation!) ---
    let v_set_3 = v_free + 0.012;
    parent_host
        .world_mut()
        .resource_mut::<VppCommandPipe>()
        .queue
        .push(VppCommand::SetCyberSetpoint {
            vpp_name: "ieee118_vpp".into(),
            cmd_idx: 0,
            v_set_pu: v_set_3,
        });
    let r3 = parent_host.solve(&opts);
    assert!(
        r3.converged,
        "Run 3 (retarget/saturation) failed: err={:?} mis={:.3e} it={}",
        r3.error, r3.max_mismatch, r3.iterations
    );
    assert_eq!(
        r3.symbolic_builds, 1,
        "Retarget must NOT rebuild PEGASE 9241 KLU!"
    );
    let v_3 = r3.v_host[p_target].norm();
    let (q118_lim_3, bess_q_3) = {
        let mut q = parent_host
            .world_mut()
            .query::<&mut VirtualPowerPlantMesh<DefaultSolver>>();
        let mut vpp = q.iter_mut(parent_host.world_mut()).next().unwrap();
        let st118 = collect_bus_status(vpp.child.world_mut());
        let cnt = st118
            .iter()
            .filter(|&&s| s == BusQStatus::QMax || s == BusQStatus::QMin)
            .count();
        (
            cnt,
            vpp.cyber_commands[0].members[0].q_at(vpp.cyber_commands[0].lambda),
        )
    };
    assert!(
        (bess_q_3 - 4.0).abs() < 1e-6,
        "Run 3 must saturate BESS at +400 MVar, got {:.3}",
        bess_q_3 * 100.0
    );
    assert!(
        v_3 < v_set_3 && v_3 > v_2,
        "Saturated BESS must hold v_2 < v_3 < v_set_3"
    );

    // --- Run 4: Revoke cyber command (`enabled = false`) -> exact return to Run 1! ---
    parent_host
        .world_mut()
        .resource_mut::<VppCommandPipe>()
        .queue
        .push(VppCommand::SetCyberEnabled {
            vpp_name: "ieee118_vpp".into(),
            cmd_idx: 0,
            enabled: false,
        });
    let r4 = parent_host.solve(&opts);
    assert!(r4.converged, "Run 4 (revoke) failed: {:?}", r4.error);
    assert_eq!(
        r4.symbolic_builds, 1,
        "Revoke must NOT rebuild PEGASE 9241 KLU!"
    );
    let dv_return = r1
        .v_host
        .iter()
        .zip(r4.v_host.iter())
        .map(|(a, b)| (a - b).norm())
        .fold(0.0_f64, f64::max);
    assert!(
        dv_return < 1e-10,
        "Revoke must restore Run 1 exactly, got {dv_return:.3e}"
    );

    println!(
        "\n=== REAL PEGASE 9241 + IEEE 118 VirtualPowerPlantMesh (b = 2 Tie-Lines + Live BESS Cyber Command) ===\n\
         Parent PEGASE 9241: host={n9241_host} buses, {n9241_term} condensed GSU plants, {n9241_mpv} meshed PVs\n\
         Child  IEEE 118 VPP: host={n118_host} buses, {n118_term} condensed GSU plants, {n118_mpv} meshed PVs + BESS\n\
         Run 1 (Free coupled):      it={:>2}  time={:>6.1}ms  V(9241_t)={:.6}  Q_BESS(118)={:+7.2} MVar  lim(9241/118)={}/{}  9241_sym={}\n\
         Run 2 (Cyber +0.004 pu):   it={:>2}  time={:>6.1}ms  V(9241_t)={:.6}  Q_BESS(118)={:+7.2} MVar  lim(9241/118)={}/{}  9241_sym={}\n\
         Run 3 (Retarget +0.012):   it={:>2}  time={:>6.1}ms  V(9241_t)={:.6}  Q_BESS(118)={:+7.2} MVar  lim(9241/118)={}/{}  9241_sym={}\n\
         Run 4 (Revoke -> restore): it={:>2}  time={:>6.1}ms  V(9241_t)={:.6}  max|dV_restore|={:.3e}  9241_sym={}",
        r1.iterations,
        r1.elapsed.as_secs_f64() * 1e3,
        v_free,
        bess_q_1 * 100.0,
        q9241_lim_1,
        q118_lim_1,
        r1.symbolic_builds,
        r2.iterations,
        r2.elapsed.as_secs_f64() * 1e3,
        v_2,
        bess_q_2 * 100.0,
        q9241_lim_1,
        q118_lim_2,
        r2.symbolic_builds,
        r3.iterations,
        r3.elapsed.as_secs_f64() * 1e3,
        v_3,
        bess_q_3 * 100.0,
        q9241_lim_1,
        q118_lim_3,
        r3.symbolic_builds,
        r4.iterations,
        r4.elapsed.as_secs_f64() * 1e3,
        r4.v_host[p_target].norm(),
        dv_return,
        r4.symbolic_builds,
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
#[ignore]
fn pegase9241_requests_ieee118_pq_then_commands_bess_demo() {
    use crate::{
        basic::{
            jacobian_cache::{JacobianCache, mirror_positions},
            solver::DefaultSolver,
        },
        kron_ecs::{
            contract::{PortStamp, PowerPort},
            plugins::{
                InverterPriority, PiecewiseDroop, Storage, StorageLimitStatus, StoragePlugin,
                StorageState,
            },
        },
    };
    use nalgebra_sparse::{CooMatrix, CscMatrix};
    use num_complex::Complex64;

    let mut app9241 = load_case_app("cases/pegase9241/data.zip");
    let mut app118 = load_case_app("cases/IEEE118/data.zip");

    let mut b118 =
        ExtractedGridBundle::from_world(app118.world_mut(), Some(&[]), None, true).unwrap();
    let n118_host = b118.grid.n_host;
    let npq118 = b118.grid.npq;
    let npv118 = b118.grid.npv;
    let slack_perm_old = npq118 + npv118;

    let v118_base_host = {
        let mut tmp = b118
            .clone()
            .into_host::<DefaultSolver>(QlimControlConfig::default());
        let r = tmp.solve(&HostSolveOptions {
            tol: 1e-10,
            max_iter: 25,
            ..Default::default()
        });
        assert!(r.converged);
        r.v_host
    };
    let s_slack_base = {
        let cp = b118.grid.y_host.col_offsets();
        let ri = b118.grid.y_host.row_indices();
        let yv = b118.grid.y_host.values();
        let mut i_slack = Complex64::new(0.0, 0.0);
        for col in 0..n118_host {
            for p in cp[col]..cp[col + 1] {
                if ri[p] == slack_perm_old {
                    i_slack += yv[p] * v118_base_host[col];
                }
            }
        }
        v118_base_host[slack_perm_old] * i_slack.conj()
    };

    let b9241 =
        ExtractedGridBundle::from_world(app9241.world_mut(), Some(&[]), None, true).unwrap();
    let v9241_base_host = {
        let mut tmp9 = b9241
            .clone()
            .into_host::<DefaultSolver>(QlimControlConfig::default());
        let r = tmp9.solve(&HostSolveOptions {
            tol: 1e-8,
            max_iter: 25,
            ..Default::default()
        });
        assert!(r.converged);
        r.v_host
    };

    let (p_tie0, p_tie1, p_target_bscale) = {
        let cp = b9241.grid.y_host.col_offsets();
        let ri = b9241.grid.y_host.row_indices();
        let yv = b9241.grid.y_host.values();
        let npq9 = b9241.grid.npq;
        let diag_b = |u: usize| -> f64 {
            for p in cp[u]..cp[u + 1] {
                if ri[p] == u {
                    return yv[p].im.abs();
                }
            }
            100.0
        };
        let mut found = None;
        'outer: for u in 0..npq9 {
            let vu = v9241_base_host[u];
            if !(0.97..=1.03).contains(&vu.norm()) || diag_b(u) > 40.0 {
                continue;
            }
            for p in cp[u]..cp[u + 1] {
                let v = ri[p];
                let bv = diag_b(v);
                if v != u && v < npq9 && bv <= 40.0 {
                    let vv = v9241_base_host[v];
                    if (0.97..=1.03).contains(&vv.norm()) && (vu.arg() - vv.arg()).abs() < 0.05 {
                        found = Some((u, v, bv.max(1.0)));
                        break 'outer;
                    }
                }
            }
        }
        found.unwrap()
    };
    let p_target = p_tie1;

    let (c_tie0_new, c_tie1_new, c_bess_bus) = {
        let cp = b118.grid.y_host.col_offsets();
        let ri = b118.grid.y_host.row_indices();
        let mut found = None;
        'outer118: for u in 0..npq118 {
            for p in cp[u]..cp[u + 1] {
                let v = ri[p];
                if v != u && v < npq118 {
                    for p2 in cp[v]..cp[v + 1] {
                        let w = ri[p2];
                        if w != u && w != v && w < npq118 {
                            found = Some((u, v, w));
                            break 'outer118;
                        }
                    }
                }
            }
        }
        found.unwrap()
    };

    let y_tie1 = Complex64::new(1.0, 0.0) / Complex64::new(0.015, 0.06);
    let y_tie2 = Complex64::new(1.0, 0.0) / Complex64::new(0.020, 0.08);
    let c_former_slack = npq118;
    let sync_rot = Complex64::from_polar(
        1.0,
        v9241_base_host[p_tie0].arg() - v118_base_host[c_tie0_new].arg(),
    );

    let mut old_to_new = vec![0usize; n118_host];
    for i in 0..npq118 {
        old_to_new[i] = i;
    }
    old_to_new[slack_perm_old] = c_former_slack;
    for i in npq118..(npq118 + npv118) {
        old_to_new[i] = i + 1;
    }
    let new_npq118 = npq118 + 1;
    let mut coo = CooMatrix::new(n118_host, n118_host);
    {
        let cp = b118.grid.y_host.col_offsets();
        let ri = b118.grid.y_host.row_indices();
        let yv = b118.grid.y_host.values();
        for old_col in 0..n118_host {
            let nc = old_to_new[old_col];
            for p in cp[old_col]..cp[old_col + 1] {
                coo.push(old_to_new[ri[p]], nc, yv[p]);
            }
        }
    }
    coo.push(c_tie0_new, c_tie0_new, y_tie1);
    coo.push(c_tie1_new, c_tie1_new, y_tie2);
    let y_child = CscMatrix::from(&coo);
    let mirror_child = mirror_positions(&y_child);
    let j_pat_child = JacobianCache::build_from_permuted(
        y_child.col_offsets(),
        y_child.row_indices(),
        npv118,
        new_npq118,
    );

    let mut s_base_child = vec![Complex64::new(0.0, 0.0); n118_host];
    let mut v_init_child = vec![Complex64::new(1.0, 0.0); n118_host];
    let mut perm_to_orig_child = vec![0usize; n118_host];
    for old_i in 0..n118_host {
        let ni = old_to_new[old_i];
        s_base_child[ni] = b118.grid.s_base_pu[old_i];
        v_init_child[ni] = v118_base_host[old_i] * sync_rot;
        perm_to_orig_child[ni] = b118.grid.perm_to_orig[old_i];
    }
    s_base_child[c_former_slack] = s_slack_base;
    let mut orig_to_perm_child = vec![usize::MAX; b118.grid.n_orig_buses];
    for (p, &o) in perm_to_orig_child.iter().enumerate() {
        orig_to_perm_child[o] = p;
    }
    for u in &mut b118.terminal_units {
        u.host_perm_s = old_to_new[u.host_perm_s];
        u.v_init *= sync_rot;
    }
    for pv in &mut b118.meshed_pvs {
        pv.local.perm_bus = old_to_new[pv.local.perm_bus];
    }

    b118.grid = HostGrid {
        n_host: n118_host,
        npq: new_npq118,
        npv: npv118,
        n_static_slack: n118_host - new_npq118 - npv118,
        n_dyn: 0,
        n_aux: 0,
        sbase: b118.grid.sbase,
        y_host: y_child,
        mirror: mirror_child,
        j_pat: j_pat_child,
        s_base_pu: s_base_child.clone(),
        s_dir_pu: s_base_child,
        v_init: v_init_child,
        perm_to_orig: perm_to_orig_child,
        orig_to_host_perm: orig_to_perm_child,
        n_orig_buses: b118.grid.n_orig_buses,
    };

    // Build IEEE 118 child VPP WITH `StoragePlugin` and spawn a 200 MVA / 800 MWh BESS inside IEEE 118!
    let mut child_builder = b118
        .into_builder::<DefaultSolver>(QlimControlConfig::default())
        .add_plugin(StoragePlugin);
    let mut bess_spec = Storage::from_physical(100.0, 200.0, 800.0, 1.0);
    bess_spec.priority = InverterPriority::ReactiveFirst;
    bess_spec.volt_var = Some(PiecewiseDroop::ieee1547_volt_var(
        0.92, 0.98, 1.02, 1.08, 0.80, 0.80,
    ));
    let bess_entity = child_builder
        .world_mut()
        .spawn((
            PowerPort { bus: c_bess_bus },
            bess_spec,
            StorageState::with_soc(0.55),
            PortStamp::default(),
        ))
        .id();
    let child_118_host = child_builder.build();

    // Coordinated 60/40 reactive dispatch pool inside IEEE 118 (`c_tie0_new` & `c_tie1_new`).
    let mut cyber_cmd = VppCyberCommand::new(
        p_target,
        1.02,
        p_target_bscale,
        vec![
            VppCyberMember {
                child_perm_bus: c_tie0_new,
                alpha: 0.4,
                q0_pu: 0.0,
                q_min_pu: -3.0,
                q_max_pu: 3.0,
            },
            VppCyberMember {
                child_perm_bus: c_tie1_new,
                alpha: 0.6,
                q0_pu: 0.0,
                q_min_pu: -3.0,
                q_max_pu: 3.0,
            },
        ],
    );
    cyber_cmd.enabled = false;

    let ties = vec![
        VppTieLine {
            parent_perm_bus: p_tie0,
            child_perm_bus: c_tie0_new,
            y_pp: y_tie1,
            y_pc: -y_tie1,
            y_cp: -y_tie1,
            y_cc: y_tie1,
        },
        VppTieLine {
            parent_perm_bus: p_tie1,
            child_perm_bus: c_tie1_new,
            y_pp: y_tie2,
            y_pc: -y_tie2,
            y_cp: -y_tie2,
            y_cc: y_tie2,
        },
    ];

    let mut parent_builder = b9241
        .into_builder::<DefaultSolver>(QlimControlConfig::default())
        .add_plugin(VirtualPowerPlantPlugin::<DefaultSolver>::default());
    parent_builder.world_mut().spawn(VirtualPowerPlantMesh::new(
        "ieee118_vpp",
        child_118_host,
        ties.clone(),
        vec![cyber_cmd],
    ));
    let mut parent_host = parent_builder.build();

    let opts = HostSolveOptions {
        tol: 1e-8,
        max_iter: 30,
        ..Default::default()
    };

    // Helper to read exact net power delivered from IEEE 118 into PEGASE 9241 (`MW, MVar`),
    // cyber reactive pool (`MVar`), and internal BESS telemetry (`P_inj_MW, Q_inj_MVar, |S|_MVA, regime`).
    let inspect = |ph: &mut KronHost<DefaultSolver>| {
        let vp0 = ph.state().v[p_tie0];
        let vp1 = ph.state().v[p_tie1];
        let mut q_vpp = ph
            .world_mut()
            .query::<&mut VirtualPowerPlantMesh<DefaultSolver>>();
        let vpp = q_vpp.iter_mut(ph.world_mut()).next().unwrap();
        let vc0 = vpp.child.state().v[c_tie0_new];
        let vc1 = vpp.child.state().v[c_tie1_new];
        // Power injected INTO PEGASE 9241 from IEEE 118 at parent tie buses = `-S_parent_leaving`.
        let s_in_0 = -(vp0 * (y_tie1 * vp0 - y_tie1 * vc0).conj()) * 100.0;
        let s_in_1 = -(vp1 * (y_tie2 * vp1 - y_tie2 * vc1).conj()) * 100.0;
        let s_tot = s_in_0 + s_in_1;

        let q_cyber_mvar: f64 = if vpp.cyber_commands[0].enabled {
            vpp.cyber_commands[0]
                .members
                .iter()
                .map(|m| m.q_at(vpp.cyber_commands[0].lambda) * 100.0)
                .sum()
        } else {
            0.0
        };
        let bst = *vpp.child.world().get::<StorageState>(bess_entity).unwrap();
        // Generator-sign injection of BESS (`-p_abs_pu * 100`, `-q_abs_pu * 100`).
        let p_bess_gen = -bst.p_abs_pu * 100.0;
        let q_bess_gen = -bst.q_abs_pu * 100.0;
        let s_bess_mva = p_bess_gen.hypot(q_bess_gen);
        let child_sym = vpp
            .child
            .world()
            .resource::<crate::kron_ecs::kernel::MatrixWorkspace<DefaultSolver>>()
            .symbolic_builds;
        (
            s_tot.re,
            s_in_1.im,
            q_cyber_mvar,
            p_bess_gen,
            q_bess_gen,
            s_bess_mva,
            bst.limit_status,
            child_sym,
        )
    };

    // --- Stage 0: Coupled Standby Equilibrium ---
    let r0 = parent_host.solve(&opts);
    assert!(r0.converged);
    let v0 = r0.v_host[p_target].norm();
    let (p_tie_0, q_tie_0, q_cyb_0, pb_0, qb_0, sb_0, reg_0, csym_0) = inspect(&mut parent_host);

    // --- Stage 1: PEGASE 9241 Requests +160 MW Active Export + Remote Voltage/Reactive Support (+0.0045 pu) from IEEE 118 ---
    let v_target_1 = v0 + 0.0045;
    {
        let mut q_vpp = parent_host
            .world_mut()
            .query::<&mut VirtualPowerPlantMesh<DefaultSolver>>();
        let mut vpp = q_vpp.iter_mut(parent_host.world_mut()).next().unwrap();
        // Dispatch +160 MW across IEEE 118 AGC generators (`c_former_slack` + `c_tie0_new`).
        let mut child_grid = vpp.child.world_mut().resource_mut::<HostGrid>();
        child_grid.s_base_pu[c_former_slack].re += 1.00; // +100 MW
        child_grid.s_base_pu[c_tie0_new].re += 0.60; // +60 MW
    }
    {
        let mut pipe = parent_host.world_mut().resource_mut::<VppCommandPipe>();
        pipe.queue.push(VppCommand::SetCyberSetpoint {
            vpp_name: "ieee118_vpp".into(),
            cmd_idx: 0,
            v_set_pu: v_target_1,
        });
        pipe.queue.push(VppCommand::SetCyberEnabled {
            vpp_name: "ieee118_vpp".into(),
            cmd_idx: 0,
            enabled: true,
        });
    }
    let r1 = parent_host.solve(&opts);
    assert!(r1.converged, "Stage 1 failed: {:?}", r1.error);
    let v1 = r1.v_host[p_target].norm();
    let (p_tie_1, q_tie_1, q_cyb_1, pb_1, qb_1, sb_1, reg_1, csym_1) = inspect(&mut parent_host);
    assert!((v1 - v_target_1).abs() < 1e-7);
    assert!(
        p_tie_1 - p_tie_0 > 130.0,
        "Expected strong active power export into PEGASE 9241"
    );

    // --- Stage 2: Direct Command to IEEE 118's Internal `Storage` BESS (-180 MW, -140 MVar -> 228 MVA > 200 MVA circle!) ---
    {
        let mut q_vpp = parent_host
            .world_mut()
            .query::<&mut VirtualPowerPlantMesh<DefaultSolver>>();
        let mut vpp = q_vpp.iter_mut(parent_host.world_mut()).next().unwrap();
        let mut bess = vpp
            .child
            .world_mut()
            .get_mut::<Storage>(bess_entity)
            .unwrap();
        bess.p_set_pu = -1.80; // Discharge +180 MW into grid
        bess.q_set_pu = -1.40; // Inject +140 MVar capacitive boost (total 228 MVA -> hits 200 MVA circle!)
    }
    let r2 = parent_host.solve(&opts);
    assert!(
        r2.converged,
        "Stage 2 (BESS command) failed: {:?}",
        r2.error
    );
    let v2 = r2.v_host[p_target].norm();
    let (p_tie_2, q_tie_2, q_cyb_2, pb_2, qb_2, sb_2, reg_2, csym_2) = inspect(&mut parent_host);
    // --- Stage 3: Second Command to BESS (`soc = 0.105` near `soc_min = 0.10` -> ActiveSocLimited!) ---
    {
        let mut q_vpp = parent_host
            .world_mut()
            .query::<&mut VirtualPowerPlantMesh<DefaultSolver>>();
        let mut vpp = q_vpp.iter_mut(parent_host.world_mut()).next().unwrap();
        vpp.child
            .world_mut()
            .get_mut::<StorageState>(bess_entity)
            .unwrap()
            .soc = 0.105;
    }
    let r3 = parent_host.solve(&opts);
    assert!(
        r3.converged,
        "Stage 3 (BESS low SoC) failed: {:?}",
        r3.error
    );
    let v3 = r3.v_host[p_target].norm();
    let (p_tie_3, q_tie_3, q_cyb_3, pb_3, qb_3, sb_3, reg_3, csym_3) = inspect(&mut parent_host);

    println!(
        "\n=== PEGASE 9241 <-> IEEE 118 VPP <-> 200 MVA Storage BESS Live Hierarchical Dispatch ===\n\
         Stage 0 (Standby):            it={:>2} {:>6.1}ms | V_9241={:.6} | Tie->9241: P_net={:+7.2} MW, Q_poi={:+7.2} MVar | 118_CyberQ={:+7.2} MVar | BESS: P={:+7.2} MW, Q={:+7.2} MVar, |S|={:6.2} MVA ({:?}) | sym={}/{}\n\
         Stage 1 (9241 asks 118 P+Q):  it={:>2} {:>6.1}ms | V_9241={:.6} | Tie->9241: P_net={:+7.2} MW, Q_poi={:+7.2} MVar | 118_CyberQ={:+7.2} MVar | BESS: P={:+7.2} MW, Q={:+7.2} MVar, |S|={:6.2} MVA ({:?}) | sym={}/{}\n\
         Stage 2 (Cmd BESS 180P+140Q): it={:>2} {:>6.1}ms | V_9241={:.6} | Tie->9241: P_net={:+7.2} MW, Q_poi={:+7.2} MVar | 118_CyberQ={:+7.2} MVar | BESS: P={:+7.2} MW, Q={:+7.2} MVar, |S|={:6.2} MVA ({:?}) | sym={}/{}\n\
         Stage 3 (BESS SoC=10.5% cap): it={:>2} {:>6.1}ms | V_9241={:.6} | Tie->9241: P_net={:+7.2} MW, Q_poi={:+7.2} MVar | 118_CyberQ={:+7.2} MVar | BESS: P={:+7.2} MW, Q={:+7.2} MVar, |S|={:6.2} MVA ({:?}) | sym={}/{}",
        r0.iterations,
        r0.elapsed.as_secs_f64() * 1e3,
        v0,
        p_tie_0,
        q_tie_0,
        q_cyb_0,
        pb_0,
        qb_0,
        sb_0,
        reg_0,
        r0.symbolic_builds,
        csym_0,
        r1.iterations,
        r1.elapsed.as_secs_f64() * 1e3,
        v1,
        p_tie_1,
        q_tie_1,
        q_cyb_1,
        pb_1,
        qb_1,
        sb_1,
        reg_1,
        r1.symbolic_builds,
        csym_1,
        r2.iterations,
        r2.elapsed.as_secs_f64() * 1e3,
        v2,
        p_tie_2,
        q_tie_2,
        q_cyb_2,
        pb_2,
        qb_2,
        sb_2,
        reg_2,
        r2.symbolic_builds,
        csym_2,
        r3.iterations,
        r3.elapsed.as_secs_f64() * 1e3,
        v3,
        p_tie_3,
        q_tie_3,
        q_cyb_3,
        pb_3,
        qb_3,
        sb_3,
        reg_3,
        r3.symbolic_builds,
        csym_3,
    );

    assert!((v2 - v_target_1).abs() < 1e-7);
    assert_eq!(reg_2, StorageLimitStatus::ApparentPowerCircle);
    assert!(
        (sb_2 - 200.0).abs() < 1e-4,
        "BESS must sit on exact 200 MVA inverter circle, got {sb_2}"
    );
    assert!(
        p_tie_2 - p_tie_1 > 110.0,
        "BESS discharge must surge active export to PEGASE 9241"
    );
    assert!(
        q_cyb_3 < q_cyb_1,
        "At equal active flow (Stage 3 vs Stage 1), BESS +140 MVar relieves IEEE 118 cyber pool"
    );
    assert!((v3 - v_target_1).abs() < 1e-7);
    assert_eq!(reg_3, StorageLimitStatus::ActiveSocLimited);
    assert_eq!(
        r3.symbolic_builds, 1,
        "PEGASE 9241 must NEVER rebuild KLU symbolic!"
    );
    assert_eq!(
        csym_3, 1,
        "IEEE 118 child VPP must NEVER rebuild KLU symbolic!"
    );
}

#[test]
fn stage3_vpp_active_interchange_exact_and_per_line() {
    use crate::basic::solver::DefaultSolver;
    use crate::qlim::kernels::RemoteMode;
    use num_complex::Complex64;

    // 6-bus meshed AC system (Parent: p0(0), p1(1), slack(2); Child: c0(0), c1(1), gen(2), 0 slack).
    // Child bus 2 has strong export surplus (+1.45 pu) so natural flow strongly exports Child -> Parent.
    let y_line = |r: f64, x: f64| Complex64::new(1.0, 0.0) / Complex64::new(r, x);
    let y_p01 = y_line(0.02, 0.08);
    let y_p02 = y_line(0.025, 0.10);
    let y_p12 = y_line(0.03, 0.12);
    let y_c01 = y_line(0.02, 0.09);
    let y_c02 = y_line(0.015, 0.07);
    let y_c12 = y_line(0.02, 0.08);
    let y_tie1 = y_line(0.014, 0.060); // stronger tie 0 -> naturally carries higher share
    let y_tie2 = y_line(0.028, 0.120); // weaker tie 1

    let s_parent = vec![
        Complex64::new(-0.55, -0.20),
        Complex64::new(-0.70, -0.35),
        Complex64::new(0.0, 0.0),
    ];
    let s_child = vec![
        Complex64::new(-0.30, -0.12),
        Complex64::new(-0.25, -0.14),
        Complex64::new(1.45, -0.05), // strong exporting generator inside Child A
    ];

    let h_opts = HostSolveOptions {
        tol: 1e-11,
        max_iter: 30,
        ..Default::default()
    };

    // Helper: monolithic 6-bus ground-truth solve with optional delta_p on child gen (bus 4) and delta_q.
    let solve_mono = |n_ties: usize, dp_gen: f64, dq_gen: f64| -> Vec<Complex64> {
        let mut mono_branches = vec![
            (5, 0, y_p01),
            (5, 1, y_p02),
            (0, 1, y_p12),
            (2, 3, y_c01),
            (2, 4, y_c02),
            (3, 4, y_c12),
            (0, 2, y_tie1),
        ];
        if n_ties == 2 {
            mono_branches.push((1, 3, y_tie2));
        }
        let mut mono_s = vec![
            s_parent[0],
            s_parent[1],
            s_child[0],
            s_child[1],
            s_child[2] + Complex64::new(dp_gen, dq_gen),
            s_parent[2],
        ];
        mono_s[5] = Complex64::new(0.0, 0.0);
        let mono_grid = build_synthetic_host_grid(
            6,
            5,
            0,
            &mono_branches,
            &[],
            mono_s,
            vec![
                Complex64::new(1.0, 0.0),
                Complex64::new(1.0, 0.0),
                Complex64::new(1.0, 0.0),
                Complex64::new(1.0, 0.0),
                Complex64::new(1.0, 0.0),
                Complex64::new(1.02, 0.0),
            ],
        );
        let mut host =
            KronHost::<DefaultSolver>::builder(mono_grid, HostEntityCatalog::default()).build();
        let rep = host.solve(&h_opts);
        assert!(rep.converged, "mono ref failed: {:?}", rep.error);
        rep.v_host
    };

    let build_vpp_host = |n_ties: usize,
                          cyber: Vec<VppCyberCommand>,
                          ic: VppActiveInterchange|
     -> KronHost<DefaultSolver> {
        let mut child_shunts = vec![(0, y_tie1)];
        let mut ties = vec![VppTieLine {
            parent_perm_bus: 0,
            child_perm_bus: 0,
            y_pp: y_tie1,
            y_pc: -y_tie1,
            y_cp: -y_tie1,
            y_cc: y_tie1,
        }];
        if n_ties == 2 {
            child_shunts.push((1, y_tie2));
            ties.push(VppTieLine {
                parent_perm_bus: 1,
                child_perm_bus: 1,
                y_pp: y_tie2,
                y_pc: -y_tie2,
                y_cp: -y_tie2,
                y_cc: y_tie2,
            });
        }
        let child_grid = build_synthetic_host_grid(
            3,
            3,
            0,
            &[(0, 1, y_c01), (0, 2, y_c02), (1, 2, y_c12)],
            &child_shunts,
            s_child.clone(),
            vec![Complex64::new(1.0, 0.0); 3],
        );
        let child_host =
            KronHost::<DefaultSolver>::builder(child_grid, HostEntityCatalog::default()).build();
        let parent_grid = build_synthetic_host_grid(
            3,
            2,
            0,
            &[(2, 0, y_p01), (2, 1, y_p02), (0, 1, y_p12)],
            &[],
            s_parent.clone(),
            vec![
                Complex64::new(1.0, 0.0),
                Complex64::new(1.0, 0.0),
                Complex64::new(1.02, 0.0),
            ],
        );
        let mut parent_b =
            KronHost::<DefaultSolver>::builder(parent_grid, HostEntityCatalog::default())
                .insert_resource(QlimControlConfig::default())
                .add_plugin(VirtualPowerPlantPlugin::<DefaultSolver>::default());
        parent_b.world_mut().spawn(
            VirtualPowerPlantMesh::new("vpp_a", child_host, ties, cyber)
                .with_active_interchange(ic),
        );
        parent_b.build()
    };

    let read_vpp = |host: &mut KronHost<DefaultSolver>| {
        let mut q = host
            .world_mut()
            .query::<&VirtualPowerPlantMesh<DefaultSolver>>();
        let vpp = q.iter(host.world()).next().unwrap();
        let flows = vpp.tie_export_flows_pu();
        let ic = &vpp.active_interchanges[0];
        let dp = ic.total_dispatch_delta_pu();
        let dq = vpp
            .cyber_commands
            .first()
            .map_or(0.0, |c| c.members.iter().map(|m| m.q_at(c.lambda)).sum());
        (
            vpp.child.state().v.clone(),
            flows,
            ic.mode(),
            ic.active_tie(),
            ic.lambda,
            dp,
            dq,
        )
    };

    // --- 1. b = 1: Unconstrained -> Active Export Cap -> Exhausted Headroom -> Simultaneous P-cap + Q-cyber ---
    let member_full = vec![VppActiveMember {
        child_perm_bus: 2,
        alpha: 1.0,
        dp_min_pu: -1.45,
        dp_max_pu: 0.50,
    }];
    let mut host1 = build_vpp_host(
        1,
        vec![],
        VppActiveInterchange::export_cap(5.0, member_full.clone()),
    );
    let r_uncon = host1.solve(&h_opts);
    assert!(r_uncon.converged, "b=1 uncon failed: {:?}", r_uncon.error);
    assert_eq!(
        r_uncon.k_max, 0,
        "b=1 localized VppActiveInterchange must emit ZERO parent Schur ports!"
    );
    let (cv_u, fl_u, mode_u, _, lam_u, dp_u, _) = read_vpp(&mut host1);
    assert_eq!(mode_u, RemoteMode::AtMax);
    assert!(lam_u.abs() < 1e-12 && dp_u.abs() < 1e-12);
    let p_nat_1 = fl_u[0].re;
    assert!(
        p_nat_1 > 0.70,
        "expected strong natural export, got {p_nat_1}"
    );
    let mono_u = solve_mono(1, 0.0, 0.0);
    let v_rec_u = [
        r_uncon.v_host[0],
        r_uncon.v_host[1],
        cv_u[0],
        cv_u[1],
        cv_u[2],
        r_uncon.v_host[2],
    ];
    let dv_u = mono_u
        .iter()
        .zip(v_rec_u.iter())
        .map(|(a, b)| (a - b).norm())
        .fold(0.0_f64, f64::max);
    assert!(dv_u < 1e-11, "b=1 uncon mismatch {dv_u:.3e}");

    // Live tighten cap to 0.40 pu via VppCommandPipe -> ZERO parent KLU symbolic rebuilds!
    host1
        .world_mut()
        .resource_mut::<VppCommandPipe>()
        .queue
        .push(VppCommand::SetInterchangeTarget {
            vpp_name: "vpp_a".into(),
            idx: 0,
            target: VppInterchangeTarget::TotalInterface { p_limit_pu: 0.40 },
        });
    let r_cap1 = host1.solve(&h_opts);
    assert!(r_cap1.converged, "b=1 cap failed: {:?}", r_cap1.error);
    assert_eq!(r_cap1.symbolic_builds, 1);
    assert_eq!(
        r_cap1.k_max, 0,
        "100%-localized b=1 export cap must emit ZERO parent Schur ports!"
    );
    let (cv_c1, fl_c1, mode_c1, _, _, dp_c1, _) = read_vpp(&mut host1);
    assert_eq!(mode_c1, RemoteMode::Regulating);
    assert!(
        (fl_c1[0].re - 0.40).abs() < 1e-11,
        "expected P_tie=0.40, got {}",
        fl_c1[0].re
    );
    assert!(
        dp_c1 < -0.35,
        "expected curtailment in Child A, got {dp_c1}"
    );
    let mono_c1 = solve_mono(1, dp_c1, 0.0);
    let v_rec_c1 = [
        r_cap1.v_host[0],
        r_cap1.v_host[1],
        cv_c1[0],
        cv_c1[1],
        cv_c1[2],
        r_cap1.v_host[2],
    ];
    let dv_c1 = mono_c1
        .iter()
        .zip(v_rec_c1.iter())
        .map(|(a, b)| (a - b).norm())
        .fold(0.0_f64, f64::max);
    assert!(dv_c1 < 1e-11, "b=1 capped mismatch vs mono {dv_c1:.3e}");

    // Simultaneous P-export cap (0.40 pu) + Q-cyber voltage control (V_parent[0] = 1.015 pu) on b=1!
    let mut host_pq = build_vpp_host(
        1,
        vec![VppCyberCommand::new(
            0,
            1.015,
            15.0,
            vec![VppCyberMember {
                child_perm_bus: 2,
                alpha: 1.0,
                q0_pu: 0.0,
                q_min_pu: -2.0,
                q_max_pu: 2.0,
            }],
        )],
        VppActiveInterchange::export_cap(0.40, member_full.clone()),
    );
    let r_pq = host_pq.solve(&h_opts);
    assert!(
        r_pq.converged,
        "b=1 P+Q dual control failed: {:?}",
        r_pq.error
    );
    assert_eq!(
        r_pq.k_max, 1,
        "Only remote Q-cyber should emit 1 parent Schur port; P-cap is 100% local!"
    );
    let (cv_pq, fl_pq, mode_pq, _, _, dp_pq, dq_pq) = read_vpp(&mut host_pq);
    assert_eq!(mode_pq, RemoteMode::Regulating);
    assert!((fl_pq[0].re - 0.40).abs() < 1e-10);
    assert!((r_pq.v_host[0].norm() - 1.015).abs() < 1e-10);
    let mono_pq = solve_mono(1, dp_pq, dq_pq);
    let v_rec_pq = [
        r_pq.v_host[0],
        r_pq.v_host[1],
        cv_pq[0],
        cv_pq[1],
        cv_pq[2],
        r_pq.v_host[2],
    ];
    let dv_pq = mono_pq
        .iter()
        .zip(v_rec_pq.iter())
        .map(|(a, b)| (a - b).norm())
        .fold(0.0_f64, f64::max);
    assert!(dv_pq < 1e-10, "b=1 P+Q mismatch {dv_pq:.3e}");

    // Exhausted curtailment headroom (`dp_min = -0.15 pu`, cap = 0.20 pu unreachable -> AtMin).
    let mut host_sat = build_vpp_host(
        1,
        vec![],
        VppActiveInterchange::export_cap(
            0.20,
            vec![VppActiveMember {
                child_perm_bus: 2,
                alpha: 1.0,
                dp_min_pu: -0.15,
                dp_max_pu: 0.0,
            }],
        ),
    );
    let r_sat = host_sat.solve(&h_opts);
    assert!(
        r_sat.converged,
        "headroom exhausted case failed: {:?}",
        r_sat.error
    );
    assert_eq!(
        r_sat.k_max, 0,
        "b=1 saturated AtMin must emit ZERO parent Schur ports!"
    );
    let (_, fl_sat, mode_sat, _, lam_sat, dp_sat, _) = read_vpp(&mut host_sat);
    assert_eq!(mode_sat, RemoteMode::AtMin);
    assert!((lam_sat + 0.15).abs() < 1e-12 && (dp_sat + 0.15).abs() < 1e-12);
    assert!(fl_sat[0].re > 0.20);

    // --- 2. b = 2: Total Interface Cap + Per-Line Thermal Cap (PerLineMax) ---
    let mut host2 = build_vpp_host(
        2,
        vec![],
        VppActiveInterchange::export_cap(0.45, member_full),
    );
    let r_tot2 = host2.solve(&h_opts);
    assert!(r_tot2.converged, "b=2 total cap failed: {:?}", r_tot2.error);
    assert_eq!(
        r_tot2.k_max, 4,
        "b=2 localized P-cap adds ZERO extra Schur ports beyond the 4 off-diag tie ports!"
    );
    let (cv_t2, fl_t2, mode_t2, _, _, dp_t2, _) = read_vpp(&mut host2);
    assert_eq!(mode_t2, RemoteMode::Regulating);
    let p_sum2 = fl_t2[0].re + fl_t2[1].re;
    assert!(
        (p_sum2 - 0.45).abs() < 1e-11,
        "b=2 total sum expected 0.45, got {p_sum2}"
    );
    let mono_t2 = solve_mono(2, dp_t2, 0.0);
    let v_rec_t2 = [
        r_tot2.v_host[0],
        r_tot2.v_host[1],
        cv_t2[0],
        cv_t2[1],
        cv_t2[2],
        r_tot2.v_host[2],
    ];
    let dv_t2 = mono_t2
        .iter()
        .zip(v_rec_t2.iter())
        .map(|(a, b)| (a - b).norm())
        .fold(0.0_f64, f64::max);
    assert!(dv_t2 < 1e-11, "b=2 total cap mismatch {dv_t2:.3e}");

    // Live switch to PerLineMax: Tie 0 capped at 0.20 pu, Tie 1 capped at 0.35 pu -> Tie 0 binds!
    host2
        .world_mut()
        .resource_mut::<VppCommandPipe>()
        .queue
        .push(VppCommand::SetInterchangeTarget {
            vpp_name: "vpp_a".into(),
            idx: 0,
            target: VppInterchangeTarget::PerLineMax {
                p_max_pu: vec![0.20, 0.35],
            },
        });
    let r_pl2 = host2.solve(&h_opts);
    assert!(r_pl2.converged, "b=2 PerLineMax failed: {:?}", r_pl2.error);
    assert_eq!(
        r_pl2.symbolic_builds, 1,
        "PerLineMax switch must NEVER rebuild parent KLU!"
    );
    assert_eq!(
        r_pl2.k_max, 4,
        "b=2 PerLineMax adds ZERO extra Schur ports beyond the 4 off-diag tie ports!"
    );
    let (cv_pl2, fl_pl2, mode_pl2, r_star, _, dp_pl2, _) = read_vpp(&mut host2);
    assert_eq!(mode_pl2, RemoteMode::Regulating);
    assert_eq!(r_star, 0, "Tie 0 should be the active bottleneck");
    assert!(
        (fl_pl2[0].re - 0.20).abs() < 1e-11,
        "Tie 0 expected 0.20, got {}",
        fl_pl2[0].re
    );
    assert!(
        fl_pl2[1].re < 0.35,
        "Tie 1 must remain strictly under 0.35, got {}",
        fl_pl2[1].re
    );
    let mono_pl2 = solve_mono(2, dp_pl2, 0.0);
    let v_rec_pl2 = [
        r_pl2.v_host[0],
        r_pl2.v_host[1],
        cv_pl2[0],
        cv_pl2[1],
        cv_pl2[2],
        r_pl2.v_host[2],
    ];
    let dv_pl2 = mono_pl2
        .iter()
        .zip(v_rec_pl2.iter())
        .map(|(a, b)| (a - b).norm())
        .fold(0.0_f64, f64::max);
    assert!(dv_pl2 < 1e-11, "b=2 PerLineMax mismatch {dv_pl2:.3e}");

    println!(
        "[Stage 3 VPP ActiveInterchange 6-bus (100% Localized)]\n  \
         b=1 uncon: P_nat={:.4} dv={dv_u:.2e} parent_k={} | cap=0.40: it={} P={:.6} dP={:+.4} dv={dv_c1:.2e} parent_k={}\n  \
         b=1 P+Q:   it={} P={:.6} V_p0={:.6} dv={dv_pq:.2e} parent_k={} | sat(AtMin): it={} P={:.4} dP={:+.4} parent_k={}\n  \
         b=2 total: it={} P_sum={:.6} ({:.4}+{:.4}) dv={dv_t2:.2e} parent_k={}\n  \
         b=2 perLn: it={} tie0={:.6}<=0.20 tie1={:.6}<=0.35 (active={r_star}) dv={dv_pl2:.2e} parent_k={} sym={}",
        p_nat_1,
        r_uncon.k_max,
        r_cap1.iterations,
        fl_c1[0].re,
        dp_c1,
        r_cap1.k_max,
        r_pq.iterations,
        fl_pq[0].re,
        r_pq.v_host[0].norm(),
        r_pq.k_max,
        r_sat.iterations,
        fl_sat[0].re,
        dp_sat,
        r_sat.k_max,
        r_tot2.iterations,
        p_sum2,
        fl_t2[0].re,
        fl_t2[1].re,
        r_tot2.k_max,
        r_pl2.iterations,
        fl_pl2[0].re,
        fl_pl2[1].re,
        r_pl2.k_max,
        r_pl2.symbolic_builds,
    );
}

#[test]
fn stage3_dual_ieee118_interchange_cap() {
    use crate::basic::jacobian_cache::{JacobianCache, mirror_positions};
    use crate::basic::solver::DefaultSolver;
    use crate::qlim::kernels::RemoteMode;
    use nalgebra_sparse::{CooMatrix, CscMatrix};
    use num_complex::Complex64;

    // Interconnect two full IEEE 118-bus grids with ALL internal generator Q-limits active:
    //   Child  = Exporting Region A (IEEE 118, zero slack, +300 MW surplus on AGC pool)
    //   Parent = Importing Region B (IEEE 118, Bus 69 slack, +300 MW import load)
    let mut app_a = load_case_app("cases/IEEE118/data.zip");
    let mut app_b = load_case_app("cases/IEEE118/data.zip");
    let bundle_a_template =
        ExtractedGridBundle::from_world(app_a.world_mut(), Some(&[]), None, true).unwrap();
    let bundle_b_template =
        ExtractedGridBundle::from_world(app_b.world_mut(), Some(&[]), None, true).unwrap();

    let base_opts = HostSolveOptions {
        tol: 1e-9,
        max_iter: 30,
        ..Default::default()
    };

    // Standalone baseline solve to obtain exact balanced slack power & synchronized angles.
    let mut base_host = bundle_a_template
        .clone()
        .into_host::<DefaultSolver>(QlimControlConfig::default());
    let base_rep = base_host.solve(&base_opts);
    assert!(
        base_rep.converged,
        "IEEE 118 standalone failed: {:?}",
        base_rep.error
    );
    let slack_perm_old = bundle_a_template.grid.n_active();
    let s_slack_base = base_host.state().s_calc_total[slack_perm_old];
    let v118_base = base_rep.v_host.clone();

    let n118 = bundle_a_template.grid.n_host;
    let npq118 = bundle_a_template.grid.npq;
    let npv118 = bundle_a_template.grid.npv;

    // Pick two adjacent PQ boundary buses in IEEE 118 for clean tie-line attachment.
    let (tie_bus_0, tie_bus_1) = {
        let cp = bundle_a_template.grid.y_host.col_offsets();
        let ri = bundle_a_template.grid.y_host.row_indices();
        let mut pair = None;
        'find: for u in 0..npq118 {
            for p in cp[u]..cp[u + 1] {
                let v = ri[p];
                if v != u && v < npq118 {
                    pair = Some((u, v));
                    break 'find;
                }
            }
        }
        pair.unwrap()
    };

    let y_tie_a = Complex64::new(1.0, 0.0) / Complex64::new(0.010, 0.050); // lower-Z tie 0
    let y_tie_b = Complex64::new(1.0, 0.0) / Complex64::new(0.018, 0.090); // higher-Z tie 1

    let build_dual_118 = |n_ties: usize, ic: VppActiveInterchange| -> KronHost<DefaultSolver> {
        let mut ba = bundle_a_template.clone();
        let mut bb = bundle_b_template.clone();

        // Demote Child A's slack into a PQ bus at index `npq118` (zero-slack synchronous subdomain).
        let c_former_slack = npq118;
        let mut old_to_new = vec![0usize; n118];
        for i in 0..npq118 {
            old_to_new[i] = i;
        }
        old_to_new[slack_perm_old] = c_former_slack;
        for i in npq118..(npq118 + npv118) {
            old_to_new[i] = i + 1;
        }
        let new_npq = npq118 + 1;

        let mut coo = CooMatrix::new(n118, n118);
        {
            let cp = ba.grid.y_host.col_offsets();
            let ri = ba.grid.y_host.row_indices();
            let yv = ba.grid.y_host.values();
            for old_col in 0..n118 {
                let nc = old_to_new[old_col];
                for p in cp[old_col]..cp[old_col + 1] {
                    coo.push(old_to_new[ri[p]], nc, yv[p]);
                }
            }
        }
        coo.push(tie_bus_0, tie_bus_0, y_tie_a);
        if n_ties == 2 {
            coo.push(tie_bus_1, tie_bus_1, y_tie_b);
        }
        let y_child = CscMatrix::from(&coo);
        let mirror_child = mirror_positions(&y_child);
        let j_pat_child = JacobianCache::build_from_permuted(
            y_child.col_offsets(),
            y_child.row_indices(),
            npv118,
            new_npq,
        );

        let mut s_base_child = vec![Complex64::new(0.0, 0.0); n118];
        let mut v_init_child = vec![Complex64::new(1.0, 0.0); n118];
        let mut perm_to_orig_child = vec![0usize; n118];
        for old_i in 0..n118 {
            let ni = old_to_new[old_i];
            s_base_child[ni] = ba.grid.s_base_pu[old_i];
            v_init_child[ni] = v118_base[old_i];
            perm_to_orig_child[ni] = ba.grid.perm_to_orig[old_i];
        }
        s_base_child[c_former_slack] = s_slack_base;

        // Add +300 MW export surplus in Region A (200 MW on former slack + 100 MW on tie_bus_0),
        // and +300 MW import load on Region B's tie_bus_0 so natural transfer is ~300 MW.
        s_base_child[c_former_slack].re += 2.00;
        s_base_child[tie_bus_0].re += 1.00;
        bb.grid.s_base_pu[tie_bus_0].re -= 3.00;
        bb.grid.s_dir_pu = bb.grid.s_base_pu.clone();

        let mut orig_to_perm_child = vec![usize::MAX; ba.grid.n_orig_buses];
        for (p, &o) in perm_to_orig_child.iter().enumerate() {
            orig_to_perm_child[o] = p;
        }
        for u in &mut ba.terminal_units {
            u.host_perm_s = old_to_new[u.host_perm_s];
        }
        for pv in &mut ba.meshed_pvs {
            pv.local.perm_bus = old_to_new[pv.local.perm_bus];
        }

        ba.grid = HostGrid {
            n_host: n118,
            npq: new_npq,
            npv: npv118,
            n_static_slack: n118 - new_npq - npv118,
            n_dyn: 0,
            n_aux: 0,
            sbase: ba.grid.sbase,
            y_host: y_child,
            mirror: mirror_child,
            j_pat: j_pat_child,
            s_base_pu: s_base_child.clone(),
            s_dir_pu: s_base_child,
            v_init: v_init_child,
            perm_to_orig: perm_to_orig_child,
            orig_to_host_perm: orig_to_perm_child,
            n_orig_buses: ba.grid.n_orig_buses,
        };
        let child_host = ba.into_host::<DefaultSolver>(QlimControlConfig::default());

        let mut ties = vec![VppTieLine {
            parent_perm_bus: tie_bus_0,
            child_perm_bus: tie_bus_0,
            y_pp: y_tie_a,
            y_pc: -y_tie_a,
            y_cp: -y_tie_a,
            y_cc: y_tie_a,
        }];
        if n_ties == 2 {
            ties.push(VppTieLine {
                parent_perm_bus: tie_bus_1,
                child_perm_bus: tie_bus_1,
                y_pp: y_tie_b,
                y_pc: -y_tie_b,
                y_cp: -y_tie_b,
                y_cc: y_tie_b,
            });
        }

        let mut parent_b = bb
            .into_builder::<DefaultSolver>(QlimControlConfig::default())
            .add_plugin(VirtualPowerPlantPlugin::<DefaultSolver>::default());
        parent_b.world_mut().spawn(
            VirtualPowerPlantMesh::new("region_a_118", child_host, ties, vec![])
                .with_active_interchange(ic),
        );
        parent_b.build()
    };

    let c_former_slack = npq118;
    // 2-unit AGC participation pool inside Region A (67% on former slack, 33% on tie_bus_0).
    let agc_pool = vec![
        VppActiveMember {
            child_perm_bus: c_former_slack,
            alpha: 2.0,
            dp_min_pu: -3.50,
            dp_max_pu: 2.00,
        },
        VppActiveMember {
            child_perm_bus: tie_bus_0,
            alpha: 1.0,
            dp_min_pu: -1.50,
            dp_max_pu: 1.00,
        },
    ];

    let inspect_118 = |host: &mut KronHost<DefaultSolver>| {
        let mut q = host
            .world_mut()
            .query::<&VirtualPowerPlantMesh<DefaultSolver>>();
        let vpp = q.iter(host.world()).next().unwrap();
        let flows_mw: Vec<f64> = vpp
            .tie_export_flows_pu()
            .iter()
            .map(|s| s.re * 100.0)
            .collect();
        let ic = &vpp.active_interchanges[0];
        let csym = vpp
            .child
            .world()
            .resource::<crate::kron_ecs::kernel::MatrixWorkspace<DefaultSolver>>()
            .symbolic_builds;
        (
            flows_mw,
            ic.mode(),
            ic.active_tie(),
            ic.total_dispatch_delta_pu() * 100.0,
            csym,
        )
    };

    // --- Case 1: b = 1 Single Tie-Line (Unconstrained -> 150 MW Cap -> 220 MW Live Retarget) ---
    let mut dual1 = build_dual_118(1, VppActiveInterchange::export_cap(5.0, agc_pool.clone()));
    let r1_u = dual1.solve(&base_opts);
    assert!(
        r1_u.converged,
        "Dual-118 b=1 uncon failed: {:?}",
        r1_u.error
    );
    let (fl1_u, mode1_u, _, dp1_u, csym1_u) = inspect_118(&mut dual1);
    assert_eq!(mode1_u, RemoteMode::AtMax);
    assert!(
        fl1_u[0] > 250.0,
        "expected >250 MW natural export, got {:.2}",
        fl1_u[0]
    );

    dual1
        .world_mut()
        .resource_mut::<VppCommandPipe>()
        .queue
        .push(VppCommand::SetInterchangeTarget {
            vpp_name: "region_a_118".into(),
            idx: 0,
            target: VppInterchangeTarget::TotalInterface { p_limit_pu: 1.50 }, // 150 MW cap
        });
    let r1_c = dual1.solve(&base_opts);
    assert!(
        r1_c.converged,
        "Dual-118 b=1 150MW cap failed: {:?}",
        r1_c.error
    );
    let (fl1_c, mode1_c, _, dp1_c, csym1_c) = inspect_118(&mut dual1);
    assert_eq!(mode1_c, RemoteMode::Regulating);
    assert!(
        (fl1_c[0] - 150.0).abs() < 1e-6,
        "b=1 expected 150.0 MW, got {:.6}",
        fl1_c[0]
    );
    assert_eq!(r1_c.symbolic_builds, 1);
    assert_eq!(csym1_c, 1);

    // --- Case 2: b = 2 Parallel AC Tie-Lines (Total 180 MW Cap -> Per-Line [100, 150] MW Cap) ---
    let mut dual2 = build_dual_118(2, VppActiveInterchange::export_cap(5.0, agc_pool));
    let r2_u = dual2.solve(&base_opts);
    assert!(
        r2_u.converged,
        "Dual-118 b=2 uncon failed: {:?}",
        r2_u.error
    );
    let (fl2_u, mode2_u, _, _, _) = inspect_118(&mut dual2);
    assert_eq!(mode2_u, RemoteMode::AtMax);
    let sum2_u = fl2_u[0] + fl2_u[1];
    assert!(
        sum2_u > 260.0,
        "expected >260 MW total natural export, got {sum2_u:.2}"
    );

    // Mode 1: Total Interface Cap = 180 MW
    dual2
        .world_mut()
        .resource_mut::<VppCommandPipe>()
        .queue
        .push(VppCommand::SetInterchangeTarget {
            vpp_name: "region_a_118".into(),
            idx: 0,
            target: VppInterchangeTarget::TotalInterface { p_limit_pu: 1.80 },
        });
    let r2_tot = dual2.solve(&base_opts);
    assert!(
        r2_tot.converged,
        "Dual-118 b=2 total cap failed: {:?}",
        r2_tot.error
    );
    let (fl2_tot, mode2_tot, _, dp2_tot, csym2_tot) = inspect_118(&mut dual2);
    assert_eq!(mode2_tot, RemoteMode::Regulating);
    assert!(((fl2_tot[0] + fl2_tot[1]) - 180.0).abs() < 1e-6);
    assert_eq!(r2_tot.symbolic_builds, 1);
    assert_eq!(csym2_tot, 1);

    // Mode 2: Per-Line Thermal Cap = [100 MW, 150 MW] -> Tie 0 binds at 100.000 MW, Tie 1 < 150 MW!
    dual2
        .world_mut()
        .resource_mut::<VppCommandPipe>()
        .queue
        .push(VppCommand::SetInterchangeTarget {
            vpp_name: "region_a_118".into(),
            idx: 0,
            target: VppInterchangeTarget::PerLineMax {
                p_max_pu: vec![1.00, 1.50],
            },
        });
    let r2_pl = dual2.solve(&base_opts);
    assert!(
        r2_pl.converged,
        "Dual-118 b=2 PerLineMax failed: {:?}",
        r2_pl.error
    );
    let (fl2_pl, mode2_pl, r_star2, dp2_pl, csym2_pl) = inspect_118(&mut dual2);
    assert_eq!(mode2_pl, RemoteMode::Regulating);
    assert_eq!(r_star2, 0);
    assert!(
        (fl2_pl[0] - 100.0).abs() < 1e-6,
        "Tie 0 expected 100.0 MW, got {:.6}",
        fl2_pl[0]
    );
    assert!(
        fl2_pl[1] < 150.0,
        "Tie 1 must stay < 150 MW, got {:.6}",
        fl2_pl[1]
    );
    assert_eq!(r2_pl.symbolic_builds, 1);
    assert_eq!(csym2_pl, 1);

    println!(
        "\n=== Dual IEEE 118 (Exporting Region A -> Importing Region B, Full Q-Limits) ===\n  \
         b=1 Unconstrained:     it={:>2} {:>5.2}ms | Tie0={:6.2} MW | dP_A={:+7.2} MW | sym={}/{}\n  \
         b=1 Cap 150 MW:        it={:>2} {:>5.2}ms | Tie0={:6.2} MW | dP_A={:+7.2} MW | sym={}/{}\n  \
         b=2 Unconstrained:     it={:>2} {:>5.2}ms | Sum={:6.2} MW ({:6.2} + {:6.2}) | sym={}\n  \
         b=2 Interface 180 MW:  it={:>2} {:>5.2}ms | Sum={:6.2} MW ({:6.2} + {:6.2}) | dP_A={:+7.2} MW | sym={}/{}\n  \
         b=2 PerLine [100,150]: it={:>2} {:>5.2}ms | Tie0={:6.2}<=100, Tie1={:6.2}<=150 (active={r_star2}) | dP_A={:+7.2} MW | sym={}/{}",
        r1_u.iterations,
        r1_u.elapsed.as_secs_f64() * 1e3,
        fl1_u[0],
        dp1_u,
        r1_u.symbolic_builds,
        csym1_u,
        r1_c.iterations,
        r1_c.elapsed.as_secs_f64() * 1e3,
        fl1_c[0],
        dp1_c,
        r1_c.symbolic_builds,
        csym1_c,
        r2_u.iterations,
        r2_u.elapsed.as_secs_f64() * 1e3,
        sum2_u,
        fl2_u[0],
        fl2_u[1],
        r2_u.symbolic_builds,
        r2_tot.iterations,
        r2_tot.elapsed.as_secs_f64() * 1e3,
        fl2_tot[0] + fl2_tot[1],
        fl2_tot[0],
        fl2_tot[1],
        dp2_tot,
        r2_tot.symbolic_builds,
        csym2_tot,
        r2_pl.iterations,
        r2_pl.elapsed.as_secs_f64() * 1e3,
        fl2_pl[0],
        fl2_pl[1],
        dp2_pl,
        r2_pl.symbolic_builds,
        csym2_pl,
    );
}
