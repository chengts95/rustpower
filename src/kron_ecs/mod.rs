//! Composable ECS Dual-Kron Power-Flow Host (`kron_ecs`).
//!
//! Architecture:
//! - Pure-matrix two-channel contract ([`PortStampTable`] for inward `b = 1` zero-fill-in
//!   condensation, [`BorderTable`] for outward `k`-port on-demand Wavefront Schur).
//! - Explicit top-level [`KronHost`] driving `SolverPre -> convergence -> SolverUpdate -> SolverPost`
//!   with zero `Changed<T>` and zero `MainScheduleOrder` magic.
//! - Archetype-based small-mesh plugins (`TerminalPlant`, `PoiRvcStar`, `MeshedPv`, `RemoteRvc`),
//!   recursive [`VirtualPowerPlantMesh`] subdomains, and outer `crate::cpf` integration.

pub mod contract;
pub mod cpf_adapter;
pub mod extract;
pub mod global;
pub mod host;
pub mod kernel;
pub mod plugins;
pub mod vpp;

pub use contract::{
    BorderHandle, BorderPort, BorderTable, HostCommand, HostCommandPipe, HostEntityCatalog,
    HostGrid, HostSolveOptions, HostState, HostTimings, NO_PORT_ENTRY, PortStampEntry,
    PortStampTable, PostSet, PreSet, SolveMode, SolverPost, SolverPre, SolverReset, SolverUpdate,
};
pub use cpf_adapter::{CpfBorderPlugin, CpfBorderState, CpfPortMode, KronCpfKernel};
pub use extract::{ExtractedGridBundle, build_constrained_host};
pub use global::{GlobalAssemblyWorkspace, GlobalAugmentedMatrixPlugin};
pub use host::{HostSolveReport, KronHost, KronHostBuilder};
pub use kernel::{HostMatrixPlugin, MatrixWorkspace};
pub use plugins::{
    ConstraintSchedulePlugin, MeshedPvPlugin, MeshedPvSpec, MeshedPvState, PoiRvcStarPlugin,
    PoiRvcStarSpec, PoiRvcStarState, PoiRvcUnitSpec, PoiRvcUnitState, QlimControlConfig,
    RemoteRvcCommand, RemoteRvcCommandPipe, RemoteRvcPlugin, RemoteRvcSpec, RemoteRvcState,
    TerminalPlantPlugin, TerminalUnitSpec, TerminalUnitState, collect_bus_status,
    collect_full_voltages, collect_remote_results,
};
pub use vpp::{
    VirtualPowerPlantMesh, VirtualPowerPlantPlugin, VppCommand, VppCommandPipe, VppCyberCommand,
    VppCyberMember, VppTieLine,
};

#[cfg(test)]
mod tests {
    use std::env;

    use crate::{
        basic::ecs::{
            plugin::default_app,
            powerflow::systems::PowerFlowResult,
        },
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
            assert_eq!(mapped_entities, host.grid().n_host, "{name} entity catalog mismatch");

            // Cold solve (1 symbolic build).
            let opts = HostSolveOptions {
                tol: 1e-10,
                max_iter: 25,
                ..Default::default()
            };
            let rep_cold = host.solve(&opts);
            assert!(rep_cold.converged, "{name} cold failed: {:?}", rep_cold.error);
            assert_eq!(rep_cold.symbolic_builds, 1);
            assert_eq!(rep_cold.k_max, 0);

            // Warm re-solve (0 new symbolic builds, still 1 total).
            let rep_warm = host.solve(&opts);
            assert!(rep_warm.converged, "{name} warm failed: {:?}", rep_warm.error);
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
    #[test]
    fn stage1_unconstrained_passthrough_activsg70k() {
        use std::fs;
        use crate::basic::ecs::elements::{VBusPu, bus::BusID};
        use crate::basic::ecs::powerflow::systems::PowerFlowMat;
        use crate::io::archive::aurora_format::ArchiveSnapshotRes;
        use crate::qlim::{QlimOptions, prepare_qlim};
        use bevy_archive::binary_archive::WorldArrowSnapshot;
        use nalgebra::DVector;
        use num_complex::Complex64;

        let dir = env::var("CARGO_MANIFEST_DIR").unwrap();
        let arrow_path = format!("{dir}/cases/activsg70k_arrow.zip");
        if !std::path::Path::new(&arrow_path).exists() {
            println!("Skipping 70k Stage 1 test: {arrow_path} not present");
            return;
        }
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
            q.iter(app.world()).map(|(id, v)| (id.0 as usize, v.0)).collect()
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

        // Unconstrained reference via Qlim with enable_local_qlim = false (using same warm start).
        let mut ref_solver = prepare_qlim(app.world_mut(), &[]).unwrap();
        let ref_rep = ref_solver
            .run(QlimOptions {
                tol: 1e-10,
                max_iter: 25,
                enable_local_qlim: false,
                ..Default::default()
            })
            .unwrap();
        assert!(ref_rep.converged, "70k unconstrained reference must converge");

        let mut host = KronHost::<crate::basic::solver::DefaultSolver>::from_world_unconstrained(
            app.world_mut(),
        )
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

        let max_dv = ref_rep
            .voltage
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
        use crate::{
            basic::solver::DefaultSolver,
            kron::{KronOptions, PreparedKron},
            qlim::{RemoteVoltageGroup, RemoteVoltageMember},
        };

        // 1. IEEE 118 local Q_lim + multi-gen cross-grid RVC + dynamic RemoteRvcCommandPipe.
        let mut app118 = load_case_app("cases/IEEE118/data.zip");
        let k_opts = KronOptions {
            tol: 1e-10,
            max_iter: 25,
            gamma_scale: 0.05,
            qlim_activation_tol: 1e-4,
            enable_local_qlim: true,
            allow_pv_release: true,
            use_fused_schur: true,
            enable_plant_condensation: true,
            ..Default::default()
        };
        let mut ref_k118 = PreparedKron::<DefaultSolver>::from_world(app118.world_mut(), Some(&[]), None, true).unwrap();
        let ref_r118 = ref_k118.run(k_opts).unwrap();

        let (mut host118, _) = build_constrained_host(
            app118.world_mut(),
            Some(&[]),
            None,
            QlimControlConfig::default(),
        )
        .unwrap();
        let h_opts = HostSolveOptions {
            tol: 1e-10,
            max_iter: 25,
            ..Default::default()
        };
        let rep118 = host118.solve(&h_opts);
        assert!(rep118.converged, "IEEE 118 Stage 2 failed: {:?}", rep118.error);
        let v118 = collect_full_voltages(host118.world_mut());
        let st118 = collect_bus_status(host118.world_mut());
        let dv118 = ref_r118
            .voltage
            .iter()
            .zip(v118.iter())
            .map(|(a, b)| (a - b).norm())
            .fold(0.0_f64, f64::max);
        println!(
            "[Stage 2 IEEE 118 local Qlim] it={} k_max={} max|dV|={dv118:.3e} sym={}",
            rep118.iterations, rep118.k_max, rep118.symbolic_builds
        );
        assert!(dv118 < 1e-12, "IEEE 118 Qlim mismatch {dv118:.3e}");
        assert_eq!(ref_r118.bus_status, st118);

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
        let mut ref_rvc = PreparedKron::<DefaultSolver>::from_world(
            app118.world_mut(),
            Some(&rvc_groups),
            None,
            true,
        )
        .unwrap();
        let ref_rvc_rep = ref_rvc.run(k_opts).unwrap();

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
        let dv_rvc1 = ref_rvc_rep
            .voltage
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
        assert_eq!(rep_rvc2.symbolic_builds, 1, "Remote command must NOT rebuild KLU symbolic!");
        let rvc_res2 = collect_remote_results(host_rvc.world_mut(), n_rvc);
        assert!((rvc_res2[0].v_actual_pu - 1.022).abs() < 1e-9);
        println!(
            "[Stage 2 IEEE 118 RVC + CmdPipe] dv={dv_rvc1:.3e} dynamic_v_target={:.6} sym={}",
            rvc_res2[0].v_actual_pu, rep_rvc2.symbolic_builds
        );

        // 2. PEGASE 9241 full parity & speed.
        let mut app9 = load_case_app("cases/pegase9241/data.zip");
        let mut ref_k9 = PreparedKron::<DefaultSolver>::from_world(app9.world_mut(), Some(&[]), None, true).unwrap();
        let _ = ref_k9.run(k_opts).unwrap();
        let ref_r9 = ref_k9.run(k_opts).unwrap();

        let (mut host9, _) = build_constrained_host(
            app9.world_mut(),
            Some(&[]),
            None,
            QlimControlConfig::default(),
        )
        .unwrap();
        let _ = host9.solve(&h_opts);
        let rep9 = host9.solve(&h_opts);
        assert!(rep9.converged, "PEGASE 9241 Stage 2 failed: {:?}", rep9.error);
        assert_eq!(rep9.symbolic_builds, 1);
        let v9 = collect_full_voltages(host9.world_mut());
        let st9 = collect_bus_status(host9.world_mut());
        let dv9 = ref_r9
            .voltage
            .iter()
            .zip(v9.iter())
            .map(|(a, b)| (a - b).norm())
            .fold(0.0_f64, f64::max);
        println!(
            "[Stage 2 PEGASE 9241] kron={:.1}ms kron_ecs={:.1}ms (pre={:.1} asm={:.1} fac={:.1} res={:.1} sch={:.1} post={:.1}) it={} k_max={} max|dV|={dv9:.3e}",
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
        assert_eq!(ref_r9.bus_status, st9);
    }

    #[cfg(feature = "arrow")]
    #[test]
    fn stage2_archetypes_activsg70k_0rvc_and_565rvc_parity() {
        use std::fs;
        use crate::basic::ecs::elements::{VBusPu, bus::BusID};
        use crate::basic::solver::DefaultSolver;
        use crate::io::archive::aurora_format::ArchiveSnapshotRes;
        use crate::kron::{KronOptions, PreparedKron};
        use crate::qlim::model::RemoteVoltageGroups;
        use bevy_archive::binary_archive::WorldArrowSnapshot;
        use num_complex::Complex64;

        let dir = env::var("CARGO_MANIFEST_DIR").unwrap();
        let arrow_path = format!("{dir}/cases/activsg70k_arrow.zip");
        if !std::path::Path::new(&arrow_path).exists() {
            println!("Skipping 70k Stage 2 test: {arrow_path} not present");
            return;
        }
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
            q.iter(app.world()).map(|(id, v)| (id.0 as usize, v.0)).collect()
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

        let k_opts = KronOptions {
            tol: 1e-8,
            max_iter: 25,
            gamma_scale: 0.05,
            qlim_activation_tol: 1e-4,
            enable_local_qlim: true,
            allow_pv_release: true,
            use_fused_schur: true,
            enable_plant_condensation: true,
            ..Default::default()
        };
        let h_opts = HostSolveOptions {
            tol: 1e-8,
            max_iter: 25,
            ..Default::default()
        };

        for (label, rvc_slice) in [("0-RVC", &[][..]), ("565-RVC", &all_rvc[..])] {
            let mut ref_k = PreparedKron::<DefaultSolver>::from_world(
                app.world_mut(),
                Some(rvc_slice),
                Some(&v_init_orig),
                true,
            )
            .unwrap();
            let _ = ref_k.run(k_opts).unwrap();
            let ref_r = ref_k.run(k_opts).unwrap();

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
            let max_dv = ref_r
                .voltage
                .iter()
                .zip(v_full.iter())
                .map(|(a, b)| (a - b).norm())
                .fold(0.0_f64, f64::max);
            println!(
                "[Stage 2 ACTIVSg 70k {label}] kron={:.1}ms kron_ecs={:.1}ms (pre={:.1} asm={:.1} fac={:.1} res={:.1} sch={:.1} post={:.1}) it={} k_max={} max|dV|={max_dv:.3e}",
                ref_r.elapsed.as_secs_f64() * 1e3,
                rep.elapsed.as_secs_f64() * 1e3,
                rep.timings.pre_update.as_secs_f64() * 1e3,
                rep.timings.assemble.as_secs_f64() * 1e3,
                rep.timings.factor.as_secs_f64() * 1e3,
                rep.timings.resolve.as_secs_f64() * 1e3,
                rep.timings.schur.as_secs_f64() * 1e3,
                rep.timings.post_update.as_secs_f64() * 1e3,
                rep.iterations,
                rep.k_max,
            );
            assert!(max_dv < 1e-10, "70k {label} voltage mismatch {max_dv:.3e}");
            assert_eq!(ref_r.bus_status, bus_st, "70k {label} bus_status mismatch");
            if n_rvc > 0 {
                let rvc_res = collect_remote_results(host.world_mut(), n_rvc);
                assert_eq!(rvc_res.len(), ref_r.remote_groups.len());
                for (a, b) in ref_r.remote_groups.iter().zip(rvc_res.iter()) {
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
        let j_pat = JacobianCache::build_from_permuted(
            y_host.col_offsets(),
            y_host.row_indices(),
            npv,
            npq,
        );
        let perm_to_orig: Vec<usize> = (0..n_host).collect();
        let orig_to_host_perm: Vec<usize> = (0..n_host).collect();
        let s_dir_pu = s_base_pu.clone();
        HostGrid {
            n_host,
            npq,
            npv,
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
            let mono_grid = build_synthetic_host_grid(6, 4, 1, &mono_branches, &[], mono_s, mono_v_init);
            let mut mono_b = KronHost::<DefaultSolver>::builder(mono_grid, HostEntityCatalog::default())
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
            assert!(mono_rep.converged, "mono b={n_ties} failed: {:?}", mono_rep.error);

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
            let mut child_b = KronHost::<DefaultSolver>::builder(child_grid, HostEntityCatalog::default())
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
            let mut parent_b = KronHost::<DefaultSolver>::builder(parent_grid, HostEntityCatalog::default())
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
                assert_eq!(rep.k_max, 0, "b=1 VPP must require ZERO Schur ports on parent!");
            }

            // Compare all 6 voltages against monolithic solve!
            let pv = &rep.v_host;
            let cv = {
                let mut q = parent_host.world_mut().query::<&VirtualPowerPlantMesh<DefaultSolver>>();
                q.iter(parent_host.world()).next().unwrap().child.state().v.clone()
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
            assert!(max_dv < 1e-11, "VPP b={n_ties} voltage mismatch {max_dv:.3e}");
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
            vec![s_parent[0], s_parent[1], s_child[0], s_child[1], s_child[2], s_parent[2]],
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
        let child_host = KronHost::<DefaultSolver>::builder(child_grid, HostEntityCatalog::default()).build();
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
        let mut parent_b = KronHost::<DefaultSolver>::builder(parent_grid, HostEntityCatalog::default())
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
            let mut q = parent_host.world_mut().query::<&VirtualPowerPlantMesh<DefaultSolver>>();
            q.iter(parent_host.world()).next().unwrap().child.state().v.clone()
        };
        let v_rec1 = [r1.v_host[0], r1.v_host[1], cv1[0], cv1[1], cv1[2], r1.v_host[2]];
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
        assert_eq!(r2.symbolic_builds, 1, "Dynamic VPP command must NEVER rebuild parent KLU!");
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
        assert_eq!(r3.symbolic_builds, 1, "Disabling VPP command must NEVER rebuild parent KLU!");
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
            cpf::{
                CpfOptions, CpfRunOptions, prepare_cpf_for, run_continuation_driver,
            },
            qlim::{AugmentedBorderPlugin, QlimOptions},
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
            kernel_uncon.host().world().resource::<MatrixWorkspace<DefaultSolver>>().symbolic_builds,
        );
        assert!(dl_uncon < 5e-3, "Unconstrained CPF lambda_max diff {dl_uncon:.3e}");
        assert_eq!(
            kernel_uncon
                .host()
                .world()
                .resource::<MatrixWorkspace<DefaultSolver>>()
                .symbolic_builds,
            1
        );

        // 2. Constrained Q-limit CPF: KronHost (TerminalPlant + MeshedPv + CpfBorderPlugin) vs AugmentedBorderPlugin!
        let ref_qlim = prep_cpf
            .study()
            .with_plugin(AugmentedBorderPlugin::<DefaultSolver>::new(
                QlimOptions::default(),
                &[],
            ))
            .run(cpf_opts)
            .unwrap();
        assert!(ref_qlim.passed_nose(), "Qlim reference CPF must pass nose");

        let bundle = ExtractedGridBundle::from_world(app118.world_mut(), Some(&[]), None, true).unwrap();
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
            kernel_qlim.host().world().resource::<MatrixWorkspace<DefaultSolver>>().symbolic_builds,
        );
        assert!(dl_qlim < 1e-2, "Constrained QLim CPF lambda_max diff {dl_qlim:.3e}");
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
        use std::fs;
        use std::time::Instant;
        use crate::basic::ecs::elements::{VBusPu, bus::BusID};
        use crate::basic::solver::DefaultSolver;
        use crate::cpf::{CpfOptions, CpfRunOptions, run_continuation_driver};
        use crate::io::archive::aurora_format::ArchiveSnapshotRes;
        use bevy_archive::binary_archive::WorldArrowSnapshot;
        use num_complex::Complex64;

        let dir = env::var("CARGO_MANIFEST_DIR").unwrap();
        let arrow_path = format!("{dir}/cases/activsg70k_arrow.zip");
        if !std::path::Path::new(&arrow_path).exists() {
            println!("Skipping 70k CPF demo: {arrow_path} not present");
            return;
        }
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
            q.iter(app.world()).map(|(id, v)| (id.0 as usize, v.0)).collect()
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
        assert_eq!(sym_builds, 1, "70k CPF must keep KLU symbolic invariant (sym == 1)!");
        assert!(rep.points.len() >= 3, "70k CPF must trace multiple continuation points");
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
        let mut b118 = ExtractedGridBundle::from_world(app118.world_mut(), Some(&[]), None, true).unwrap();
        let n118_host = b118.grid.n_host;
        let npq118 = b118.grid.npq;
        let npv118 = b118.grid.npv;
        let n118_slack = n118_host - (npq118 + npv118);
        assert_eq!(n118_slack, 1, "IEEE 118 has 1 slack bus");

        let v118_base_host = {
            let mut tmp_host = ExtractedGridBundle::from_world(app118.world_mut(), Some(&[]), None, true)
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
        let b9241 = ExtractedGridBundle::from_world(app9241.world_mut(), Some(&[]), None, true).unwrap();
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
            r1.error,
            r1.max_mismatch,
            r1.iterations
        );
        let v_free = r1.v_host[p_target].norm();
        let st9241_1 = collect_bus_status(parent_host.world_mut());
        let q9241_lim_1 = st9241_1
            .iter()
            .filter(|&&s| s == BusQStatus::QMax || s == BusQStatus::QMin)
            .count();
        let (q118_lim_1, bess_q_1) = {
            let mut q = parent_host.world_mut().query::<&mut VirtualPowerPlantMesh<DefaultSolver>>();
            let mut vpp = q.iter_mut(parent_host.world_mut()).next().unwrap();
            let st118 = collect_bus_status(vpp.child.world_mut());
            let cnt = st118
                .iter()
                .filter(|&&s| s == BusQStatus::QMax || s == BusQStatus::QMin)
                .count();
            (cnt, vpp.cyber_commands[0].members[0].q_at(vpp.cyber_commands[0].lambda))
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
        assert_eq!(r2.symbolic_builds, 1, "PEGASE 9241 must have 0 KLU symbolic rebuilds!");
        let v_2 = r2.v_host[p_target].norm();
        assert!(
            (v_2 - v_set_2).abs() < 1e-7,
            "PEGASE 9241 target bus must lock onto v_set_2={v_set_2:.6}, got {v_2:.6}"
        );
        let (q118_lim_2, bess_q_2) = {
            let mut q = parent_host.world_mut().query::<&mut VirtualPowerPlantMesh<DefaultSolver>>();
            let mut vpp = q.iter_mut(parent_host.world_mut()).next().unwrap();
            let st118 = collect_bus_status(vpp.child.world_mut());
            let cnt = st118
                .iter()
                .filter(|&&s| s == BusQStatus::QMax || s == BusQStatus::QMin)
                .count();
            (cnt, vpp.cyber_commands[0].members[0].q_at(vpp.cyber_commands[0].lambda))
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
        assert_eq!(r3.symbolic_builds, 1, "Retarget must NOT rebuild PEGASE 9241 KLU!");
        let v_3 = r3.v_host[p_target].norm();
        let (q118_lim_3, bess_q_3) = {
            let mut q = parent_host.world_mut().query::<&mut VirtualPowerPlantMesh<DefaultSolver>>();
            let mut vpp = q.iter_mut(parent_host.world_mut()).next().unwrap();
            let st118 = collect_bus_status(vpp.child.world_mut());
            let cnt = st118
                .iter()
                .filter(|&&s| s == BusQStatus::QMax || s == BusQStatus::QMin)
                .count();
            (cnt, vpp.cyber_commands[0].members[0].q_at(vpp.cyber_commands[0].lambda))
        };
        assert!((bess_q_3 - 4.0).abs() < 1e-6, "Run 3 must saturate BESS at +400 MVar, got {:.3}", bess_q_3 * 100.0);
        assert!(v_3 < v_set_3 && v_3 > v_2, "Saturated BESS must hold v_2 < v_3 < v_set_3");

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
        assert_eq!(r4.symbolic_builds, 1, "Revoke must NOT rebuild PEGASE 9241 KLU!");
        let dv_return = r1
            .v_host
            .iter()
            .zip(r4.v_host.iter())
            .map(|(a, b)| (a - b).norm())
            .fold(0.0_f64, f64::max);
        assert!(dv_return < 1e-10, "Revoke must restore Run 1 exactly, got {dv_return:.3e}");

        println!(
            "\n=== REAL PEGASE 9241 + IEEE 118 VirtualPowerPlantMesh (b = 2 Tie-Lines + Live BESS Cyber Command) ===\n\
             Parent PEGASE 9241: host={n9241_host} buses, {n9241_term} condensed GSU plants, {n9241_mpv} meshed PVs\n\
             Child  IEEE 118 VPP: host={n118_host} buses, {n118_term} condensed GSU plants, {n118_mpv} meshed PVs + BESS\n\
             Run 1 (Free coupled):      it={:>2}  time={:>6.1}ms  V(9241_t)={:.6}  Q_BESS(118)={:+7.2} MVar  lim(9241/118)={}/{}  9241_sym={}\n\
             Run 2 (Cyber +0.004 pu):   it={:>2}  time={:>6.1}ms  V(9241_t)={:.6}  Q_BESS(118)={:+7.2} MVar  lim(9241/118)={}/{}  9241_sym={}\n\
             Run 3 (Retarget +0.012):   it={:>2}  time={:>6.1}ms  V(9241_t)={:.6}  Q_BESS(118)={:+7.2} MVar  lim(9241/118)={}/{}  9241_sym={}\n\
             Run 4 (Revoke -> restore): it={:>2}  time={:>6.1}ms  V(9241_t)={:.6}  max|dV_restore|={:.3e}  9241_sym={}",
            r1.iterations, r1.elapsed.as_secs_f64() * 1e3, v_free, bess_q_1 * 100.0, q9241_lim_1, q118_lim_1, r1.symbolic_builds,
            r2.iterations, r2.elapsed.as_secs_f64() * 1e3, v_2, bess_q_2 * 100.0, q9241_lim_1, q118_lim_2, r2.symbolic_builds,
            r3.iterations, r3.elapsed.as_secs_f64() * 1e3, v_3, bess_q_3 * 100.0, q9241_lim_1, q118_lim_3, r3.symbolic_builds,
            r4.iterations, r4.elapsed.as_secs_f64() * 1e3, r4.v_host[p_target].norm(), dv_return, r4.symbolic_builds,
        );
    }
}
