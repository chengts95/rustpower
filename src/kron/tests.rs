use std::env;

use nalgebra::DVector;
use num_complex::Complex64;

use crate::{
    basic::{
        ecs::{
            elements::{PPNetwork, VBusPu},
            plugin::default_app,
            powerflow::systems::PowerFlowMat,
        },
        solver::DefaultSolver,
    },
    io::pandapower::{Bus, ExtGrid, Gen, Line, Load, Network, Transformer, load_csv_zip},
    qlim::{QlimOptions, RemoteVoltageGroup, RemoteVoltageMember, prepare_qlim},
};

use super::{KronOptions, PreparedKron};

type DefaultKron = PreparedKron<DefaultSolver>;

fn load_case_app(rel_path: &str) -> bevy_app::App {
    let dir = env::var("CARGO_MANIFEST_DIR").unwrap();
    let path = format!("{dir}/{rel_path}");
    let net = load_csv_zip(&path).unwrap();
    let mut app = default_app();
    app.world_mut().insert_resource(PPNetwork(net));
    app.update();
    app
}

fn make_bus(index: i64, vn_kv: f64) -> Bus {
    Bus {
        index,
        name: Some(format!("bus_{index}")),
        vn_kv,
        r#type: Some("b".into()),
        zone: None,
        in_service: true,
        max_vm_pu: Some(1.1),
        min_vm_pu: Some(0.9),
    }
}

fn make_line(index: i64, from_bus: i64, to_bus: i64, r: f64, x: f64) -> Line {
    Line {
        index: Some(index),
        name: Some(format!("line_{index}")),
        std_type: None,
        from_bus,
        to_bus,
        length_km: 10.0,
        r_ohm_per_km: r,
        x_ohm_per_km: x,
        c_nf_per_km: 5.0,
        g_us_per_km: 0.0,
        max_i_ka: Some(1.0),
        df: 1.0,
        parallel: 1,
        type_: Some("ol".into()),
        in_service: true,
        max_loading_percent: None,
    }
}

fn make_gsu(index: i64, hv_bus: i64, lv_bus: i64, vkr_percent: f64) -> Transformer {
    Transformer {
        index: Some(index),
        name: Some(format!("gsu_{index}")),
        std_type: None,
        hv_bus,
        lv_bus,
        sn_mva: 250.0,
        vn_hv_kv: 230.0,
        vn_lv_kv: 20.0,
        vk_percent: 12.0,
        vkr_percent,
        pfe_kw: 0.0,
        i0_percent: 0.0,
        shift_degree: 0.0,
        tap_side: Some("hv".into()),
        tap_neutral: Some(0.0),
        tap_min: Some(-5.0),
        tap_max: Some(5.0),
        tap_step_percent: Some(1.0),
        tap_step_degree: Some(0.0),
        tap_pos: Some(0.0),
        tap_phase_shifter: false,
        parallel: 1,
        df: 1.0,
        in_service: true,
        max_loading_percent: None,
    }
}

#[test]
fn synthetic_lossy_gsu_poi_rvc_regulating_and_saturated_parity() {
    // 4-bus grid:
    //   Bus 0 (230 kV Slack) --line-- Bus 1 (230 kV POI) --line-- Bus 2 (230 kV Load)
    //   Bus 3 (20 kV LV Gen, d=1) --lossy GSU (vkr=1.5%)--> Bus 1 (POI)
    // Gen at Bus 3 regulates HV POI Bus 1 (PoiRvc!).
    let build_net = |q_max_mvar: f64| -> Network {
        Network {
            bus: vec![
                make_bus(0, 230.0),
                make_bus(1, 230.0),
                make_bus(2, 230.0),
                make_bus(3, 20.0),
            ],
            ext_grid: Some(vec![ExtGrid {
                name: Some("slack".into()),
                bus: 0,
                vm_pu: 1.02,
                va_degree: 0.0,
                in_service: true,
                ..Default::default()
            }]),
            r#gen: Some(vec![Gen {
                name: Some("g3".into()),
                bus: 3,
                p_mw: 120.0,
                vm_pu: 1.01,
                sn_mva: Some(250.0),
                min_q_mvar: -80.0,
                max_q_mvar: q_max_mvar,
                min_p_mw: 0.0,
                max_p_mw: 250.0,
                scaling: 1.0,
                slack: false,
                controllable: Some(true),
                in_service: true,
                ..Default::default()
            }]),
            load: Some(vec![Load {
                name: Some("load2".into()),
                bus: 2,
                p_mw: 180.0,
                q_mvar: 75.0,
                scaling: 1.0,
                in_service: true,
                ..Default::default()
            }]),
            line: Some(vec![
                make_line(0, 0, 1, 0.04, 0.28),
                make_line(1, 1, 2, 0.05, 0.35),
            ]),
            trafo: Some(vec![make_gsu(0, 1, 3, 1.5)]),
            ..Default::default()
        }
    };

    for &(label, v_set_poi, q_max_mvar, expect_zero_border) in &[
        ("Regulating (0 Schur ports!)", 1.022, 300.0, true),
        ("Saturated QMax (POI releases)", 1.030, 25.0, false),
    ] {
        let mut app = default_app();
        app.world_mut().insert_resource(PPNetwork(build_net(q_max_mvar)));
        app.update();

        let rvc = vec![RemoteVoltageGroup {
            target_bus_index: 1,
            v_set_pu: v_set_poi,
            members: vec![RemoteVoltageMember {
                bus_index: 3,
                alpha: 1.0,
                q0_pu: Some(0.0),
                q_min_pu: -0.80,
                q_max_pu: q_max_mvar / 100.0,
            }],
        }];

        let mut qlim = prepare_qlim(app.world_mut(), &rvc).unwrap();
        let ref_rep = qlim
            .run(QlimOptions {
                tol: 1e-12,
                enable_local_qlim: true,
                allow_pv_release: true,
                ..Default::default()
            })
            .unwrap();

        let mut kron = DefaultKron::from_world(app.world_mut(), Some(&rvc), None, true).unwrap();
        assert_eq!(kron.mesh().num_poi_rvc_plants(), 1);
        assert_eq!(kron.mesh().num_global_rvc(), 0);
        assert_eq!(kron.mesh().host.n_host(), 3);

        let k_rep = kron
            .run(KronOptions {
                tol: 1e-12,
                enable_local_qlim: true,
                allow_pv_release: true,
                ..Default::default()
            })
            .unwrap();

        assert!(ref_rep.converged, "{label}: ref failed");
        assert!(
            k_rep.converged,
            "{label}: kron failed (it={} res={:.3e} err={:?})",
            k_rep.iterations, k_rep.max_residual, k_rep.error
        );
        if expect_zero_border {
            println!(
                "[PoiRvc {label} pre-assert] it={} kmax={} res={:.3e} V_poi={:.6} q_g={:.4} status={:?}",
                k_rep.iterations,
                k_rep.max_border_size,
                k_rep.max_residual,
                k_rep.remote_groups[0].v_actual_pu,
                k_rep.bus_q_gen_mvar[3],
                k_rep.remote_groups[0].status,
            );
            assert_eq!(
                k_rep.max_border_size, 0,
                "{label}: regulating PoiRvc must use 0 Schur ports!"
            );
        }
        let max_dv = ref_rep
            .voltage
            .iter()
            .zip(k_rep.voltage.iter())
            .map(|(a, b)| (a - b).norm())
            .fold(0.0_f64, f64::max);
        let max_dq = ref_rep
            .bus_q_gen_mvar
            .iter()
            .zip(k_rep.bus_q_gen_mvar.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        println!(
            "[PoiRvc {label}] it={} kmax={} max|dV|={:.3e} max|dQ|={:.3e} MVar | V_poi={:.6} status={:?}",
            k_rep.iterations,
            k_rep.max_border_size,
            max_dv,
            max_dq,
            k_rep.remote_groups[0].v_actual_pu,
            k_rep.remote_groups[0].status,
        );
        assert!(max_dv < 1e-11, "{label}: voltage mismatch {max_dv:.3e}");
        assert!(max_dq < 1e-9, "{label}: Q mismatch {max_dq:.3e}");
        assert_eq!(ref_rep.bus_status, k_rep.bus_status);
        assert_eq!(ref_rep.remote_groups[0].status, k_rep.remote_groups[0].status);
    }
}

#[test]
fn ieee118_and_pegase9241_dual_kron_matches_qlim_baseline() {
    // 1. IEEE 118: local Q_lim + multi-gen global RVC
    let mut app118 = load_case_app("cases/IEEE118/data.zip");
    let rvc_multi = vec![RemoteVoltageGroup {
        target_bus_index: 42,
        v_set_pu: 1.005,
        members: vec![
            RemoteVoltageMember {
                bus_index: 41,
                alpha: 0.7,
                q0_pu: Some(0.0),
                q_min_pu: -0.5,
                q_max_pu: 0.08,
            },
            RemoteVoltageMember {
                bus_index: 43,
                alpha: 0.3,
                q0_pu: Some(0.0),
                q_min_pu: -0.5,
                q_max_pu: 0.5,
            },
        ],
    }];

    for (label, rvc) in [("IEEE118 Local-QLim", &[][..]), ("IEEE118 Multi-RVC", &rvc_multi[..])] {
        let mut qlim = prepare_qlim(app118.world_mut(), rvc).unwrap();
        let ref_rep = qlim
            .run(QlimOptions {
                tol: 1e-10,
                enable_local_qlim: true,
                allow_pv_release: true,
                ..Default::default()
            })
            .unwrap();
        let mut kron = DefaultKron::from_world(app118.world_mut(), Some(rvc), None, true).unwrap();
        let k_rep = kron
            .run(KronOptions {
                tol: 1e-10,
                enable_local_qlim: true,
                allow_pv_release: true,
                ..Default::default()
            })
            .unwrap();
        assert!(ref_rep.converged && k_rep.converged);
        let max_dv = ref_rep
            .voltage
            .iter()
            .zip(k_rep.voltage.iter())
            .map(|(a, b)| (a - b).norm())
            .fold(0.0_f64, f64::max);
        println!(
            "[{label}] host={}/{} term_plants={} poi_rvc={} global_rvc={} | it={} kmax={} max|dV|={:.3e}",
            k_rep.host_n_bus,
            kron.mesh().full_n_bus,
            k_rep.condensed_terminal_plants,
            k_rep.condensed_poi_rvc_plants,
            k_rep.global_rvc_groups,
            k_rep.iterations,
            k_rep.max_border_size,
            max_dv,
        );
        assert!(max_dv < 1e-10, "{label}: voltage mismatch {max_dv:.3e}");
        assert_eq!(ref_rep.bus_status, k_rep.bus_status);
    }

    // 2. PEGASE 9241 parity & warm timing
    let mut app9k = load_case_app("cases/pegase9241/data.zip");
    let mut qlim9 = prepare_qlim(app9k.world_mut(), &[]).unwrap();
    let q_opts = QlimOptions {
        tol: 1e-8,
        max_iter: 40,
        enable_local_qlim: true,
        allow_pv_release: true,
        use_fused_schur: true,
        ..Default::default()
    };
    let _ = qlim9.run(q_opts).unwrap();
    let ref9 = qlim9.run(q_opts).unwrap();

    let mut kron9 = DefaultKron::from_world(app9k.world_mut(), Some(&[]), None, true).unwrap();
    let k_opts = KronOptions {
        tol: 1e-8,
        max_iter: 40,
        enable_local_qlim: true,
        allow_pv_release: true,
        use_fused_schur: true,
        ..Default::default()
    };
    let _ = kron9.run(k_opts).unwrap();
    let k9 = kron9.run(k_opts).unwrap();

    assert!(ref9.converged && k9.converged);
    let max_dv_9k = ref9
        .voltage
        .iter()
        .zip(k9.voltage.iter())
        .map(|(a, b)| (a - b).norm())
        .fold(0.0_f64, f64::max);
    println!(
        "[PEGASE 9241] host={}/{} term_plants={} | qlim_warm={:.1}ms (asm={:.1} fac={:.1} res={:.1} sch={:.1}) | kron_warm={:.1}ms (asm={:.1} fac={:.1} res={:.1} sch={:.1}) | max|dV|={:.3e}",
        k9.host_n_bus,
        kron9.mesh().full_n_bus,
        k9.condensed_terminal_plants,
        ref9.elapsed.as_secs_f64() * 1e3,
        ref9.timings.assemble.as_secs_f64() * 1e3,
        ref9.timings.factor.as_secs_f64() * 1e3,
        ref9.timings.resolve.as_secs_f64() * 1e3,
        ref9.timings.schur.as_secs_f64() * 1e3,
        k9.elapsed.as_secs_f64() * 1e3,
        k9.timings.assemble.as_secs_f64() * 1e3,
        k9.timings.factor.as_secs_f64() * 1e3,
        k9.timings.resolve.as_secs_f64() * 1e3,
        k9.timings.schur.as_secs_f64() * 1e3,
        max_dv_9k,
    );
    assert!(max_dv_9k < 1e-8, "PEGASE 9241 mismatch: {max_dv_9k:.3e}");
    assert_eq!(ref9.bus_status, k9.bus_status);
}

#[cfg(feature = "arrow")]
#[test]
fn activsg70k_dual_kron_parity_and_speedup() {
    use crate::basic::ecs::elements::bus::BusID;
    use crate::io::archive::aurora_format::ArchiveSnapshotRes;
    use crate::qlim::model::RemoteVoltageGroups;
    use bevy_archive::binary_archive::WorldArrowSnapshot;
    use std::fs;
    use std::path::Path;

    let dir = env::var("CARGO_MANIFEST_DIR").unwrap();
    let path = Path::new(&dir).join("cases/activsg70k_arrow.zip");
    if !path.exists() {
        println!("[Skip] {} not found on disk", path.display());
        return;
    }
    let raw = fs::read(&path).unwrap();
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
    {
        let mut mat = app.world_mut().resource_mut::<PowerFlowMat>();
        let n = mat.v_bus_init.len();
        mat.v_bus_init = DVector::from_fn(n, |p, _| v_init_orig[mat.from_perm[p]]);
    }

    let q_opts = QlimOptions {
        tol: 1e-8,
        max_iter: 25,
        gamma_scale: 0.05,
        qlim_activation_tol: 1e-4,
        enable_local_qlim: true,
        allow_pv_release: true,
        enable_adaptive_promotion: true,
        use_fused_schur: true,
        ..Default::default()
    };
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

    // 1. 70k Local Q_lim (0 RVC)
    let mut qlim0 = prepare_qlim(app.world_mut(), &[]).unwrap();
    let _r_off_cold = qlim0.run(q_opts).unwrap();
    let r_off_warm = qlim0.run(q_opts).unwrap();

    // Diagnostic: verify uncondensed KronMesh extraction parity against PowerFlowMat first.
    {
        let mat = app.world().resource::<PowerFlowMat>().clone();
        let km_flat =
            super::KronMesh::from_world(app.world_mut(), Some(&[]), Some(&v_init_orig), false)
                .unwrap();
        let mut max_ds = 0.0_f64;
        let mut max_dv_init = 0.0_f64;
        for orig in 0..mat.v_bus_init.len() {
            let p_mat = mat.to_perm[orig];
            let p_km = km_flat.host.full_to_host_perm[orig];
            max_ds = max_ds.max((mat.s_bus[p_mat] - km_flat.host.s_host[p_km]).norm());
            max_dv_init = max_dv_init.max((mat.v_bus_init[p_mat] - km_flat.host.v_init[p_km]).norm());
        }
        println!(
            "[70k Diag Flat] mat(npq={},npv={}) vs km_flat(npq={},npv={}) | max|dS|={:.3e} max|dV_init|={:.3e}",
            mat.npq, mat.npv, km_flat.host.npq, km_flat.host.npv, max_ds, max_dv_init
        );
    }

    let mut kron0 =
        DefaultKron::from_world(app.world_mut(), Some(&[]), Some(&v_init_orig), true).unwrap();
    println!(
        "[70k 0-RVC Mesh] full={} host={} (npq={}, npv={}) term_plants={} meshed_pv={}",
        kron0.mesh().full_n_bus,
        kron0.mesh().host.n_host(),
        kron0.mesh().host.npq,
        kron0.mesh().host.npv,
        kron0.mesh().num_terminal_plants(),
        kron0.mesh().num_meshed_pv(),
    );
    let _k_on_cold = kron0.run(k_opts).unwrap();
    let k_on_warm = kron0.run(k_opts).unwrap();

    assert!(r_off_warm.converged, "70k 0-RVC qlim failed: {:?}", r_off_warm.error);
    assert!(
        k_on_warm.converged,
        "70k 0-RVC kron failed: it={} res={:.3e} err={:?}",
        k_on_warm.iterations, k_on_warm.max_residual, k_on_warm.error
    );
    let max_dv_0 = r_off_warm
        .voltage
        .iter()
        .zip(k_on_warm.voltage.iter())
        .map(|(a, b)| (a - b).norm())
        .fold(0.0_f64, f64::max);
    println!(
        "[70k 0-RVC] qlim warm={:.1}ms (asm={:.1} fac={:.1} res={:.1} sch={:.1} prom={:.1}, it={}, kmax={}, prom_n={}) | kron warm={:.1}ms (asm={:.1} fac={:.1} res={:.1} sch={:.1}, it={}, kmax={}) | max|dV|={:.3e}",
        r_off_warm.elapsed.as_secs_f64() * 1e3,
        r_off_warm.timings.assemble.as_secs_f64() * 1e3,
        r_off_warm.timings.factor.as_secs_f64() * 1e3,
        r_off_warm.timings.resolve.as_secs_f64() * 1e3,
        r_off_warm.timings.schur.as_secs_f64() * 1e3,
        r_off_warm.timings.promote.as_secs_f64() * 1e3,
        r_off_warm.iterations,
        r_off_warm.max_border_size,
        r_off_warm.promoted_buses,
        k_on_warm.elapsed.as_secs_f64() * 1e3,
        k_on_warm.timings.assemble.as_secs_f64() * 1e3,
        k_on_warm.timings.factor.as_secs_f64() * 1e3,
        k_on_warm.timings.resolve.as_secs_f64() * 1e3,
        k_on_warm.timings.schur.as_secs_f64() * 1e3,
        k_on_warm.iterations,
        k_on_warm.max_border_size,
        max_dv_0,
    );
    assert!(max_dv_0 < 1e-8, "70k 0-RVC parity failed: {max_dv_0:.3e}");
    assert_eq!(r_off_warm.bus_status, k_on_warm.bus_status);

    // 2. 70k ALL 565 RVC + Local Q_lim
    let mut qlim_rvc = prepare_qlim(app.world_mut(), &all_rvc).unwrap();
    let _rr_off_cold = qlim_rvc.run(q_opts).unwrap();
    let rr_off_warm = qlim_rvc.run(q_opts).unwrap();

    let mut kron_rvc =
        DefaultKron::from_world(app.world_mut(), Some(&all_rvc), Some(&v_init_orig), true).unwrap();
    println!(
        "[70k 565-RVC Mesh] full={} host={} (npq={}, npv={}) | term_units={} poi_rvc={} ({} units) global_rvc={} meshed_pv={}",
        kron_rvc.mesh().full_n_bus,
        kron_rvc.mesh().host.n_host(),
        kron_rvc.mesh().host.npq,
        kron_rvc.mesh().host.npv,
        kron_rvc.mesh().num_terminal_plants(),
        kron_rvc.mesh().num_poi_rvc_plants(),
        kron_rvc.mesh().plants.num_poi_rvc_units(),
        kron_rvc.mesh().num_global_rvc(),
        kron_rvc.mesh().num_meshed_pv(),
    );
    let _kr_on_cold = kron_rvc.run(k_opts).unwrap();
    let kr_on_warm = kron_rvc.run(k_opts).unwrap();

    assert!(rr_off_warm.converged, "70k 565-RVC qlim failed: {:?}", rr_off_warm.error);
    assert!(
        kr_on_warm.converged,
        "70k 565-RVC kron failed: it={} res={:.3e} err={:?}",
        kr_on_warm.iterations, kr_on_warm.max_residual, kr_on_warm.error
    );
    let max_dv_rvc = rr_off_warm
        .voltage
        .iter()
        .zip(kr_on_warm.voltage.iter())
        .map(|(a, b)| (a - b).norm())
        .fold(0.0_f64, f64::max);
    println!(
        "[70k 565-RVC] qlim warm={:.1}ms (asm={:.1} fac={:.1} res={:.1} sch={:.1} prom={:.1}, it={}, kmax={}) | kron warm={:.1}ms (asm={:.1} fac={:.1} res={:.1} sch={:.1}, it={}, kmax={}) | max|dV|={:.3e}",
        rr_off_warm.elapsed.as_secs_f64() * 1e3,
        rr_off_warm.timings.assemble.as_secs_f64() * 1e3,
        rr_off_warm.timings.factor.as_secs_f64() * 1e3,
        rr_off_warm.timings.resolve.as_secs_f64() * 1e3,
        rr_off_warm.timings.schur.as_secs_f64() * 1e3,
        rr_off_warm.timings.promote.as_secs_f64() * 1e3,
        rr_off_warm.iterations,
        rr_off_warm.max_border_size,
        kr_on_warm.elapsed.as_secs_f64() * 1e3,
        kr_on_warm.timings.assemble.as_secs_f64() * 1e3,
        kr_on_warm.timings.factor.as_secs_f64() * 1e3,
        kr_on_warm.timings.resolve.as_secs_f64() * 1e3,
        kr_on_warm.timings.schur.as_secs_f64() * 1e3,
        kr_on_warm.iterations,
        kr_on_warm.max_border_size,
        max_dv_rvc,
    );
    assert!(max_dv_rvc < 1e-8, "70k 565-RVC parity failed: {max_dv_rvc:.3e}");
    assert_eq!(rr_off_warm.bus_status, kr_on_warm.bus_status);
}
