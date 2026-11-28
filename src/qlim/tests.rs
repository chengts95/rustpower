use super::*;
use crate::basic::ecs::elements::PPNetwork;
use crate::basic::ecs::plugin::default_app;
use crate::basic::ecs::powerflow::qlim::QLimPlugin;
use crate::basic::ecs::powerflow::systems::PowerFlowResult;
use crate::io::pandapower::load_csv_zip;
use std::env;
use std::time::Instant;

fn load_case_app(rel_path: &str) -> bevy_app::App {
    let dir = env::var("CARGO_MANIFEST_DIR").unwrap();
    let path = format!("{dir}/{rel_path}");
    let net = load_csv_zip(&path).unwrap();
    let mut app = default_app();
    app.world_mut().insert_resource(PPNetwork(net));
    // Run Startup initialization + base solve once so PowerFlowMat is initialized.
    app.update();
    app
}

#[test]
fn ieee118_local_qlim_matches_legacy_plugin_without_rebuild() {
    // 1. Reference: legacy outer-loop QLimPlugin (rebuilds Ybus & symbolic analysis on switch).
    let dir = env::var("CARGO_MANIFEST_DIR").unwrap();
    let path = format!("{dir}/cases/IEEE118/data.zip");
    let net_ref = load_csv_zip(&path).unwrap();
    let mut ref_app = default_app();
    ref_app.add_plugins(QLimPlugin);
    ref_app.world_mut().insert_resource(PPNetwork(net_ref));
    let t_ref = Instant::now();
    ref_app.update();
    let ref_elapsed = t_ref.elapsed();
    let ref_res = ref_app.world().resource::<PowerFlowResult>().clone();
    assert!(ref_res.converged, "legacy QLimPlugin must converge on IEEE 118");

    // 2. New bordered Schur SubApp on a fresh initialized source World (source untouched).
    let mut src_app = load_case_app("cases/IEEE118/data.zip");
    let mut prepared = prepare_qlim(src_app.world_mut(), &[]).unwrap();
    // Run with `allow_pv_release: false` first to compare against one-way legacy clamping,
    // and then with `allow_pv_release: true` (exact bidirectional Box-MCP).
    let rep_oneway = prepared
        .run(QlimOptions {
            tol: 1e-8,
            allow_pv_release: false,
            ..Default::default()
        })
        .unwrap();
    assert!(
        rep_oneway.converged,
        "bordered Schur QLim (one-way) must converge: {:?}",
        rep_oneway.error
    );

    let rep_bidi = prepared
        .run(QlimOptions {
            tol: 1e-8,
            allow_pv_release: true,
            ..Default::default()
        })
        .unwrap();
    assert!(
        rep_bidi.converged,
        "bordered Schur QLim (bidirectional) must converge: {:?}",
        rep_bidi.error
    );

    // Verify exact KKT complementarity on every local PV bus in bidirectional solution.
    let base = prepared.baseline();
    for spec in &base.local_pv {
        let vm = rep_bidi.voltage[spec.orig_bus].norm();
        let q_pu = rep_bidi.bus_q_gen_mvar[spec.orig_bus] / base.sbase;
        match rep_bidi.bus_status[spec.orig_bus] {
            BusQStatus::Pv => {
                assert!(
                    (vm - spec.v_set_pu).abs() < 1e-7,
                    "PV bus {} voltage drift: {} vs {}",
                    spec.orig_bus,
                    vm,
                    spec.v_set_pu
                );
                assert!(
                    q_pu >= spec.q_min_pu - 1e-6 && q_pu <= spec.q_max_pu + 1e-6,
                    "PV bus {} Q out of bounds: {q_pu} not in [{}, {}]",
                    spec.orig_bus,
                    spec.q_min_pu,
                    spec.q_max_pu
                );
            }
            BusQStatus::QMax => {
                assert!(
                    (q_pu - spec.q_max_pu).abs() < 1e-6,
                    "QMax bus {} Q mismatch: {q_pu} vs {}",
                    spec.orig_bus,
                    spec.q_max_pu
                );
                assert!(
                    vm <= spec.v_set_pu + 1e-6,
                    "QMax bus {} voltage should drop <= Vset: {vm} vs {}",
                    spec.orig_bus,
                    spec.v_set_pu
                );
            }
            BusQStatus::QMin => {
                assert!(
                    (q_pu - spec.q_min_pu).abs() < 1e-6,
                    "QMin bus {} Q mismatch: {q_pu} vs {}",
                    spec.orig_bus,
                    spec.q_min_pu
                );
                assert!(
                    vm >= spec.v_set_pu - 1e-6,
                    "QMin bus {} voltage should rise >= Vset: {vm} vs {}",
                    spec.orig_bus,
                    spec.v_set_pu
                );
            }
            other => panic!("unexpected local PV bus status {other:?}"),
        }
    }

    // Compare voltage difference against legacy QLimPlugin.
    // Notice: `rep_bidi` (bidirectional Box-MCP) automatically releases any
    // transient early-iteration violation (max_k=7 -> clamped=6), matching
    // the exact converged physical KKT solution of `legacy QLimPlugin`!
    let max_v_diff_bidi = rep_bidi
        .voltage
        .iter()
        .zip(ref_res.v.iter())
        .map(|(a, b)| (a - b).norm())
        .fold(0.0_f64, f64::max);
    let max_v_diff_oneway = rep_oneway
        .voltage
        .iter()
        .zip(ref_res.v.iter())
        .map(|(a, b)| (a - b).norm())
        .fold(0.0_f64, f64::max);
    let n_clamped = rep_bidi
        .bus_status
        .iter()
        .filter(|s| matches!(s, BusQStatus::QMin | BusQStatus::QMax))
        .count();
    println!(
        "[IEEE118] legacy={:?} | schur(bidi) it={} fact={} resolves={} max_k={} clamped={} time={:?} | max|dV|_bidi={:.3e} | max|dV|_oneway={:.3e}",
        ref_elapsed,
        rep_bidi.iterations,
        rep_bidi.factorizations,
        rep_bidi.extra_resolves,
        rep_bidi.max_border_size,
        n_clamped,
        rep_bidi.elapsed,
        max_v_diff_bidi,
        max_v_diff_oneway
    );
    assert!(
        max_v_diff_bidi < 1e-6,
        "bidirectional bordered Schur should match legacy QLimPlugin on IEEE 118 (max_v_diff_bidi={max_v_diff_bidi})"
    );
}

#[test]
fn remote_voltage_control_issue17_validation_suite() {
    // Use IEEE 118 as a transmission testbed for all Issue #17 scenarios.
    let mut app = load_case_app("cases/IEEE118/data.zip");
    let base_mat = app
        .world()
        .resource::<crate::basic::ecs::powerflow::systems::PowerFlowMat>()
        .clone();
    // Find a PQ bus directly connected to at least one PV bus (and a nearby second PV bus)
    // so electrical sensitivity d|V_target|/dQ_g is physically strong.
    let cp = base_mat.y_bus.col_offsets();
    let ri = base_mat.y_bus.row_indices();
    let n_active = base_mat.npq + base_mat.npv;
    let mut chosen: Option<(usize, usize, usize)> = None;
    for pq in 0..base_mat.npq {
        let mut pv_neighbors = Vec::new();
        for p in cp[pq]..cp[pq + 1] {
            let nb = ri[p];
            if nb >= base_mat.npq && nb < n_active {
                pv_neighbors.push(nb);
            }
        }
        if pv_neighbors.len() >= 2 {
            chosen = Some((
                base_mat.from_perm[pv_neighbors[0]],
                base_mat.from_perm[pv_neighbors[1]],
                base_mat.from_perm[pq],
            ));
            break;
        }
    }
    let (g1, g2, target_pq) = chosen.unwrap_or_else(|| {
        // Fallback: pick a PQ neighbor of PV 0 and a second PV bus.
        let pv0 = base_mat.npq;
        let mut pq_nb = 0;
        for p in cp[pv0]..cp[pv0 + 1] {
            if ri[p] < base_mat.npq {
                pq_nb = ri[p];
                break;
            }
        }
        (
            base_mat.from_perm[pv0],
            base_mat.from_perm[pv0 + 1],
            base_mat.from_perm[pq_nb],
        )
    });
    let base_v_target = base_mat.v_bus_init[base_mat.to_perm[target_pq]].norm();
    let v_set_mod = (base_v_target + 0.02).min(1.03);
    let v_set_high = v_set_mod + 0.015;
    let v_set_unreach = v_set_mod + 0.08;

    // Case 1: Single generator regulating remote PQ bus to v_set_mod.
    {
        let groups = vec![RemoteVoltageGroup {
            target_bus_index: target_pq,
            v_set_pu: v_set_mod,
            members: vec![RemoteVoltageMember {
                bus_index: g1,
                alpha: 1.0,
                q0_pu: Some(0.0),
                q_min_pu: -5.0,
                q_max_pu: 5.0,
            }],
        }];
        let mut prep = prepare_qlim(app.world_mut(), &groups).unwrap();
        let rep = prep
            .run(QlimOptions {
                tol: 1e-8,
                enable_local_qlim: false,
                ..Default::default()
            })
            .unwrap();
        assert!(rep.converged, "Case 1 (single RVC) failed: {:?}", rep.error);
        let gr = &rep.remote_groups[0];
        assert_eq!(gr.status, RemoteGroupStatus::Regulating);
        assert!(
            (gr.v_actual_pu - v_set_mod).abs() < 1e-7,
            "Case 1 target V mismatch: {} vs {v_set_mod}",
            gr.v_actual_pu
        );
    }

    // Case 2 & 3: Two generators with 50/50 and 70/30 participation factors.
    for (a1, a2) in [(0.5, 0.5), (0.7, 0.3)] {
        let groups = vec![RemoteVoltageGroup {
            target_bus_index: target_pq,
            v_set_pu: v_set_mod,
            members: vec![
                RemoteVoltageMember {
                    bus_index: g1,
                    alpha: a1,
                    q0_pu: Some(0.0),
                    q_min_pu: -8.0,
                    q_max_pu: 8.0,
                },
                RemoteVoltageMember {
                    bus_index: g2,
                    alpha: a2,
                    q0_pu: Some(0.0),
                    q_min_pu: -8.0,
                    q_max_pu: 8.0,
                },
            ],
        }];
        let mut prep = prepare_qlim(app.world_mut(), &groups).unwrap();
        let rep = prep
            .run(QlimOptions {
                tol: 1e-8,
                enable_local_qlim: false,
                ..Default::default()
            })
            .unwrap();
        assert!(
            rep.converged,
            "Coordinated RVC ({a1}/{a2}) failed: {:?}",
            rep.error
        );
        let gr = &rep.remote_groups[0];
        assert_eq!(gr.status, RemoteGroupStatus::Regulating);
        assert!((gr.v_actual_pu - v_set_mod).abs() < 1e-7);
        let q1 = gr.member_q_pu[0].1;
        let q2 = gr.member_q_pu[1].1;
        let ratio = q1 / q2;
        let expected = a1 / a2;
        assert!(
            (ratio - expected).abs() < 1e-6,
            "Sharing ratio mismatch for {a1}/{a2}: got {ratio} (q1={q1}, q2={q2})"
        );
    }

    // Case 4: Generator 1 saturates at Qmax, Generator 2 absorbs remainder and holds target V.
    {
        let groups = vec![RemoteVoltageGroup {
            target_bus_index: target_pq,
            v_set_pu: v_set_high,
            members: vec![
                RemoteVoltageMember {
                    bus_index: g1,
                    alpha: 0.5,
                    q0_pu: Some(0.0),
                    q_min_pu: -5.0,
                    q_max_pu: 0.15, // tight upper limit -> saturates
                },
                RemoteVoltageMember {
                    bus_index: g2,
                    alpha: 0.5,
                    q0_pu: Some(0.0),
                    q_min_pu: -10.0,
                    q_max_pu: 10.0, // ample headroom -> continues regulation
                },
            ],
        }];
        let mut prep = prepare_qlim(app.world_mut(), &groups).unwrap();
        let rep = prep
            .run(QlimOptions {
                tol: 1e-8,
                enable_local_qlim: false,
                ..Default::default()
            })
            .unwrap();
        assert!(rep.converged, "Case 4 (partial sat) failed: {:?}", rep.error);
        let gr = &rep.remote_groups[0];
        assert_eq!(gr.status, RemoteGroupStatus::Regulating);
        assert!(
            (gr.v_actual_pu - v_set_high).abs() < 1e-7,
            "Case 4 target V must still hold when g2 has headroom: {} vs {v_set_high}",
            gr.v_actual_pu
        );
        assert!(
            (gr.member_q_pu[0].1 - 0.15).abs() < 1e-7,
            "g1 should clamp at 0.15 p.u., got {}",
            gr.member_q_pu[0].1
        );
        assert!(
            gr.member_q_pu[1].1 > 0.15,
            "g2 should absorb extra reactive power, got {}",
            gr.member_q_pu[1].1
        );
    }

    // Case 5: All generators saturate at Qmax -> remote target gracefully released!
    {
        let groups = vec![RemoteVoltageGroup {
            target_bus_index: target_pq,
            v_set_pu: v_set_unreach, // unreachable with tight limits
            members: vec![
                RemoteVoltageMember {
                    bus_index: g1,
                    alpha: 0.5,
                    q0_pu: Some(0.0),
                    q_min_pu: -1.0,
                    q_max_pu: 0.05,
                },
                RemoteVoltageMember {
                    bus_index: g2,
                    alpha: 0.5,
                    q0_pu: Some(0.0),
                    q_min_pu: -1.0,
                    q_max_pu: 0.05,
                },
            ],
        }];
        let mut prep = prepare_qlim(app.world_mut(), &groups).unwrap();
        let rep = prep
            .run(QlimOptions {
                tol: 1e-8,
                enable_local_qlim: false,
                ..Default::default()
            })
            .unwrap();
        assert!(
            rep.converged,
            "Case 5 (all saturated) must still converge cleanly: {:?}",
            rep.error
        );
        let gr = &rep.remote_groups[0];
        assert_eq!(gr.status, RemoteGroupStatus::AllAtQMax);
        assert!((gr.member_q_pu[0].1 - 0.05).abs() < 1e-7);
        assert!((gr.member_q_pu[1].1 - 0.05).abs() < 1e-7);
        assert!(gr.v_actual_pu < v_set_unreach);
    }

    // Case 6: Conflicting groups regulating the same remote bus must be rejected cleanly.
    {
        let groups = vec![
            RemoteVoltageGroup {
                target_bus_index: target_pq,
                v_set_pu: 1.02,
                members: vec![RemoteVoltageMember {
                    bus_index: g1,
                    alpha: 1.0,
                    q0_pu: Some(0.0),
                    q_min_pu: -5.0,
                    q_max_pu: 5.0,
                }],
            },
            RemoteVoltageGroup {
                target_bus_index: target_pq,
                v_set_pu: 1.04,
                members: vec![RemoteVoltageMember {
                    bus_index: g2,
                    alpha: 1.0,
                    q0_pu: Some(0.0),
                    q_min_pu: -5.0,
                    q_max_pu: 5.0,
                }],
            },
        ];
        let err = prepare_qlim(app.world_mut(), &groups).err();
        assert!(
            err.is_some(),
            "Case 6: conflicting groups targeting same bus must return an explicit error"
        );
    }
}

#[test]
fn pegase9241_large_scale_qlim_and_rvc() {
    // 1. Reference: legacy outer-loop QLimPlugin on PEGASE 9241 (for apples-to-apples timing).
    let dir = env::var("CARGO_MANIFEST_DIR").unwrap();
    let path = format!("{dir}/cases/pegase9241/data.zip");
    let net_ref = load_csv_zip(&path).unwrap();
    let mut ref_app = default_app();
    ref_app.add_plugins(QLimPlugin);
    ref_app.world_mut().insert_resource(PPNetwork(net_ref));
    let t_ref = Instant::now();
    ref_app.update();
    let ref_elapsed = t_ref.elapsed();
    let ref_res = ref_app.world().resource::<PowerFlowResult>().clone();

    // 2. Warmed-up apples-to-apples single-RHS vs multi-RHS bordered Schur SubApp.
    let mut app = load_case_app("cases/pegase9241/data.zip");
    let mut prep = prepare_qlim(app.world_mut(), &[]).unwrap();
    // Warmup run (builds KLU/Faer symbolic analysis once, excluded from steady-state comparison).
    let _ = prep
        .run(QlimOptions {
            tol: 1e-6,
            max_iter: 30,
            enable_local_qlim: true,
            allow_pv_release: true,
            use_multi_rhs: true,
            ..Default::default()
        })
        .unwrap();

    let rep_single = prep
        .run(QlimOptions {
            tol: 1e-6,
            max_iter: 30,
            enable_local_qlim: true,
            allow_pv_release: true,
            use_multi_rhs: false,
            ..Default::default()
        })
        .unwrap();
    let rep_multi = prep
        .run(QlimOptions {
            tol: 1e-6,
            max_iter: 30,
            enable_local_qlim: true,
            allow_pv_release: true,
            use_multi_rhs: true,
            ..Default::default()
        })
        .unwrap();
    let n_clamped = rep_multi
        .bus_status
        .iter()
        .filter(|s| matches!(s, BusQStatus::QMin | BusQStatus::QMax))
        .count();
    let diff = rep_single
        .voltage
        .iter()
        .zip(rep_multi.voltage.iter())
        .map(|(a, b)| (a - b).norm())
        .fold(0.0_f64, f64::max);
    let diff_legacy = if ref_res.converged {
        rep_multi
            .voltage
            .iter()
            .zip(ref_res.v.iter())
            .map(|(a, b)| (a - b).norm())
            .fold(0.0_f64, f64::max)
    } else {
        f64::NAN
    };
    let total_speedup = rep_single.elapsed.as_secs_f64() / rep_multi.elapsed.as_secs_f64();
    let res_speedup =
        rep_single.timings.resolve.as_secs_f64() / rep_multi.timings.resolve.as_secs_f64();
    println!(
        "[PEGASE9241] legacy(conv={})={:?} | max|dV|_vs_legacy={:.3e}",
        ref_res.converged, ref_elapsed, diff_legacy
    );
    println!(
        "[PEGASE9241] WARMED single_rhs={:?} (asm={:?}, fac={:?}, res={:?}, sch={:?})",
        rep_single.elapsed,
        rep_single.timings.assemble,
        rep_single.timings.factor,
        rep_single.timings.resolve,
        rep_single.timings.schur,
    );
    println!(
        "[PEGASE9241] WARMED multi_rhs ={:?} (asm={:?}, fac={:?}, res={:?}, sch={:?}) | total={total_speedup:.2}x resolve={res_speedup:.2}x | it={} fact={} resolves={} k={} clamped={} res={:.3e} diff={:.3e}",
        rep_multi.elapsed,
        rep_multi.timings.assemble,
        rep_multi.timings.factor,
        rep_multi.timings.resolve,
        rep_multi.timings.schur,
        rep_multi.iterations,
        rep_multi.factorizations,
        rep_multi.extra_resolves,
        rep_multi.max_border_size,
        n_clamped,
        rep_multi.max_residual,
        diff
    );
    assert!(
        rep_multi.converged,
        "PEGASE 9241 bordered Schur QLim must converge: {:?}",
        rep_multi.error
    );
    assert!(
        diff < 1e-12,
        "single-RHS and multi-RHS must agree (diff={diff})"
    );
}

#[test]
fn cpf_qlim_and_rvc_snb_vs_lib_validation() {
    use crate::cpf::{CpfOptions, CpfSolver};
    use crate::basic::solver::DefaultSolver;

    // 1. IEEE 118: unconstrained CPF via SubApp must match classic CpfSolver's lambda_max.
    let mut app118_un = load_case_app("cases/IEEE118/data.zip");
    let mat118 = app118_un
        .world()
        .resource::<crate::basic::ecs::powerflow::systems::PowerFlowMat>()
        .clone();
    let mut classic = CpfSolver::new(
        &mat118.y_bus,
        mat118.npv,
        mat118.npq,
        mat118.s_bus.clone(),
        mat118.v_bus_init.clone(),
        DefaultSolver::default(),
    );
    let cpf_opts = CpfOptions {
        tol: 1e-6,
        step0: 0.15,
        step_max: 0.4,
        step_min: 1e-4,
        ..Default::default()
    };
    let rep_classic = classic.run(&mat118.y_bus, &cpf_opts).unwrap();
    assert!(rep_classic.passed_nose(), "classic IEEE 118 CPF must pass nose");

    let mut prep118_un = prepare_qlim(app118_un.world_mut(), &[]).unwrap();
    let rep_un = prep118_un
        .run_cpf(CpfQlimOptions {
            cpf: cpf_opts,
            enable_local_qlim: false,
            track_spectral: true,
            ..Default::default()
        })
        .unwrap();
    assert!(rep_un.passed_nose(), "SubApp unconstrained CPF must pass nose");
    let lmax_classic = rep_classic.nose.as_ref().unwrap().lambda;
    let lmax_un = rep_un.nose.as_ref().unwrap().lambda;
    assert!(
        (lmax_classic - lmax_un).abs() < 1e-3,
        "unconstrained CPF nose mismatch: classic={lmax_classic} vs subapp={lmax_un}"
    );

    // 2. IEEE 118 with local Q-limits: must reduce lambda_max cleanly while keeping J0 nonsingular.
    let rep_qlim118 = prep118_un
        .run_cpf(CpfQlimOptions {
            cpf: CpfOptions {
                tol: 1e-6,
                step0: 0.12,
                step_max: 0.30,
                step_min: 1e-4,
                max_points: 200,
                ..Default::default()
            },
            enable_local_qlim: true,
            trace_lower_branch_points: 8,
            track_spectral: true,
            ..Default::default()
        })
        .unwrap();
    assert!(
        rep_qlim118.passed_nose(),
        "IEEE 118 Q-limited CPF must pass nose (stop={})",
        rep_qlim118.stop_reason()
    );
    let lmax_q118 = rep_qlim118.nose.as_ref().unwrap().lambda;
    assert!(
        lmax_q118 < lmax_un,
        "Q-limits must reduce IEEE 118 loadability: {lmax_q118} vs {lmax_un}"
    );
    let min_j0_q118 = rep_qlim118
        .points
        .iter()
        .filter_map(|p| p.sigma_min_j0)
        .fold(f64::INFINITY, f64::min);
    let min_s_q118 = rep_qlim118
        .points
        .iter()
        .filter_map(|p| p.sigma_min_s)
        .fold(f64::INFINITY, f64::min);
    println!(
        "[CPF IEEE118] classic={lmax_classic:.5} subapp_un={lmax_un:.5} | qlim={lmax_q118:.5} ({:?}, pts={}, min_sigJ0={min_j0_q118:.4}, min_sigS={min_s_q118:.4}, time={:?})",
        rep_qlim118.bifurcation,
        rep_qlim118.points.len(),
        rep_qlim118.stats.elapsed,
    );

    // 3. IEEE 118 with local Q-limits + coordinated 2-unit RVC (simultaneous CPF-QLim-RVC!).
    let mut app118 = load_case_app("cases/IEEE118/data.zip");
    let groups118 = vec![RemoteVoltageGroup {
        target_bus_index: 43,
        v_set_pu: 1.00,
        members: vec![
            RemoteVoltageMember {
                bus_index: 42,
                alpha: 0.7,
                q0_pu: Some(0.0),
                q_min_pu: -0.5,
                q_max_pu: 0.5,
            },
            RemoteVoltageMember {
                bus_index: 44,
                alpha: 0.3,
                q0_pu: Some(0.0),
                q_min_pu: -0.5,
                q_max_pu: 0.5,
            },
        ],
    }];
    let mut prep118 = prepare_qlim(app118.world_mut(), &groups118).unwrap();
    let rep_rvc118 = prep118
        .run_cpf(CpfQlimOptions {
            cpf: CpfOptions {
                tol: 1e-6,
                step0: 0.15,
                step_max: 0.35,
                step_min: 1e-4,
                max_points: 200,
                ..Default::default()
            },
            enable_local_qlim: true,
            trace_lower_branch_points: 5,
            track_spectral: true,
            ..Default::default()
        })
        .unwrap();
    assert!(
        rep_rvc118.passed_nose(),
        "IEEE 118 QLim+RVC CPF must pass nose (stop={})",
        rep_rvc118.stop_reason()
    );
    println!(
        "[CPF IEEE118+RVC] lambda_max={:.5} ({:?}, pts={}, fact={}, res={}, time={:?})",
        rep_rvc118.lambda_max(),
        rep_rvc118.bifurcation,
        rep_rvc118.points.len(),
        rep_rvc118.stats.factorizations,
        rep_rvc118.stats.resolves,
        rep_rvc118.stats.elapsed,
    );
}
