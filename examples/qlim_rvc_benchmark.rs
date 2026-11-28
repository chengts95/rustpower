//! Head-to-head benchmark & validation of RustPower (legacy QLimPlugin vs. bordered Schur
//! QlimControlPlugin) against pandapower & lightsim2grid baselines exported to
//! `paper/qlim_rvc/benchmarks/python_baselines.json`.

use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use rustpower::io::pandapower::load_csv_zip;
use rustpower::prelude::ecs::powerflow::qlim::QLimPlugin;
use rustpower::prelude::{PPNetwork, PowerFlowResult, default_app};
use rustpower::qlim::{
    BusQStatus, QlimOptions, RemoteVoltageGroup, RemoteVoltageMember, prepare_qlim,
};
use serde::{Deserialize, Serialize};

#[derive(Deserialize)]
struct PythonBaselines {
    qlim_cases: Vec<PyQlimCase>,
    rvc_scenarios: Vec<PyRvcScenario>,
}

#[derive(Deserialize)]
struct PyQlimCase {
    name: String,
    zip_path: String,
    sn_mva: f64,
    n_bus: usize,
    unconstrained_vm_pu: Vec<f64>,
    pandapower_scipy: PyBackendResult,
    pandapower_ls2g: PyBackendResult,
}

#[derive(Deserialize)]
struct PyBackendResult {
    median_ms: Option<f64>,
    vm_pu: Option<Vec<f64>>,
}

#[derive(Deserialize)]
struct PyRvcScenario {
    id: String,
    desc: String,
    groups: Vec<PyRvcGroup>,
    #[serde(rename = "pp_scipy_tol1e-06")]
    pp_scipy: PyRvcBackendResult,
    #[serde(rename = "pp_ls2g_tol1e-06")]
    pp_ls2g: PyRvcBackendResult,
}

#[derive(Deserialize)]
struct PyRvcGroup {
    target_bus: usize,
    v_set: f64,
    members: Vec<PyRvcMember>,
}

#[derive(Deserialize)]
struct PyRvcMember {
    bus: usize,
    alpha: f64,
    q_min: f64,
    q_max: f64,
}

#[derive(Deserialize)]
struct PyRvcBackendResult {
    converged: bool,
    median_ms: Option<f64>,
    v_targets: Vec<f64>,
    q_members: Vec<Vec<f64>>,
    vm_pu: Option<Vec<f64>>,
}

#[derive(Serialize)]
struct RustQlimCaseOut {
    name: String,
    n_bus: usize,
    unconstrained_converged: bool,
    unconstrained_max_dv_vs_pp: Option<f64>,
    legacy_converged: bool,
    legacy_median_ms: Option<f64>,
    legacy_max_dv_vs_pp: Option<f64>,
    schur_bidi_converged: bool,
    schur_bidi_median_ms: Option<f64>,
    schur_bidi_cold_ms: Option<f64>,
    schur_bidi_iters: usize,
    schur_bidi_fact: usize,
    schur_bidi_res: usize,
    schur_bidi_clamped_qmax: usize,
    schur_bidi_clamped_qmin: usize,
    schur_bidi_max_k: usize,
    schur_bidi_max_dv_vs_pp: Option<f64>,
    schur_bidi_max_dv_vs_legacy: Option<f64>,
    schur_bidi_residual: f64,
    schur_bidi_error: Option<String>,
    schur_oneway_converged: bool,
    schur_oneway_max_dv_vs_pp: Option<f64>,
    schur_bidi_promoted: usize,
    schur_no_promote_median_ms: Option<f64>,
    schur_promote_vs_nopromote_max_dv: Option<f64>,
    schur_dense_mrhs_median_ms: Option<f64>,
    schur_fused_vs_dense_max_dv: Option<f64>,
    timings_ms: [f64; 5], // assemble, factor, resolve, schur, promote
}

#[derive(Serialize)]
struct RustRvcScenarioOut {
    id: String,
    desc: String,
    converged: bool,
    median_ms: f64,
    cold_ms: f64,
    iters: usize,
    residual: f64,
    v_targets: Vec<f64>,
    q_members: Vec<Vec<f64>>,
    max_dv_vs_pp: Option<f64>,
    max_dq_vs_pp: Option<f64>,
    error: Option<String>,
}

#[derive(Serialize)]
struct RustResults {
    qlim_cases: Vec<RustQlimCaseOut>,
    rvc_scenarios: Vec<RustRvcScenarioOut>,
}

fn median(vals: &mut [f64]) -> f64 {
    vals.sort_by(|a, b| a.total_cmp(b));
    let n = vals.len();
    if n % 2 == 1 {
        vals[n / 2]
    } else {
        0.5 * (vals[n / 2 - 1] + vals[n / 2])
    }
}

fn max_abs_diff_vm(v: &[num_complex::Complex64], vref: &[f64]) -> f64 {
    v.iter()
        .zip(vref.iter())
        .map(|(c, &r)| (c.norm() - r).abs())
        .fold(0.0_f64, f64::max)
}

fn main() {
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let bench_dir = manifest.join("paper").join("qlim_rvc").join("benchmarks");
    let py_json = bench_dir.join("python_baselines.json");
    let raw = fs::read_to_string(&py_json)
        .unwrap_or_else(|e| panic!("Failed to read {}: {e}", py_json.display()));
    let baselines: PythonBaselines = serde_json::from_str(&raw).expect("Invalid baselines JSON");

    println!("=== SUITE 1: LOCAL Q_LIM BENCHMARK (RustPower KLU vs. pandapower / lightsim2grid) ===");
    let mut qlim_outs = Vec::new();

    for case in &baselines.qlim_cases {
        let mut net = match load_csv_zip(&case.zip_path) {
            Ok(n) => n,
            Err(e) => {
                println!("[SKIP] {}: load_csv_zip failed: {e}", case.name);
                continue;
            }
        };
        net.sn_mva = case.sn_mva;

        // 1. Unconstrained base power flow parity check
        let mut app_un = default_app();
        app_un.world_mut().insert_resource(PPNetwork(net.clone()));
        app_un.update();
        let res_un = app_un.world().resource::<PowerFlowResult>().clone();
        let dv_un = if res_un.converged && res_un.v.len() == case.unconstrained_vm_pu.len() {
            Some(max_abs_diff_vm(res_un.v.as_slice(), &case.unconstrained_vm_pu))
        } else {
            None
        };

        // 2. Legacy QLimPlugin (outer loop PV->PQ rebuild)
        let n_runs = if case.n_bus < 2000 { 5 } else { 3 };
        let mut legacy_times = Vec::new();
        let mut legacy_res_opt: Option<PowerFlowResult> = None;
        for r in 0..=n_runs {
            let mut app_leg = default_app();
            app_leg.add_plugins(QLimPlugin);
            app_leg.world_mut().insert_resource(PPNetwork(net.clone()));
            let t0 = Instant::now();
            app_leg.update();
            let dt = t0.elapsed().as_secs_f64() * 1e3;
            let res_leg = app_leg.world().resource::<PowerFlowResult>().clone();
            if r == 0 {
                legacy_res_opt = Some(res_leg.clone());
            }
            if !res_leg.converged {
                break;
            }
            if r > 0 {
                legacy_times.push(dt);
            }
        }
        let legacy_res = legacy_res_opt.unwrap();
        let legacy_med = if legacy_times.is_empty() {
            None
        } else {
            Some(median(&mut legacy_times))
        };
        let legacy_dv_pp = match (&case.pandapower_scipy.vm_pu, legacy_res.converged) {
            (Some(vref), true) if vref.len() == legacy_res.v.len() => {
                Some(max_abs_diff_vm(legacy_res.v.as_slice(), vref))
            }
            _ => None,
        };

        // 3. New Bordered Schur SubApp (bidirectional Box-MCP: Warm + Cold)
        let mut prepared = prepare_qlim(app_un.world_mut(), &[]).expect("prepare_qlim failed");
        let opts_bidi = QlimOptions {
            tol: 1e-8,
            max_iter: 60,
            allow_pv_release: true,
            use_multi_rhs: true,
            ..Default::default()
        };
        let n_schur_runs = if case.n_bus < 2000 { 10 } else { 5 };
        let mut schur_times = Vec::new();
        let mut last_rep = None;
        for r in 0..=n_schur_runs {
            let t0 = Instant::now();
            let rep = prepared.run(opts_bidi).expect("run failed");
            let dt = t0.elapsed().as_secs_f64() * 1e3;
            if r > 0 && rep.converged {
                schur_times.push(dt);
            }
            last_rep = Some(rep);
        }
        let rep = last_rep.unwrap();
        let schur_med = if schur_times.is_empty() {
            None
        } else {
            Some(median(&mut schur_times))
        };
        // Cold timing (symmetric with ls2g grid.tell_solver_need_reset() before every solve)
        let mut schur_cold_times = Vec::new();
        if rep.converged {
            for _ in 0..n_schur_runs {
                prepared.reset();
                let t0 = Instant::now();
                let rep_c = prepared.run(opts_bidi).expect("cold run failed");
                let dt = t0.elapsed().as_secs_f64() * 1e3;
                if rep_c.converged {
                    schur_cold_times.push(dt);
                }
            }
        }
        let schur_cold_med = if schur_cold_times.is_empty() {
            None
        } else {
            Some(median(&mut schur_cold_times))
        };
        let n_qmax = rep
            .bus_status
            .iter()
            .filter(|&&s| s == BusQStatus::QMax)
            .count();
        let n_qmin = rep
            .bus_status
            .iter()
            .filter(|&&s| s == BusQStatus::QMin)
            .count();
        let schur_dv_pp = match (&case.pandapower_scipy.vm_pu, rep.converged) {
            (Some(vref), true) if vref.len() == rep.voltage.len() => {
                Some(max_abs_diff_vm(rep.voltage.as_slice(), vref))
            }
            _ => None,
        };
        let schur_dv_leg = if rep.converged && legacy_res.converged {
            Some(
                rep.voltage
                    .iter()
                    .zip(legacy_res.v.iter())
                    .map(|(a, b)| (a.norm() - b.norm()).abs())
                    .fold(0.0_f64, f64::max),
            )
        } else {
            None
        };

        // Also check one-way clamping (`allow_pv_release: false`) for comparison
        let rep_oneway = prepared
            .run(QlimOptions {
                tol: 1e-8,
                max_iter: 60,
                allow_pv_release: false,
                use_multi_rhs: true,
                ..Default::default()
            })
            .expect("one-way run failed");
        let oneway_dv_pp = match (&case.pandapower_scipy.vm_pu, rep_oneway.converged) {
            (Some(vref), true) if vref.len() == rep_oneway.voltage.len() => {
                Some(max_abs_diff_vm(rep_oneway.voltage.as_slice(), vref))
            }
            _ => None,
        };

        // Also benchmark dense cache-blocked multi-RHS Schur (`use_fused_schur: false`, `prom=0`)
        // to quantify the exact ablation speedup and bit-level parity of Dual-Sparse Fused Schur!
        let mut dense_mrhs_med = None;
        let mut fused_vs_dense_diff = None;
        if case.n_bus >= 200 && rep.converged {
            let opts_dense_mrhs = QlimOptions {
                use_fused_schur: false,
                enable_adaptive_promotion: false,
                ..opts_bidi
            };
            let mut dm_times = Vec::new();
            let mut last_dm = None;
            let n_dm = if case.n_bus < 2000 { 5 } else { 3 };
            for r in 0..=n_dm {
                let t0 = Instant::now();
                let r_dm = prepared.run(opts_dense_mrhs).expect("dense_mrhs run failed");
                let dt = t0.elapsed().as_secs_f64() * 1e3;
                if r > 0 && r_dm.converged {
                    dm_times.push(dt);
                }
                last_dm = Some(r_dm);
            }
            if !dm_times.is_empty() {
                dense_mrhs_med = Some(median(&mut dm_times));
            }
            if let Some(r_dm) = last_dm {
                if r_dm.converged {
                    fused_vs_dense_diff = Some(
                        rep.voltage
                            .iter()
                            .zip(r_dm.voltage.iter())
                            .map(|(a, b)| (a.norm() - b.norm()).abs())
                            .fold(0.0_f64, f64::max),
                    );
                }
            }
        }

        let tm = [
            rep.timings.assemble.as_secs_f64() * 1e3,
            rep.timings.factor.as_secs_f64() * 1e3,
            rep.timings.resolve.as_secs_f64() * 1e3,
            rep.timings.schur.as_secs_f64() * 1e3,
            rep.timings.promote.as_secs_f64() * 1e3,
        ];

        println!(
            "{:17} | un_dV={:<9} | leg={:<8} (ok={:<5}) | schur={:<8}/{:<8} (ok={:<5}, it={:2}, prom={:3}, kmax={:3}, res_cnt={:3}, Q+={:3}/Q-={:2}, dV_pp={:<9}, res={:.2e}) | pp={:<7} ls2g={:<7}",
            case.name,
            dv_un.map(|x| format!("{x:.2e}")).unwrap_or("-".into()),
            legacy_med.map(|x| format!("{x:.2}ms")).unwrap_or("FAIL".into()),
            legacy_res.converged,
            schur_med.map(|x| format!("{x:.2}ms")).unwrap_or("FAIL".into()),
            schur_cold_med.map(|x| format!("{x:.2}ms")).unwrap_or("FAIL".into()),
            rep.converged,
            rep.iterations,
            rep.promoted_buses,
            rep.max_border_size,
            rep.extra_resolves,
            n_qmax,
            n_qmin,
            schur_dv_pp.map(|x| format!("{x:.2e}")).unwrap_or("-".into()),
            rep.max_residual,
            case.pandapower_scipy
                .median_ms
                .map(|x| format!("{x:.1}ms"))
                .unwrap_or("FAIL".into()),
            case.pandapower_ls2g
                .median_ms
                .map(|x| format!("{x:.1}ms"))
                .unwrap_or("FAIL".into()),
        );
        if let Some(dm) = dense_mrhs_med {
            println!(
                "   -> fused vs dense-mRHS ablation: fused={:.2}ms vs dense={:.2}ms ({:.2}x) | phases=[asm {:.2}, fac {:.2}, res {:.2}, sch {:.2}] ms | max|dV|={:?}",
                schur_med.unwrap_or(0.0), dm, dm / schur_med.unwrap_or(1.0), tm[0], tm[1], tm[2], tm[3], fused_vs_dense_diff
            );
        }
        if !rep.converged {
            println!("   -> schur_bidi error: {:?}", rep.error);
        }

        qlim_outs.push(RustQlimCaseOut {
            name: case.name.clone(),
            n_bus: case.n_bus,
            unconstrained_converged: res_un.converged,
            unconstrained_max_dv_vs_pp: dv_un,
            legacy_converged: legacy_res.converged,
            legacy_median_ms: legacy_med,
            legacy_max_dv_vs_pp: legacy_dv_pp,
            schur_bidi_converged: rep.converged,
            schur_bidi_median_ms: schur_med,
            schur_bidi_cold_ms: schur_cold_med,
            schur_bidi_iters: rep.iterations,
            schur_bidi_fact: rep.factorizations,
            schur_bidi_res: rep.extra_resolves,
            schur_bidi_clamped_qmax: n_qmax,
            schur_bidi_clamped_qmin: n_qmin,
            schur_bidi_max_k: rep.max_border_size,
            schur_bidi_max_dv_vs_pp: schur_dv_pp,
            schur_bidi_max_dv_vs_legacy: schur_dv_leg,
            schur_bidi_residual: rep.max_residual,
            schur_bidi_error: rep.error.clone(),
            schur_oneway_converged: rep_oneway.converged,
            schur_oneway_max_dv_vs_pp: oneway_dv_pp,
            schur_bidi_promoted: rep.promoted_buses,
            schur_no_promote_median_ms: dense_mrhs_med,
            schur_promote_vs_nopromote_max_dv: fused_vs_dense_diff,
            schur_dense_mrhs_median_ms: dense_mrhs_med,
            schur_fused_vs_dense_max_dv: fused_vs_dense_diff,
            timings_ms: tm,
        });
    }

    println!("\n=== SUITE 2: COORDINATED RVC (RustPower Box-MCP Schur vs. pandapower BinarySearchControl) ===");
    let ieee118_zip = bench_dir.join("cases").join("case118.zip");
    let net118 = load_csv_zip(ieee118_zip.to_str().unwrap()).expect("load case118.zip");
    let mut app118 = default_app();
    app118.world_mut().insert_resource(PPNetwork(net118));
    app118.update();

    let mut rvc_outs = Vec::new();
    for sc in &baselines.rvc_scenarios {
        let sbase = 100.0;
        let groups: Vec<RemoteVoltageGroup> = sc
            .groups
            .iter()
            .map(|g| RemoteVoltageGroup {
                target_bus_index: g.target_bus,
                v_set_pu: g.v_set,
                members: g
                    .members
                    .iter()
                    .map(|m| RemoteVoltageMember {
                        bus_index: m.bus,
                        alpha: m.alpha,
                        q0_pu: Some(0.0), // match pandapower sgen initial q_mvar = 0.0
                        q_min_pu: m.q_min / sbase,
                        q_max_pu: m.q_max / sbase,
                    })
                    .collect(),
            })
            .collect();

        let mut prepared = prepare_qlim(app118.world_mut(), &groups).expect("prepare_qlim rvc");
        let opts = QlimOptions {
            tol: 1e-10,
            max_iter: 60,
            allow_pv_release: true,
            use_multi_rhs: true,
            ..Default::default()
        };
        let mut times = Vec::new();
        let mut last_rep = None;
        for r in 0..=20 {
            let t0 = Instant::now();
            let rep = prepared.run(opts).expect("rvc run");
            let dt = t0.elapsed().as_secs_f64() * 1e3;
            if r > 0 {
                times.push(dt);
            }
            last_rep = Some(rep);
        }
        let rep = last_rep.unwrap();
        let med_ms = median(&mut times);
        let mut cold_times = Vec::new();
        for _ in 0..20 {
            prepared.reset();
            let t0 = Instant::now();
            let _ = prepared.run(opts).expect("rvc cold run");
            cold_times.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        let cold_ms = median(&mut cold_times);
        let v_targets: Vec<f64> = sc
            .groups
            .iter()
            .map(|g| rep.voltage[g.target_bus].norm())
            .collect();
        let q_members: Vec<Vec<f64>> = rep
            .remote_groups
            .iter()
            .map(|rg| rg.member_q_pu.iter().map(|&(_, q)| q * sbase).collect())
            .collect();

        let max_dv_pp = sc
            .pp_scipy
            .vm_pu
            .as_ref()
            .map(|vref| max_abs_diff_vm(rep.voltage.as_slice(), vref));
        let max_dq_pp = if sc.pp_scipy.converged && sc.pp_scipy.q_members.len() == q_members.len() {
            let mut m = 0.0_f64;
            for (rg, pg) in q_members.iter().zip(sc.pp_scipy.q_members.iter()) {
                for (&rq, &pq) in rg.iter().zip(pg.iter()) {
                    m = m.max((rq - pq).abs());
                }
            }
            Some(m)
        } else {
            None
        };

        let pp_ms_str = sc
            .pp_scipy
            .median_ms
            .map(|x| format!("{x:.1}ms ({}x)", (x / med_ms).round()))
            .unwrap_or("ERR".into());
        let ls2g_ms_str = sc
            .pp_ls2g
            .median_ms
            .map(|x| format!("{x:.1}ms ({}x)", (x / med_ms).round()))
            .unwrap_or("ERR".into());

        println!(
            "{:24} | rust={:.3}/{:.3}ms (it={}, res={:.1e}) | pp_scipy={} | pp_ls2g={} | max|dV|={:<8} max|dQ|={:<8} Mvar",
            sc.id,
            med_ms,
            cold_ms,
            rep.iterations,
            rep.max_residual,
            pp_ms_str,
            ls2g_ms_str,
            max_dv_pp.map(|x| format!("{x:.2e}")).unwrap_or("-".into()),
            max_dq_pp.map(|x| format!("{x:.2e}")).unwrap_or("-".into()),
        );
        println!(
            "   V_rust={:?} vs V_pp={:?} | Q_rust={:?} vs Q_pp={:?}",
            v_targets, sc.pp_scipy.v_targets, q_members, sc.pp_scipy.q_members
        );

        rvc_outs.push(RustRvcScenarioOut {
            id: sc.id.clone(),
            desc: sc.desc.clone(),
            converged: rep.converged,
            median_ms: med_ms,
            cold_ms,
            iters: rep.iterations,
            residual: rep.max_residual,
            v_targets,
            q_members,
            max_dv_vs_pp: max_dv_pp,
            max_dq_vs_pp: max_dq_pp,
            error: rep.error.clone(),
        });
    }

    let out_json = bench_dir.join("rust_results.json");
    let out_str = serde_json::to_string_pretty(&RustResults {
        qlim_cases: qlim_outs,
        rvc_scenarios: rvc_outs,
    })
    .unwrap();
    fs::write(&out_json, out_str).unwrap();
    println!("\nSaved Rust results to: {}", out_json.display());
}
