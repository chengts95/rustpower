//! Unified `(k + 1) x (k + 1)` CPF-QLim / RVC benchmark & spectral SNB vs. LIB study.
//!
//! Exports full PV curves, active-set counts, and exact `sigma_min(J0)` vs. `sigma_min(S)`
//! trajectories to `paper/qlim_rvc/benchmarks/cpf_results.json` for Fig. 5.

use std::fs;
use std::path::PathBuf;

use rustpower::cpf::CpfOptions;
use rustpower::io::pandapower::load_csv_zip;
use rustpower::prelude::{PPNetwork, default_app};
use rustpower::qlim::{
    BifurcationType, CpfQlimOptions, CpfQlimReport, RemoteGroupStatus, RemoteVoltageGroup,
    RemoteVoltageMember, prepare_qlim,
};
use serde::Serialize;

#[derive(Serialize)]
struct CpfStudyExport {
    cases: Vec<CpfCaseRecord>,
}

#[derive(Serialize)]
struct CpfCaseRecord {
    id: String,
    grid: String,
    monitor_bus: usize,
    rvc_target_bus: Option<usize>,
    passed_nose: bool,
    lambda_max: f64,
    nose_lambda: Option<f64>,
    bifurcation: String,
    trigger_buses: Vec<usize>,
    stop_reason: String,
    factorizations: usize,
    resolves: usize,
    elapsed_ms: f64,
    points: Vec<CpfPointRecord>,
}

#[derive(Serialize)]
struct CpfPointRecord {
    lambda: f64,
    v_monitor: f64,
    v_min: f64,
    v_min_bus: usize,
    v_rvc_target: Option<f64>,
    rvc_status: Option<String>,
    clamped_qmax: usize,
    clamped_qmin: usize,
    active_border_k: usize,
    t_lambda: f64,
    sigma_min_j0: Option<f64>,
    sigma_min_s: Option<f64>,
    corr_iters: usize,
}

fn load_app(zip_path: &str) -> bevy_app::App {
    let net = load_csv_zip(zip_path).expect("load zip");
    let mut app = default_app();
    app.world_mut().insert_resource(PPNetwork(net));
    app.update();
    app
}

fn record_report(
    id: &str,
    grid: &str,
    monitor_bus: usize,
    rvc_target_bus: Option<usize>,
    rep: &CpfQlimReport,
) -> CpfCaseRecord {
    let (bif_str, trigger_buses) = match &rep.bifurcation {
        BifurcationType::None => ("none".to_string(), Vec::new()),
        BifurcationType::SaddleNode => ("snb".to_string(), Vec::new()),
        BifurcationType::LimitInduced { trigger_buses } => {
            ("lib".to_string(), trigger_buses.clone())
        }
    };
    let points = rep
        .points
        .iter()
        .map(|p| {
            let (v_min_bus, v_min) = p
                .voltage
                .iter()
                .enumerate()
                .map(|(i, v)| (i, v.norm()))
                .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
                .unwrap_or((0, 0.0));
            let rvc_status = p.rvc_status.first().copied().map(|s| {
                match s {
                    RemoteGroupStatus::Regulating => "regulating",
                    RemoteGroupStatus::AllAtQMax => "all_at_qmax",
                    RemoteGroupStatus::AllAtQMin => "all_at_qmin",
                    RemoteGroupStatus::Conflicting => "conflicting",
                }
                .to_string()
            });
            CpfPointRecord {
                lambda: p.lambda,
                v_monitor: p.voltage[monitor_bus].norm(),
                v_min,
                v_min_bus,
                v_rvc_target: rvc_target_bus.map(|b| p.voltage[b].norm()),
                rvc_status,
                clamped_qmax: p.clamped_qmax,
                clamped_qmin: p.clamped_qmin,
                active_border_k: p.active_border_k,
                t_lambda: p.t_lambda,
                sigma_min_j0: p.sigma_min_j0,
                sigma_min_s: p.sigma_min_s,
                corr_iters: p.corrector_iterations,
            }
        })
        .collect();

    println!(
        "{:<24} | nose={:<5} lmax={:.5} bif={:<4} trig={:?} pts={:3} fact={:4} res={:5} time={:.2}ms",
        id,
        rep.passed_nose(),
        rep.nose.as_ref().map_or(rep.lambda_max(), |n| n.lambda),
        bif_str,
        trigger_buses,
        rep.points.len(),
        rep.stats.factorizations,
        rep.stats.resolves,
        rep.stats.elapsed.as_secs_f64() * 1e3,
    );

    CpfCaseRecord {
        id: id.to_string(),
        grid: grid.to_string(),
        monitor_bus,
        rvc_target_bus,
        passed_nose: rep.passed_nose(),
        lambda_max: rep.lambda_max(),
        nose_lambda: rep.nose.as_ref().map(|n| n.lambda),
        bifurcation: bif_str,
        trigger_buses,
        stop_reason: rep.stop_reason().to_string(),
        factorizations: rep.stats.factorizations,
        resolves: rep.stats.resolves,
        elapsed_ms: rep.stats.elapsed.as_secs_f64() * 1e3,
        points,
    }
}

fn main() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let bench_dir = manifest_dir.join("paper").join("qlim_rvc").join("benchmarks");
    let case118_zip = bench_dir.join("cases").join("case118.zip");
    let case300_zip = bench_dir.join("cases").join("case300.zip");

    let mut records = Vec::new();

    // --- IEEE 118: Unconstrained vs. Local QLim vs. Local QLim + Coordinated RVC ---
    let mut app118 = load_app(case118_zip.to_str().unwrap());
    let mut prep118 = prepare_qlim(app118.world_mut(), &[]).unwrap();

    // Monitor PQ bus 43 (which is also the RVC target bus for direct comparison!)
    let monitor_118 = 43usize;

    let rep_118_un = prep118
        .run_cpf(CpfQlimOptions {
            cpf: CpfOptions {
                tol: 1e-7,
                step0: 0.25,
                step_max: 0.80,
                step_min: 1e-4,
                max_points: 200,
                ..Default::default()
            },
            enable_local_qlim: false,
            trace_lower_branch_points: 18,
            track_spectral: true,
            ..Default::default()
        })
        .unwrap();
    records.push(record_report(
        "case118_unconstrained",
        "case118",
        monitor_118,
        None,
        &rep_118_un,
    ));

    let rep_118_qlim = prep118
        .run_cpf(CpfQlimOptions {
            cpf: CpfOptions {
                tol: 1e-7,
                step0: 0.12,
                step_max: 0.20,
                step_min: 1e-4,
                max_points: 200,
                ..Default::default()
            },
            enable_local_qlim: true,
            trace_lower_branch_points: 45,
            track_spectral: true,
            ..Default::default()
        })
        .unwrap();
    records.push(record_report(
        "case118_qlim",
        "case118",
        monitor_118,
        None,
        &rep_118_qlim,
    ));

    // Coordinated 2-unit RVC (buses 42 & 44 -> bus 43, Vset = 1.00 p.u., 70/30 sharing)
    let rvc_groups = vec![RemoteVoltageGroup {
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
    let mut prep118_rvc = prepare_qlim(app118.world_mut(), &rvc_groups).unwrap();
    let rep_118_rvc = prep118_rvc
        .run_cpf(CpfQlimOptions {
            cpf: CpfOptions {
                tol: 1e-7,
                step0: 0.12,
                step_max: 0.20,
                step_min: 1e-4,
                max_points: 200,
                ..Default::default()
            },
            enable_local_qlim: true,
            trace_lower_branch_points: 45,
            track_spectral: true,
            ..Default::default()
        })
        .unwrap();
    records.push(record_report(
        "case118_qlim_rvc",
        "case118",
        monitor_118,
        Some(43),
        &rep_118_rvc,
    ));

    // --- IEEE 300: Real-world LIB below lambda = 1.0 (start from base_lambda = 0.5) ---
    let mut app300 = load_app(case300_zip.to_str().unwrap());
    let mut prep300 = prepare_qlim(app300.world_mut(), &[]).unwrap();

    // Find lowest-voltage bus near base for clear PV curve monitoring.
    let rep_300_un = prep300
        .run_cpf(CpfQlimOptions {
            cpf: CpfOptions {
                tol: 1e-6,
                step0: 0.25,
                step_max: 0.80,
                step_min: 1e-4,
                max_points: 200,
                ..Default::default()
            },
            enable_local_qlim: false,
            base_lambda: 0.5,
            trace_lower_branch_points: 12,
            track_spectral: true,
            ..Default::default()
        })
        .unwrap();
    let rep_300_qlim = prep300
        .run_cpf(CpfQlimOptions {
            cpf: CpfOptions {
                tol: 1e-6,
                step0: 0.08,
                step_max: 0.15,
                step_min: 1e-4,
                max_points: 250,
                ..Default::default()
            },
            enable_local_qlim: true,
            base_lambda: 0.5,
            trace_lower_branch_points: 15,
            track_spectral: true,
            ..Default::default()
        })
        .unwrap();

    // Pick the weakest bus at the IEEE 300 Q-limited nose for clean PV visualization.
    let nose300_v = rep_300_qlim
        .nose
        .as_ref()
        .map(|n| &n.voltage)
        .unwrap_or(&rep_300_qlim.points.last().unwrap().voltage);
    let monitor_300 = nose300_v
        .iter()
        .enumerate()
        .min_by(|a, b| a.1.norm().partial_cmp(&b.1.norm()).unwrap())
        .map(|(i, _)| i)
        .unwrap_or(0);
    println!("IEEE 300 weakest bus at Q-limited nose: bus {monitor_300}");

    records.push(record_report(
        "case300_unconstrained",
        "case300",
        monitor_300,
        None,
        &rep_300_un,
    ));
    records.push(record_report(
        "case300_qlim",
        "case300",
        monitor_300,
        None,
        &rep_300_qlim,
    ));

    let out_path = bench_dir.join("cpf_results.json");
    let json = serde_json::to_string_pretty(&CpfStudyExport { cases: records }).unwrap();
    fs::write(&out_path, json).unwrap();
    println!("Saved CPF study results to: {}", out_path.display());
}
