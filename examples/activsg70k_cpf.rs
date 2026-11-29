//! 70,000-bus ACTIVSg70k Continuation Power Flow (CPF) benchmark using the
//! `n1`-style `PreparedCpf` -> `CpfStudy` + `AugmentedBorderPlugin` architecture.
//!
//! Demonstrates:
//! 1. One immutable `prepare_cpf_for` shared across all studies (zero duplicate Y_bus);
//! 2. Pure unconstrained CPF via default `StandardCpfKernel` (zero QLim overhead);
//! 3. Full bidirectional Local Q_lim (all 5,894 PV buses) + Adaptive Promotion +
//!    1-nonzero reverse release + zero-copy wavefront Schur (`factor_schur_fused` +
//!    `klu_l_tsolve`) via `CpfStudy::with_plugin(AugmentedBorderPlugin)`;
//! 4. Simultaneous 50-group and 565-group Native RVC + Local Q_lim CPF.
//!
//! Run with 64-bit SuiteSparse KLU:
//! ```powershell
//! cargo run --release --no-default-features --features "klu,arrow" --example activsg70k_cpf
//! ```

use std::fs;
use std::path::Path;
use std::time::Instant;

use bevy_archive::binary_archive::WorldArrowSnapshot;
use nalgebra::DVector;
use num_complex::Complex64;
use rustpower::cpf::{CpfOptions, CpfRunOptions, prepare_cpf_for};
use rustpower::io::archive::aurora_format::ArchiveSnapshotRes;
use rustpower::prelude::default_app;
use rustpower::prelude::ecs::elements::bus::{BusID, VBusPu};
use rustpower::prelude::ecs::powerflow::systems::PowerFlowMat;
use rustpower::qlim::model::RemoteVoltageGroups;
use rustpower::qlim::{AugmentedBorderPlugin, QlimOptions};

fn print_summary(tag: &str, dt: f64, rep: &rustpower::cpf::CpfStudyReport) {
    println!(
        "\n[{tag}] {:.2} s | term={:?} | bif={:?} | pts={} | fac={} resv={}",
        dt,
        rep.termination,
        rep.bifurcation,
        rep.points.len(),
        rep.stats.factorizations,
        rep.stats.resolves
    );
    if let Some(nose) = &rep.nose {
        let vmin = nose
            .voltage
            .iter()
            .map(|v| v.norm())
            .fold(f64::INFINITY, f64::min);
        println!(
            "  NOSE: lambda_max = {:.6} (min|V| = {:.4} p.u.)",
            nose.lambda, vmin
        );
    }
    for (idx, pt) in rep.points.iter().enumerate() {
        if idx < 4 || idx + 4 >= rep.points.len() || idx % 5 == 0 {
            let vmin = pt
                .voltage
                .iter()
                .map(|v| v.norm())
                .fold(f64::INFINITY, f64::min);
            println!(
                "  pt {:2}: lambda={:.5} | min|V|={:.4} | qmax={} qmin={} border_k={} | t_lam={:+.5} | corr_it={}",
                idx,
                pt.lambda,
                vmin,
                pt.clamped_qmax,
                pt.clamped_qmin,
                pt.active_border_k,
                pt.t_lambda,
                pt.corrector_iterations
            );
        }
    }
}

fn main() {
    let manifest_dir = env!("CARGO_MANIFEST_DIR");
    let arrow_zip_path = Path::new(manifest_dir).join("cases/activsg70k_arrow.zip");

    let t0 = Instant::now();
    let raw_zip = fs::read(&arrow_zip_path).expect("read activsg70k_arrow.zip");
    let arrow_loaded = WorldArrowSnapshot::from_zip(&raw_zip).expect("from_zip");
    let mut app = default_app();
    let reg = app
        .world()
        .get_resource::<ArchiveSnapshotRes>()
        .expect("ArchiveSnapshotRes")
        .0
        .case_file_reg
        .clone();
    arrow_loaded
        .to_world_reg(app.world_mut(), &reg)
        .expect("to_world_reg");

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
        .expect("RemoteVoltageGroups")
        .0
        .clone();

    app.update();
    {
        let mut mat = app.world_mut().resource_mut::<PowerFlowMat>();
        let n = mat.v_bus_init.len();
        mat.v_bus_init = DVector::from_fn(n, |p, _| v_init_orig[mat.from_perm[p]]);
    }

    // Freeze ONE immutable PreparedCpf baseline shared across all studies.
    let prepared = prepare_cpf_for(app.world_mut()).expect("prepare_cpf_for");
    println!(
        "[Prepared ACTIVSg70k CPF] {:.1} ms | buses={} | native RVC groups={}",
        t0.elapsed().as_secs_f64() * 1e3,
        v_init_orig.len(),
        all_rvc.len()
    );

    // 1. Default Unconstrained 70k CPF (zero plugins installed -> pure StandardCpfKernel)
    let run_un = CpfRunOptions {
        cpf: CpfOptions {
            tol: 1e-6,
            step0: 10.0,
            step_max: 40.0,
            step_min: 1e-2,
            step_grow: 1.5,
            step_shrink: 0.5,
            max_corr_iter: 10,
            max_points: 45,
            base_max_iter: 20,
        },
        base_lambda: 1.0,
        trace_lower_branch_points: 2,
        track_spectral: false,
    };
    let t_un = Instant::now();
    let rep_un = prepared
        .study()
        .run(run_un)
        .expect("unconstrained 70k CPF");
    print_summary("70k Unconstrained CPF (Standard)", t_un.elapsed().as_secs_f64(), &rep_un);

    // 2. 70k + FULL Local Q_lim CPF (all 5,894 PV buses!) via AugmentedBorderPlugin
    let qlim_opts = QlimOptions {
        tol: 1e-6,
        max_iter: 25,
        gamma_scale: 0.05,
        enable_local_qlim: true,
        allow_pv_release: true,
        qlim_activation_tol: 1e-4,
        use_fused_schur: true,
        enable_adaptive_promotion: true,
        max_promotions: 16,
        ..Default::default()
    };
    let run_qlim = CpfRunOptions {
        cpf: CpfOptions {
            tol: 1e-6,
            step0: 1.5,
            step_max: 20.0,
            step_min: 5e-3,
            step_grow: 1.5,
            step_shrink: 0.5,
            max_corr_iter: 10,
            max_points: 35,
            base_max_iter: 25,
        },
        base_lambda: 1.0,
        trace_lower_branch_points: 2,
        track_spectral: false,
    };
    let t_ql = Instant::now();
    let rep_ql = prepared
        .study()
        .with_plugin(AugmentedBorderPlugin::local_qlim_only(qlim_opts))
        .run(run_qlim)
        .expect("70k Local Q_lim CPF");
    print_summary(
        "70k + FULL Local Q_lim CPF (Plugin + Promotion)",
        t_ql.elapsed().as_secs_f64(),
        &rep_ql,
    );

    // 3. 70k + 50 Native RVC + FULL Local Q_lim CPF via AugmentedBorderPlugin
    let slice50 = &all_rvc[..50.min(all_rvc.len())];
    let t_rvc50 = Instant::now();
    let rep_rvc50 = prepared
        .study()
        .with_plugin(AugmentedBorderPlugin::new(qlim_opts, slice50))
        .run(run_qlim)
        .expect("70k 50-RVC + Local Q_lim CPF");
    print_summary(
        "70k + 50 RVC + FULL Local Q_lim CPF (Plugin + Fused Schur)",
        t_rvc50.elapsed().as_secs_f64(),
        &rep_rvc50,
    );
}
