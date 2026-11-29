//! 70,000-bus Synthetic US Eastern Interconnect (ACTIVSg70k) benchmark loading
//! directly from the self-contained Arrow Parquet archive (`cases/activsg70k_arrow.zip`,
//! 10 MB) with all 565 native PSS/E `IREG`/`RMPCT` remote voltage control groups.
//!
//! Run with 64-bit SuiteSparse KLU + zero-copy wavefront sparse Schur kernel:
//! ```powershell
//! cargo run --release --no-default-features --features "klu,arrow" --example activsg70k_qlim_rvc
//! ```

use std::fs;
use std::path::Path;
use std::time::Instant;

use bevy_archive::binary_archive::WorldArrowSnapshot;
use nalgebra::DVector;
use num_complex::Complex64;
use rustpower::io::archive::aurora_format::ArchiveSnapshotRes;
use rustpower::prelude::ecs::elements::bus::{BusID, VBusPu};
use rustpower::prelude::ecs::powerflow::systems::PowerFlowMat;
use rustpower::prelude::default_app;
use rustpower::qlim::model::RemoteVoltageGroups;
use rustpower::qlim::{BusQStatus, QlimOptions, prepare_qlim};

fn main() {
    let manifest_dir = env!("CARGO_MANIFEST_DIR");
    let arrow_zip_path = Path::new(manifest_dir).join("cases/activsg70k_arrow.zip");

    // 1. Reload entire 70,000-bus ECS world (topology + VBusPu + 565 native RVC groups)
    let t_reload = Instant::now();
    let raw_zip = fs::read(&arrow_zip_path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", arrow_zip_path.display()));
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
        .expect("RemoteVoltageGroups missing from archive")
        .0
        .clone();
    println!(
        "[Reloaded ACTIVSg70k Arrow zip] {:.1} ms | buses={} | archived native RVC groups={}",
        t_reload.elapsed().as_secs_f64() * 1e3,
        v_init_orig.len(),
        all_rvc.len()
    );

    // 2. Initialize base PowerFlowMat and inject permuted PSS/E warm-start voltage
    app.update();
    {
        let mut mat = app.world_mut().resource_mut::<PowerFlowMat>();
        let n = mat.v_bus_init.len();
        mat.v_bus_init = DVector::from_fn(n, |p, _| v_init_orig[mat.from_perm[p]]);
    }

    // 3. Unconstrained 70,000-bus AC power flow
    let opts_un = QlimOptions {
        tol: 1e-8,
        max_iter: 25,
        gamma_scale: 0.05,
        enable_local_qlim: false,
        use_fused_schur: true,
        ..Default::default()
    };
    let opts_full = QlimOptions {
        enable_local_qlim: true,
        allow_pv_release: true,
        enable_adaptive_promotion: true,
        ..opts_un
    };
    let mut prep0 = prepare_qlim(app.world_mut(), &[]).expect("prepare_qlim(0)");
    let tc = Instant::now();
    let _rc = prep0.run(opts_un).expect("unconstrained cold");
    let dtc = tc.elapsed().as_secs_f64() * 1e3;
    let tw = Instant::now();
    let rw = prep0.run(opts_un).expect("unconstrained warm");
    let dtw = tw.elapsed().as_secs_f64() * 1e3;
    println!(
        "[Unconstrained 70k]            conv={} iters={} res={:.2e} | cold={:.1} ms, warm={:.1} ms | timings={:?}",
        rw.converged, rw.iterations, rw.max_residual, dtc, dtw, rw.timings
    );

    // 4. Local bidirectional Q_lim ONLY (all 5,894 PV buses checked) - sweep qlim_activation_tol
    for &act_tol in &[0.5_f64, 1e-2, 1e-4] {
        let opts_t = QlimOptions {
            qlim_activation_tol: act_tol,
            ..opts_full
        };
        let tc = Instant::now();
        let _rc = prep0.run(opts_t).expect("local qlim cold");
        let dtc = tc.elapsed().as_secs_f64() * 1e3;
        let tw = Instant::now();
        let rw = prep0.run(opts_t).expect("local qlim warm");
        let dtw = tw.elapsed().as_secs_f64() * 1e3;
        let qmax = rw.bus_status.iter().filter(|&&s| s == BusQStatus::QMax).count();
        let qmin = rw.bus_status.iter().filter(|&&s| s == BusQStatus::QMin).count();
        println!(
            "[Local Q_lim 70k (act={:.0e})]   conv={} iters={} qmax={} qmin={} prom={} max_k={} fac={} resv={} res={:.2e} | cold={:.1} ms, warm={:.1} ms | timings={:?}",
            act_tol, rw.converged, rw.iterations, qmax, qmin, rw.promoted_buses, rw.max_border_size, rw.factorizations, rw.extra_resolves, rw.max_residual, dtc, dtw, rw.timings
        );
    }

    // 5. FULL Local Q_lim + Native IREG/RMPCT RVC: 50, 200, and ALL 565 groups simultaneously!
    let opts_full = QlimOptions {
        qlim_activation_tol: 1e-2,
        ..opts_full
    };
    for &n_grp in &[50usize, 200, all_rvc.len()] {
        let slice = &all_rvc[..n_grp.min(all_rvc.len())];
        let mut p = prepare_qlim(app.world_mut(), slice).expect("prepare_qlim(rvc)");
        let tc = Instant::now();
        let _rc = p.run(opts_full).expect("rvc+qlim cold");
        let dtc = tc.elapsed().as_secs_f64() * 1e3;
        let tw = Instant::now();
        let rw = p.run(opts_full).expect("rvc+qlim warm");
        let dtw = tw.elapsed().as_secs_f64() * 1e3;
        let qmax = rw.bus_status.iter().filter(|&&s| s == BusQStatus::QMax).count();
        let qmin = rw.bus_status.iter().filter(|&&s| s == BusQStatus::QMin).count();
        println!(
            "[70k + {:3} RVC + Local Q_lim]  conv={} iters={} qmax={} qmin={} prom={} max_k={} fac={} resv={} res={:.2e} | cold={:.1} ms, warm={:.1} ms | timings={:?}",
            slice.len(),
            rw.converged,
            rw.iterations,
            qmax,
            qmin,
            rw.promoted_buses,
            rw.max_border_size,
            rw.factorizations,
            rw.extra_resolves,
            rw.max_residual,
            dtc,
            dtw,
            rw.timings
        );
    }
}
