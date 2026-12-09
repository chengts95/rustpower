//! Stage D Benchmark: Pure-ECS 5-Segment Constraint SubWorld Scaling (IEEE 39 -> ACTIVSg 70k)
//!
//! Experiment 1 (Unconstrained AC Power Flow Study):
//!   - `Schur-Static`        : all buses `StaticNode` (`n_dyn = 0, npv = n_gen, k = 0`)
//!   - `NativeGlobal-Static` : all buses `StaticNode` (`n_dyn = 0, npv = n_gen, k = 0`)
//!   - `NativeGlobal-AllDyn` : all Gen/Slack `DynamicNode` (`npv = 0, n_dyn = n_gen + n_slack`)
//!
//! Experiment 2 (Constrained Q_lim Active-Set Scaling & Crossover):
//!   - `OnDemand-Schur`      : static J_0 + on-demand Wavefront Schur (`k_max = active violations`)
//!   - `NativeGlobal-AllDyn` : Native 5-Segment CSC direct-fill (`npv = 0, sym = 1, BorderTable = 0`)
//!   - `NativeGlobal-Mixed`  : only bounded Q_lim buses `DynamicNode`, unbounded gens `StaticNode`

use std::fs;
use std::path::Path;

use bevy_archive::binary_archive::WorldArrowSnapshot;
use nalgebra::DVector;
use num_complex::Complex64;

use rustpower::{
    io::{archive::aurora_format::ArchiveSnapshotRes, pandapower::load_csv_zip},
    kron_ecs::*,
    prelude::{
        PPNetwork, default_app,
        ecs::elements::{VBusPu, bus::BusID},
        solver::DefaultSolver,
    },
    testcases::case_ieee39::IEEE_39,
};

fn max_v_diff(a: &DVector<Complex64>, b: &DVector<Complex64>) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).norm())
        .fold(0.0_f64, f64::max)
}

fn load_ieee39() -> bevy_app::App {
    let net: rustpower::io::pandapower::Network =
        serde_json::from_str(IEEE_39).expect("parse IEEE 39");
    let mut app = default_app();
    app.world_mut().insert_resource(PPNetwork(net));
    app.update();
    app
}

fn load_zip_case(rel: &str) -> Option<bevy_app::App> {
    if !Path::new(rel).exists() {
        return None;
    }
    let net = load_csv_zip(rel).unwrap_or_else(|e| panic!("load {rel}: {e}"));
    let mut app = default_app();
    app.world_mut().insert_resource(PPNetwork(net));
    app.update();
    Some(app)
}

fn load_70k_case(rel: &str) -> Option<(bevy_app::App, Vec<Complex64>)> {
    if !Path::new(rel).exists() {
        return None;
    }
    let raw = fs::read(rel).expect("read 70k arrow zip");
    let snapshot = WorldArrowSnapshot::from_zip(&raw).expect("parse 70k arrow snapshot");
    let mut app = default_app();
    let registry = app
        .world()
        .get_resource::<ArchiveSnapshotRes>()
        .unwrap()
        .0
        .case_file_reg
        .clone();
    snapshot
        .to_world_reg(app.world_mut(), &registry)
        .expect("restore 70k snapshot");
    let mut v_pairs: Vec<(usize, Complex64)> = {
        let mut q = app.world_mut().query::<(&BusID, &VBusPu)>();
        q.iter(app.world())
            .map(|(id, v)| (id.0 as usize, v.0))
            .collect()
    };
    v_pairs.sort_by_key(|&(id, _)| id);
    let v_init: Vec<Complex64> = v_pairs.into_iter().map(|(_, v)| v).collect();
    app.update();
    Some((app, v_init))
}

fn apply_v_init(host: &mut KronHost<DefaultSolver>, v_init: Option<&[Complex64]>) {
    let Some(vi) = v_init else {
        return;
    };
    let n = host.world().resource::<ConstraintTopology>().n_bus;
    for (b, &v) in vi.iter().enumerate().take(n) {
        host.bus_nodal_base_mut(b).v_init = v;
        if let Some(ent) = host.bus_entity(b) {
            if let Some(mut vm) = host.world_mut().get_mut::<PinVm>(ent) {
                vm.target_vm_pu = v.norm();
            }
            if let Some(mut va) = host.world_mut().get_mut::<PinVa>(ent) {
                va.target_va_rad = v.arg();
            }
        }
    }
}

struct BenchStats {
    converged: bool,
    iters: usize,
    k_max: usize,
    n_dyn: usize,
    n_mat: usize,
    nnz: usize,
    sym: usize,
    cold_ms: f64,
    warm_ms: f64,
    pre_ms: f64,
    asm_ms: f64,
    fac_ms: f64,
    res_schur_ms: f64,
    v_orig: DVector<Complex64>,
    err: Option<String>,
}

fn run_bench(
    host: &mut KronHost<DefaultSolver>,
    opts: &HostSolveOptions,
    warm_runs: usize,
) -> BenchStats {
    let cold = host.solve(opts);
    if !cold.converged {
        let n_mat = host.grid().global_mat_dim();
        let nnz = host
            .world()
            .resource::<MatrixWorkspace<DefaultSolver>>()
            .row_indices
            .len();
        return BenchStats {
            converged: false,
            iters: cold.iterations,
            k_max: cold.k_max,
            n_dyn: host.grid().n_dyn,
            n_mat,
            nnz,
            sym: cold.symbolic_builds,
            cold_ms: cold.elapsed.as_secs_f64() * 1e3,
            warm_ms: 0.0,
            pre_ms: 0.0,
            asm_ms: 0.0,
            fac_ms: 0.0,
            res_schur_ms: 0.0,
            v_orig: cold.v_orig,
            err: cold.error,
        };
    }

    let mut runs = Vec::with_capacity(warm_runs);
    for _ in 0..warm_runs {
        runs.push(host.solve(opts));
    }
    let med = if runs.is_empty() {
        &cold
    } else {
        runs.sort_by(|a, b| a.elapsed.cmp(&b.elapsed));
        &runs[runs.len() / 2]
    };
    let ws = host.world().resource::<MatrixWorkspace<DefaultSolver>>();
    let n_mat = ws.col_ptrs.len().saturating_sub(1);
    let nnz = ws.row_indices.len();

    BenchStats {
        converged: med.converged,
        iters: med.iterations,
        k_max: med.k_max,
        n_dyn: host.grid().n_dyn,
        n_mat,
        nnz,
        sym: med.symbolic_builds,
        cold_ms: cold.elapsed.as_secs_f64() * 1e3,
        warm_ms: med.elapsed.as_secs_f64() * 1e3,
        pre_ms: med.timings.pre_update.as_secs_f64() * 1e3,
        asm_ms: med.timings.assemble.as_secs_f64() * 1e3,
        fac_ms: med.timings.factor.as_secs_f64() * 1e3,
        res_schur_ms: (med.timings.resolve + med.timings.schur).as_secs_f64() * 1e3,
        v_orig: med.v_orig.clone(),
        err: med.error.clone(),
    }
}

fn bench_case(name: &str, app: &mut bevy_app::App, v_init: Option<&[Complex64]>, warm_runs: usize) {
    let opts = HostSolveOptions {
        tol: 1e-8,
        max_iter: 30,
        ..Default::default()
    };

    // =========================================================================
    // Experiment 1: Unconstrained AC Power Flow Study
    // =========================================================================
    let mut schur_stat = KronHostBuilder::<DefaultSolver>::from_pandapower_world(
        app.world_mut(),
        PandapowerImportOptions {
            import_q_limits: false,
            condense_leaf_generators: true,
        },
    )
    .unwrap()
    .build();
    apply_v_init(&mut schur_stat, v_init);
    schur_stat.mark_all_unbounded_buses_static();

    let mut glob_stat = KronHostBuilder::<DefaultSolver>::from_pandapower_world(
        app.world_mut(),
        PandapowerImportOptions {
            import_q_limits: false,
            condense_leaf_generators: true,
        },
    )
    .unwrap()
    .add_plugin(GlobalAugmentedMatrixPlugin::<DefaultSolver>::default())
    .build();
    apply_v_init(&mut glob_stat, v_init);
    glob_stat.mark_all_unbounded_buses_static();

    let mut glob_all_dyn = KronHostBuilder::<DefaultSolver>::from_pandapower_world(
        app.world_mut(),
        PandapowerImportOptions {
            import_q_limits: false,
            condense_leaf_generators: true,
        },
    )
    .unwrap()
    .add_plugin(GlobalAugmentedMatrixPlugin::<DefaultSolver>::default())
    .build();
    apply_v_init(&mut glob_all_dyn, v_init);

    let s_st = run_bench(&mut schur_stat, &opts, warm_runs);
    let g_st = run_bench(&mut glob_stat, &opts, warm_runs);
    let g_dy = run_bench(&mut glob_all_dyn, &opts, warm_runs);

    let n_bus = schur_stat.grid().n_orig_buses;
    let n_host = schur_stat.grid().n_host;
    let dv_gst = max_v_diff(&s_st.v_orig, &g_st.v_orig);
    let dv_gdy = max_v_diff(&s_st.v_orig, &g_dy.v_orig);
    let dyn_overhead = if s_st.warm_ms > 0.0 {
        g_dy.warm_ms / s_st.warm_ms
    } else {
        0.0
    };

    println!(
        "[EXP1-UNCON] {name:<12} N={n_bus:>5} (host={n_host:>5}) | \
         Schur-Stat: it={:>2} n={:>6} nnz={:>7} warm={:>7.3}ms (asm={:>6.3} fac={:>6.3}) | \
         Glob-Stat: warm={:>7.3}ms (asm={:>6.3} fac={:>6.3}) dV={dv_gst:.1e} | \
         Glob-AllDyn(ndyn={:>4}): it={:>2} n={:>6} nnz={:>7} warm={:>7.3}ms (pre={:>5.2} asm={:>6.3} fac={:>6.3}) sym={} dV={dv_gdy:.1e} ratio={dyn_overhead:.2}x",
        s_st.iters,
        s_st.n_mat,
        s_st.nnz,
        s_st.warm_ms,
        s_st.asm_ms,
        s_st.fac_ms,
        g_st.warm_ms,
        g_st.asm_ms,
        g_st.fac_ms,
        g_dy.n_dyn,
        g_dy.iters,
        g_dy.n_mat,
        g_dy.nnz,
        g_dy.warm_ms,
        g_dy.pre_ms,
        g_dy.asm_ms,
        g_dy.fac_ms,
        g_dy.sym,
    );

    // =========================================================================
    // Experiment 2: Constrained Q_lim Active-Set (On-Demand Schur vs Native Global)
    // =========================================================================
    let mut schur_q = KronHostBuilder::<DefaultSolver>::from_pandapower_world(
        app.world_mut(),
        PandapowerImportOptions {
            import_q_limits: true,
            condense_leaf_generators: true,
        },
    )
    .unwrap()
    .build();
    apply_v_init(&mut schur_q, v_init);

    let mut glob_q_all = KronHostBuilder::<DefaultSolver>::from_pandapower_world(
        app.world_mut(),
        PandapowerImportOptions {
            import_q_limits: true,
            condense_leaf_generators: true,
        },
    )
    .unwrap()
    .add_plugin(GlobalAugmentedMatrixPlugin::<DefaultSolver>::default())
    .build();
    apply_v_init(&mut glob_q_all, v_init);

    let mut glob_q_mix = KronHostBuilder::<DefaultSolver>::from_pandapower_world(
        app.world_mut(),
        PandapowerImportOptions {
            import_q_limits: true,
            condense_leaf_generators: true,
        },
    )
    .unwrap()
    .add_plugin(GlobalAugmentedMatrixPlugin::<DefaultSolver>::default())
    .build();
    apply_v_init(&mut glob_q_mix, v_init);
    glob_q_mix.mark_all_unbounded_buses_static();

    let gqa = run_bench(&mut glob_q_all, &opts, warm_runs);
    println!(
        "  -> [QLIM-GlobAll] {name}: conv={} it={} ndyn={} host={} cold={:.1}ms warm={:.2}ms (pre={:.2} asm={:.2} fac={:.2}) sym={}",
        gqa.converged,
        gqa.iters,
        gqa.n_dyn,
        glob_q_all.grid().n_host,
        gqa.cold_ms,
        gqa.warm_ms,
        gqa.pre_ms,
        gqa.asm_ms,
        gqa.fac_ms,
        gqa.sym
    );
    let gqm = run_bench(&mut glob_q_mix, &opts, warm_runs);
    let sq = run_bench(&mut schur_q, &opts, warm_runs);

    if sq.converged && gqa.converged && gqm.converged {
        let dv_a = max_v_diff(&sq.v_orig, &gqa.v_orig);
        let dv_m = max_v_diff(&sq.v_orig, &gqm.v_orig);
        let ratio_a = if sq.warm_ms > 0.0 {
            gqa.warm_ms / sq.warm_ms
        } else {
            0.0
        };
        let ratio_m = if sq.warm_ms > 0.0 {
            gqm.warm_ms / sq.warm_ms
        } else {
            0.0
        };
        println!(
            "[EXP2-QLIM ] {name:<12} N={n_bus:>5} | \
             Schur: it={:>2} k_act={:>4} warm={:>7.3}ms (asm={:>6.3} fac={:>6.3} r+s={:>6.3}) | \
             Glob-AllDyn(ndyn={:>4}): it={:>2} warm={:>7.3}ms (asm={:>6.3} fac={:>6.3}) sym={} dV={dv_a:.1e} ({ratio_a:.2}x) | \
             Glob-Mix(ndyn={:>4}): it={:>2} warm={:>7.3}ms (asm={:>6.3} fac={:>6.3}) sym={} dV={dv_m:.1e} ({ratio_m:.2}x)",
            sq.iters,
            sq.k_max,
            sq.warm_ms,
            sq.asm_ms,
            sq.fac_ms,
            sq.res_schur_ms,
            gqa.n_dyn,
            gqa.iters,
            gqa.warm_ms,
            gqa.asm_ms,
            gqa.fac_ms,
            gqa.sym,
            gqm.n_dyn,
            gqm.iters,
            gqm.warm_ms,
            gqm.asm_ms,
            gqm.fac_ms,
            gqm.sym,
        );
    } else {
        println!(
            "[EXP2-QLIM ] {name:<12} N={n_bus:>5} | status: Schur={}/{:?} (it={}, k={}), GlobAll={}/{:?} (it={}), GlobMix={}/{:?} (it={})",
            sq.converged,
            sq.err,
            sq.iters,
            sq.k_max,
            gqa.converged,
            gqa.err,
            gqa.iters,
            gqm.converged,
            gqm.err,
            gqm.iters,
        );
    }
    println!();
}

fn main() {
    let only_70k = std::env::args().any(|a| a == "--only-70k");
    println!(
        "=== Stage D: Pure-ECS 5-Segment Constraint SubWorld Scaling Study (KLU Release) ===\n"
    );

    if !only_70k {
        let mut app39 = load_ieee39();
        bench_case("IEEE39", &mut app39, None, 7);

        for (name, path, warm) in [
            ("IEEE118", "paper/qlim_rvc/benchmarks/cases/case118.zip", 7),
            ("IEEE300", "paper/qlim_rvc/benchmarks/cases/case300.zip", 7),
            (
                "PEGASE1354",
                "paper/qlim_rvc/benchmarks/cases/case1354pegase.zip",
                5,
            ),
            (
                "PEGASE2869",
                "paper/qlim_rvc/benchmarks/cases/case2869pegase.zip",
                5,
            ),
            (
                "RTE6515",
                "paper/qlim_rvc/benchmarks/cases/case6515rte.zip",
                5,
            ),
            (
                "PEGASE9241",
                "paper/qlim_rvc/benchmarks/cases/case9241pegase.zip",
                5,
            ),
        ] {
            if let Some(mut app) = load_zip_case(path) {
                bench_case(name, &mut app, None, warm);
            } else {
                println!("Skipping {name}: {path} not found");
            }
        }
    }

    if let Some((mut app70k, v_init)) =
        load_70k_case("paper/qlim_rvc/benchmarks/cases/activsg70k_arrow.zip")
    {
        bench_case("ACTIVSg70k", &mut app70k, Some(&v_init), 3);

        // Direct apples-to-apples comparison against legacy `ExtractedGridBundle` + legacy Global!
        let opts = HostSolveOptions {
            tol: 1e-8,
            max_iter: 30,
            ..Default::default()
        };
        let bundle =
            ExtractedGridBundle::from_world(app70k.world_mut(), Some(&[]), Some(&v_init), true)
                .unwrap();
        let mut legacy_global = bundle
            .into_builder::<DefaultSolver>(QlimControlConfig::default())
            .add_plugin(GlobalAugmentedMatrixPlugin::<DefaultSolver>::default())
            .build();
        let lg = run_bench(&mut legacy_global, &opts, 3);
        println!(
            "[LEGACY-GLB] ACTIVSg70k   host={} | it={:>2} n={:>6} nnz={:>7} cold={:.1}ms warm={:.2}ms (pre={:.2} asm={:.2} fac={:.2}) sym={}",
            legacy_global.grid().n_host,
            lg.iters,
            lg.n_mat,
            lg.nnz,
            lg.cold_ms,
            lg.warm_ms,
            lg.pre_ms,
            lg.asm_ms,
            lg.fac_ms,
            lg.sym,
        );

        // Micro-profile warm `SolverValidate` + `SolverCompile` overhead on 70k ConstraintSubWorld:
        let mut prof = KronHostBuilder::<DefaultSolver>::from_pandapower_world(
            app70k.world_mut(),
            PandapowerImportOptions {
                import_q_limits: true,
                condense_leaf_generators: true,
            },
        )
        .unwrap()
        .add_plugin(GlobalAugmentedMatrixPlugin::<DefaultSolver>::default())
        .build();
        apply_v_init(&mut prof, Some(&v_init));
        let _ = prof.solve(&opts); // cold (validates + compiles once)
        let rep = prof.solve(&opts); // warm (skips validate + compile completely!)
        let other_ms = rep.elapsed.as_secs_f64() * 1e3
            - (rep.timings.pre_update
                + rep.timings.assemble
                + rep.timings.factor
                + rep.timings.post_update)
                .as_secs_f64()
                * 1e3;
        println!(
            "[PROFILE-70k] warm: pre={:.2}ms asm={:.2}ms fac={:.2}ms post={:.2}ms other(scalc+res+vorig)={other_ms:.2}ms total={:.2}ms",
            rep.timings.pre_update.as_secs_f64() * 1e3,
            rep.timings.assemble.as_secs_f64() * 1e3,
            rep.timings.factor.as_secs_f64() * 1e3,
            rep.timings.post_update.as_secs_f64() * 1e3,
            rep.elapsed.as_secs_f64() * 1e3,
        );
    } else {
        println!("Skipping ACTIVSg70k: activsg70k_arrow.zip not found");
    }
}
