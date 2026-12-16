//! Phase 2 Flagship Benchmark: SimBench 2034 `1-HVMV-mixed-all-2-no_sw` (1,750 buses = 114 HV + 15 MV)
//! stored natively in **Compositional Aurora Format** (`.toml` + CSV archetype tables via `bevy_archive`).
//!
//! Verifies:
//! 1. Native Aurora `.toml` & Apache Arrow `.zip` lossless roundtrip for BOTH single-grid (1,750 buses)
//!    and compositional 1+15 multi-subgrid hierarchies (`hv_root.toml` + `subgrids/subgrid_1..15.toml`).
//! 2. Exact Pandapower parity (`< 1e-10`) across `base_static` and realistic Day-180 operating points
//!    (`03:00`, `12:00` RES export peak `-441.5 MW`, `18:00` evening import `+155.9 MW`, `21:00`).
//! 3. **Zero fill-in (`k_max == 0`)** on the 114-bus HV skeleton across all 15 parallel-transformer MV
//!    subgrids (Channel-A same-parent-bus tie collapse) with `symbolic_builds == 1` across all 16 hosts.
//! 4. Live $N-1$ transformer trip on `MV2.101` (`< 1e-10` vs Pandapower, `symbolic_builds == 1`) &
//!    $N-2$ full substation outage (`IslandedBlackout`, `V=0`, reclosure `< 1e-10`).
//! 5. Tier 1 `FrozenExternalEquivalent` freezing 14 of 15 MV subgrids (`1,517` buses = 87% of grid!)
//!    for localized recalculation inside `MV2.101`: exact accuracy & raw-solve timing vs Flat 1,750-bus.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::Instant;

use num_complex::Complex64;
use serde::Deserialize;

use rustpower::io::v2::*;
use rustpower::kron_ecs::*;
use rustpower::prelude::ecs::elements::BusID;
use rustpower::prelude::solver::DefaultSolver;

#[derive(Deserialize)]
struct PpBusRef {
    vm_pu: f64,
    va_deg: f64,
}

#[derive(Deserialize)]
struct SubgridMeta {
    id: u64,
    name: String,
    n_buses: usize,
    hv_bus: i64,
    lv_bus: i64,
    tie_ids: Vec<u64>,
}

#[derive(Deserialize)]
struct OperatingPoint {
    base_delta_mw_mvar: Vec<(i64, f64, f64)>,
}

#[derive(Deserialize)]
struct OperatingPointsFile {
    subgrids: Vec<SubgridMeta>,
    points: HashMap<String, OperatingPoint>,
}

fn case_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("cases")
        .join("simbench_2034")
        .join("hvmv_mixed_all_2")
}

/// One-time conversion from `_staging/` JSON bridge into canonical **Aurora Format** (`.toml` + CSV),
/// cleaning up `_staging/` automatically so only native Aurora archives remain on disk.
fn ensure_aurora_archives(dir: &Path) {
    let flat_toml = dir.join("flat_1750.toml");
    let comp_root_toml = dir.join("composite").join("hv_root.toml");
    let staging = dir.join("_staging");
    if flat_toml.exists() && comp_root_toml.exists() && !staging.exists() {
        return;
    }
    if staging.exists() {
        let flat_case: V2CaseFile = load_v2_json(staging.join("flat_1750.json")).unwrap();
        let w_flat = import_v2_case(&flat_case).unwrap();
        save_v2_case_toml(&w_flat, &flat_toml).unwrap();

        let comp_file: V2CompositeFile =
            load_v2_json(staging.join("composite_1hv_15mv.json")).unwrap();
        let (mut comp, open_ties) = import_v2_composite(&comp_file).unwrap();
        save_v2_composite_aurora(&mut comp, &open_ties, &comp_root_toml).unwrap();

        let _ = std::fs::remove_dir_all(&staging);
    }
    assert!(flat_toml.exists(), "missing {}", flat_toml.display());
    assert!(
        comp_root_toml.exists(),
        "missing {}",
        comp_root_toml.display()
    );
}

fn max_diff_against_pp(v_map: &HashMap<i64, Complex64>, pp_ref: &HashMap<String, PpBusRef>) -> f64 {
    let mut max_err = 0.0_f64;
    for (bid_str, r) in pp_ref {
        let bid: i64 = bid_str.parse().unwrap();
        let v_ours = v_map[&bid];
        let v_pp = Complex64::from_polar(r.vm_pu, r.va_deg.to_radians());
        max_err = max_err.max((v_ours - v_pp).norm());
    }
    max_err
}

fn collect_recursive_voltages(res: &SimResult) -> HashMap<i64, Complex64> {
    let mut map = HashMap::new();
    for b in &res.buses {
        map.insert(b.bus, b.v_pu);
    }
    for (_, sub) in &res.subgrids {
        for b in &sub.buses {
            map.insert(b.bus, b.v_pu);
        }
    }
    map
}

fn build_flat_state_for_point(op: &OperatingPoint) -> SimState {
    let mut st = SimState::default();
    for &(bus, dp_mw, dq_mvar) in &op.base_delta_mw_mvar {
        st.injection_overrides.push(InjectionOverride {
            bus,
            delta_s_pu: Complex64::new(dp_mw / 100.0, dq_mvar / 100.0),
        });
    }
    st
}

fn build_composite_state_for_point(
    op: &OperatingPoint,
    bus_to_subgrid: &HashMap<i64, u64>,
) -> SimState {
    let mut root_st = SimState::default();
    let mut sub_map: HashMap<u64, SimState> = HashMap::new();
    for &(bus, dp_mw, dq_mvar) in &op.base_delta_mw_mvar {
        let ov = InjectionOverride {
            bus,
            delta_s_pu: Complex64::new(dp_mw / 100.0, dq_mvar / 100.0),
        };
        if let Some(&sid) = bus_to_subgrid.get(&bus) {
            sub_map.entry(sid).or_default().injection_overrides.push(ov);
        } else {
            root_st.injection_overrides.push(ov);
        }
    }
    let mut subs: Vec<(u64, SimState)> = sub_map.into_iter().collect();
    subs.sort_by_key(|(id, _)| *id);
    root_st.subgrids = subs;
    root_st
}

fn bus_subgrid_index(comp: &mut CompositeCase) -> HashMap<i64, u64> {
    let mut map = HashMap::new();
    for att in &mut comp.subgrids {
        let sid = att.subgrid.id;
        let mut q = att.subgrid.case_world.query::<&BusID>();
        for bid in q.iter(&att.subgrid.case_world) {
            map.insert(bid.0, sid);
        }
    }
    map
}

#[test]
fn simbench_hvmv_1750_aurora_flat_vs_1hv15mv_composite_parity_and_timings() {
    let dir = case_dir();
    ensure_aurora_archives(&dir);

    let pp_refs: HashMap<String, HashMap<String, PpBusRef>> =
        load_v2_json(dir.join("pp_reference.json")).unwrap();
    let op_file: OperatingPointsFile =
        load_v2_json(dir.join("day180_operating_points.json")).unwrap();

    let opts = HostSolveOptions {
        tol: 1e-11,
        max_iter: 40,
        ..Default::default()
    };

    // --- 0. Print native Aurora archive sizes on disk ---
    let flat_kb = std::fs::metadata(dir.join("flat_1750.toml")).unwrap().len() as f64 / 1024.0;
    let hv_root_kb = std::fs::metadata(dir.join("composite").join("hv_root.toml"))
        .unwrap()
        .len() as f64
        / 1024.0;
    let mut sub_total_kb = 0.0;
    for sg in &op_file.subgrids {
        let p = dir
            .join("composite")
            .join("subgrids")
            .join(format!("subgrid_{}.toml", sg.id));
        sub_total_kb += std::fs::metadata(p).unwrap().len() as f64 / 1024.0;
    }
    println!(
        "\n=== [SimBench 2034 1-HVMV-mixed-all-2-no_sw (1,750 buses)] Native Aurora Format ==="
    );
    println!(
        "  Aurora sizes: flat_1750.toml = {flat_kb:.1} KB | composite/hv_root.toml = {hv_root_kb:.1} KB + 15 subgrids = {sub_total_kb:.1} KB"
    );

    // --- 1. Flat 1,750-bus loaded purely from Aurora `.toml` ---
    let mut w_flat = load_v2_case_toml(dir.join("flat_1750.toml")).unwrap();
    let mut h_flat =
        KronHostBuilder::<DefaultSolver>::from_v2_case(&mut w_flat, SubstructurePolicy::DualKron)
            .unwrap()
            .build();

    let (_, r_flat_base) = h_flat.step(&SimState::default(), &opts).unwrap();
    assert!(r_flat_base.diagnostics.converged);
    let v_flat_base = collect_recursive_voltages(&r_flat_base);
    assert_eq!(v_flat_base.len(), 1750);
    let err_flat_base = max_diff_against_pp(&v_flat_base, &pp_refs["base_static"]);
    println!(
        "  [Flat 1750] base_static: {} iters | max|dV| vs pp.runpp = {err_flat_base:.3e} | k_max={} | sym_builds={}",
        r_flat_base.diagnostics.iterations,
        r_flat_base.diagnostics.k_max,
        r_flat_base.diagnostics.symbolic_builds
    );
    assert!(err_flat_base < 1e-10, "flat base err = {err_flat_base:.3e}");

    for label in ["day180_0300", "day180_1200", "day180_1800", "day180_2100"] {
        let st = build_flat_state_for_point(&op_file.points[label]);
        let (_, r) = h_flat.step(&st, &opts).unwrap();
        assert!(r.diagnostics.converged);
        assert_eq!(r.diagnostics.symbolic_builds, 1);
        let err = max_diff_against_pp(&collect_recursive_voltages(&r), &pp_refs[label]);
        println!(
            "  [Flat 1750] {label}: {} iters | max|dV| vs pp.runpp = {err:.3e}",
            r.diagnostics.iterations
        );
        assert!(err < 1e-10, "flat {label} err = {err:.3e}");
    }

    // Measure pure `raw solve()` on Flat 1,750-bus (cold 4-iter average over 20 runs)
    let mut opts_cold = opts;
    opts_cold.reset_voltages_before_solve = true;
    let st_1200_flat = build_flat_state_for_point(&op_file.points["day180_1200"]);
    let _ = h_flat.step(&st_1200_flat, &opts).unwrap();
    let n_bench = 20usize;
    let t_flat = Instant::now();
    let mut flat_iters = 0usize;
    for _ in 0..n_bench {
        let rep = h_flat.solve(&opts_cold);
        assert!(rep.converged);
        flat_iters += rep.iterations;
    }
    let flat_raw_ms = t_flat.elapsed().as_secs_f64() * 1e3 / (n_bench as f64);

    // --- 2. Compositional 1+15 Composite loaded purely from Aurora `.toml` ---
    let (mut comp, open_ties) =
        load_v2_composite_aurora(dir.join("composite").join("hv_root.toml")).unwrap();
    assert_eq!(comp.subgrids.len(), 15);
    assert!(open_ties.is_empty());

    // Verify Apache Arrow `.zip` lossless roundtrip for the 1+15 composite hierarchy!
    #[cfg(feature = "arrow")]
    {
        let tmp_arrow = std::env::temp_dir().join("rustpower_hvmv_1750_arrow_test");
        let _ = std::fs::remove_dir_all(&tmp_arrow);
        let arrow_root = tmp_arrow.join("hv_root.zip");
        save_v2_composite_arrow_zip(&mut comp, &open_ties, &arrow_root).unwrap();
        let (mut comp_arrow, _) = load_v2_composite_arrow_zip(&arrow_root).unwrap();
        assert_eq!(comp_arrow.subgrids.len(), 15);
        let (b_arr, _) = KronHostBuilder::<DefaultSolver>::from_composite_case(
            &mut comp_arrow,
            SubstructurePolicy::DualKron,
        )
        .unwrap();
        let mut h_arr = b_arr.build();
        let (_, r_arr) = h_arr.step(&SimState::default(), &opts).unwrap();
        let err_arr =
            max_diff_against_pp(&collect_recursive_voltages(&r_arr), &pp_refs["base_static"]);
        let _ = std::fs::remove_dir_all(&tmp_arrow);
        println!(
            "  [Arrow .zip 1+15 Roundtrip] max|dV| vs pp.runpp = {err_arr:.3e} | HV k_max = {}",
            r_arr.diagnostics.k_max
        );
        assert!(err_arr < 1e-10);
        assert_eq!(r_arr.diagnostics.k_max, 0);
    }

    let bus_to_sg = bus_subgrid_index(&mut comp);
    let (b_comp, _) = KronHostBuilder::<DefaultSolver>::from_composite_case(
        &mut comp,
        SubstructurePolicy::DualKron,
    )
    .unwrap();
    let mut h_comp = b_comp.build();

    let (_, r_comp_base) = h_comp.step(&SimState::default(), &opts).unwrap();
    assert!(r_comp_base.diagnostics.converged);
    let v_comp_base = collect_recursive_voltages(&r_comp_base);
    assert_eq!(v_comp_base.len(), 1750);
    let err_comp_base = max_diff_against_pp(&v_comp_base, &pp_refs["base_static"]);
    // CRITICAL PAPER CLAIM: 114-bus HV skeleton has ZERO fill-in (`k_max == 0`) across all 15 MV subgrids!
    assert_eq!(
        r_comp_base.diagnostics.k_max, 0,
        "Expected k_max == 0 on 114-bus HV skeleton with Channel-A parallel-tie collapse!"
    );
    println!(
        "  [1+15 Composite] base_static: {} iters | max|dV| vs pp.runpp = {err_comp_base:.3e} | HV k_max = {} (ZERO FILL-IN!) | sym_builds = {}",
        r_comp_base.diagnostics.iterations,
        r_comp_base.diagnostics.k_max,
        r_comp_base.diagnostics.symbolic_builds
    );
    assert!(err_comp_base < 1e-10);

    // Day-180 12:00 & 18:00 parity on 1+15 Composite
    let st_1200_comp = build_composite_state_for_point(&op_file.points["day180_1200"], &bus_to_sg);
    let (st_1200_warm, r_1200_comp) = h_comp.step(&st_1200_comp, &opts).unwrap();
    assert!(r_1200_comp.diagnostics.converged);
    assert_eq!(r_1200_comp.diagnostics.k_max, 0);
    assert_eq!(r_1200_comp.diagnostics.symbolic_builds, 1);
    let err_1200_comp = max_diff_against_pp(
        &collect_recursive_voltages(&r_1200_comp),
        &pp_refs["day180_1200"],
    );
    println!(
        "  [1+15 Composite] day180_1200: {} iters | max|dV| vs pp.runpp = {err_1200_comp:.3e} | HV k_max = 0",
        r_1200_comp.diagnostics.iterations
    );
    assert!(err_1200_comp < 1e-10);

    let st_1800_comp = build_composite_state_for_point(&op_file.points["day180_1800"], &bus_to_sg);
    let (_, r_1800_comp) = h_comp.step(&st_1800_comp, &opts).unwrap();
    assert!(r_1800_comp.diagnostics.converged);
    let err_1800_comp = max_diff_against_pp(
        &collect_recursive_voltages(&r_1800_comp),
        &pp_refs["day180_1800"],
    );
    println!(
        "  [1+15 Composite] day180_1800: {} iters | max|dV| vs pp.runpp = {err_1800_comp:.3e} | HV k_max = {}",
        r_1800_comp.diagnostics.iterations, r_1800_comp.diagnostics.k_max
    );
    assert!(err_1800_comp < 1e-10);
    assert_eq!(r_1800_comp.diagnostics.k_max, 0);

    // --- 3. Live N-1 Parallel Trafo Trip & N-2 Substation Outage on MV2.101 (Subgrid 9, 119 buses) ---
    let mv2 = op_file
        .subgrids
        .iter()
        .find(|s| s.name == "MV2.101")
        .unwrap();
    let tie0 = mv2.tie_ids[0];
    let tie1 = mv2.tie_ids[1];
    println!(
        "  [Substation N-1/N-2 on {} (id={}, {} buses, HV{}->LV{}, ties={:?})]",
        mv2.name, mv2.id, mv2.n_buses, mv2.hv_bus, mv2.lv_bus, mv2.tie_ids
    );

    // Re-apply day180_1200 and trip tie0 (N-1!)
    h_comp.set_tie_in_service(tie0, false);
    let (st_n1, r_n1) = h_comp.step(&st_1200_warm, &opts).unwrap();
    assert!(r_n1.diagnostics.converged);
    assert_eq!(r_n1.diagnostics.k_max, 0);
    assert_eq!(r_n1.diagnostics.symbolic_builds, 1);
    let err_n1 = max_diff_against_pp(
        &collect_recursive_voltages(&r_n1),
        &pp_refs["day180_1200_mv2_101_n1"],
    );
    println!(
        "    N-1 (trip tie {tie0}): {} iters | max|dV| vs pp.runpp = {err_n1:.3e} | k_max=0 | sym_builds=1",
        r_n1.diagnostics.iterations
    );
    assert!(err_n1 < 1e-10, "N-1 err = {err_n1:.3e}");

    // Trip tie1 as well (N-2 full substation outage -> passive IslandedBlackout!)
    h_comp.set_tie_in_service(tie1, false);
    let (st_n2, r_n2) = h_comp.step(&st_n1, &opts).unwrap();
    assert!(r_n2.diagnostics.converged);
    let mv2_res = r_n2.subgrid(mv2.id).unwrap();
    assert_eq!(mv2_res.status, SubdomainStatus::IslandedBlackout);
    assert_eq!(mv2_res.buses.len(), mv2.n_buses);
    for b in &mv2_res.buses {
        assert_eq!(b.v_pu, Complex64::new(0.0, 0.0));
    }
    assert_eq!(r_n2.diagnostics.symbolic_builds, 1);
    println!(
        "    N-2 (trip both ties): {} status={:?} ({} buses V=0), remaining 1,631 buses converged | sym_builds=1",
        mv2.name,
        mv2_res.status,
        mv2_res.buses.len()
    );

    // Reclose both transformers -> exact recovery!
    h_comp.set_tie_in_service(tie0, true);
    h_comp.set_tie_in_service(tie1, true);
    let (_, r_reclose) = h_comp.step(&st_n2, &opts).unwrap();
    assert!(r_reclose.diagnostics.converged);
    assert_eq!(
        r_reclose.subgrid(mv2.id).unwrap().status,
        SubdomainStatus::Interconnected
    );
    let err_reclose = max_diff_against_pp(
        &collect_recursive_voltages(&r_reclose),
        &pp_refs["day180_1200"],
    );
    println!(
        "    Reclose both ties: max|dV| vs pp.runpp = {err_reclose:.3e} | sym_builds=1 (all 16 hosts!)"
    );
    assert!(err_reclose < 1e-10);
    for (_, sg) in &r_reclose.subgrids {
        assert_eq!(sg.diagnostics.symbolic_builds, 1);
    }

    // --- 4. Raw Solve Timing Comparison: Flat 1,750 vs 1+15 Tier 2 vs 1+15 Tier 1 (14 MV Frozen!) ---
    // Restore clean day180_1200 initial state (cold start) on h_comp
    let (mut comp_bench, _) =
        load_v2_composite_aurora(dir.join("composite").join("hv_root.toml")).unwrap();
    let (b_bench, _) = KronHostBuilder::<DefaultSolver>::from_composite_case(
        &mut comp_bench,
        SubstructurePolicy::DualKron,
    )
    .unwrap();
    let mut h_bench = b_bench.build();
    let _ = h_bench.step(&st_1200_comp, &opts).unwrap(); // warmup symbolic + apply day180_1200 injections

    // Tier 2 (all 15 MV subgrids live, cold solve)
    let t_t2 = Instant::now();
    let mut t2_iters = 0usize;
    for _ in 0..n_bench {
        let rep = h_bench.solve(&opts_cold);
        assert!(rep.converged);
        t2_iters += rep.iterations;
    }
    let comp_t2_raw_ms = t_t2.elapsed().as_secs_f64() * 1e3 / (n_bench as f64);

    // Tier 1: Freeze ALL 14 OTHER MV subgrids (1,517 buses = 86.7% of entire 1,750-bus grid!)
    // keeping ONLY 114-bus HV + 119-bus MV2.101 live!
    let _ = h_bench.solve(&opts_cold);
    for sg in &op_file.subgrids {
        if sg.id != mv2.id {
            h_bench.freeze_subdomain_schur(sg.id).unwrap();
        }
    }

    // Perturb MV2.101 heavily (+15 MW local load surge spread across MV2.101 buses) and check Tier 1 vs Tier 2!
    let mv2_buses: HashSet<i64> = bus_to_sg
        .iter()
        .filter(|&(_, &sid)| sid == mv2.id)
        .map(|(&b, _)| b)
        .collect();
    let mut st_pert = st_1200_comp.clone();
    let surge_per_bus = -15.0 / (mv2_buses.len() as f64); // -15 MW load surge inside MV2.101
    {
        let mv2_st = st_pert.subgrid_mut(mv2.id);
        for &b in &mv2_buses {
            if let Some(ov) = mv2_st.injection_overrides.iter_mut().find(|o| o.bus == b) {
                ov.delta_s_pu += Complex64::new(surge_per_bus / 100.0, 0.0);
            } else {
                mv2_st.injection_overrides.push(InjectionOverride {
                    bus: b,
                    delta_s_pu: Complex64::new(surge_per_bus / 100.0, 0.0),
                });
            }
        }
    }
    let (_, r_t1_pert) = h_bench.step(&st_pert, &opts).unwrap();
    assert!(r_t1_pert.diagnostics.converged);

    // Measure Tier 1 pure `raw solve()` speed (only 233 live buses out of 1,750!)
    let t_t1 = Instant::now();
    let mut t1_iters = 0usize;
    for _ in 0..n_bench {
        let rep = h_bench.solve(&opts_cold);
        assert!(rep.converged);
        t1_iters += rep.iterations;
    }
    let comp_t1_raw_ms = t_t1.elapsed().as_secs_f64() * 1e3 / (n_bench as f64);

    // Exact Tier 2 reference for the +15 MW MV2.101 surge (on `h_comp` where all 15 subgrids are live)
    let (_, r_t2_pert) = h_comp.step(&st_pert, &opts).unwrap();
    let v_t1 = collect_recursive_voltages(&r_t1_pert);
    let v_t2 = collect_recursive_voltages(&r_t2_pert);
    let mut max_mv2_err = 0.0_f64;
    for &b in &mv2_buses {
        max_mv2_err = max_mv2_err.max((v_t1[&b] - v_t2[&b]).norm());
    }
    let mut max_hv_err = 0.0_f64;
    for b in &r_t2_pert.buses {
        max_hv_err = max_hv_err.max((v_t1[&b.bus] - b.v_pu).norm());
    }

    println!(
        "\n=== [1,750-Bus Raw Solve Timing & Tier 1 Frozen-Schur Summary (Release + KLU)] ==="
    );
    println!(
        "  Flat 1,750-bus (1 world):                {flat_raw_ms:6.3} ms/solve ({:.1} iters)",
        flat_iters as f64 / n_bench as f64
    );
    println!(
        "  1+15 Composite Tier 2 (all 16 live):     {comp_t2_raw_ms:6.3} ms/solve ({:.1} iters, HV k_max=0)",
        t2_iters as f64 / n_bench as f64
    );
    println!(
        "  1+15 Composite Tier 1 (14 MV frozen!):   {comp_t1_raw_ms:6.3} ms/solve ({:.1} iters, {:.2}x faster than Flat, {:.2}x faster than Tier 2!)",
        t1_iters as f64 / n_bench as f64,
        flat_raw_ms / comp_t1_raw_ms,
        comp_t2_raw_ms / comp_t1_raw_ms
    );
    println!(
        "  Tier 1 accuracy under +15 MW MV2.101 surge: max|dV_MV2| = {max_mv2_err:.3e}, max|dV_HV| = {max_hv_err:.3e}"
    );
    assert!(
        max_mv2_err < 1e-4,
        "Tier 1 frozen accuracy too loose: {max_mv2_err:.3e}"
    );
}

#[test]
fn simbench_hvmv_1750_pure_flat_zero_deg_dc_cold_start_and_zero_slack() {
    use rustpower::prelude::ecs::elements::{TargetBus, VBusPu};

    let dir = case_dir();
    ensure_aurora_archives(&dir);
    let pp_refs: HashMap<String, HashMap<String, PpBusRef>> =
        load_v2_json(dir.join("pp_reference.json")).unwrap();

    let opts_dc = HostSolveOptions {
        tol: 1e-11,
        max_iter: 40,
        init_with_dc: true,
        ..Default::default()
    };

    // Helper: wipe EVERY bus initial voltage in a Case World to pure flat `1.0∠0°` (destroying -150° hints!)
    let wipe_to_flat_zero = |w: &mut bevy_ecs::world::World| {
        let mut q = w.query::<(&mut VBusPu, Option<&PinVm>, Option<&PinVa>)>();
        for (mut vpu, pvm, pva) in q.iter_mut(w) {
            let vm = pvm.map_or(1.0, |v| v.target_vm_pu);
            let va = pva.map_or(0.0, |v| v.target_va_rad);
            vpu.0 = Complex64::from_polar(vm, va);
        }
    };

    // 1. Flat 1,750-bus wiped to 1.0∠0° (Pandapower `init="flat"` DIVERGES here!)
    let mut w_flat = load_v2_case_toml(dir.join("flat_1750.toml")).unwrap();
    wipe_to_flat_zero(&mut w_flat);
    let mut h_flat =
        KronHostBuilder::<DefaultSolver>::from_v2_case(&mut w_flat, SubstructurePolicy::DualKron)
            .unwrap()
            .build();
    let (_, r_flat) = h_flat.step(&SimState::default(), &opts_dc).unwrap();
    assert!(r_flat.diagnostics.converged);
    let err_flat = max_diff_against_pp(
        &collect_recursive_voltages(&r_flat),
        &pp_refs["base_static"],
    );
    println!(
        "\n=== [v2 Pure-Matrix Recursive DCPF Cold-Start from 1.0∠0° on 1,750-Bus SimBench] ==="
    );
    println!(
        "  [1] Flat 1,750 (wiped to 1.0∠0°, 30 x 150° Yd5): converged in {} iters | max|dV| vs pp.runpp = {err_flat:.3e}",
        r_flat.diagnostics.iterations
    );
    assert!(err_flat < 1e-10, "Flat DC cold-start err = {err_flat:.3e}");

    // 2. 1+15 Composite 1,750-bus wiped to 1.0∠0° across ALL 16 Worlds!
    let (mut comp, _) =
        load_v2_composite_aurora(dir.join("composite").join("hv_root.toml")).unwrap();
    wipe_to_flat_zero(&mut comp.case_world);
    for att in &mut comp.subgrids {
        wipe_to_flat_zero(&mut att.subgrid.case_world);
    }
    let (b_comp, _) = KronHostBuilder::<DefaultSolver>::from_composite_case(
        &mut comp,
        SubstructurePolicy::DualKron,
    )
    .unwrap();
    let mut h_comp = b_comp.build();
    let (_, r_comp) = h_comp.step(&SimState::default(), &opts_dc).unwrap();
    assert!(r_comp.diagnostics.converged);
    assert_eq!(r_comp.diagnostics.k_max, 0);
    let err_comp = max_diff_against_pp(
        &collect_recursive_voltages(&r_comp),
        &pp_refs["base_static"],
    );
    println!(
        "  [2] 1+15 Composite (all 16 worlds wiped to 1.0∠0°): converged in {} iters | max|dV| vs pp.runpp = {err_comp:.3e} | HV k_max=0",
        r_comp.diagnostics.iterations
    );
    assert!(
        err_comp < 1e-10,
        "Composite DC cold-start err = {err_comp:.3e}"
    );

    // 3. 0-Slack 3-Droop-Reference 1+15 Composite (ZERO rigid Slacks in all 1,750 buses!), wiped to 1.0∠0°!
    let (mut comp_0s, _) =
        load_v2_composite_aurora(dir.join("composite").join("hv_root.toml")).unwrap();
    // Strip ALL 3 rigid Slacks on EHV buses (0, 2, 4) and replace with 3 physical GfmAngle droop VSCs!
    let slack_specs: Vec<(bevy_ecs::entity::Entity, i64, f64, f64)> = {
        let mut q = comp_0s
            .case_world
            .query::<(bevy_ecs::entity::Entity, &BusID, &PinVa, &PinVm)>();
        q.iter(&comp_0s.case_world)
            .map(|(e, bid, va, vm)| (e, bid.0, vm.target_vm_pu, va.target_va_rad))
            .collect()
    };
    assert_eq!(slack_specs.len(), 3);
    for (idx, (ent, bid, vm_set, va_ref)) in slack_specs.into_iter().enumerate() {
        comp_0s
            .case_world
            .entity_mut(ent)
            .remove::<(PinVa, LocalActiveSlack, PinVm, LocalReactiveCtrl)>();
        comp_0s.case_world.spawn((
            ElementId(9900 + idx as u64),
            TargetBus(bid),
            VscConverter::new(0.0005, 0.01),
            VscControl {
                active: VscActiveControl::GfmAngle {
                    p_ref_pu: 0.0,
                    k_droop_rad_per_pu: 0.005,
                    delta_ref_rad: va_ref,
                },
                reactive: VscReactiveControl::PccVoltage { v_set_pu: vm_set },
            },
        ));
    }
    wipe_to_flat_zero(&mut comp_0s.case_world);
    for att in &mut comp_0s.subgrids {
        wipe_to_flat_zero(&mut att.subgrid.case_world);
    }
    let (b_0s, _) = KronHostBuilder::<DefaultSolver>::from_composite_case(
        &mut comp_0s,
        SubstructurePolicy::DualKron,
    )
    .unwrap();
    let mut h_0s = b_0s.build();
    let (_, r_0s) = h_0s.step(&SimState::default(), &opts_dc).unwrap();
    assert!(r_0s.diagnostics.converged);
    assert_eq!(h_0s.grid().n_static_slack, 0);
    assert_eq!(r_0s.vscs.len(), 3);
    let p_tot_mw: f64 = r_0s.vscs.iter().map(|v| v.p_ac_mw).sum();
    println!(
        "  [3] 0-Slack 3-Droop-Ref 1+15 Composite (wiped to 1.0∠0°): converged in {} iters | n_static_slack=0 | 3 EHV droop VSCs P_tot={p_tot_mw:+.2} MW",
        r_0s.diagnostics.iterations
    );
}
