//! Phase 1 Native RustPower v2 Benchmark on Real SimBench 2034 (`1-MV-semiurb--2-no_sw`):
//!
//! Loads **ONLY** our modular native RustPower v2 files (`src/io/v2/`, zero Python/Pandapower
//! runtime dependency!) and verifies:
//! 1. **Exact Pandapower Parity (`< 1e-10`)** across all 120 buses including the 150° Yd5
//!    transformer phase shift (`case_raw.json` vs `pp_reference.json["base"]`).
//! 2. **Real 2034 96-Step (24h, 15-min) QSTS** with **0 rigid Slacks** (physical droop reference
//!    on 110 kV Bus 0) + 4 first-class large MV BESS `Storage` stations evolving SoC cleanly
//!    (`compile_generation == 1`, `symbolic_builds == 1` across all 96 steps).
//! 3. **Hub-Bus Decoupling & Elastic On-Demand Schur Reconfiguration** (`composite_feeders.json`):
//!    - Normal radial operation (all 7 cross-feeder ring-tie switches OPEN) matches Pandapower to `< 1e-10`;
//!    - `F04` head breaker outage -> safe `SubdomainStatus::IslandedBlackout` (`V == 0`, `symbolic_builds == 1`);
//!    - Live ring-tie closure `SW114` (`F04 <- F09`) -> restores all 13 buses of `F04`, matches
//!      Pandapower `pp_reference.json["f04_restored_via_sw114"]` to `< 1e-10` with **`symbolic_builds == 1`**!
//!    - `F02` head breaker outage with `5.8 MW` GFM-VSC at Bus 119 -> seamless
//!      `SubdomainStatus::IslandedEnergized` autonomous microgrid operation & reclosure (`symbolic_builds == 1`)!

use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Instant;

use num_complex::Complex64;
use serde::Deserialize;

use rustpower::io::v2::*;
use rustpower::kron_ecs::*;
use rustpower::prelude::solver::DefaultSolver;

#[derive(Deserialize)]
struct PpBusRef {
    vm_pu: f64,
    va_deg: f64,
}

#[derive(Deserialize)]
struct PpReferenceFile {
    base: HashMap<String, PpBusRef>,
    f04_restored_via_sw114: HashMap<String, PpBusRef>,
}

fn simbench_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("cases")
        .join("simbench_2034")
        .join("mv_semiurb_2")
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

#[test]
fn simbench_mv_semiurb_raw_parity_and_96step_zero_slack_qsts() {
    let dir = simbench_dir();
    let case_raw: V2CaseFile = load_v2_json(dir.join("case_raw.json")).unwrap();
    let profile: V2TimeSeriesProfile = load_v2_json(dir.join("profile_summer_96.json")).unwrap();
    let pp_ref: PpReferenceFile = load_v2_json(dir.join("pp_reference.json")).unwrap();

    let opts = HostSolveOptions {
        tol: 1e-11,
        max_iter: 40,
        ..Default::default()
    };

    // 1. Raw native v2 import parity check against Pandapower (including 150-deg Yd5 shift!)
    let mut w_raw = import_v2_case(&case_raw).unwrap();
    let mut h_raw =
        KronHostBuilder::<DefaultSolver>::from_v2_case(&mut w_raw, SubstructurePolicy::DualKron)
            .unwrap()
            .build();
    let (_, r_raw) = h_raw.step(&SimState::default(), &opts).unwrap();
    assert!(r_raw.diagnostics.converged);
    let v_raw_map = collect_recursive_voltages(&r_raw);
    assert_eq!(v_raw_map.len(), 120);
    let raw_err = max_diff_against_pp(&v_raw_map, &pp_ref.base);
    println!(
        "\n=== [SimBench 1-MV-semiurb 2034] Raw Native v2 Parity vs Pandapower (120 buses, 150° Yd5) ==="
    );
    println!(
        "  Converged in {} iters | max|dV| vs pp.runpp = {:.3e}",
        r_raw.diagnostics.iterations, raw_err
    );
    assert!(raw_err < 1e-10, "raw parity vs pandapower = {raw_err:.3e}");

    // 2. Upgrade to 0-Slack physical droop reference + 4 large MV BESS `Storage` stations & run 96-step 24h QSTS!
    let mut case_modern = case_raw.clone();
    // Strip rigid PinVa/PinVm on 110 kV Bus 0 -> install 0-Slack physical droop reference!
    let (vm0, va0) = {
        let b0 = case_modern.buses.iter_mut().find(|b| b.id == 0).unwrap();
        let res = (b0.pin_vm_pu.unwrap_or(1.025), b0.pin_va_rad.unwrap_or(0.0));
        b0.pin_va_rad = None;
        b0.pin_vm_pu = None;
        res
    };
    case_modern.vscs.push(VscFileRecord {
        id: 9001,
        bus: 0,
        converter: VscConverter::new(0.0005, 0.01),
        control: VscControl {
            active: VscActiveControl::GfmAngle {
                p_ref_pu: 0.0,
                k_droop_rad_per_pu: 0.005,
                delta_ref_rad: va0,
            },
            reactive: VscReactiveControl::PccVoltage { v_set_pu: vm0 },
        },
        valve_limits: None,
        dc_envelope: None,
    });

    // Attach 4 large MV BESS `Storage` stations with dynamic 15-min SoC evolution!
    // (Bus 2: 3.65 MW / 7.30 MWh, Bus 119: 5.80 MW / 3.26 MWh, Bus 92: 2.45 MW / 4.90 MWh, Bus 107: 2.48 MW / 4.96 MWh)
    for &(id, bus, p_mw, e_mwh) in &[
        (8001u64, 2i64, 3.65, 7.30),
        (8002, 119, 5.80, 3.26),
        (8003, 92, 2.45, 4.90),
        (8004, 107, 2.48, 4.96),
    ] {
        let s = Storage::from_physical(100.0, p_mw, e_mwh, 0.25);
        case_modern.storages.push(StorageFileRecord {
            id,
            bus,
            storage: s,
        });
    }

    let base_mw = case_modern.base_bus_injections_mw();
    let mut w_mod = import_v2_case(&case_modern).unwrap();
    let mut h_mod =
        KronHostBuilder::<DefaultSolver>::from_v2_case(&mut w_mod, SubstructurePolicy::DualKron)
            .unwrap()
            .build();

    let t0 = Instant::now();
    let mut state = SimState::default();
    let mut v_min_all = f64::INFINITY;
    let mut v_max_all = 0.0_f64;
    let mut total_iters = 0u64;
    for step in 0..profile.n_steps {
        profile
            .apply_step_to_state(step, &base_mw, &mut state)
            .unwrap();
        let (next_st, res) = h_mod.step(&state, &opts).unwrap();
        assert!(res.diagnostics.converged, "QSTS failed at step {step}");
        assert_eq!(res.diagnostics.symbolic_builds, 1);
        total_iters += res.diagnostics.iterations;
        for b in &res.buses {
            let vm = b.v_pu.norm();
            v_min_all = v_min_all.min(vm);
            v_max_all = v_max_all.max(vm);
        }
        state = next_st;
    }
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
    assert_eq!(
        h_mod
            .world()
            .resource::<ConstraintTopology>()
            .compile_generation(),
        1
    );
    println!(
        "  [24h QSTS: 96 x 15min, 0 Rigid Slacks, 4 MV BESS] elapsed={elapsed_ms:.2} ms ({:.3} ms/step) | avg_iter={:.2} | Vm in [{v_min_all:.4}, {v_max_all:.4}] pu | sym_builds=1",
        elapsed_ms / (profile.n_steps as f64),
        (total_iters as f64) / (profile.n_steps as f64)
    );
}

#[test]
fn simbench_mv_semiurb_hub_decoupling_ondemand_schur_reconfig_and_gfm_islanding() {
    let dir = simbench_dir();
    let comp_file: V2CompositeFile = load_v2_json(dir.join("composite_feeders.json")).unwrap();
    let pp_ref: PpReferenceFile = load_v2_json(dir.join("pp_reference.json")).unwrap();

    let opts = HostSolveOptions {
        tol: 1e-11,
        max_iter: 40,
        ..Default::default()
    };

    // 1. Normal radial operation (all 7 cross-feeder ring-tie switches OPEN via `set_tie_in_service`)
    let (mut comp, open_ties) = import_v2_composite(&comp_file).unwrap();
    assert_eq!(comp.subgrids.len(), 9);

    let (builder, _) = KronHostBuilder::<DefaultSolver>::from_composite_case(
        &mut comp,
        SubstructurePolicy::DualKron,
    )
    .unwrap();
    let mut host = builder.build();
    for &tid in &open_ties {
        host.set_tie_in_service(tid, false);
    }

    let (st_base, r_base) = host.step(&SimState::default(), &opts).unwrap();
    assert!(r_base.diagnostics.converged);
    let v_base = collect_recursive_voltages(&r_base);
    assert_eq!(v_base.len(), 120);
    let base_err = max_diff_against_pp(&v_base, &pp_ref.base);
    println!(
        "\n=== [SimBench 1-MV-semiurb Hub + 9 Feeder Subgrids] On-Demand Schur Reconfig & Islanding ==="
    );
    println!(
        "  [1] Radial Base (7 ring-ties OPEN): max|dV| vs pp.runpp = {base_err:.3e}, k_max={}, sym_builds={}",
        r_base.diagnostics.k_max, r_base.diagnostics.symbolic_builds
    );
    assert!(
        base_err < 1e-10,
        "radial composite base err = {base_err:.3e}"
    );

    // 2. Feeder F04 head breaker trips (Line 45 -> tie_id = 1045) with SW114 still OPEN -> safe IslandedBlackout!
    host.set_tie_in_service(1045, false);
    let (st_f04_out, r_f04_out) = host.step(&st_base, &opts).unwrap();
    assert!(r_f04_out.diagnostics.converged);
    let f04_res = &r_f04_out
        .subgrids
        .iter()
        .find(|(id, _)| *id == 4)
        .unwrap()
        .1;
    assert_eq!(f04_res.status, SubdomainStatus::IslandedBlackout);
    for b in &f04_res.buses {
        assert_eq!(b.v_pu, Complex64::new(0.0, 0.0));
    }
    assert_eq!(r_f04_out.diagnostics.symbolic_builds, 1);
    println!(
        "  [2] F04 Head Trip (SW114 OPEN): F04 status={:?} (13 buses V=0), remaining 107 buses converged, sym_builds=1",
        f04_res.status
    );

    // 3. Service Restoration via On-Demand Schur: close ONLY SW114 (tie_id = 1114, Bus 116 <-> Bus 57)!
    //    F04 is now fed from F09's tail through Skeleton Bus 116 with ZERO rebuilds!
    host.set_tie_in_service(1114, true);
    let (_, r_restored) = host.step(&st_f04_out, &opts).unwrap();
    assert!(r_restored.diagnostics.converged);
    let f04_rest = &r_restored
        .subgrids
        .iter()
        .find(|(id, _)| *id == 4)
        .unwrap()
        .1;
    assert_eq!(f04_rest.status, SubdomainStatus::Interconnected);
    let v_restored = collect_recursive_voltages(&r_restored);
    let rest_err = max_diff_against_pp(&v_restored, &pp_ref.f04_restored_via_sw114);
    assert_eq!(r_restored.diagnostics.symbolic_builds, 1);
    for (_, sg) in &r_restored.subgrids {
        assert_eq!(sg.diagnostics.symbolic_builds, 1);
    }
    println!(
        "  [3] F04 Restored via SW114 (F09 tail -> F04): max|dV| vs pp.runpp = {rest_err:.3e}, k_max={}, sym_builds=1 (all 10 hosts!)",
        r_restored.diagnostics.k_max
    );
    assert!(
        rest_err < 1e-10,
        "SW114 restoration parity vs pandapower = {rest_err:.3e}"
    );

    // 4. Autonomous GFM Microgrid Islanding on Feeder F02 (Bus 119: 5.8 MW GFM-VSC BESS)!
    let mut comp_gfm_file = comp_file.clone();
    // Install 5.8 MW GFM-VSC at Bus 119 inside Subgrid 2 (F02) with Yd5 -150 deg reference!
    let f02_grid = &mut comp_gfm_file
        .subgrids
        .iter_mut()
        .find(|s| s.subgrid.id == 2)
        .unwrap()
        .subgrid
        .grid;
    f02_grid.vscs.push(VscFileRecord {
        id: 9201,
        bus: 119,
        converter: VscConverter::new(0.002, 0.04),
        control: VscControl {
            active: VscActiveControl::GfmAngle {
                p_ref_pu: 0.0465, // ~4.65 MW matching F02 feeder load
                k_droop_rad_per_pu: 0.03,
                delta_ref_rad: (-150.0_f64).to_radians(),
            },
            reactive: VscReactiveControl::InternalEmf {
                e_set_pu: 1.01,
                k_q_droop: 0.02,
            },
        },
        valve_limits: None,
        dc_envelope: None,
    });
    let (mut comp_gfm, open_ties_gfm) = import_v2_composite(&comp_gfm_file).unwrap();
    let (b_gfm, _) = KronHostBuilder::<DefaultSolver>::from_composite_case(
        &mut comp_gfm,
        SubstructurePolicy::DualKron,
    )
    .unwrap();
    let mut h_gfm = b_gfm.build();
    for &tid in &open_ties_gfm {
        h_gfm.set_tie_in_service(tid, false);
    }
    let (st_g0, r_g0) = h_gfm.step(&SimState::default(), &opts).unwrap();
    assert!(r_g0.diagnostics.converged);

    // Trip F02 head breaker (Line 22 -> tie_id = 1022, Bus 2 <-> Bus 26) -> seamless GFM islanding!
    h_gfm.set_tie_in_service(1022, false);
    let (st_g1, r_g1) = h_gfm.step(&st_g0, &opts).unwrap();
    assert!(r_g1.diagnostics.converged);
    let f02_iso = &r_g1.subgrids.iter().find(|(id, _)| *id == 2).unwrap().1;
    assert_eq!(f02_iso.status, SubdomainStatus::IslandedEnergized);
    assert_eq!(r_g1.diagnostics.symbolic_builds, 1);
    assert_eq!(f02_iso.diagnostics.symbolic_builds, 1);
    let f02_vmin = f02_iso
        .buses
        .iter()
        .map(|b| b.v_pu.norm())
        .fold(f64::INFINITY, f64::min);
    let f02_vmax = f02_iso
        .buses
        .iter()
        .map(|b| b.v_pu.norm())
        .fold(0.0_f64, f64::max);
    assert!(f02_vmin > 0.90 && f02_vmax < 1.10);

    // Reclose F02 head breaker -> seamless re-synchronization back to Interconnected (`symbolic_builds == 1`)!
    h_gfm.set_tie_in_service(1022, true);
    let (_, r_g2) = h_gfm.step(&st_g1, &opts).unwrap();
    assert!(r_g2.diagnostics.converged);
    let f02_re = &r_g2.subgrids.iter().find(|(id, _)| *id == 2).unwrap().1;
    assert_eq!(f02_re.status, SubdomainStatus::Interconnected);
    assert_eq!(r_g2.diagnostics.symbolic_builds, 1);
    assert_eq!(f02_re.diagnostics.symbolic_builds, 1);
    let reclose_err = r_g0
        .subgrids
        .iter()
        .find(|(id, _)| *id == 2)
        .unwrap()
        .1
        .buses
        .iter()
        .map(|b| (b.v_pu - f02_re.bus_voltage(b.bus).unwrap()).norm())
        .fold(0.0_f64, f64::max);
    println!(
        "  [4] F02 Head Trip (5.8 MW GFM BESS at Bus 119): status={:?}, Vm in [{f02_vmin:.4}, {f02_vmax:.4}] pu | Reclose err={reclose_err:.3e}, sym_builds=1",
        f02_iso.status
    );
    assert!(reclose_err < 1e-11);
}
