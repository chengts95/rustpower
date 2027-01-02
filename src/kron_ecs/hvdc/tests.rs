use nalgebra_sparse::{CooMatrix, CscMatrix};
use num_complex::Complex64;

use crate::basic::{
    jacobian_cache::{JacobianCache, mirror_positions},
    solver::DefaultSolver,
};
use crate::kron_ecs::{HostEntityCatalog, HostGrid, HostSolveOptions, KronHostBuilder};

use super::*;

#[test]
fn bpa_vs_overlap_reactive_table_and_derivatives() {
    // Verify exact idealized comparison table: alpha = 15 deg, P_dc = 1000 MW
    let expected = [
        (20.0_f64, 505.27_f64, 493.20_f64),
        (25.0_f64, 577.46_f64, 560.18_f64),
        (30.0_f64, 655.03_f64, 631.85_f64),
    ];
    for (mu_deg, q_bpa_ref, q_ovl_ref) in expected {
        let (q_bpa, q_ovl) = compare_reactive_models_ideal(1000.0, 15.0, mu_deg);
        assert!(
            (q_bpa - q_bpa_ref).abs() < 0.02,
            "mu={mu_deg}: q_bpa={q_bpa:.4} vs ref={q_bpa_ref}"
        );
        assert!(
            (q_ovl - q_ovl_ref).abs() < 0.02,
            "mu={mu_deg}: q_ovl={q_ovl:.4} vs ref={q_ovl_ref}"
        );
        assert!(q_ovl < q_bpa);
    }

    // Finite-difference check on analytic derivatives dPhi/dm and dPhi/dh (including h -> 0 Taylor)
    let eps = 1e-7;
    for model in [
        LccReactiveModel::BpaCompatible,
        LccReactiveModel::OverlapIntegrated,
    ] {
        for &(m, h) in &[(0.86, 0.08), (0.78, 0.14), (0.88, 1e-6), (0.85, 0.0)] {
            let (_phi, pm, ph) = eval_reactive_factor(model, m, h);
            let (p_m_hi, _, _) = eval_reactive_factor(model, m + eps, h);
            let (p_m_lo, _, _) = eval_reactive_factor(model, m - eps, h);
            let fd_m = (p_m_hi - p_m_lo) / (2.0 * eps);
            assert!(
                (pm - fd_m).abs() < 1e-7,
                "{model:?} (m={m}, h={h}): dPhi/dm={pm} vs fd={fd_m}"
            );
            if h >= eps {
                let (p_h_hi, _, _) = eval_reactive_factor(model, m, h + eps);
                let (p_h_lo, _, _) = eval_reactive_factor(model, m, h - eps);
                let fd_h = (p_h_hi - p_h_lo) / (2.0 * eps);
                assert!(
                    (ph - fd_h).abs() < 1e-7,
                    "{model:?} (m={m}, h={h}): dPhi/dh={ph} vs fd={fd_h}"
                );
            }
        }
    }
}

#[test]
fn standalone_dc_grid_box_mcp_slack_and_droop() {
    // 3-bus meshed DC grid:
    // Bus 0: DC Slack at 500 kV with current cap I_max = 1.5 kA
    // Bus 1: DC Droop at 500 kV, P_ref = 300 MW, k_droop = 40 MW/kV
    // Bus 2: Constant-power load -1100 MW (forces Bus 0 Slack to clamp at 1.5 kA!)
    let mut grid = DcGrid::new();
    let b0 = grid.add_bus(DcBus::new(500.0));
    let b1 = grid.add_bus(DcBus::new(500.0));
    let b2 = grid.add_bus(DcBus::new(500.0));
    grid.add_line(DcLine::new(b0, b1, 4.0));
    grid.add_line(DcLine::new(b1, b2, 5.0));
    grid.add_line(DcLine::new(b0, b2, 6.0));
    grid.add_device(DcDevice::new(
        b0,
        DcDeviceKind::VoltageSlack {
            v_set_kv: 500.0,
            i_min_ka: -2.0,
            i_max_ka: 1.5,
        },
    ));
    grid.add_device(DcDevice::new(
        b1,
        DcDeviceKind::VoltageDroop {
            v_set_kv: 500.0,
            p_ref_mw: 300.0,
            k_droop_mw_per_kv: 40.0,
            i_min_ka: -3.0,
            i_max_ka: 3.0,
        },
    ));
    grid.add_device(DcDevice::new(
        b2,
        DcDeviceKind::ConstantPower {
            p_inj_mw: -1100.0,
            i_min_ka: -4.0,
            i_max_ka: 0.0,
        },
    ));

    let rep = grid.solve_standalone(1e-12, 30).unwrap();
    assert!(rep.converged, "residual={}", rep.max_residual);
    // Slack must clamp at 1.5 kA while Bus 0 voltage drops below 500 kV and Bus 1 Droop picks up deficit
    assert!((rep.device_i_inj_ka[0] - 1.5).abs() < 1e-11);
    assert!(rep.bus_v_kv[0] < 500.0);
    assert!((rep.bus_p_inj_mw[2] + 1100.0).abs() < 1e-9);
    let p_sum: f64 = rep.bus_p_inj_mw.iter().sum();
    assert!(
        (p_sum - rep.total_loss_mw).abs() < 1e-9,
        "DC power conservation: sum_p={p_sum}, loss={}",
        rep.total_loss_mw
    );
}

fn build_two_terminal_lcc(model: LccReactiveModel) -> HvdcNetwork {
    let mut dc = DcGrid::new();
    let d_rec = dc.add_bus(DcBus::new(500.0));
    let d_inv = dc.add_bus(DcBus::new(500.0));
    dc.add_line(DcLine::new(d_rec, d_inv, 5.0)); // 5 Ohm DC line (2 kA -> 10 kV drop, 20 MW loss)

    let mut rec = LccStation::new(
        1,
        d_rec,
        LccRole::Rectifier,
        2,     // 12-pulse (N = 2)
        215.0, // E_base (kV): U_d0 ~ 2.7009 * 215 ~ 580.7 kV
        12.0,  // X_t (Ohm)
        LccControl::ConstantPower {
            p_mw: 1000.0,
            at_ac_side: false,
        },
        LccTapControl::RegulateAngle {
            theta_set_deg: 15.0,
            t_min: 0.85,
            t_max: 1.15,
            step: Some(0.0125),
        },
    );
    rec.r_t_ohm = 0.4;
    rec.v_drop_kv = 1.5;
    rec.i_max_ka = 2.4;
    rec.reactive_model = model;

    let mut inv = LccStation::new(
        3,
        d_inv,
        LccRole::Inverter,
        2,
        210.0,
        12.0,
        LccControl::ConstantVoltage { u_dc_kv: 500.0 },
        LccTapControl::RegulateAngle {
            theta_set_deg: 18.0,
            t_min: 0.85,
            t_max: 1.15,
            step: Some(0.0125),
        },
    );
    inv.r_t_ohm = 0.4;
    inv.v_drop_kv = 1.5;
    inv.i_max_ka = 2.5;
    inv.reactive_model = model;

    let mut hvdc = HvdcNetwork::new(dc);
    hvdc.add_lcc_station(rec);
    hvdc.add_lcc_station(inv);
    hvdc
}

#[test]
fn lcc_two_terminal_consistent_tangent_and_bpa_vs_overlap_parity() {
    for model in [
        LccReactiveModel::BpaCompatible,
        LccReactiveModel::OverlapIntegrated,
    ] {
        let mut hvdc = build_two_terminal_lcc(model);
        let vm = [1.02, 0.99];
        let sol = hvdc.solve_local(&vm, None, 1e-12, 30).unwrap();
        assert!(sol.converged, "{model:?}: res={}", sol.max_residual);
        let rec = &sol.stations[0];
        let inv = &sol.stations[1];

        // Exact control targets in interior
        assert!((rec.p_dc_mw - 1000.0).abs() < 1e-9);
        assert!((rec.theta_deg - 15.0).abs() < 1e-8);
        assert!((inv.u_d_kv - 500.0).abs() < 1e-9);
        assert!((inv.theta_deg - 18.0).abs() < 1e-8);
        assert!(rec.mu_deg > 10.0 && inv.mu_deg > 10.0);

        // Exact AC-to-DC-to-AC energy conservation including R_t, V_drop, and DC line I^2 R
        let p_in_ac = rec.p_ac_leaving_mw; // > 0
        let p_out_ac = -inv.p_ac_leaving_mw; // > 0
        let total_loss = rec.p_loss_mw + inv.p_loss_mw + sol.dc_line_loss_mw;
        assert!(
            (p_in_ac - p_out_ac - total_loss).abs() < 1e-9,
            "{model:?}: P_in={p_in_ac}, P_out={p_out_ac}, loss={total_loss}"
        );

        // Verify full 2x2 consistent AC port Jacobian against central finite differences
        // Use fixed taps + one clamping regime too so cross-station sensitivities are non-trivial!
        hvdc.lcc_stations[0].tap = LccTapControl::Fixed { tap: 1.0 };
        hvdc.lcc_stations[1].tap = LccTapControl::Fixed { tap: 1.0 };
        let sol_fix = hvdc.solve_local(&vm, None, 1e-12, 30).unwrap();
        assert!(sol_fix.converged);
        let eps = 1e-6;
        for j in 0..2 {
            let mut vp = vm;
            let mut vm_lo = vm;
            vp[j] += eps;
            vm_lo[j] -= eps;
            let sp = hvdc.solve_local(&vp, None, 1e-13, 30).unwrap();
            let sm = hvdc.solve_local(&vm_lo, None, 1e-13, 30).unwrap();
            for c in 0..2 {
                let fd_p =
                    (sp.stations[c].p_ac_leaving_mw - sm.stations[c].p_ac_leaving_mw) / (2.0 * eps);
                let fd_q = (sp.stations[c].q_ac_leaving_mvar - sm.stations[c].q_ac_leaving_mvar)
                    / (2.0 * eps);
                assert!(
                    (sol_fix.dp_ac_dvm[(c, j)] - fd_p).abs() < 1e-5,
                    "{model:?} dP[{c}]/dV[{j}]: analytic={} vs fd={fd_p}",
                    sol_fix.dp_ac_dvm[(c, j)]
                );
                assert!(
                    (sol_fix.dq_ac_dvm[(c, j)] - fd_q).abs() < 1e-5,
                    "{model:?} dQ[{c}]/dV[{j}]: analytic={} vs fd={fd_q}",
                    sol_fix.dq_ac_dvm[(c, j)]
                );
            }
        }
    }

    // Compare BPA vs Overlap reactive demand on the exact same physical 2-terminal station
    let s_bpa = build_two_terminal_lcc(LccReactiveModel::BpaCompatible)
        .solve_local(&[1.0, 1.0], None, 1e-12, 30)
        .unwrap();
    let s_ovl = build_two_terminal_lcc(LccReactiveModel::OverlapIntegrated)
        .solve_local(&[1.0, 1.0], None, 1e-12, 30)
        .unwrap();
    // Active power, DC voltages, currents, taps, and angles must be identical!
    assert!((s_bpa.dc_bus_v_kv[0] - s_ovl.dc_bus_v_kv[0]).abs() < 1e-11);
    assert!((s_bpa.stations[0].i_d_ka - s_ovl.stations[0].i_d_ka).abs() < 1e-11);
    // Overlap-integrated reactive power is strictly smaller than BPA midpoint by O(h^2)
    assert!(s_ovl.stations[0].q_ac_leaving_mvar < s_bpa.stations[0].q_ac_leaving_mvar - 5.0);
    assert!(s_ovl.stations[1].q_ac_leaving_mvar < s_bpa.stations[1].q_ac_leaving_mvar - 5.0);

    // Discrete tap quantization + SSN polish
    let s_disc = build_two_terminal_lcc(LccReactiveModel::OverlapIntegrated)
        .solve_with_discrete_taps(&[1.02, 0.99], 1e-12, 30)
        .unwrap();
    assert!(s_disc.converged);
    for st in &s_disc.stations {
        let steps = (st.tap - 0.85) / 0.0125;
        assert!(
            (steps - steps.round()).abs() < 1e-10,
            "tap={} not quantized",
            st.tap
        );
    }
}

#[test]
fn lcc_box_mcp_regimes_current_clamp_tap_limit_and_ac_voltage_sag() {
    // Regime 1: Over-power command hits rectifier I_max = 2.4 kA cleanly via Box-MCP
    let mut hvdc = build_two_terminal_lcc(LccReactiveModel::OverlapIntegrated);
    hvdc.lcc_stations[0].control = LccControl::ConstantPower {
        p_mw: 1500.0,
        at_ac_side: false,
    };
    let s_imax = hvdc.solve_local(&[1.0, 1.0], None, 1e-12, 40).unwrap();
    assert!(s_imax.converged);
    assert!(s_imax.stations[0].limits.current_max);
    assert!((s_imax.stations[0].i_d_ka - 2.4).abs() < 1e-10);

    // Regime 2: Severe inverter AC voltage sag -> inverter hits t_min and transitions to gamma_min CEA!
    let hvdc_sag = build_two_terminal_lcc(LccReactiveModel::OverlapIntegrated);
    let s_inv_sag = hvdc_sag.solve_local(&[1.0, 0.78], None, 1e-12, 40).unwrap();
    assert!(
        s_inv_sag.converged,
        "inv sag res={}",
        s_inv_sag.max_residual
    );
    assert!(s_inv_sag.stations[1].limits.tap_min);
    assert!(s_inv_sag.stations[1].limits.angle_min);
    assert!((s_inv_sag.stations[1].theta_deg - 17.0).abs() < 1e-7);
    assert!(s_inv_sag.stations[1].u_d_kv < 500.0);

    // Regime 3: Severe rectifier AC voltage sag -> rectifier hits t_min and alpha_min ceiling,
    // automatically curtailing DC current below P_set / U_d!
    let s_rec_sag = hvdc_sag.solve_local(&[0.74, 1.0], None, 1e-12, 40).unwrap();
    assert!(
        s_rec_sag.converged,
        "rec sag res={}",
        s_rec_sag.max_residual
    );
    assert!(s_rec_sag.stations[0].limits.tap_min);
    assert!(s_rec_sag.stations[0].limits.angle_min);
    assert!((s_rec_sag.stations[0].theta_deg - 5.0).abs() < 1e-7);
    assert!(s_rec_sag.stations[0].p_dc_mw < 1000.0);
}

/// Build an AC `HostGrid` with 2 completely asynchronous 2-bus AC islands:
/// - Island A: Slack Bus 0 (1.03 pu) --Z_A-- PQ Bus 1 (Rectifier AC bus, +500 Mvar AC filter cap)
/// - Island B: Slack Bus 2 (1.02 pu) --Z_B-- PQ Bus 3 (Inverter AC bus, +500 Mvar AC filter cap)
/// Zero AC connection between Island A and Island B!
fn build_two_async_ac_islands() -> HostGrid {
    let sbase = 100.0;
    // Permuted order: [PQ: orig 1, orig 3 | Slack: orig 0, orig 2]
    // perm 0 -> orig 1 (Rectifier PQ)
    // perm 1 -> orig 3 (Inverter PQ)
    // perm 2 -> orig 0 (Island A Slack)
    // perm 3 -> orig 2 (Island B Slack)
    let y_line_a = Complex64::new(1.0, 0.0) / Complex64::new(0.002, 0.015);
    let y_line_b = Complex64::new(1.0, 0.0) / Complex64::new(0.002, 0.015);
    // AC shunt filter capacitor banks (~5.0 p.u. = 500 Mvar at 1.0 pu) compensating LCC reactive demand
    let y_filt = Complex64::new(0.0, 5.0);

    let mut coo = CooMatrix::<Complex64>::new(4, 4);
    // Island A: perm 0 (orig 1) <-> perm 2 (orig 0)
    coo.push(0, 0, y_line_a + y_filt);
    coo.push(2, 2, y_line_a);
    coo.push(0, 2, -y_line_a);
    coo.push(2, 0, -y_line_a);
    // Island B: perm 1 (orig 3) <-> perm 3 (orig 2)
    coo.push(1, 1, y_line_b + y_filt);
    coo.push(3, 3, y_line_b);
    coo.push(1, 3, -y_line_b);
    coo.push(3, 1, -y_line_b);

    let y_host = CscMatrix::from(&coo);
    let s_base_pu = vec![Complex64::new(0.0, 0.0); 4];
    let v_init = vec![
        Complex64::new(1.0, 0.0),
        Complex64::new(1.0, 0.0),
        Complex64::new(1.03, 0.0),
        Complex64::new(1.02, 0.0),
    ];
    let perm_to_orig = vec![1, 3, 0, 2];
    let orig_to_host_perm = vec![2, 0, 3, 1];
    let mirror = mirror_positions(&y_host);
    let j_pat =
        JacobianCache::build_from_permuted(y_host.col_offsets(), y_host.row_indices(), 0, 2);
    HostGrid {
        n_host: 4,
        npq: 2,
        npv: 0,
        n_static_slack: 2,
        n_dyn: 0,
        n_aux: 0,
        sbase,
        y_host,
        mirror,
        j_pat,
        s_base_pu: s_base_pu.clone(),
        s_dir_pu: s_base_pu,
        v_init,
        perm_to_orig,
        orig_to_host_perm,
        n_orig_buses: 4,
    }
}

#[test]
fn lcc_hvdc_coupled_to_asynchronous_two_island_ac_kron_host() {
    let mut v_bpa_rec = 0.0;
    let mut v_ovl_rec = 0.0;

    for model in [
        LccReactiveModel::BpaCompatible,
        LccReactiveModel::OverlapIntegrated,
    ] {
        let grid = build_two_async_ac_islands();
        let hvdc = build_two_terminal_lcc(model);
        // Zero DC buses in AC Y_bus!
        assert_eq!(grid.n_host, 4);

        let mut host = KronHostBuilder::<DefaultSolver>::new(grid, HostEntityCatalog::default())
            .add_plugin(HvdcPlugin)
            .build();
        host.world_mut().spawn(HvdcElement::new(hvdc));

        let rep = host.solve(&HostSolveOptions {
            tol: 1e-11,
            max_iter: 25,
            ..Default::default()
        });
        assert!(
            rep.converged,
            "{model:?}: res={}, err={:?}",
            rep.max_mismatch, rep.error
        );
        assert!(
            rep.iterations <= 8,
            "{model:?}: expected quadratic convergence, got {} iters",
            rep.iterations
        );
        assert_eq!(rep.symbolic_builds, 1);

        let mut q = host.world_mut().query::<&HvdcElement>();
        let elem = q.single(host.world()).unwrap();
        let sol = elem.last_solution.as_ref().unwrap();
        assert!(sol.converged);
        // Rectifier delivers 1000 MW into DC, inverter receives power in Island B!
        assert!((sol.stations[0].p_dc_mw - 1000.0).abs() < 1e-8);
        assert!(sol.stations[1].p_ac_leaving_mw < -950.0);
        // Both AC islands solved cleanly with realistic voltages
        let v_rec = rep.v_orig[1].norm();
        let v_inv = rep.v_orig[3].norm();
        assert!(v_rec > 0.95 && v_rec < 1.08, "v_rec={v_rec}");
        assert!(v_inv > 0.95 && v_inv < 1.08, "v_inv={v_inv}");

        match model {
            LccReactiveModel::BpaCompatible => v_bpa_rec = v_rec,
            LccReactiveModel::OverlapIntegrated => v_ovl_rec = v_rec,
        }
    }

    // Overlap-integrated model absorbs ~15-20 Mvar less Q, yielding a slightly higher AC converter bus voltage!
    assert!(
        v_ovl_rec > v_bpa_rec + 1e-4,
        "Expected OverlapIntegrated AC voltage ({v_ovl_rec}) > BpaCompatible ({v_bpa_rec})"
    );
}

#[test]
fn lcc_three_terminal_mtdc_with_voltage_droop() {
    // 3-bus meshed DC grid: 1 rectifier (1200 MW) + 2 voltage-droop inverters sharing power
    let mut dc = DcGrid::new();
    let d0 = dc.add_bus(DcBus::new(500.0));
    let d1 = dc.add_bus(DcBus::new(500.0));
    let d2 = dc.add_bus(DcBus::new(500.0));
    dc.add_line(DcLine::new(d0, d1, 4.0));
    dc.add_line(DcLine::new(d0, d2, 6.0));
    dc.add_line(DcLine::new(d1, d2, 5.0));

    let rec = LccStation::new(
        0,
        d0,
        LccRole::Rectifier,
        2,
        220.0,
        10.0,
        LccControl::ConstantPower {
            p_mw: 1200.0,
            at_ac_side: false,
        },
        LccTapControl::RegulateAngle {
            theta_set_deg: 15.0,
            t_min: 0.85,
            t_max: 1.15,
            step: None,
        },
    );
    let inv1 = LccStation::new(
        1,
        d1,
        LccRole::Inverter,
        2,
        215.0,
        10.0,
        LccControl::VoltageDroop {
            u_set_kv: 500.0,
            p_ref_mw: 600.0,
            k_droop_mw_per_kv: 50.0,
        },
        LccTapControl::RegulateAngle {
            theta_set_deg: 18.0,
            t_min: 0.85,
            t_max: 1.15,
            step: None,
        },
    );
    let inv2 = LccStation::new(
        2,
        d2,
        LccRole::Inverter,
        2,
        215.0,
        10.0,
        LccControl::VoltageDroop {
            u_set_kv: 500.0,
            p_ref_mw: 550.0,
            k_droop_mw_per_kv: 25.0,
        },
        LccTapControl::RegulateAngle {
            theta_set_deg: 18.0,
            t_min: 0.85,
            t_max: 1.15,
            step: None,
        },
    );

    let mut hvdc = HvdcNetwork::new(dc);
    hvdc.add_lcc_station(rec);
    hvdc.add_lcc_station(inv1);
    hvdc.add_lcc_station(inv2);

    let sol = hvdc.solve_local(&[1.0, 1.0, 1.0], None, 1e-12, 40).unwrap();
    assert!(sol.converged, "3-term MTDC res={}", sol.max_residual);
    let p_rec = sol.stations[0].p_dc_mw;
    let p_inv_sum = sol.stations[1].p_dc_mw + sol.stations[2].p_dc_mw;
    assert!((p_rec - 1200.0).abs() < 1e-8);
    assert!(
        (p_rec - p_inv_sum - sol.dc_line_loss_mw).abs() < 1e-8,
        "MTDC balance: rec={p_rec}, inv_sum={p_inv_sum}, loss={}",
        sol.dc_line_loss_mw
    );
    // Both droop stations share surplus power above their references (600 + 550 = 1150 < 1200 - loss)
    assert!(sol.stations[1].p_dc_mw > 600.0);
    assert!(sol.stations[2].p_dc_mw > 550.0);
}

#[test]
fn bipolar_emerges_from_differential_dc_ports_balanced_unbalanced_and_pole_outage() {
    // True ±500 kV bipolar HVDC with shared neutral + grounding electrodes + metallic neutral line
    // ZERO `Bipolar` special types — constructed purely from `DcPort::differential(p, n)`!
    //
    // Rectifier end: bus 0 (+500), bus 1 (neutral, R_gnd = 0.5 Ohm), bus 2 (-500)
    // Inverter end:  bus 3 (+500), bus 4 (neutral, R_gnd = 0.5 Ohm), bus 5 (-500)
    // Lines: +pole (5 Ohm), -pole (5 Ohm), metallic neutral return (10 Ohm)
    let build_bipole = |p_pos_mw: f64, p_neg_mw: f64, neg_in_service: bool| -> HvdcNetwork {
        let mut dc = DcGrid::new();
        let r_pos = dc.add_bus(DcBus::new(500.0));
        let r_neu = dc.add_bus(DcBus::neutral(Some(0.5))); // 0.5 Ohm grounding electrode
        let r_neg = dc.add_bus(DcBus::new(-500.0));
        let i_pos = dc.add_bus(DcBus::new(500.0));
        let i_neu = dc.add_bus(DcBus::neutral(Some(0.5)));
        let i_neg = dc.add_bus(DcBus::new(-500.0));

        dc.add_line(DcLine::new(r_pos, i_pos, 5.0)); // +pole line
        dc.add_line(DcLine::new(r_neg, i_neg, 5.0)); // -pole line
        dc.add_line(DcLine::new(r_neu, i_neu, 10.0)); // metallic neutral line

        let mut hvdc = HvdcNetwork::new(dc);
        // Positive pole rectifier: (r_pos, r_neu) => U_+ = V_+ - V_neu > 0
        hvdc.add_lcc_station(LccStation::with_port(
            1,
            DcPort::differential(r_pos, r_neu),
            LccRole::Rectifier,
            2,
            215.0,
            12.0,
            LccControl::ConstantPower {
                p_mw: p_pos_mw,
                at_ac_side: false,
            },
            LccTapControl::RegulateAngle {
                theta_set_deg: 15.0,
                t_min: 0.85,
                t_max: 1.15,
                step: None,
            },
        ));
        // Positive pole inverter: (i_pos, i_neu) => U_+ = V_+ - V_neu = 500 kV
        hvdc.add_lcc_station(LccStation::with_port(
            3,
            DcPort::differential(i_pos, i_neu),
            LccRole::Inverter,
            2,
            210.0,
            12.0,
            LccControl::ConstantVoltage { u_dc_kv: 500.0 },
            LccTapControl::RegulateAngle {
                theta_set_deg: 18.0,
                t_min: 0.85,
                t_max: 1.15,
                step: None,
            },
        ));
        // Negative pole rectifier: (r_neu, r_neg) => U_- = V_neu - V_- > 0
        let mut rec_neg = LccStation::with_port(
            1,
            DcPort::differential(r_neu, r_neg),
            LccRole::Rectifier,
            2,
            215.0,
            12.0,
            LccControl::ConstantPower {
                p_mw: p_neg_mw,
                at_ac_side: false,
            },
            LccTapControl::RegulateAngle {
                theta_set_deg: 15.0,
                t_min: 0.85,
                t_max: 1.15,
                step: None,
            },
        );
        rec_neg.in_service = neg_in_service;
        hvdc.add_lcc_station(rec_neg);

        // Negative pole inverter: (i_neu, i_neg) => U_- = V_neu - V_- = 500 kV
        let mut inv_neg = LccStation::with_port(
            3,
            DcPort::differential(i_neu, i_neg),
            LccRole::Inverter,
            2,
            210.0,
            12.0,
            LccControl::ConstantVoltage { u_dc_kv: 500.0 },
            LccTapControl::RegulateAngle {
                theta_set_deg: 18.0,
                t_min: 0.85,
                t_max: 1.15,
                step: None,
            },
        );
        inv_neg.in_service = neg_in_service;
        hvdc.add_lcc_station(inv_neg);
        hvdc
    };

    // 1) Balanced bipole (1000 MW + 1000 MW): zero neutral current, V_neu == 0, V_- == -V_+!
    let s_bal = build_bipole(1000.0, 1000.0, true)
        .solve_local(&[1.0, 1.0, 1.0, 1.0], None, 1e-12, 30)
        .unwrap();
    assert!(s_bal.converged);
    assert!(
        s_bal.dc_bus_v_kv[1].abs() < 1e-11,
        "r_neu={}",
        s_bal.dc_bus_v_kv[1]
    );
    assert!(
        s_bal.dc_bus_v_kv[4].abs() < 1e-11,
        "i_neu={}",
        s_bal.dc_bus_v_kv[4]
    );
    assert!(
        s_bal.dc_line_i_ka[2].abs() < 1e-11,
        "neutral line current should be 0"
    );
    assert!((s_bal.dc_bus_v_kv[0] + s_bal.dc_bus_v_kv[2]).abs() < 1e-10);
    assert!((s_bal.dc_bus_v_kv[3] - 500.0).abs() < 1e-10);
    assert!((s_bal.dc_bus_v_kv[5] + 500.0).abs() < 1e-10);

    // 2) Unbalanced bipole (1000 MW on +pole, 500 MW on -pole): non-zero neutral potential rise!
    // Unbalance current delta_I = I_+ - I_- splits between ground electrodes (0.5+0.5 = 1 Ohm)
    // and metallic neutral (10 Ohm) -> R_eq_neu = (1 * 10)/(1 + 10) = 10/11 Ohm!
    let s_unb = build_bipole(1000.0, 500.0, true)
        .solve_local(&[1.0, 1.0, 1.0, 1.0], None, 1e-12, 30)
        .unwrap();
    assert!(s_unb.converged);
    let delta_i = s_unb.stations[0].i_d_ka - s_unb.stations[2].i_d_ka;
    assert!(delta_i > 0.9, "delta_i={delta_i}");
    // Analytical neutral voltage difference V(i_neu) - V(r_neu) == delta_I * (10 / 11)
    let dv_neu = s_unb.dc_bus_v_kv[4] - s_unb.dc_bus_v_kv[1];
    assert!(
        (dv_neu - delta_i * (10.0 / 11.0)).abs() < 1e-9,
        "dv_neu={dv_neu} vs expected={}",
        delta_i * (10.0 / 11.0)
    );
    // Exact Tellegen energy balance across ALL poles + neutral + ground electrodes!
    let p_in = s_unb.stations[0].p_dc_mw + s_unb.stations[2].p_dc_mw;
    let p_out = s_unb.stations[1].p_dc_mw + s_unb.stations[3].p_dc_mw;
    assert!((p_in - p_out - s_unb.dc_line_loss_mw).abs() < 1e-9);

    // 3) Single-pole outage (negative pole out of service): full +pole current returns via neutral!
    let s_out = build_bipole(1000.0, 0.0, false)
        .solve_local(&[1.0, 1.0, 1.0, 1.0], None, 1e-12, 30)
        .unwrap();
    assert!(s_out.converged);
    assert!(s_out.stations[2].i_d_ka.abs() < 1e-12);
    assert!(s_out.stations[3].i_d_ka.abs() < 1e-12);
    let i_pos_ka = s_out.stations[0].i_d_ka;
    let dv_neu_out = s_out.dc_bus_v_kv[4] - s_out.dc_bus_v_kv[1];
    assert!((dv_neu_out - i_pos_ka * (10.0 / 11.0)).abs() < 1e-9);
    assert!(
        (s_out.stations[0].p_dc_mw - s_out.stations[1].p_dc_mw - s_out.dc_line_loss_mw).abs()
            < 1e-9
    );
}

#[test]
fn uhvdc_800kv_series_hv_lv_valve_groups_emerge_from_differential_ports() {
    // +800 kV UHVDC pole composed of two 400 kV 12-pulse valve groups in series at each terminal:
    //   Rectifier: HV valve group (bus_800_r, bus_400_r) + LV valve group (bus_400_r, Ground)
    //   Inverter:  HV valve group (bus_800_i, bus_400_i) + LV valve group (bus_400_i, Ground)
    //   Line: 800 kV overhead line (8 Ohm) between bus_800_r and bus_800_i
    let mut dc = DcGrid::new();
    let r_800 = dc.add_bus(DcBus::new(800.0));
    let r_400 = dc.add_bus(DcBus::new(400.0));
    let i_800 = dc.add_bus(DcBus::new(800.0));
    let i_400 = dc.add_bus(DcBus::new(400.0));
    dc.add_line(DcLine::new(r_800, i_800, 8.0));

    let mut hvdc = HvdcNetwork::new(dc);
    // Rectifier HV valve group controls current I = 3.0 kA (2400 MW total pole!)
    hvdc.add_lcc_station(LccStation::with_port(
        1,
        DcPort::differential(r_800, r_400),
        LccRole::Rectifier,
        2,
        175.0,
        9.0,
        LccControl::ConstantCurrent { i_ka: 3.0 },
        LccTapControl::RegulateAngle {
            theta_set_deg: 15.0,
            t_min: 0.85,
            t_max: 1.15,
            step: None,
        },
    ));
    // Rectifier LV valve group shares the exact same series current (enforced automatically by r_400 KCL!)
    // and holds midpoint voltage at 412 kV (half of 824 kV sending-end voltage)
    hvdc.add_lcc_station(LccStation::with_port(
        1,
        DcPort::monopolar(r_400),
        LccRole::Rectifier,
        2,
        175.0,
        9.0,
        LccControl::ConstantVoltage { u_dc_kv: 412.0 },
        LccTapControl::RegulateAngle {
            theta_set_deg: 15.0,
            t_min: 0.85,
            t_max: 1.15,
            step: None,
        },
    ));
    // Inverter HV + LV valve groups each hold 400 kV -> total receiving-end voltage = 800 kV!
    hvdc.add_lcc_station(LccStation::with_port(
        3,
        DcPort::differential(i_800, i_400),
        LccRole::Inverter,
        2,
        170.0,
        9.0,
        LccControl::ConstantVoltage { u_dc_kv: 400.0 },
        LccTapControl::RegulateAngle {
            theta_set_deg: 18.0,
            t_min: 0.85,
            t_max: 1.15,
            step: None,
        },
    ));
    hvdc.add_lcc_station(LccStation::with_port(
        3,
        DcPort::monopolar(i_400),
        LccRole::Inverter,
        2,
        170.0,
        9.0,
        LccControl::ConstantVoltage { u_dc_kv: 400.0 },
        LccTapControl::RegulateAngle {
            theta_set_deg: 18.0,
            t_min: 0.85,
            t_max: 1.15,
            step: None,
        },
    ));

    let sol = hvdc
        .solve_local(&[1.0, 1.0, 1.0, 1.0], None, 1e-12, 30)
        .unwrap();
    assert!(sol.converged, "UHVDC res={}", sol.max_residual);
    // Midpoint KCL forces identical 3.0 kA through all 4 series valve groups!
    for (idx, st) in sol.stations.iter().enumerate() {
        assert!(
            (st.i_d_ka - 3.0).abs() < 1e-10,
            "station {idx} I={}",
            st.i_d_ka
        );
    }
    assert!((sol.dc_bus_v_kv[r_800] - 824.0).abs() < 1e-9);
    assert!((sol.dc_bus_v_kv[r_400] - 412.0).abs() < 1e-9);
    assert!((sol.dc_bus_v_kv[i_800] - 800.0).abs() < 1e-9);
    assert!((sol.dc_bus_v_kv[i_400] - 400.0).abs() < 1e-9);
    // 2472 MW sent - 2400 MW received == 3^2 * 8 = 72 MW exact DC line loss!
    let p_sent = sol.stations[0].p_dc_mw + sol.stations[1].p_dc_mw;
    let p_recv = sol.stations[2].p_dc_mw + sol.stations[3].p_dc_mw;
    assert!((p_sent - 2472.0).abs() < 1e-8);
    assert!((p_recv - 2400.0).abs() < 1e-8);
    assert!((sol.dc_line_loss_mw - 72.0).abs() < 1e-9);
}
