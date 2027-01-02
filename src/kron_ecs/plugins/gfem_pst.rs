//! Standalone GFEM Phase-Shifting Transformer (PST) plugin (`GfemPstPlugin`).
//!
//! Architecture (`Y_base` in immutable `y_host` + dynamic `Delta_Y(shift)` in GFEM):
//! - Regular passive transformers remain untouched in `HostGrid::y_host`.
//! - A [`GfemPst`] entity overlays an existing baseline transformer (`y_base_pu`, already in
//!   `y_host`) or stands alone (`y_base_pu = 0`) and stamps only `Delta_Y = Y(shift) - Y_base`
//!   into Channel A (`PortStampTable`) and Channel B (`BorderTable`).
//! - Supports:
//!   1. [`PstControlMode::FixedShift`]: fixed phase-shift angle (zero extra control DOFs).
//!   2. [`PstControlMode::ActivePowerFlow`]: continuous Box-MCP active-power flow regulation
//!      `P_from = P_set` with angle limits `[shift_min_deg, shift_max_deg]` solved in ONE
//!      unified SSN solve via exact analytical derivatives `d(S_i, S_j)/d(shift)`.

use bevy_app::{App, Plugin};
use bevy_ecs::prelude::*;
use num_complex::Complex64;

use crate::basic::ecs::elements::TransformerDevice;

use super::super::{
    contract::{
        BorderHandle, BorderTable, DofOwnershipTable, HostGrid, HostState, PortStampTable, PostSet,
        PreSet, SolverPost, SolverPre, SolverReset, SolverRollback, SolverSaveCheckpoint,
        SolverValidate, ValidateSet,
    },
    math::{TwoPortAdmittance, TwoPortLinearization},
};
use super::delta_branch::{
    DELTA_BRANCH_EPS, build_two_port_control_column, emit_delta_branch_channel_b,
    max_abs_two_port_y, stamp_delta_branch_channel_a, sub_two_port_y, two_port_from_transformer,
};

/// Maximum phase-shift step per Newton iteration (radians, ~20 degrees) for robust damping.
const PST_MAX_STEP_RAD: f64 = 0.35;

/// Operating mode of a [`GfemPst`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PstControlMode {
    /// Fixed phase-shift angle in degrees (no control DOF; pure `Delta_Y` stamp).
    FixedShift { shift_deg: f64 },
    /// Regulate active power leaving `from_bus` (`P_from = p_set_mw`) subject to
    /// `shift_deg in [shift_min_deg, shift_max_deg]` via Box-MCP complementarity in SSN.
    ActivePowerFlow {
        p_set_mw: f64,
        shift_min_deg: f64,
        shift_max_deg: f64,
        /// Box-MCP complementarity weight `rho > 0` (rad / p.u.). Default `1.0`.
        rho: f64,
    },
}

/// Active clamping regime of a [`GfemPst`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PstClampStatus {
    #[default]
    Fixed,
    Regulating,
    AtMin,
    AtMax,
}

/// Static GFEM Phase-Shifting Transformer configuration component (`Case`-side).
#[derive(Component, Clone, Debug)]
pub struct GfemPst {
    /// Original bus index of the HV (`from`) terminal.
    pub from_bus: usize,
    /// Original bus index of the LV (`to`) terminal.
    pub to_bus: usize,
    pub in_service: bool,
    /// Physical transformer nameplate & impedance parameters (reuses `closed_transformer_patch`).
    pub base_device: TransformerDevice,
    /// Baseline `2 x 2` admittance (p.u. on `grid.sbase`) already present in `HostGrid::y_host`.
    /// Set to `TwoPortAdmittance::default()` (zeros) if the transformer is NOT in `y_host`.
    pub y_base_pu: TwoPortAdmittance,
    pub mode: PstControlMode,
}

impl GfemPst {
    /// Construct a GFEM PST overlaying a baseline transformer already stamped in `HostGrid::y_host`
    /// at `base_device`'s initial shift angle.
    pub fn overlaying_host_transformer(
        from_bus: usize,
        to_bus: usize,
        base_device: TransformerDevice,
        sbase: f64,
        mode: PstControlMode,
    ) -> Self {
        let y_base_pu = two_port_from_transformer(&base_device, sbase);
        Self {
            from_bus,
            to_bus,
            in_service: true,
            base_device,
            y_base_pu,
            mode,
        }
    }

    /// Construct a standalone GFEM PST NOT present in `HostGrid::y_host` (`y_base_pu = 0`).
    pub fn standalone(
        from_bus: usize,
        to_bus: usize,
        base_device: TransformerDevice,
        mode: PstControlMode,
    ) -> Self {
        Self {
            from_bus,
            to_bus,
            in_service: true,
            base_device,
            y_base_pu: TwoPortAdmittance::default(),
            mode,
        }
    }

    /// Evaluate the exact system per-unit `2 x 2` admittance at an explicit phase shift `shift_deg`
    /// (preserving `base_device`'s tap ratio and LV `z_scale`).
    pub fn y_at_shift(&self, shift_deg: f64, sbase: f64) -> TwoPortAdmittance {
        let mut dev = self.base_device.clone();
        dev.shift_degree = shift_deg;
        if let Some(ref mut tap) = dev.tap {
            tap.step_degree = Some(0.0);
        }
        two_port_from_transformer(&dev, sbase)
    }
}

/// Mutable ECS state component (`State`-side memory) for a [`GfemPst`].
#[derive(Component, Clone, Debug, Default)]
pub struct PstState {
    /// Current active phase shift angle in degrees.
    pub shift_deg: f64,
    /// Committed / initial phase shift angle in degrees (persisted state memory).
    pub committed_shift_deg: f64,
    /// Active clamping status from the latest evaluation.
    pub status: PstClampStatus,
    /// Total active power leaving `from_bus` into the PST (MW).
    pub last_p_from_mw: f64,
    /// Total reactive power leaving `from_bus` into the PST (Mvar).
    pub last_q_from_mvar: f64,
    /// Total active power leaving `to_bus` into the PST (MW).
    pub last_p_to_mw: f64,
    /// Total reactive power leaving `to_bus` into the PST (Mvar).
    pub last_q_to_mvar: f64,

    // Per-iteration cached linearization shared across PreSet::Condense1Port -> EmitBorders -> Post.
    last_perm_from: usize,
    last_perm_to: usize,
    last_has_delta: bool,
    last_lin_act: TwoPortLinearization,
    last_lin_delta: TwoPortLinearization,
    last_c_sg_act: Complex64,
    control_handle: Option<BorderHandle>,
    checkpoint_shift_deg: f64,
}

impl PstState {
    /// Create a new [`PstState`] initialized at `initial_shift_deg`.
    pub fn new(initial_shift_deg: f64) -> Self {
        Self {
            shift_deg: initial_shift_deg,
            committed_shift_deg: initial_shift_deg,
            checkpoint_shift_deg: initial_shift_deg,
            ..Default::default()
        }
    }
}

/// Bevy plugin registering standalone GFEM Phase-Shifting Transformers on [`super::super::KronHost`].
#[derive(Default)]
pub struct GfemPstPlugin;

impl Plugin for GfemPstPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(
            SolverValidate,
            pst_claim_dofs_system.in_set(ValidateSet::ClaimDofs),
        )
        .add_systems(SolverReset, pst_reset_system)
        .add_systems(SolverSaveCheckpoint, pst_save_checkpoint_system)
        .add_systems(SolverRollback, pst_rollback_system)
        .add_systems(
            SolverPre,
            (
                pst_condense_channel_a_system.in_set(PreSet::Condense1Port),
                pst_emit_channel_b_system.in_set(PreSet::EmitBorders),
            ),
        )
        .add_systems(
            SolverPost,
            (
                pst_compute_damping_system.in_set(PostSet::ComputeDamping),
                pst_apply_updates_system.in_set(PostSet::ApplyUpdates),
            ),
        );
    }
}

fn pst_claim_dofs_system(mut dofs: ResMut<DofOwnershipTable>, q: Query<&GfemPst>) {
    for pst in q.iter() {
        if !pst.in_service {
            continue;
        }
        if pst.from_bus < dofs.bits.len() {
            dofs.set(pst.from_bus, DofOwnershipTable::EXTERNAL_PORT);
        }
        if pst.to_bus < dofs.bits.len() {
            dofs.set(pst.to_bus, DofOwnershipTable::EXTERNAL_PORT);
        }
    }
}

fn pst_reset_system(mut q: Query<(&GfemPst, &mut PstState)>) {
    for (pst, mut st) in q.iter_mut() {
        st.shift_deg = match pst.mode {
            PstControlMode::FixedShift { shift_deg } => shift_deg,
            PstControlMode::ActivePowerFlow {
                shift_min_deg,
                shift_max_deg,
                ..
            } => st.committed_shift_deg.clamp(shift_min_deg, shift_max_deg),
        };
        st.control_handle = None;
    }
}

fn pst_save_checkpoint_system(mut q: Query<&mut PstState>) {
    for mut st in q.iter_mut() {
        st.checkpoint_shift_deg = st.shift_deg;
    }
}

fn pst_rollback_system(mut q: Query<&mut PstState>) {
    for mut st in q.iter_mut() {
        st.shift_deg = st.checkpoint_shift_deg;
        st.control_handle = None;
    }
}

fn pst_condense_channel_a_system(
    grid: Res<HostGrid>,
    mut host_state: ResMut<HostState>,
    mut ports: ResMut<PortStampTable>,
    mut q: Query<(&GfemPst, &mut PstState)>,
) {
    let sbase = grid.sbase.max(1e-12);
    for (pst, mut st) in q.iter_mut() {
        st.last_has_delta = false;
        st.control_handle = None;
        if !pst.in_service {
            continue;
        }
        let p_i = grid
            .orig_to_host_perm
            .get(pst.from_bus)
            .copied()
            .unwrap_or(usize::MAX);
        let p_j = grid
            .orig_to_host_perm
            .get(pst.to_bus)
            .copied()
            .unwrap_or(usize::MAX);
        if p_i >= grid.n_host || p_j >= grid.n_host {
            host_state.last_error = Some(format!(
                "GfemPst buses ({}, {}) not found in HostGrid",
                pst.from_bus, pst.to_bus
            ));
            return;
        }

        if let PstControlMode::FixedShift { shift_deg } = pst.mode {
            st.shift_deg = shift_deg;
            st.status = PstClampStatus::Fixed;
        }

        let y_act = pst.y_at_shift(st.shift_deg, sbase);
        let dy = sub_two_port_y(y_act, pst.y_base_pu);

        let v_i = host_state.v[p_i];
        let vm_i = host_state.v_m[p_i];
        let inv_vi = host_state.inv_vmag[p_i];
        let v_j = host_state.v[p_j];
        let vm_j = host_state.v_m[p_j];
        let inv_vj = host_state.inv_vmag[p_j];

        let lin_act = y_act.linearize(v_i, vm_i, inv_vi, v_j, vm_j, inv_vj);
        st.last_p_from_mw = lin_act.s_g.re * sbase;
        st.last_q_from_mvar = lin_act.s_g.im * sbase;
        st.last_p_to_mw = lin_act.s_s.re * sbase;
        st.last_q_to_mvar = lin_act.s_s.im * sbase;
        st.last_perm_from = p_i;
        st.last_perm_to = p_j;
        st.last_lin_act = lin_act;
        st.last_c_sg_act = v_j * (y_act.y_sg * v_i).conj();

        if max_abs_two_port_y(dy) > DELTA_BRANCH_EPS {
            let lin_delta = dy.linearize(v_i, vm_i, inv_vi, v_j, vm_j, inv_vj);
            stamp_delta_branch_channel_a(&mut ports, p_i, p_j, &lin_delta);
            st.last_lin_delta = lin_delta;
            st.last_has_delta = true;
        }
    }
}

fn pst_emit_channel_b_system(
    grid: Res<HostGrid>,
    ports: Res<PortStampTable>,
    mut border: ResMut<BorderTable>,
    mut q: Query<(&GfemPst, &mut PstState)>,
) {
    let sbase = grid.sbase.max(1e-12);
    let n_active = grid.n_active();
    let npq = grid.npq;

    for (pst, mut st) in q.iter_mut() {
        if !pst.in_service {
            continue;
        }
        let p_i = st.last_perm_from;
        let p_j = st.last_perm_to;

        // 1. Off-diagonal `2 x 2` blocks of `Delta_Y`.
        if st.last_has_delta {
            emit_delta_branch_channel_b(&grid, &ports, &mut border, p_i, p_j, &st.last_lin_delta);
        }

        // 2. Active-power Box-MCP control border (1 scalar DOF `u = Delta shift_rad`).
        let PstControlMode::ActivePowerFlow {
            p_set_mw,
            shift_min_deg,
            shift_max_deg,
            rho,
        } = pst.mode
        else {
            continue;
        };

        let rho = rho.max(1e-6);
        let phi = st.shift_deg.to_radians();
        let phi_min = shift_min_deg.min(shift_max_deg).to_radians();
        let phi_max = shift_min_deg.max(shift_max_deg).to_radians();
        let p_from_pu = st.last_lin_act.s_g.re;
        let p_set_pu = p_set_mw / sbase;

        // Exact analytical derivatives of total active branch injections w.r.t. shift_rad:
        // dS_i/dphi = -j * c_gs_act, dS_j/dphi = +j * c_sg_act.
        let c_gs = st.last_lin_act.c_gs;
        let c_sg = st.last_c_sg_act;
        let ds_i_dphi = Complex64::new(c_gs.im, -c_gs.re);
        let ds_j_dphi = Complex64::new(-c_sg.im, c_sg.re);
        let dp_from_dphi = ds_i_dphi.re; // typically < 0 for inductive transformer

        // Orient complementarity sign so interior diagonal d(r_phi)/dphi > 0, and normalize
        // `rho` by `|dP_from/dphi|` so `u_trial - phi` has natural radian scale (prevents
        // AtMin <-> AtMax ping-pong on low-reactance PSTs where |dP/dphi| >> 1).
        let sign = if dp_from_dphi <= 0.0 { 1.0 } else { -1.0 };
        let rho_eff = rho / dp_from_dphi.abs().max(1.0);
        let u_trial = phi + sign * rho_eff * (p_from_pu - p_set_pu);

        let mut next_status = if phi_min >= phi_max {
            PstClampStatus::AtMax
        } else if u_trial >= phi_max {
            PstClampStatus::AtMax
        } else if u_trial <= phi_min {
            PstClampStatus::AtMin
        } else {
            PstClampStatus::Regulating
        };
        // Opposite-bound interior guard (identical to `classify_local_box_mcp` in `math.rs`):
        // never jump directly AtMin <-> AtMax in one Newton step without passing through Interior.
        if phi_max > phi_min
            && matches!(
                (st.status, next_status),
                (PstClampStatus::AtMin, PstClampStatus::AtMax)
                    | (PstClampStatus::AtMax, PstClampStatus::AtMin)
            )
        {
            next_status = PstClampStatus::Regulating;
        }
        let (r_phi, is_interior) = match next_status {
            PstClampStatus::AtMax => (phi - phi_max, false),
            PstClampStatus::AtMin => (phi - phi_min, false),
            PstClampStatus::Regulating | PstClampStatus::Fixed => {
                // Keep interior residual in direct p.u. power units so `max_mismatch < tol`
                // enforces `|P_from - P_set| < tol` without scaling drift.
                (-sign * (p_from_pu - p_set_pu), true)
            }
        };
        st.status = next_status;

        let (u_col, vm_border_couplings) =
            build_two_port_control_column(&grid, &ports, &border, p_i, p_j, ds_i_dphi, ds_j_dphi);

        let handle = border.alloc_port(None);
        st.control_handle = Some(handle);

        let mut w_row: Vec<(usize, f64)> = Vec::new();
        let mut c_row: Vec<(usize, f64)> = Vec::new();

        if is_interior {
            let scale = -sign;
            // d(r_phi)/d(theta_i, |V_i|, theta_j, |V_j|)
            if p_i < n_active {
                let v_th = scale * st.last_lin_act.j_gg[0][0];
                if v_th.abs() > DELTA_BRANCH_EPS {
                    w_row.push((p_i, v_th));
                }
            }
            let v_mi = scale * st.last_lin_act.j_gg[0][1];
            if v_mi.abs() > DELTA_BRANCH_EPS {
                if p_i < npq {
                    w_row.push((n_active + p_i, v_mi));
                } else if let Some(b_i) = border.vm_border_of(p_i) {
                    c_row.push((b_i, v_mi));
                }
            }
            if p_j < n_active {
                let v_th = scale * st.last_lin_act.j_gs[0][0];
                if v_th.abs() > DELTA_BRANCH_EPS {
                    w_row.push((p_j, v_th));
                }
            }
            let v_mj = scale * st.last_lin_act.j_gs[0][1];
            if v_mj.abs() > DELTA_BRANCH_EPS {
                if p_j < npq {
                    w_row.push((n_active + p_j, v_mj));
                } else if let Some(b_j) = border.vm_border_of(p_j) {
                    c_row.push((b_j, v_mj));
                }
            }
            c_row.push((handle.0, scale * dp_from_dphi));
        } else {
            c_row.push((handle.0, 1.0));
        }

        let port = border.port_mut(handle);
        port.u_col = u_col;
        port.w_row = w_row;
        port.c_row = c_row;
        port.phi = r_phi;

        for (vm_b_row, val) in vm_border_couplings {
            border
                .port_mut(BorderHandle(vm_b_row))
                .c_row
                .push((handle.0, val));
        }
    }
}

fn pst_compute_damping_system(mut host_state: ResMut<HostState>, q: Query<&PstState>) {
    if !host_state.is_step_apply_mode() {
        return;
    }
    for st in q.iter() {
        let Some(handle) = st.control_handle else {
            continue;
        };
        if let Some(&d_phi) = host_state.du.get(handle.0) {
            let abs_step = d_phi.abs();
            if abs_step > PST_MAX_STEP_RAD {
                let lim = PST_MAX_STEP_RAD / abs_step;
                if lim < host_state.damping {
                    host_state.damping = lim;
                }
            }
        }
    }
}

fn pst_apply_updates_system(host_state: Res<HostState>, mut q: Query<&mut PstState>) {
    if !host_state.is_step_apply_mode() {
        return;
    }
    let alpha = host_state.damping;
    for mut st in q.iter_mut() {
        let Some(handle) = st.control_handle else {
            continue;
        };
        if let Some(&d_phi) = host_state.du.get(handle.0) {
            st.shift_deg += alpha * d_phi.to_degrees();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::basic::ecs::{
        elements::*,
        plugin::BasePFPlugin,
        powerflow::{pf_init::PFInit, structure_update::StructureUpdatePlugin},
    };
    use crate::kron_ecs::{HostGrid, HostSolveOptions, KronHost};
    use bevy_app::App;

    fn sample_pst_trafo(shift_degree: f64) -> TransformerDevice {
        TransformerDevice {
            df: 1.0,
            i0_percent: 0.0,
            pfe_kw: 0.0,
            vk_percent: 10.0,
            vkr_percent: 0.5,
            shift_degree,
            sn_mva: 100.0,
            vn_hv_kv: 110.0,
            vn_lv_kv: 110.0,
            max_loading_percent: None,
            parallel: 1,
            tap: None,
        }
    }

    /// Build a 3-bus parallel-corridor loop:
    /// Bus 0 (Slack, 1.02 pu) --[Line 0-1, X=0.10]--> Bus 1 (PQ, 20+j5)
    /// Bus 0 (Slack, 1.02 pu) --[PST 0-2, X=0.10]--> Bus 2 (PQ, 80+j20)
    /// Bus 1 --[Line 1-2, X=0.08]--> Bus 2
    fn build_loop_world(base_shift_deg: f64) -> World {
        let mut app = App::new();
        app.add_plugins((BasePFPlugin, StructureUpdatePlugin));
        let w = app.world_mut();
        w.insert_resource(PFCommonData {
            sbase: 100.0,
            f_hz: 50.0,
            wbase: 100.0 * std::f64::consts::PI,
        });
        for id in [0_i64, 1, 2] {
            let e = w.spawn(BusID(id)).id();
            w.get_mut::<VNominal>(e).unwrap().0.0 = 110.0;
        }
        w.spawn((TargetBus(0), TargetVmPu(1.02), TargetVaDeg(0.0)));
        w.spawn((TargetBus(1), TargetPMW(-20.0), TargetQMVar(-5.0)));
        w.spawn((TargetBus(2), TargetPMW(-80.0), TargetQMVar(-20.0)));

        // Z_base = 110^2 / 100 = 121 Ohm -> X = 0.10 pu = 12.1 Ohm, R = 0.01 pu = 1.21 Ohm
        w.spawn((
            FromBus(0),
            ToBus(1),
            LineParams {
                r_ohm_per_km: 1.21,
                x_ohm_per_km: 12.1,
                c_nf_per_km: 0.0,
                g_us_per_km: 0.0,
                length_km: 1.0,
                parallel: 1,
                df: 1.0,
                max_i_ka: 1.0,
            },
        ));
        w.spawn((
            FromBus(1),
            ToBus(2),
            LineParams {
                r_ohm_per_km: 0.968,
                x_ohm_per_km: 9.68,
                c_nf_per_km: 0.0,
                g_us_per_km: 0.0,
                length_km: 1.0,
                parallel: 1,
                df: 1.0,
                max_i_ka: 1.0,
            },
        ));
        w.spawn((
            Transformer,
            FromBus(0),
            ToBus(2),
            sample_pst_trafo(base_shift_deg),
        ));

        w.run_schedule(PFInit);
        std::mem::take(app.world_mut())
    }

    #[test]
    fn gfem_pst_fixed_shift_matches_rebuilt_ybus_to_machine_precision() {
        let target_shift = -8.5;
        // Ground-truth Oracle: rebuild entire Y_bus with shift_degree = -8.5
        let mut oracle_world = build_loop_world(target_shift);
        let mut oracle_host: KronHost =
            KronHost::from_world_unconstrained(&mut oracle_world).unwrap();
        let oracle_rep = oracle_host.solve(&HostSolveOptions::default());
        assert!(oracle_rep.converged);

        // GFEM PST: `y_host` stays frozen at base_shift = 0.0; dynamic Delta_Y shifts to -8.5
        let mut base_world = build_loop_world(0.0);
        let (grid, catalog) = HostGrid::from_world_unconstrained(&mut base_world).unwrap();
        let mut host: KronHost = KronHost::builder(grid, catalog)
            .add_plugin(GfemPstPlugin)
            .build();
        host.world_mut().spawn((
            GfemPst::overlaying_host_transformer(
                0,
                2,
                sample_pst_trafo(0.0),
                100.0,
                PstControlMode::FixedShift {
                    shift_deg: target_shift,
                },
            ),
            PstState::new(0.0),
        ));

        let rep = host.solve(&HostSolveOptions::default());
        assert!(rep.converged, "GFEM PST failed: {:?}", rep.error);
        assert_eq!(rep.symbolic_builds, 1);

        let max_v_diff = oracle_rep
            .v_orig
            .iter()
            .zip(rep.v_orig.iter())
            .map(|(a, b)| (a - b).norm())
            .fold(0.0_f64, f64::max);
        assert!(
            max_v_diff < 1e-13,
            "GFEM PST voltage diff vs rebuilt Y_bus = {max_v_diff:.3e}"
        );
    }

    #[test]
    fn gfem_pst_regulates_active_power_and_clamps_smoothly_in_one_ssn_solve() {
        let mut base_world = build_loop_world(0.0);
        let (grid, catalog) = HostGrid::from_world_unconstrained(&mut base_world).unwrap();
        let mut host: KronHost = KronHost::builder(grid, catalog)
            .add_plugin(GfemPstPlugin)
            .build();
        let pst_ent = host
            .world_mut()
            .spawn((
                GfemPst::overlaying_host_transformer(
                    0,
                    2,
                    sample_pst_trafo(0.0),
                    100.0,
                    PstControlMode::ActivePowerFlow {
                        p_set_mw: 75.0,
                        shift_min_deg: -15.0,
                        shift_max_deg: 15.0,
                        rho: 1.0,
                    },
                ),
                PstState::new(0.0),
            ))
            .id();

        let tight_opts = HostSolveOptions {
            tol: 1e-12,
            ..Default::default()
        };

        // 1. Free interior regulation to exactly 75.0 MW in one SSN solve
        let rep = host.solve(&tight_opts);
        assert!(rep.converged, "PST regulation failed: {:?}", rep.error);
        assert_eq!(rep.symbolic_builds, 1);
        assert!(
            rep.iterations <= 8,
            "expected quadratic SSN convergence, got {} iters",
            rep.iterations
        );
        let st = host.world().get::<PstState>(pst_ent).unwrap().clone();
        assert_eq!(st.status, PstClampStatus::Regulating);
        assert!(
            (st.last_p_from_mw - 75.0).abs() < 1e-9,
            "P_from = {}, expected 75.0 MW",
            st.last_p_from_mw
        );

        // Cross-check the converged operating point against a fresh Y_bus rebuilt at st.shift_deg
        let mut oracle_world = build_loop_world(st.shift_deg);
        let mut oracle_host: KronHost =
            KronHost::from_world_unconstrained(&mut oracle_world).unwrap();
        let oracle_rep = oracle_host.solve(&tight_opts);
        let max_v_diff = oracle_rep
            .v_orig
            .iter()
            .zip(rep.v_orig.iter())
            .map(|(a, b)| (a - b).norm())
            .fold(0.0_f64, f64::max);
        assert!(
            max_v_diff < 1e-13,
            "Regulated PST voltage mismatch vs rebuilt Y_bus = {max_v_diff:.3e}"
        );

        // 2. Tighten lower angle limit so PST clamps cleanly at -3.0 deg (same host, zero rebuild!)
        host.world_mut().get_mut::<GfemPst>(pst_ent).unwrap().mode =
            PstControlMode::ActivePowerFlow {
                p_set_mw: 90.0,
                shift_min_deg: -3.0,
                shift_max_deg: 15.0,
                rho: 1.0,
            };
        let rep_clamped = host.solve(&HostSolveOptions {
            reset_voltages_before_solve: false,
            ..Default::default()
        });
        assert!(rep_clamped.converged);
        assert_eq!(rep_clamped.symbolic_builds, 1);
        let st_clamped = host.world().get::<PstState>(pst_ent).unwrap().clone();
        assert_eq!(st_clamped.status, PstClampStatus::AtMin);
        assert!((st_clamped.shift_deg - (-3.0)).abs() < 1e-11);
        assert!(st_clamped.last_p_from_mw < 90.0);
    }
}
