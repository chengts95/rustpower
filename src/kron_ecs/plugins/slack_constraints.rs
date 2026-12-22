//! On-Demand Schur & Legacy Slack/RVC Control Plugin (`slack_constraints`).
//!
//! - Components live in [`super::bus_components`].
//! - Pure ECS `Query` validation gatekeepers live in [`super::gates`].
//! - Native 5-Segment Global CSC direct-fill runs in [`crate::kron_ecs::global_native`]
//!   (bypassing `BorderTable` and `CustomBorderRegistry` completely).
//! - This module provides the On-Demand Wavefront Schur / legacy `SlackControlPlugin`, ergonomic
//!   `KronHost` modeling helpers, and shared pure-math primitives.

use bevy_app::{App, Plugin};
use bevy_ecs::prelude::*;
use num_complex::Complex64;

use crate::qlim::model::LocalPvSpec;

use super::super::{constraint_world::*, contract::*, global_native::*, host::*};
use super::*;

/// Modular Bevy `Plugin` adding local fixed-angle Slack / PQ voltage pins AND external
/// augmented-node entities ([`DistributedSlack`], [`CoordinatedRvc`]) directly into [`KronHost`].
#[derive(Default)]
pub struct SlackControlPlugin;

impl Plugin for SlackControlPlugin {
    fn build(&self, app: &mut App) {
        crate::kron_ecs::nonsmooth_cpf::events::slack_events(app);
        if !app.is_plugin_added::<ConstraintSchedulePlugin>() {
            app.add_plugins(ConstraintSchedulePlugin);
        }
        if !app.is_plugin_added::<MeshedPvPlugin>() {
            app.add_plugins(MeshedPvPlugin);
        }
        if !app.is_plugin_added::<ConstraintValidationPlugin>() {
            app.add_plugins(ConstraintValidationPlugin);
        }
        app.add_systems(SolverReset, slack_control_reset_system);
        register_checkpoint_component::<CoordValue>(app);
        register_checkpoint_component::<LocalPReaction>(app);
        register_checkpoint_component::<LocalQReaction>(app);
        register_checkpoint_component::<DynamicAugmentedBus>(app);
        app.add_systems(
            SolverCompile,
            reserve_slack_and_coord_borders_system
                .in_set(CompileSet::ReserveBorders)
                .run_if(not(is_native_global)),
        );
        app.add_systems(
            SolverPre,
            (
                slack_pre_inject_system
                    .in_set(PreSet::Condense1Port)
                    .run_if(not(is_native_global)),
                slack_emit_borders_system
                    .in_set(PreSet::EmitBorders)
                    .run_if(not(is_native_global)),
            ),
        );
        app.add_systems(
            SolverPost,
            slack_post_update_system.in_set(PostSet::ApplyUpdates),
        );
    }
}

fn slack_control_reset_system(
    mut q_lp: Query<&mut LocalPReaction>,
    mut q_lq: Query<&mut LocalQReaction>,
    mut q_cv: Query<&mut CoordValue>,
) {
    for mut r in &mut q_lp {
        r.branch = Default::default();
        r.value = 0.0;
        r.border_handle = None;
    }
    for mut r in &mut q_lq {
        r.branch = Default::default();
        r.value = 0.0;
        r.border_handle = None;
    }
    for mut c in &mut q_cv {
        c.branch_rho = None;
        c.branch = Default::default();
        c.value = 0.0;
        c.border_handle = None;
    }
}

/// `CompileSet::ReserveBorders` (On-Demand Schur & legacy Global path only).
#[allow(clippy::too_many_arguments)]
fn reserve_slack_and_coord_borders_system(
    grid: Res<HostGrid>,
    state: Res<HostState>,
    mut reg: ResMut<CustomBorderRegistry>,
    mut q_lp: Query<
        (&HostBusIndex, &mut LocalPReaction),
        (
            With<PinVa>,
            With<LocalActiveSlack>,
            Without<DynamicAugmentedBus>,
        ),
    >,
    mut q_lq: Query<
        (&HostBusIndex, &mut LocalQReaction),
        (
            With<PinVm>,
            With<LocalReactiveCtrl>,
            Without<DynamicAugmentedBus>,
        ),
    >,
    mut q_ds: Query<(&DistributedSlack, &mut CoordValue), Without<CoordinatedRvc>>,
    mut q_rvc: Query<(&CoordinatedRvc, &mut CoordValue), Without<DistributedSlack>>,
) {
    if state.last_error.is_some() {
        return;
    }
    let n_active = grid.n_active();
    let npq = grid.npq;

    for (perm, mut react) in &mut q_lp {
        if perm.0 >= n_active {
            react.custom_slot = None;
            continue;
        }
        let id = reg.push(vec![perm.0], vec![perm.0], Vec::new());
        react.custom_slot = Some(id);
    }

    for (perm, mut react) in &mut q_lq {
        if perm.0 >= npq {
            react.custom_slot = None;
            continue;
        }
        let r = n_active + perm.0;
        let id = reg.push(vec![r], vec![r], Vec::new());
        react.custom_slot = Some(id);
    }

    for (ds, mut val) in &mut q_ds {
        let r = ds.sensor_perm;
        let mut u_rows = Vec::new();
        for m in &ds.members {
            if m.perm < n_active {
                u_rows.push(m.perm);
            }
        }
        let mut w_cols = Vec::new();
        let mut c_vm_buses = Vec::new();
        let start = grid.y_host.col_offsets()[r];
        let end = grid.y_host.col_offsets()[r + 1];
        for p in start..end {
            let i = grid.y_host.row_indices()[p];
            if i < npq {
                w_cols.push(i);
                w_cols.push(n_active + i);
            } else if i < n_active {
                w_cols.push(i);
                c_vm_buses.push(i);
            } else {
                c_vm_buses.push(i);
            }
        }
        val.custom_slot = Some(reg.push(u_rows, w_cols, c_vm_buses));
    }

    for (rvc, mut val) in &mut q_rvc {
        let t = rvc.sensor_perm;
        let mut u_rows = Vec::new();
        for m in &rvc.members {
            if m.perm < npq {
                u_rows.push(n_active + m.perm);
            }
        }
        let mut w_cols = Vec::new();
        let mut c_vm_buses = Vec::new();
        if t < npq {
            w_cols.push(n_active + t);
        } else {
            c_vm_buses.push(t);
        }
        val.custom_slot = Some(reg.push(u_rows, w_cols, c_vm_buses));
    }
}

/// Phase 1a (`PreSet::Condense1Port`, Schur & legacy path): stamp current P/Q injections onto host buses.
#[allow(clippy::too_many_arguments)]
fn slack_pre_inject_system(
    grid: Res<HostGrid>,
    cfg: Res<QlimControlConfig>,
    cpf: Option<Res<super::super::cpf_adapter::CpfBorderState>>,
    inbound: Option<Res<super::super::subdomain::SubdomainInboundFrame>>,
    state: Res<HostState>,
    mut ports: ResMut<PortStampTable>,
    q_lp: Query<
        (&HostBusIndex, &LocalActiveSlack, &LocalPReaction),
        (With<PinVa>, Without<DynamicAugmentedBus>),
    >,
    q_lq: Query<
        (&HostBusIndex, &LocalReactiveCtrl, &LocalQReaction),
        (With<PinVm>, Without<DynamicAugmentedBus>),
    >,
    q_ds: Query<(&DistributedSlack, &CoordValue), Without<CoordinatedRvc>>,
    q_rvc: Query<(&CoordinatedRvc, &CoordValue), Without<DistributedSlack>>,
) {
    let n_active = grid.n_active();
    let npq = grid.npq;
    let cpf_active = cpf
        .as_ref()
        .is_some_and(|c| !matches!(c.mode, super::super::cpf_adapter::CpfPortMode::FixedLoading))
        || inbound.as_ref().is_some_and(|ib| ib.track_dalpha);
    let active_pass = state.iter >= 1 || cfg.purpose.is_frozen_branch() || cpf_active;

    for (perm, act, react) in &q_lp {
        if perm.0 >= n_active {
            continue;
        }
        let enforce = act.enforce_limits && active_pass;
        let p_inj = if cfg.purpose.is_frozen_branch() {
            let (reg, lim) = react.branch.limit(act.min_pu, act.max_pu);
            if reg { act.base_pu + react.value } else { lim }
        } else if enforce {
            (act.base_pu + react.value).clamp(act.min_pu, act.max_pu)
        } else {
            act.base_pu + react.value
        };
        ports.accumulate(PortStampEntry {
            host_perm_s: perm.0,
            s_port: Complex64::new(-p_inj, 0.0),
            ..Default::default()
        });
    }

    for (perm, act, react) in &q_lq {
        if perm.0 >= npq {
            continue;
        }
        let enforce = act.enforce_limits && active_pass;
        let q_inj = if cfg.purpose.is_frozen_branch() {
            let (reg, lim) = react.branch.limit(act.min_pu, act.max_pu);
            if reg { act.base_pu + react.value } else { lim }
        } else if enforce {
            (act.base_pu + react.value).clamp(act.min_pu, act.max_pu)
        } else {
            act.base_pu + react.value
        };
        ports.accumulate(PortStampEntry {
            host_perm_s: perm.0,
            s_port: Complex64::new(0.0, -q_inj),
            ..Default::default()
        });
    }

    for (ds, val) in &q_ds {
        let enforce = ds.enforce_limits && active_pass;
        for m in &ds.members {
            if m.perm >= n_active {
                continue;
            }
            let (p_inj, _) = val.member(m, val.value, enforce, cfg.purpose.is_frozen_branch());
            ports.accumulate(PortStampEntry {
                host_perm_s: m.perm,
                s_port: Complex64::new(-p_inj, 0.0),
                ..Default::default()
            });
        }
    }

    for (rvc, val) in &q_rvc {
        let enforce = rvc.enforce_limits && active_pass;
        for m in &rvc.members {
            if m.perm >= npq {
                continue;
            }
            let (q_inj, _) = val.member(m, val.value, enforce, cfg.purpose.is_frozen_branch());
            ports.accumulate(PortStampEntry {
                host_perm_s: m.perm,
                s_port: Complex64::new(0.0, -q_inj),
                ..Default::default()
            });
        }
    }
}

/// Phase 1b (`PreSet::EmitBorders`, Schur & legacy path): emit on-demand Schur borders.
#[allow(clippy::too_many_arguments)]
fn slack_emit_borders_system(
    grid: Res<HostGrid>,
    cfg: Res<QlimControlConfig>,
    cpf: Option<Res<super::super::cpf_adapter::CpfBorderState>>,
    inbound: Option<Res<super::super::subdomain::SubdomainInboundFrame>>,
    ports: Res<PortStampTable>,
    buses: Res<HostBusEntities>,
    mut border: ResMut<BorderTable>,
    mut state: ResMut<HostState>,
    mut q_lp: Query<
        (
            &HostBusIndex,
            &PinVa,
            &LocalActiveSlack,
            &mut LocalPReaction,
        ),
        Without<DynamicAugmentedBus>,
    >,
    mut q_lq: Query<
        (
            &HostBusIndex,
            &PinVm,
            &LocalReactiveCtrl,
            &mut LocalQReaction,
        ),
        Without<DynamicAugmentedBus>,
    >,
    mut q_ds: Query<(&DistributedSlack, &mut CoordValue), Without<CoordinatedRvc>>,
    mut q_rvc: Query<(&CoordinatedRvc, &mut CoordValue), Without<DistributedSlack>>,
) {
    if state.last_error.is_some() {
        return;
    }
    let n_active = grid.n_active();
    let npq = grid.npq;
    let iter = state.iter;
    let cpf_active = cpf
        .as_ref()
        .is_some_and(|c| !matches!(c.mode, super::super::cpf_adapter::CpfPortMode::FixedLoading))
        || inbound.as_ref().is_some_and(|ib| ib.track_dalpha);
    let active_pass = iter >= 1 || cfg.purpose.is_frozen_branch() || cpf_active;
    let alpha_load = state.loading_alpha;
    let mut extra = 0.0_f64;

    // 1. LocalActiveSlack (On-Demand Schur)
    for (perm, pin, act, mut react) in &mut q_lp {
        let p = perm.0;
        if p >= grid.n_host {
            react.border_handle = None;
            continue;
        }
        if p >= n_active {
            react.border_handle = None;
            let p_gen = state.s_calc_total[p].re - grid.effective_s_inj(p, alpha_load).re;
            react.value = p_gen - act.base_pu;
            if cfg.purpose.allows_reclassify()
                && act.enforce_limits
                && (p_gen > act.max_pu + 1e-7 || p_gen < act.min_pu - 1e-7)
            {
                if iter >= 2 {
                    state.last_error = Some(format!(
                        "ActivePowerExhausted: sole bounded Slack on island {} exceeded P_lim ({p_gen:.4} not in [{:.4}, {:.4}])",
                        buses.island_of_perm[p], act.min_pu, act.max_pu
                    ));
                    return;
                }
                state.force_continue = true;
            }
            continue;
        }
        if act.enforce_limits && !active_pass {
            state.force_continue = true;
        }
        let enforce = act.enforce_limits && active_pass;
        let m = react.value;
        let gamma = cfg.gamma(diag_abs_b(&grid, p));
        let (regulating, m_lim) = cfg.select_box(
            &mut react.branch,
            m,
            state.v_a[p],
            pin.target_va_rad,
            act.min_pu - act.base_pu,
            act.max_pu - act.base_pu,
            gamma,
            enforce,
        );

        let handle = border.alloc_custom_port(react.custom_slot.unwrap_or(0));
        react.border_handle = Some(handle);
        let port = border.port_mut(handle);
        if regulating {
            port.u_col.push((p, -1.0));
            port.w_row.push((p, 1.0));
            port.phi = state.v_a[p] - pin.target_va_rad;
        } else {
            port.c_row.push((handle.0, 1.0));
            port.phi = m - m_lim;
        }
        extra = extra.max(port.phi.abs());
    }

    // 2. LocalReactiveCtrl (On-Demand Schur)
    for (perm, pin, act, mut react) in &mut q_lq {
        let p = perm.0;
        if p >= grid.n_host {
            react.border_handle = None;
            continue;
        }
        if p >= npq {
            react.border_handle = None;
            let q_gen = state.s_calc_total[p].im - grid.effective_s_inj(p, alpha_load).im;
            react.value = q_gen - act.base_pu;
            continue;
        }
        if act.enforce_limits && !active_pass {
            state.force_continue = true;
        }
        let enforce = act.enforce_limits && active_pass;
        let m = react.value;
        let gamma = cfg.gamma(diag_abs_b(&grid, p));
        let (regulating, m_lim) = cfg.select_box(
            &mut react.branch,
            m,
            state.v_m[p],
            pin.target_vm_pu,
            act.min_pu - act.base_pu,
            act.max_pu - act.base_pu,
            gamma,
            enforce,
        );

        let handle = border.alloc_custom_port(react.custom_slot.unwrap_or(0));
        react.border_handle = Some(handle);
        let port = border.port_mut(handle);
        if regulating {
            port.u_col.push((n_active + p, -1.0));
            port.w_row.push((n_active + p, 1.0));
            port.phi = state.v_m[p] - pin.target_vm_pu;
        } else {
            port.c_row.push((handle.0, 1.0));
            port.phi = m - m_lim;
        }
        extra = extra.max(port.phi.abs());
    }

    // 3. External Augmented Node: DistributedSlack (On-Demand Schur)
    for (ds, mut val) in &mut q_ds {
        let r = ds.sensor_perm;
        if ds.enforce_limits && !active_pass {
            state.force_continue = true;
        }
        let enforce = ds.enforce_limits && active_pass;
        let rho = val.value;
        if cfg.purpose.allows_reclassify() {
            val.branch_rho = enforce.then_some(rho);
        }

        let handle = border.alloc_custom_port(val.custom_slot.unwrap_or(0));
        val.border_handle = Some(handle);

        let mut p_act_r = 0.0_f64;
        let mut r_unsat_weight = 0.0_f64;
        let mut any_unsat = false;
        let mut u_entries: Vec<(usize, f64)> = Vec::with_capacity(ds.members.len());

        for m in &ds.members {
            let (p_val, clamped) = val.member(m, rho, enforce, cfg.purpose.is_frozen_branch());
            if m.perm == r {
                p_act_r += p_val;
                if !clamped {
                    r_unsat_weight += m.weight;
                    any_unsat = true;
                }
            } else if m.perm < n_active && !clamped {
                u_entries.push((m.perm, -m.weight));
                any_unsat = true;
            }
        }

        if !any_unsat {
            state.last_error = Some(format!(
                "ActivePowerExhausted: all DistributedSlack units on island {} saturated simultaneously",
                buses.island_of_perm[r]
            ));
            return;
        }

        let (df_r0, db_r0) = ports
            .get_by_host(r)
            .map_or((0.0, 0.0), |e| (e.df[0], e.db[0]));
        let p_fixed_r = grid.effective_s_inj(r, alpha_load).re;
        let phi_r = state.s_calc_total[r].re - p_fixed_r - p_act_r + df_r0;
        let b_u_r = -grid.s_dir_pu[r].re + db_r0;

        let (port, perm_to_vm) = border.port_mut_with_vm_map(handle);
        port.u_col.extend(u_entries);

        let vr = state.v[r];
        let start = grid.y_host.col_offsets()[r];
        let end = grid.y_host.col_offsets()[r + 1];
        let ri = grid.y_host.row_indices();
        let y = grid.y_host.values();
        for p in start..end {
            let i = ri[p];
            let y_ri = y[grid.mirror[p]];
            if i == r {
                let b_col = perm_to_vm[r];
                if b_col != usize::MAX {
                    let dj01 = ports.get_by_host(r).map_or(0.0, |e| e.dj[0][1]);
                    let dp_dvr = (state.s_calc_grid[r].re + state.v_m[r] * state.v_m[r] * y_ri.re)
                        * state.inv_vmag[r]
                        + dj01;
                    port.c_row.push((b_col, dp_dvr));
                }
            } else {
                let c_ri = vr * (y_ri * state.v[i]).conj();
                let dp_dtheta = c_ri.im;
                let dp_dv = c_ri.re * state.inv_vmag[i];
                if i < npq {
                    port.w_row.push((i, dp_dtheta));
                    port.w_row.push((n_active + i, dp_dv));
                } else if i < n_active {
                    port.w_row.push((i, dp_dtheta));
                    let b_col = perm_to_vm[i];
                    if b_col != usize::MAX {
                        port.c_row.push((b_col, dp_dv));
                    }
                } else {
                    let b_col = perm_to_vm[i];
                    if b_col != usize::MAX {
                        port.c_row.push((b_col, dp_dv));
                    }
                }
            }
        }
        if r_unsat_weight != 0.0 {
            port.c_row.push((handle.0, -r_unsat_weight));
        }
        port.active_balance = Some(r);
        port.phi = phi_r;
        port.b_u = b_u_r;
        extra = extra.max(phi_r.abs());
    }

    // 4. External Augmented Node: CoordinatedRvc (On-Demand Schur)
    for (rvc, mut val) in &mut q_rvc {
        let t = rvc.sensor_perm;
        if rvc.enforce_limits && !active_pass {
            state.force_continue = true;
        }
        let enforce = rvc.enforce_limits && active_pass;
        let rho_q = val.value;
        if cfg.purpose.allows_reclassify() {
            val.branch_rho = enforce.then_some(rho_q);
        }

        let mut m_min = f64::INFINITY;
        let mut m_max = f64::NEG_INFINITY;
        let mut u_entries: Vec<(usize, f64)> = Vec::with_capacity(rvc.members.len());
        let mut any_unsat = false;
        for m in &rvc.members {
            m_min = m_min.min((m.min_pu - m.base_pu) / m.weight);
            m_max = m_max.max((m.max_pu - m.base_pu) / m.weight);
            let (_, clamped) = val.member(m, rho_q, enforce, cfg.purpose.is_frozen_branch());
            if !clamped {
                any_unsat = true;
                if m.perm < npq {
                    u_entries.push((n_active + m.perm, -m.weight));
                }
            }
        }
        let gamma = cfg.gamma(diag_abs_b(&grid, t));
        let (regulating, m_lim) = cfg.select_box(
            &mut val.branch,
            rho_q,
            state.v_m[t],
            rvc.target_vm_pu,
            m_min,
            m_max,
            gamma,
            enforce,
        );

        let handle = border.alloc_custom_port(val.custom_slot.unwrap_or(0));
        val.border_handle = Some(handle);

        let (port, perm_to_vm) = border.port_mut_with_vm_map(handle);
        if regulating && (any_unsat || cfg.purpose.is_frozen_branch()) {
            port.u_col.extend(u_entries);
            if t < npq {
                port.w_row.push((n_active + t, 1.0));
            } else if perm_to_vm[t] != usize::MAX {
                port.c_row.push((perm_to_vm[t], 1.0));
            }
            port.phi = state.v_m[t] - rvc.target_vm_pu;
        } else {
            port.c_row.push((handle.0, 1.0));
            port.phi = rho_q - m_lim;
        }
        extra = extra.max(port.phi.abs());
    }

    state.extra_mismatch = state.extra_mismatch.max(extra);
}

fn slack_post_update_system(
    grid: Res<HostGrid>,
    state: Res<HostState>,
    mut q_lp: Query<&mut LocalPReaction>,
    mut q_lq: Query<&mut LocalQReaction>,
    mut q_cv: Query<(Option<&PermIdx>, &mut CoordValue)>,
) {
    if !state.is_step_apply_mode() {
        return;
    }
    let damp = state.damping;
    for mut r in &mut q_lp {
        if let Some(h) = r.border_handle {
            r.value += damp * state.du[h.0];
        }
    }
    for mut r in &mut q_lq {
        if let Some(h) = r.border_handle {
            r.value += damp * state.du[h.0];
        }
    }
    for (perm_idx, mut c) in &mut q_cv {
        if let Some(h) = c.border_handle {
            c.value += damp * state.du[h.0];
        } else if let Some(p) = perm_idx
            && grid.is_aux_perm(p.0)
            && state.dz.len() == grid.n_aux
        {
            c.value += damp * state.dz[p.0 - grid.n_host];
        }
    }
}

// ============================================================================
// Ergonomic Helper API on `KronHost` (Zero Bus Pollution for Cross-Bus Entities!)
// ============================================================================

impl<S: crate::basic::solver::Solve + Default + Send + Sync + 'static> KronHost<S> {
    /// Direct `O(1)` lookup of the Bus `Entity` for original/merged bus `orig_bus`.
    pub fn bus_entity(&self, orig_bus: usize) -> Option<Entity> {
        self.world()
            .get_resource::<HostBusEntities>()
            .and_then(|b| b.by_orig(orig_bus))
    }

    /// Direct `O(1)` lookup of the permuted host index for original/merged bus `orig_bus`.
    pub fn bus_perm(&self, orig_bus: usize) -> Option<usize> {
        let ent = self.bus_entity(orig_bus)?;
        self.world().get::<HostBusIndex>(ent).map(|i| i.0)
    }

    /// Pin voltage magnitude on a bus using local `PinVm` + `LocalReactiveCtrl`.
    pub fn pin_pq_voltage(&mut self, orig_bus: usize, target_vm_pu: f64) {
        self.set_pq_local_reactive(orig_bus, target_vm_pu, LocalReactiveCtrl::unlimited());
    }

    /// Attach a local reactive-voltage constraint on bus `orig_bus`.
    pub fn set_pq_local_reactive(
        &mut self,
        orig_bus: usize,
        target_vm_pu: f64,
        ctrl: LocalReactiveCtrl,
    ) {
        let ent = self
            .bus_entity(orig_bus)
            .expect("SlackControlPlugin / ConstraintValidationPlugin must be installed");
        let mut em = self.world_mut().entity_mut(ent);
        if em.contains::<StaticNode>() {
            em.remove::<StaticNode>().insert(DynamicNode);
        }
        em.insert((PinVm { target_vm_pu }, ctrl, LocalQReaction::default()));
        self.request_recompile();
    }

    /// Pin phase angle on bus `orig_bus` (turns it into a fixed-angle Slack).
    pub fn pin_active_angle(&mut self, orig_bus: usize, target_va_rad: f64) {
        self.set_local_active_slack(orig_bus, target_va_rad, LocalActiveSlack::unlimited());
    }

    /// Attach a local fixed-angle Slack (with optional `P_lim`) on bus `orig_bus`.
    pub fn set_local_active_slack(
        &mut self,
        orig_bus: usize,
        target_va_rad: f64,
        ctrl: LocalActiveSlack,
    ) {
        let ent = self
            .bus_entity(orig_bus)
            .expect("SlackControlPlugin / ConstraintValidationPlugin must be installed");
        let mut em = self.world_mut().entity_mut(ent);
        if em.contains::<StaticNode>() {
            em.remove::<StaticNode>().insert(DynamicNode);
        }
        em.insert((PinVa { target_va_rad }, ctrl, LocalPReaction::default()));
        self.request_recompile();
    }

    /// Turn a bus into a full fixed `(theta, |V|)` multi-slack reference boundary.
    pub fn pin_pq_as_slack(&mut self, orig_bus: usize, target_vm_pu: f64, target_va_rad: f64) {
        self.pin_active_angle(orig_bus, target_va_rad);
        self.pin_pq_voltage(orig_bus, target_vm_pu);
    }

    /// Spawn a standalone [`DistributedSlack`] augmented-node entity (`1 row + 1 col`).
    pub fn spawn_distributed_slack(
        &mut self,
        ref_orig_bus: usize,
        members: &[(usize, f64, f64, f64, f64)],
        enforce_limits: bool,
    ) -> Entity {
        let default_va = self
            .bus_entity(ref_orig_bus)
            .and_then(|e| self.world().get::<BusNodalBase>(e))
            .map(|b| b.v_init.arg())
            .unwrap_or_else(|| {
                let p = self.bus_perm(ref_orig_bus).expect("valid ref bus");
                self.grid().v_init[p].arg()
            });
        self.spawn_distributed_slack_with_angle(ref_orig_bus, default_va, members, enforce_limits)
    }

    /// Spawn a standalone [`DistributedSlack`] augmented-node entity with an explicit reference angle.
    pub fn spawn_distributed_slack_with_angle(
        &mut self,
        ref_orig_bus: usize,
        target_va_rad: f64,
        members: &[(usize, f64, f64, f64, f64)],
        enforce_limits: bool,
    ) -> Entity {
        let ref_perm = self
            .bus_perm(ref_orig_bus)
            .expect("SlackControlPlugin must be installed");
        let parsed: Vec<CoordMember> = members
            .iter()
            .map(|&(orig, weight, base_pu, min_pu, max_pu)| CoordMember {
                perm: self
                    .bus_perm(orig)
                    .expect("valid member bus in HostBusEntities"),
                orig,
                weight,
                base_pu,
                min_pu,
                max_pu,
            })
            .collect();
        let ent = self
            .world_mut()
            .spawn((
                DistributedSlack {
                    sensor_perm: ref_perm,
                    sensor_orig: ref_orig_bus,
                    target_va_rad,
                    enforce_limits,
                    members: parsed,
                },
                CoordValue::default(),
            ))
            .id();
        self.request_recompile();
        ent
    }

    /// Spawn a standalone [`CoordinatedRvc`] augmented-node entity (`1 row + 1 col`).
    pub fn spawn_coordinated_rvc(
        &mut self,
        target_orig_bus: usize,
        target_vm_pu: f64,
        members: &[(usize, f64, f64, f64, f64)],
        enforce_limits: bool,
    ) -> Entity {
        let target_perm = self
            .bus_perm(target_orig_bus)
            .expect("SlackControlPlugin must be installed");
        let parsed: Vec<CoordMember> = members
            .iter()
            .map(|&(orig, weight, base_pu, min_pu, max_pu)| CoordMember {
                perm: self
                    .bus_perm(orig)
                    .expect("valid member bus in HostBusEntities"),
                orig,
                weight,
                base_pu,
                min_pu,
                max_pu,
            })
            .collect();
        let ent = self
            .world_mut()
            .spawn((
                CoordinatedRvc {
                    sensor_perm: target_perm,
                    sensor_orig: target_orig_bus,
                    target_vm_pu,
                    enforce_limits,
                    members: parsed,
                },
                CoordValue::default(),
            ))
            .id();
        self.request_recompile();
        ent
    }

    /// Enable bidirectional reactive-power limits (`Vtheta <-> Qtheta`) on a base Slack bus
    /// by attaching a standard [`MeshedPvSpec`] (`perm_bus >= n_active`) — zero changes to `J_0`.
    pub fn enable_slack_q_lim(&mut self, slack_orig_bus: usize, q_min_pu: f64, q_max_pu: f64) {
        let perm = self
            .bus_perm(slack_orig_bus)
            .expect("SlackControlPlugin must be installed");
        let v_set_pu = self.grid().v_init[perm].norm();
        let q_fixed_pu = self.grid().s_base_pu[perm].im;
        let b_scale = diag_abs_b(self.grid(), perm).max(1.0);
        let bus_ent = self
            .catalog()
            .orig_bus_entities
            .get(slack_orig_bus)
            .copied()
            .flatten();
        let spec = MeshedPvSpec::new(
            LocalPvSpec {
                perm_bus: perm,
                orig_bus: slack_orig_bus,
                v_set_pu,
                q_fixed_pu,
                q_min_pu,
                q_max_pu,
                b_scale,
            },
            bus_ent,
        );
        self.world_mut().spawn((spec, MeshedPvState::default()));
        self.world_mut()
            .resource_mut::<CustomBorderRegistry>()
            .dirty = true;
    }
}

// ============================================================================
// Pure Math Helpers (shared `pub(crate)` with `global_native` and `gates`)
// ============================================================================

#[cfg(test)]
#[inline]
pub(crate) fn eval_box_mcp_stateless(
    m: f64,
    x: f64,
    x_set: f64,
    m_min: f64,
    m_max: f64,
    gamma: f64,
    enforce_limits: bool,
) -> (bool, f64) {
    if !enforce_limits || (!m_min.is_finite() && !m_max.is_finite()) {
        return (true, 0.0);
    }
    crate::qlim::kernels::evaluate_box_mcp(m, x, x_set, m_min, m_max, gamma)
        .branch
        .limit(m_min, m_max)
}

#[inline]
pub(crate) fn diag_abs_b(grid: &HostGrid, perm: usize) -> f64 {
    let s = grid.y_host.col_offsets()[perm];
    let e = grid.y_host.col_offsets()[perm + 1];
    for p in s..e {
        if grid.y_host.row_indices()[p] == perm {
            return grid.y_host.values()[p].im.abs();
        }
    }
    1.0
}

pub(crate) fn compute_host_islands(grid: &HostGrid) -> (Vec<usize>, usize) {
    let n = grid.n_host;
    let mut island_of = vec![usize::MAX; n];
    let mut queue = std::collections::VecDeque::new();
    let mut n_islands = 0usize;
    for start in 0..n {
        if island_of[start] != usize::MAX {
            continue;
        }
        let isl = n_islands;
        n_islands += 1;
        island_of[start] = isl;
        queue.push_back(start);
        while let Some(u) = queue.pop_front() {
            let s = grid.y_host.col_offsets()[u];
            let e = grid.y_host.col_offsets()[u + 1];
            for p in s..e {
                let v = grid.y_host.row_indices()[p];
                if v != u
                    && island_of[v] == usize::MAX
                    && grid.y_host.values()[p].norm_sqr() > 1e-24
                {
                    island_of[v] = isl;
                    queue.push_back(v);
                }
            }
        }
    }
    (island_of, n_islands)
}
