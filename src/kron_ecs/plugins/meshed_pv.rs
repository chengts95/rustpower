//! Archetype 3: On-demand Schur border for meshed host PV hubs (`MeshedPvPlugin`).
//!
//! Also provides the shared zero-allocation pure-matrix helper [`emit_host_pv_border_pure`]
//! used by both `MeshedPvPlugin` and saturated `PoiRvcStarPlugin`.

use bevy_app::{App, Plugin};
use bevy_ecs::prelude::*;

use crate::qlim::{
    kernels::{LocalPvMode, classify_local_pv},
    model::LocalPvSpec,
};

use super::{
    super::{
        contract::{
            BorderHandle, BorderTable, HostGrid, HostState, PortStampTable, PreSet, SolverPre,
            SolverReset, register_checkpoint_component,
        },
        kernel::compute_grid_power_and_inv_vmag,
        math::row_q_pair,
    },
    ConstraintSchedulePlugin, QlimControlConfig, TerminalUnitSpec, TerminalUnitState,
    condense_terminal_unit, stamp_delta,
};

/// Immutable spec component for one meshed host PV or Slack bus (`perm_bus >= npq`).
#[derive(Component, Clone, Copy, Debug)]
pub struct MeshedPvSpec {
    pub(crate) local: LocalPvSpec,
    pub bus_entity: Option<Entity>,
}

impl MeshedPvSpec {
    /// Construct a [`MeshedPvSpec`] for a host PV or Slack bus (enables bidirectional `Q_lim`
    /// including `Vtheta <-> Qtheta` on Slack buses without modifying `J_0`).
    pub(crate) fn new(local: LocalPvSpec, bus_entity: Option<Entity>) -> Self {
        Self { local, bus_entity }
    }
}

/// Mutable state component for one [`MeshedPvSpec`] entity.
#[derive(Component, Clone, Copy, Debug)]
pub struct MeshedPvState {
    pub(crate) mode: LocalPvMode,
    pub border_handle: Option<BorderHandle>,
}

impl Default for MeshedPvState {
    fn default() -> Self {
        Self {
            mode: LocalPvMode::Pv,
            border_handle: None,
        }
    }
}

/// Zero-allocation pure-matrix emission of sparse border column `U_g = dF_0 / d|V_g|` and
/// rows `(W_g, C[row, :]) = dQ_g / d(x_0, u)` for a saturated host PV bus `g_perm`.
///
/// Reads attached plant stiffness `dj` and neighbor row-elimination `kappa` strictly from
/// [`PortStampTable`] (zero cross-plugin coupling).
pub fn emit_host_pv_border_pure(
    grid: &HostGrid,
    ports: &PortStampTable,
    border: &mut BorderTable,
    state: &HostState,
    g_perm: usize,
    handle: BorderHandle,
    phi: f64,
) {
    let start = grid.y_host.col_offsets()[g_perm];
    let end = grid.y_host.col_offsets()[g_perm + 1];
    let col_len = end - start;
    let ri = grid.y_host.row_indices();
    let y = grid.y_host.values();
    let n_active = grid.n_active();
    let (pq, active) = if g_perm < n_active {
        (grid.j_pat.pq_ends[g_perm], grid.j_pat.active_ends[g_perm])
    } else {
        let col_rows = &ri[start..end];
        (
            col_rows.partition_point(|&i| i < grid.npq),
            col_rows.partition_point(|&i| i < n_active),
        )
    };

    let ek = state.v[g_perm].re;
    let fk_pos = state.v[g_perm].im;
    let fk_neg = -fk_pos;
    let inv_k = state.inv_vmag[g_perm];
    let (dj01, dj10, dj11) = ports
        .get_by_host(g_perm)
        .map_or((0.0, 0.0, 0.0), |e| (e.dj[0][1], e.dj[1][0], e.dj[1][1]));

    let (port, perm_to_vm) = border.port_mut_with_vm_map(handle);
    port.u_col.clear();
    port.w_row.clear();
    port.c_row.clear();

    for t in 0..pq {
        let p = start + t;
        let i = ri[p];
        let yi = y[p];
        let vi = state.v[i];
        let va_re = yi.re * ek - yi.im * fk_pos;
        let va_im = yi.re * fk_pos + yi.im * ek;
        let j11_u = vi.im * va_re - vi.re * va_im;
        let j21_u = -(vi.re * va_re + vi.im * va_im);
        port.u_col.push((i, -j21_u * inv_k));
        port.u_col.push((n_active + i, j11_u * inv_k));

        let (j11_w, j21_w) = row_q_pair(y[grid.mirror[p]], ek, fk_neg, vi);
        port.w_row.push((i, j21_w));
        port.w_row.push((n_active + i, j11_w * state.inv_vmag[i]));
    }
    for t in pq..active {
        let p = start + t;
        let i = ri[p];
        let yi = y[p];
        let vi = state.v[i];

        let va_re = yi.re * ek - yi.im * fk_pos;
        let va_im = yi.re * fk_pos + yi.im * ek;
        let j11_u = vi.im * va_re - vi.re * va_im;
        let j21_u = -(vi.re * va_re + vi.im * va_im);
        let mut u_val = -j21_u * inv_k;
        if i == g_perm {
            u_val += state.s_calc_grid[g_perm].re * inv_k + dj01;
        } else if let Some(pe) = ports.get_by_host(i) {
            if pe.kappa != 0.0 {
                u_val -= pe.kappa * (j11_u * inv_k);
            }
        }
        port.u_col.push((i, u_val));

        let (j11_w, j21_w) = row_q_pair(y[grid.mirror[p]], ek, fk_neg, vi);
        let dq_dtheta = if i == g_perm {
            j21_w + state.s_calc_grid[g_perm].re + dj10
        } else {
            j21_w
        };
        port.w_row.push((i, dq_dtheta));

        let b_col = perm_to_vm[i];
        if b_col != usize::MAX {
            let mut c_val = j11_w * state.inv_vmag[i];
            if i == g_perm {
                c_val += state.s_calc_grid[g_perm].im * inv_k + dj11;
            }
            port.c_row.push((b_col, c_val));
        }
    }
    // Slack neighbors (including `i == g_perm` itself when a Slack bus clamps at Q_lim -> Qtheta!)
    for t in active..col_len {
        let p = start + t;
        let i = ri[p];
        let b_col = perm_to_vm[i];
        if b_col != usize::MAX {
            let vi = state.v[i];
            let (j11_w, _) = row_q_pair(y[grid.mirror[p]], ek, fk_neg, vi);
            let mut c_val = j11_w * state.inv_vmag[i];
            if i == g_perm {
                c_val += state.s_calc_grid[g_perm].im * inv_k + dj11;
            }
            port.c_row.push((b_col, c_val));
        }
    }
    port.phi = phi;
}

fn meshed_pv_register_border_system(
    grid: Res<HostGrid>,
    cfg: Res<QlimControlConfig>,
    mut ports: ResMut<PortStampTable>,
    mut border: ResMut<BorderTable>,
    mut state: ResMut<HostState>,
    mut q: Query<(&MeshedPvSpec, &mut MeshedPvState)>,
    mut term_q: Query<(&TerminalUnitSpec, &mut TerminalUnitState)>,
) {
    if !cfg.enable_local_qlim || !cfg.qlim_active {
        for (_, mut st) in &mut q {
            st.border_handle = None;
        }
        return;
    }

    let alpha_load = state.loading_alpha;
    let mut any_snapped = false;
    if cfg.purpose.allows_reclassify() {
        for (spec, mut st) in &mut q {
            let s = spec.local.perm_bus;
            let q_gen = state.s_calc_total[s].im - alpha_load * spec.local.q_fixed_pu;
            let prev = st.mode;
            let new_mode = classify_local_pv(
                q_gen,
                state.v_m[s],
                &spec.local,
                cfg.gamma_scale * spec.local.b_scale,
                prev,
                cfg.allows_release(),
            );
            if new_mode == LocalPvMode::Pv && prev != LocalPvMode::Pv {
                let va_s = state.v_a[s];
                state.set_bus_polar(s, spec.local.v_set_pu, va_s);
                any_snapped = true;
            }
            st.mode = new_mode;
        }
    }

    if any_snapped {
        refresh_after_pv_snap(&grid, &cfg, &mut ports, &mut state, &mut term_q);
    }

    let mut inact_err = 0.0_f64;
    for (spec, mut st) in &mut q {
        let s = spec.local.perm_bus;
        if st.mode != LocalPvMode::Pv {
            st.border_handle = Some(border.alloc_port(Some(s)));
        } else {
            st.border_handle = None;
            let q_gen = state.s_calc_total[s].im - alpha_load * spec.local.q_fixed_pu;
            inact_err = inact_err
                .max(q_gen - spec.local.q_max_pu)
                .max(spec.local.q_min_pu - q_gen);
        }
    }
    if cfg.purpose.allows_reclassify() {
        state.extra_mismatch = state.extra_mismatch.max(inact_err);
    }
}

fn refresh_after_pv_snap(
    grid: &HostGrid,
    cfg: &QlimControlConfig,
    ports: &mut PortStampTable,
    state: &mut HostState,
    term_q: &mut Query<(&TerminalUnitSpec, &mut TerminalUnitState)>,
) {
    compute_grid_power_and_inv_vmag(grid, state);
    let n_active = grid.n_active();
    let npq = grid.npq;
    let alpha = state.loading_alpha;
    for (spec, mut ust) in term_q.iter_mut() {
        let s = spec.host_perm_s;
        if s >= npq && s < n_active {
            let old_e = ust.last_stamp;
            let (new_e, eq_err, inact_err) = condense_terminal_unit(
                spec,
                &mut ust,
                state.v[s],
                state.v_m[s],
                state.inv_vmag[s],
                alpha,
                true,
                true,
                cfg.allows_release(),
                cfg.gamma_scale,
            );
            ports.accumulate(stamp_delta(s, &old_e, &new_e));
            state.extra_mismatch = state.extra_mismatch.max(eq_err).max(inact_err);
        }
    }
    state.s_calc_total.copy_from_slice(&state.s_calc_grid);
    for e in &ports.entries {
        state.s_calc_total[e.host_perm_s] += e.s_port;
    }
}

fn meshed_pv_emit_border_system(
    grid: Res<HostGrid>,
    ports: Res<PortStampTable>,
    mut border: ResMut<BorderTable>,
    mut state: ResMut<HostState>,
    q: Query<(&MeshedPvSpec, &MeshedPvState)>,
) {
    let alpha_load = state.loading_alpha;
    let mut extra = 0.0_f64;
    for (spec, st) in &q {
        let Some(handle) = st.border_handle else {
            continue;
        };
        let s = spec.local.perm_bus;
        let q_gen = state.s_calc_total[s].im - alpha_load * spec.local.q_fixed_pu;
        let phys_res = match st.mode {
            LocalPvMode::QMax => q_gen - spec.local.q_max_pu,
            LocalPvMode::QMin => q_gen - spec.local.q_min_pu,
            LocalPvMode::Pv => 0.0,
        };
        let df1 = ports.get_by_host(s).map_or(0.0, |e| e.df[1]);
        extra = extra.max(phys_res.abs());
        emit_host_pv_border_pure(
            &grid,
            &ports,
            &mut border,
            &state,
            s,
            handle,
            phys_res + df1,
        );
    }
    state.extra_mismatch = state.extra_mismatch.max(extra);
}

/// Plugin enabling on-demand Schur Q-limit enforcement on meshed host PV buses.
#[derive(Default)]
pub struct MeshedPvPlugin;

impl Plugin for MeshedPvPlugin {
    fn build(&self, app: &mut App) {
        crate::kron_ecs::nonsmooth_cpf::events::meshed_events(app);
        if !app.is_plugin_added::<ConstraintSchedulePlugin>() {
            app.add_plugins(ConstraintSchedulePlugin);
        }
        register_checkpoint_component::<MeshedPvState>(app);
        app.add_systems(SolverReset, |mut q: Query<&mut MeshedPvState>| {
            for mut st in &mut q {
                *st = MeshedPvState::default();
            }
        });
        app.add_systems(
            SolverPre,
            (
                meshed_pv_register_border_system.in_set(PreSet::RegisterVmBorders),
                meshed_pv_emit_border_system.in_set(PreSet::EmitBorders),
            ),
        );
    }
}
