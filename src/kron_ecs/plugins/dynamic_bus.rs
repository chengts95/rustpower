//! Global-Dynamic Augmented Bus Plugin (`DynamicBusPlugin`).
//!
//! Assembles `(theta, |V|)` border ports for every [`DynamicAugmentedBus`] (`perm >= n_active`)
//! completely outside `JacobianOperator`'s static `[PQ | PV]` block:
//! - When voltage-pinned: writes `1.0` on diagonal (zero `dQ/dx` work);
//! - When angle-pinned: writes `1.0` on diagonal (zero `dP/dx` work);
//! - When limit-clamped or free: switches in-place to exact physical `dP/dx` / `dQ/dx` with zero
//!   symbolic refactorization.
//!
//! Cross-bus coordination plugins (`DistributedSlack`, `CoordinatedRvc`, future tie-line/angle-diff
//! plugins) communicate strictly through [`DynamicBusTable`] — zero cross-plugin imports!

use bevy_app::{App, Plugin};
use bevy_ecs::prelude::*;

use crate::qlim::kernels::LocalPvMode;

use super::{
    super::{
        constraint_world::DynamicAugmentedBus,
        contract::{
            BorderTable, CompileSet, CustomBorderRegistry, HostGrid, HostState, PortStampTable,
            PreSet, SolverCompile, SolverPre, SolverReset,
        },
        global_native::is_native_global,
    },
    HostBusEntities, HostBusIndex, LocalActiveSlack, LocalPReaction, LocalQReaction,
    LocalReactiveCtrl, PinVa, PinVm, QlimControlConfig,
    slack_constraints::{diag_abs_b, eval_box_mcp_stateless},
};

/// Channel bridging cross-bus coordination plugins (`DistributedSlack`, `CoordinatedRvc`, etc.)
/// to Global-Dynamic buses (`DynamicAugmentedBus`) with zero cross-plugin imports.
#[derive(Resource, Clone, Debug, Default)]
pub struct DynamicBusTable {
    /// Compiled `CustomBorderRegistry` slot IDs per host bus (`usize::MAX` if non-dynamic).
    pub perm_to_va_slot: Vec<usize>,
    pub perm_to_vm_slot: Vec<usize>,
    /// Per-iteration `BorderTable` port indices (`usize::MAX` if non-dynamic).
    pub perm_to_va_handle: Vec<usize>,
    pub perm_to_vm_handle: Vec<usize>,
    /// Per-iteration active/reactive coordination injections & unsaturated `(coord_port, -weight)` links.
    pub active_inj: Vec<f64>,
    pub active_link: Vec<Option<(usize, f64)>>,
    pub reactive_inj: Vec<f64>,
    pub reactive_link: Vec<Option<(usize, f64)>>,
    pub has_dynamic_buses: bool,
}

impl DynamicBusTable {
    pub fn reset_slots(&mut self, n_host: usize) {
        self.perm_to_va_slot.clear();
        self.perm_to_va_slot.resize(n_host, usize::MAX);
        self.perm_to_vm_slot.clear();
        self.perm_to_vm_slot.resize(n_host, usize::MAX);
    }

    pub fn reset_iteration(&mut self, n_host: usize) {
        self.perm_to_va_handle.clear();
        self.perm_to_va_handle.resize(n_host, usize::MAX);
        self.perm_to_vm_handle.clear();
        self.perm_to_vm_handle.resize(n_host, usize::MAX);
        self.active_inj.clear();
        self.active_inj.resize(n_host, 0.0);
        self.active_link.clear();
        self.active_link.resize(n_host, None);
        self.reactive_inj.clear();
        self.reactive_inj.resize(n_host, 0.0);
        self.reactive_link.clear();
        self.reactive_link.resize(n_host, None);
        self.has_dynamic_buses = false;
    }

    #[inline]
    pub fn va_slot(&self, perm: usize) -> Option<usize> {
        self.perm_to_va_slot
            .get(perm)
            .copied()
            .filter(|&s| s != usize::MAX)
    }

    #[inline]
    pub fn vm_slot(&self, perm: usize) -> Option<usize> {
        self.perm_to_vm_slot
            .get(perm)
            .copied()
            .filter(|&s| s != usize::MAX)
    }

    #[inline]
    pub fn va_handle(&self, perm: usize) -> Option<usize> {
        self.perm_to_va_handle
            .get(perm)
            .copied()
            .filter(|&h| h != usize::MAX)
    }

    #[inline]
    pub fn vm_handle(&self, perm: usize) -> Option<usize> {
        self.perm_to_vm_handle
            .get(perm)
            .copied()
            .filter(|&h| h != usize::MAX)
    }

    #[inline]
    pub fn record_active_coord(
        &mut self,
        perm: usize,
        p_val: f64,
        unsat_link: Option<(usize, f64)>,
    ) {
        if perm < self.active_inj.len() {
            self.active_inj[perm] += p_val;
            if let Some(link) = unsat_link {
                self.active_link[perm] = Some(link);
            }
        }
    }

    #[inline]
    pub fn record_reactive_coord(
        &mut self,
        perm: usize,
        q_val: f64,
        unsat_link: Option<(usize, f64)>,
    ) {
        if perm < self.reactive_inj.len() {
            self.reactive_inj[perm] += q_val;
            if let Some(link) = unsat_link {
                self.reactive_link[perm] = Some(link);
            }
        }
    }
}

/// Plugin managing [`DynamicAugmentedBus`] slot reservation and border assembly in Global-Dynamic mode.
#[derive(Default)]
pub struct DynamicBusPlugin;

impl Plugin for DynamicBusPlugin {
    fn build(&self, app: &mut App) {
        if !app.world().contains_resource::<DynamicBusTable>() {
            app.insert_resource(DynamicBusTable::default());
        }
        app.add_systems(SolverReset, dynamic_bus_reset_system);
        app.add_systems(
            SolverCompile,
            reserve_dynamic_bus_slots_system
                .in_set(CompileSet::ReserveDynamicBuses)
                .run_if(not(is_native_global)),
        );
        app.add_systems(
            SolverPre,
            (
                register_dynamic_bus_borders_system
                    .in_set(PreSet::RegisterVmBorders)
                    .run_if(not(is_native_global)),
                emit_dynamic_bus_borders_system
                    .in_set(PreSet::EmitDynamicBuses)
                    .run_if(not(is_native_global)),
            ),
        );
    }
}

fn dynamic_bus_reset_system(mut q: Query<&mut DynamicAugmentedBus>) {
    for mut d in &mut q {
        d.va_border_handle = None;
        d.vm_border_handle = None;
        d.q_mode = None;
    }
}

/// `CompileSet::ReserveDynamicBuses`: allocate `(va, vm)` slots in `CustomBorderRegistry` for every
/// [`DynamicAugmentedBus`] and record neighbor cross-links so cross-bus plugins can reference them.
fn reserve_dynamic_bus_slots_system(
    grid: Res<HostGrid>,
    state: Res<HostState>,
    mut reg: ResMut<CustomBorderRegistry>,
    mut table: ResMut<DynamicBusTable>,
    mut q_dyn: Query<(&HostBusIndex, &mut DynamicAugmentedBus)>,
) {
    if state.last_error.is_some() {
        return;
    }
    let n_host = grid.n_host;
    let n_active = grid.n_active();
    let npq = grid.npq;
    table.reset_slots(n_host);

    // Pass 1: assign `(va_slot, vm_slot)` for every DynamicAugmentedBus.
    let mut buses: Vec<(usize, usize, usize)> = Vec::new();
    for (perm, mut db) in &mut q_dyn {
        let g = perm.0;
        if g < n_active || g >= n_host {
            db.va_custom_slot = None;
            db.vm_custom_slot = None;
            continue;
        }
        let va_id = reg.push(Vec::new(), Vec::new(), Vec::new());
        let vm_id = reg.push(Vec::new(), Vec::new(), Vec::new());
        db.va_custom_slot = Some(va_id);
        db.vm_custom_slot = Some(vm_id);
        table.perm_to_va_slot[g] = va_id;
        table.perm_to_vm_slot[g] = vm_id;
        buses.push((g, va_id, vm_id));
    }

    // Pass 2: populate exact `(u_rows, w_cols, c_custom_cols)` for each dynamic bus's neighbor stencil.
    for &(g, va_id, vm_id) in &buses {
        let mut u_rows = Vec::new();
        let mut w_cols = Vec::new();
        let mut c_cols = Vec::new();
        let start = grid.y_host.col_offsets()[g];
        let end = grid.y_host.col_offsets()[g + 1];
        for p in start..end {
            let i = grid.y_host.row_indices()[p];
            if i < npq {
                u_rows.push(i);
                u_rows.push(n_active + i);
                w_cols.push(i);
                w_cols.push(n_active + i);
            } else if i < n_active {
                u_rows.push(i);
                w_cols.push(i);
            } else if table.perm_to_va_slot[i] != usize::MAX {
                c_cols.push(table.perm_to_va_slot[i]);
                c_cols.push(table.perm_to_vm_slot[i]);
            }
        }
        // Replace empty placeholder reservations in-place (preserving exact slot IDs).
        // `reg.staged` is private, so push_with_custom_cols wasn't used yet — use a clean helper.
        reg.set_staged_pattern(
            va_id,
            u_rows.clone(),
            w_cols.clone(),
            Vec::new(),
            c_cols.clone(),
        );
        reg.set_staged_pattern(vm_id, u_rows, w_cols, Vec::new(), c_cols);
    }
}

/// `PreSet::RegisterVmBorders`: pre-allocate `(va_handle, vm_handle)` for every dynamic bus so
/// cross-bus plugins (`EmitBorders`) can look up handles in `DynamicBusTable`.
fn register_dynamic_bus_borders_system(
    grid: Res<HostGrid>,
    mut border: ResMut<BorderTable>,
    mut table: ResMut<DynamicBusTable>,
    mut q_dyn: Query<(&HostBusIndex, &mut DynamicAugmentedBus)>,
) {
    let n_host = grid.n_host;
    let n_active = grid.n_active();
    table.reset_iteration(n_host);

    for (perm, mut db) in &mut q_dyn {
        let g = perm.0;
        if g < n_active || g >= n_host {
            db.va_border_handle = None;
            db.vm_border_handle = None;
            continue;
        }
        table.has_dynamic_buses = true;
        let va_h = border.alloc_custom_port(db.va_custom_slot.unwrap_or(0));
        let vm_h = border.alloc_custom_port(db.vm_custom_slot.unwrap_or(0));
        border.port_mut(va_h).dynamic_va_bus = Some(g);
        border.port_mut(vm_h).dynamic_vm_bus = Some(g);
        db.va_border_handle = Some(va_h);
        db.vm_border_handle = Some(vm_h);
        table.perm_to_va_handle[g] = va_h.0;
        table.perm_to_vm_handle[g] = vm_h.0;
    }
}

/// `PreSet::EmitDynamicBuses`: emit exact sparse `(u_col, w_row, c_row, phi)` for every
/// [`DynamicAugmentedBus`] using coordination links staged in [`DynamicBusTable`].
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn emit_dynamic_bus_borders_system(
    grid: Res<HostGrid>,
    cfg: Res<QlimControlConfig>,
    ports: Res<PortStampTable>,
    buses: Res<HostBusEntities>,
    table: Res<DynamicBusTable>,
    mut border: ResMut<BorderTable>,
    mut state: ResMut<HostState>,
    mut q_dyn: Query<(
        &HostBusIndex,
        &mut DynamicAugmentedBus,
        Option<&PinVa>,
        Option<&LocalActiveSlack>,
        Option<&mut LocalPReaction>,
        Option<&PinVm>,
        Option<&LocalReactiveCtrl>,
        Option<&mut LocalQReaction>,
    )>,
) {
    if !table.has_dynamic_buses || state.last_error.is_some() {
        return;
    }
    let n_active = grid.n_active();
    let npq = grid.npq;
    let iter = state.iter;
    let alpha_load = state.loading_alpha;
    let cp = grid.y_host.col_offsets();
    let ri = grid.y_host.row_indices();
    let y = grid.y_host.values();
    let mut extra = 0.0_f64;

    for (perm, mut db, pin_va, act_p, react_p, pin_vm, act_q, react_q) in &mut q_dyn {
        let g = perm.0;
        let (Some(va_h), Some(vm_h)) = (db.va_border_handle, db.vm_border_handle) else {
            continue;
        };
        let vg = state.v[g];
        let vmg = state.v_m[g];
        let inv_vg = state.inv_vmag[g];
        let s_grid_g = state.s_calc_grid[g];
        let start = cp[g];
        let end = cp[g + 1];

        let (dj00, dj01, dj10, dj11, df0, df1) =
            ports
                .get_by_host(g)
                .map_or((0.0, 0.0, 0.0, 0.0, 0.0, 0.0), |e| {
                    (
                        e.dj[0][0], e.dj[0][1], e.dj[1][0], e.dj[1][1], e.df[0], e.df[1],
                    )
                });

        // 1. Coupling columns `U_va(g)` and `U_vm(g)` into static rows `0..n_active`.
        for p in start..end {
            let i = ri[p];
            if i < n_active {
                let c_ig = state.v[i] * (y[p] * vg).conj();
                let va_port = border.port_mut(va_h);
                va_port.u_col.push((i, c_ig.im));
                if i < npq {
                    va_port.u_col.push((n_active + i, -c_ig.re));
                }
                let vm_port = border.port_mut(vm_h);
                vm_port.u_col.push((i, c_ig.re * inv_vg));
                if i < npq {
                    vm_port.u_col.push((n_active + i, c_ig.im * inv_vg));
                }
            }
        }

        // 2. Active-power / phase-angle row (`va_h`) — zero `dP/dx` when angle-pinned!
        let p_fixed = grid.effective_s_inj(g, alpha_load).re;
        let p_gen = state.s_calc_total[g].re - p_fixed;
        let mut emit_phys_p = true;
        let mut p_spec_extra = table.active_inj[g];
        if let (Some(pin), Some(act)) = (pin_va, act_p) {
            if let Some(mut rp) = react_p {
                rp.value = p_gen - act.base_pu;
                rp.border_handle = None;
            }
            if act.enforce_limits && iter == 0 {
                state.force_continue = true;
            }
            let enforce_p = act.enforce_limits && iter >= 1;
            if db.sole_va_on_island {
                if act.enforce_limits && (p_gen > act.max_pu + 1e-7 || p_gen < act.min_pu - 1e-7) {
                    if iter >= 2 {
                        state.last_error = Some(format!(
                            "ActivePowerExhausted: sole bounded Slack on island {} exceeded P_lim ({p_gen:.4} not in [{:.4}, {:.4}])",
                            buses.island_of_perm[g], act.min_pu, act.max_pu
                        ));
                        return;
                    }
                    state.force_continue = true;
                }
                emit_phys_p = false;
                let va_port = border.port_mut(va_h);
                va_port.c_row.push((va_h.0, 1.0));
                va_port.phi = state.v_a[g] - pin.target_va_rad;
                extra = extra.max(va_port.phi.abs());
            } else {
                let gamma = (cfg.gamma_scale * diag_abs_b(&grid, g)).max(1.0);
                let (reg_p, p_lim) = eval_box_mcp_stateless(
                    p_gen,
                    state.v_a[g],
                    pin.target_va_rad,
                    act.min_pu,
                    act.max_pu,
                    gamma,
                    enforce_p,
                );
                if reg_p {
                    emit_phys_p = false;
                    let va_port = border.port_mut(va_h);
                    va_port.c_row.push((va_h.0, 1.0));
                    va_port.phi = state.v_a[g] - pin.target_va_rad;
                    extra = extra.max(va_port.phi.abs());
                } else {
                    p_spec_extra = p_lim;
                }
            }
        }
        if emit_phys_p {
            let va_port = border.port_mut(va_h);
            for p in start..end {
                let j = ri[p];
                let y_gj = y[grid.mirror[p]];
                if j == g {
                    let dp_dth = -s_grid_g.im - vmg * vmg * y_gj.im + dj00;
                    let dp_dv = (s_grid_g.re + vmg * vmg * y_gj.re) * inv_vg + dj01;
                    va_port.c_row.push((va_h.0, dp_dth));
                    va_port.c_row.push((vm_h.0, dp_dv));
                } else {
                    let c_gj = vg * (y_gj * state.v[j]).conj();
                    let dp_dth = c_gj.im;
                    let dp_dv = c_gj.re * state.inv_vmag[j];
                    if j < npq {
                        va_port.w_row.push((j, dp_dth));
                        va_port.w_row.push((n_active + j, dp_dv));
                    } else if j < n_active {
                        va_port.w_row.push((j, dp_dth));
                    } else if table.perm_to_va_handle[j] != usize::MAX {
                        va_port.c_row.push((table.perm_to_va_handle[j], dp_dth));
                        va_port.c_row.push((table.perm_to_vm_handle[j], dp_dv));
                    }
                }
            }
            if let Some((coord_h, neg_w)) = table.active_link[g] {
                va_port.c_row.push((coord_h, neg_w));
            }
            va_port.phi = p_gen - p_spec_extra + df0;
            extra = extra.max(va_port.phi.abs());
        }

        // 3. Reactive-power / voltage-magnitude row (`vm_h`) — zero `dQ/dx` when voltage-pinned!
        let q_fixed = grid.effective_s_inj(g, alpha_load).im;
        let q_gen = state.s_calc_total[g].im - q_fixed;
        let mut emit_phys_q = true;
        let mut q_spec_extra = table.reactive_inj[g];
        if let (Some(pin), Some(act)) = (pin_vm, act_q) {
            if let Some(mut rq) = react_q {
                rq.value = q_gen - act.base_pu;
                rq.border_handle = None;
            }
            let enforce_q = act.enforce_limits && cfg.enable_local_qlim && cfg.qlim_active;
            if act.enforce_limits && cfg.enable_local_qlim && !cfg.qlim_active {
                state.force_continue = true;
            }
            let gamma = (cfg.gamma_scale * diag_abs_b(&grid, g)).max(1.0);
            let (reg_q, q_lim) = eval_box_mcp_stateless(
                q_gen,
                vmg,
                pin.target_vm_pu,
                act.min_pu,
                act.max_pu,
                gamma,
                enforce_q,
            );
            if reg_q {
                emit_phys_q = false;
                db.q_mode = Some(LocalPvMode::Pv);
                let vm_port = border.port_mut(vm_h);
                vm_port.c_row.push((vm_h.0, 1.0));
                vm_port.phi = vmg - pin.target_vm_pu;
                extra = extra.max(vm_port.phi.abs());
            } else {
                q_spec_extra = q_lim;
                db.q_mode = Some(
                    if (q_lim - act.max_pu).abs() <= (q_lim - act.min_pu).abs() {
                        LocalPvMode::QMax
                    } else {
                        LocalPvMode::QMin
                    },
                );
            }
        } else {
            db.q_mode = None;
        }
        if emit_phys_q {
            let vm_port = border.port_mut(vm_h);
            for p in start..end {
                let j = ri[p];
                let y_gj = y[grid.mirror[p]];
                if j == g {
                    let dq_dth = s_grid_g.re - vmg * vmg * y_gj.re + dj10;
                    let dq_dv = (s_grid_g.im - vmg * vmg * y_gj.im) * inv_vg + dj11;
                    vm_port.c_row.push((va_h.0, dq_dth));
                    vm_port.c_row.push((vm_h.0, dq_dv));
                } else {
                    let c_gj = vg * (y_gj * state.v[j]).conj();
                    let dq_dth = -c_gj.re;
                    let dq_dv = c_gj.im * state.inv_vmag[j];
                    if j < npq {
                        vm_port.w_row.push((j, dq_dth));
                        vm_port.w_row.push((n_active + j, dq_dv));
                    } else if j < n_active {
                        vm_port.w_row.push((j, dq_dth));
                    } else if table.perm_to_va_handle[j] != usize::MAX {
                        vm_port.c_row.push((table.perm_to_va_handle[j], dq_dth));
                        vm_port.c_row.push((table.perm_to_vm_handle[j], dq_dv));
                    }
                }
            }
            if let Some((coord_h, neg_w)) = table.reactive_link[g] {
                vm_port.c_row.push((coord_h, neg_w));
            }
            vm_port.phi = q_gen - q_spec_extra + df1;
            extra = extra.max(vm_port.phi.abs());
        }
    }

    state.extra_mismatch = state.extra_mismatch.max(extra);
}
