//! Native 5-Segment Global Sparse CSC Direct-Fill Solver (`global_native`).
//!
//! Zero `BorderTable` detour, zero `DynamicBusTable`, zero `CustomBorderRegistry`,
//! zero `FlatSlotMap` lookup, zero heap allocations per Newton iteration.
//!
//! Directly exploits the contiguous 5-segment [`HostGrid`] `PermIdx` layout:
//! - `[0 .. npq)`                       : Static PQ (`JacobianOperator::fill`, untouched)
//! - `[npq .. n_active)`                : Static PV (`JacobianOperator::fill`, untouched)
//! - `[n_active .. n_static_buses)`     : Static Slack (0-DOF, statically eliminated)
//! - `[n_static_buses .. n_host)`       : Dynamic Buses (`n_dyn`, direct-write CSC stencils;
//!                                        single `1.0` diagonal write with zero `dP/dx`/`dQ/dx` when pinned!)
//! - `[n_host .. n_host + n_aux)`       : External Augmented Entities (`n_aux`: `DistributedSlack`,
//!                                        `CoordinatedRvc`, VSC `PccVoltage`; scalar state in `HostState::z`)

use std::time::Instant;

use bevy_ecs::prelude::*;
use num_complex::Complex64;

use crate::{
    basic::{jacobian_operator::JacobianBlock, solver::Solve},
    qlim::kernels::{LocalPvMode, RemoteMode},
};

use super::{
    constraint_world::*, contract::*, kernel::*, plugins::slack_constraints::*, plugins::*,
    v2_model::*,
};

#[derive(Clone, Copy, Debug)]
struct DynBusStencil {
    perm: usize,
    diag_va_pos: usize,
    diag_vm_pos: usize,
    edge_start: usize,
    edge_end: usize,
}

#[derive(Clone, Copy, Debug)]
struct DynEdgePos {
    neighbor: usize,
    y_pos: usize,
    mirror_pos: usize,
    u_va_p: usize,
    u_va_q: usize,
    u_vm_p: usize,
    u_vm_q: usize,
    p_row_va: usize,
    p_row_vm: usize,
    q_row_va: usize,
    q_row_vm: usize,
}

#[derive(Clone, Copy, Debug)]
struct AuxStencil {
    diag_pos: usize,
    sensor_pos: usize,
    member_start: usize,
    member_end: usize,
    vsc_p_pos: usize,
    vsc_q_pos: usize,
}

/// Run condition identifying the Native 5-Segment Global CSC path (`ConstraintSubWorld` + `GlobalAugmentedMatrixPlugin`).
pub fn is_native_global(
    topo: Option<Res<ConstraintTopology>>,
    native: Option<Res<NativeGlobalWorkspace>>,
) -> bool {
    topo.is_some() && native.is_some()
}

/// Pure flat-array CSC direct-fill workspace for the Native 5-Segment Global solver.
#[derive(Resource, Default)]
pub struct NativeGlobalWorkspace {
    compiled_generation: u64,
    dyn_stencils: Vec<DynBusStencil>,
    dyn_edges: Vec<DynEdgePos>,
    aux_stencils: Vec<AuxStencil>,
    aux_member_pos: Vec<usize>,
    /// All CSC value indices outside `J_0` (cleared to `0.0` in one linear sweep per iteration).
    all_tail_positions: Vec<usize>,
    // Per-iteration mode & RHS arrays (zero alloc after compile).
    dyn_p_extra: Vec<f64>,
    dyn_q_extra: Vec<f64>,
    dyn_emit_phys_p: Vec<bool>,
    dyn_emit_phys_q: Vec<bool>,
    dyn_va_rhs: Vec<f64>,
    dyn_vm_rhs: Vec<f64>,
    aux_active: Vec<bool>,
    aux_rhs: Vec<f64>,
    aux_member_weight: Vec<f64>,
    aux_vsc_u: Vec<[f64; 2]>,
    rhs: Vec<f64>,
}

#[inline]
fn find_csc_pos(col_ptrs: &[usize], row_indices: &[usize], row: usize, col: usize) -> usize {
    let start = col_ptrs[col];
    let end = col_ptrs[col + 1];
    let offset = row_indices[start..end]
        .binary_search(&row)
        .expect("native global CSC entry must be pre-reserved");
    start + offset
}

impl NativeGlobalWorkspace {
    pub fn invalidate(&mut self) {
        self.compiled_generation = 0;
    }

    fn ensure_iter_buffers(&mut self, n_dyn: usize, n_aux: usize) {
        self.dyn_p_extra.resize(n_dyn, 0.0);
        self.dyn_q_extra.resize(n_dyn, 0.0);
        self.dyn_emit_phys_p.resize(n_dyn, false);
        self.dyn_emit_phys_q.resize(n_dyn, false);
        self.dyn_va_rhs.resize(n_dyn, 0.0);
        self.dyn_vm_rhs.resize(n_dyn, 0.0);
        self.aux_active.resize(n_aux, false);
        self.aux_rhs.resize(n_aux, 0.0);
        self.aux_vsc_u.resize(n_aux, [0.0; 2]);
        self.dyn_p_extra.fill(0.0);
        self.dyn_q_extra.fill(0.0);
        self.dyn_emit_phys_p.fill(false);
        self.dyn_emit_phys_q.fill(false);
        self.dyn_va_rhs.fill(0.0);
        self.dyn_vm_rhs.fill(0.0);
        self.aux_active.fill(false);
        self.aux_rhs.fill(0.0);
        self.aux_member_weight.fill(0.0);
        self.aux_vsc_u.fill([0.0; 2]);
    }

    #[allow(clippy::too_many_arguments)]
    fn rebuild<S: Solve + Send + Sync + 'static>(
        &mut self,
        compile_gen: u64,
        grid: &HostGrid,
        q_ds: &Query<(&PermIdx, &DistributedSlack)>,
        q_rvc: &Query<(&PermIdx, &CoordinatedRvc)>,
        q_vsc: &Query<(&PermIdx, &PowerPort, &VscConverter, &VscControl)>,
        q_star: &Query<(&PermIdx, &PowerPort, &StarPlant)>,
        ws: &mut MatrixWorkspace<S>,
    ) {
        let n0 = grid.n_state();
        let npq = grid.npq;
        let n_active = grid.n_active();
        let n_static = grid.n_static_buses();
        let n_dyn = grid.n_dyn;
        let n_aux = grid.n_aux;
        let n_mat = grid.global_mat_dim();

        let cp = grid.y_host.col_offsets();
        let ri = grid.y_host.row_indices();

        // 1. Collect CSC row lists for every column:
        //    - cols `0..n0`: only tail rows `>= n0` (prefix `0..n0` comes verbatim from `grid.j_pat`)
        //    - cols `n0..n_mat`: full row lists
        let mut extra_rows: Vec<Vec<usize>> = vec![Vec::new(); n_mat];

        for d in 0..n_dyn {
            let g = n_static + d;
            let va_g = n0 + 2 * d;
            let vm_g = va_g + 1;
            extra_rows[va_g].push(va_g);
            extra_rows[vm_g].push(vm_g);

            for p in cp[g]..cp[g + 1] {
                let i = ri[p];
                if i < npq {
                    // Column g -> static PQ rows (i, n_active+i)
                    extra_rows[va_g].push(i);
                    extra_rows[va_g].push(n_active + i);
                    extra_rows[vm_g].push(i);
                    extra_rows[vm_g].push(n_active + i);
                    // Static PQ cols (i, n_active+i) -> dynamic rows (va_g, vm_g)
                    extra_rows[i].push(va_g);
                    extra_rows[i].push(vm_g);
                    extra_rows[n_active + i].push(va_g);
                    extra_rows[n_active + i].push(vm_g);
                } else if i < n_active {
                    // Column g -> static PV row i
                    extra_rows[va_g].push(i);
                    extra_rows[vm_g].push(i);
                    // Static PV col i -> dynamic rows (va_g, vm_g)
                    extra_rows[i].push(va_g);
                    extra_rows[i].push(vm_g);
                } else if grid.is_dynamic_bus(i) {
                    let va_i = grid.global_va_idx(i);
                    let vm_i = va_i + 1;
                    extra_rows[va_g].push(va_i);
                    extra_rows[va_g].push(vm_i);
                    extra_rows[vm_g].push(va_i);
                    extra_rows[vm_g].push(vm_i);
                }
            }
        }

        // Gather external aux footprints ordered strictly by `a = perm - n_host`.
        struct AuxRaw {
            sensor_col: usize,
            member_rows: Vec<usize>,
            vsc_p_row: usize,
            vsc_q_row: usize,
        }
        let mut aux_raw: Vec<AuxRaw> = (0..n_aux)
            .map(|_| AuxRaw {
                sensor_col: usize::MAX,
                member_rows: Vec::new(),
                vsc_p_row: usize::MAX,
                vsc_q_row: usize::MAX,
            })
            .collect();

        for (perm, ds) in q_ds {
            if !grid.is_aux_perm(perm.0) {
                continue;
            }
            let a = perm.0 - grid.n_host;
            let aux_col = n0 + 2 * n_dyn + a;
            let sensor_col = grid.global_va_idx(ds.sensor_perm);
            aux_raw[a].sensor_col = sensor_col;
            if sensor_col != usize::MAX {
                extra_rows[sensor_col].push(aux_col);
            }
            for m in &ds.members {
                let r = grid.global_va_idx(m.perm);
                aux_raw[a].member_rows.push(r);
                if r != usize::MAX {
                    extra_rows[aux_col].push(r);
                }
            }
        }
        for (perm, rvc) in q_rvc {
            if !grid.is_aux_perm(perm.0) {
                continue;
            }
            let a = perm.0 - grid.n_host;
            let aux_col = n0 + 2 * n_dyn + a;
            let sensor_col = grid.global_vm_idx(rvc.sensor_perm);
            aux_raw[a].sensor_col = sensor_col;
            if sensor_col != usize::MAX {
                extra_rows[sensor_col].push(aux_col);
            }
            for m in &rvc.members {
                let r = grid.global_vm_idx(m.perm);
                aux_raw[a].member_rows.push(r);
                if r != usize::MAX {
                    extra_rows[aux_col].push(r);
                }
            }
        }
        for (perm, port, conv, ctrl) in q_vsc {
            if !conv.in_service
                || !matches!(ctrl.reactive, VscReactiveControl::PccVoltage { .. })
                || !grid.is_aux_perm(perm.0)
            {
                continue;
            }
            let a = perm.0 - grid.n_host;
            let aux_col = n0 + 2 * n_dyn + a;
            let bus = port.bus;
            let sensor_col = grid.global_vm_idx(bus);
            let p_row = grid.global_va_idx(bus);
            let q_row = grid.global_vm_idx(bus);
            aux_raw[a].sensor_col = sensor_col;
            aux_raw[a].vsc_p_row = p_row;
            aux_raw[a].vsc_q_row = q_row;
            if sensor_col != usize::MAX {
                extra_rows[sensor_col].push(aux_col);
            }
            if p_row != usize::MAX {
                extra_rows[aux_col].push(p_row);
            }
            if q_row != usize::MAX {
                extra_rows[aux_col].push(q_row);
            }
        }
        for (perm, port, plant) in q_star {
            if !plant.in_service || !grid.is_aux_perm(perm.0) {
                continue;
            }
            let a = perm.0 - grid.n_host;
            let aux_col = n0 + 2 * n_dyn + a;
            let bus = port.bus;
            let sensor_col = grid.global_vm_idx(bus);
            let p_row = grid.global_va_idx(bus);
            let q_row = grid.global_vm_idx(bus);
            aux_raw[a].sensor_col = sensor_col;
            aux_raw[a].vsc_p_row = p_row;
            aux_raw[a].vsc_q_row = q_row;
            if sensor_col != usize::MAX {
                extra_rows[sensor_col].push(aux_col);
            }
            if p_row != usize::MAX {
                extra_rows[aux_col].push(p_row);
            }
            if q_row != usize::MAX {
                extra_rows[aux_col].push(q_row);
            }
        }
        for a in 0..n_aux {
            let aux_col = n0 + 2 * n_dyn + a;
            extra_rows[aux_col].push(aux_col);
        }

        // 2. Build CSC `col_ptrs` and `row_indices` in one linear pass (preserving exact `j_pat` prefix).
        let base_nnz = grid.j_pat.j_row_indices.len();
        let extra_est: usize = extra_rows.iter().map(Vec::len).sum();
        ws.col_ptrs.clear();
        ws.col_ptrs.reserve(n_mat + 1);
        ws.row_indices.clear();
        ws.row_indices.reserve(base_nnz + extra_est);
        self.all_tail_positions.clear();
        self.all_tail_positions.reserve(extra_est);

        ws.col_ptrs.push(0);
        for (col, rows) in extra_rows.iter_mut().enumerate().take(n0) {
            let start = grid.j_pat.j_col_ptrs[col];
            let end = grid.j_pat.j_col_ptrs[col + 1];
            ws.row_indices
                .extend_from_slice(&grid.j_pat.j_row_indices[start..end]);
            rows.sort_unstable();
            rows.dedup();
            for &row in rows.iter() {
                let pos = ws.row_indices.len();
                ws.row_indices.push(row);
                self.all_tail_positions.push(pos);
            }
            ws.col_ptrs.push(ws.row_indices.len());
        }
        for rows in extra_rows.iter_mut().skip(n0) {
            rows.sort_unstable();
            rows.dedup();
            for &row in rows.iter() {
                let pos = ws.row_indices.len();
                ws.row_indices.push(row);
                self.all_tail_positions.push(pos);
            }
            ws.col_ptrs.push(ws.row_indices.len());
        }

        // 3. Precompute direct `usize` CSC value offsets ONCE (zero lookup during Newton!).
        self.dyn_stencils.clear();
        self.dyn_stencils.reserve(n_dyn);
        self.dyn_edges.clear();
        for d in 0..n_dyn {
            let g = n_static + d;
            let va_g = n0 + 2 * d;
            let vm_g = va_g + 1;
            let diag_va_pos = find_csc_pos(&ws.col_ptrs, &ws.row_indices, va_g, va_g);
            let diag_vm_pos = find_csc_pos(&ws.col_ptrs, &ws.row_indices, vm_g, vm_g);
            let edge_start = self.dyn_edges.len();
            for p in cp[g]..cp[g + 1] {
                let j = ri[p];
                let u_va_p = if j < n_active {
                    find_csc_pos(&ws.col_ptrs, &ws.row_indices, j, va_g)
                } else {
                    usize::MAX
                };
                let u_va_q = if j < npq {
                    find_csc_pos(&ws.col_ptrs, &ws.row_indices, n_active + j, va_g)
                } else {
                    usize::MAX
                };
                let u_vm_p = if j < n_active {
                    find_csc_pos(&ws.col_ptrs, &ws.row_indices, j, vm_g)
                } else {
                    usize::MAX
                };
                let u_vm_q = if j < npq {
                    find_csc_pos(&ws.col_ptrs, &ws.row_indices, n_active + j, vm_g)
                } else {
                    usize::MAX
                };

                let j_va_col = grid.global_va_idx(j);
                let j_vm_col = grid.global_vm_idx(j);
                let p_row_va = if j_va_col != usize::MAX {
                    find_csc_pos(&ws.col_ptrs, &ws.row_indices, va_g, j_va_col)
                } else {
                    usize::MAX
                };
                let p_row_vm = if j_vm_col != usize::MAX {
                    find_csc_pos(&ws.col_ptrs, &ws.row_indices, va_g, j_vm_col)
                } else {
                    usize::MAX
                };
                let q_row_va = if j_va_col != usize::MAX {
                    find_csc_pos(&ws.col_ptrs, &ws.row_indices, vm_g, j_va_col)
                } else {
                    usize::MAX
                };
                let q_row_vm = if j_vm_col != usize::MAX {
                    find_csc_pos(&ws.col_ptrs, &ws.row_indices, vm_g, j_vm_col)
                } else {
                    usize::MAX
                };

                self.dyn_edges.push(DynEdgePos {
                    neighbor: j,
                    y_pos: p,
                    mirror_pos: grid.mirror[p],
                    u_va_p,
                    u_va_q,
                    u_vm_p,
                    u_vm_q,
                    p_row_va,
                    p_row_vm,
                    q_row_va,
                    q_row_vm,
                });
            }
            let edge_end = self.dyn_edges.len();
            self.dyn_stencils.push(DynBusStencil {
                perm: g,
                diag_va_pos,
                diag_vm_pos,
                edge_start,
                edge_end,
            });
        }

        self.aux_stencils.clear();
        self.aux_stencils.reserve(n_aux);
        self.aux_member_pos.clear();
        for (a, raw) in aux_raw.iter().enumerate() {
            let aux_col = n0 + 2 * n_dyn + a;
            let diag_pos = find_csc_pos(&ws.col_ptrs, &ws.row_indices, aux_col, aux_col);
            let sensor_pos = if raw.sensor_col != usize::MAX {
                find_csc_pos(&ws.col_ptrs, &ws.row_indices, aux_col, raw.sensor_col)
            } else {
                usize::MAX
            };
            let member_start = self.aux_member_pos.len();
            for &r in &raw.member_rows {
                let pos = if r != usize::MAX {
                    find_csc_pos(&ws.col_ptrs, &ws.row_indices, r, aux_col)
                } else {
                    usize::MAX
                };
                self.aux_member_pos.push(pos);
            }
            let member_end = self.aux_member_pos.len();
            let vsc_p_pos = if raw.vsc_p_row != usize::MAX {
                find_csc_pos(&ws.col_ptrs, &ws.row_indices, raw.vsc_p_row, aux_col)
            } else {
                usize::MAX
            };
            let vsc_q_pos = if raw.vsc_q_row != usize::MAX {
                find_csc_pos(&ws.col_ptrs, &ws.row_indices, raw.vsc_q_row, aux_col)
            } else {
                usize::MAX
            };
            self.aux_stencils.push(AuxStencil {
                diag_pos,
                sensor_pos,
                member_start,
                member_end,
                vsc_p_pos,
                vsc_q_pos,
            });
        }
        self.aux_member_weight
            .resize(self.aux_member_pos.len(), 0.0);

        self.rhs.resize(n_mat, 0.0);
        ws.j_values.clear();
        ws.j_values.resize(ws.row_indices.len(), 0.0);
        ws.solver.reset();
        ws.symbolic_ready = false;
        self.compiled_generation = compile_gen;
    }
}

/// `SolverCompile` (`CompileSet::ReserveBorders`, Native Global only): pre-build all CSC direct-fill
/// stencils and pre-size `aux_member_weight` immediately after `BuildHostGrid` so `SolverPre` has
/// zero heap allocations from iteration 0 onward.
#[allow(clippy::too_many_arguments)]
pub fn native_global_compile_system<S: Solve + Default + Send + Sync + 'static>(
    topo: Res<ConstraintTopology>,
    grid: Res<HostGrid>,
    state: Res<HostState>,
    q_ds: Query<(&PermIdx, &DistributedSlack)>,
    q_rvc: Query<(&PermIdx, &CoordinatedRvc)>,
    q_vsc: Query<(&PermIdx, &PowerPort, &VscConverter, &VscControl)>,
    q_star: Query<(&PermIdx, &PowerPort, &StarPlant)>,
    mut ws: ResMut<MatrixWorkspace<S>>,
    mut native: ResMut<NativeGlobalWorkspace>,
) {
    if state.last_error.is_some() {
        return;
    }
    let compile_gen = topo.compile_generation();
    if native.compiled_generation != compile_gen {
        native.rebuild(compile_gen, &grid, &q_ds, &q_rvc, &q_vsc, &q_star, &mut ws);
    }
}

/// `SolverReset` (Native Global only): clear per-solve `DynamicAugmentedBus.q_mode`.
pub fn native_global_reset_system(mut q: Query<&mut DynamicAugmentedBus>) {
    for mut db in &mut q {
        db.q_mode = None;
    }
}

/// `PreSet::Condense1Port` (Native Global only): inject active/reactive power from external
/// `DistributedSlack` / `CoordinatedRvc` onto any `StaticNode` PQ/PV member buses BEFORE
/// `ActivateQlim` refreshes `s_calc_total`.
pub fn native_global_static_injections_system(
    topo: Option<Res<ConstraintTopology>>,
    native: Option<Res<NativeGlobalWorkspace>>,
    grid: Res<HostGrid>,
    state: Res<HostState>,
    mut ports: ResMut<PortStampTable>,
    q_ds: Query<(&PermIdx, &DistributedSlack)>,
    q_rvc: Query<(&PermIdx, &CoordinatedRvc)>,
) {
    if topo.is_none() || native.is_none() || state.last_error.is_some() {
        return;
    }
    let n_active = grid.n_active();
    let npq = grid.npq;
    let iter = state.iter;

    for (perm, ds) in &q_ds {
        if !grid.is_aux_perm(perm.0) {
            continue;
        }
        let rho = state.z[perm.0 - grid.n_host];
        let enforce = ds.enforce_limits && iter >= 1;
        for m in &ds.members {
            if m.perm >= n_active {
                continue;
            }
            let raw = m.base_pu + m.weight * rho;
            let p_inj = if enforce {
                raw.clamp(m.min_pu, m.max_pu)
            } else {
                raw
            };
            ports.accumulate(PortStampEntry {
                host_perm_s: m.perm,
                s_port: Complex64::new(-p_inj, 0.0),
                ..Default::default()
            });
        }
    }

    for (perm, rvc) in &q_rvc {
        if !grid.is_aux_perm(perm.0) {
            continue;
        }
        let rho_q = state.z[perm.0 - grid.n_host];
        let enforce = rvc.enforce_limits && iter >= 1;
        for m in &rvc.members {
            if m.perm >= npq {
                continue;
            }
            let raw = m.base_pu + m.weight * rho_q;
            let q_inj = if enforce {
                raw.clamp(m.min_pu, m.max_pu)
            } else {
                raw
            };
            ports.accumulate(PortStampEntry {
                host_perm_s: m.perm,
                s_port: Complex64::new(0.0, -q_inj),
                ..Default::default()
            });
        }
    }
}

/// `PreSet::EmitDynamicBuses` (Native Global only): pure mode & residual evaluation for all
/// `DynamicNode` buses and external Aux entities — ZERO `BorderTable` allocations and ZERO
/// Jacobian assembly (so the final converged iteration does zero dynamic Jacobian work!).
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn native_global_eval_system(
    topo: Option<Res<ConstraintTopology>>,
    native: Option<ResMut<NativeGlobalWorkspace>>,
    grid: Res<HostGrid>,
    cfg: Res<QlimControlConfig>,
    ports: Res<PortStampTable>,
    buses: Res<HostBusEntities>,
    mut state: ResMut<HostState>,
    mut q_ds: Query<(&PermIdx, &DistributedSlack, &mut CoordValue), Without<CoordinatedRvc>>,
    mut q_rvc: Query<(&PermIdx, &CoordinatedRvc, &mut CoordValue), Without<DistributedSlack>>,
    q_vsc: Query<(&PermIdx, &PowerPort, &VscConverter, &VscControl, &VscState)>,
    q_star: Query<(&PermIdx, &PowerPort, &StarPlant, &StarPlantState)>,
    mut q_dyn: Query<(
        &PermIdx,
        &mut DynamicAugmentedBus,
        Option<&PinVa>,
        Option<&LocalActiveSlack>,
        Option<&mut LocalPReaction>,
        Option<&PinVm>,
        Option<&LocalReactiveCtrl>,
        Option<&mut LocalQReaction>,
    )>,
    mut q_static_lp: Query<
        (&PermIdx, &LocalActiveSlack, &mut LocalPReaction),
        Without<DynamicAugmentedBus>,
    >,
    mut q_static_lq: Query<
        (&PermIdx, &LocalReactiveCtrl, &mut LocalQReaction),
        Without<DynamicAugmentedBus>,
    >,
) {
    let (Some(_topo), Some(mut native)) = (topo, native) else {
        return;
    };
    if state.last_error.is_some() {
        return;
    }

    let n_static = grid.n_static_buses();
    let n_dyn = grid.n_dyn;
    let n_aux = grid.n_aux;
    let iter = state.iter;
    let alpha_load = state.loading_alpha;

    native.ensure_iter_buffers(n_dyn, n_aux);
    let mut extra = 0.0_f64;

    // 1. Evaluate External Aux: DistributedSlack
    for (perm, ds, mut cv) in &mut q_ds {
        if !grid.is_aux_perm(perm.0) {
            continue;
        }
        let a = perm.0 - grid.n_host;
        let r = ds.sensor_perm;
        if ds.enforce_limits && iter == 0 {
            state.force_continue = true;
        }
        let enforce = ds.enforce_limits && iter >= 1;
        let rho = state.z[a];
        cv.value = rho;

        let mut any_unsat = false;
        let m_base = native.aux_stencils[a].member_start;
        for (m_idx, m) in ds.members.iter().enumerate() {
            let raw = m.base_pu + m.weight * rho;
            let (p_val, clamped) = if !enforce {
                (raw, false)
            } else if raw > m.max_pu {
                (m.max_pu, true)
            } else if raw < m.min_pu {
                (m.min_pu, true)
            } else {
                (raw, false)
            };
            if grid.is_dynamic_bus(m.perm) {
                native.dyn_p_extra[m.perm - n_static] += p_val;
            }
            if !clamped {
                any_unsat = true;
                native.aux_member_weight[m_base + m_idx] = -m.weight;
            }
        }
        if !any_unsat {
            state.last_error = Some(format!(
                "ActivePowerExhausted: all DistributedSlack units on island {} saturated simultaneously",
                buses.island_of_perm[r]
            ));
            return;
        }
        let phi = state.v_a[r] - ds.target_va_rad;
        native.aux_active[a] = true;
        native.aux_rhs[a] = -phi;
        extra = extra.max(phi.abs());
    }

    // 2. Evaluate External Aux: CoordinatedRvc
    for (perm, rvc, mut cv) in &mut q_rvc {
        if !grid.is_aux_perm(perm.0) {
            continue;
        }
        let a = perm.0 - grid.n_host;
        let t = rvc.sensor_perm;
        if rvc.enforce_limits && iter == 0 {
            state.force_continue = true;
        }
        let enforce = rvc.enforce_limits && iter >= 1;
        let rho_q = state.z[a];
        cv.value = rho_q;

        let mut m_min = f64::INFINITY;
        let mut m_max = f64::NEG_INFINITY;
        let mut any_unsat = false;
        for m in &rvc.members {
            m_min = m_min.min((m.min_pu - m.base_pu) / m.weight);
            m_max = m_max.max((m.max_pu - m.base_pu) / m.weight);
            let raw = m.base_pu + m.weight * rho_q;
            let clamped = enforce && (raw > m.max_pu || raw < m.min_pu);
            if !clamped {
                any_unsat = true;
            }
        }
        let gamma = (cfg.gamma_scale * diag_abs_b(&grid, t)).max(1.0);
        let (regulating, m_lim) = eval_box_mcp_stateless(
            rho_q,
            state.v_m[t],
            rvc.target_vm_pu,
            m_min,
            m_max,
            gamma,
            enforce,
        );
        let active = regulating && any_unsat;

        let m_base = native.aux_stencils[a].member_start;
        for (m_idx, m) in rvc.members.iter().enumerate() {
            let raw = m.base_pu + m.weight * rho_q;
            let (q_val, clamped) = if !enforce {
                (raw, false)
            } else if raw > m.max_pu {
                (m.max_pu, true)
            } else if raw < m.min_pu {
                (m.min_pu, true)
            } else {
                (raw, false)
            };
            if grid.is_dynamic_bus(m.perm) {
                native.dyn_q_extra[m.perm - n_static] += q_val;
            }
            if active && !clamped {
                native.aux_member_weight[m_base + m_idx] = -m.weight;
            }
        }

        let phi = if active {
            state.v_m[t] - rvc.target_vm_pu
        } else {
            rho_q - m_lim
        };
        native.aux_active[a] = active;
        native.aux_rhs[a] = -phi;
        extra = extra.max(phi.abs());
    }

    // 3. Evaluate External Aux: VSC PccVoltage
    for (perm, port, conv, ctrl, st) in &q_vsc {
        if !conv.in_service || !grid.is_aux_perm(perm.0) {
            continue;
        }
        let VscReactiveControl::PccVoltage { v_set_pu } = ctrl.reactive else {
            continue;
        };
        let a = perm.0 - grid.n_host;
        if st.pcc_mode == RemoteMode::Regulating {
            let phi = state.v_m[port.bus] - v_set_pu;
            native.aux_active[a] = true;
            native.aux_vsc_u[a] = st.u_lambda_port;
            native.aux_rhs[a] = -phi;
            extra = extra.max(phi.abs());
        } else {
            state.z[a] = st.lambda_q;
            native.aux_active[a] = false;
            native.aux_rhs[a] = 0.0;
        }
    }

    // 3b. Evaluate External Aux: StarPlant (self-contained 1-port multi-unit GSU plant)
    for (perm, port, plant, st) in &q_star {
        if !plant.in_service || !grid.is_aux_perm(perm.0) {
            continue;
        }
        let a = perm.0 - grid.n_host;
        if st.mode == RemoteMode::Regulating {
            let phi = state.v_m[port.bus] - plant.v_set_pu;
            native.aux_active[a] = true;
            native.aux_vsc_u[a] = st.u_lambda_port;
            native.aux_rhs[a] = -phi;
            extra = extra.max(phi.abs());
        } else {
            state.z[a] = st.lambda;
            native.aux_active[a] = false;
            native.aux_rhs[a] = 0.0;
        }
    }

    // 4. Evaluate all DynamicNode buses (`perm ∈ n_static_buses .. n_host`)
    for (perm, mut db, pin_va, act_p, react_p, pin_vm, act_q, react_q) in &mut q_dyn {
        let g = perm.0;
        if !grid.is_dynamic_bus(g) {
            continue;
        }
        let d = g - n_static;
        let vmg = state.v_m[g];
        let (df0, df1) = ports
            .get_by_host(g)
            .map_or((0.0, 0.0), |e| (e.df[0], e.df[1]));

        // 4a. Active-power / phase-angle mode
        let p_fixed = grid.effective_s_inj(g, alpha_load).re;
        let p_gen = state.s_calc_total[g].re - p_fixed;
        let mut emit_phys_p = true;
        let mut p_spec_extra = native.dyn_p_extra[d];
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
                let phi = state.v_a[g] - pin.target_va_rad;
                native.dyn_va_rhs[d] = -phi;
                extra = extra.max(phi.abs());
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
                    let phi = state.v_a[g] - pin.target_va_rad;
                    native.dyn_va_rhs[d] = -phi;
                    extra = extra.max(phi.abs());
                } else {
                    p_spec_extra = p_lim;
                }
            }
        }
        native.dyn_emit_phys_p[d] = emit_phys_p;
        if emit_phys_p {
            let phi = p_gen - p_spec_extra + df0;
            native.dyn_va_rhs[d] = -phi;
            extra = extra.max(phi.abs());
        }

        // 4b. Reactive-power / voltage-magnitude mode
        let q_fixed = grid.effective_s_inj(g, alpha_load).im;
        let q_gen = state.s_calc_total[g].im - q_fixed;
        let mut emit_phys_q = true;
        let mut q_spec_extra = native.dyn_q_extra[d];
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
                let phi = vmg - pin.target_vm_pu;
                native.dyn_vm_rhs[d] = -phi;
                extra = extra.max(phi.abs());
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
        native.dyn_emit_phys_q[d] = emit_phys_q;
        if emit_phys_q {
            let phi = q_gen - q_spec_extra + df1;
            native.dyn_vm_rhs[d] = -phi;
            extra = extra.max(phi.abs());
        }
    }

    // 5. Mirror physical reaction readouts on StaticNode PV / StaticSlack buses.
    for (perm, act, mut rp) in &mut q_static_lp {
        let p = perm.0;
        if p < grid.n_host {
            rp.value =
                state.s_calc_total[p].re - grid.effective_s_inj(p, alpha_load).re - act.base_pu;
            rp.border_handle = None;
        }
    }
    for (perm, act, mut rq) in &mut q_static_lq {
        let p = perm.0;
        if p < grid.n_host {
            rq.value =
                state.s_calc_total[p].im - grid.effective_s_inj(p, alpha_load).im - act.base_pu;
            rq.border_handle = None;
        }
    }

    state.extra_mismatch = state.extra_mismatch.max(extra);
}

/// `SolverUpdate` (Native Global for Constraint SubWorld): zero-lookup CSC direct-fill + sparse solve.
#[allow(clippy::too_many_arguments)]
pub fn native_global_update_system<S: Solve + Default + Send + Sync + 'static>(
    topo: Res<ConstraintTopology>,
    grid: Res<HostGrid>,
    ports: Res<PortStampTable>,
    q_ds: Query<(&PermIdx, &DistributedSlack)>,
    q_rvc: Query<(&PermIdx, &CoordinatedRvc)>,
    q_vsc: Query<(&PermIdx, &PowerPort, &VscConverter, &VscControl)>,
    q_star: Query<(&PermIdx, &PowerPort, &StarPlant)>,
    mut state: ResMut<HostState>,
    mut ws: ResMut<MatrixWorkspace<S>>,
    mut native: ResMut<NativeGlobalWorkspace>,
) {
    state.last_error = None;
    state.schur_fallback_used = false;

    let t_asm = Instant::now();
    let compile_gen = topo.compile_generation();
    if native.compiled_generation != compile_gen {
        native.rebuild(compile_gen, &grid, &q_ds, &q_rvc, &q_vsc, &q_star, &mut ws);
    }

    let n0 = grid.n_state();
    let n_dyn = grid.n_dyn;
    let n_aux = grid.n_aux;
    let n_mat = grid.global_mat_dim();

    {
        let MatrixWorkspace {
            col_ptrs, j_values, ..
        } = ws.as_mut();

        // 1. Clear all non-J0 CSC entries in one contiguous pass.
        for &p in &native.all_tail_positions {
            j_values[p] = 0.0;
        }

        // 2. Fill static J0 `[0..n_active]` via untouched `JacobianOperator::fill`.
        if n0 > 0 {
            let block = JacobianBlock {
                column_starts: col_ptrs,
                base: 0,
                prefix: 0,
            };
            assemble_host_jacobian_into(&grid, &ports, &state, block, j_values);
        }

        // 3. Direct-fill dynamic buses `0..n_dyn` (zero binary search, zero BorderPort!).
        //    Any pinned variable with zero RHS (`!emit && |rhs| <= 1e-14`) has exact zero step
        //    `dx == 0`, so we leave its column entries at their default `0.0` (isolated `1.0` diag).
        let n_static = grid.n_static_buses();
        let y = grid.y_host.values();
        let is_va_active =
            |d_idx: usize| native.dyn_emit_phys_p[d_idx] || native.dyn_va_rhs[d_idx].abs() > 1e-14;
        let is_vm_active =
            |d_idx: usize| native.dyn_emit_phys_q[d_idx] || native.dyn_vm_rhs[d_idx].abs() > 1e-14;

        for d in 0..n_dyn {
            let st = native.dyn_stencils[d];
            let g = st.perm;
            let vg = state.v[g];
            let vmg = state.v_m[g];
            let inv_vg = state.inv_vmag[g];
            let s_grid_g = state.s_calc_grid[g];
            let (dj00, dj01, dj10, dj11) = ports.get_by_host(g).map_or((0.0, 0.0, 0.0, 0.0), |e| {
                (e.dj[0][0], e.dj[0][1], e.dj[1][0], e.dj[1][1])
            });
            let emit_p = native.dyn_emit_phys_p[d];
            let emit_q = native.dyn_emit_phys_q[d];
            let act_va = is_va_active(d);
            let act_vm = is_vm_active(d);

            // 3a. Column coupling into static rows `0..n_active` (skip inactive `0`-step columns!).
            let edges = &native.dyn_edges[st.edge_start..st.edge_end];
            if act_va || act_vm {
                for e in edges {
                    if e.u_va_p != usize::MAX {
                        let c_ig = state.v[e.neighbor] * (y[e.y_pos] * vg).conj();
                        if act_va {
                            j_values[e.u_va_p] = c_ig.im;
                            if e.u_va_q != usize::MAX {
                                j_values[e.u_va_q] = -c_ig.re;
                            }
                        }
                        if act_vm {
                            j_values[e.u_vm_p] = c_ig.re * inv_vg;
                            if e.u_vm_q != usize::MAX {
                                j_values[e.u_vm_q] = c_ig.im * inv_vg;
                            }
                        }
                    }
                }
            }

            // 3b. Active-power / phase-angle row: 1 write (`1.0`) when pinned, else physical `dP/dx`!
            if !emit_p {
                j_values[st.diag_va_pos] = 1.0;
            } else {
                for e in edges {
                    let j = e.neighbor;
                    let y_gj = y[e.mirror_pos];
                    if j == g {
                        j_values[e.p_row_va] = -s_grid_g.im - vmg * vmg * y_gj.im + dj00;
                        if act_vm {
                            j_values[e.p_row_vm] =
                                (s_grid_g.re + vmg * vmg * y_gj.re) * inv_vg + dj01;
                        }
                    } else if e.p_row_va != usize::MAX || e.p_row_vm != usize::MAX {
                        let (j_va_ok, j_vm_ok) = if j >= n_static {
                            let dj = j - n_static;
                            (is_va_active(dj), is_vm_active(dj))
                        } else {
                            (true, true)
                        };
                        if (j_va_ok && e.p_row_va != usize::MAX)
                            || (j_vm_ok && e.p_row_vm != usize::MAX)
                        {
                            let c_gj = vg * (y_gj * state.v[j]).conj();
                            if j_va_ok && e.p_row_va != usize::MAX {
                                j_values[e.p_row_va] = c_gj.im;
                            }
                            if j_vm_ok && e.p_row_vm != usize::MAX {
                                j_values[e.p_row_vm] = c_gj.re * state.inv_vmag[j];
                            }
                        }
                    }
                }
            }

            // 3c. Reactive-power / voltage-magnitude row: 1 write (`1.0`) when pinned, else physical `dQ/dx`!
            if !emit_q {
                j_values[st.diag_vm_pos] = 1.0;
            } else {
                for e in edges {
                    let j = e.neighbor;
                    let y_gj = y[e.mirror_pos];
                    if j == g {
                        if act_va {
                            j_values[e.q_row_va] = s_grid_g.re - vmg * vmg * y_gj.re + dj10;
                        }
                        j_values[e.q_row_vm] = (s_grid_g.im - vmg * vmg * y_gj.im) * inv_vg + dj11;
                    } else if e.q_row_va != usize::MAX || e.q_row_vm != usize::MAX {
                        let (j_va_ok, j_vm_ok) = if j >= n_static {
                            let dj = j - n_static;
                            (is_va_active(dj), is_vm_active(dj))
                        } else {
                            (true, true)
                        };
                        if (j_va_ok && e.q_row_va != usize::MAX)
                            || (j_vm_ok && e.q_row_vm != usize::MAX)
                        {
                            let c_gj = vg * (y_gj * state.v[j]).conj();
                            if j_va_ok && e.q_row_va != usize::MAX {
                                j_values[e.q_row_va] = -c_gj.re;
                            }
                            if j_vm_ok && e.q_row_vm != usize::MAX {
                                j_values[e.q_row_vm] = c_gj.im * state.inv_vmag[j];
                            }
                        }
                    }
                }
            }
        }

        // 4. Direct-fill external Aux entities `0..n_aux`.
        for a in 0..n_aux {
            let st = native.aux_stencils[a];
            if native.aux_active[a] {
                if st.sensor_pos != usize::MAX {
                    j_values[st.sensor_pos] = 1.0;
                }
                for k in st.member_start..st.member_end {
                    let pos = native.aux_member_pos[k];
                    if pos != usize::MAX {
                        j_values[pos] += native.aux_member_weight[k];
                    }
                }
                if st.vsc_p_pos != usize::MAX {
                    j_values[st.vsc_p_pos] += native.aux_vsc_u[a][0];
                }
                if st.vsc_q_pos != usize::MAX {
                    j_values[st.vsc_q_pos] += native.aux_vsc_u[a][1];
                }
            } else {
                j_values[st.diag_pos] = 1.0;
            }
        }
    }

    // 5. Fill RHS `[ -f0 | dyn_va_rhs, dyn_vm_rhs | aux_rhs ]`.
    for r in 0..n0 {
        native.rhs[r] = -state.f0[r];
    }
    for d in 0..n_dyn {
        native.rhs[n0 + 2 * d] = native.dyn_va_rhs[d];
        native.rhs[n0 + 2 * d + 1] = native.dyn_vm_rhs[d];
    }
    for a in 0..n_aux {
        native.rhs[n0 + 2 * n_dyn + a] = native.aux_rhs[a];
    }

    ws.k_max = ws.k_max.max(2 * n_dyn + n_aux);
    ws.timings.assemble += t_asm.elapsed();

    // 6. Factor & solve single sparse augmented system.
    let t_factor = Instant::now();
    let MatrixWorkspace {
        solver,
        col_ptrs,
        row_indices,
        j_values,
        ..
    } = ws.as_mut();
    let solve_result = solver.solve(col_ptrs, row_indices, j_values, &mut native.rhs, n_mat);
    ws.timings.factor += t_factor.elapsed();
    if let Err(err) = solve_result {
        state.last_error = Some(format!("native global matrix solve failed: {err}"));
        return;
    }

    if !ws.symbolic_ready {
        ws.symbolic_ready = true;
        ws.symbolic_builds += 1;
    }
    ws.factorizations += 1;

    // 7. Publish increments directly to `HostState::{dx_0, dx_dyn, dz}` (zero BorderTable.du!).
    state.dx_0.copy_from_slice(&native.rhs[..n0]);
    state.dx_dyn.resize(2 * n_dyn, 0.0);
    state
        .dx_dyn
        .copy_from_slice(&native.rhs[n0..n0 + 2 * n_dyn]);
    state.dz.resize(n_aux, 0.0);
    state.dz.copy_from_slice(&native.rhs[n0 + 2 * n_dyn..n_mat]);
    state.du.clear();
}
