//! Global augmented-matrix alternative to the host's explicit Schur `SolverUpdate`.
//!
//! The existing extraction, constraint plugins, and post-update systems remain unchanged.
//! Installing [`GlobalAugmentedMatrixPlugin`] replaces only the `SolverUpdate` schedule and
//! solves `[J_host U; W C]` as one sparse matrix through the existing generic `Solve` backend.

use std::marker::PhantomData;
use std::time::Instant;

use bevy_app::{App, Plugin};
use bevy_ecs::prelude::*;
use bevy_ecs::schedule::Schedules;

use crate::basic::jacobian_operator::JacobianBlock;
use crate::basic::solver::{DefaultSolver, Solve};
use crate::qlim::model::PreparedRemoteGroup;

use super::{
    contract::*, cpf_adapter::*, global_native::*, kernel::*, plugins::*, subdomain::*, vpp::*,
};

#[derive(Clone, Debug)]
struct FixedPortLayout {
    host_buses: Vec<usize>,
    host_slots: Vec<usize>,
    remote_slots: Vec<usize>,
    custom_slots: Vec<usize>,
    cpf_slot: Option<usize>,
    len: usize,
}

impl FixedPortLayout {
    fn new(
        n_host: usize,
        mut host_buses: Vec<usize>,
        mut remote_ids: Vec<usize>,
        custom_count: usize,
        has_cpf: bool,
    ) -> Self {
        host_buses.sort_unstable();
        host_buses.dedup();
        remote_ids.sort_unstable();
        remote_ids.dedup();

        let mut host_slots = vec![usize::MAX; n_host];
        for (slot, &bus) in host_buses.iter().enumerate() {
            host_slots[bus] = slot;
        }
        let remote_offset = host_buses.len();
        let mut remote_slots = vec![usize::MAX; remote_ids.last().map_or(0, |id| id + 1)];
        for (offset, &id) in remote_ids.iter().enumerate() {
            remote_slots[id] = remote_offset + offset;
        }
        let custom_offset = remote_offset + remote_ids.len();
        let custom_slots: Vec<usize> = (0..custom_count).map(|i| custom_offset + i).collect();
        let cpf_slot = has_cpf.then_some(custom_offset + custom_count);
        let len = custom_offset + custom_count + usize::from(has_cpf);
        Self {
            host_buses,
            host_slots,
            remote_slots,
            custom_slots,
            cpf_slot,
            len,
        }
    }
}

/// Contiguous cache-friendly CSC position table (`(key, csc_pos)` sorted per slot).
#[derive(Default)]
struct FlatSlotMap {
    offsets: Vec<usize>,
    entries: Vec<(u32, u32)>,
}

impl FlatSlotMap {
    fn from_buckets(buckets: &mut [Vec<(u32, u32)>]) -> Self {
        let mut offsets = Vec::with_capacity(buckets.len() + 1);
        let total: usize = buckets.iter().map(Vec::len).sum();
        let mut entries = Vec::with_capacity(total);
        offsets.push(0);
        for b in buckets {
            b.sort_unstable_by_key(|&(k, _)| k);
            entries.extend_from_slice(b);
            offsets.push(entries.len());
        }
        Self { offsets, entries }
    }

    #[inline(always)]
    fn get(&self, slot: usize, key: usize) -> Option<usize> {
        let slice = &self.entries[self.offsets[slot]..self.offsets[slot + 1]];
        let k = key as u32;
        if slice.len() <= 16 {
            slice
                .iter()
                .find(|&&(ek, _)| ek == k)
                .map(|&(_, pos)| pos as usize)
        } else {
            slice
                .binary_search_by_key(&k, |&(ek, _)| ek)
                .ok()
                .map(|i| slice[i].1 as usize)
        }
    }
}

/// Sparse assembly cache owned by [`GlobalAugmentedMatrixPlugin`].
///
/// Every potential PV/RVC/CPF port is reserved in one fixed sparse pattern. Inactive ports
/// use a unit diagonal, while active-set changes only alter numeric values and the RHS.
#[derive(Resource, Default)]
pub struct GlobalAssemblyWorkspace {
    layout: Option<FixedPortLayout>,
    u_maps: FlatSlotMap,
    w_maps: FlatSlotMap,
    c_maps: FlatSlotMap,
    diag_maps: Vec<usize>,
    border_positions: Vec<usize>,
    pub(super) active_to_fixed: Vec<usize>,
    fixed_active: Vec<bool>,
    rhs: Vec<f64>,
}

impl GlobalAssemblyWorkspace {
    fn rebuild<S: Solve + Send + Sync + 'static>(
        &mut self,
        grid: &HostGrid,
        host_buses: Vec<usize>,
        remote_groups: &[(usize, &PreparedRemoteGroup)],
        custom_ports: &[CustomBorderReservation],
        has_cpf: bool,
        ws: &mut MatrixWorkspace<S>,
    ) {
        let remote_ids = remote_groups.iter().map(|&(id, _)| id).collect();
        let layout = FixedPortLayout::new(
            grid.n_host,
            host_buses,
            remote_ids,
            custom_ports.len(),
            has_cpf,
        );
        let n0 = grid.n_state();
        let k = layout.len;
        let n = n0 + k;
        let n_active = grid.n_active();

        // Collect border row indices per column (`w_by_col` for cols 0..n0, `border_cols` for cols n0..n).
        let mut w_by_col: Vec<Vec<usize>> = vec![Vec::new(); n0];
        let mut border_cols: Vec<Vec<usize>> = vec![Vec::new(); k];

        for &g in &layout.host_buses {
            let slot = layout.host_slots[g];
            for p in grid.y_host.col_offsets()[g]..grid.y_host.col_offsets()[g + 1] {
                let i = grid.y_host.row_indices()[p];
                if i < grid.npq {
                    border_cols[slot].push(i);
                    border_cols[slot].push(n_active + i);
                    w_by_col[i].push(n0 + slot);
                    w_by_col[n_active + i].push(n0 + slot);
                } else if i < n_active {
                    border_cols[slot].push(i);
                    w_by_col[i].push(n0 + slot);
                    let other = layout.host_slots[i];
                    if other != usize::MAX {
                        border_cols[other].push(n0 + slot);
                    }
                } else {
                    let other = layout.host_slots[i];
                    if other != usize::MAX {
                        border_cols[other].push(n0 + slot);
                    }
                }
            }
            if let Some(cpf) = layout.cpf_slot {
                border_cols[cpf].push(n0 + slot);
            }
        }

        for &(id, group) in remote_groups {
            let slot = layout.remote_slots[id];
            for member in &group.members {
                if member.perm_bus < grid.npq {
                    border_cols[slot].push(n_active + member.perm_bus);
                }
            }
            let target = group.target_perm_bus;
            if target < grid.npq {
                w_by_col[n_active + target].push(n0 + slot);
            } else if target < grid.n_host && layout.host_slots[target] != usize::MAX {
                border_cols[layout.host_slots[target]].push(n0 + slot);
            }
        }

        for res in custom_ports {
            let slot = layout.custom_slots[res.slot_id];
            for &r in &res.u_rows {
                if r < n0 {
                    border_cols[slot].push(r);
                }
            }
            for &c in &res.w_cols {
                if c < n0 {
                    w_by_col[c].push(n0 + slot);
                }
            }
            for &vm_bus in &res.c_vm_buses {
                if vm_bus < grid.n_host && layout.host_slots[vm_bus] != usize::MAX {
                    border_cols[layout.host_slots[vm_bus]].push(n0 + slot);
                }
            }
            for &other_cid in &res.c_custom_cols {
                if let Some(&other_slot) = layout.custom_slots.get(other_cid) {
                    border_cols[other_slot].push(n0 + slot);
                }
            }
        }

        if let Some(cpf) = layout.cpf_slot {
            for col in 0..n0 {
                border_cols[cpf].push(col);
                w_by_col[col].push(n0 + cpf);
            }
            for other in 0..k {
                border_cols[other].push(n0 + cpf);
            }
        }
        for (slot, col_rows) in border_cols.iter_mut().enumerate() {
            col_rows.push(n0 + slot);
        }

        // Assemble augmented CSC directly in one linear pass (zero CooMatrix / HashMap).
        let base_nnz = grid.j_pat.j_row_indices.len();
        let extra_est: usize = w_by_col.iter().map(Vec::len).sum::<usize>()
            + border_cols.iter().map(Vec::len).sum::<usize>();
        ws.col_ptrs.clear();
        ws.col_ptrs.reserve(n + 1);
        ws.row_indices.clear();
        ws.row_indices.reserve(base_nnz + extra_est);

        let mut u_buckets = vec![Vec::new(); k];
        let mut w_buckets = vec![Vec::new(); k];
        let mut c_buckets = vec![Vec::new(); k];
        self.border_positions.clear();
        self.border_positions.reserve(extra_est);

        ws.col_ptrs.push(0);
        for (col, w_rows) in w_by_col.iter_mut().enumerate() {
            let start = grid.j_pat.j_col_ptrs[col];
            let end = grid.j_pat.j_col_ptrs[col + 1];
            ws.row_indices
                .extend_from_slice(&grid.j_pat.j_row_indices[start..end]);

            w_rows.sort_unstable();
            w_rows.dedup();
            for &row in w_rows.iter() {
                let p = ws.row_indices.len();
                ws.row_indices.push(row);
                self.border_positions.push(p);
                w_buckets[row - n0].push((col as u32, p as u32));
            }
            ws.col_ptrs.push(ws.row_indices.len());
        }

        for (slot, col_rows) in border_cols.iter_mut().enumerate() {
            col_rows.sort_unstable();
            col_rows.dedup();
            for &row in col_rows.iter() {
                let p = ws.row_indices.len();
                ws.row_indices.push(row);
                self.border_positions.push(p);
                if row < n0 {
                    u_buckets[slot].push((row as u32, p as u32));
                } else {
                    c_buckets[row - n0].push((slot as u32, p as u32));
                }
            }
            ws.col_ptrs.push(ws.row_indices.len());
        }

        self.u_maps = FlatSlotMap::from_buckets(&mut u_buckets);
        self.w_maps = FlatSlotMap::from_buckets(&mut w_buckets);
        self.c_maps = FlatSlotMap::from_buckets(&mut c_buckets);
        self.diag_maps = (0..k)
            .map(|slot| self.c_maps.get(slot, slot).expect("diagonal slot reserved"))
            .collect();

        self.active_to_fixed.clear();
        self.fixed_active.clear();
        self.fixed_active.resize(k, false);
        self.rhs.clear();
        self.rhs.resize(n, 0.0);
        self.layout = Some(layout);

        ws.j_values.clear();
        ws.j_values.resize(ws.row_indices.len(), 0.0);
        ws.solver.reset();
        ws.symbolic_ready = false;
    }

    fn map_active_ports(
        &mut self,
        border: &BorderTable,
        remote: &Query<(&RemoteRvcSpec, &RemoteRvcState)>,
        cpf: Option<&CpfBorderState>,
    ) -> Result<(), String> {
        let layout = self.layout.as_ref().expect("fixed layout was built");
        self.active_to_fixed.clear();
        self.active_to_fixed.resize(border.len(), usize::MAX);
        self.fixed_active.fill(false);

        for (active, port) in border.ports().iter().enumerate() {
            if let Some(bus) = port.host_pv_bus {
                let fixed = layout.host_slots[bus];
                if fixed == usize::MAX {
                    return Err(format!("host PV port {bus} was not reserved"));
                }
                self.active_to_fixed[active] = fixed;
            } else if let Some(cid) = port.custom_slot {
                let fixed = layout.custom_slots.get(cid).copied().unwrap_or(usize::MAX);
                if fixed == usize::MAX {
                    return Err(format!("custom border port {cid} was not reserved"));
                }
                self.active_to_fixed[active] = fixed;
            }
        }
        for (spec, state) in remote {
            if let Some(handle) = state.border_handle {
                let fixed = layout
                    .remote_slots
                    .get(spec.rvc_group_idx)
                    .copied()
                    .unwrap_or(usize::MAX);
                if fixed == usize::MAX || handle.0 >= border.len() {
                    return Err(format!("RVC port {} was not reserved", spec.rvc_group_idx));
                }
                self.active_to_fixed[handle.0] = fixed;
            }
        }
        if let (Some(cpf), Some(fixed)) = (cpf, layout.cpf_slot) {
            if let Some(handle) = cpf.handle {
                if handle.0 >= border.len() {
                    return Err("CPF port handle is out of bounds".into());
                }
                self.active_to_fixed[handle.0] = fixed;
            }
        }
        for &fixed in &self.active_to_fixed {
            if fixed == usize::MAX {
                return Err("an active border port has no fixed-slot mapping".into());
            }
            if self.fixed_active[fixed] {
                return Err("multiple active border ports map to one fixed slot".into());
            }
            self.fixed_active[fixed] = true;
        }
        Ok(())
    }

    fn scatter_borders(&self, border: &BorderTable, values: &mut [f64]) -> Result<(), String> {
        for &p in &self.border_positions {
            values[p] = 0.0;
        }
        for (slot, &active) in self.fixed_active.iter().enumerate() {
            if !active {
                values[self.diag_maps[slot]] = 1.0;
            }
        }
        for (active, port) in border.ports().iter().enumerate() {
            let fixed = self.active_to_fixed[active];
            for &(row, value) in &port.u_col {
                let dst = self
                    .u_maps
                    .get(fixed, row)
                    .ok_or_else(|| format!("unreserved U entry ({row}, {fixed})"))?;
                values[dst] += value;
            }
            for &(col, value) in &port.w_row {
                let dst = self
                    .w_maps
                    .get(fixed, col)
                    .ok_or_else(|| format!("unreserved W entry ({fixed}, {col})"))?;
                values[dst] += value;
            }
            for &(other, value) in &port.c_row {
                let other = *self
                    .active_to_fixed
                    .get(other)
                    .filter(|&&slot| slot != usize::MAX)
                    .ok_or_else(|| format!("unmapped C port {other}"))?;
                let dst = self
                    .c_maps
                    .get(fixed, other)
                    .ok_or_else(|| format!("unreserved C entry ({fixed}, {other})"))?;
                values[dst] += value;
            }
        }
        Ok(())
    }
}

fn fill_global_rhs(
    grid: &HostGrid,
    ports: &PortStampTable,
    border: &BorderTable,
    state: &HostState,
    active_to_fixed: &[usize],
    rhs: &mut [f64],
) {
    let n0 = grid.n_state();
    rhs[n0..].fill(0.0);
    match state.mode {
        SolveMode::Newton => {
            for r in 0..n0 {
                rhs[r] = -state.f0[r];
            }
            for (p, port) in border.ports().iter().enumerate() {
                rhs[n0 + active_to_fixed[p]] = -port.phi;
            }
        }
        SolveMode::Tangent => {
            rhs[..n0].fill(0.0);
            let n_active = grid.n_active();
            for i in 0..n_active {
                rhs[i] = grid.s_dir_pu[i].re;
                if i < grid.npq {
                    rhs[n_active + i] = grid.s_dir_pu[i].im;
                }
            }
            for entry in &ports.entries {
                let s = entry.host_perm_s;
                if s >= n_active {
                    continue;
                }
                rhs[s] -= entry.db[0];
                if s < grid.npq {
                    rhs[n_active + s] -= entry.db[1];
                }
                if entry.kappa != 0.0 {
                    let rhs_q = grid.s_dir_pu[s].im - entry.db[1];
                    rhs[s] -= entry.kappa * rhs_q;
                }
            }
            for (p, port) in border.ports().iter().enumerate() {
                rhs[n0 + active_to_fixed[p]] = -port.b_u;
            }
        }
        SolveMode::Condense => unreachable!("Condense is rejected by the global update system"),
    }
}

/// Replacement `SolverUpdate` system that solves the complete bordered matrix at once.
pub fn global_augmented_matrix_update_system<S: Solve + Default + Send + Sync + 'static>(
    grid: Res<HostGrid>,
    ports: Res<PortStampTable>,
    border: Res<BorderTable>,
    mut custom_reg: ResMut<CustomBorderRegistry>,
    vpps: Query<&VirtualPowerPlantMesh<S>>,
    subdomains: Query<&SubdomainHost<S>>,
    poi: Query<&PoiRvcStarSpec>,
    meshed: Query<&MeshedPvSpec>,
    remote: Query<(&RemoteRvcSpec, &RemoteRvcState)>,
    cpf: Option<Res<CpfBorderState>>,
    mut state: ResMut<HostState>,
    mut ws: ResMut<MatrixWorkspace<S>>,
    mut global: ResMut<GlobalAssemblyWorkspace>,
) {
    state.last_error = None;
    state.schur_fallback_used = false;

    if state.mode == SolveMode::Condense || !vpps.is_empty() || !subdomains.is_empty() {
        state.last_error = Some(
            "GlobalAugmentedMatrixPlugin does not support recursive subdomain/VPP condensation; use HostMatrixPlugin"
                .into(),
        );
        return;
    }

    let t_asm = Instant::now();
    let n0 = grid.n_state();
    if global.layout.is_none() || custom_reg.dirty {
        let host_buses = poi
            .iter()
            .map(|spec| spec.host_perm_s)
            .chain(meshed.iter().map(|spec| spec.local.perm_bus))
            .collect();
        let remote_groups: Vec<(usize, &PreparedRemoteGroup)> = remote
            .iter()
            .map(|(spec, _)| (spec.rvc_group_idx, &spec.group))
            .collect();
        global.rebuild(
            &grid,
            host_buses,
            &remote_groups,
            &custom_reg.entries,
            cpf.is_some(),
            &mut ws,
        );
        custom_reg.dirty = false;
    }
    if let Err(err) = global.map_active_ports(&border, &remote, cpf.as_deref()) {
        state.last_error = Some(err);
        return;
    }
    {
        let MatrixWorkspace {
            col_ptrs, j_values, ..
        } = ws.as_mut();
        let block = JacobianBlock {
            column_starts: col_ptrs,
            base: 0,
            prefix: 0,
        };
        if n0 > 0 {
            assemble_host_jacobian_into(&grid, &ports, &state, block, j_values);
        }
        if let Err(err) = global.scatter_borders(&border, j_values) {
            state.last_error = Some(err);
            return;
        }
    }
    let GlobalAssemblyWorkspace {
        active_to_fixed,
        rhs,
        ..
    } = global.as_mut();
    fill_global_rhs(&grid, &ports, &border, &state, active_to_fixed, rhs);
    ws.k_max = ws.k_max.max(border.len());
    ws.timings.assemble += t_asm.elapsed();

    let t_factor = Instant::now();
    let n = global.rhs.len();
    let MatrixWorkspace {
        solver,
        col_ptrs,
        row_indices,
        j_values,
        ..
    } = ws.as_mut();
    let solve_result = solver.solve(col_ptrs, row_indices, j_values, &mut global.rhs, n);
    ws.timings.factor += t_factor.elapsed();
    if let Err(err) = solve_result {
        state.last_error = Some(format!("global augmented matrix solve failed: {err}"));
        return;
    }

    if !ws.symbolic_ready {
        ws.symbolic_ready = true;
        ws.symbolic_builds += 1;
    }
    ws.factorizations += 1;
    state.dx_0.copy_from_slice(&global.rhs[..n0]);
    state.du.clear();
    state.du.reserve(border.len());
    for active in 0..border.len() {
        let fixed = global.active_to_fixed[active];
        state.du.push(global.rhs[n0 + fixed]);
    }
}

/// Replaces the existing `SolverUpdate` schedule with global sparse augmented-matrix assembly.
///
/// Add this after the normal host builder has installed [`super::HostMatrixPlugin`]. Device,
/// RVC, Q-limit, CPF, and post-update plugins can be installed before or after this plugin.
/// Recursive VPP condensation remains on the original Schur solver.
pub struct GlobalAugmentedMatrixPlugin<S: Solve + Default + Send + Sync + 'static = DefaultSolver> {
    _marker: PhantomData<S>,
}

impl<S: Solve + Default + Send + Sync + 'static> Default for GlobalAugmentedMatrixPlugin<S> {
    fn default() -> Self {
        Self {
            _marker: PhantomData,
        }
    }
}

impl<S: Solve + Default + Send + Sync + 'static> Plugin for GlobalAugmentedMatrixPlugin<S> {
    fn build(&self, app: &mut App) {
        assert!(
            app.world().contains_resource::<MatrixWorkspace<S>>(),
            "GlobalAugmentedMatrixPlugin requires an initialized KronHostBuilder"
        );
        app.insert_resource(GlobalAssemblyWorkspace::default());
        app.insert_resource(NativeGlobalWorkspace::default());
        #[derive(Resource, Default)]
        struct NativeGlobalDalphaCkpt(f64);
        app.insert_resource(NativeGlobalDalphaCkpt::default());
        app.add_systems(
            SolverSaveCheckpoint,
            (|nat: Res<NativeGlobalWorkspace>, mut ck: ResMut<NativeGlobalDalphaCkpt>| {
                ck.0 = nat.last_d_alpha;
            })
            .run_if(is_native_global),
        );
        app.add_systems(
            SolverRollback,
            (|ck: Res<NativeGlobalDalphaCkpt>, mut nat: ResMut<NativeGlobalWorkspace>| {
                nat.last_d_alpha = ck.0;
            })
            .run_if(is_native_global),
        );
        app.add_systems(
            SolverCompile,
            native_global_compile_system::<S>
                .in_set(CompileSet::ReserveBorders)
                .run_if(is_native_global),
        );
        app.add_systems(
            SolverReset,
            native_global_reset_system.run_if(is_native_global),
        );
        app.add_systems(
            SolverPre,
            (
                native_global_static_injections_system
                    .in_set(PreSet::Condense1Port)
                    .run_if(is_native_global),
                native_global_eval_system
                    .in_set(PreSet::EmitDynamicBuses)
                    .run_if(is_native_global),
            ),
        );
        app.world_mut()
            .resource_mut::<Schedules>()
            .insert(super::host::single_threaded_schedule(SolverUpdate));
        app.add_systems(
            SolverUpdate,
            (
                native_global_update_system::<S>.run_if(is_native_global),
                global_augmented_matrix_update_system::<S>.run_if(not(is_native_global)),
            ),
        );
    }
}

#[cfg(test)]
mod tests {
    use std::env;

    use nalgebra::DVector;
    use num_complex::Complex64;

    use crate::{
        basic::{ecs::plugin::default_app, solver::DefaultSolver},
        cpf::{CpfOptions, CpfRunOptions, CpfStudyReport, run_continuation_driver},
        io::pandapower::load_csv_zip,
        kron_ecs::{
            CpfBorderPlugin, ExtractedGridBundle, HostGrid, HostSolveOptions, KronCpfKernel,
            KronHost, QlimControlConfig, RemoteRvcCommand, collect_bus_status,
            collect_full_voltages, collect_remote_results,
        },
        prelude::PPNetwork,
    };

    use super::{GlobalAugmentedMatrixPlugin, MatrixWorkspace};

    fn load_case_app(rel_zip: &str) -> bevy_app::App {
        let dir = env::var("CARGO_MANIFEST_DIR").unwrap();
        let path = format!("{dir}/{rel_zip}");
        let net = load_csv_zip(&path).unwrap();
        let mut app = default_app();
        app.world_mut().insert_resource(PPNetwork(net));
        app.update();
        app
    }

    fn build_constrained_pair(
        app: &mut bevy_app::App,
        rvc_groups: &[crate::qlim::RemoteVoltageGroup],
    ) -> (KronHost<DefaultSolver>, KronHost<DefaultSolver>, usize) {
        let reference =
            ExtractedGridBundle::from_world(app.world_mut(), Some(rvc_groups), None, true).unwrap();
        let total_rvc = reference.total_rvc_groups;
        let reference = reference.into_host::<DefaultSolver>(QlimControlConfig::default());

        let global = ExtractedGridBundle::from_world(app.world_mut(), Some(rvc_groups), None, true)
            .unwrap()
            .into_builder::<DefaultSolver>(QlimControlConfig::default())
            .add_plugin(GlobalAugmentedMatrixPlugin::<DefaultSolver>::default())
            .build();
        (reference, global, total_rvc)
    }

    fn max_voltage_diff(a: &DVector<Complex64>, b: &DVector<Complex64>) -> f64 {
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).norm())
            .fold(0.0_f64, f64::max)
    }

    fn assert_pf_parity(
        label: &str,
        reference: &mut KronHost<DefaultSolver>,
        global: &mut KronHost<DefaultSolver>,
        total_rvc: usize,
        opts: &HostSolveOptions,
    ) {
        let ref_report = reference.solve(opts);
        let global_report = global.solve(opts);
        assert!(
            ref_report.converged,
            "{label} Schur reference failed: {:?}",
            ref_report.error
        );
        assert!(
            global_report.converged,
            "{label} global solve failed: {:?}",
            global_report.error
        );
        assert_eq!(global_report.symbolic_builds, 1, "{label} symbolic rebuilt");

        let ref_v = collect_full_voltages(reference.world_mut());
        let global_v = collect_full_voltages(global.world_mut());
        let max_dv = max_voltage_diff(&ref_v, &global_v);
        assert!(max_dv < 1e-10, "{label} voltage mismatch {max_dv:.3e}");
        assert_eq!(
            collect_bus_status(reference.world_mut()),
            collect_bus_status(global.world_mut()),
            "{label} bus status mismatch"
        );

        let ref_rvc = collect_remote_results(reference.world_mut(), total_rvc);
        let global_rvc = collect_remote_results(global.world_mut(), total_rvc);
        assert_eq!(ref_rvc.len(), global_rvc.len());
        for (a, b) in ref_rvc.iter().zip(&global_rvc) {
            assert_eq!(a.status, b.status, "{label} RVC status mismatch");
            assert!((a.v_actual_pu - b.v_actual_pu).abs() < 1e-10);
            assert!((a.lambda - b.lambda).abs() < 1e-9);
        }

        println!(
            "[Global PF {label}] schur={:.2}ms global={:.2}ms k={} sym={} dv={max_dv:.3e}",
            ref_report.elapsed.as_secs_f64() * 1e3,
            global_report.elapsed.as_secs_f64() * 1e3,
            global_report.k_max,
            global_report.symbolic_builds,
        );
    }

    #[test]
    fn global_augmented_pf_matches_schur_ieee118_rvc_and_pegase9241() {
        let opts = HostSolveOptions {
            tol: 1e-10,
            max_iter: 25,
            ..Default::default()
        };

        let mut app118 = load_case_app("cases/IEEE118/data.zip");
        let groups = vec![crate::qlim::RemoteVoltageGroup {
            target_bus_index: 4,
            v_set_pu: 1.015,
            members: vec![
                crate::qlim::RemoteVoltageMember {
                    bus_index: 3,
                    alpha: 0.6,
                    q_min_pu: -3.0,
                    q_max_pu: 3.0,
                    q0_pu: Some(0.0),
                },
                crate::qlim::RemoteVoltageMember {
                    bus_index: 5,
                    alpha: 0.4,
                    q_min_pu: -0.5,
                    q_max_pu: 0.5,
                    q0_pu: Some(0.0),
                },
            ],
        }];
        let (mut reference, mut global, total_rvc) = build_constrained_pair(&mut app118, &groups);
        assert_pf_parity("IEEE118-RVC", &mut reference, &mut global, total_rvc, &opts);

        for host in [&mut reference, &mut global] {
            host.world_mut()
                .resource_mut::<crate::kron_ecs::RemoteRvcCommandPipe>()
                .queue
                .push(RemoteRvcCommand::SetSetpoint {
                    rvc_group_idx: 0,
                    v_set_pu: 1.022,
                });
        }
        assert_pf_parity(
            "IEEE118-RVC-setpoint",
            &mut reference,
            &mut global,
            total_rvc,
            &opts,
        );

        let mut app9241 = load_case_app("cases/pegase9241/data.zip");
        let (mut reference, mut global, total_rvc) = build_constrained_pair(&mut app9241, &[]);
        assert_pf_parity(
            "PEGASE9241-Qlim",
            &mut reference,
            &mut global,
            total_rvc,
            &opts,
        );
    }

    fn unconstrained_pair(
        app: &mut bevy_app::App,
    ) -> (KronHost<DefaultSolver>, KronHost<DefaultSolver>) {
        let (grid, catalog) = HostGrid::from_world_unconstrained(app.world_mut()).unwrap();
        let reference = KronHost::<DefaultSolver>::builder(grid, catalog)
            .add_plugin(CpfBorderPlugin)
            .build();
        let (grid, catalog) = HostGrid::from_world_unconstrained(app.world_mut()).unwrap();
        let global = KronHost::<DefaultSolver>::builder(grid, catalog)
            .add_plugin(CpfBorderPlugin)
            .add_plugin(GlobalAugmentedMatrixPlugin::<DefaultSolver>::default())
            .build();
        (reference, global)
    }

    fn constrained_cpf_pair(
        app: &mut bevy_app::App,
    ) -> (KronHost<DefaultSolver>, KronHost<DefaultSolver>) {
        let reference = ExtractedGridBundle::from_world(app.world_mut(), Some(&[]), None, true)
            .unwrap()
            .into_builder::<DefaultSolver>(QlimControlConfig::default())
            .add_plugin(CpfBorderPlugin)
            .build();
        let global = ExtractedGridBundle::from_world(app.world_mut(), Some(&[]), None, true)
            .unwrap()
            .into_builder::<DefaultSolver>(QlimControlConfig::default())
            .add_plugin(CpfBorderPlugin)
            .add_plugin(GlobalAugmentedMatrixPlugin::<DefaultSolver>::default())
            .build();
        (reference, global)
    }

    fn run_cpf_pair(
        label: &str,
        reference: KronHost<DefaultSolver>,
        global: KronHost<DefaultSolver>,
        opts: &CpfRunOptions,
    ) -> (CpfStudyReport, CpfStudyReport) {
        let mut reference = KronCpfKernel::new(reference, 0, HostSolveOptions::default());
        let mut global = KronCpfKernel::new(global, 0, HostSolveOptions::default());
        let ref_report = run_continuation_driver(&mut reference, opts).unwrap();
        let global_report = run_continuation_driver(&mut global, opts).unwrap();
        assert!(ref_report.passed_nose(), "{label} Schur CPF failed");
        assert!(global_report.passed_nose(), "{label} global CPF failed");
        let lambda_diff = (ref_report.lambda_max() - global_report.lambda_max()).abs();
        assert!(
            lambda_diff < 1e-6,
            "{label} CPF lambda mismatch {lambda_diff:.3e}"
        );
        assert_eq!(
            global
                .host()
                .world()
                .resource::<MatrixWorkspace<DefaultSolver>>()
                .symbolic_builds,
            1,
            "{label} CPF symbolic rebuilt"
        );
        println!(
            "[Global CPF {label}] schur={:.2}ms global={:.2}ms pts={}/{} lmax={:.8}/{:.8} sym={}/{}",
            ref_report.stats.elapsed.as_secs_f64() * 1e3,
            global_report.stats.elapsed.as_secs_f64() * 1e3,
            ref_report.points.len(),
            global_report.points.len(),
            ref_report.lambda_max(),
            global_report.lambda_max(),
            reference
                .host()
                .world()
                .resource::<MatrixWorkspace<DefaultSolver>>()
                .symbolic_builds,
            global
                .host()
                .world()
                .resource::<MatrixWorkspace<DefaultSolver>>()
                .symbolic_builds,
        );
        (ref_report, global_report)
    }

    #[test]
    fn global_augmented_cpf_matches_schur_ieee118_unconstrained_and_qlim() {
        let opts = CpfRunOptions {
            cpf: CpfOptions {
                step0: 0.15,
                step_max: 0.4,
                step_min: 1e-4,
                max_points: 250,
                tol: 1e-6,
                ..Default::default()
            },
            base_lambda: 1.0,
            trace_lower_branch_points: 4,
            track_spectral: false,
        };

        let mut app = load_case_app("cases/IEEE118/data.zip");
        let (reference, global) = unconstrained_pair(&mut app);
        run_cpf_pair("IEEE118-unconstrained", reference, global, &opts);

        let (reference, global) = constrained_cpf_pair(&mut app);
        run_cpf_pair("IEEE118-Qlim", reference, global, &opts);
    }
}

#[cfg(all(test, feature = "arrow"))]
mod tests_70k {
    use std::{env, fs};

    use bevy_archive::binary_archive::WorldArrowSnapshot;
    use nalgebra::DVector;
    use num_complex::Complex64;

    use crate::{
        basic::{
            ecs::{
                elements::{VBusPu, bus::BusID},
                plugin::default_app,
            },
            solver::DefaultSolver,
        },
        cpf::{CpfOptions, CpfRunOptions, run_continuation_driver},
        io::archive::aurora_format::ArchiveSnapshotRes,
        kron_ecs::{
            CpfBorderPlugin, ExtractedGridBundle, HostSolveOptions, KronCpfKernel, KronHost,
            MatrixWorkspace, QlimControlConfig, collect_bus_status, collect_full_voltages,
            collect_remote_results,
        },
        qlim::{RemoteVoltageGroup, model::RemoteVoltageGroups},
    };

    use super::GlobalAugmentedMatrixPlugin;

    fn load_70k() -> Option<(bevy_app::App, Vec<Complex64>, Vec<RemoteVoltageGroup>)> {
        let dir = env::var("CARGO_MANIFEST_DIR").unwrap();
        let candidates = [
            env::var("RUSTPOWER_70K_ARROW").ok(),
            Some(format!("{dir}/cases/activsg70k_arrow.zip")),
            Some(format!(
                "{dir}/paper/qlim_rvc/benchmarks/cases/activsg70k_arrow.zip"
            )),
        ];
        let Some(path) = candidates
            .into_iter()
            .flatten()
            .find(|p| std::path::Path::new(p).exists())
        else {
            println!("Skipping 70k global-backend test: activsg70k_arrow.zip not present");
            return None;
        };
        let raw = fs::read(&path).unwrap();
        let snapshot = WorldArrowSnapshot::from_zip(&raw).unwrap();
        let mut app = default_app();
        let registry = app
            .world()
            .get_resource::<ArchiveSnapshotRes>()
            .unwrap()
            .0
            .case_file_reg
            .clone();
        snapshot.to_world_reg(app.world_mut(), &registry).unwrap();

        let mut v_init_pairs: Vec<(usize, Complex64)> = {
            let mut query = app.world_mut().query::<(&BusID, &VBusPu)>();
            query
                .iter(app.world())
                .map(|(id, voltage)| (id.0 as usize, voltage.0))
                .collect()
        };
        v_init_pairs.sort_by_key(|&(id, _)| id);
        let v_init = v_init_pairs.into_iter().map(|(_, v)| v).collect();
        let all_rvc = app
            .world()
            .get_resource::<RemoteVoltageGroups>()
            .unwrap()
            .0
            .clone();
        app.update();
        Some((app, v_init, all_rvc))
    }

    fn build_pair(
        app: &mut bevy_app::App,
        rvc_groups: &[RemoteVoltageGroup],
        v_init: &[Complex64],
        cpf: bool,
    ) -> (KronHost<DefaultSolver>, KronHost<DefaultSolver>, usize) {
        let reference =
            ExtractedGridBundle::from_world(app.world_mut(), Some(rvc_groups), Some(v_init), true)
                .unwrap();
        let total_rvc = reference.total_rvc_groups;
        let mut reference = reference.into_builder::<DefaultSolver>(QlimControlConfig::default());
        if cpf {
            reference = reference.add_plugin(CpfBorderPlugin);
        }
        let reference = reference.build();

        let mut global =
            ExtractedGridBundle::from_world(app.world_mut(), Some(rvc_groups), Some(v_init), true)
                .unwrap()
                .into_builder::<DefaultSolver>(QlimControlConfig::default());
        if cpf {
            global = global.add_plugin(CpfBorderPlugin);
        }
        let global = global
            .add_plugin(GlobalAugmentedMatrixPlugin::<DefaultSolver>::default())
            .build();
        (reference, global, total_rvc)
    }

    fn max_voltage_diff(a: &DVector<Complex64>, b: &DVector<Complex64>) -> f64 {
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).norm())
            .fold(0.0_f64, f64::max)
    }

    #[test]
    #[ignore = "ACTIVSg70k large-scale test; run with --release -- --ignored"]
    fn global_augmented_pf_activsg70k_0rvc_and_565rvc() {
        let Some((mut app, v_init, all_rvc)) = load_70k() else {
            return;
        };
        let opts = HostSolveOptions {
            tol: 1e-8,
            max_iter: 25,
            ..Default::default()
        };

        for (label, groups) in [("0-RVC", &[][..]), ("565-RVC", &all_rvc[..])] {
            let (mut reference, mut global, total_rvc) =
                build_pair(&mut app, groups, &v_init, false);
            let ref_cold = reference.solve(&opts);
            let global_cold = global.solve(&opts);
            assert!(
                ref_cold.converged,
                "70k {label} Schur cold solve failed: {:?}",
                ref_cold.error
            );
            assert!(
                global_cold.converged,
                "70k {label} global cold solve failed: {:?}",
                global_cold.error
            );

            let ref_report = reference.solve(&opts);
            let global_report = global.solve(&opts);
            assert!(ref_report.converged && global_report.converged);
            assert_eq!(
                global_report.symbolic_builds, 1,
                "70k {label} symbolic rebuilt"
            );
            let ref_v = collect_full_voltages(reference.world_mut());
            let global_v = collect_full_voltages(global.world_mut());
            let max_dv = max_voltage_diff(&ref_v, &global_v);
            assert!(max_dv < 1e-10, "70k {label} voltage mismatch {max_dv:.3e}");
            assert_eq!(
                collect_bus_status(reference.world_mut()),
                collect_bus_status(global.world_mut()),
                "70k {label} bus status mismatch"
            );

            let ref_rvc = collect_remote_results(reference.world_mut(), total_rvc);
            let global_rvc = collect_remote_results(global.world_mut(), total_rvc);
            assert_eq!(ref_rvc.len(), global_rvc.len());
            for (a, b) in ref_rvc.iter().zip(&global_rvc) {
                assert_eq!(a.status, b.status, "70k {label} RVC status mismatch");
                assert!((a.v_actual_pu - b.v_actual_pu).abs() < 1e-10);
                assert!((a.lambda - b.lambda).abs() < 1e-8);
            }
            println!(
                "[Global PF ACTIVSg70k {label}] cold={:.1}/{:.1}ms warm={:.1}/{:.1}ms k={} sym={} dv={max_dv:.3e}",
                ref_cold.elapsed.as_secs_f64() * 1e3,
                global_cold.elapsed.as_secs_f64() * 1e3,
                ref_report.elapsed.as_secs_f64() * 1e3,
                global_report.elapsed.as_secs_f64() * 1e3,
                global_report.k_max,
                global_report.symbolic_builds,
            );
        }
    }

    #[test]
    #[ignore]
    fn global_augmented_cpf_activsg70k_qlim() {
        let Some((mut app, v_init, _)) = load_70k() else {
            return;
        };
        let (reference, global, _) = build_pair(&mut app, &[], &v_init, true);
        let solve_opts = HostSolveOptions {
            tol: 1e-6,
            max_iter: 20,
            use_fused_schur: true,
            ..Default::default()
        };
        let mut reference = KronCpfKernel::new(reference, 0, solve_opts);
        let mut global = KronCpfKernel::new(global, 0, solve_opts);
        let opts = CpfRunOptions {
            cpf: CpfOptions {
                step0: 2.0,
                step_max: 6.0,
                step_min: 5e-3,
                step_grow: 1.25,
                step_shrink: 0.5,
                max_points: 50,
                tol: 1e-6,
                base_max_iter: 25,
                max_corr_iter: 15,
            },
            base_lambda: 1.0,
            trace_lower_branch_points: 4,
            track_spectral: false,
        };

        let ref_report = run_continuation_driver(&mut reference, &opts).unwrap();
        let global_report = run_continuation_driver(&mut global, &opts).unwrap();
        assert!(ref_report.points.len() >= 3);
        assert!(global_report.points.len() >= 3);
        let lambda_diff = (ref_report.lambda_max() - global_report.lambda_max()).abs();
        assert!(
            lambda_diff < 1e-5,
            "70k CPF lambda mismatch {lambda_diff:.3e}"
        );
        assert_eq!(
            global
                .host()
                .world()
                .resource::<MatrixWorkspace<DefaultSolver>>()
                .symbolic_builds,
            1,
            "70k CPF symbolic rebuilt"
        );
        println!(
            "[Global CPF ACTIVSg70k Qlim] schur={:.2}s global={:.2}s pts={}/{} lmax={:.8}/{:.8} sym={}/{} term={:?}/{:?}",
            ref_report.stats.elapsed.as_secs_f64(),
            global_report.stats.elapsed.as_secs_f64(),
            ref_report.points.len(),
            global_report.points.len(),
            ref_report.lambda_max(),
            global_report.lambda_max(),
            reference
                .host()
                .world()
                .resource::<MatrixWorkspace<DefaultSolver>>()
                .symbolic_builds,
            global
                .host()
                .world()
                .resource::<MatrixWorkspace<DefaultSolver>>()
                .symbolic_builds,
            ref_report.termination,
            global_report.termination,
        );
    }
}
