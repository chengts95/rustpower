//! Outer `crate::cpf` integration (`KronCpfKernel` + `CpfBorderPlugin`).
//!
//! Zero duplication of continuation predictor/corrector/nose-tracing logic:
//! `crate::cpf::driver::run_continuation_driver` stays strictly the outer nose-tracing
//! framework, while `CpfBorderPlugin` appends ONE `(k + 1)`-th loading/hyperplane port
//! onto [`BorderTable`] inside [`KronHost`].
//!
//! Both tangent computation and hyperplane corrector execute through the exact same
//! `SolverPre -> SolverUpdate -> SolverPost` pure-matrix pipeline — supporting
//! unconstrained (`k = 0`), local Q-limits, POI-RVC stars, cross-grid RVC, and
//! recursive `VirtualPowerPlantMesh` subdomains uniformly!

use bevy_app::{App, Plugin};
use bevy_ecs::prelude::*;
use nalgebra::DVector;
use num_complex::Complex64;

use crate::{
    basic::solver::{DefaultSolver, Solve},
    cpf::{
        ContinuationCoords, CorrectorOutcome, CpfKernel, CpfPointRecord, LibCornerOutput,
        TangentOutput,
    },
    qlim::kernels::{LocalPvMode, RemoteMode, classify_local_pv},
};

use super::{
    contract::{
        BorderHandle, BorderTable, HostCommand, HostGrid, HostSolveOptions, HostState,
        PortStampTable, PostSet, PreSet, SolveMode, SolverPost, SolverPre,
    },
    host::KronHost,
    kernel::MatrixWorkspace,
    plugins::{
        MeshedPvSpec, MeshedPvState, PoiRvcStarSpec, PoiRvcStarState, QlimControlConfig,
        RemoteRvcSpec, RemoteRvcState, TerminalUnitSpec, TerminalUnitState,
    },
};

/// Active mode of [`CpfBorderPlugin`] inside a [`KronHost`].
#[derive(Clone, Debug, Default)]
pub enum CpfPortMode {
    /// Ordinary power flow (fixed `loading_alpha`, no `(k + 1)`-th border port emitted).
    #[default]
    FixedLoading,
    /// Tangent evaluation at current operating point: solves `J_aug * tau = [0; 1]`.
    Tangent {
        prev_tangent: Option<ContinuationCoords>,
    },
    /// Perpendicular-hyperplane Newton corrector: solves `t^T (z - pred) = 0`.
    Corrector {
        pred: ContinuationCoords,
        tangent: ContinuationCoords,
    },
}

/// Resource controlling the `(k + 1)`-th CPF continuation border port (explicitly set by
/// [`KronCpfKernel`], zero `Changed<T>`).
#[derive(Resource, Clone, Debug, Default)]
pub struct CpfBorderState {
    pub mode: CpfPortMode,
    pub handle: Option<BorderHandle>,
    pub d_alpha: f64,
}

fn cpf_emit_border_system(
    grid: Res<HostGrid>,
    ports: Res<PortStampTable>,
    mut border: ResMut<BorderTable>,
    mut state: ResMut<HostState>,
    mut cpf: ResMut<CpfBorderState>,
    remote_q: Query<(&RemoteRvcSpec, &RemoteRvcState)>,
) {
    match &cpf.mode {
        CpfPortMode::FixedLoading => {
            cpf.handle = None;
            cpf.d_alpha = 0.0;
            return;
        }
        CpfPortMode::Tangent { .. } | CpfPortMode::Corrector { .. } => {}
    }

    let n_active = grid.n_active();
    let npq = grid.npq;

    // 1. Allocate the (k + 1)-th CPF border port representing `delta_alpha`.
    let handle = border.alloc_port(None);
    cpf.handle = Some(handle);

    // 2. Column `u_col = dF_0 / dalpha = -s_dir_pu + PortStampTable.db` (adjusted by `kappa`).
    let mut u_col = Vec::with_capacity(grid.n_state());
    for i in 0..n_active {
        let mut dp = -grid.s_dir_pu[i].re;
        let mut dq = -grid.s_dir_pu[i].im;
        let mut kappa = 0.0;
        if let Some(pe) = ports.get_by_host(i) {
            dp += pe.db[0];
            dq += pe.db[1];
            kappa = pe.kappa;
        }
        if kappa != 0.0 {
            dp -= kappa * dq;
        }
        if dp != 0.0 {
            u_col.push((i, dp));
        }
        if i < npq && dq != 0.0 {
            u_col.push((n_active + i, dq));
        }
    }

    // Also inject `dQ_g / dalpha = -q_fixed + db_q` into any active saturated host PV border rows!
    let mut pv_dalpha_injections: Vec<(usize, f64)> = Vec::new();
    for pv_bus in npq..n_active {
        if let Some(b_row) = border.vm_border_of(pv_bus) {
            let mut dq = -grid.s_dir_pu[pv_bus].im;
            if let Some(pe) = ports.get_by_host(pv_bus) {
                dq += pe.db[1];
            }
            if dq != 0.0 {
                pv_dalpha_injections.push((b_row, dq));
            }
        }
    }

    // 3. Build hyperplane row `(w_row, c_row)` and scalar residual `phi`.
    let mut w_row = Vec::new();
    let mut c_row = Vec::new();
    let phi = match &cpf.mode {
        CpfPortMode::FixedLoading => unreachable!(),
        CpfPortMode::Tangent { prev_tangent } => {
            if let Some(pt) = prev_tangent {
                fill_hyperplane_row(&grid, &border, &remote_q, pt, handle.0, &mut w_row, &mut c_row);
            } else {
                // Base-point tangent: fix `t_alpha = 1.0`.
                c_row.push((handle.0, 1.0));
            }
            // In Tangent mode we solve `J_aug * tau = [0; +1]`; `rhs_u = -phi` => `phi = -1.0`.
            -1.0
        }
        CpfPortMode::Corrector { pred, tangent } => {
            fill_hyperplane_row(
                &grid,
                &border,
                &remote_q,
                tangent,
                handle.0,
                &mut w_row,
                &mut c_row,
            );
            // Current canonical coordinates in host active order + RemoteRvc aux + alpha.
            let mut r = tangent.lambda * (state.loading_alpha - pred.lambda);
            for i in 0..n_active {
                r += tangent.va[i] * (state.v[i].arg() - pred.va[i]);
                r += tangent.vm[i] * (state.v[i].norm() - pred.vm[i]);
            }
            for (spec, st) in &remote_q {
                if spec.rvc_group_idx < tangent.aux.len() {
                    r += tangent.aux[spec.rvc_group_idx]
                        * (st.lambda - pred.aux[spec.rvc_group_idx]);
                }
            }
            r
        }
    };

    let port = border.port_mut(handle);
    port.u_col = u_col;
    port.w_row = w_row;
    port.c_row = c_row;
    port.phi = phi;

    for (b_row, dq) in pv_dalpha_injections {
        border.port_mut(BorderHandle(b_row)).c_row.push((handle.0, dq));
    }

    // For Tangent mode, zero out `f0` and all non-CPF border residuals right before SolverUpdate!
    if matches!(cpf.mode, CpfPortMode::Tangent { .. }) {
        state.f0.fill(0.0);
        for idx in 0..handle.0 {
            border.port_mut(BorderHandle(idx)).phi = 0.0;
        }
    }
}

fn fill_hyperplane_row(
    grid: &HostGrid,
    border: &BorderTable,
    remote_q: &Query<(&RemoteRvcSpec, &RemoteRvcState)>,
    tangent: &ContinuationCoords,
    cpf_port_idx: usize,
    w_row: &mut Vec<(usize, f64)>,
    c_row: &mut Vec<(usize, f64)>,
) {
    let n_active = grid.n_active();
    let npq = grid.npq;
    for i in 0..n_active {
        let t_va = tangent.va[i];
        if t_va != 0.0 {
            w_row.push((i, t_va));
        }
    }
    for i in 0..npq {
        let t_vm = tangent.vm[i];
        if t_vm != 0.0 {
            w_row.push((n_active + i, t_vm));
        }
    }
    for i in npq..n_active {
        if let Some(b_col) = border.vm_border_of(i) {
            let t_vm = tangent.vm[i];
            if t_vm != 0.0 {
                c_row.push((b_col, t_vm));
            }
        }
    }
    for (spec, st) in remote_q.iter() {
        if let Some(h) = st.border_handle {
            if spec.rvc_group_idx < tangent.aux.len() {
                let t_aux = tangent.aux[spec.rvc_group_idx];
                if t_aux != 0.0 {
                    c_row.push((h.0, t_aux));
                }
            }
        }
    }
    c_row.push((cpf_port_idx, tangent.lambda));
}

fn cpf_extract_step_system(
    mut state: ResMut<HostState>,
    mut cpf: ResMut<CpfBorderState>,
) {
    if state.mode != SolveMode::Newton || state.last_error.is_some() {
        cpf.d_alpha = 0.0;
        state.d_alpha = 0.0;
        return;
    }
    let Some(handle) = cpf.handle else {
        cpf.d_alpha = 0.0;
        state.d_alpha = 0.0;
        return;
    };
    if matches!(cpf.mode, CpfPortMode::Corrector { .. }) && handle.0 < state.du.len() {
        let da = state.du[handle.0];
        cpf.d_alpha = da;
        state.d_alpha = da;
    } else {
        cpf.d_alpha = 0.0;
        state.d_alpha = 0.0;
    }
}

fn cpf_post_update_system(
    mut state: ResMut<HostState>,
    cpf: Res<CpfBorderState>,
) {
    if state.mode != SolveMode::Newton || state.last_error.is_some() {
        return;
    }
    if matches!(cpf.mode, CpfPortMode::Corrector { .. }) && cpf.d_alpha != 0.0 {
        state.loading_alpha += state.damping * cpf.d_alpha;
    }
}

/// Plugin adding the `(k + 1)`-th CPF continuation hyperplane port onto any [`KronHost`].
#[derive(Default)]
pub struct CpfBorderPlugin;

impl Plugin for CpfBorderPlugin {
    fn build(&self, app: &mut App) {
        if !app.world().contains_resource::<CpfBorderState>() {
            app.insert_resource(CpfBorderState::default());
        }
        app.add_systems(
            SolverPre,
            cpf_emit_border_system.in_set(PreSet::EmitOuterBorders),
        );
        app.add_systems(
            SolverPost,
            (
                cpf_extract_step_system.in_set(PostSet::ExtractOuterStep),
                cpf_post_update_system.in_set(PostSet::ApplyUpdates),
            ),
        );
    }
}

// ============================================================================
// Snapshot Checkpoint & `CpfKernel` Adapter
// ============================================================================

#[derive(Clone)]
struct KronCpfCheckpoint {
    v_host: Vec<Complex64>,
    loading_alpha: f64,
    qlim_active: bool,
    term_states: Vec<TerminalUnitState>,
    poi_states: Vec<PoiRvcStarState>,
    meshed_states: Vec<MeshedPvState>,
    remote_states: Vec<RemoteRvcState>,
}

/// Thin outer [`CpfKernel`] adapter wrapping any [`KronHost`] with [`CpfBorderPlugin`] installed.
pub struct KronCpfKernel<S: Solve + Default + Send + Sync + 'static = DefaultSolver> {
    host: KronHost<S>,
    total_rvc_groups: usize,
    solve_opts: HostSolveOptions,
    accepted_mode_by_orig: Vec<LocalPvMode>,
    checkpoint: Option<KronCpfCheckpoint>,
}

impl<S: Solve + Default + Send + Sync + 'static> KronCpfKernel<S> {
    pub fn new(host: KronHost<S>, total_rvc_groups: usize, solve_opts: HostSolveOptions) -> Self {
        let n_orig = host.grid().n_orig_buses;
        Self {
            host,
            total_rvc_groups,
            solve_opts,
            accepted_mode_by_orig: vec![LocalPvMode::Pv; n_orig],
            checkpoint: None,
        }
    }

    pub fn host(&self) -> &KronHost<S> {
        &self.host
    }

    pub fn host_mut(&mut self) -> &mut KronHost<S> {
        &mut self.host
    }

    fn current_mode_by_orig(&mut self) -> Vec<LocalPvMode> {
        let n_orig = self.host.grid().n_orig_buses;
        let mut modes = vec![LocalPvMode::Pv; n_orig];
        let w = self.host.world_mut();
        {
            let mut q = w.query::<(&MeshedPvSpec, &MeshedPvState)>();
            for (spec, st) in q.iter(w) {
                modes[spec.local.orig_bus] = st.mode;
            }
        }
        {
            let mut q = w.query::<(&TerminalUnitSpec, &TerminalUnitState)>();
            for (spec, st) in q.iter(w) {
                modes[spec.orig_g] = st.mode;
            }
        }
        modes
    }

    fn snapshot_state(&mut self) -> KronCpfCheckpoint {
        let w = self.host.world_mut();
        let v_host = w.resource::<HostState>().v.clone();
        let loading_alpha = w.resource::<HostState>().loading_alpha;
        let qlim_active = w
            .get_resource::<QlimControlConfig>()
            .map_or(false, |c| c.qlim_active);
        let term_states = {
            let mut q = w.query::<&TerminalUnitState>();
            q.iter(w).copied().collect()
        };
        let poi_states = {
            let mut q = w.query::<&PoiRvcStarState>();
            q.iter(w).cloned().collect()
        };
        let meshed_states = {
            let mut q = w.query::<&MeshedPvState>();
            q.iter(w).copied().collect()
        };
        let remote_states = {
            let mut q = w.query::<&RemoteRvcState>();
            q.iter(w).cloned().collect()
        };
        KronCpfCheckpoint {
            v_host,
            loading_alpha,
            qlim_active,
            term_states,
            poi_states,
            meshed_states,
            remote_states,
        }
    }

    fn restore_state(&mut self, ckpt: &KronCpfCheckpoint) {
        let w = self.host.world_mut();
        {
            let mut st = w.resource_mut::<HostState>();
            st.v.copy_from_slice(&ckpt.v_host);
            st.sync_polar_from_v();
            st.loading_alpha = ckpt.loading_alpha;
        }
        if let Some(mut cfg) = w.get_resource_mut::<QlimControlConfig>() {
            cfg.qlim_active = ckpt.qlim_active;
        }
        {
            let mut q = w.query::<&mut TerminalUnitState>();
            for (mut dst, src) in q.iter_mut(w).zip(ckpt.term_states.iter()) {
                *dst = *src;
            }
        }
        {
            let mut q = w.query::<&mut PoiRvcStarState>();
            for (mut dst, src) in q.iter_mut(w).zip(ckpt.poi_states.iter()) {
                *dst = src.clone();
            }
        }
        {
            let mut q = w.query::<&mut MeshedPvState>();
            for (mut dst, src) in q.iter_mut(w).zip(ckpt.meshed_states.iter()) {
                *dst = *src;
            }
        }
        {
            let mut q = w.query::<&mut RemoteRvcState>();
            for (mut dst, src) in q.iter_mut(w).zip(ckpt.remote_states.iter()) {
                *dst = src.clone();
            }
        }
    }
}

impl<S: Solve + Default + Send + Sync + 'static> CpfKernel for KronCpfKernel<S> {
    fn solve_base_point(
        &mut self,
        base_lambda: f64,
        tol: f64,
        max_iter: usize,
        factorizations: &mut usize,
        resolves: &mut usize,
    ) -> Result<usize, String> {
        self.host.world_mut().resource_mut::<CpfBorderState>().mode = CpfPortMode::FixedLoading;
        self.host.push_command(HostCommand::SetLoading(base_lambda));
        self.host.push_command(HostCommand::SetSolveMode(SolveMode::Newton));
        let mut opts = self.solve_opts;
        opts.tol = tol;
        opts.max_iter = max_iter;
        opts.reset_voltages_before_solve = true;
        let rep = self.host.solve(&opts);
        *factorizations += rep.factorizations;
        *resolves += rep.resolves;
        if !rep.converged {
            return Err(rep.error.unwrap_or_else(|| {
                format!(
                    "KronCpfKernel base point did not converge (mis={:.3e})",
                    rep.max_mismatch
                )
            }));
        }
        Ok(rep.iterations)
    }

    fn save_checkpoint(&mut self) {
        self.checkpoint = Some(self.snapshot_state());
    }

    fn rollback_checkpoint(&mut self) {
        if let Some(ckpt) = self.checkpoint.clone() {
            self.restore_state(&ckpt);
        }
    }

    fn commit_accepted_point(&mut self) {
        self.accepted_mode_by_orig = self.current_mode_by_orig();
    }

    fn coords(&self) -> ContinuationCoords {
        let grid = self.host.grid();
        let state = self.host.state();
        let n_active = grid.n_active();
        let mut va = vec![0.0; n_active];
        let mut vm = vec![0.0; n_active];
        for i in 0..n_active {
            va[i] = state.v[i].arg();
            vm[i] = state.v[i].norm();
        }
        let mut aux = vec![0.0; self.total_rvc_groups];
        // Note: `world()` immutable query is not needed if we inspect via `RemoteRvcSpec`
        // (we fill `aux` from `RemoteRvcState` when `total_rvc_groups > 0`).
        if self.total_rvc_groups > 0 {
            let w = self.host.world();
            for arch in w.archetypes().iter() {
                if let (Some(spec_id), Some(st_id)) = (
                    w.component_id::<RemoteRvcSpec>(),
                    w.component_id::<RemoteRvcState>(),
                ) {
                    if arch.contains(spec_id) && arch.contains(st_id) {
                        for e in arch.entities() {
                            if let (Some(spec), Some(st)) = (
                                w.get::<RemoteRvcSpec>(e.id()),
                                w.get::<RemoteRvcState>(e.id()),
                            ) {
                                if spec.rvc_group_idx < aux.len() {
                                    aux[spec.rvc_group_idx] = st.lambda;
                                }
                            }
                        }
                    }
                }
            }
        }
        ContinuationCoords {
            va,
            vm,
            aux,
            lambda: state.loading_alpha,
        }
    }

    fn apply_prediction(&mut self, tangent: &ContinuationCoords, step: f64) -> ContinuationCoords {
        let n_active = self.host.grid().n_active();
        let npq = self.host.grid().npq;

        // Advance host PQ/PV angles and PQ / saturated-PV magnitudes.
        let active_pv_modes: Vec<(usize, LocalPvMode, f64)> = {
            let w = self.host.world_mut();
            let mut q = w.query::<(&MeshedPvSpec, &MeshedPvState)>();
            q.iter(w)
                .map(|(spec, st)| (spec.local.perm_bus, st.mode, spec.local.v_set_pu))
                .collect()
        };
        let poi_modes: Vec<(usize, RemoteMode, f64)> = {
            let w = self.host.world_mut();
            let mut q = w.query::<(&PoiRvcStarSpec, &PoiRvcStarState)>();
            q.iter(w)
                .map(|(spec, st)| (spec.host_perm_s, st.rvc_mode, spec.v_set_pu))
                .collect()
        };

        {
            let mut st = self.host.world_mut().resource_mut::<HostState>();
            for i in 0..n_active {
                let va = st.v_a[i] + step * tangent.va[i];
                let vm = if i < npq {
                    (st.v_m[i] + step * tangent.vm[i]).max(0.15)
                } else {
                    st.v_m[i]
                };
                st.set_bus_polar(i, vm, va);
            }
            for (perm, mode, v_set) in active_pv_modes {
                let va = st.v_a[perm];
                let vm = if mode != LocalPvMode::Pv {
                    (st.v_m[perm] + step * tangent.vm[perm]).max(0.15)
                } else {
                    v_set
                };
                st.set_bus_polar(perm, vm, va);
            }
            for (perm, mode, v_set) in poi_modes {
                let va = st.v_a[perm];
                let vm = if mode != RemoteMode::Regulating {
                    (st.v_m[perm] + step * tangent.vm[perm]).max(0.15)
                } else {
                    v_set
                };
                st.set_bus_polar(perm, vm, va);
            }
            st.loading_alpha += step * tangent.lambda;
        }

        // Advance condensed TerminalUnit states along the exact local manifold tangent
        // `d_g = -L_gs * (step * t_s) + inv_da * (step * t_alpha)` for fast corrector convergence.
        {
            let w = self.host.world_mut();
            let mut q = w.query::<(&TerminalUnitSpec, &mut TerminalUnitState)>();
            for (spec, mut st) in q.iter_mut(w) {
                let s = spec.host_perm_s;
                let dva_s = step * tangent.va[s];
                let dvm_s = step * tangent.vm[s];
                let da = step * tangent.lambda;
                let dva_g = -(st.l_gs[0][0] * dva_s + st.l_gs[0][1] * dvm_s) + st.inv_da[0] * da;
                let dvm_g = if st.mode == LocalPvMode::Pv {
                    0.0
                } else {
                    -(st.l_gs[1][0] * dva_s + st.l_gs[1][1] * dvm_s) + st.inv_da[1] * da
                };
                let new_vm = if st.mode == LocalPvMode::Pv {
                    spec.v_set_pu
                } else {
                    (st.v_m + dvm_g).max(0.15)
                };
                st.v_a += dva_g;
                st.snap_vm(new_vm);
            }
        }

        // Advance RemoteRvc auxiliary variables.
        {
            let w = self.host.world_mut();
            let mut q = w.query::<(&RemoteRvcSpec, &mut RemoteRvcState)>();
            for (spec, mut st) in q.iter_mut(w) {
                if spec.rvc_group_idx < tangent.aux.len() {
                    st.lambda = (st.lambda + step * tangent.aux[spec.rvc_group_idx])
                        .clamp(spec.group.lambda_min, spec.group.lambda_max);
                }
            }
        }

        self.coords()
    }

    fn compute_tangent(
        &mut self,
        prev_tangent: Option<&ContinuationCoords>,
        _track_spectral: bool,
        factorizations: &mut usize,
        resolves: &mut usize,
    ) -> Result<TangentOutput, String> {
        // Use the exact same `SolverPre -> SolverUpdate` pipeline with `CpfPortMode::Tangent`!
        self.host.world_mut().resource_mut::<CpfBorderState>().mode = CpfPortMode::Tangent {
            prev_tangent: prev_tangent.cloned(),
        };
        *self.host.world_mut().resource_mut::<HostSolveOptions>() = self.solve_opts;
        self.host
            .world_mut()
            .resource_mut::<MatrixWorkspace<S>>()
            .reset_run_stats();

        // Freeze active set during tangent evaluation (so LIB corner modes are never overwritten!).
        if let Some(mut cfg) = self.host.world_mut().get_resource_mut::<QlimControlConfig>() {
            cfg.freeze_active_set = true;
        }

        self.host.prepare_iteration(0);
        // Keep `SolveMode::Newton` during `SolverUpdate` so `rhs_0 = -f0 = 0`, `rhs_u = -phi = [0; 1]`!
        self.host.world_mut().resource_mut::<HostState>().mode = SolveMode::Newton;
        self.host.run_pre();
        // Do NOT overwrite zeroed `f0` with `assemble_residual`; run `SolverUpdate` directly!
        let upd_res = self.host.run_update();
        if let Some(mut cfg) = self.host.world_mut().get_resource_mut::<QlimControlConfig>() {
            cfg.freeze_active_set = false;
        }
        upd_res?;

        {
            let ws = self.host.world().resource::<MatrixWorkspace<S>>();
            *factorizations += ws.factorizations;
            *resolves += ws.resolves;
        }

        let n_active = self.host.grid().n_active();
        let npq = self.host.grid().npq;
        let cpf_handle = self
            .host
            .world()
            .resource::<CpfBorderState>()
            .handle
            .ok_or("CPF tangent port was not allocated")?;

        let (mut tangent, mut norm) = {
            let state = self.host.state();
            let border = self.host.world().resource::<BorderTable>();
            let mut va = vec![0.0; n_active];
            let mut vm = vec![0.0; n_active];
            for i in 0..n_active {
                va[i] = state.dx_0[i];
                if i < npq {
                    vm[i] = state.dx_0[n_active + i];
                } else if let Some(b_idx) = border.vm_border_of(i) {
                    vm[i] = state.du[b_idx];
                }
            }
            let mut aux = vec![0.0; self.total_rvc_groups];
            if self.total_rvc_groups > 0 {
                let w = self.host.world();
                for arch in w.archetypes().iter() {
                    if let (Some(spec_id), Some(st_id)) = (
                        w.component_id::<RemoteRvcSpec>(),
                        w.component_id::<RemoteRvcState>(),
                    ) {
                        if arch.contains(spec_id) && arch.contains(st_id) {
                            for e in arch.entities() {
                                if let (Some(spec), Some(st)) = (
                                    w.get::<RemoteRvcSpec>(e.id()),
                                    w.get::<RemoteRvcState>(e.id()),
                                ) {
                                    if let Some(h) = st.border_handle {
                                        if spec.rvc_group_idx < aux.len() && h.0 < state.du.len() {
                                            aux[spec.rvc_group_idx] = state.du[h.0];
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            let t_alpha = state.du[cpf_handle.0];
            let t = ContinuationCoords {
                va,
                vm,
                aux,
                lambda: t_alpha,
            };
            let n = t.norm();
            (t, n)
        };

        if !norm.is_finite() || norm < 1e-14 {
            return Err("CPF tangent norm vanished".into());
        }
        tangent.scale(1.0 / norm);
        if let Some(prev) = prev_tangent {
            if tangent.dot(prev) < 0.0 {
                tangent.scale(-1.0);
            }
        } else if tangent.lambda < 0.0 {
            tangent.scale(-1.0);
        }
        norm = tangent.norm();
        if (norm - 1.0).abs() > 1e-12 {
            tangent.scale(1.0 / norm);
        }

        self.host.world_mut().resource_mut::<CpfBorderState>().mode = CpfPortMode::FixedLoading;
        Ok(TangentOutput {
            tangent,
            sigma_min_j0: None,
            sigma_min_s: None,
        })
    }

    fn run_corrector(
        &mut self,
        pred: &ContinuationCoords,
        tangent: &ContinuationCoords,
        tol: f64,
        max_iter: usize,
        factorizations: &mut usize,
        resolves: &mut usize,
    ) -> Result<CorrectorOutcome, ()> {
        self.host.world_mut().resource_mut::<CpfBorderState>().mode = CpfPortMode::Corrector {
            pred: pred.clone(),
            tangent: tangent.clone(),
        };
        if let Some(mut cfg) = self.host.world_mut().get_resource_mut::<QlimControlConfig>() {
            cfg.qlim_active = true;
        }
        let mut opts = self.solve_opts;
        opts.tol = tol;
        opts.max_iter = max_iter;
        opts.reset_voltages_before_solve = false;

        let rep = self.host.solve(&opts);
        *factorizations += rep.factorizations;
        *resolves += rep.resolves;
        self.host.world_mut().resource_mut::<CpfBorderState>().mode = CpfPortMode::FixedLoading;

        if !rep.converged {
            return Err(());
        }

        let cur_modes = self.current_mode_by_orig();
        let mut newly_clamped_orig_buses = Vec::new();
        for (orig, (&prev, &cur)) in self
            .accepted_mode_by_orig
            .iter()
            .zip(cur_modes.iter())
            .enumerate()
        {
            if prev == LocalPvMode::Pv && cur != LocalPvMode::Pv {
                newly_clamped_orig_buses.push(orig);
            }
        }

        Ok(CorrectorOutcome {
            iterations: rep.iterations,
            newly_clamped_orig_buses,
        })
    }

    fn try_turn_lib_corner(
        &mut self,
        pre_tangent: &ContinuationCoords,
        probe_step: f64,
        track_spectral: bool,
        factorizations: &mut usize,
        resolves: &mut usize,
    ) -> Option<LibCornerOutput> {
        let enable_qlim = self
            .host
            .world()
            .get_resource::<QlimControlConfig>()
            .map_or(false, |c| c.enable_local_qlim);
        if !enable_qlim {
            return None;
        }
        let gamma_scale = self
            .host
            .world()
            .get_resource::<QlimControlConfig>()
            .map_or(0.05, |c| c.gamma_scale);
        let allow_release = self
            .host
            .world()
            .get_resource::<QlimControlConfig>()
            .map_or(true, |c| c.allow_pv_release);

        self.save_checkpoint();
        let _ = self.apply_prediction(pre_tangent, probe_step);
        self.host.prepare_iteration(0);
        self.host.world_mut().resource_mut::<CpfBorderState>().mode = CpfPortMode::FixedLoading;
        self.host.run_pre();
        let _ = self.host.assemble_residual();

        // Find any MeshedPv or TerminalUnit that crosses its Q-limit under the small probe.
        let mut triggers: Vec<(usize, bool, usize, LocalPvMode)> = Vec::new(); // (orig_bus, is_term, perm_or_orig, mode)
        {
            let w = self.host.world_mut();
            let s_tot = w.resource::<HostState>().s_calc_total.clone();
            let v_host = w.resource::<HostState>().v.clone();
            let alpha = w.resource::<HostState>().loading_alpha;
            let mut q_m = w.query::<(&MeshedPvSpec, &MeshedPvState)>();
            for (spec, st) in q_m.iter(w) {
                if st.mode == LocalPvMode::Pv {
                    let q_gen = s_tot[spec.local.perm_bus].im - alpha * spec.local.q_fixed_pu;
                    let cand = classify_local_pv(
                        q_gen,
                        v_host[spec.local.perm_bus].norm(),
                        &spec.local,
                        gamma_scale * spec.local.b_scale,
                        LocalPvMode::Pv,
                        allow_release,
                    );
                    if cand != LocalPvMode::Pv {
                        triggers.push((spec.local.orig_bus, false, spec.local.perm_bus, cand));
                    }
                }
            }
            let mut q_t = w.query::<(&TerminalUnitSpec, &TerminalUnitState)>();
            for (spec, st) in q_t.iter(w) {
                if st.mode == LocalPvMode::Pv {
                    if st.q_gen_pu > spec.q_max_pu {
                        triggers.push((spec.orig_g, true, spec.host_perm_s, LocalPvMode::QMax));
                    } else if st.q_gen_pu < spec.q_min_pu {
                        triggers.push((spec.orig_g, true, spec.host_perm_s, LocalPvMode::QMin));
                    }
                }
            }
        }

        // Restore exact corner state.
        self.rollback_checkpoint();
        // Fallback: if the small probe didn't cross yet, select the tightest PV bus near its Q-limit.
        if triggers.is_empty() {
            self.host.prepare_iteration(0);
            self.host.world_mut().resource_mut::<CpfBorderState>().mode = CpfPortMode::FixedLoading;
            if let Some(mut cfg) = self.host.world_mut().get_resource_mut::<QlimControlConfig>() {
                cfg.freeze_active_set = true;
            }
            self.host.run_pre();
            let _ = self.host.assemble_residual();
            if let Some(mut cfg) = self.host.world_mut().get_resource_mut::<QlimControlConfig>() {
                cfg.freeze_active_set = false;
            }
            let mut best: Option<(f64, usize, bool, usize, LocalPvMode)> = None;
            let w = self.host.world_mut();
            let s_tot = w.resource::<HostState>().s_calc_total.clone();
            let alpha = w.resource::<HostState>().loading_alpha;
            {
                let mut q_m = w.query::<(&MeshedPvSpec, &MeshedPvState)>();
                for (spec, st) in q_m.iter(w) {
                    if st.mode == LocalPvMode::Pv {
                        let q_gen = s_tot[spec.local.perm_bus].im - alpha * spec.local.q_fixed_pu;
                        let m_max = spec.local.q_max_pu - q_gen;
                        let m_min = q_gen - spec.local.q_min_pu;
                        if m_max.is_finite() && m_max < 0.08 && best.is_none_or(|b| m_max < b.0) {
                            best = Some((
                                m_max,
                                spec.local.orig_bus,
                                false,
                                spec.local.perm_bus,
                                LocalPvMode::QMax,
                            ));
                        }
                        if m_min.is_finite() && m_min < 0.08 && best.is_none_or(|b| m_min < b.0) {
                            best = Some((
                                m_min,
                                spec.local.orig_bus,
                                false,
                                spec.local.perm_bus,
                                LocalPvMode::QMin,
                            ));
                        }
                    }
                }
            }
            {
                let mut q_t = w.query::<(&TerminalUnitSpec, &TerminalUnitState)>();
                for (spec, st) in q_t.iter(w) {
                    if st.mode == LocalPvMode::Pv {
                        let m_max = spec.q_max_pu - st.q_gen_pu;
                        let m_min = st.q_gen_pu - spec.q_min_pu;
                        if m_max.is_finite() && m_max < 0.08 && best.is_none_or(|b| m_max < b.0) {
                            best = Some((
                                m_max,
                                spec.orig_g,
                                true,
                                spec.host_perm_s,
                                LocalPvMode::QMax,
                            ));
                        }
                        if m_min.is_finite() && m_min < 0.08 && best.is_none_or(|b| m_min < b.0) {
                            best = Some((
                                m_min,
                                spec.orig_g,
                                true,
                                spec.host_perm_s,
                                LocalPvMode::QMin,
                            ));
                        }
                    }
                }
            }
            if let Some((_, orig, is_term, perm, mode)) = best {
                triggers.push((orig, is_term, perm, mode));
            }
        }
        if triggers.is_empty() {
            return None;
        }

        // Force candidate post-limit modes at the corner and compute post-limit tangent.
        let trigger_buses: Vec<usize> = triggers.iter().map(|t| t.0).collect();
        {
            let w = self.host.world_mut();
            for &(orig, is_term, _, mode) in &triggers {
                if is_term {
                    let mut q = w.query::<(&TerminalUnitSpec, &mut TerminalUnitState)>();
                    for (spec, mut st) in q.iter_mut(w) {
                        if spec.orig_g == orig {
                            st.mode = mode;
                        }
                    }
                } else {
                    let mut q = w.query::<(&MeshedPvSpec, &mut MeshedPvState)>();
                    for (spec, mut st) in q.iter_mut(w) {
                        if spec.local.orig_bus == orig {
                            st.mode = mode;
                        }
                    }
                }
            }
        }

        let Ok(mut post_out) =
            self.compute_tangent(None, track_spectral, factorizations, resolves)
        else {
            self.rollback_checkpoint();
            return None;
        };

        // Orient into KKT-feasible half-space (QMax -> d|V| < 0; QMin -> d|V| > 0).
        let mut score = 0.0;
        let w = self.host.world_mut();
        for &(orig, is_term, perm, mode) in &triggers {
            let tv = if !is_term {
                post_out.tangent.vm[perm]
            } else {
                let mut t_vm_g = 0.0;
                let mut q_t = w.query::<(&TerminalUnitSpec, &TerminalUnitState)>();
                for (spec, st) in q_t.iter(w) {
                    if spec.orig_g == orig {
                        let t_va_s = post_out.tangent.va[perm];
                        let t_vm_s = post_out.tangent.vm[perm];
                        t_vm_g = -(st.l_gs[1][0] * t_va_s + st.l_gs[1][1] * t_vm_s)
                            + st.inv_da[1] * post_out.tangent.lambda;
                        break;
                    }
                }
                t_vm_g
            };
            match mode {
                LocalPvMode::QMax => score -= tv,
                LocalPvMode::QMin => score += tv,
                LocalPvMode::Pv => {}
            }
        }
        if score < 0.0 {
            post_out.tangent.scale(-1.0);
        }
        if post_out.tangent.lambda >= 0.0 {
            self.rollback_checkpoint();
            return None;
        }

        Some(LibCornerOutput {
            trigger_buses,
            post_tangent: post_out,
        })
    }

    fn extract_point(
        &self,
        corr_iters: usize,
        t_lambda: f64,
        sigma_min_j0: Option<f64>,
        sigma_min_s: Option<f64>,
    ) -> CpfPointRecord {
        let grid = self.host.grid();
        let state = self.host.state();
        let w = self.host.world();
        let mut voltage = DVector::from_element(grid.n_orig_buses, Complex64::new(1.0, 0.0));
        for (perm, &orig) in grid.perm_to_orig.iter().enumerate() {
            if orig < voltage.len() {
                voltage[orig] = state.v[perm];
            }
        }

        let mut clamped_qmax = 0usize;
        let mut clamped_qmin = 0usize;
        let mut rvc_v_actual = vec![0.0; self.total_rvc_groups];
        let mut rvc_status_code = vec![0u8; self.total_rvc_groups];

        for arch in w.archetypes().iter() {
            if let (Some(s_id), Some(st_id)) = (
                w.component_id::<TerminalUnitSpec>(),
                w.component_id::<TerminalUnitState>(),
            ) {
                if arch.contains(s_id) && arch.contains(st_id) {
                    for e in arch.entities() {
                        let spec = w.get::<TerminalUnitSpec>(e.id()).unwrap();
                        let st = w.get::<TerminalUnitState>(e.id()).unwrap();
                        if spec.orig_g < voltage.len() {
                            voltage[spec.orig_g] = st.v_g;
                        }
                        match st.mode {
                            LocalPvMode::QMax => clamped_qmax += 1,
                            LocalPvMode::QMin => clamped_qmin += 1,
                            LocalPvMode::Pv => {}
                        }
                    }
                }
            }
            if let Some(st_id) = w.component_id::<MeshedPvState>() {
                if arch.contains(st_id) {
                    for e in arch.entities() {
                        let st = w.get::<MeshedPvState>(e.id()).unwrap();
                        match st.mode {
                            LocalPvMode::QMax => clamped_qmax += 1,
                            LocalPvMode::QMin => clamped_qmin += 1,
                            LocalPvMode::Pv => {}
                        }
                    }
                }
            }
            if let (Some(s_id), Some(st_id)) = (
                w.component_id::<PoiRvcStarSpec>(),
                w.component_id::<PoiRvcStarState>(),
            ) {
                if arch.contains(s_id) && arch.contains(st_id) {
                    for e in arch.entities() {
                        let spec = w.get::<PoiRvcStarSpec>(e.id()).unwrap();
                        let st = w.get::<PoiRvcStarState>(e.id()).unwrap();
                        for (us, ust) in spec.units.iter().zip(st.units.iter()) {
                            if us.orig_g < voltage.len() {
                                voltage[us.orig_g] = ust.v_g;
                            }
                        }
                        if spec.rvc_group_idx < self.total_rvc_groups {
                            rvc_v_actual[spec.rvc_group_idx] = state.v[spec.host_perm_s].norm();
                            rvc_status_code[spec.rvc_group_idx] = match st.rvc_mode {
                                RemoteMode::Regulating => 0,
                                RemoteMode::AtMin => 1,
                                RemoteMode::AtMax => 2,
                            };
                        }
                    }
                }
            }
            if let (Some(s_id), Some(st_id)) = (
                w.component_id::<RemoteRvcSpec>(),
                w.component_id::<RemoteRvcState>(),
            ) {
                if arch.contains(s_id) && arch.contains(st_id) {
                    for e in arch.entities() {
                        let spec = w.get::<RemoteRvcSpec>(e.id()).unwrap();
                        let st = w.get::<RemoteRvcState>(e.id()).unwrap();
                        if spec.rvc_group_idx < self.total_rvc_groups {
                            rvc_v_actual[spec.rvc_group_idx] =
                                state.v[spec.group.target_perm_bus].norm();
                            rvc_status_code[spec.rvc_group_idx] = if st.conflicting {
                                3
                            } else {
                                match st.mode {
                                    RemoteMode::Regulating => 0,
                                    RemoteMode::AtMin => 1,
                                    RemoteMode::AtMax => 2,
                                }
                            };
                        }
                    }
                }
            }
        }

        let active_border_k = w.resource::<BorderTable>().len();

        CpfPointRecord {
            lambda: state.loading_alpha,
            voltage,
            corrector_iterations: corr_iters,
            clamped_qmax,
            clamped_qmin,
            active_border_k,
            t_lambda,
            sigma_min_j0,
            sigma_min_s,
            rvc_v_actual,
            rvc_status_code,
        }
    }
}
