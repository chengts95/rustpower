//! Fixed-base CPF adapter. Event continuation lives in nonsmooth_cpf.

use bevy_app::{App, Plugin};
use bevy_ecs::prelude::*;
use nalgebra::DVector;
use num_complex::Complex64;

use crate::{
    basic::solver::{DefaultSolver, Solve},
    cpf::{ContinuationCoords, CorrectorOutcome, CpfKernel, CpfPointRecord, TangentOutput},
    qlim::kernels::{LocalPvMode, RemoteMode},
};

use super::{
    constraint_world::{ConstraintTopology, DynamicAugmentedBus},
    contract::{
        BorderHandle, BorderTable, HostCommand, HostGrid, HostSolveOptions, HostState,
        PortStampTable, PostSet, PreSet, SolveMode, SolverPost, SolverPre, SolverRollback,
        SolverSaveCheckpoint,
    },
    global_native::{NativeGlobalWorkspace, is_world_native_global},
    host::KronHost,
    kernel::MatrixWorkspace,
    plugins::{
        EvaluationPurpose, HostBusEntities, HostOrigBus, MeshedPvSpec, MeshedPvState, PinVm,
        PoiRvcStarSpec, PoiRvcStarState, QlimControlConfig, RemoteRvcSpec, RemoteRvcState,
        TerminalUnitSpec, TerminalUnitState,
    },
    spectral::{SpectralDiagnostics, diagnostics},
};

#[derive(Resource, Default, Clone)]
struct CpfPortCheckpoint {
    handle: Option<BorderHandle>,
    d_alpha: f64,
}

// ============================================================================
// 1. CpfBorderPlugin: The (k + 1)-th Continuation Hyperplane Port
// ============================================================================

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

/// Plugin adding the `(k + 1)`-th CPF continuation hyperplane port onto any [`KronHost`].
#[derive(Default)]
pub struct CpfBorderPlugin;

impl Plugin for CpfBorderPlugin {
    fn build(&self, app: &mut App) {
        super::nonsmooth_cpf::install(app);
        if !app.world().contains_resource::<CpfBorderState>() {
            app.insert_resource(CpfBorderState::default());
        }
        if !app.world().contains_resource::<CpfPortCheckpoint>() {
            app.insert_resource(CpfPortCheckpoint::default());
        }
        app.add_systems(
            SolverSaveCheckpoint,
            |cpf: Res<CpfBorderState>, mut ck: ResMut<CpfPortCheckpoint>| {
                ck.handle = cpf.handle;
                ck.d_alpha = cpf.d_alpha;
            },
        );
        app.add_systems(
            SolverRollback,
            |ck: Res<CpfPortCheckpoint>, mut cpf: ResMut<CpfBorderState>| {
                cpf.mode = CpfPortMode::FixedLoading;
                cpf.handle = ck.handle;
                cpf.d_alpha = ck.d_alpha;
            },
        );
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

#[allow(clippy::too_many_arguments)]
fn cpf_emit_border_system(
    topo: Option<Res<ConstraintTopology>>,
    native: Option<Res<NativeGlobalWorkspace>>,
    grid: Res<HostGrid>,
    ports: Res<PortStampTable>,
    mut border: ResMut<BorderTable>,
    mut state: ResMut<HostState>,
    mut cpf: ResMut<CpfBorderState>,
    remote_q: Query<(&RemoteRvcSpec, &RemoteRvcState)>,
    events: Res<super::EventTable>,
) {
    // NativeGlobal handles its CPF continuation row/col directly inside `NativeGlobalWorkspace`
    // (`BorderTable` must remain 100% empty!), while still publishing the hyperplane mismatch into
    // `HostState::extra_mismatch` so convergence requires BOTH `||F|| < tol` AND `|t^T(z-z_p)| < tol`!
    if topo.is_some() && native.is_some() {
        cpf.handle = None;
        match &cpf.mode {
            CpfPortMode::FixedLoading => {
                cpf.d_alpha = 0.0;
            }
            CpfPortMode::Tangent { .. } => {}
            CpfPortMode::Corrector { pred, tangent } => {
                let h = if let Some(id) = &events.locate {
                    let Some(e) = events.get(id) else {
                        state.last_error = Some("Native CPF event port disappeared".into());
                        return;
                    };
                    e.value
                } else {
                    eval_hyperplane_residual(&grid, &state, &remote_q, pred, tangent)
                };
                if !h.is_finite() {
                    state.last_error =
                        Some("CPF NativeGlobal hyperplane residual became non-finite".into());
                } else {
                    state.extra_mismatch = state.extra_mismatch.max(h.abs());
                }
            }
        }
        return;
    }

    if matches!(cpf.mode, CpfPortMode::FixedLoading) {
        cpf.handle = None;
        cpf.d_alpha = 0.0;
        return;
    }

    let handle = border.alloc_port(None);
    cpf.handle = Some(handle);

    let (u_col, border_dalpha_injections) = build_dalpha_column(&grid, &ports, &border, handle.0);
    let mut w_row = Vec::new();
    let mut c_row = Vec::new();

    let phi = if let Some(id) = &events.locate {
        let Some(e) = events.get(id) else {
            state.last_error = Some("Event port disappeared".into());
            return;
        };
        let n = grid.n_state();
        for &(j, v) in &e.row {
            if j < n {
                w_row.push((j, v))
            } else {
                c_row.push((j - n, v))
            }
        }
        c_row.push((handle.0, e.h_lambda));
        state.extra_mismatch = state.extra_mismatch.max(e.value.abs());
        e.value + e.correction
    } else {
        match &cpf.mode {
            CpfPortMode::FixedLoading => unreachable!(),
            CpfPortMode::Tangent { prev_tangent } => {
                if let Some(pt) = prev_tangent {
                    fill_hyperplane_row(
                        &grid, &border, &remote_q, pt, handle.0, &mut w_row, &mut c_row,
                    );
                } else {
                    // Base-point tangent: fix `t_alpha = 1.0`.
                    c_row.push((handle.0, 1.0));
                }
                // Tangent solves `J_aug * tau = [0; +1]`; `rhs_u = -phi` => `phi = -1.0`.
                -1.0
            }
            CpfPortMode::Corrector { pred, tangent } => {
                fill_hyperplane_row(
                    &grid, &border, &remote_q, tangent, handle.0, &mut w_row, &mut c_row,
                );
                eval_hyperplane_residual(&grid, &state, &remote_q, pred, tangent)
            }
        }
    };

    let mut phi = phi;
    if events.locate.is_none() {
        let arc = &events.tree.arc;
        for &(j, x) in &arc.row {
            if j < grid.n_state() {
                w_row.push((j, x))
            } else {
                c_row.push((j - grid.n_state(), x))
            }
        }
        if arc.loading != 0. {
            c_row.push((handle.0, arc.loading));
        }
        if matches!(cpf.mode, CpfPortMode::Corrector { .. }) {
            state.extra_mismatch = state.extra_mismatch.max((phi + arc.value).abs());
            phi += arc.value + arc.correction;
        }
    }
    let port = border.port_mut(handle);
    port.u_col = u_col;
    port.w_row = w_row;
    port.c_row = c_row;
    port.phi = phi;

    for (b_row, db_val) in border_dalpha_injections {
        border
            .port_mut(BorderHandle(b_row))
            .c_row
            .push((handle.0, db_val));
    }

    if matches!(cpf.mode, CpfPortMode::Tangent { .. }) {
        zero_non_cpf_residuals(&mut state, &mut border, handle.0);
    }
}

/// Shared mathematical helper computing `(dF_P / dalpha, dF_Q / dalpha)` at `bus_perm`,
/// optionally applying `PoiRvcStar` row-`P` elimination `dp -= kappa * dq`.
#[inline]
pub(crate) fn host_bus_dalpha_pq(
    grid: &HostGrid,
    ports: &PortStampTable,
    bus_perm: usize,
    apply_kappa: bool,
) -> (f64, f64) {
    let mut dp = -grid.s_dir_pu[bus_perm].re;
    let mut dq = -grid.s_dir_pu[bus_perm].im;
    let mut kappa = 0.0;
    if let Some(pe) = ports.get_by_host(bus_perm) {
        dp += pe.db[0];
        dq += pe.db[1];
        kappa = pe.kappa;
    }
    if apply_kappa && kappa != 0.0 {
        dp -= kappa * dq;
    }
    (dp, dq)
}

/// Build `u_col = dF_0 / dalpha = -s_dir_pu + PortStampTable.db` (adjusted by `kappa`) and
/// record loading derivatives into all active Schur border rows (`vm_border_of(npq..n_host)` + `port.b_u`).
pub(super) fn build_dalpha_column(
    grid: &HostGrid,
    ports: &PortStampTable,
    border: &BorderTable,
    cpf_port_idx: usize,
) -> (Vec<(usize, f64)>, Vec<(usize, f64)>) {
    let n_active = grid.n_active();
    let npq = grid.npq;

    let mut u_col = Vec::with_capacity(grid.n_state());
    for i in 0..n_active {
        let (dp, dq) = host_bus_dalpha_pq(grid, ports, i, true);
        if dp != 0.0 {
            u_col.push((i, dp));
        }
        if i < npq && dq != 0.0 {
            u_col.push((n_active + i, dq));
        }
    }

    let mut border_dalpha_injections = Vec::new();
    for pv_bus in npq..grid.n_host {
        if let Some(b_row) = border.vm_border_of(pv_bus) {
            let (_, dq) = host_bus_dalpha_pq(grid, ports, pv_bus, false);
            if dq != 0.0 {
                border_dalpha_injections.push((b_row, dq));
            }
        }
    }
    for b_row in 0..cpf_port_idx {
        let bu = border.ports()[b_row].b_u;
        if bu != 0.0 {
            border_dalpha_injections.push((b_row, bu));
        }
    }

    (u_col, border_dalpha_injections)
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
        let orig = grid.perm_to_orig[i];
        if orig < tangent.va.len() && tangent.va[orig] != 0.0 {
            w_row.push((i, tangent.va[orig]));
        }
    }
    for i in 0..npq {
        let orig = grid.perm_to_orig[i];
        if orig < tangent.vm.len() && tangent.vm[orig] != 0.0 {
            w_row.push((n_active + i, tangent.vm[orig]));
        }
    }
    for perm in npq..grid.n_host {
        if let Some(b_col) = border.vm_border_of(perm) {
            let orig = grid.perm_to_orig[perm];
            if orig < tangent.vm.len() && tangent.vm[orig] != 0.0 {
                c_row.push((b_col, tangent.vm[orig]));
            }
        }
    }
    for (spec, st) in remote_q.iter() {
        if let Some(h) = st.border_handle
            && let Some(&t_aux) = tangent.aux.get(spec.rvc_group_idx)
            && t_aux != 0.0
        {
            c_row.push((h.0, t_aux));
        }
    }
    c_row.push((cpf_port_idx, tangent.lambda));
}

pub(crate) fn eval_hyperplane_residual(
    grid: &HostGrid,
    state: &HostState,
    remote_q: &Query<(&RemoteRvcSpec, &RemoteRvcState)>,
    pred: &ContinuationCoords,
    tangent: &ContinuationCoords,
) -> f64 {
    let mut r = tangent.lambda * (state.loading_alpha - pred.lambda);
    for (perm, &orig) in grid.perm_to_orig.iter().enumerate() {
        if orig < tangent.va.len() && orig < pred.va.len() {
            r += tangent.va[orig] * (state.v_a[perm] - pred.va[orig]);
            r += tangent.vm[orig] * (state.v_m[perm] - pred.vm[orig]);
        }
    }
    for (spec, st) in remote_q.iter() {
        if let Some(&t_aux) = tangent.aux.get(spec.rvc_group_idx) {
            r += t_aux * (st.lambda - pred.aux[spec.rvc_group_idx]);
        }
    }
    r
}

fn zero_non_cpf_residuals(state: &mut HostState, border: &mut BorderTable, cpf_port_idx: usize) {
    state.f0.fill(0.0);
    for idx in 0..cpf_port_idx {
        border.port_mut(BorderHandle(idx)).phi = 0.0;
    }
}

fn cpf_extract_step_system(
    topo: Option<Res<ConstraintTopology>>,
    native: Option<Res<NativeGlobalWorkspace>>,
    mut state: ResMut<HostState>,
    mut cpf: ResMut<CpfBorderState>,
) {
    if state.last_error.is_some() {
        cpf.d_alpha = 0.0;
        state.d_alpha = 0.0;
        return;
    }
    if state.mode == SolveMode::Tangent {
        state.d_alpha = cpf.d_alpha;
        return;
    }
    let da = if state.mode == SolveMode::Newton && matches!(cpf.mode, CpfPortMode::Corrector { .. })
    {
        if topo.is_some()
            && let Some(ref nat) = native
        {
            nat.last_d_alpha
        } else {
            cpf.handle
                .and_then(|h| state.du.get(h.0).copied())
                .unwrap_or(0.0)
        }
    } else {
        0.0
    };
    cpf.d_alpha = da;
    state.d_alpha = da;
}

fn cpf_post_update_system(mut state: ResMut<HostState>, cpf: Res<CpfBorderState>) {
    if state.last_error.is_some() {
        return;
    }
    let active = state.mode == SolveMode::Tangent
        || (state.mode == SolveMode::Newton && matches!(cpf.mode, CpfPortMode::Corrector { .. }));
    if active && cpf.d_alpha != 0.0 {
        state.loading_alpha += state.damping * cpf.d_alpha;
    }
}

// ============================================================================
// 2. Read-Only Archetype Iteration Helpers (for `&self` CpfKernel Trait Methods)
// ============================================================================

fn for_each_pair<A: Component, B: Component>(world: &World, mut f: impl FnMut(&A, &B)) {
    let (Some(a_id), Some(b_id)) = (world.component_id::<A>(), world.component_id::<B>()) else {
        return;
    };
    for arch in world.archetypes().iter() {
        if arch.contains(a_id) && arch.contains(b_id) {
            for e in arch.entities() {
                if let (Some(a), Some(b)) = (world.get::<A>(e.id()), world.get::<B>(e.id())) {
                    f(a, b);
                }
            }
        }
    }
}

pub(super) fn for_each_comp<A: Component>(world: &World, mut f: impl FnMut(&A)) {
    let Some(a_id) = world.component_id::<A>() else {
        return;
    };
    for arch in world.archetypes().iter() {
        if arch.contains(a_id) {
            for e in arch.entities() {
                if let Some(a) = world.get::<A>(e.id()) {
                    f(a);
                }
            }
        }
    }
}

#[inline]
fn remote_mode_code(mode: RemoteMode) -> u8 {
    match mode {
        RemoteMode::Regulating => 0,
        RemoteMode::AtMin => 1,
        RemoteMode::AtMax => 2,
    }
}

/// Check whether a `MeshedPvSpec` represents a real PV/Slack Q-limit generator rather than a
/// synthetic `need_free_vm` PQ sensor bus (e.g. a `DistributedSlack` angle sensor without `PinVm`).
#[inline]
fn is_real_meshed_pv(world: &World, spec: &MeshedPvSpec) -> bool {
    let Some(buses) = world.get_resource::<HostBusEntities>() else {
        return true;
    };
    buses
        .by_orig(spec.local.orig_bus)
        .is_none_or(|ent| world.get::<PinVm>(ent).is_some())
}

/// Thin outer [`CpfKernel`] adapter wrapping any [`KronHost`] with [`CpfBorderPlugin`] installed.
///
/// Zero manual enumeration of concrete device or subdomain plugins:
/// - `save_checkpoint` / `rollback_checkpoint` dispatch exclusively through [`SolverSaveCheckpoint`]
///   and [`SolverRollback`];
/// - `apply_prediction` dispatches exclusively through [`SolverPost`] (`SolveMode::Tangent`).
pub struct KronCpfKernel<S: Solve + Default + Send + Sync + 'static = DefaultSolver> {
    host: KronHost<S>,
    total_rvc_groups: usize,
    pub(super) solve_opts: HostSolveOptions,
    accepted_mode_by_orig: Vec<LocalPvMode>,
    accepted_term_modes: Vec<(Entity, usize, LocalPvMode)>,
    pub(super) tangent_raw_scale: f64,
    saved_tangent_raw_scale: f64,
    spectra: SpectralDiagnostics,
    pub(super) predicted_step: f64,
    event_orientation: Option<ContinuationCoords>,
}

impl<S: Solve + Default + Send + Sync + 'static> KronCpfKernel<S> {
    pub fn new(host: KronHost<S>, total_rvc_groups: usize, solve_opts: HostSolveOptions) -> Self {
        let n_orig = host.grid().n_orig_buses;
        Self {
            host,
            total_rvc_groups,
            solve_opts,
            accepted_mode_by_orig: vec![LocalPvMode::Pv; n_orig],
            accepted_term_modes: Vec::new(),
            tangent_raw_scale: 0.0,
            saved_tangent_raw_scale: 0.0,
            spectra: SpectralDiagnostics::default(),
            predicted_step: 0.,
            event_orientation: None,
        }
    }

    /// Latest tangent diagnostics, including the physical augmented system.
    pub fn spectral_diagnostics(&self) -> SpectralDiagnostics {
        self.spectra
    }

    pub fn host(&self) -> &KronHost<S> {
        &self.host
    }

    pub fn host_mut(&mut self) -> &mut KronHost<S> {
        &mut self.host
    }

    fn clear_transient_flags(&mut self) {
        if self.host.world().contains_resource::<super::EventTable>() {
            super::nonsmooth_cpf::recursive::end(&mut self.host);
        }
        if let Some(mut cpf) = self.host.world_mut().get_resource_mut::<CpfBorderState>() {
            cpf.mode = CpfPortMode::FixedLoading;
            cpf.handle = None;
            cpf.d_alpha = 0.0;
        }
        if let Some(mut cfg) = self
            .host
            .world_mut()
            .get_resource_mut::<QlimControlConfig>()
        {
            cfg.purpose = EvaluationPurpose::BaseSolve;
        }
        let mut st = self.host.world_mut().resource_mut::<HostState>();
        st.mode = SolveMode::Newton;
        st.d_alpha = 0.0;
    }

    /// Unwrap the underlying [`KronHost`] at its final continuation operating point.
    pub fn into_host(mut self) -> KronHost<S> {
        self.clear_transient_flags();
        self.host
    }

    /// Unwrap the underlying [`KronHost`] and reset `loading_alpha = 1.0` across the host and
    /// any attached subdomains via [`HostCommand::SetLoading`].
    pub fn into_host_at_unit_loading(mut self) -> KronHost<S> {
        self.clear_transient_flags();
        self.host.push_command(HostCommand::SetLoading(1.0));
        self.host.flush_commands();
        self.host
    }

    pub(super) fn set_purpose(&mut self, purpose: EvaluationPurpose) {
        super::nonsmooth_cpf::recursive::purpose(&mut self.host, purpose);
    }

    fn current_mode_by_orig(&mut self) -> Vec<LocalPvMode> {
        let mut modes = vec![LocalPvMode::Pv; self.host.grid().n_orig_buses];
        let w = self.host.world();
        for_each_pair::<MeshedPvSpec, MeshedPvState>(w, |spec, st| {
            if is_real_meshed_pv(w, spec) && spec.local.orig_bus < modes.len() {
                modes[spec.local.orig_bus] = st.mode;
            }
        });
        for_each_pair::<TerminalUnitSpec, TerminalUnitState>(w, |spec, st| {
            if spec.orig_g < modes.len() {
                modes[spec.orig_g] = st.mode;
            }
        });
        for_each_pair::<HostOrigBus, DynamicAugmentedBus>(w, |orig, db| {
            if let Some(m) = db.q_mode
                && orig.0 < modes.len()
            {
                modes[orig.0] = m;
            }
        });
        modes
    }

    fn current_term_modes(&self) -> Vec<(Entity, usize, LocalPvMode)> {
        let n_orig = self.host.grid().n_orig_buses;
        let w = self.host.world();
        let mut out = Vec::new();
        for arch in w.archetypes().iter() {
            for e in arch.entities() {
                let ent = e.id();
                if let (Some(spec), Some(st)) = (
                    w.get::<TerminalUnitSpec>(ent),
                    w.get::<TerminalUnitState>(ent),
                ) {
                    let rep_bus = if spec.orig_g < n_orig {
                        spec.orig_g
                    } else {
                        spec.orig_s
                    };
                    out.push((ent, rep_bus, st.mode));
                }
            }
        }
        out.sort_by_key(|&(ent, _, _)| ent);
        out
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
        self.host
            .push_command(HostCommand::SetSolveMode(SolveMode::Newton));
        let mut opts = self.solve_opts;
        opts.tol = tol;
        opts.max_iter = max_iter;
        opts.reset_voltages_before_solve = true;

        self.set_purpose(EvaluationPurpose::BaseSolve);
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
        self.accepted_mode_by_orig = self.current_mode_by_orig();
        self.accepted_term_modes = self.current_term_modes();
        Ok(rep.iterations)
    }

    fn save_checkpoint(&mut self) {
        self.saved_tangent_raw_scale = self.tangent_raw_scale;
        self.host.save_checkpoint();
    }

    fn rollback_checkpoint(&mut self) {
        self.tangent_raw_scale = self.saved_tangent_raw_scale;
        self.event_orientation = None;
        self.host.rollback_checkpoint();
    }

    fn commit_accepted_point(&mut self) {
        self.accepted_mode_by_orig = self.current_mode_by_orig();
        self.accepted_term_modes = self.current_term_modes();
    }

    fn coords(&self) -> ContinuationCoords {
        let grid = self.host.grid();
        let n_orig = grid.n_orig_buses;
        let state = self.host.state();
        let mut va = vec![0.0; n_orig];
        let mut vm = vec![0.0; n_orig];
        for (perm, &orig) in grid.perm_to_orig.iter().enumerate() {
            if orig < n_orig {
                va[orig] = state.v_a[perm];
                vm[orig] = state.v_m[perm];
            }
        }
        let mut aux = vec![0.0; self.total_rvc_groups];
        if self.total_rvc_groups > 0 {
            for_each_pair::<RemoteRvcSpec, RemoteRvcState>(self.host.world(), |spec, st| {
                if let Some(slot) = aux.get_mut(spec.rvc_group_idx) {
                    *slot = st.lambda;
                }
            });
        }
        let mut z = ContinuationCoords {
            va,
            vm,
            aux,
            lambda: state.loading_alpha,
        };
        super::nonsmooth_cpf::recursive::extend_coords(&self.host, &mut z);
        z
    }

    fn apply_prediction(&mut self, _tangent: &ContinuationCoords, step: f64) -> ContinuationCoords {
        self.predicted_step = step;
        {
            let mut st = self.host.world_mut().resource_mut::<HostState>();
            st.mode = SolveMode::Tangent;
            st.damping = step * self.tangent_raw_scale;
            st.last_error = None;
        }
        self.host.run_post();
        {
            let mut st = self.host.world_mut().resource_mut::<HostState>();
            st.mode = SolveMode::Newton;
            st.damping = 1.0;
        }
        self.coords()
    }

    fn compute_tangent(
        &mut self,
        prev_tangent: Option<&ContinuationCoords>,
        track_spectral: bool,
        factorizations: &mut usize,
        resolves: &mut usize,
    ) -> Result<TangentOutput, String> {
        self.host.ensure_compiled()?;
        let orientation = self.event_orientation.take();
        let prev_tangent = orientation.as_ref().or(prev_tangent);
        if !self.host.world().contains_resource::<ConstraintTopology>() {
            if !self.host.world().resource::<super::EventTable>().active {
                super::nonsmooth_cpf::recursive::begin(&mut self.host);
            }
        }
        // 1. Solve `J_aug * tau = [0; 1]` through `SolverPre -> SolverUpdate` with frozen active set.
        self.host.world_mut().resource_mut::<CpfBorderState>().mode = CpfPortMode::Tangent {
            prev_tangent: prev_tangent.cloned(),
        };
        *self.host.world_mut().resource_mut::<HostSolveOptions>() = self.solve_opts;
        self.host
            .world_mut()
            .resource_mut::<MatrixWorkspace<S>>()
            .reset_run_stats();
        self.set_purpose(EvaluationPurpose::FrozenTangent);

        self.host.prepare_iteration(1);
        self.host.world_mut().resource_mut::<HostState>().mode = SolveMode::Newton;
        self.host.run_pre();
        if let Some(pre_err) = self.host.state().last_error.clone() {
            self.set_purpose(EvaluationPurpose::BaseSolve);
            self.host.world_mut().resource_mut::<CpfBorderState>().mode = CpfPortMode::FixedLoading;
            return Err(pre_err);
        }
        let upd_res = self.host.run_update();
        self.set_purpose(EvaluationPurpose::BaseSolve);
        self.host.world_mut().resource_mut::<CpfBorderState>().mode = CpfPortMode::FixedLoading;
        upd_res?;

        {
            let ws = self.host.world().resource::<MatrixWorkspace<S>>();
            *factorizations += ws.factorizations;
            *resolves += ws.resolves;
        }

        // 2. Read raw tangent vector from `(dx_0, du)` (Schur) or `(dx_0, dx_dyn, dz, last_d_alpha)` (NativeGlobal).
        let is_native = is_world_native_global(self.host.world());
        let cpf_handle = if is_native {
            None
        } else {
            Some(
                self.host
                    .world()
                    .resource::<CpfBorderState>()
                    .handle
                    .ok_or("CPF tangent port was not allocated")?,
            )
        };
        let mut tangent = self.read_tangent_coords(cpf_handle);
        let raw_d_alpha = tangent.lambda;
        self.host
            .world_mut()
            .resource_mut::<CpfBorderState>()
            .d_alpha = raw_d_alpha;
        self.host.world_mut().resource_mut::<HostState>().d_alpha = raw_d_alpha;

        super::nonsmooth_cpf::recursive::extend_tangent(&mut self.host, &mut tangent);
        // 3. Unit-normalize and align orientation with previous tangent (or `+lambda` at base).
        let norm = tangent.norm();
        if !norm.is_finite() || norm < 1e-14 {
            return Err("CPF tangent norm vanished".into());
        }
        let mut raw_scale = 1.0 / norm;
        tangent.scale(raw_scale);
        let flip = match prev_tangent {
            Some(prev) => tangent.dot(prev) < 0.0,
            None => tangent.lambda < 0.0,
        };
        if flip {
            tangent.scale(-1.0);
            raw_scale = -raw_scale;
        }
        let renorm = tangent.norm();
        if (renorm - 1.0).abs() > 1e-12 {
            tangent.scale(1.0 / renorm);
            raw_scale /= renorm;
        }
        self.tangent_raw_scale = raw_scale;

        self.spectra = if track_spectral {
            let world = self.host.world();
            let grid = self.host.grid();
            let n = grid.n_state();
            let k = cpf_handle.map_or_else(|| grid.global_mat_dim() - n, |h| h.0);
            diagnostics(
                world.resource::<MatrixWorkspace<S>>(),
                n,
                k,
                (!is_native).then(|| world.resource::<BorderTable>()),
            )
        } else {
            SpectralDiagnostics::default()
        };
        let SpectralDiagnostics {
            sigma_min_j0,
            sigma_min_s,
            ..
        } = self.spectra;

        Ok(TangentOutput {
            tangent,
            sigma_min_j0,
            sigma_min_s,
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
        let checkpoint = &self.host.world().resource::<super::EventCheckpoint>().0;
        if !checkpoint.events.is_empty() {
            let start = checkpoint.clone();
            let mut stats = crate::cpf::CpfStats::default();
            let opts = crate::cpf::CpfOptions {
                tol: tol.min(super::nonsmooth_cpf::CERTIFICATION_TOL),
                max_corr_iter: max_iter,
                ..Default::default()
            };
            let trial = self.advance(
                &start,
                false,
                pred,
                tangent,
                self.predicted_step,
                &opts,
                &mut stats,
            );
            *factorizations += stats.factorizations;
            *resolves += stats.resolves;
            if let Ok(super::nonsmooth_cpf::Trial::Accepted {
                iters,
                orient,
                reversed: false,
                event,
                ..
            }) = trial
            {
                self.event_orientation = Some(orient);
                let newly_clamped_orig_buses = event
                    .map(|(r, _)| {
                        r.constraints
                            .iter()
                            .filter(|e| !e.release)
                            .map(|e| e.bus)
                            .collect()
                    })
                    .unwrap_or_default();
                return Ok(CorrectorOutcome {
                    iterations: iters,
                    newly_clamped_orig_buses,
                });
            }
            return Err(());
        }
        self.host.world_mut().resource_mut::<CpfBorderState>().mode = CpfPortMode::Corrector {
            pred: pred.clone(),
            tangent: tangent.clone(),
        };
        if let Some(mut cfg) = self
            .host
            .world_mut()
            .get_resource_mut::<QlimControlConfig>()
        {
            cfg.qlim_active = true;
        }
        let mut opts = self.solve_opts;
        opts.tol = tol;
        opts.max_iter = max_iter;
        opts.reset_voltages_before_solve = false;
        opts.init_with_dc = false;

        self.set_purpose(EvaluationPurpose::FreeCorrector);
        let rep = self.host.solve(&opts);
        self.set_purpose(EvaluationPurpose::BaseSolve);
        *factorizations += rep.factorizations;
        *resolves += rep.resolves;
        self.host.world_mut().resource_mut::<CpfBorderState>().mode = CpfPortMode::FixedLoading;

        if !rep.converged {
            return Err(());
        }

        let cur_modes = self.current_mode_by_orig();
        let mut newly_clamped_orig_buses: Vec<usize> = self
            .accepted_mode_by_orig
            .iter()
            .zip(cur_modes.iter())
            .enumerate()
            .filter_map(|(orig, (&prev, &cur))| {
                (prev == LocalPvMode::Pv && cur != LocalPvMode::Pv).then_some(orig)
            })
            .collect();
        let cur_terms = self.current_term_modes();
        for &(ent, rep_bus, cur_m) in &cur_terms {
            if cur_m != LocalPvMode::Pv
                && let Ok(idx) = self
                    .accepted_term_modes
                    .binary_search_by_key(&ent, |&(e, _, _)| e)
                && self.accepted_term_modes[idx].2 == LocalPvMode::Pv
                && !newly_clamped_orig_buses.contains(&rep_bus)
            {
                newly_clamped_orig_buses.push(rep_bus);
            }
        }

        Ok(CorrectorOutcome {
            iterations: rep.iterations,
            newly_clamped_orig_buses,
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

        let mut tally_pv = |mode: LocalPvMode| match mode {
            LocalPvMode::QMax => clamped_qmax += 1,
            LocalPvMode::QMin => clamped_qmin += 1,
            LocalPvMode::Pv => {}
        };

        for_each_pair::<TerminalUnitSpec, TerminalUnitState>(w, |spec, st| {
            if spec.orig_g < voltage.len() {
                voltage[spec.orig_g] = st.v_g;
            }
            tally_pv(st.mode);
        });
        for_each_pair::<MeshedPvSpec, MeshedPvState>(w, |spec, st| {
            if is_real_meshed_pv(w, spec) {
                tally_pv(st.mode);
            }
        });
        for_each_comp::<DynamicAugmentedBus>(w, |db| {
            if let Some(m) = db.q_mode {
                tally_pv(m);
            }
        });

        for_each_pair::<PoiRvcStarSpec, PoiRvcStarState>(w, |spec, st| {
            for (us, ust) in spec.units.iter().zip(st.units.iter()) {
                if us.orig_g < voltage.len() {
                    voltage[us.orig_g] = ust.v_g;
                }
            }
            if spec.rvc_group_idx < self.total_rvc_groups {
                rvc_v_actual[spec.rvc_group_idx] = state.v_m[spec.host_perm_s];
                rvc_status_code[spec.rvc_group_idx] = remote_mode_code(st.rvc_mode);
            }
        });

        for_each_pair::<RemoteRvcSpec, RemoteRvcState>(w, |spec, st| {
            if spec.rvc_group_idx < self.total_rvc_groups {
                rvc_v_actual[spec.rvc_group_idx] = state.v_m[spec.group.target_perm_bus];
                rvc_status_code[spec.rvc_group_idx] = if st.conflicting {
                    3
                } else {
                    remote_mode_code(st.mode)
                };
            }
        });

        super::nonsmooth_cpf::recursive::extend_voltages(&self.host, &mut voltage);
        let k_cpf = usize::from(w.resource::<CpfBorderState>().handle.is_some());
        CpfPointRecord {
            lambda: state.loading_alpha,
            voltage,
            corrector_iterations: corr_iters,
            clamped_qmax,
            clamped_qmin,
            active_border_k: w.resource::<BorderTable>().len().saturating_sub(k_cpf),
            t_lambda,
            sigma_min_j0,
            sigma_min_s,
            rvc_v_actual,
            rvc_status_code,
        }
    }
}

impl<S: Solve + Default + Send + Sync + 'static> KronCpfKernel<S> {
    pub(super) fn read_tangent_coords(
        &self,
        cpf_handle: Option<BorderHandle>,
    ) -> ContinuationCoords {
        let grid = self.host.grid();
        let state = self.host.state();
        let w = self.host.world();
        let border = w.resource::<BorderTable>();
        let is_native = is_world_native_global(w);
        let n_orig = grid.n_orig_buses;
        let n_active = grid.n_active();
        let npq = grid.npq;

        let mut va = vec![0.0; n_orig];
        let mut vm = vec![0.0; n_orig];
        for i in 0..n_active {
            let orig = grid.perm_to_orig[i];
            if orig < n_orig {
                va[orig] = state.dx_0[i];
                if i < npq {
                    vm[orig] = state.dx_0[n_active + i];
                } else if !is_native && let Some(b_idx) = border.vm_border_of(i) {
                    vm[orig] = state.du[b_idx];
                }
            }
        }
        if is_native {
            let n_static = grid.n_static_buses();
            for d in 0..grid.n_dyn {
                let orig = grid.perm_to_orig[n_static + d];
                if orig < n_orig {
                    va[orig] = state.dx_dyn[2 * d];
                    vm[orig] = state.dx_dyn[2 * d + 1];
                }
            }
        } else {
            for perm in n_active..grid.n_host {
                if let Some(b_idx) = border.vm_border_of(perm) {
                    let orig = grid.perm_to_orig[perm];
                    if orig < n_orig {
                        vm[orig] = state.du[b_idx];
                    }
                }
            }
        }

        let mut aux = vec![0.0; self.total_rvc_groups];
        if self.total_rvc_groups > 0 {
            for_each_pair::<RemoteRvcSpec, RemoteRvcState>(w, |spec, st| {
                if let Some(h) = st.border_handle
                    && let (Some(slot), Some(&val)) =
                        (aux.get_mut(spec.rvc_group_idx), state.du.get(h.0))
                {
                    *slot = val;
                }
            });
        }

        let lambda = if is_native {
            w.resource::<NativeGlobalWorkspace>().last_d_alpha
        } else {
            state.du[cpf_handle.expect("Schur CPF port handle").0]
        };

        ContinuationCoords {
            va,
            vm,
            aux,
            lambda,
        }
    }
}
