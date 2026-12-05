//! Outer `crate::cpf` integration (`KronCpfKernel` + `CpfBorderPlugin`).
//!
//! Zero duplication of continuation predictor/corrector/nose-tracing logic:
//! `crate::cpf::driver::run_continuation_driver` stays strictly the outer nose-tracing
//! framework, while `CpfBorderPlugin` appends one `(k + 1)`-th loading/hyperplane port
//! onto [`BorderTable`] inside [`KronHost`].
//!
//! Both tangent evaluation and perpendicular-hyperplane correction execute through the
//! exact same `SolverPre -> SolverUpdate -> SolverPost` pure-matrix pipeline — uniformly
//! supporting unconstrained (`k = 0`), local Q-limits, POI-RVC stars, remote RVC, and
//! recursive `VirtualPowerPlantMesh` subdomains.

use bevy_app::{App, Plugin};
use bevy_ecs::prelude::*;
use nalgebra::{DMatrix, DVector};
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
    kernel::{MatrixWorkspace, assemble_host_jacobian_pure},
    plugins::{
        MeshedPvSpec, MeshedPvState, PoiRvcStarSpec, PoiRvcStarState, QlimControlConfig,
        RemoteRvcSpec, RemoteRvcState, TerminalUnitSpec, TerminalUnitState,
    },
};

const LIB_FALLBACK_Q_MARGIN_PU: f64 = 0.08;
const MIN_PREDICTED_VM_PU: f64 = 0.15;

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

fn cpf_emit_border_system(
    grid: Res<HostGrid>,
    ports: Res<PortStampTable>,
    mut border: ResMut<BorderTable>,
    mut state: ResMut<HostState>,
    mut cpf: ResMut<CpfBorderState>,
    remote_q: Query<(&RemoteRvcSpec, &RemoteRvcState)>,
) {
    if matches!(cpf.mode, CpfPortMode::FixedLoading) {
        cpf.handle = None;
        cpf.d_alpha = 0.0;
        return;
    }

    let handle = border.alloc_port(None);
    cpf.handle = Some(handle);

    let (u_col, pv_dalpha_injections) = build_dalpha_column(&grid, &ports, &border);
    let mut w_row = Vec::new();
    let mut c_row = Vec::new();

    let phi = match &cpf.mode {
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
    };

    let port = border.port_mut(handle);
    port.u_col = u_col;
    port.w_row = w_row;
    port.c_row = c_row;
    port.phi = phi;

    for (b_row, dq) in pv_dalpha_injections {
        border
            .port_mut(BorderHandle(b_row))
            .c_row
            .push((handle.0, dq));
    }

    if matches!(cpf.mode, CpfPortMode::Tangent { .. }) {
        zero_non_cpf_residuals(&mut state, &mut border, handle.0);
    }
}

/// Build `u_col = dF_0 / dalpha = -s_dir_pu + PortStampTable.db` (adjusted by `kappa`) and
/// record reactive loading injections into any active saturated host-PV border rows.
fn build_dalpha_column(
    grid: &HostGrid,
    ports: &PortStampTable,
    border: &BorderTable,
) -> (Vec<(usize, f64)>, Vec<(usize, f64)>) {
    let n_active = grid.n_active();
    let npq = grid.npq;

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

    let mut pv_dalpha_injections = Vec::new();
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

    (u_col, pv_dalpha_injections)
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
        if tangent.va[i] != 0.0 {
            w_row.push((i, tangent.va[i]));
        }
    }
    for i in 0..npq {
        if tangent.vm[i] != 0.0 {
            w_row.push((n_active + i, tangent.vm[i]));
        }
    }
    for i in npq..n_active {
        if let Some(b_col) = border.vm_border_of(i) {
            if tangent.vm[i] != 0.0 {
                c_row.push((b_col, tangent.vm[i]));
            }
        }
    }
    for (spec, st) in remote_q.iter() {
        if let Some(h) = st.border_handle {
            if let Some(&t_aux) = tangent.aux.get(spec.rvc_group_idx) {
                if t_aux != 0.0 {
                    c_row.push((h.0, t_aux));
                }
            }
        }
    }
    c_row.push((cpf_port_idx, tangent.lambda));
}

fn eval_hyperplane_residual(
    grid: &HostGrid,
    state: &HostState,
    remote_q: &Query<(&RemoteRvcSpec, &RemoteRvcState)>,
    pred: &ContinuationCoords,
    tangent: &ContinuationCoords,
) -> f64 {
    let mut r = tangent.lambda * (state.loading_alpha - pred.lambda);
    for i in 0..grid.n_active() {
        r += tangent.va[i] * (state.v_a[i] - pred.va[i]);
        r += tangent.vm[i] * (state.v_m[i] - pred.vm[i]);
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

fn cpf_extract_step_system(mut state: ResMut<HostState>, mut cpf: ResMut<CpfBorderState>) {
    let valid_corrector = state.mode == SolveMode::Newton
        && state.last_error.is_none()
        && matches!(cpf.mode, CpfPortMode::Corrector { .. });

    let da = if valid_corrector {
        cpf.handle
            .and_then(|h| state.du.get(h.0).copied())
            .unwrap_or(0.0)
    } else {
        0.0
    };
    cpf.d_alpha = da;
    state.d_alpha = da;
}

fn cpf_post_update_system(mut state: ResMut<HostState>, cpf: Res<CpfBorderState>) {
    if state.mode == SolveMode::Newton
        && state.last_error.is_none()
        && matches!(cpf.mode, CpfPortMode::Corrector { .. })
        && cpf.d_alpha != 0.0
    {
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

fn for_each_comp<A: Component>(world: &World, mut f: impl FnMut(&A)) {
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

// ============================================================================
// 3. Snapshot Checkpoint & LIB Trigger Types
// ============================================================================

struct KronCpfCheckpoint {
    v_host: Vec<Complex64>,
    loading_alpha: f64,
    qlim_active: bool,
    term_states: Vec<TerminalUnitState>,
    poi_states: Vec<PoiRvcStarState>,
    meshed_states: Vec<MeshedPvState>,
    remote_states: Vec<RemoteRvcState>,
}

#[derive(Clone, Copy)]
struct LibTrigger {
    orig_bus: usize,
    is_terminal: bool,
    host_perm: usize,
    mode: LocalPvMode,
}

fn restore_world_state(w: &mut World, ckpt: &KronCpfCheckpoint) {
    {
        let mut st = w.resource_mut::<HostState>();
        st.v.copy_from_slice(&ckpt.v_host);
        st.sync_polar_from_v();
        st.loading_alpha = ckpt.loading_alpha;
    }
    if let Some(mut cfg) = w.get_resource_mut::<QlimControlConfig>() {
        cfg.qlim_active = ckpt.qlim_active;
    }
    for (mut dst, src) in w
        .query::<&mut TerminalUnitState>()
        .iter_mut(w)
        .zip(&ckpt.term_states)
    {
        *dst = *src;
    }
    for (mut dst, src) in w
        .query::<&mut PoiRvcStarState>()
        .iter_mut(w)
        .zip(&ckpt.poi_states)
    {
        *dst = src.clone();
    }
    for (mut dst, src) in w
        .query::<&mut MeshedPvState>()
        .iter_mut(w)
        .zip(&ckpt.meshed_states)
    {
        *dst = *src;
    }
    for (mut dst, src) in w
        .query::<&mut RemoteRvcState>()
        .iter_mut(w)
        .zip(&ckpt.remote_states)
    {
        *dst = src.clone();
    }
}

// ============================================================================
// 4. KronCpfKernel: Thin Outer `CpfKernel` Adapter
// ============================================================================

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

    pub fn into_host(self) -> KronHost<S> {
        self.host
    }

    fn set_freeze_active_set(&mut self, freeze: bool) {
        if let Some(mut cfg) = self
            .host
            .world_mut()
            .get_resource_mut::<QlimControlConfig>()
        {
            cfg.freeze_active_set = freeze;
        }
    }

    fn current_mode_by_orig(&mut self) -> Vec<LocalPvMode> {
        let mut modes = vec![LocalPvMode::Pv; self.host.grid().n_orig_buses];
        let w = self.host.world();
        for_each_pair::<MeshedPvSpec, MeshedPvState>(w, |spec, st| {
            modes[spec.local.orig_bus] = st.mode;
        });
        for_each_pair::<TerminalUnitSpec, TerminalUnitState>(w, |spec, st| {
            modes[spec.orig_g] = st.mode;
        });
        modes
    }

    fn snapshot_state(&mut self) -> KronCpfCheckpoint {
        let w = self.host.world_mut();
        let st = w.resource::<HostState>();
        let v_host = st.v.clone();
        let loading_alpha = st.loading_alpha;
        let qlim_active = w
            .get_resource::<QlimControlConfig>()
            .map_or(false, |c| c.qlim_active);
        let term_states = w.query::<&TerminalUnitState>().iter(w).copied().collect();
        let poi_states = w.query::<&PoiRvcStarState>().iter(w).cloned().collect();
        let meshed_states = w.query::<&MeshedPvState>().iter(w).copied().collect();
        let remote_states = w.query::<&RemoteRvcState>().iter(w).cloned().collect();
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

    /// Evaluate fixed-loading residuals at the current state (optionally freezing active sets).
    fn eval_fixed_loading_residuals(&mut self, freeze_active_set: bool) {
        self.host.prepare_iteration(0);
        self.host.world_mut().resource_mut::<CpfBorderState>().mode = CpfPortMode::FixedLoading;
        self.set_freeze_active_set(freeze_active_set);
        self.host.run_pre();
        let _ = self.host.assemble_residual();
        if freeze_active_set {
            self.set_freeze_active_set(false);
        }
    }

    /// Probe slightly along `pre_tangent` and collect every PV unit that crosses its Q-limit.
    fn probe_crossed_q_limits(
        &mut self,
        pre_tangent: &ContinuationCoords,
        probe_step: f64,
        gamma_scale: f64,
        allow_release: bool,
    ) -> Vec<LibTrigger> {
        let _ = self.apply_prediction(pre_tangent, probe_step);
        self.eval_fixed_loading_residuals(true);

        let mut triggers = Vec::new();
        let w = self.host.world();
        let state = w.resource::<HostState>();

        for_each_pair::<MeshedPvSpec, MeshedPvState>(w, |spec, st| {
            if st.mode != LocalPvMode::Pv {
                return;
            }
            let p = spec.local.perm_bus;
            let q_gen = state.s_calc_total[p].im - state.loading_alpha * spec.local.q_fixed_pu;
            let cand = classify_local_pv(
                q_gen,
                state.v_m[p],
                &spec.local,
                gamma_scale * spec.local.b_scale,
                LocalPvMode::Pv,
                allow_release,
            );
            if cand != LocalPvMode::Pv {
                triggers.push(LibTrigger {
                    orig_bus: spec.local.orig_bus,
                    is_terminal: false,
                    host_perm: p,
                    mode: cand,
                });
            }
        });

        for_each_pair::<TerminalUnitSpec, TerminalUnitState>(w, |spec, st| {
            if st.mode != LocalPvMode::Pv {
                return;
            }
            let mode = if st.q_gen_pu > spec.q_max_pu {
                LocalPvMode::QMax
            } else if st.q_gen_pu < spec.q_min_pu {
                LocalPvMode::QMin
            } else {
                LocalPvMode::Pv
            };
            if mode != LocalPvMode::Pv {
                triggers.push(LibTrigger {
                    orig_bus: spec.orig_g,
                    is_terminal: true,
                    host_perm: spec.host_perm_s,
                    mode,
                });
            }
        });

        triggers
    }

    /// Fallback when a tiny tangent probe hasn't crossed yet: find the tightest PV unit within
    /// `LIB_FALLBACK_Q_MARGIN_PU` of its reactive limit at the exact corner state.
    fn find_tightest_q_margin(&mut self) -> Option<LibTrigger> {
        self.eval_fixed_loading_residuals(true);

        let w = self.host.world();
        let state = w.resource::<HostState>();
        let mut best: Option<(f64, LibTrigger)> = None;

        let mut consider = |margin: f64, trig: LibTrigger| {
            if margin.is_finite()
                && margin < LIB_FALLBACK_Q_MARGIN_PU
                && best.is_none_or(|(b, _)| margin < b)
            {
                best = Some((margin, trig));
            }
        };

        for_each_pair::<MeshedPvSpec, MeshedPvState>(w, |spec, st| {
            if st.mode != LocalPvMode::Pv {
                return;
            }
            let p = spec.local.perm_bus;
            let q_gen = state.s_calc_total[p].im - state.loading_alpha * spec.local.q_fixed_pu;
            consider(
                spec.local.q_max_pu - q_gen,
                LibTrigger {
                    orig_bus: spec.local.orig_bus,
                    is_terminal: false,
                    host_perm: p,
                    mode: LocalPvMode::QMax,
                },
            );
            consider(
                q_gen - spec.local.q_min_pu,
                LibTrigger {
                    orig_bus: spec.local.orig_bus,
                    is_terminal: false,
                    host_perm: p,
                    mode: LocalPvMode::QMin,
                },
            );
        });

        for_each_pair::<TerminalUnitSpec, TerminalUnitState>(w, |spec, st| {
            if st.mode != LocalPvMode::Pv {
                return;
            }
            consider(
                spec.q_max_pu - st.q_gen_pu,
                LibTrigger {
                    orig_bus: spec.orig_g,
                    is_terminal: true,
                    host_perm: spec.host_perm_s,
                    mode: LocalPvMode::QMax,
                },
            );
            consider(
                st.q_gen_pu - spec.q_min_pu,
                LibTrigger {
                    orig_bus: spec.orig_g,
                    is_terminal: true,
                    host_perm: spec.host_perm_s,
                    mode: LocalPvMode::QMin,
                },
            );
        });

        best.map(|(_, trig)| trig)
    }

    fn apply_lib_triggers(&mut self, triggers: &[LibTrigger]) {
        let w = self.host.world_mut();
        for &trig in triggers {
            if trig.is_terminal {
                for (spec, mut st) in w
                    .query::<(&TerminalUnitSpec, &mut TerminalUnitState)>()
                    .iter_mut(w)
                {
                    if spec.orig_g == trig.orig_bus {
                        st.mode = trig.mode;
                    }
                }
            } else {
                for (spec, mut st) in w.query::<(&MeshedPvSpec, &mut MeshedPvState)>().iter_mut(w) {
                    if spec.local.orig_bus == trig.orig_bus {
                        st.mode = trig.mode;
                    }
                }
            }
        }
    }

    /// Orient post-limit tangent into the KKT-feasible half-space (`QMax => d|V| < 0`,
    /// `QMin => d|V| > 0`).
    fn orient_post_tangent_kkt(&self, triggers: &[LibTrigger], tangent: &mut ContinuationCoords) {
        let w = self.host.world();
        let mut score = 0.0;

        for &trig in triggers {
            let tv = if !trig.is_terminal {
                tangent.vm[trig.host_perm]
            } else {
                let mut t_vm_g = 0.0;
                for_each_pair::<TerminalUnitSpec, TerminalUnitState>(w, |spec, st| {
                    if spec.orig_g == trig.orig_bus {
                        let t_va_s = tangent.va[trig.host_perm];
                        let t_vm_s = tangent.vm[trig.host_perm];
                        t_vm_g = -(st.l_gs[1][0] * t_va_s + st.l_gs[1][1] * t_vm_s)
                            + st.inv_da[1] * tangent.lambda;
                    }
                });
                t_vm_g
            };
            match trig.mode {
                LocalPvMode::QMax => score -= tv,
                LocalPvMode::QMin => score += tv,
                LocalPvMode::Pv => {}
            }
        }
        if score < 0.0 {
            tangent.scale(-1.0);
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
        self.host
            .push_command(HostCommand::SetSolveMode(SolveMode::Newton));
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
        if let Some(ckpt) = self.checkpoint.as_ref() {
            restore_world_state(self.host.world_mut(), ckpt);
        }
    }

    fn commit_accepted_point(&mut self) {
        self.accepted_mode_by_orig = self.current_mode_by_orig();
    }

    fn coords(&self) -> ContinuationCoords {
        let n_active = self.host.grid().n_active();
        let state = self.host.state();
        let va = state.v_a[..n_active].to_vec();
        let vm = state.v_m[..n_active].to_vec();
        let mut aux = vec![0.0; self.total_rvc_groups];
        if self.total_rvc_groups > 0 {
            for_each_pair::<RemoteRvcSpec, RemoteRvcState>(self.host.world(), |spec, st| {
                if let Some(slot) = aux.get_mut(spec.rvc_group_idx) {
                    *slot = st.lambda;
                }
            });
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
        let w = self.host.world_mut();

        // 1. Advance host angles, PQ magnitudes, saturated PV/POI magnitudes, and loading alpha.
        w.resource_scope(|w, mut state: Mut<HostState>| {
            for i in 0..n_active {
                let va = state.v_a[i] + step * tangent.va[i];
                let vm = if i < npq {
                    (state.v_m[i] + step * tangent.vm[i]).max(MIN_PREDICTED_VM_PU)
                } else {
                    state.v_m[i]
                };
                state.set_bus_polar(i, vm, va);
            }
            for (spec, st) in w.query::<(&MeshedPvSpec, &MeshedPvState)>().iter(w) {
                let perm = spec.local.perm_bus;
                let va = state.v_a[perm];
                let vm = if st.mode != LocalPvMode::Pv {
                    (state.v_m[perm] + step * tangent.vm[perm]).max(MIN_PREDICTED_VM_PU)
                } else {
                    spec.local.v_set_pu
                };
                state.set_bus_polar(perm, vm, va);
            }
            for (spec, st) in w.query::<(&PoiRvcStarSpec, &PoiRvcStarState)>().iter(w) {
                let perm = spec.host_perm_s;
                let va = state.v_a[perm];
                let vm = if st.rvc_mode != RemoteMode::Regulating {
                    (state.v_m[perm] + step * tangent.vm[perm]).max(MIN_PREDICTED_VM_PU)
                } else {
                    spec.v_set_pu
                };
                state.set_bus_polar(perm, vm, va);
            }
            state.loading_alpha += step * tangent.lambda;
        });

        // 2. Advance condensed TerminalUnit states along the exact local manifold tangent:
        //    `d_g = -L_gs * (step * t_s) + inv_da * (step * t_alpha)`.
        for (spec, mut st) in w
            .query::<(&TerminalUnitSpec, &mut TerminalUnitState)>()
            .iter_mut(w)
        {
            let s = spec.host_perm_s;
            let dva_s = step * tangent.va[s];
            let dvm_s = step * tangent.vm[s];
            let da = step * tangent.lambda;
            st.v_a += -(st.l_gs[0][0] * dva_s + st.l_gs[0][1] * dvm_s) + st.inv_da[0] * da;
            let new_vm = if st.mode == LocalPvMode::Pv {
                spec.v_set_pu
            } else {
                let dvm_g = -(st.l_gs[1][0] * dva_s + st.l_gs[1][1] * dvm_s) + st.inv_da[1] * da;
                (st.v_m + dvm_g).max(MIN_PREDICTED_VM_PU)
            };
            st.snap_vm(new_vm);
        }

        // 3. Advance RemoteRvc auxiliary variables.
        for (spec, mut st) in w
            .query::<(&RemoteRvcSpec, &mut RemoteRvcState)>()
            .iter_mut(w)
        {
            if let Some(&t_aux) = tangent.aux.get(spec.rvc_group_idx) {
                st.lambda =
                    (st.lambda + step * t_aux).clamp(spec.group.lambda_min, spec.group.lambda_max);
            }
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
        // 1. Solve `J_aug * tau = [0; 1]` through `SolverPre -> SolverUpdate` with frozen active set.
        self.host.world_mut().resource_mut::<CpfBorderState>().mode = CpfPortMode::Tangent {
            prev_tangent: prev_tangent.cloned(),
        };
        *self.host.world_mut().resource_mut::<HostSolveOptions>() = self.solve_opts;
        self.host
            .world_mut()
            .resource_mut::<MatrixWorkspace<S>>()
            .reset_run_stats();
        self.set_freeze_active_set(true);

        self.host.prepare_iteration(0);
        self.host.world_mut().resource_mut::<HostState>().mode = SolveMode::Newton;
        self.host.run_pre();
        let upd_res = self.host.run_update();
        self.set_freeze_active_set(false);
        self.host.world_mut().resource_mut::<CpfBorderState>().mode = CpfPortMode::FixedLoading;
        upd_res?;

        {
            let ws = self.host.world().resource::<MatrixWorkspace<S>>();
            *factorizations += ws.factorizations;
            *resolves += ws.resolves;
        }

        // 2. Read raw tangent vector from `(dx_0, du)`.
        let cpf_handle = self
            .host
            .world()
            .resource::<CpfBorderState>()
            .handle
            .ok_or("CPF tangent port was not allocated")?;
        let mut tangent = self.read_tangent_coords(cpf_handle);

        // 3. Unit-normalize and align orientation with previous tangent (or `+lambda` at base).
        let norm = tangent.norm();
        if !norm.is_finite() || norm < 1e-14 {
            return Err("CPF tangent norm vanished".into());
        }
        tangent.scale(1.0 / norm);
        let flip = match prev_tangent {
            Some(prev) => tangent.dot(prev) < 0.0,
            None => tangent.lambda < 0.0,
        };
        if flip {
            tangent.scale(-1.0);
        }
        let renorm = tangent.norm();
        if (renorm - 1.0).abs() > 1e-12 {
            tangent.scale(1.0 / renorm);
        }

        let (sigma_min_j0, sigma_min_s) = if track_spectral {
            self.compute_spectral_diagnostics(cpf_handle.0)
        } else {
            (None, None)
        };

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

        let rep = self.host.solve(&opts);
        *factorizations += rep.factorizations;
        *resolves += rep.resolves;
        self.host.world_mut().resource_mut::<CpfBorderState>().mode = CpfPortMode::FixedLoading;

        if !rep.converged {
            return Err(());
        }

        let cur_modes = self.current_mode_by_orig();
        let newly_clamped_orig_buses = self
            .accepted_mode_by_orig
            .iter()
            .zip(cur_modes.iter())
            .enumerate()
            .filter_map(|(orig, (&prev, &cur))| {
                (prev == LocalPvMode::Pv && cur != LocalPvMode::Pv).then_some(orig)
            })
            .collect();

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
        let cfg = self
            .host
            .world()
            .get_resource::<QlimControlConfig>()
            .copied()?;
        if !cfg.enable_local_qlim {
            return None;
        }

        // 1. Probe forward along the pre-limit tangent to detect newly crossed Q-limits.
        self.save_checkpoint();
        let mut triggers = self.probe_crossed_q_limits(
            pre_tangent,
            probe_step,
            cfg.gamma_scale,
            cfg.allow_pv_release,
        );
        self.rollback_checkpoint();

        // 2. Fallback: pick the tightest PV unit near its Q-limit at the exact corner.
        if triggers.is_empty() {
            if let Some(tightest) = self.find_tightest_q_margin() {
                triggers.push(tightest);
            }
        }
        if triggers.is_empty() {
            return None;
        }

        // 3. Enforce candidate post-limit modes and compute the post-limit tangent.
        let trigger_buses = triggers.iter().map(|t| t.orig_bus).collect();
        self.apply_lib_triggers(&triggers);
        let Ok(mut post_out) = self.compute_tangent(None, track_spectral, factorizations, resolves)
        else {
            self.rollback_checkpoint();
            return None;
        };

        // 4. Orient into the KKT-feasible half-space and accept only a true LIB fold (`t_lambda < 0`).
        self.orient_post_tangent_kkt(&triggers, &mut post_out.tangent);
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
        for_each_comp::<MeshedPvState>(w, |st| tally_pv(st.mode));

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
    /// Compute `(sigma_min(J_0), sigma_min(S))` for spectral SNB vs. LIB singularity isolation
    /// across both `Schur` and `Global` backends.
    fn compute_spectral_diagnostics(&mut self, k_phys: usize) -> (Option<f64>, Option<f64>) {
        let mut s_j0 = None;
        let mut s_schur = None;
        let w = self.host.world_mut();
        w.resource_scope(|w, grid: Mut<HostGrid>| {
            w.resource_scope(|w, ports: Mut<PortStampTable>| {
                w.resource_scope(|w, border: Mut<BorderTable>| {
                    w.resource_scope(|w, state: Mut<HostState>| {
                        let mut ws = w.resource_mut::<MatrixWorkspace<S>>();
                        let n_state = grid.n_state();
                        assemble_host_jacobian_pure(&grid, &ports, &state, &mut ws.j_values);
                        let cp = &grid.j_pat.j_col_ptrs;
                        let ri = &grid.j_pat.j_row_indices;

                        if n_state <= 800 {
                            let mut j0 = DMatrix::<f64>::zeros(n_state, n_state);
                            for col in 0..n_state {
                                for p in cp[col]..cp[col + 1] {
                                    j0[(ri[p], col)] = ws.j_values[p];
                                }
                            }
                            s_j0 = Some(j0.clone().svd(false, false).singular_values.min());
                            if k_phys > 0 {
                                let b_ports = &border.ports()[..k_phys];
                                let mut u_mat = DMatrix::<f64>::zeros(n_state, k_phys);
                                let mut s_mat = DMatrix::<f64>::zeros(k_phys, k_phys);
                                for (j, p) in b_ports.iter().enumerate() {
                                    for &(r, v) in &p.u_col {
                                        u_mat[(r, j)] += v;
                                    }
                                    for &(c, v) in &p.c_row {
                                        if c < k_phys {
                                            s_mat[(j, c)] += v;
                                        }
                                    }
                                }
                                if let Some(z_mat) = j0.lu().solve(&u_mat) {
                                    for (i, p) in b_ports.iter().enumerate() {
                                        for col in 0..k_phys {
                                            let w_dot_z: f64 = p
                                                .w_row
                                                .iter()
                                                .map(|&(r, v)| v * z_mat[(r, col)])
                                                .sum();
                                            s_mat[(i, col)] -= w_dot_z;
                                        }
                                    }
                                    s_schur = Some(s_mat.svd(false, false).singular_values.min());
                                }
                            }
                        } else {
                            let mut dummy_rhs = vec![0.0; n_state];
                            if ws.factor_and_solve(n_state, &mut dummy_rhs).is_ok() {
                                let mut vec = vec![1.0 / (n_state as f64).sqrt(); n_state];
                                let mut est = 0.0;
                                for _ in 0..10 {
                                    if ws.solver.resolve(&mut vec).is_err() {
                                        est = 0.0;
                                        break;
                                    }
                                    let norm = vec.iter().map(|x| x * x).sum::<f64>().sqrt();
                                    if !norm.is_finite() || norm <= 0.0 {
                                        est = 0.0;
                                        break;
                                    }
                                    est = 1.0 / norm;
                                    for x in &mut vec {
                                        *x /= norm;
                                    }
                                }
                                s_j0 = Some(est);
                                if k_phys > 0 {
                                    let b_ports = &border.ports()[..k_phys];
                                    let mut z_buf = vec![0.0; n_state * k_phys];
                                    let mut s_mat = DMatrix::<f64>::zeros(k_phys, k_phys);
                                    for (j, p) in b_ports.iter().enumerate() {
                                        for &(r, v) in &p.u_col {
                                            z_buf[j * n_state + r] += v;
                                        }
                                        for &(c, v) in &p.c_row {
                                            if c < k_phys {
                                                s_mat[(j, c)] += v;
                                            }
                                        }
                                    }
                                    if ws.solver.resolve_multi(&mut z_buf, k_phys).is_ok() {
                                        for (i, p) in b_ports.iter().enumerate() {
                                            for col in 0..k_phys {
                                                let z_col =
                                                    &z_buf[col * n_state..(col + 1) * n_state];
                                                let w_dot_z: f64 = p
                                                    .w_row
                                                    .iter()
                                                    .map(|&(r, v)| v * z_col[r])
                                                    .sum();
                                                s_mat[(i, col)] -= w_dot_z;
                                            }
                                        }
                                        s_schur =
                                            Some(s_mat.svd(false, false).singular_values.min());
                                    }
                                }
                            }
                        }
                    });
                });
            });
        });
        (s_j0, s_schur)
    }
    fn read_tangent_coords(&self, cpf_handle: BorderHandle) -> ContinuationCoords {
        let grid = self.host.grid();
        let state = self.host.state();
        let w = self.host.world();
        let border = w.resource::<BorderTable>();
        let n_active = grid.n_active();
        let npq = grid.npq;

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
            for_each_pair::<RemoteRvcSpec, RemoteRvcState>(w, |spec, st| {
                if let Some(h) = st.border_handle {
                    if let (Some(slot), Some(&val)) =
                        (aux.get_mut(spec.rvc_group_idx), state.du.get(h.0))
                    {
                        *slot = val;
                    }
                }
            });
        }

        ContinuationCoords {
            va,
            vm,
            aux,
            lambda: state.du[cpf_handle.0],
        }
    }
}
