//! Zero-enum ECS Archetype constraint plugins for [`super::host::KronHost`].
//!
//! Each physical control modality lives in its own focused module communicating with
//! `SolverUpdate` strictly through [`PortStampTable`] (Channel A) and [`BorderTable`] (Channel B):
//! - [`terminal`]: 1-port `d = 1` terminal-controlled GSU plants (`TerminalPlantPlugin`);
//! - [`poi_rvc`]: 1-to-m unit `d = 1` POI-RVC star plants (`PoiRvcStarPlugin`);
//! - [`meshed_pv`]: meshed host PV buses (`MeshedPvPlugin`);
//! - [`remote_rvc`]: cross-grid remote voltage control (`RemoteRvcPlugin`).

pub mod bus_components;
pub mod delta_branch;
pub mod gates;
pub mod gfem_oltc;
pub mod gfem_pst;
pub mod meshed_pv;
pub mod poi_rvc;
pub mod remote_rvc;
pub mod slack_constraints;
pub mod storage;
pub mod terminal;
pub mod vsc;

pub use bus_components::*;
pub use delta_branch::*;
pub use gates::*;
pub use gfem_oltc::*;
pub use gfem_pst::*;
pub use meshed_pv::*;
pub use poi_rvc::*;
pub use remote_rvc::*;
pub use slack_constraints::*;
pub use storage::*;
pub use terminal::*;
pub use vsc::*;

use bevy_app::{App, Plugin};
use bevy_ecs::prelude::*;
use num_complex::Complex64;

use crate::qlim::{
    kernels::{BoxBranch, LocalPvMode, RemoteMode, evaluate_box_mcp},
    model::{BusQStatus, RemoteGroupResult, RemoteGroupStatus},
};

use super::{
    contract::{
        BorderTable, HostGrid, HostState, PortStampEntry, PortStampTable, PostSet, PreSet,
        SolveMode, SolverPost, SolverPre, SolverReset, SolverRollback, SolverSaveCheckpoint,
    },
    math::tighten_vm_damping,
};

/// Probes, event location and directional solves use the branch supplied by the caller.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EvaluationPurpose {
    #[default]
    BaseSolve,
    FrozenTangent,
    EventScreen,
    LocateEvent,
    Directional,
    FreeCorrector,
    Commit,
}

impl EvaluationPurpose {
    pub fn allows_reclassify(self) -> bool {
        matches!(self, Self::BaseSolve | Self::FreeCorrector | Self::Commit)
    }
    pub fn allows_release(self) -> bool {
        self.allows_reclassify()
    }
    pub fn is_frozen_branch(self) -> bool {
        !self.allows_reclassify()
    }
}

/// Shared Box-MCP & Q-limit control configuration (explicitly reset via `SolverReset`, zero `Changed<T>`).
#[derive(Resource, Clone, Copy, Debug)]
pub struct QlimControlConfig {
    pub gamma_scale: f64,
    pub qlim_activation_tol: f64,
    pub enable_local_qlim: bool,
    pub allow_pv_release: bool,
    pub qlim_active: bool,
    pub purpose: EvaluationPurpose,
}

impl Default for QlimControlConfig {
    fn default() -> Self {
        Self {
            gamma_scale: 1.0,
            qlim_activation_tol: 1e-4,
            enable_local_qlim: true,
            allow_pv_release: true,
            qlim_active: false,
            purpose: EvaluationPurpose::BaseSolve,
        }
    }
}

impl QlimControlConfig {
    pub fn allows_release(&self) -> bool {
        self.allow_pv_release && self.purpose.allows_release()
    }

    /// Scale natural susceptance by `gamma_scale`, enforcing a minimum floor of `1.0`.
    #[inline]
    pub fn gamma(&self, b: f64) -> f64 {
        (self.gamma_scale * b.abs()).max(1.0)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn remote(
        &self,
        m: f64,
        x: f64,
        target: f64,
        lo: f64,
        hi: f64,
        gamma: f64,
        mode: RemoteMode,
    ) -> (RemoteMode, f64) {
        if self.purpose.is_frozen_branch() {
            super::math::remote_branch(mode, m, x, target, lo, hi, gamma)
        } else {
            super::math::classify_scalar_rvc(
                m,
                x,
                target,
                lo,
                hi,
                gamma,
                mode,
                self.allows_release(),
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn select_box(
        &self,
        branch: &mut BoxBranch,
        m: f64,
        x: f64,
        target: f64,
        lo: f64,
        hi: f64,
        gamma: f64,
        enforce: bool,
    ) -> (bool, f64) {
        if self.purpose.allows_reclassify() {
            let mut next = evaluate_box_mcp(m, x, target, lo, hi, gamma).branch;
            if !enforce {
                *branch = BoxBranch::Interior;
            } else {
                if hi > lo
                    && matches!(
                        (*branch, next),
                        (BoxBranch::Lower, BoxBranch::Upper) | (BoxBranch::Upper, BoxBranch::Lower)
                    )
                {
                    next = BoxBranch::Interior;
                }
                if next != BoxBranch::Interior || self.allows_release() {
                    *branch = next;
                }
            }
        }
        branch.limit(lo, hi)
    }

    pub fn reset_for_solve(&mut self) {
        self.qlim_active = false;
        self.purpose = EvaluationPurpose::BaseSolve;
    }
}

/// Pure-matrix helper: read host bus `(d_va, d_vm)` from `HostState` and `BorderTable`.
#[inline]
pub fn host_bus_increment(
    grid: &HostGrid,
    border: &BorderTable,
    state: &HostState,
    s: usize,
) -> (f64, f64) {
    let n_active = grid.n_active();
    if grid.is_dynamic_bus(s) && state.dx_dyn.len() == 2 * grid.n_dyn {
        let d = s - grid.n_static_buses();
        return (state.dx_dyn[2 * d], state.dx_dyn[2 * d + 1]);
    }
    if s >= n_active {
        let dvm = border.vm_border_of(s).map_or(0.0, |b_idx| state.du[b_idx]);
        return (0.0, dvm);
    }
    let dva = state.dx_0[s];
    let dvm = if s < grid.npq {
        state.dx_0[n_active + s]
    } else if let Some(b_idx) = border.vm_border_of(s) {
        state.du[b_idx]
    } else {
        0.0
    };
    (dva, dvm)
}

/// Shared schedule plugin installing Q-limit activation latch & host positivity damping.
#[derive(Default)]
pub struct ConstraintSchedulePlugin;

impl Plugin for ConstraintSchedulePlugin {
    fn build(&self, app: &mut App) {
        if !app.world().contains_resource::<QlimControlConfig>() {
            app.insert_resource(QlimControlConfig::default());
        }
        #[derive(Resource, Default)]
        struct QlimActiveCkpt(bool);
        if !app.world().contains_resource::<QlimActiveCkpt>() {
            app.insert_resource(QlimActiveCkpt::default());
            app.add_systems(
                SolverSaveCheckpoint,
                |cfg: Res<QlimControlConfig>, mut ck: ResMut<QlimActiveCkpt>| {
                    ck.0 = cfg.qlim_active;
                },
            );
            app.add_systems(
                SolverRollback,
                |ck: Res<QlimActiveCkpt>, mut cfg: ResMut<QlimControlConfig>| {
                    cfg.qlim_active = ck.0;
                    cfg.purpose = EvaluationPurpose::BaseSolve;
                },
            );
        }
        app.add_systems(SolverReset, |mut cfg: ResMut<QlimControlConfig>| {
            cfg.reset_for_solve();
        });
        app.add_systems(
            SolverPre,
            refresh_total_power_and_qlim_latch.in_set(PreSet::ActivateQlim),
        );
        app.add_systems(
            SolverPost,
            host_positivity_guard_system.in_set(PostSet::ComputeDamping),
        );
    }
}

/// Host positivity guard in `PostSet::ComputeDamping`: keeps PQ & active PV `|V| >= 0.1`.
fn host_positivity_guard_system(
    grid: Res<HostGrid>,
    border: Res<BorderTable>,
    mut state: ResMut<HostState>,
) {
    if state.mode != SolveMode::Newton || state.last_error.is_some() {
        return;
    }
    let npq = grid.npq;
    let n_active = grid.n_active();
    let mut damp = state.damping;
    for i in 0..npq {
        damp = tighten_vm_damping(damp, state.v_m[i], state.dx_0[n_active + i], 0.1, None);
    }
    let n_static = grid.n_static_buses();
    for d in 0..grid.n_dyn {
        let g = n_static + d;
        damp = tighten_vm_damping(damp, state.v_m[g], state.dx_dyn[2 * d + 1], 0.1, None);
    }
    for (b_idx, port) in border.ports().iter().enumerate() {
        if let Some(s) = port.host_pv_bus {
            damp = tighten_vm_damping(damp, state.v_m[s], state.du[b_idx], 0.1, None);
        }
    }
    state.damping = damp;
}

/// Refresh `s_calc_total` from Channel A and trigger the one-time Q-limit activation latch.
fn refresh_total_power_and_qlim_latch(
    grid: Res<HostGrid>,
    mut ports: ResMut<PortStampTable>,
    mut state: ResMut<HostState>,
    mut cfg: ResMut<QlimControlConfig>,
    mut term_q: Query<(&TerminalUnitSpec, &mut TerminalUnitState)>,
) {
    let n_active = grid.n_active();
    let npq = grid.npq;
    let alpha = state.loading_alpha;

    {
        let s = state.as_mut();
        s.s_calc_total.copy_from_slice(&s.s_calc_grid);
    }
    for e in &ports.entries {
        state.s_calc_total[e.host_perm_s] += e.s_port;
    }

    if !cfg.enable_local_qlim || cfg.qlim_active || cfg.purpose.is_frozen_branch() {
        return;
    }

    let mut pre_phys = state.extra_mismatch;
    for i in 0..n_active {
        let s_inj = grid.effective_s_inj(i, alpha);
        pre_phys = pre_phys.max((state.s_calc_total[i].re - s_inj.re).abs());
        if i < npq {
            pre_phys = pre_phys.max((state.s_calc_total[i].im - s_inj.im).abs());
        }
    }
    if pre_phys >= cfg.qlim_activation_tol {
        state.force_continue = true;
        return;
    }

    cfg.qlim_active = true;
    // Immediately re-classify TerminalUnit entities in-place on this same iteration (0 extra KLU factor).
    let mut extra = 0.0_f64;
    for (spec, mut st) in &mut term_q {
        let s = spec.host_perm_s;
        let old_e = st.last_stamp;
        let (new_e, eq_err, inact_err) = condense_terminal_unit(
            spec,
            &mut st,
            state.v[s],
            state.v_m[s],
            state.inv_vmag[s],
            alpha,
            true,
            true,
            cfg.allow_pv_release,
            cfg.gamma_scale,
        );
        let delta = stamp_delta(s, &old_e, &new_e);
        ports.accumulate(delta);
        state.s_calc_total[s] += delta.s_port;
        extra = extra.max(eq_err).max(inact_err);
    }
    state.extra_mismatch = state.extra_mismatch.max(extra);
}

/// Difference between an updated and previous 1-port stamp on host bus `s`.
#[inline]
pub(crate) fn stamp_delta(s: usize, old: &PortStampEntry, new: &PortStampEntry) -> PortStampEntry {
    PortStampEntry {
        host_perm_s: s,
        s_port: new.s_port - old.s_port,
        dj: [
            [new.dj[0][0] - old.dj[0][0], new.dj[0][1] - old.dj[0][1]],
            [new.dj[1][0] - old.dj[1][0], new.dj[1][1] - old.dj[1][1]],
        ],
        df: [new.df[0] - old.df[0], new.df[1] - old.df[1]],
        db: [new.db[0] - old.db[0], new.db[1] - old.db[1]],
        kappa: 0.0,
        rq_eff: 0.0,
    }
}

// ============================================================================
// Decoupled ECS post-processing queries
// ============================================================================

/// Reconstruct the full-grid voltage vector (host buses + condensed small-mesh internal buses).
pub fn collect_full_voltages(world: &mut World) -> nalgebra::DVector<Complex64> {
    let grid = world.resource::<HostGrid>();
    let state = world.resource::<HostState>();
    let mut v_full = nalgebra::DVector::from_element(grid.n_orig_buses, Complex64::new(1.0, 0.0));
    for (perm, &orig) in grid.perm_to_orig.iter().enumerate() {
        if orig < v_full.len() {
            v_full[orig] = state.v[perm];
        }
    }
    {
        let mut q = world.query::<(&TerminalUnitSpec, &TerminalUnitState)>();
        for (spec, st) in q.iter(world) {
            if spec.orig_g < v_full.len() {
                v_full[spec.orig_g] = st.v_g;
            }
        }
    }
    {
        let mut q = world.query::<(&PoiRvcStarSpec, &PoiRvcStarState)>();
        for (spec, st) in q.iter(world) {
            for (uspec, ust) in spec.units.iter().zip(st.units.iter()) {
                if uspec.orig_g < v_full.len() {
                    v_full[uspec.orig_g] = ust.v_g;
                }
            }
        }
    }
    v_full
}

/// Collect full-grid per-bus reactive-control status (`BusQStatus`) directly via ECS queries.
pub fn collect_bus_status(world: &mut World) -> Vec<BusQStatus> {
    let (n_orig, slack_origs) = {
        let grid = world.resource::<HostGrid>();
        (
            grid.n_orig_buses,
            grid.perm_to_orig[grid.n_active()..].to_vec(),
        )
    };
    let mut status = vec![BusQStatus::Pq; n_orig];
    for orig in slack_origs {
        if orig < n_orig {
            status[orig] = BusQStatus::Slack;
        }
    }
    let map_mode = |m: LocalPvMode| match m {
        LocalPvMode::Pv => BusQStatus::Pv,
        LocalPvMode::QMax => BusQStatus::QMax,
        LocalPvMode::QMin => BusQStatus::QMin,
    };
    {
        let mut q = world.query::<(
            &HostOrigBus,
            &super::constraint_world::DynamicAugmentedBus,
            Option<&PinVa>,
        )>();
        for (orig, db, pin_va) in q.iter(world) {
            if orig.0 < n_orig {
                status[orig.0] = match db.q_mode {
                    Some(LocalPvMode::QMax) => BusQStatus::QMax,
                    Some(LocalPvMode::QMin) => BusQStatus::QMin,
                    Some(LocalPvMode::Pv) if pin_va.is_some() => BusQStatus::Slack,
                    Some(LocalPvMode::Pv) => BusQStatus::Pv,
                    None if pin_va.is_some() => BusQStatus::Slack,
                    None => BusQStatus::Pq,
                };
            }
        }
    }
    {
        let mut q = world.query::<(&MeshedPvSpec, &MeshedPvState)>();
        for (spec, st) in q.iter(world) {
            if status[spec.local.orig_bus] != BusQStatus::Slack || st.mode != LocalPvMode::Pv {
                status[spec.local.orig_bus] = map_mode(st.mode);
            }
        }
    }
    {
        let mut q = world.query::<(&TerminalUnitSpec, &TerminalUnitState)>();
        for (spec, st) in q.iter(world) {
            if spec.orig_g < status.len() {
                status[spec.orig_g] = map_mode(st.mode);
            }
        }
    }
    {
        let mut q = world.query::<&PoiRvcStarSpec>();
        for spec in q.iter(world) {
            for u in &spec.units {
                if u.orig_g < status.len() {
                    status[u.orig_g] = BusQStatus::RemoteControlledGen;
                }
            }
        }
    }
    {
        let mut q = world.query::<&RemoteRvcSpec>();
        for spec in q.iter(world) {
            for m in &spec.group.members {
                status[m.orig_bus] = BusQStatus::RemoteControlledGen;
            }
        }
    }
    status
}

/// Collect remote voltage control group results sorted by original `rvc_group_idx`.
pub fn collect_remote_results(world: &mut World, total_groups: usize) -> Vec<RemoteGroupResult> {
    let v_m_host = world.resource::<HostState>().v_m.clone();
    let mut results = vec![
        RemoteGroupResult {
            target_bus_index: 0,
            v_set_pu: 1.0,
            v_actual_pu: 1.0,
            lambda: 0.0,
            status: RemoteGroupStatus::Regulating,
            member_q_pu: Vec::new(),
        };
        total_groups
    ];
    let map_remote = |m: RemoteMode, conflicting: bool| {
        if conflicting {
            RemoteGroupStatus::Conflicting
        } else {
            match m {
                RemoteMode::Regulating => RemoteGroupStatus::Regulating,
                RemoteMode::AtMin => RemoteGroupStatus::AllAtQMin,
                RemoteMode::AtMax => RemoteGroupStatus::AllAtQMax,
            }
        }
    };
    {
        let mut q = world.query::<(&PoiRvcStarSpec, &PoiRvcStarState)>();
        for (spec, st) in q.iter(world) {
            if spec.rvc_group_idx < total_groups {
                results[spec.rvc_group_idx] = RemoteGroupResult {
                    target_bus_index: spec.orig_s,
                    v_set_pu: spec.v_set_pu,
                    v_actual_pu: v_m_host[spec.host_perm_s],
                    lambda: st.rvc_lambda,
                    status: map_remote(st.rvc_mode, false),
                    member_q_pu: spec
                        .units
                        .iter()
                        .zip(st.units.iter())
                        .map(|(u, us)| (u.orig_g, us.q_gen_pu))
                        .collect(),
                };
            }
        }
    }
    {
        let mut q = world.query::<(&RemoteRvcSpec, &RemoteRvcState)>();
        for (spec, st) in q.iter(world) {
            if spec.rvc_group_idx < total_groups {
                results[spec.rvc_group_idx] = RemoteGroupResult {
                    target_bus_index: spec.group.target_orig_bus,
                    v_set_pu: st.v_set_pu,
                    v_actual_pu: v_m_host[spec.group.target_perm_bus],
                    lambda: st.lambda,
                    status: map_remote(st.mode, st.conflicting),
                    member_q_pu: spec
                        .group
                        .members
                        .iter()
                        .map(|m| (m.orig_bus, m.q_at(st.lambda)))
                        .collect(),
                };
            }
        }
    }
    results
}
