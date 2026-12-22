//! Archetype 4: Cross-grid remote voltage control (`RemoteRvcPlugin` + `RemoteRvcCommandPipe`).
//!
//! Injects member reactive power via Channel A (`PortStampTable`, keeping `HostGrid.s_base_pu`
//! immutable) and enforces remote voltage regulation via Channel B (`BorderTable`).

use bevy_app::{App, Plugin};
use bevy_ecs::prelude::*;
use num_complex::Complex64;

use crate::qlim::{
    kernels::{RemoteMode, fill_remote_u_col_sparse, remote_slopes},
    model::PreparedRemoteGroup,
};

use super::{
    super::contract::{
        BorderHandle, BorderTable, HostGrid, HostState, PortStampEntry, PortStampTable, PostSet,
        PreSet, SolverPost, SolverPre, SolverReset, register_checkpoint_component,
    },
    ConstraintSchedulePlugin, EvaluationPurpose, QlimControlConfig,
};

/// Explicit deterministic commands for dynamic remote control (zero `Changed<T>`).
#[derive(Clone, Debug)]
pub enum RemoteRvcCommand {
    SetSetpoint { rvc_group_idx: usize, v_set_pu: f64 },
    SetEnabled { rvc_group_idx: usize, enabled: bool },
}

/// FIFO command pipe drained deterministically in `PreSet::FlushPluginCommands`.
#[derive(Resource, Default, Clone, Debug)]
pub struct RemoteRvcCommandPipe {
    pub queue: Vec<RemoteRvcCommand>,
}

/// Immutable spec component for one genuine cross-grid RVC group.
#[derive(Component, Clone, Debug)]
pub struct RemoteRvcSpec {
    pub rvc_group_idx: usize,
    pub(crate) group: PreparedRemoteGroup,
}

/// Mutable state component for one [`RemoteRvcSpec`] entity.
#[derive(Component, Clone, Debug)]
pub struct RemoteRvcState {
    pub enabled: bool,
    pub v_set_pu: f64,
    pub lambda: f64,
    pub(crate) mode: RemoteMode,
    pub(crate) branch_lambda: f64,
    pub conflicting: bool,
    pub border_handle: Option<BorderHandle>,
}

impl RemoteRvcState {
    pub fn from_spec(spec: &RemoteRvcSpec) -> Self {
        Self {
            enabled: true,
            v_set_pu: spec.group.v_set_pu,
            lambda: 0.0_f64.clamp(spec.group.lambda_min, spec.group.lambda_max),
            mode: RemoteMode::Regulating,
            branch_lambda: 0.0_f64.clamp(spec.group.lambda_min, spec.group.lambda_max),
            conflicting: false,
            border_handle: None,
        }
    }
}

fn remote_rvc_reset_system(mut q: Query<(&RemoteRvcSpec, &mut RemoteRvcState)>) {
    for (spec, mut st) in &mut q {
        let (enabled, v_set) = (st.enabled, st.v_set_pu);
        *st = RemoteRvcState::from_spec(spec);
        st.enabled = enabled;
        st.v_set_pu = v_set;
    }
}

fn remote_rvc_flush_commands_system(
    mut pipe: ResMut<RemoteRvcCommandPipe>,
    mut q: Query<(&RemoteRvcSpec, &mut RemoteRvcState)>,
) {
    if pipe.queue.is_empty() {
        return;
    }
    for cmd in std::mem::take(&mut pipe.queue) {
        match cmd {
            RemoteRvcCommand::SetSetpoint {
                rvc_group_idx,
                v_set_pu,
            } => {
                for (spec, mut st) in &mut q {
                    if spec.rvc_group_idx == rvc_group_idx {
                        st.v_set_pu = v_set_pu;
                    }
                }
            }
            RemoteRvcCommand::SetEnabled {
                rvc_group_idx,
                enabled,
            } => {
                for (spec, mut st) in &mut q {
                    if spec.rvc_group_idx == rvc_group_idx {
                        st.enabled = enabled;
                    }
                }
            }
        }
    }
}

fn remote_rvc_pre_inject_system(
    cfg: Res<QlimControlConfig>,
    mut ports: ResMut<PortStampTable>,
    mut q: Query<(&RemoteRvcSpec, &mut RemoteRvcState)>,
) {
    for (spec, mut st) in &mut q {
        if !st.enabled {
            continue;
        }
        if cfg.purpose.allows_reclassify() {
            st.branch_lambda = st.lambda;
        }
        let at = st.branch_lambda;
        for (m, slope) in spec
            .group
            .members
            .iter()
            .zip(remote_slopes(&spec.group, at))
        {
            let dq = if st.mode == RemoteMode::Regulating {
                slope * (st.lambda - at)
            } else {
                0.
            };
            ports.accumulate(PortStampEntry {
                host_perm_s: m.perm_bus,
                s_port: Complex64::new(0.0, -(m.q_at(at) + dq)),
                ..Default::default()
            });
        }
    }
}

fn remote_rvc_emit_border_system(
    grid: Res<HostGrid>,
    cfg: Res<QlimControlConfig>,
    mut border: ResMut<BorderTable>,
    mut state: ResMut<HostState>,
    mut q: Query<(&RemoteRvcSpec, &mut RemoteRvcState)>,
) {
    let npq = grid.npq;
    let n_active = grid.n_active();
    let mut extra = 0.0_f64;

    for (spec, mut st) in &mut q {
        if !st.enabled {
            st.border_handle = None;
            continue;
        }
        let target_perm = spec.group.target_perm_bus;
        let v_t = state.v_m[target_perm];
        let gamma = cfg.gamma_scale * spec.group.b_scale;
        let (mode, res) = cfg.remote(
            st.lambda,
            v_t,
            st.v_set_pu,
            spec.group.lambda_min,
            spec.group.lambda_max,
            gamma,
            st.mode,
        );
        st.mode = mode;

        let err = match mode {
            RemoteMode::Regulating => (v_t - st.v_set_pu).abs().max(res.abs()),
            RemoteMode::AtMin | RemoteMode::AtMax => res.abs(),
        };
        extra = extra.max(err);

        let handle = border.alloc_port(None);
        st.border_handle = Some(handle);

        let (port, perm_to_vm) = border.port_mut_with_vm_map(handle);
        port.u_col.clear();
        port.w_row.clear();
        port.c_row.clear();
        fill_remote_u_col_sparse(
            &spec.group,
            mode,
            st.branch_lambda,
            n_active,
            &mut port.u_col,
        );
        match mode {
            RemoteMode::Regulating => {
                if target_perm < npq {
                    port.w_row.push((n_active + target_perm, gamma));
                } else if perm_to_vm[target_perm] != usize::MAX {
                    port.c_row.push((perm_to_vm[target_perm], gamma));
                }
            }
            RemoteMode::AtMin | RemoteMode::AtMax => port.c_row.push((handle.0, 1.0)),
        }
        port.phi = res;
    }
    state.extra_mismatch = state.extra_mismatch.max(extra);
}

fn remote_rvc_post_system(
    cfg: Res<QlimControlConfig>,
    state: Res<HostState>,
    mut q: Query<(&RemoteRvcSpec, &mut RemoteRvcState)>,
) {
    if !state.is_step_apply_mode() {
        return;
    }
    let damp = state.damping;
    for (spec, mut st) in &mut q {
        let Some(handle) = st.border_handle else {
            continue;
        };
        if state.schur_fallback_used && st.mode == RemoteMode::Regulating {
            st.conflicting = true;
        }
        if matches!(
            cfg.purpose,
            EvaluationPurpose::EventScreen
                | EvaluationPurpose::LocateEvent
                | EvaluationPurpose::Directional
        ) {
            st.lambda += damp * state.du[handle.0];
            continue;
        }
        st.lambda = (st.lambda + damp * state.du[handle.0])
            .clamp(spec.group.lambda_min, spec.group.lambda_max);
        match st.mode {
            RemoteMode::AtMin => st.lambda = spec.group.lambda_min,
            RemoteMode::AtMax => st.lambda = spec.group.lambda_max,
            RemoteMode::Regulating => {}
        }
    }
}

/// Plugin enabling genuine cross-grid remote voltage control via `BorderTable`.
#[derive(Default)]
pub struct RemoteRvcPlugin;

impl Plugin for RemoteRvcPlugin {
    fn build(&self, app: &mut App) {
        crate::kron_ecs::nonsmooth_cpf::events::remote_events(app);
        if !app.is_plugin_added::<ConstraintSchedulePlugin>() {
            app.add_plugins(ConstraintSchedulePlugin);
        }
        register_checkpoint_component::<RemoteRvcState>(app);
        if !app.world().contains_resource::<RemoteRvcCommandPipe>() {
            app.insert_resource(RemoteRvcCommandPipe::default());
        }
        app.add_systems(SolverReset, remote_rvc_reset_system);
        app.add_systems(
            SolverPre,
            (
                remote_rvc_flush_commands_system.in_set(PreSet::FlushPluginCommands),
                remote_rvc_pre_inject_system.in_set(PreSet::Condense1Port),
                remote_rvc_emit_border_system.in_set(PreSet::EmitBorders),
            ),
        );
        app.add_systems(
            SolverPost,
            remote_rvc_post_system.in_set(PostSet::ApplyUpdates),
        );
    }
}
