//! Archetype 1: 1-port `d = 1` terminal-controlled GSU generator bar (`TerminalPlantPlugin`).
//!
//! Condenses each internal generator + 2-port GSU directly into Channel A (`PortStampTable`)
//! with zero fill-in and zero Schur border ports.

use bevy_app::{App, Plugin};
use bevy_ecs::prelude::*;
use num_complex::Complex64;

use crate::qlim::kernels::LocalPvMode;

use super::{
    super::{
        contract::{
            BorderTable, HostGrid, HostState, PortStampEntry, PortStampTable, PostSet, PreSet,
            SolveMode, SolverPost, SolverPre, SolverReset, register_checkpoint_component,
        },
        math::{
            MIN_PIVOT, TwoPortAdmittance, classify_local_box_mcp, invert_2x2, mat2_mul, mat2_vec,
            tighten_vm_damping,
        },
    },
    ConstraintSchedulePlugin, QlimControlConfig, host_bus_increment,
};

/// Immutable spec for one `d = 1` terminal-controlled GSU generator bar.
#[derive(Component, Clone, Copy, Debug)]
pub struct TerminalUnitSpec {
    pub orig_g: usize,
    pub orig_s: usize,
    pub host_perm_s: usize,
    pub bus_entity: Option<Entity>,
    pub y_gg: Complex64,
    pub y_gs: Complex64,
    pub y_sg: Complex64,
    pub y_ss: Complex64,
    pub p_spec_pu: f64,
    pub q_fixed_pu: f64,
    pub q_min_pu: f64,
    pub q_max_pu: f64,
    pub v_set_pu: f64,
    pub b_scale: f64,
    pub v_init: Complex64,
}

impl TerminalUnitSpec {
    #[inline]
    pub fn admittance(&self) -> TwoPortAdmittance {
        TwoPortAdmittance {
            y_gg: self.y_gg,
            y_gs: self.y_gs,
            y_sg: self.y_sg,
            y_ss: self.y_ss,
        }
    }
}

/// Mutable runtime state for one `TerminalUnitSpec` entity (dense SoA storage in Bevy ECS).
#[derive(Component, Clone, Copy, Debug)]
pub struct TerminalUnitState {
    pub v_a: f64,
    pub v_m: f64,
    pub v_g: Complex64,
    pub inv_vm: f64,
    pub(crate) mode: LocalPvMode,
    pub q_gen_pu: f64,
    pub l_gs: [[f64; 2]; 2],
    pub inv_fg: [f64; 2],
    pub inv_da: [f64; 2],
    pub cached_dva: f64,
    pub cached_dvm: f64,
    pub last_stamp: PortStampEntry,
}

impl TerminalUnitState {
    pub fn from_spec(spec: &TerminalUnitSpec) -> Self {
        let v_a = spec.v_init.arg();
        let v_m = spec.v_set_pu;
        let v_g = Complex64::from_polar(v_m, v_a);
        Self {
            v_a,
            v_m,
            v_g,
            inv_vm: 1.0 / v_m,
            mode: LocalPvMode::Pv,
            q_gen_pu: 0.0,
            l_gs: [[0.0; 2]; 2],
            inv_fg: [0.0; 2],
            inv_da: [0.0; 2],
            cached_dva: 0.0,
            cached_dvm: 0.0,
            last_stamp: PortStampEntry::default(),
        }
    }

    #[inline]
    pub fn snap_vm(&mut self, vm: f64) {
        self.v_m = vm;
        let (sin, cos) = self.v_a.sin_cos();
        self.v_g = Complex64::new(vm * cos, vm * sin);
        self.inv_vm = 1.0 / vm;
    }

    #[inline]
    pub fn apply_step(&mut self, dva: f64, dvm: f64) {
        self.v_a += dva;
        self.v_m += dvm;
        let (sin, cos) = self.v_a.sin_cos();
        self.v_g = Complex64::new(self.v_m * cos, self.v_m * sin);
        self.inv_vm = 1.0 / self.v_m;
    }
}

/// Condense one 1-port terminal GSU bar into a [`PortStampEntry`] and return
/// `(entry, equality_mismatch, inactive_kkt_violation)`.
#[allow(clippy::too_many_arguments)]
pub fn condense_terminal_unit(
    spec: &TerminalUnitSpec,
    st: &mut TerminalUnitState,
    v_s: Complex64,
    vm_s: f64,
    inv_vs: f64,
    loading_alpha: f64,
    classify_now: bool,
    check_inactive: bool,
    allow_release: bool,
    gamma_scale: f64,
) -> (PortStampEntry, f64, f64) {
    let adm = spec.admittance();
    let p_eff = loading_alpha * spec.p_spec_pu;
    let q_fixed_eff = loading_alpha * spec.q_fixed_pu;

    let mut lin = adm.linearize(st.v_g, st.v_m, st.inv_vm, v_s, vm_s, inv_vs);
    let mut q_gen = lin.s_g.im - q_fixed_eff;

    if classify_now {
        let new_mode = classify_local_box_mcp(
            q_gen,
            st.v_m,
            spec.v_set_pu,
            spec.q_min_pu,
            spec.q_max_pu,
            (gamma_scale * spec.b_scale).max(1.0),
            st.mode,
            allow_release,
        );
        if new_mode == LocalPvMode::Pv && st.mode != LocalPvMode::Pv {
            st.snap_vm(spec.v_set_pu);
            lin = adm.linearize(st.v_g, st.v_m, st.inv_vm, v_s, vm_s, inv_vs);
            q_gen = lin.s_g.im - q_fixed_eff;
        }
        st.mode = new_mode;
    }
    st.q_gen_pu = q_gen;

    let f_p = lin.s_g.re - p_eff;
    let (dj, df, db, eq_err, inact_err) = if st.mode == LocalPvMode::Pv {
        let j_pp = -lin.c_gs.im;
        let inv_pp = if j_pp.abs() > MIN_PIVOT {
            1.0 / j_pp
        } else {
            1.0 / MIN_PIVOT.copysign(if j_pp == 0.0 { 1.0 } else { j_pp })
        };
        let l00 = inv_pp * lin.j_gs[0][0];
        let l01 = inv_pp * lin.j_gs[0][1];
        let if0 = inv_pp * f_p;
        let ida0 = inv_pp * spec.p_spec_pu;
        st.l_gs = [[l00, l01], [0.0, 0.0]];
        st.inv_fg = [if0, 0.0];
        st.inv_da = [ida0, 0.0];
        let dj = [
            [
                lin.j_ss_dir[0][0] - lin.j_sg[0][0] * l00,
                lin.j_ss_dir[0][1] - lin.j_sg[0][0] * l01,
            ],
            [
                lin.j_ss_dir[1][0] - lin.j_sg[1][0] * l00,
                lin.j_ss_dir[1][1] - lin.j_sg[1][0] * l01,
            ],
        ];
        let df = [-lin.j_sg[0][0] * if0, -lin.j_sg[1][0] * if0];
        let db = [lin.j_sg[0][0] * ida0, lin.j_sg[1][0] * ida0];
        let eq = f_p.abs().max((st.v_m - spec.v_set_pu).abs());
        let inact = if check_inactive {
            (q_gen - spec.q_max_pu).max(spec.q_min_pu - q_gen).max(0.0)
        } else {
            0.0
        };
        (dj, df, db, eq, inact)
    } else {
        let q_lim = if st.mode == LocalPvMode::QMax {
            spec.q_max_pu
        } else {
            spec.q_min_pu
        };
        let f_q = q_gen - q_lim;
        let inv_gg = invert_2x2(lin.j_gg);
        st.inv_fg = mat2_vec(inv_gg, [f_p, f_q]);
        st.inv_da = mat2_vec(inv_gg, [spec.p_spec_pu, spec.q_fixed_pu]);
        st.l_gs = mat2_mul(inv_gg, lin.j_gs);
        let df_neg = mat2_vec(lin.j_sg, st.inv_fg);
        let db = mat2_vec(lin.j_sg, st.inv_da);
        let sub = mat2_mul(lin.j_sg, st.l_gs);
        let dj = [
            [
                lin.j_ss_dir[0][0] - sub[0][0],
                lin.j_ss_dir[0][1] - sub[0][1],
            ],
            [
                lin.j_ss_dir[1][0] - sub[1][0],
                lin.j_ss_dir[1][1] - sub[1][1],
            ],
        ];
        let df = [-df_neg[0], -df_neg[1]];
        (dj, df, db, f_p.abs().max(f_q.abs()), 0.0)
    };

    let entry = PortStampEntry {
        host_perm_s: spec.host_perm_s,
        s_port: lin.s_s,
        dj,
        df,
        db,
        kappa: 0.0,
        rq_eff: 0.0,
    };
    st.last_stamp = entry;
    (entry, eq_err, inact_err)
}

fn terminal_reset_system(mut q: Query<(&TerminalUnitSpec, &mut TerminalUnitState)>) {
    for (spec, mut st) in &mut q {
        *st = TerminalUnitState::from_spec(spec);
    }
}

fn terminal_pre_system(
    cfg: Res<QlimControlConfig>,
    mut ports: ResMut<PortStampTable>,
    mut state: ResMut<HostState>,
    mut q: Query<(&TerminalUnitSpec, &mut TerminalUnitState)>,
) {
    let classify_now = cfg.enable_local_qlim && cfg.qlim_active && cfg.purpose.allows_reclassify();
    let alpha = state.loading_alpha;
    let mut extra = 0.0_f64;
    for (spec, mut st) in &mut q {
        let s = spec.host_perm_s;
        let (entry, eq_err, inact_err) = condense_terminal_unit(
            spec,
            &mut st,
            state.v[s],
            state.v_m[s],
            state.inv_vmag[s],
            alpha,
            classify_now,
            classify_now,
            cfg.allows_release(),
            cfg.gamma_scale,
        );
        ports.accumulate(entry);
        extra = extra.max(eq_err).max(inact_err);
    }
    state.extra_mismatch = state.extra_mismatch.max(extra);
}

/// Local voltage guards before a live subtree accepts the global damping.
pub(crate) fn tighten_local_damping(
    world: &mut World,
    grid: &HostGrid,
    border: &BorderTable,
    dx: &[f64],
    du: &[f64],
    dl: f64,
    mut damp: f64,
) -> f64 {
    for (spec, st) in world
        .query::<(&TerminalUnitSpec, &TerminalUnitState)>()
        .iter(world)
    {
        let i = spec.host_perm_s;
        let da = if i < grid.n_active() { dx[i] } else { 0. };
        let dv = if i < grid.npq {
            dx[grid.n_active() + i]
        } else {
            border.vm_border_of(i).map_or(0., |j| du[j])
        };
        let step = -(st.inv_fg[1] + st.l_gs[1][0] * da + st.l_gs[1][1] * dv) + st.inv_da[1] * dl;
        damp = tighten_vm_damping(damp, st.v_m, step, 0.1, None);
    }
    damp
}

fn terminal_damping_system(
    grid: Res<HostGrid>,
    border: Res<BorderTable>,
    mut state: ResMut<HostState>,
    mut q: Query<(&TerminalUnitSpec, &mut TerminalUnitState)>,
) {
    if !state.is_step_apply_mode() {
        return;
    }
    let is_tangent = state.mode == SolveMode::Tangent;
    let d_alpha = state.d_alpha;
    let mut damp = state.damping;
    for (spec, mut st) in &mut q {
        let (dva_s, dvm_s) = host_bus_increment(&grid, &border, &state, spec.host_perm_s);
        let fg = if is_tangent { [0.0, 0.0] } else { st.inv_fg };
        let dva_g =
            -(fg[0] + st.l_gs[0][0] * dva_s + st.l_gs[0][1] * dvm_s) + st.inv_da[0] * d_alpha;
        let dvm_g =
            -(fg[1] + st.l_gs[1][0] * dva_s + st.l_gs[1][1] * dvm_s) + st.inv_da[1] * d_alpha;
        st.cached_dva = dva_g;
        st.cached_dvm = dvm_g;
        if !is_tangent {
            damp = tighten_vm_damping(damp, st.v_m, dvm_g, 0.1, None);
        }
    }
    if !is_tangent {
        state.damping = damp;
    }
}

fn terminal_post_system(
    events: Option<Res<crate::kron_ecs::EventTable>>,
    state: Res<HostState>,
    mut q: Query<(Entity, &TerminalUnitSpec, &mut TerminalUnitState)>,
) {
    if !state.is_step_apply_mode() {
        return;
    }
    let is_tangent = state.mode == SolveMode::Tangent;
    let damp = state.damping;
    for (entity, spec, mut st) in &mut q {
        let dva = damp * st.cached_dva;
        let dvm = damp * st.cached_dvm;
        st.apply_step(dva, dvm);
        if is_tangent
            && let Some((_, dv)) = events
                .as_ref()
                .and_then(|t| t.recovery.iter().find(|(id, _)| id.entity == entity))
        {
            st.apply_step(damp * dv[0], damp * dv[1]);
        } else if is_tangent {
            let vm = if st.mode == crate::qlim::kernels::LocalPvMode::Pv {
                spec.v_set_pu
            } else {
                st.v_m.max(0.15)
            };
            st.snap_vm(vm);
        }
    }
}

/// Plugin enabling 1-port `d = 1` terminal-controlled GSU plant archetypes.
#[derive(Default)]
pub struct TerminalPlantPlugin;

impl Plugin for TerminalPlantPlugin {
    fn build(&self, app: &mut App) {
        crate::kron_ecs::nonsmooth_cpf::events::terminal_events(app);
        if !app.is_plugin_added::<ConstraintSchedulePlugin>() {
            app.add_plugins(ConstraintSchedulePlugin);
        }
        register_checkpoint_component::<TerminalUnitState>(app);
        app.add_systems(SolverReset, terminal_reset_system);
        app.add_systems(SolverPre, terminal_pre_system.in_set(PreSet::Condense1Port));
        app.add_systems(
            SolverPost,
            (
                terminal_damping_system.in_set(PostSet::ComputeDamping),
                terminal_post_system.in_set(PostSet::ApplyUpdates),
            ),
        );
    }
}
