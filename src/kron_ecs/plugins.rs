//! Zero-enum ECS Archetype constraint plugins for [`super::host::KronHost`].
//!
//! Each control modality lives as its own independent ECS Archetype + Bevy `Plugin`
//! communicating with the host linear solver (`SolverUpdate`) strictly through the
//! pure-matrix dual channel ([`PortStampTable`] and [`BorderTable`]):
//!
//! - [`TerminalPlantPlugin`]: `(TerminalUnitSpec, TerminalUnitState)` — 1-port `d = 1`
//!   terminal-controlled GSU plants (Channel A: zero-fill-in 2x2 condensation).
//! - [`PoiRvcStarPlugin`]: `(PoiRvcStarSpec, PoiRvcStarState)` — 1-to-m unit `d = 1`
//!   POI-RVC star plants (Channel A zero-fill-in row-`P_s` elimination while regulating;
//!   Channel B single VM border port only when saturated).
//! - [`MeshedPvPlugin`]: `(MeshedPvSpec, MeshedPvState)` — meshed host PV buses
//!   (Channel B on-demand Schur border only while Q-limited).
//! - [`RemoteRvcPlugin`]: `(RemoteRvcSpec, RemoteRvcState)` + [`RemoteRvcCommandPipe`] —
//!   genuine cross-grid remote voltage control (Channel A member Q-injection + Channel B border).

use bevy_app::{App, Plugin};
use bevy_ecs::prelude::*;
use num_complex::Complex64;

use crate::qlim::{
    kernels::{LocalPvMode, RemoteMode, classify_local_pv, classify_remote_group, fill_remote_u_col_sparse},
    model::{BusQStatus, LocalPvSpec, PreparedRemoteGroup, RemoteGroupResult, RemoteGroupStatus},
};

use super::{
    contract::{
        BorderHandle, BorderTable, HostGrid, HostState, PortStampEntry, PortStampTable, PostSet,
        PreSet, SolveMode, SolverPost, SolverPre, SolverReset,
    },
    kernel::{compute_grid_power_and_inv_vmag, row_q_pair},
};

const MIN_PIVOT: f64 = 1e-14;

/// Shared Box-MCP & Q-limit tuning resource (explicitly reset via `SolverReset`, zero `Changed<T>`).
#[derive(Resource, Clone, Copy, Debug)]
pub struct QlimControlConfig {
    pub gamma_scale: f64,
    pub qlim_activation_tol: f64,
    pub enable_local_qlim: bool,
    pub allow_pv_release: bool,
    pub qlim_active: bool,
    pub host_v_snapped: bool,
    /// When `true` (e.g. during CPF tangent evaluation / LIB corner probing), keep the current
    /// Box-MCP active set frozen while still condensing plants and emitting borders.
    pub freeze_active_set: bool,
}

impl Default for QlimControlConfig {
    fn default() -> Self {
        Self {
            gamma_scale: 0.05,
            qlim_activation_tol: 1e-4,
            enable_local_qlim: true,
            allow_pv_release: true,
            qlim_active: false,
            host_v_snapped: false,
            freeze_active_set: false,
        }
    }
}

impl QlimControlConfig {
    pub fn reset_for_solve(&mut self) {
        self.qlim_active = false;
        self.host_v_snapped = false;
        self.freeze_active_set = false;
    }
}

fn reset_qlim_config_system(mut cfg: ResMut<QlimControlConfig>) {
    cfg.reset_for_solve();
}

/// Plugin installing Q-limit latch & host PQ/PV positivity damping.
#[derive(Default)]
pub struct ConstraintSchedulePlugin;

impl Plugin for ConstraintSchedulePlugin {
    fn build(&self, app: &mut App) {
        if !app.world().contains_resource::<QlimControlConfig>() {
            app.insert_resource(QlimControlConfig::default());
        }
        app.add_systems(SolverReset, reset_qlim_config_system);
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

/// Pure-matrix helper: read host bus `(dva_s, dvm_s)` from `HostState` and `BorderTable`.
#[inline]
pub fn host_bus_increment(
    grid: &HostGrid,
    border: &BorderTable,
    state: &HostState,
    s: usize,
) -> (f64, f64) {
    let n_active = grid.n_active();
    if s >= n_active {
        return (0.0, 0.0);
    }
    let dva_s = state.dx_0[s];
    let dvm_s = if s < grid.npq {
        state.dx_0[n_active + s]
    } else if let Some(b_idx) = border.vm_border_of(s) {
        state.du[b_idx]
    } else {
        0.0
    };
    (dva_s, dvm_s)
}

/// Pure-matrix helper: emit sparse border column `U_g = dF_0 / d|V_g|` and rows
/// `(W_g, C[row, :]) = dQ_g / d(x_0, u)` for a saturated host PV bus `g_perm`,
/// reading attached plant stiffness `dj` and neighbor row-elimination `kappa`
/// strictly from [`PortStampTable`] (zero coupling to plant/RVC plugins).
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
    let ri = grid.y_host.row_indices();
    let y = grid.y_host.values();
    let n_active = grid.n_active();
    let pq = grid.j_pat.pq_ends[g_perm];
    let active = grid.j_pat.active_ends[g_perm];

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

        // U column entry at row P_i (including exact -kappa_i * dQ_i/d|V_g| from PortStampTable).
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

        // W row & C row entries for row Q_g.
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
    port.phi = phi;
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
        let vm = state.v_m[i];
        let dvm = state.dx_0[n_active + i];
        if vm + damp * dvm < 0.1 {
            let allowed = (0.1 - vm) / dvm;
            if allowed > 0.0 {
                damp = damp.min(0.5 * allowed);
            }
        }
    }
    for (b_idx, port) in border.ports().iter().enumerate() {
        if let Some(s) = port.host_pv_bus {
            let vm = state.v_m[s];
            let dvm = state.du[b_idx];
            if vm + damp * dvm < 0.1 {
                let allowed = (0.1 - vm) / dvm;
                if allowed > 0.0 {
                    damp = damp.min(0.5 * allowed);
                }
            }
        }
    }
    state.damping = damp;
}

/// Refresh `s_calc_total` after `PreSet::Condense1Port` and check the one-time Q-limit latch.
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

    // Update s_calc_total from Channel A.
    {
        let s = state.as_mut();
        s.s_calc_total.copy_from_slice(&s.s_calc_grid);
    }
    for e in &ports.entries {
        state.s_calc_total[e.host_perm_s] += e.s_port;
    }

    if cfg.enable_local_qlim && !cfg.qlim_active {
        let mut pre_phys = state.extra_mismatch;
        for i in 0..n_active {
            let s_inj = grid.effective_s_inj(i, alpha);
            pre_phys = pre_phys.max((state.s_calc_total[i].re - s_inj.re).abs());
            if i < npq {
                pre_phys = pre_phys.max((state.s_calc_total[i].im - s_inj.im).abs());
            }
        }
        if pre_phys < cfg.qlim_activation_tol {
            cfg.qlim_active = true;
            // Immediately re-classify and re-condense TerminalUnit entities on this same iteration
            // so zero extra KLU factorization is spent waiting for activation.
            let mut extra = 0.0_f64;
            for (spec, mut st) in &mut term_q {
                let s = spec.host_perm_s;
                let v_s = state.v[s];
                let vm_s = state.v_m[s];
                let inv_vs = state.inv_vmag[s];
                let old_entry = st.last_stamp;
                let (new_entry, eq_err, inact_err) = condense_terminal_unit(
                    spec,
                    &mut st,
                    v_s,
                    vm_s,
                    inv_vs,
                    alpha,
                    true,
                    true,
                    cfg.allow_pv_release,
                    cfg.gamma_scale,
                );
                // Replace only the delta between old_entry and new_entry in PortStampTable!
                let delta = PortStampEntry {
                    host_perm_s: s,
                    s_port: new_entry.s_port - old_entry.s_port,
                    dj: [
                        [new_entry.dj[0][0] - old_entry.dj[0][0], new_entry.dj[0][1] - old_entry.dj[0][1]],
                        [new_entry.dj[1][0] - old_entry.dj[1][0], new_entry.dj[1][1] - old_entry.dj[1][1]],
                    ],
                    df: [new_entry.df[0] - old_entry.df[0], new_entry.df[1] - old_entry.df[1]],
                    db: [new_entry.db[0] - old_entry.db[0], new_entry.db[1] - old_entry.db[1]],
                    kappa: 0.0,
                    rq_eff: 0.0,
                };
                ports.accumulate(delta);
                state.s_calc_total[s] += delta.s_port;
                extra = extra.max(eq_err).max(inact_err);
            }
            state.extra_mismatch = state.extra_mismatch.max(extra);
        } else {
            // Do not declare convergence while Q-limits are enabled but not yet activated.
            state.force_continue = true;
        }
    }
}

// ============================================================================
// Archetype 1: TerminalPlantPlugin (1-port d = 1 terminal-controlled GSU bar)
// ============================================================================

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
        self.v_g = Complex64::from_polar(vm, self.v_a);
        self.inv_vm = 1.0 / vm;
    }

    #[inline]
    pub fn apply_step(&mut self, dva: f64, dvm: f64) {
        self.v_a += dva;
        self.v_m += dvm;
        self.v_g = Complex64::from_polar(self.v_m, self.v_a);
        self.inv_vm = 1.0 / self.v_m;
    }
}

#[inline]
fn classify_box_mcp(
    q_gen: f64,
    v_mag: f64,
    v_set_pu: f64,
    q_min_pu: f64,
    q_max_pu: f64,
    gamma: f64,
    prev_mode: LocalPvMode,
    allow_release: bool,
) -> LocalPvMode {
    let a = q_gen - q_max_pu;
    let b = gamma * (v_mag - v_set_pu);
    let c = q_gen - q_min_pu;
    let candidate = if b <= a {
        LocalPvMode::QMax
    } else if b >= c {
        LocalPvMode::QMin
    } else {
        LocalPvMode::Pv
    };
    if !allow_release && prev_mode != LocalPvMode::Pv && candidate == LocalPvMode::Pv {
        prev_mode
    } else {
        candidate
    }
}

#[allow(clippy::too_many_arguments)]
fn condense_terminal_unit(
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
    let p_eff = loading_alpha * spec.p_spec_pu;
    let q_fixed_eff = loading_alpha * spec.q_fixed_pu;
    let mut c_gg = Complex64::new(st.v_m * st.v_m, 0.0) * spec.y_gg.conj();
    let mut c_gs = st.v_g * (spec.y_gs * v_s).conj();
    let mut s_g = c_gg + c_gs;
    let mut q_gen = s_g.im - q_fixed_eff;

    if classify_now {
        let gamma = gamma_scale * spec.b_scale;
        let new_mode = classify_box_mcp(
            q_gen,
            st.v_m,
            spec.v_set_pu,
            spec.q_min_pu,
            spec.q_max_pu,
            gamma,
            st.mode,
            allow_release,
        );
        if new_mode == LocalPvMode::Pv && st.mode != LocalPvMode::Pv {
            st.snap_vm(spec.v_set_pu);
            c_gg = Complex64::new(st.v_m * st.v_m, 0.0) * spec.y_gg.conj();
            c_gs = st.v_g * (spec.y_gs * v_s).conj();
            s_g = c_gg + c_gs;
            q_gen = s_g.im - q_fixed_eff;
        }
        st.mode = new_mode;
    }
    st.q_gen_pu = q_gen;

    let c_ss = Complex64::new(vm_s * vm_s, 0.0) * spec.y_ss.conj();
    let c_sg = v_s * (spec.y_sg * st.v_g).conj();
    let s_p = c_ss + c_sg;

    let inv_vg = st.inv_vm;
    let j_gs = [
        [c_gs.im, c_gs.re * inv_vs],
        [-c_gs.re, c_gs.im * inv_vs],
    ];
    let j_sg = [
        [c_sg.im, c_sg.re * inv_vg],
        [-c_sg.re, c_sg.im * inv_vg],
    ];
    let j_ss_dir = [
        [-c_sg.im, (s_p.re + c_ss.re) * inv_vs],
        [c_sg.re, (s_p.im + c_ss.im) * inv_vs],
    ];
    let f_p = s_g.re - p_eff;

    let (dj, df, db, eq_err, inact_err) = if st.mode == LocalPvMode::Pv {
        let j_pp = -c_gs.im;
        let inv_pp = if j_pp.abs() > MIN_PIVOT {
            1.0 / j_pp
        } else {
            1.0 / MIN_PIVOT.copysign(if j_pp == 0.0 { 1.0 } else { j_pp })
        };
        let l00 = inv_pp * j_gs[0][0];
        let l01 = inv_pp * j_gs[0][1];
        let if0 = inv_pp * f_p;
        let ida0 = inv_pp * spec.p_spec_pu;
        st.l_gs = [[l00, l01], [0.0, 0.0]];
        st.inv_fg = [if0, 0.0];
        st.inv_da = [ida0, 0.0];
        let dj = [
            [j_ss_dir[0][0] - j_sg[0][0] * l00, j_ss_dir[0][1] - j_sg[0][0] * l01],
            [j_ss_dir[1][0] - j_sg[1][0] * l00, j_ss_dir[1][1] - j_sg[1][0] * l01],
        ];
        let df = [-j_sg[0][0] * if0, -j_sg[1][0] * if0];
        let db = [j_sg[0][0] * ida0, j_sg[1][0] * ida0];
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
        let j_gg = [
            [-c_gs.im, (s_g.re + c_gg.re) * inv_vg],
            [c_gs.re, (s_g.im + c_gg.im) * inv_vg],
        ];
        let inv_gg = invert_2x2(j_gg);
        st.inv_fg = mat2_vec(inv_gg, [f_p, f_q]);
        st.inv_da = mat2_vec(inv_gg, [spec.p_spec_pu, spec.q_fixed_pu]);
        st.l_gs = mat2_mul(inv_gg, j_gs);
        let df_neg = mat2_vec(j_sg, st.inv_fg);
        let db = mat2_vec(j_sg, st.inv_da);
        let sub = mat2_mul(j_sg, st.l_gs);
        let dj = [
            [j_ss_dir[0][0] - sub[0][0], j_ss_dir[0][1] - sub[0][1]],
            [j_ss_dir[1][0] - sub[1][0], j_ss_dir[1][1] - sub[1][1]],
        ];
        let df = [-df_neg[0], -df_neg[1]];
        (dj, df, db, f_p.abs().max(f_q.abs()), 0.0)
    };

    let entry = PortStampEntry {
        host_perm_s: spec.host_perm_s,
        s_port: s_p,
        dj,
        df,
        db,
        kappa: 0.0,
        rq_eff: 0.0,
    };
    st.last_stamp = entry;
    (entry, eq_err, inact_err)
}

fn terminal_plant_pre_system(
    cfg: Res<QlimControlConfig>,
    mut ports: ResMut<PortStampTable>,
    mut state: ResMut<HostState>,
    mut q: Query<(&TerminalUnitSpec, &mut TerminalUnitState)>,
) {
    let classify_now = cfg.enable_local_qlim && cfg.qlim_active && !cfg.freeze_active_set;
    let alpha = state.loading_alpha;
    let mut extra = 0.0_f64;
    for (spec, mut st) in &mut q {
        let s = spec.host_perm_s;
        let v_s = state.v[s];
        let vm_s = state.v_m[s];
        let inv_vs = state.inv_vmag[s];
        let (entry, eq_err, inact_err) = condense_terminal_unit(
            spec,
            &mut st,
            v_s,
            vm_s,
            inv_vs,
            alpha,
            classify_now,
            classify_now,
            cfg.allow_pv_release,
            cfg.gamma_scale,
        );
        ports.accumulate(entry);
        extra = extra.max(eq_err).max(inact_err);
    }
    state.extra_mismatch = state.extra_mismatch.max(extra);
}

fn terminal_plant_damping_system(
    grid: Res<HostGrid>,
    border: Res<BorderTable>,
    mut state: ResMut<HostState>,
    mut q: Query<(&TerminalUnitSpec, &mut TerminalUnitState)>,
) {
    if state.mode != SolveMode::Newton || state.last_error.is_some() {
        return;
    }
    let d_alpha = state.d_alpha;
    let mut damp = state.damping;
    for (spec, mut st) in &mut q {
        let (dva_s, dvm_s) = host_bus_increment(&grid, &border, &state, spec.host_perm_s);
        let dva_g = -(st.inv_fg[0] + st.l_gs[0][0] * dva_s + st.l_gs[0][1] * dvm_s)
            + st.inv_da[0] * d_alpha;
        let dvm_g = -(st.inv_fg[1] + st.l_gs[1][0] * dva_s + st.l_gs[1][1] * dvm_s)
            + st.inv_da[1] * d_alpha;
        st.cached_dva = dva_g;
        st.cached_dvm = dvm_g;
        if st.v_m + damp * dvm_g < 0.1 {
            let allowed = (0.1 - st.v_m) / dvm_g;
            if allowed > 0.0 {
                damp = damp.min(0.5 * allowed);
            }
        }
    }
    state.damping = damp;
}

fn terminal_plant_post_system(
    state: Res<HostState>,
    mut q: Query<&mut TerminalUnitState>,
) {
    if state.mode != SolveMode::Newton || state.last_error.is_some() {
        return;
    }
    let damp = state.damping;
    for mut st in &mut q {
        let dva = damp * st.cached_dva;
        let dvm = damp * st.cached_dvm;
        st.apply_step(dva, dvm);
    }
}

fn terminal_plant_reset_system(mut q: Query<(&TerminalUnitSpec, &mut TerminalUnitState)>) {
    for (spec, mut st) in &mut q {
        *st = TerminalUnitState::from_spec(spec);
    }
}

/// Plugin enabling 1-port `d = 1` terminal-controlled GSU plant archetypes.
#[derive(Default)]
pub struct TerminalPlantPlugin;

impl Plugin for TerminalPlantPlugin {
    fn build(&self, app: &mut App) {
        if !app.is_plugin_added::<ConstraintSchedulePlugin>() {
            app.add_plugins(ConstraintSchedulePlugin);
        }
        app.add_systems(SolverReset, terminal_plant_reset_system);
        app.add_systems(SolverPre, terminal_plant_pre_system.in_set(PreSet::Condense1Port));
        app.add_systems(
            SolverPost,
            (
                terminal_plant_damping_system.in_set(PostSet::ComputeDamping),
                terminal_plant_post_system.in_set(PostSet::ApplyUpdates),
            ),
        );
    }
}

// ============================================================================
// Archetype 2: PoiRvcStarPlugin (1-to-m unit d = 1 POI-RVC star)
// ============================================================================

/// Immutable spec for one member generator bar inside a `PoiRvcStarSpec`.
#[derive(Clone, Copy, Debug)]
pub struct PoiRvcUnitSpec {
    pub orig_g: usize,
    pub bus_entity: Option<Entity>,
    pub y_gg: Complex64,
    pub y_gs: Complex64,
    pub y_sg: Complex64,
    pub y_ss: Complex64,
    pub p_spec_pu: f64,
    pub q_fixed_pu: f64,
    pub q_min_pu: f64,
    pub q_max_pu: f64,
    pub alpha: f64,
    pub q0_pu: f64,
    pub v_init: Complex64,
}

impl PoiRvcUnitSpec {
    #[inline]
    pub fn q_at_lambda(&self, lam: f64) -> f64 {
        (self.q0_pu + self.alpha * lam).clamp(self.q_min_pu, self.q_max_pu)
    }

    #[inline]
    pub fn is_unsaturated(&self, lam: f64, eps: f64) -> bool {
        let raw = self.q0_pu + self.alpha * lam;
        raw > self.q_min_pu + eps && raw < self.q_max_pu - eps
    }
}

/// Mutable state for one member generator bar inside a `PoiRvcStarState`.
#[derive(Clone, Copy, Debug)]
pub struct PoiRvcUnitState {
    pub v_a: f64,
    pub v_m: f64,
    pub v_g: Complex64,
    pub inv_vm: f64,
    pub is_unsat: bool,
    pub q_gen_pu: f64,
    pub l_gs: [[f64; 2]; 2],
    pub inv_fg: [f64; 2],
    pub inv_e2: [f64; 2],
    pub a_q_vec: [f64; 2],
    pub cached_dva: f64,
    pub cached_dvm: f64,
}

impl PoiRvcUnitState {
    pub fn from_spec(spec: &PoiRvcUnitSpec) -> Self {
        let v_a = spec.v_init.arg();
        let v_m = spec.v_init.norm().max(0.1);
        let v_g = Complex64::from_polar(v_m, v_a);
        Self {
            v_a,
            v_m,
            v_g,
            inv_vm: 1.0 / v_m,
            is_unsat: false,
            q_gen_pu: 0.0,
            l_gs: [[0.0; 2]; 2],
            inv_fg: [0.0; 2],
            inv_e2: [0.0; 2],
            a_q_vec: [0.0; 2],
            cached_dva: 0.0,
            cached_dvm: 0.0,
        }
    }

    #[inline]
    pub fn apply_step(&mut self, dva: f64, dvm: f64) {
        self.v_a += dva;
        self.v_m += dvm;
        self.v_g = Complex64::from_polar(self.v_m, self.v_a);
        self.inv_vm = 1.0 / self.v_m;
    }
}

/// Immutable spec component for one 1-to-m unit `d = 1` POI-RVC star attached to host PV bus `host_perm_s`.
#[derive(Component, Clone, Debug)]
pub struct PoiRvcStarSpec {
    pub rvc_group_idx: usize,
    pub host_perm_s: usize,
    pub orig_s: usize,
    pub v_set_pu: f64,
    pub lambda_min: f64,
    pub lambda_max: f64,
    pub b_scale: f64,
    pub units: Vec<PoiRvcUnitSpec>,
}

/// Mutable state component for one `PoiRvcStarSpec` entity.
#[derive(Component, Clone, Debug)]
pub struct PoiRvcStarState {
    pub(crate) rvc_mode: RemoteMode,
    pub rvc_lambda: f64,
    pub a_p: f64,
    pub a_q: f64,
    pub kappa: f64,
    pub rq_eff: f64,
    pub df_1: f64,
    pub dj_10: f64,
    pub d_lambda: f64,
    pub border_handle: Option<BorderHandle>,
    pub units: Vec<PoiRvcUnitState>,
}

impl PoiRvcStarState {
    pub fn from_spec(spec: &PoiRvcStarSpec) -> Self {
        let rvc_mode = if spec.lambda_min >= spec.lambda_max {
            RemoteMode::AtMax
        } else {
            RemoteMode::Regulating
        };
        let rvc_lambda = 0.0_f64.clamp(spec.lambda_min, spec.lambda_max);
        let units = spec.units.iter().map(PoiRvcUnitState::from_spec).collect();
        Self {
            rvc_mode,
            rvc_lambda,
            a_p: 0.0,
            a_q: 0.0,
            kappa: 0.0,
            rq_eff: 0.0,
            df_1: 0.0,
            dj_10: 0.0,
            d_lambda: 0.0,
            border_handle: None,
            units,
        }
    }
}

#[inline]
fn classify_poi_rvc(
    lam: f64,
    v_mag: f64,
    v_set_pu: f64,
    lambda_min: f64,
    lambda_max: f64,
    gamma: f64,
    prev_mode: RemoteMode,
    allow_release: bool,
) -> RemoteMode {
    if lambda_min >= lambda_max {
        return RemoteMode::AtMax;
    }
    let a = lam - lambda_max;
    let b = gamma * (v_mag - v_set_pu);
    let c = lam - lambda_min;
    let candidate = if b <= a {
        RemoteMode::AtMax
    } else if b >= c {
        RemoteMode::AtMin
    } else {
        RemoteMode::Regulating
    };
    if !allow_release && prev_mode != RemoteMode::Regulating && candidate == RemoteMode::Regulating
    {
        prev_mode
    } else {
        candidate
    }
}

fn poi_rvc_star_classify_snap_system(
    grid: Res<HostGrid>,
    cfg: Res<QlimControlConfig>,
    mut state: ResMut<HostState>,
    mut q: Query<(&PoiRvcStarSpec, &mut PoiRvcStarState)>,
) {
    if cfg.freeze_active_set {
        return;
    }
    let mut any_snapped = false;
    for (spec, mut st) in &mut q {
        let s = spec.host_perm_s;
        let prev = st.rvc_mode;
        let gamma = cfg.gamma_scale * spec.b_scale;
        let vm_s = state.v_m[s];
        let new_mode = classify_poi_rvc(
            st.rvc_lambda,
            vm_s,
            spec.v_set_pu,
            spec.lambda_min,
            spec.lambda_max,
            gamma,
            prev,
            cfg.allow_pv_release,
        );
        if new_mode != prev {
            match new_mode {
                RemoteMode::Regulating => {
                    let va_s = state.v_a[s];
                    state.set_bus_polar(s, spec.v_set_pu, va_s);
                    st.rvc_lambda = st.rvc_lambda.clamp(spec.lambda_min, spec.lambda_max);
                    any_snapped = true;
                }
                RemoteMode::AtMax => st.rvc_lambda = spec.lambda_max,
                RemoteMode::AtMin => st.rvc_lambda = spec.lambda_min,
            }
            st.rvc_mode = new_mode;
        }
    }
    if any_snapped {
        compute_grid_power_and_inv_vmag(&grid, &mut state);
    }
}

fn poi_rvc_star_pre_condense_system(
    mut ports: ResMut<PortStampTable>,
    mut state: ResMut<HostState>,
    mut q: Query<(&PoiRvcStarSpec, &mut PoiRvcStarState)>,
) {
    // Condense all star units and stamp Channel A (kappa only; rq_eff is finalized post-snap in EmitBorders).
    let mut extra = 0.0_f64;
    for (spec, mut st) in &mut q {
        let s = spec.host_perm_s;
        let v_s = state.v[s];
        let vm_s = state.v_m[s];
        let vm_s_sq = vm_s * vm_s;
        let inv_vs = state.inv_vmag[s];
        let lam = st.rvc_lambda;
        let regulating = st.rvc_mode == RemoteMode::Regulating;

        let mut s_port = Complex64::new(0.0, 0.0);
        let mut dj = [[0.0; 2]; 2];
        let mut df = [0.0; 2];
        let mut a_p = 0.0_f64;
        let mut a_q = 0.0_f64;
        let mut any_unsat = false;

        for (uspec, ust) in spec.units.iter().zip(st.units.iter_mut()) {
            let q_target = uspec.q_at_lambda(lam);
            ust.q_gen_pu = q_target;

            let c_gg = Complex64::new(ust.v_m * ust.v_m, 0.0) * uspec.y_gg.conj();
            let c_gs = ust.v_g * (uspec.y_gs * v_s).conj();
            let s_g = c_gg + c_gs;

            let c_ss = Complex64::new(vm_s_sq, 0.0) * uspec.y_ss.conj();
            let c_sg = v_s * (uspec.y_sg * ust.v_g).conj();
            let s_p = c_ss + c_sg;
            s_port += s_p;

            let inv_vg = ust.inv_vm;
            let j_gg = [
                [-c_gs.im, (s_g.re + c_gg.re) * inv_vg],
                [c_gs.re, (s_g.im + c_gg.im) * inv_vg],
            ];
            let j_gs = [
                [c_gs.im, c_gs.re * inv_vs],
                [-c_gs.re, c_gs.im * inv_vs],
            ];
            let j_sg = [
                [c_sg.im, c_sg.re * inv_vg],
                [-c_sg.re, c_sg.im * inv_vg],
            ];
            let j_ss_dir = [
                [-c_sg.im, (s_p.re + c_ss.re) * inv_vs],
                [c_sg.re, (s_p.im + c_ss.im) * inv_vs],
            ];

            let f_p = s_g.re - uspec.p_spec_pu;
            let f_q = (s_g.im - uspec.q_fixed_pu) - q_target;
            let inv_gg = invert_2x2(j_gg);
            ust.inv_fg = mat2_vec(inv_gg, [f_p, f_q]);
            ust.l_gs = mat2_mul(inv_gg, j_gs);
            ust.inv_e2 = [inv_gg[0][1], inv_gg[1][1]];
            ust.a_q_vec = mat2_vec(j_sg, ust.inv_e2);

            let df_neg = mat2_vec(j_sg, ust.inv_fg);
            df[0] -= df_neg[0];
            df[1] -= df_neg[1];
            let sub = mat2_mul(j_sg, ust.l_gs);
            dj[0][0] += j_ss_dir[0][0] - sub[0][0];
            dj[0][1] += j_ss_dir[0][1] - sub[0][1];
            dj[1][0] += j_ss_dir[1][0] - sub[1][0];
            dj[1][1] += j_ss_dir[1][1] - sub[1][1];

            if regulating && uspec.is_unsaturated(lam, 1e-12) {
                ust.is_unsat = true;
                a_p += uspec.alpha * ust.a_q_vec[0];
                a_q += uspec.alpha * ust.a_q_vec[1];
                any_unsat = true;
            } else {
                ust.is_unsat = false;
            }
            extra = extra.max(f_p.abs().max(f_q.abs()));
        }

        // Inward one-sided Clarke derivative when re-entering POI regulation from an endpoint.
        if regulating && !any_unsat {
            for (uspec, ust) in spec.units.iter().zip(st.units.iter_mut()) {
                let raw = uspec.q0_pu + uspec.alpha * lam;
                if raw >= uspec.q_min_pu - 1e-9 && raw <= uspec.q_max_pu + 1e-9 {
                    ust.is_unsat = true;
                    a_p += uspec.alpha * ust.a_q_vec[0];
                    a_q += uspec.alpha * ust.a_q_vec[1];
                }
            }
        }

        let kappa = if regulating && a_q.abs() > MIN_PIVOT {
            a_p / a_q
        } else {
            0.0
        };
        if regulating {
            extra = extra
                .max(lam - spec.lambda_max)
                .max(spec.lambda_min - lam);
        }

        st.a_p = a_p;
        st.a_q = a_q;
        st.kappa = kappa;
        st.rq_eff = 0.0;
        st.df_1 = df[1];
        st.dj_10 = dj[1][0];
        st.border_handle = None;

        ports.accumulate(PortStampEntry {
            host_perm_s: s,
            s_port,
            dj,
            df,
            db: [0.0, 0.0],
            kappa,
            rq_eff: 0.0,
        });
    }
    state.extra_mismatch = state.extra_mismatch.max(extra);
}

fn poi_rvc_star_register_border_system(
    mut border: ResMut<BorderTable>,
    mut q: Query<(&PoiRvcStarSpec, &mut PoiRvcStarState)>,
) {
    for (spec, mut st) in &mut q {
        if st.rvc_mode != RemoteMode::Regulating {
            st.border_handle = Some(border.alloc_port(Some(spec.host_perm_s)));
        } else {
            st.border_handle = None;
        }
    }
}

fn poi_rvc_star_emit_border_system(
    grid: Res<HostGrid>,
    mut ports: ResMut<PortStampTable>,
    mut border: ResMut<BorderTable>,
    mut state: ResMut<HostState>,
    mut q: Query<(&PoiRvcStarSpec, &mut PoiRvcStarState)>,
) {
    let alpha = state.loading_alpha;
    let mut extra = 0.0_f64;
    for (spec, mut st) in &mut q {
        let s = spec.host_perm_s;
        let s_inj_s = grid.effective_s_inj(s, alpha);
        let phys_res = state.s_calc_total[s].im - s_inj_s.im;
        let df1 = ports.get_by_host(s).map_or(0.0, |e| e.df[1]);
        if let Some(handle) = st.border_handle {
            // Saturated POI-RVC: emit single VM border port.
            extra = extra.max(phys_res.abs());
            emit_host_pv_border_pure(&grid, &ports, &mut border, &state, s, handle, phys_res + df1);
        } else {
            // Regulating POI-RVC: finalize post-snap rq_eff in both state and PortStampTable!
            let rq_eff = phys_res + df1;
            st.rq_eff = rq_eff;
            extra = extra.max(phys_res.abs());
            if let Some(entry) = ports.get_by_host_mut(s) {
                entry.rq_eff = rq_eff;
            }
        }
    }
    state.extra_mismatch = state.extra_mismatch.max(extra);
}

fn poi_rvc_star_damping_system(
    grid: Res<HostGrid>,
    ports: Res<PortStampTable>,
    border: Res<BorderTable>,
    mut state: ResMut<HostState>,
    mut q: Query<(&PoiRvcStarSpec, &mut PoiRvcStarState)>,
) {
    if state.mode != SolveMode::Newton || state.last_error.is_some() {
        return;
    }
    let n_active = grid.n_active();
    let y_cp = grid.y_host.col_offsets();
    let y_ri = grid.y_host.row_indices();
    let y_val = grid.y_host.values();
    let perm_to_vm = border.perm_to_vm_border();
    let mut damp = state.damping;

    for (spec, mut st) in &mut q {
        let s = spec.host_perm_s;
        // 1. Recover exact d_lambda for regulating POI-RVC stars.
        let d_lam = if st.rvc_mode == RemoteMode::Regulating && st.a_q.abs() > MIN_PIVOT {
            let start = y_cp[s];
            let pq_s = grid.j_pat.pq_ends[s];
            let active_s = grid.j_pat.active_ends[s];
            let ek = state.v[s].re;
            let fk = -state.v[s].im;
            let dj10_total = ports.get_by_host(s).map_or(st.dj_10, |e| e.dj[1][0]);

            let mut dq_dot_dx = 0.0_f64;
            for t in 0..pq_s {
                let p = start + t;
                let j = y_ri[p];
                let (j11, j21) = row_q_pair(y_val[grid.mirror[p]], ek, fk, state.v[j]);
                dq_dot_dx +=
                    j21 * state.dx_0[j] + (j11 * state.inv_vmag[j]) * state.dx_0[n_active + j];
            }
            for t in pq_s..active_s {
                let p = start + t;
                let j = y_ri[p];
                let (j11, j21) = row_q_pair(y_val[grid.mirror[p]], ek, fk, state.v[j]);
                let mut dq_dtheta = j21;
                if j == s {
                    dq_dtheta += state.s_calc_grid[s].re + dj10_total;
                }
                dq_dot_dx += dq_dtheta * state.dx_0[j];
                let b_col = perm_to_vm[j];
                if b_col != usize::MAX && j != s {
                    dq_dot_dx += (j11 * state.inv_vmag[j]) * state.du[b_col];
                }
            }
            -(st.rq_eff + dq_dot_dx) / st.a_q
        } else {
            0.0
        };
        st.d_lambda = d_lam;

        // 2. Backsolve star unit steps and tighten global positivity guard.
        let (dva_s, dvm_s) = host_bus_increment(&grid, &border, &state, s);
        for (uspec, ust) in spec.units.iter().zip(st.units.iter_mut()) {
            let dq = if ust.is_unsat { uspec.alpha * d_lam } else { 0.0 };
            let dva_g = -(ust.inv_fg[0] + ust.l_gs[0][0] * dva_s + ust.l_gs[0][1] * dvm_s)
                + ust.inv_e2[0] * dq;
            let dvm_g = -(ust.inv_fg[1] + ust.l_gs[1][0] * dva_s + ust.l_gs[1][1] * dvm_s)
                + ust.inv_e2[1] * dq;
            ust.cached_dva = dva_g;
            ust.cached_dvm = dvm_g;
            if ust.v_m + damp * dvm_g < 0.1 {
                let allowed = (0.1 - ust.v_m) / dvm_g;
                if allowed > 0.0 {
                    damp = damp.min(0.5 * allowed);
                }
            }
        }
    }
    state.damping = damp;
}

fn poi_rvc_star_post_system(
    state: Res<HostState>,
    mut q: Query<(&PoiRvcStarSpec, &mut PoiRvcStarState)>,
) {
    if state.mode != SolveMode::Newton || state.last_error.is_some() {
        return;
    }
    let damp = state.damping;
    for (spec, mut st) in &mut q {
        match st.rvc_mode {
            RemoteMode::Regulating => st.rvc_lambda += damp * st.d_lambda,
            RemoteMode::AtMax => st.rvc_lambda = spec.lambda_max,
            RemoteMode::AtMin => st.rvc_lambda = spec.lambda_min,
        }
        for ust in &mut st.units {
            let dva = damp * ust.cached_dva;
            let dvm = damp * ust.cached_dvm;
            ust.apply_step(dva, dvm);
        }
    }
}

fn poi_rvc_star_reset_system(
    mut state: ResMut<HostState>,
    mut q: Query<(&PoiRvcStarSpec, &mut PoiRvcStarState)>,
) {
    for (spec, mut st) in &mut q {
        *st = PoiRvcStarState::from_spec(spec);
        if st.rvc_mode == RemoteMode::Regulating {
            let s = spec.host_perm_s;
            let va = state.v_a[s];
            state.set_bus_polar(s, spec.v_set_pu, va);
        }
    }
}

/// Plugin enabling 1-to-m unit `d = 1` POI-RVC star archetypes.
#[derive(Default)]
pub struct PoiRvcStarPlugin;

impl Plugin for PoiRvcStarPlugin {
    fn build(&self, app: &mut App) {
        if !app.is_plugin_added::<ConstraintSchedulePlugin>() {
            app.add_plugins(ConstraintSchedulePlugin);
        }
        app.add_systems(SolverReset, poi_rvc_star_reset_system);
        app.add_systems(
            SolverPre,
            (
                poi_rvc_star_classify_snap_system.in_set(PreSet::FlushPluginCommands),
                poi_rvc_star_pre_condense_system.in_set(PreSet::Condense1Port),
                poi_rvc_star_register_border_system.in_set(PreSet::RegisterVmBorders),
                poi_rvc_star_emit_border_system.in_set(PreSet::EmitBorders),
            ),
        );
        app.add_systems(
            SolverPost,
            (
                poi_rvc_star_damping_system.in_set(PostSet::ComputeDamping),
                poi_rvc_star_post_system.in_set(PostSet::ApplyUpdates),
            ),
        );
    }
}

// ============================================================================
// Archetype 3: MeshedPvPlugin (on-demand Schur border for meshed host PV hubs)
// ============================================================================

/// Immutable spec component for one meshed host PV bus (`perm_bus in npq..n_active`).
#[derive(Component, Clone, Copy, Debug)]
pub struct MeshedPvSpec {
    pub(crate) local: LocalPvSpec,
    pub bus_entity: Option<Entity>,
}

/// Mutable state component for one `MeshedPvSpec` entity.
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
    if !cfg.freeze_active_set {
        for (spec, mut st) in &mut q {
            let s = spec.local.perm_bus;
            let q_gen = state.s_calc_total[s].im - alpha_load * spec.local.q_fixed_pu;
            let gamma = cfg.gamma_scale * spec.local.b_scale;
            let prev = st.mode;
            let vm_s = state.v_m[s];
            let new_mode = classify_local_pv(
                q_gen,
                vm_s,
                &spec.local,
                gamma,
                prev,
                cfg.allow_pv_release,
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
        compute_grid_power_and_inv_vmag(&grid, &mut state);
        // Re-condense only TerminalUnit entities sitting on PV buses if any host PV snapped.
        let n_active = grid.n_active();
        let npq = grid.npq;
        for (spec, mut ust) in &mut term_q {
            let s = spec.host_perm_s;
            if s >= npq && s < n_active {
                let v_s = state.v[s];
                let vm_s = state.v_m[s];
                let inv_vs = state.inv_vmag[s];
                let old_e = ust.last_stamp;
                let (new_e, eq_err, inact_err) = condense_terminal_unit(
                    spec,
                    &mut ust,
                    v_s,
                    vm_s,
                    inv_vs,
                    alpha_load,
                    true,
                    true,
                    cfg.allow_pv_release,
                    cfg.gamma_scale,
                );
                let delta = PortStampEntry {
                    host_perm_s: s,
                    s_port: new_e.s_port - old_e.s_port,
                    dj: [
                        [new_e.dj[0][0] - old_e.dj[0][0], new_e.dj[0][1] - old_e.dj[0][1]],
                        [new_e.dj[1][0] - old_e.dj[1][0], new_e.dj[1][1] - old_e.dj[1][1]],
                    ],
                    df: [new_e.df[0] - old_e.df[0], new_e.df[1] - old_e.df[1]],
                    db: [new_e.db[0] - old_e.db[0], new_e.db[1] - old_e.db[1]],
                    kappa: 0.0,
                    rq_eff: 0.0,
                };
                ports.accumulate(delta);
                state.extra_mismatch = state.extra_mismatch.max(eq_err).max(inact_err);
            }
        }
        {
            let s = state.as_mut();
            s.s_calc_total.copy_from_slice(&s.s_calc_grid);
        }
        for e in &ports.entries {
            state.s_calc_total[e.host_perm_s] += e.s_port;
        }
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
    state.extra_mismatch = state.extra_mismatch.max(inact_err);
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
        emit_host_pv_border_pure(&grid, &ports, &mut border, &state, s, handle, phys_res + df1);
    }
    state.extra_mismatch = state.extra_mismatch.max(extra);
}

fn meshed_pv_reset_system(mut q: Query<&mut MeshedPvState>) {
    for mut st in &mut q {
        *st = MeshedPvState::default();
    }
}

/// Plugin enabling on-demand Schur Q-limit enforcement on meshed host PV buses.
#[derive(Default)]
pub struct MeshedPvPlugin;

impl Plugin for MeshedPvPlugin {
    fn build(&self, app: &mut App) {
        if !app.is_plugin_added::<ConstraintSchedulePlugin>() {
            app.add_plugins(ConstraintSchedulePlugin);
        }
        app.add_systems(SolverReset, meshed_pv_reset_system);
        app.add_systems(
            SolverPre,
            (
                meshed_pv_register_border_system.in_set(PreSet::RegisterVmBorders),
                meshed_pv_emit_border_system.in_set(PreSet::EmitBorders),
            ),
        );
    }
}

// ============================================================================
// Archetype 4: RemoteRvcPlugin (cross-grid RVC + explicit CommandPipe)
// ============================================================================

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

/// Mutable state component for one `RemoteRvcSpec` entity.
#[derive(Component, Clone, Debug)]
pub struct RemoteRvcState {
    pub enabled: bool,
    pub v_set_pu: f64,
    pub lambda: f64,
    pub(crate) mode: RemoteMode,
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
            conflicting: false,
            border_handle: None,
        }
    }
}

fn remote_rvc_flush_commands_system(
    mut pipe: ResMut<RemoteRvcCommandPipe>,
    mut q: Query<(&RemoteRvcSpec, &mut RemoteRvcState)>,
) {
    if pipe.queue.is_empty() {
        return;
    }
    let cmds = std::mem::take(&mut pipe.queue);
    for cmd in cmds {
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
    mut ports: ResMut<PortStampTable>,
    q: Query<(&RemoteRvcSpec, &RemoteRvcState)>,
) {
    // Inject each member's current Q(lambda) via Channel A (s_port.im = -q_at(lambda))
    // so immutable HostGrid.s_base_pu NEVER mutates!
    for (spec, st) in &q {
        if !st.enabled {
            continue;
        }
        for m in &spec.group.members {
            ports.accumulate(PortStampEntry {
                host_perm_s: m.perm_bus,
                s_port: Complex64::new(0.0, -m.q_at(st.lambda)),
                dj: [[0.0; 2]; 2],
                df: [0.0; 2],
                db: [0.0; 2],
                kappa: 0.0,
                rq_eff: 0.0,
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
        let mut grp_view = spec.group.clone();
        grp_view.v_set_pu = st.v_set_pu;
        let target_perm = grp_view.target_perm_bus;
        let v_t = state.v[target_perm].norm();
        let gamma = cfg.gamma_scale * grp_view.b_scale;
        let (mode, res) = classify_remote_group(st.lambda, v_t, &grp_view, gamma);
        st.mode = mode;

        let err = match mode {
            RemoteMode::Regulating => (v_t - st.v_set_pu).abs().max(res.abs()),
            RemoteMode::AtMin | RemoteMode::AtMax => res.abs(),
        };
        extra = extra.max(err);

        let handle = border.alloc_port(None);
        st.border_handle = Some(handle);

        let mut u_col = Vec::new();
        fill_remote_u_col_sparse(&grp_view, mode, st.lambda, n_active, &mut u_col);

        let mut w_row = Vec::new();
        let mut c_row = Vec::new();
        match mode {
            RemoteMode::Regulating => {
                if target_perm < npq {
                    w_row.push((n_active + target_perm, gamma));
                } else if let Some(b_col) = border.vm_border_of(target_perm) {
                    c_row.push((b_col, gamma));
                }
            }
            RemoteMode::AtMin | RemoteMode::AtMax => {
                c_row.push((handle.0, 1.0));
            }
        }

        let port = border.port_mut(handle);
        port.u_col = u_col;
        port.w_row = w_row;
        port.c_row = c_row;
        port.phi = res;
    }
    state.extra_mismatch = state.extra_mismatch.max(extra);
}

fn remote_rvc_post_system(
    state: Res<HostState>,
    mut q: Query<(&RemoteRvcSpec, &mut RemoteRvcState)>,
) {
    if state.mode != SolveMode::Newton || state.last_error.is_some() {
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
        let d_lam = state.du[handle.0];
        st.lambda += damp * d_lam;
        match st.mode {
            RemoteMode::AtMin => st.lambda = spec.group.lambda_min,
            RemoteMode::AtMax => st.lambda = spec.group.lambda_max,
            RemoteMode::Regulating => {}
        }
    }
}

fn remote_rvc_reset_system(mut q: Query<(&RemoteRvcSpec, &mut RemoteRvcState)>) {
    for (spec, mut st) in &mut q {
        let enabled = st.enabled;
        let v_set = st.v_set_pu;
        *st = RemoteRvcState::from_spec(spec);
        st.enabled = enabled;
        st.v_set_pu = v_set;
    }
}

/// Plugin enabling genuine cross-grid remote voltage control via `BorderTable`.
#[derive(Default)]
pub struct RemoteRvcPlugin;

impl Plugin for RemoteRvcPlugin {
    fn build(&self, app: &mut App) {
        if !app.is_plugin_added::<ConstraintSchedulePlugin>() {
            app.add_plugins(ConstraintSchedulePlugin);
        }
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

// ============================================================================
// Decoupled ECS post-processing & state reset helpers
// ============================================================================

/// Reset all archetype constraint states in `world` before a fresh solve.
pub fn reset_all_constraint_states(world: &mut World) {
    if let Some(mut cfg) = world.get_resource_mut::<QlimControlConfig>() {
        cfg.reset_for_solve();
    }
    {
        let mut q = world.query::<(&TerminalUnitSpec, &mut TerminalUnitState)>();
        for (spec, mut st) in q.iter_mut(world) {
            *st = TerminalUnitState::from_spec(spec);
        }
    }
    // Reset PoiRvcStar states and initialize regulating POI host bus voltages to v_set_pu.
    let mut poi_snaps: Vec<(usize, f64)> = Vec::new();
    {
        let mut q = world.query::<(&PoiRvcStarSpec, &mut PoiRvcStarState)>();
        for (spec, mut st) in q.iter_mut(world) {
            *st = PoiRvcStarState::from_spec(spec);
            if st.rvc_mode == RemoteMode::Regulating {
                poi_snaps.push((spec.host_perm_s, spec.v_set_pu));
            }
        }
    }
    if !poi_snaps.is_empty() {
        let mut state = world.resource_mut::<HostState>();
        for (s, v_set) in poi_snaps {
            let va = state.v[s].arg();
            state.v[s] = Complex64::from_polar(v_set, va);
            state.inv_vmag[s] = 1.0 / v_set;
        }
    }
    {
        let mut q = world.query::<&mut MeshedPvState>();
        for mut st in q.iter_mut(world) {
            *st = MeshedPvState::default();
        }
    }
    {
        let mut q = world.query::<(&RemoteRvcSpec, &mut RemoteRvcState)>();
        for (spec, mut st) in q.iter_mut(world) {
            let enabled = st.enabled;
            let v_set = st.v_set_pu;
            *st = RemoteRvcState::from_spec(spec);
            st.enabled = enabled;
            st.v_set_pu = v_set;
        }
    }
}

/// Reconstruct the full-grid voltage vector (host buses + all condensed small-mesh internal buses).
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

/// Collect full-grid per-bus Q-limit status vector (`BusQStatus`) directly via ECS queries.
pub fn collect_bus_status(world: &mut World) -> Vec<BusQStatus> {
    let (n_orig, slack_origs) = {
        let grid = world.resource::<HostGrid>();
        let n_active = grid.n_active();
        let slacks: Vec<usize> = grid.perm_to_orig[n_active..].to_vec();
        (grid.n_orig_buses, slacks)
    };
    let mut status = vec![BusQStatus::Pq; n_orig];
    for orig in slack_origs {
        if orig < n_orig {
            status[orig] = BusQStatus::Slack;
        }
    }
    {
        let mut q = world.query::<(&MeshedPvSpec, &MeshedPvState)>();
        for (spec, st) in q.iter(world) {
            status[spec.local.orig_bus] = match st.mode {
                LocalPvMode::Pv => BusQStatus::Pv,
                LocalPvMode::QMax => BusQStatus::QMax,
                LocalPvMode::QMin => BusQStatus::QMin,
            };
        }
    }
    {
        let mut q = world.query::<(&TerminalUnitSpec, &TerminalUnitState)>();
        for (spec, st) in q.iter(world) {
            status[spec.orig_g] = match st.mode {
                LocalPvMode::Pv => BusQStatus::Pv,
                LocalPvMode::QMax => BusQStatus::QMax,
                LocalPvMode::QMin => BusQStatus::QMin,
            };
        }
    }
    {
        let mut q = world.query::<&PoiRvcStarSpec>();
        for spec in q.iter(world) {
            for u in &spec.units {
                status[u.orig_g] = BusQStatus::RemoteControlledGen;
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
    let v_host = world.resource::<HostState>().v.clone();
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
    {
        let mut q = world.query::<(&PoiRvcStarSpec, &PoiRvcStarState)>();
        for (spec, st) in q.iter(world) {
            if spec.rvc_group_idx >= total_groups {
                continue;
            }
            let status = match st.rvc_mode {
                RemoteMode::Regulating => RemoteGroupStatus::Regulating,
                RemoteMode::AtMin => RemoteGroupStatus::AllAtQMin,
                RemoteMode::AtMax => RemoteGroupStatus::AllAtQMax,
            };
            results[spec.rvc_group_idx] = RemoteGroupResult {
                target_bus_index: spec.orig_s,
                v_set_pu: spec.v_set_pu,
                v_actual_pu: v_host[spec.host_perm_s].norm(),
                lambda: st.rvc_lambda,
                status,
                member_q_pu: spec
                    .units
                    .iter()
                    .zip(st.units.iter())
                    .map(|(u, us)| (u.orig_g, us.q_gen_pu))
                    .collect(),
            };
        }
    }
    {
        let mut q = world.query::<(&RemoteRvcSpec, &RemoteRvcState)>();
        for (spec, st) in q.iter(world) {
            if spec.rvc_group_idx >= total_groups {
                continue;
            }
            let status = if st.conflicting {
                RemoteGroupStatus::Conflicting
            } else {
                match st.mode {
                    RemoteMode::Regulating => RemoteGroupStatus::Regulating,
                    RemoteMode::AtMin => RemoteGroupStatus::AllAtQMin,
                    RemoteMode::AtMax => RemoteGroupStatus::AllAtQMax,
                }
            };
            results[spec.rvc_group_idx] = RemoteGroupResult {
                target_bus_index: spec.group.target_orig_bus,
                v_set_pu: st.v_set_pu,
                v_actual_pu: v_host[spec.group.target_perm_bus].norm(),
                lambda: st.lambda,
                status,
                member_q_pu: spec
                    .group
                    .members
                    .iter()
                    .map(|m| (m.orig_bus, m.q_at(st.lambda)))
                    .collect(),
            };
        }
    }
    results
}

#[inline]
fn invert_2x2(m: [[f64; 2]; 2]) -> [[f64; 2]; 2] {
    let det = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    let inv_det = if det.abs() > MIN_PIVOT {
        1.0 / det
    } else {
        1.0 / MIN_PIVOT.copysign(if det == 0.0 { 1.0 } else { det })
    };
    [
        [m[1][1] * inv_det, -m[0][1] * inv_det],
        [-m[1][0] * inv_det, m[0][0] * inv_det],
    ]
}

#[inline]
fn mat2_vec(m: [[f64; 2]; 2], v: [f64; 2]) -> [f64; 2] {
    [
        m[0][0] * v[0] + m[0][1] * v[1],
        m[1][0] * v[0] + m[1][1] * v[1],
    ]
}

#[inline]
fn mat2_mul(a: [[f64; 2]; 2], b: [[f64; 2]; 2]) -> [[f64; 2]; 2] {
    [
        [
            a[0][0] * b[0][0] + a[0][1] * b[1][0],
            a[0][0] * b[0][1] + a[0][1] * b[1][1],
        ],
        [
            a[1][0] * b[0][0] + a[1][1] * b[1][0],
            a[1][0] * b[0][1] + a[1][1] * b[1][1],
        ],
    ]
}
