//! Archetype 2: 1-to-m unit `d = 1` POI-RVC star plants (`PoiRvcStarPlugin`).
//!
//! While regulating, condenses all star units into Channel A (`PortStampTable`) with
//! exact zero-fill-in row-`P_s` elimination (`kappa = a_P / a_Q`, 0 Schur ports).
//! Only when all star units saturate does it allocate a single VM border port in Channel B.

use bevy_app::{App, Plugin};
use bevy_ecs::prelude::*;
use num_complex::Complex64;

use crate::qlim::kernels::RemoteMode;

use super::{
    super::{
        contract::{
            BorderHandle, BorderTable, HostGrid, HostState, PortStampEntry, PortStampTable,
            PostSet, PreSet, SolveMode, SolverPost, SolverPre, SolverReset,
            register_checkpoint_component,
        },
        kernel::compute_grid_power_and_inv_vmag,
        math::{
            MIN_PIVOT, TwoPortAdmittance, classify_scalar_rvc, invert_2x2, mat2_mul, mat2_vec,
            row_q_pair, tighten_vm_damping,
        },
    },
    ConstraintSchedulePlugin, QlimControlConfig, emit_host_pv_border_pure, host_bus_increment,
};

/// Immutable spec for one member generator bar inside a [`PoiRvcStarSpec`].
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
    pub fn admittance(&self) -> TwoPortAdmittance {
        TwoPortAdmittance {
            y_gg: self.y_gg,
            y_gs: self.y_gs,
            y_sg: self.y_sg,
            y_ss: self.y_ss,
        }
    }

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

/// Mutable state for one member generator bar inside a [`PoiRvcStarState`].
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
    pub inv_da: [f64; 2],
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
            inv_da: [0.0; 2],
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
        let (sin, cos) = self.v_a.sin_cos();
        self.v_g = Complex64::new(self.v_m * cos, self.v_m * sin);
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

/// Mutable state component for one [`PoiRvcStarSpec`] entity.
#[derive(Component, Clone, Debug)]
pub struct PoiRvcStarState {
    pub(crate) rvc_mode: RemoteMode,
    pub rvc_lambda: f64,
    pub a_p: f64,
    pub a_q: f64,
    pub kappa: f64,
    pub rq_eff: f64,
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
            dj_10: 0.0,
            d_lambda: 0.0,
            border_handle: None,
            units,
        }
    }
}

fn poi_rvc_reset_system(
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

fn poi_rvc_classify_snap_system(
    grid: Res<HostGrid>,
    cfg: Res<QlimControlConfig>,
    mut state: ResMut<HostState>,
    mut q: Query<(&PoiRvcStarSpec, &mut PoiRvcStarState)>,
) {
    if cfg.purpose.is_frozen_branch() {
        return;
    }
    let mut any_snapped = false;
    for (spec, mut st) in &mut q {
        let s = spec.host_perm_s;
        let prev = st.rvc_mode;
        let (new_mode, _) = classify_scalar_rvc(
            st.rvc_lambda,
            state.v_m[s],
            spec.v_set_pu,
            spec.lambda_min,
            spec.lambda_max,
            cfg.gamma_scale * spec.b_scale,
            prev,
            cfg.allows_release(),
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

fn poi_rvc_pre_condense_system(
    cfg: Res<QlimControlConfig>,
    mut ports: ResMut<PortStampTable>,
    mut state: ResMut<HostState>,
    mut q: Query<(&PoiRvcStarSpec, &mut PoiRvcStarState)>,
) {
    let mut extra = 0.0_f64;
    for (spec, mut st) in &mut q {
        let s = spec.host_perm_s;
        let v_s = state.v[s];
        let vm_s = state.v_m[s];
        let inv_vs = state.inv_vmag[s];
        let lam = st.rvc_lambda;
        let regulating = st.rvc_mode == RemoteMode::Regulating;

        let mut s_port = Complex64::new(0.0, 0.0);
        let mut dj = [[0.0; 2]; 2];
        let mut df = [0.0; 2];
        let mut db = [0.0; 2];
        let mut a_p = 0.0_f64;
        let mut a_q = 0.0_f64;
        let mut any_unsat = false;

        for (uspec, ust) in spec.units.iter().zip(st.units.iter_mut()) {
            let frozen = cfg.purpose.is_frozen_branch();
            let q_target = if frozen && regulating && ust.is_unsat {
                uspec.q0_pu + uspec.alpha * lam
            } else if frozen {
                ust.q_gen_pu
            } else {
                uspec.q_at_lambda(lam)
            };
            ust.q_gen_pu = q_target;

            let lin = uspec
                .admittance()
                .linearize(ust.v_g, ust.v_m, ust.inv_vm, v_s, vm_s, inv_vs);
            s_port += lin.s_s;

            let f_p = lin.s_g.re - state.loading_alpha * uspec.p_spec_pu;
            let f_q = (lin.s_g.im - state.loading_alpha * uspec.q_fixed_pu) - q_target;
            let inv_gg = invert_2x2(lin.j_gg);
            ust.inv_fg = mat2_vec(inv_gg, [f_p, f_q]);
            // F_g,alpha = -[P_spec, Q_fixed]. The independent RVC command is unscaled.
            ust.inv_da = mat2_vec(inv_gg, [uspec.p_spec_pu, uspec.q_fixed_pu]);
            let b = mat2_vec(lin.j_sg, ust.inv_da);
            db[0] += b[0];
            db[1] += b[1];
            ust.l_gs = mat2_mul(inv_gg, lin.j_gs);
            ust.inv_e2 = [inv_gg[0][1], inv_gg[1][1]];
            ust.a_q_vec = mat2_vec(lin.j_sg, ust.inv_e2);

            let df_neg = mat2_vec(lin.j_sg, ust.inv_fg);
            df[0] -= df_neg[0];
            df[1] -= df_neg[1];
            let sub = mat2_mul(lin.j_sg, ust.l_gs);
            dj[0][0] += lin.j_ss_dir[0][0] - sub[0][0];
            dj[0][1] += lin.j_ss_dir[0][1] - sub[0][1];
            dj[1][0] += lin.j_ss_dir[1][0] - sub[1][0];
            dj[1][1] += lin.j_ss_dir[1][1] - sub[1][1];

            let unsaturated = if frozen {
                ust.is_unsat
            } else {
                uspec.is_unsaturated(lam, 0.)
            };
            if regulating && unsaturated {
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
        if cfg.purpose.allows_reclassify() && regulating && !any_unsat {
            for (uspec, ust) in spec.units.iter().zip(st.units.iter_mut()) {
                let raw = uspec.q0_pu + uspec.alpha * lam;
                if raw >= uspec.q_min_pu && raw <= uspec.q_max_pu {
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
        if regulating && cfg.purpose.allows_reclassify() {
            extra = extra.max(lam - spec.lambda_max).max(spec.lambda_min - lam);
        }

        st.a_p = a_p;
        st.a_q = a_q;
        st.kappa = kappa;
        st.rq_eff = 0.0;
        st.dj_10 = dj[1][0];
        st.border_handle = None;

        ports.accumulate(PortStampEntry {
            host_perm_s: s,
            s_port,
            dj,
            df,
            db,
            kappa,
            rq_eff: 0.0,
        });
    }
    state.extra_mismatch = state.extra_mismatch.max(extra);
}

fn poi_rvc_register_border_system(
    mut border: ResMut<BorderTable>,
    mut q: Query<(&PoiRvcStarSpec, &mut PoiRvcStarState)>,
) {
    for (spec, mut st) in &mut q {
        st.border_handle = (st.rvc_mode != RemoteMode::Regulating)
            .then(|| border.alloc_port(Some(spec.host_perm_s)));
    }
}

fn poi_rvc_emit_border_system(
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
        let phys_res = state.s_calc_total[s].im - grid.effective_s_inj(s, alpha).im;
        let df1 = ports.get_by_host(s).map_or(0.0, |e| e.df[1]);
        extra = extra.max(phys_res.abs());
        if let Some(handle) = st.border_handle {
            emit_host_pv_border_pure(
                &grid,
                &ports,
                &mut border,
                &state,
                s,
                handle,
                phys_res + df1,
            );
        } else {
            let rq_eff = phys_res + df1;
            st.rq_eff = rq_eff;
            if let Some(entry) = ports.get_by_host_mut(s) {
                entry.rq_eff = rq_eff;
            }
        }
    }
    state.extra_mismatch = state.extra_mismatch.max(extra);
}

/// Recover exact `d_lambda` for a regulating POI-RVC star from the solved host step `(dx_0, du)`.
fn recover_poi_dlambda(
    grid: &HostGrid,
    ports: &PortStampTable,
    border: &BorderTable,
    state: &HostState,
    st: &PoiRvcStarState,
    s: usize,
) -> f64 {
    let n_active = grid.n_active();
    let y_cp = grid.y_host.col_offsets();
    let y_ri = grid.y_host.row_indices();
    let y_val = grid.y_host.values();
    let perm_to_vm = border.perm_to_vm_border();
    let start = y_cp[s];
    let pq_s = grid.j_pat.pq_ends[s];
    let active_s = grid.j_pat.active_ends[s];
    let ek = state.v[s].re;
    let fk = -state.v[s].im;
    let dj10 = ports.get_by_host(s).map_or(st.dj_10, |e| e.dj[1][0]);

    let mut dq_dot_dx = 0.0_f64;
    for t in 0..pq_s {
        let p = start + t;
        let j = y_ri[p];
        let (j11, j21) = row_q_pair(y_val[grid.mirror[p]], ek, fk, state.v[j]);
        dq_dot_dx += j21 * state.dx_0[j] + (j11 * state.inv_vmag[j]) * state.dx_0[n_active + j];
    }
    for t in pq_s..active_s {
        let p = start + t;
        let j = y_ri[p];
        let (j11, j21) = row_q_pair(y_val[grid.mirror[p]], ek, fk, state.v[j]);
        let mut dq_dtheta = j21;
        if j == s {
            dq_dtheta += state.s_calc_grid[s].re + dj10;
        }
        dq_dot_dx += dq_dtheta * state.dx_0[j];
        let b_col = perm_to_vm[j];
        if b_col != usize::MAX && j != s {
            dq_dot_dx += (j11 * state.inv_vmag[j]) * state.du[b_col];
        }
    }
    if let Some(h) = border.vm_border_of(s) {
        let diag = -grid
            .y_host
            .get_entry(s, s)
            .map_or(0., |y| y.into_value().im)
            * state.v_m[s]
            + state.s_calc_grid[s].im * state.inv_vmag[s]
            + ports.get_by_host(s).map_or(0., |e| e.dj[1][1]);
        dq_dot_dx += diag * state.du[h];
    }
    let rq = if state.mode == SolveMode::Tangent {
        0.0
    } else {
        st.rq_eff
    };
    let b_q = -grid.s_dir_pu[s].im + ports.get_by_host(s).map_or(0.0, |e| e.db[1]);
    -(rq + dq_dot_dx + b_q * state.d_alpha) / st.a_q
}

fn poi_rvc_damping_system(
    events: Option<Res<crate::kron_ecs::EventTable>>,
    grid: Res<HostGrid>,
    ports: Res<PortStampTable>,
    border: Res<BorderTable>,
    mut state: ResMut<HostState>,
    mut q: Query<(Entity, &PoiRvcStarSpec, &mut PoiRvcStarState)>,
) {
    if !state.is_step_apply_mode() {
        return;
    }
    let is_tangent = state.mode == SolveMode::Tangent;
    let mut damp = state.damping;
    for (entity, spec, mut st) in &mut q {
        let s = spec.host_perm_s;
        let recover = |idx| {
            events
                .as_ref()
                .and_then(|t| {
                    t.recovery
                        .iter()
                        .find(|(id, _)| id.entity == entity && id.member == idx)
                })
                .map_or([0.; 2], |(_, x)| *x)
        };
        let mut d_lam = if st.rvc_mode == RemoteMode::Regulating && st.a_q.abs() > MIN_PIVOT {
            recover_poi_dlambda(&grid, &ports, &border, &state, &st, s)
        } else {
            0.0
        };
        let inward = st.rvc_mode != RemoteMode::Regulating && is_tangent;
        if is_tangent {
            d_lam += recover(0)[0];
            for k in 0..st.units.len() {
                d_lam += recover(k + 1)[0];
            }
        }
        st.d_lambda = d_lam;

        let (dva_s, dvm_s) = host_bus_increment(&grid, &border, &state, s);
        let lam = st.rvc_lambda;
        for (k, (uspec, ust)) in spec.units.iter().zip(st.units.iter_mut()).enumerate() {
            let raw = uspec.q0_pu + uspec.alpha * lam;
            let dq = recover(k + 1)[1]
                + if ust.is_unsat || (inward && raw >= uspec.q_min_pu && raw <= uspec.q_max_pu) {
                    uspec.alpha * d_lam
                } else {
                    0.0
                };
            let fg = if is_tangent { [0.0, 0.0] } else { ust.inv_fg };
            let dva_g = -(fg[0] + ust.l_gs[0][0] * dva_s + ust.l_gs[0][1] * dvm_s)
                + ust.inv_e2[0] * dq
                + ust.inv_da[0] * state.d_alpha;
            let dvm_g = -(fg[1] + ust.l_gs[1][0] * dva_s + ust.l_gs[1][1] * dvm_s)
                + ust.inv_e2[1] * dq
                + ust.inv_da[1] * state.d_alpha;
            ust.cached_dva = dva_g;
            ust.cached_dvm = dvm_g;
            if !is_tangent {
                damp = tighten_vm_damping(damp, ust.v_m, dvm_g, 0.1, None);
            }
        }
    }
    if !is_tangent {
        state.damping = damp;
    }
}

fn poi_rvc_post_system(
    state: Res<HostState>,
    mut q: Query<(&PoiRvcStarSpec, &mut PoiRvcStarState)>,
) {
    if !state.is_step_apply_mode() {
        return;
    }
    let damp = state.damping;
    for (spec, mut st) in &mut q {
        if state.mode == SolveMode::Tangent {
            st.rvc_lambda += damp * st.d_lambda;
        } else {
            match st.rvc_mode {
                RemoteMode::Regulating => st.rvc_lambda += damp * st.d_lambda,
                RemoteMode::AtMax => st.rvc_lambda = spec.lambda_max,
                RemoteMode::AtMin => st.rvc_lambda = spec.lambda_min,
            }
        }
        for ust in &mut st.units {
            let dva = damp * ust.cached_dva;
            let dvm = damp * ust.cached_dvm;
            ust.apply_step(dva, dvm);
        }
    }
}

/// Plugin enabling 1-to-m unit `d = 1` POI-RVC star archetypes.
#[derive(Default)]
pub struct PoiRvcStarPlugin;

impl Plugin for PoiRvcStarPlugin {
    fn build(&self, app: &mut App) {
        crate::kron_ecs::nonsmooth_cpf::events::poi_events(app);
        if !app.is_plugin_added::<ConstraintSchedulePlugin>() {
            app.add_plugins(ConstraintSchedulePlugin);
        }
        register_checkpoint_component::<PoiRvcStarState>(app);
        app.add_systems(SolverReset, poi_rvc_reset_system);
        app.add_systems(
            SolverPre,
            (
                poi_rvc_classify_snap_system.in_set(PreSet::FlushPluginCommands),
                poi_rvc_pre_condense_system.in_set(PreSet::Condense1Port),
                poi_rvc_register_border_system.in_set(PreSet::RegisterVmBorders),
                poi_rvc_emit_border_system.in_set(PreSet::EmitBorders),
            ),
        );
        app.add_systems(
            SolverPost,
            (
                poi_rvc_damping_system.in_set(PostSet::ComputeDamping),
                poi_rvc_post_system.in_set(PostSet::ApplyUpdates),
            ),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::basic::jacobian_cache::JacobianCache;
    use bevy_ecs::system::RunSystemOnce;
    use nalgebra::{Matrix3, Vector3};

    #[test]
    fn loading_tangent_matches_uncondensed_star_and_quadratic_predictor() {
        let y = Complex64::new(1., -9.);
        let v = Complex64::from_polar(1.03, 0.06);
        let adm = TwoPortAdmittance {
            y_gg: y,
            y_gs: -y,
            y_sg: -y,
            y_ss: y,
        };
        let flow = |vg: Complex64| {
            adm.linearize(
                vg,
                vg.norm(),
                vg.norm().recip(),
                Complex64::new(1., 0.),
                1.,
                1.,
            )
        };
        let lin = flow(v);
        let alpha = 1.35;
        let q0 = 0.09;
        let p = lin.s_g.re / alpha;
        let q = (lin.s_g.im - q0) / alpha;
        let q_dir = lin.s_s.im / alpha;
        let spec = PoiRvcStarSpec {
            rvc_group_idx: 0,
            host_perm_s: 0,
            orig_s: 0,
            v_set_pu: 1.,
            lambda_min: -2.,
            lambda_max: 2.,
            b_scale: 9.,
            units: vec![PoiRvcUnitSpec {
                orig_g: 1,
                bus_entity: None,
                y_gg: y,
                y_gs: -y,
                y_sg: -y,
                y_ss: y,
                p_spec_pu: p,
                q_fixed_pu: q,
                q_min_pu: -3.,
                q_max_pu: 3.,
                alpha: 1.,
                q0_pu: q0,
                v_init: v,
            }],
        };
        let mut grid = HostGrid::empty(1, 100.);
        grid.n_host = 1;
        grid.npv = 1;
        grid.v_init = vec![Complex64::new(1., 0.)];
        grid.s_dir_pu = vec![Complex64::new(0., q_dir)];
        grid.y_host = nalgebra_sparse::CscMatrix::try_from_csc_data(
            1,
            1,
            vec![0, 1],
            vec![0],
            vec![Complex64::default()],
        )
        .unwrap();
        grid.mirror = vec![0];
        grid.j_pat = JacobianCache::build_from_permuted(&[0, 1], &[0], 1, 0);
        let mut state = HostState::from_grid(&grid);
        state.loading_alpha = alpha;
        state.mode = SolveMode::Tangent;
        state.d_alpha = 1.;
        let mut w = World::new();
        w.insert_resource(grid);
        w.insert_resource(QlimControlConfig::default());
        w.insert_resource(state);
        w.insert_resource(PortStampTable::new(1));
        w.insert_resource(BorderTable::new(1));
        let id = w.spawn((PoiRvcStarState::from_spec(&spec), spec)).id();
        w.run_system_once(poi_rvc_pre_condense_system).unwrap();
        assert!(w.resource::<HostState>().extra_mismatch < 1e-13);
        w.run_system_once(poi_rvc_damping_system).unwrap();
        let st = w.get::<PoiRvcStarState>(id).unwrap();
        let u = st.units[0];
        let j = lin.j_gg;
        let r = lin.j_sg;
        let full = Matrix3::new(
            j[0][0], j[0][1], 0., j[1][0], j[1][1], -1., r[1][0], r[1][1], 0.,
        );
        let exact = full.lu().solve(&Vector3::new(p, q, q_dir)).unwrap();
        let dx = Vector3::new(u.cached_dva, u.cached_dvm, st.d_lambda);
        assert!((exact - dx).norm() < 1e-12);
        let stamp = w.resource::<PortStampTable>().get_by_host(0).unwrap();
        let dp = stamp.db[0] + st.a_p * st.d_lambda;
        assert!((dp - r[0][0] * exact[0] - r[0][1] * exact[1]).abs() < 1e-12);
        let residual = |h: f64| {
            let l = flow(Complex64::from_polar(u.v_m + h * dx[1], u.v_a + h * dx[0]));
            let fg = l.s_g - Complex64::new((alpha + h) * p, (alpha + h) * q + q0 + h * dx[2]);
            let fs = l.s_s - lin.s_s - h * Complex64::new(dp, q_dir);
            fg.norm().max(fs.norm())
        };
        let ratio = residual(0.01) / residual(0.005);
        println!("POI-RVC alpha={alpha}, residual ratio={ratio:.8}");
        assert!((ratio - 4.).abs() < 0.01, "ratio={ratio}");
    }
}
