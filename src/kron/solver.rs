//! Single-loop Dual-Kron Semismooth Newton solver engine.
//!
//! Cache-compact hot loop:
//! - Zero 65k plant scratch arrays (state lives strictly on `PlantMesh::ports` & `PlantMesh::units`);
//! - Single-pass plant evaluation per iteration (only re-evaluating the handful of ports whose
//!   host PV snapped or whose `PoiRvc` mode flipped);
//! - Full support for 1-to-m unit `PoiRvc` star plants (0 global Schur ports while regulating!).

use std::time::Instant;

use bevy_ecs::prelude::Resource;
use nalgebra::DVector;
use num_complex::Complex64;

use crate::{
    basic::{
        jacobian_cache::JacobianCache,
        newtonpf::{csc_matvec_and_scalc, fill_f_from_scalc},
        solver::Solve,
    },
    qlim::{
        kernels::{LocalPvMode, RemoteMode, classify_local_pv, classify_remote_group},
        model::{BusQStatus, QlimTimings, RemoteGroupResult, RemoteGroupStatus},
    },
};

use super::{
    assemble::{assemble_host_jacobian, recover_poi_rvc_dlambda},
    mesh::{HostMesh, HostPvRole, KronMesh, KronOptions, KronReport, UnitControlKind},
    plant::{
        PlantPortState, PlantUnitState, backsolve_unit_step, classify_poi_rvc,
        eval_and_condense_port,
    },
    schur::{OutwardBorder, SchurScratch, solve_outward_schur},
};

#[inline]
fn host_bus_step(
    host: &HostMesh,
    f0: &[f64],
    border: &OutwardBorder,
    delta_u: &[f64],
    s: usize,
) -> (f64, f64) {
    let n_active = host.n_active();
    if s >= n_active {
        return (0.0, 0.0);
    }
    let dva_s = f0[s];
    let dvm_s = if s < host.npq {
        f0[n_active + s]
    } else {
        let b_idx = border.perm_to_local_border[s];
        if b_idx != usize::MAX {
            delta_u[b_idx]
        } else {
            0.0
        }
    };
    (dva_s, dvm_s)
}

/// Isolated numerical workspace owned by the Kron SubApp.
/// Symbolic factorization of `J_host` is built ONCE and reused across all solves.
#[derive(Resource)]
pub struct KronWorkspace<S: Solve> {
    j_pat: JacobianCache,
    j_values: Vec<f64>,
    ibus: Vec<Complex64>,
    s_calc_grid: Vec<Complex64>,
    s_calc_total: Vec<Complex64>,
    s_eff: Vec<Complex64>,
    f0: Vec<f64>,
    v: Vec<Complex64>,
    v_m: Vec<f64>,
    v_a: Vec<f64>,
    inv_vmag: Vec<f64>,
    /// Flat per-unit runtime states (`len == PlantMesh::units.len()`).
    unit_states: Vec<PlantUnitState>,
    /// Flat per-port accumulated states (`len == PlantMesh::ports.len()`).
    port_states: Vec<PlantPortState>,
    solver: S,
    schur: SchurScratch,
}

impl<S: Solve + Default> KronWorkspace<S> {
    pub fn from_mesh(mesh: &KronMesh) -> Self {
        let host = &mesh.host;
        let n_host = host.n_host();
        let n_state = host.n_state();
        let j_pat = JacobianCache::build_from_permuted(
            host.y_host.col_offsets(),
            host.y_host.row_indices(),
            host.npv,
            host.npq,
        );
        let nnz = j_pat.j_row_indices.len();
        let unit_states = mesh
            .plants
            .units
            .iter()
            .map(PlantUnitState::from_spec)
            .collect();
        let port_states = mesh
            .plants
            .ports
            .iter()
            .map(PlantPortState::from_spec)
            .collect();

        Self {
            j_pat,
            j_values: vec![0.0; nnz],
            ibus: vec![Complex64::new(0.0, 0.0); n_host],
            s_calc_grid: vec![Complex64::new(0.0, 0.0); n_host],
            s_calc_total: vec![Complex64::new(0.0, 0.0); n_host],
            s_eff: vec![Complex64::new(0.0, 0.0); n_host],
            f0: vec![0.0; n_state],
            v: vec![Complex64::new(1.0, 0.0); n_host],
            v_m: vec![1.0; n_host],
            v_a: vec![0.0; n_host],
            inv_vmag: vec![1.0; n_host],
            unit_states,
            port_states,
            solver: S::default(),
            schur: SchurScratch::default(),
        }
    }
}

impl<S: Solve> KronWorkspace<S> {
    pub fn reset_solver(&mut self) {
        self.solver.reset();
    }

    fn init_state(&mut self, mesh: &KronMesh) {
        let host = &mesh.host;
        let n_host = host.n_host();
        for i in 0..n_host {
            let vi = host.v_init[i];
            let vm = vi.norm();
            let va = vi.arg();
            self.v[i] = vi;
            self.v_m[i] = vm;
            self.v_a[i] = va;
            self.inv_vmag[i] = 1.0 / vm;
            self.s_eff[i] = host.s_host[i];
        }
        // Regulating PoiRvc host PV buses start at their regulated voltage setpoint.
        for (port, pst) in mesh.plants.ports.iter().zip(self.port_states.iter_mut()) {
            *pst = PlantPortState::from_spec(port);
            if let Some(rvc) = port.poi_rvc {
                if pst.rvc_mode == RemoteMode::Regulating {
                    let s = port.host_perm_s;
                    self.v_m[s] = rvc.v_set_pu;
                    self.inv_vmag[s] = 1.0 / rvc.v_set_pu;
                    self.v[s] = Complex64::from_polar(rvc.v_set_pu, self.v_a[s]);
                }
            }
        }
        for (spec, st) in mesh.plants.units.iter().zip(self.unit_states.iter_mut()) {
            *st = PlantUnitState::from_spec(spec);
        }
    }

    #[inline]
    fn refresh_v(&mut self, count: usize) {
        for i in 0..count {
            let vm = self.v_m[i];
            self.v[i] = Complex64::from_polar(vm, self.v_a[i]);
            self.inv_vmag[i] = 1.0 / vm;
        }
    }

    /// Run one complete single-point Dual-Kron Semismooth Newton solve.
    pub fn solve(&mut self, mesh: &KronMesh, options: &KronOptions) -> KronReport {
        let started = Instant::now();
        if let Err(err) = options.validate() {
            return KronReport {
                error: Some(err),
                elapsed: started.elapsed(),
                ..Default::default()
            };
        }

        let host = &mesh.host;
        let plants = &mesh.plants;
        let n_host = host.n_host();
        let npq = host.npq;
        let n_active = host.n_active();
        let n_state = host.n_state();
        let n_global_rvc = mesh.global_rvc.len();

        self.init_state(mesh);

        let mut host_pv_modes = vec![LocalPvMode::Pv; host.npv];
        let mut qlim_active = false;
        let mut global_rvc_lam = vec![0.0_f64; n_global_rvc];
        let mut global_rvc_modes = vec![RemoteMode::Regulating; n_global_rvc];
        let mut global_rvc_conflicting = vec![false; n_global_rvc];
        let mut border = OutwardBorder::new(n_host);

        let mut factorizations = 0usize;
        let mut extra_resolves = 0usize;
        let mut max_border_size = 0usize;
        let mut last_residual = f64::INFINITY;
        let mut converged = false;
        let mut iters_done = 0usize;
        let mut last_error: Option<String> = None;
        let mut timings = QlimTimings::default();

        let mut iter = 0usize;
        while iter <= options.max_iter {
            let t_asm = Instant::now();

            // 1. Update host specified injections for any genuine global multi-port RVC groups.
            if n_global_rvc > 0 {
                for (g_idx, (_, grp)) in mesh.global_rvc.iter().enumerate() {
                    let lam = global_rvc_lam[g_idx];
                    for m in &grp.members {
                        self.s_eff[m.perm_bus].im = host.s_host[m.perm_bus].im + m.q_at(lam);
                    }
                }
            }

            // 2. Host grid matvec -> `s_calc_grid`.
            csc_matvec_and_scalc(
                host.y_host.col_offsets(),
                host.y_host.row_indices(),
                host.y_host.values(),
                &self.v,
                &mut self.ibus,
                &mut self.s_calc_grid,
            );

            // 3. Classify PoiRvc star ports BEFORE single-pass port condensation (O(|poi_rvc|)).
            let mut any_host_v_snapped = false;
            for (port, pst) in plants.ports.iter().zip(self.port_states.iter_mut()) {
                if let Some(rvc) = port.poi_rvc {
                    let s = port.host_perm_s;
                    let prev = pst.rvc_mode;
                    let gamma = options.gamma_scale * rvc.b_scale;
                    let new_mode = classify_poi_rvc(
                        pst.rvc_lambda,
                        self.v_m[s],
                        rvc.v_set_pu,
                        rvc.lambda_min,
                        rvc.lambda_max,
                        gamma,
                        prev,
                        options.allow_pv_release,
                    );
                    if new_mode != prev {
                        match new_mode {
                            RemoteMode::Regulating => {
                                self.v_m[s] = rvc.v_set_pu;
                                self.inv_vmag[s] = 1.0 / rvc.v_set_pu;
                                self.v[s] = Complex64::from_polar(rvc.v_set_pu, self.v_a[s]);
                                any_host_v_snapped = true;
                                pst.rvc_lambda = pst.rvc_lambda.clamp(rvc.lambda_min, rvc.lambda_max);
                            }
                            RemoteMode::AtMax => pst.rvc_lambda = rvc.lambda_max,
                            RemoteMode::AtMin => pst.rvc_lambda = rvc.lambda_min,
                        }
                        pst.rvc_mode = new_mode;
                    }
                }
            }
            if any_host_v_snapped {
                csc_matvec_and_scalc(
                    host.y_host.col_offsets(),
                    host.y_host.row_indices(),
                    host.y_host.values(),
                    &self.v,
                    &mut self.ibus,
                    &mut self.s_calc_grid,
                );
                any_host_v_snapped = false;
            }

            // 4. Single-pass Inward-Kron condensation across all active PlantMesh ports.
            let classify_now = options.enable_local_qlim && qlim_active;
            let (mut norm_plant_eq, mut norm_plant_inactive) =
                self.eval_all_ports(mesh, classify_now, classify_now, options);

            let mut norm_f0_phys = fill_f_from_scalc::<false>(
                &self.s_calc_total,
                &self.s_eff,
                npq,
                n_active,
                &mut self.f0,
            );

            // One-time activation of local Q_lim once base mismatch drops below threshold.
            if options.enable_local_qlim && !qlim_active {
                let pre_phys = norm_f0_phys.max(norm_plant_eq);
                if pre_phys < options.qlim_activation_tol {
                    qlim_active = true;
                    let (eq_r, inact_r) = self.eval_all_ports(mesh, true, true, options);
                    norm_plant_eq = eq_r;
                    norm_plant_inactive = inact_r;
                    norm_f0_phys = fill_f_from_scalc::<false>(
                        &self.s_calc_total,
                        &self.s_eff,
                        npq,
                        n_active,
                        &mut self.f0,
                    );
                }
            }

            // 5. Classify MeshedLocal host PV buses (only when qlim_active).
            if options.enable_local_qlim && qlim_active {
                for (pv_off, role) in mesh.host_pv_roles.iter().enumerate() {
                    if let HostPvRole::MeshedLocal(spec) = *role {
                        let s = npq + pv_off;
                        let q_gen = self.s_calc_total[s].im - spec.q_fixed_pu;
                        let gamma = options.gamma_scale * spec.b_scale;
                        let prev = host_pv_modes[pv_off];
                        let new_mode = classify_local_pv(
                            q_gen,
                            self.v_m[s],
                            &spec,
                            gamma,
                            prev,
                            options.allow_pv_release,
                        );
                        if new_mode == LocalPvMode::Pv && prev != LocalPvMode::Pv {
                            self.v_m[s] = spec.v_set_pu;
                            self.inv_vmag[s] = 1.0 / spec.v_set_pu;
                            self.v[s] = Complex64::from_polar(spec.v_set_pu, self.v_a[s]);
                            any_host_v_snapped = true;
                        }
                        host_pv_modes[pv_off] = new_mode;
                    }
                }
                if any_host_v_snapped {
                    csc_matvec_and_scalc(
                        host.y_host.col_offsets(),
                        host.y_host.row_indices(),
                        host.y_host.values(),
                        &self.v,
                        &mut self.ibus,
                        &mut self.s_calc_grid,
                    );
                    // Only re-evaluate ports attached to snapped PV buses, then refresh s_calc_total.
                    self.s_calc_total.copy_from_slice(&self.s_calc_grid);
                    for (port, pst) in plants.ports.iter().zip(self.port_states.iter_mut()) {
                        let s = port.host_perm_s;
                        if s >= npq && s < n_active {
                            let (eq_r, inact_r) = eval_and_condense_port(
                                port,
                                &plants.units,
                                &mut self.unit_states,
                                pst,
                                self.v[s],
                                self.v_m[s],
                                self.inv_vmag[s],
                                true,
                                true,
                                options.allow_pv_release,
                                options.gamma_scale,
                            );
                            norm_plant_eq = norm_plant_eq.max(eq_r);
                            norm_plant_inactive = norm_plant_inactive.max(inact_r);
                        }
                        self.s_calc_total[s] += pst.s_port;
                    }
                    norm_f0_phys = fill_f_from_scalc::<false>(
                        &self.s_calc_total,
                        &self.s_eff,
                        npq,
                        n_active,
                        &mut self.f0,
                    );
                }
            }

            // 6. Build OutwardBorder strictly for saturated host PV hubs, saturated PoiRvc, and global RVC.
            border.active_host_pv.clear();
            border.perm_to_local_border.fill(usize::MAX);

            let mut norm_poi_q_phys = 0.0_f64;
            let mut norm_host_inactive = 0.0_f64;

            for (pv_off, role) in mesh.host_pv_roles.iter().enumerate() {
                let s = npq + pv_off;
                match *role {
                    HostPvRole::MeshedLocal(spec) => {
                        if options.enable_local_qlim && qlim_active {
                            if host_pv_modes[pv_off] != LocalPvMode::Pv {
                                let b_idx = border.active_host_pv.len();
                                border.perm_to_local_border[s] = b_idx;
                                border.active_host_pv.push(pv_off);
                            } else {
                                let q_gen = self.s_calc_total[s].im - spec.q_fixed_pu;
                                norm_host_inactive = norm_host_inactive
                                    .max(q_gen - spec.q_max_pu)
                                    .max(spec.q_min_pu - q_gen);
                            }
                        }
                    }
                    HostPvRole::PoiRvcPort { port_idx } => {
                        let pst = &mut self.port_states[port_idx];
                        if pst.rvc_mode != RemoteMode::Regulating {
                            let b_idx = border.active_host_pv.len();
                            border.perm_to_local_border[s] = b_idx;
                            border.active_host_pv.push(pv_off);
                        } else {
                            let r_q_phys = self.s_calc_total[s].im - self.s_eff[s].im;
                            norm_poi_q_phys = norm_poi_q_phys.max(r_q_phys.abs());
                            pst.rq_eff = r_q_phys + pst.df[1];
                            let rvc = plants.ports[port_idx].poi_rvc.unwrap();
                            norm_host_inactive = norm_host_inactive
                                .max(pst.rvc_lambda - rvc.lambda_max)
                                .max(rvc.lambda_min - pst.rvc_lambda);
                        }
                    }
                }
            }

            let k_local = border.k_local();
            let k_total = k_local + n_global_rvc;
            max_border_size = max_border_size.max(k_total);
            border.phi.clear();
            border.phi.resize(k_total, 0.0);

            let mut norm_phi_phys = 0.0_f64;
            for (b_idx, &pv_off) in border.active_host_pv.iter().enumerate() {
                let s = npq + pv_off;
                let df1 = plants.port_index(s).map_or(0.0, |p| self.port_states[p].df[1]);
                let phys_res = match mesh.host_pv_roles[pv_off] {
                    HostPvRole::MeshedLocal(spec) => {
                        let q_gen = self.s_calc_total[s].im - spec.q_fixed_pu;
                        match host_pv_modes[pv_off] {
                            LocalPvMode::QMax => q_gen - spec.q_max_pu,
                            LocalPvMode::QMin => q_gen - spec.q_min_pu,
                            LocalPvMode::Pv => 0.0,
                        }
                    }
                    HostPvRole::PoiRvcPort { .. } => self.s_calc_total[s].im - self.s_eff[s].im,
                };
                norm_phi_phys = norm_phi_phys.max(phys_res.abs());
                border.phi[b_idx] = phys_res + df1;
            }

            for (g_idx, (_, grp)) in mesh.global_rvc.iter().enumerate() {
                let v_t = self.v_m[grp.target_perm_bus];
                let gamma = options.gamma_scale * grp.b_scale;
                let (mode, res) = classify_remote_group(global_rvc_lam[g_idx], v_t, grp, gamma);
                global_rvc_modes[g_idx] = mode;
                border.phi[k_local + g_idx] = res;
                let err = match mode {
                    RemoteMode::Regulating => (v_t - grp.v_set_pu).abs().max(res.abs()),
                    RemoteMode::AtMin | RemoteMode::AtMax => res.abs(),
                };
                norm_phi_phys = norm_phi_phys.max(err);
            }

            last_residual = norm_f0_phys
                .max(norm_plant_eq)
                .max(norm_poi_q_phys)
                .max(norm_phi_phys)
                .max(norm_host_inactive)
                .max(norm_plant_inactive);

            if last_residual < options.tol && (!options.enable_local_qlim || qlim_active) {
                timings.assemble += t_asm.elapsed();
                converged = true;
                iters_done = iter;
                break;
            }
            if iter == options.max_iter {
                timings.assemble += t_asm.elapsed();
                iters_done = iter;
                break;
            }

            // 7. Fold active-port residual shifts `ΔF_s` and regulating PoiRvc row-P_s shift into `f0`.
            for (port, pst) in plants.ports.iter().zip(self.port_states.iter()) {
                let s = port.host_perm_s;
                if s >= n_active {
                    continue;
                }
                self.f0[s] += pst.df[0];
                if s < npq {
                    self.f0[n_active + s] += pst.df[1];
                } else if pst.kappa != 0.0 {
                    self.f0[s] -= pst.kappa * pst.rq_eff;
                }
            }

            // 8. Assemble fixed-symbolic `J_host` (active-port stamps + regulating PoiRvc row elim).
            assemble_host_jacobian(
                host,
                plants,
                &self.port_states,
                &self.j_pat,
                &self.v,
                &self.inv_vmag,
                &self.s_calc_grid,
                &mut self.j_values,
            );
            for x in self.f0.iter_mut() {
                *x = -*x;
            }
            timings.assemble += t_asm.elapsed();

            // 9. Factor & solve compact `J_host`.
            let t_fac = Instant::now();
            let ap_ptr = self.j_pat.j_col_ptrs.as_ptr() as *mut usize;
            let ai_ptr = self.j_pat.j_row_indices.as_ptr() as *mut usize;
            let ap = unsafe { std::slice::from_raw_parts_mut(ap_ptr, self.j_pat.j_col_ptrs.len()) };
            let ai =
                unsafe { std::slice::from_raw_parts_mut(ai_ptr, self.j_pat.j_row_indices.len()) };
            if let Err(err) = self
                .solver
                .solve(ap, ai, &mut self.j_values, &mut self.f0, n_state)
            {
                timings.factor += t_fac.elapsed();
                last_error = Some(format!(
                    "Dual-Kron host J_host solve failed at iter {iter}: {err}"
                ));
                iters_done = iter;
                break;
            }
            timings.factor += t_fac.elapsed();
            factorizations += 1;

            // 10. Outward Wavefront Sparse Schur strictly for remaining global multi-port constraints.
            let delta_u = if k_total > 0 {
                match solve_outward_schur(
                    mesh,
                    &self.port_states,
                    &self.j_pat,
                    &mut self.solver,
                    &mut self.schur,
                    &self.v,
                    &self.inv_vmag,
                    &self.s_calc_grid,
                    &border,
                    &global_rvc_lam,
                    &global_rvc_modes,
                    &mut global_rvc_conflicting,
                    options,
                    &mut self.f0,
                    &mut extra_resolves,
                    &mut timings,
                ) {
                    Ok(du) => du,
                    Err(err) => {
                        last_error = Some(format!("{err} at iter {iter} (k={k_total})"));
                        iters_done = iter;
                        break;
                    }
                }
            } else {
                Vec::new()
            };

            // 11. Recover `d_lambda` for regulating `PoiRvc` ports, guard positivity, and update.
            for (port, pst) in plants.ports.iter().zip(self.port_states.iter_mut()) {
                if port.poi_rvc.is_some()
                    && pst.rvc_mode == RemoteMode::Regulating
                    && pst.a_q.abs() > 1e-14
                {
                    pst.d_lambda = recover_poi_rvc_dlambda(
                        host,
                        &self.j_pat,
                        &self.v,
                        &self.inv_vmag,
                        &self.s_calc_grid,
                        pst,
                        &self.f0,
                        &border.perm_to_local_border,
                        &delta_u,
                        port.host_perm_s,
                    );
                } else {
                    pst.d_lambda = 0.0;
                }
            }

            let mut step_alpha = 1.0_f64;
            for i in 0..npq {
                let dvm = self.f0[n_active + i];
                if self.v_m[i] + step_alpha * dvm < 0.1 {
                    let allowed = (0.1 - self.v_m[i]) / dvm;
                    if allowed > 0.0 {
                        step_alpha = step_alpha.min(0.5 * allowed);
                    }
                }
            }
            for (b_idx, &pv_off) in border.active_host_pv.iter().enumerate() {
                let s = npq + pv_off;
                let dvm = delta_u[b_idx];
                if self.v_m[s] + step_alpha * dvm < 0.1 {
                    let allowed = (0.1 - self.v_m[s]) / dvm;
                    if allowed > 0.0 {
                        step_alpha = step_alpha.min(0.5 * allowed);
                    }
                }
            }
            for (port, pst) in plants.ports.iter().zip(self.port_states.iter()) {
                let (dva_s, dvm_s) =
                    host_bus_step(host, &self.f0, &border, &delta_u, port.host_perm_s);
                let d_lam = pst.d_lambda;
                for u_idx in port.unit_range.clone() {
                    let st = &self.unit_states[u_idx];
                    let dq = match plants.units[u_idx].kind {
                        UnitControlKind::PoiRvcMember { alpha, .. } if st.is_unsat_rvc => {
                            alpha * d_lam
                        }
                        _ => 0.0,
                    };
                    let (_, dvm_g) = backsolve_unit_step(st, dva_s, dvm_s, dq);
                    if st.v_m + step_alpha * dvm_g < 0.1 {
                        let allowed = (0.1 - st.v_m) / dvm_g;
                        if allowed > 0.0 {
                            step_alpha = step_alpha.min(0.5 * allowed);
                        }
                    }
                }
            }

            // Update host states.
            for i in 0..n_active {
                self.v_a[i] += step_alpha * self.f0[i];
            }
            for i in 0..npq {
                self.v_m[i] += step_alpha * self.f0[n_active + i];
            }
            for (b_idx, &pv_off) in border.active_host_pv.iter().enumerate() {
                let s = npq + pv_off;
                self.v_m[s] += step_alpha * delta_u[b_idx];
            }
            for (g_idx, (_, grp)) in mesh.global_rvc.iter().enumerate() {
                let next_lam = global_rvc_lam[g_idx] + step_alpha * delta_u[k_local + g_idx];
                global_rvc_lam[g_idx] = next_lam.clamp(grp.lambda_min, grp.lambda_max);
            }

            // Update all condensed plant ports & units in one contiguous pass.
            for (port, pst) in plants.ports.iter().zip(self.port_states.iter_mut()) {
                let (dva_s, dvm_s) =
                    host_bus_step(host, &self.f0, &border, &delta_u, port.host_perm_s);
                let d_lam = pst.d_lambda;
                if port.poi_rvc.is_some() && pst.rvc_mode == RemoteMode::Regulating {
                    pst.rvc_lambda += step_alpha * d_lam;
                }
                for u_idx in port.unit_range.clone() {
                    let st = &mut self.unit_states[u_idx];
                    let dq = match plants.units[u_idx].kind {
                        UnitControlKind::PoiRvcMember { alpha, .. } if st.is_unsat_rvc => {
                            alpha * d_lam
                        }
                        _ => 0.0,
                    };
                    let (dva_g, dvm_g) = backsolve_unit_step(st, dva_s, dvm_s, dq);
                    st.apply_step(step_alpha * dva_g, step_alpha * dvm_g);
                }
            }

            self.refresh_v(n_active);
            iter += 1;
            iters_done = iter;
        }

        self.build_full_report(
            mesh,
            &host_pv_modes,
            &global_rvc_lam,
            &global_rvc_modes,
            &global_rvc_conflicting,
            converged,
            iters_done,
            factorizations,
            extra_resolves,
            last_residual,
            max_border_size,
            timings,
            started.elapsed(),
            last_error,
        )
    }

    /// Evaluate and condense every active port once and accumulate `s_calc_total = s_calc_grid + s_port`.
    fn eval_all_ports(
        &mut self,
        mesh: &KronMesh,
        classify_terminal_qlim: bool,
        enforce_qlim_check: bool,
        options: &KronOptions,
    ) -> (f64, f64) {
        self.s_calc_total.copy_from_slice(&self.s_calc_grid);
        let plants = &mesh.plants;
        let mut norm_eq = 0.0_f64;
        let mut norm_inact = 0.0_f64;
        for (port, pst) in plants.ports.iter().zip(self.port_states.iter_mut()) {
            let s = port.host_perm_s;
            let (eq_r, inact_r) = eval_and_condense_port(
                port,
                &plants.units,
                &mut self.unit_states,
                pst,
                self.v[s],
                self.v_m[s],
                self.inv_vmag[s],
                classify_terminal_qlim,
                enforce_qlim_check,
                options.allow_pv_release,
                options.gamma_scale,
            );
            self.s_calc_total[s] += pst.s_port;
            norm_eq = norm_eq.max(eq_r);
            norm_inact = norm_inact.max(inact_r);
        }
        (norm_eq, norm_inact)
    }

    #[allow(clippy::too_many_arguments)]
    fn build_full_report(
        &self,
        mesh: &KronMesh,
        host_pv_modes: &[LocalPvMode],
        global_rvc_lam: &[f64],
        global_rvc_modes: &[RemoteMode],
        global_rvc_conflicting: &[bool],
        converged: bool,
        iterations: usize,
        factorizations: usize,
        extra_resolves: usize,
        max_residual: f64,
        max_border_size: usize,
        timings: QlimTimings,
        elapsed: std::time::Duration,
        error: Option<String>,
    ) -> KronReport {
        let host = &mesh.host;
        let plants = &mesh.plants;
        let n_full = mesh.full_n_bus;
        let n_host = host.n_host();
        let n_active = host.n_active();

        let mut voltage = DVector::zeros(n_full);
        let mut bus_status = vec![BusQStatus::Pq; n_full];
        let mut bus_q_gen_mvar = vec![0.0; n_full];

        for perm in 0..n_host {
            let orig = host.host_perm_to_full[perm];
            voltage[orig] = self.v[perm];
            bus_q_gen_mvar[orig] = (self.s_calc_total[perm].im - host.q_fixed_host[perm]) * mesh.sbase;
            if perm >= n_active {
                bus_status[orig] = BusQStatus::Slack;
            }
        }
        for (pv_off, role) in mesh.host_pv_roles.iter().enumerate() {
            if let HostPvRole::MeshedLocal(spec) = *role {
                let s = host.npq + pv_off;
                bus_status[spec.orig_bus] = match host_pv_modes[pv_off] {
                    LocalPvMode::Pv => BusQStatus::Pv,
                    LocalPvMode::QMin => BusQStatus::QMin,
                    LocalPvMode::QMax => BusQStatus::QMax,
                };
                bus_q_gen_mvar[spec.orig_bus] =
                    (self.s_calc_total[s].im - spec.q_fixed_pu) * mesh.sbase;
            }
        }

        let mut rvc_results: Vec<Option<RemoteGroupResult>> = vec![None; mesh.total_rvc_groups];
        for (port, pst) in plants.ports.iter().zip(self.port_states.iter()) {
            let v_s = self.v[port.host_perm_s];
            let mut poi_member_q = Vec::new();
            for u_idx in port.unit_range.clone() {
                let spec = &plants.units[u_idx];
                let st = &self.unit_states[u_idx];
                let s_g = st.v_g * (spec.y_gg * st.v_g + spec.y_gs * v_s).conj();
                let q_gen_pu = s_g.im - spec.q_fixed_pu;
                voltage[spec.orig_g] = st.v_g;
                bus_q_gen_mvar[spec.orig_g] = q_gen_pu * mesh.sbase;
                match spec.kind {
                    UnitControlKind::TerminalQlim => {
                        bus_status[spec.orig_g] = match st.terminal_mode {
                            LocalPvMode::Pv => BusQStatus::Pv,
                            LocalPvMode::QMin => BusQStatus::QMin,
                            LocalPvMode::QMax => BusQStatus::QMax,
                        };
                    }
                    UnitControlKind::PoiRvcMember { .. } => {
                        bus_status[spec.orig_g] = BusQStatus::RemoteControlledGen;
                        poi_member_q.push((spec.orig_g, q_gen_pu));
                    }
                }
            }
            if let Some(rvc) = port.poi_rvc {
                let status = match pst.rvc_mode {
                    RemoteMode::Regulating => RemoteGroupStatus::Regulating,
                    RemoteMode::AtMin => RemoteGroupStatus::AllAtQMin,
                    RemoteMode::AtMax => RemoteGroupStatus::AllAtQMax,
                };
                rvc_results[rvc.rvc_group_idx] = Some(RemoteGroupResult {
                    target_bus_index: port.orig_s,
                    v_set_pu: rvc.v_set_pu,
                    v_actual_pu: self.v_m[port.host_perm_s],
                    lambda: pst.rvc_lambda,
                    status,
                    member_q_pu: poi_member_q,
                });
            }
        }

        for (g_idx, (orig_group_idx, grp)) in mesh.global_rvc.iter().enumerate() {
            let lam = global_rvc_lam[g_idx];
            let member_q_pu = grp
                .members
                .iter()
                .map(|m| {
                    let q = m.q_at(lam);
                    bus_status[m.orig_bus] = BusQStatus::RemoteControlledGen;
                    bus_q_gen_mvar[m.orig_bus] = q * mesh.sbase;
                    (m.orig_bus, q)
                })
                .collect();
            let status = if global_rvc_conflicting[g_idx] && !converged {
                RemoteGroupStatus::Conflicting
            } else {
                match global_rvc_modes[g_idx] {
                    RemoteMode::Regulating => RemoteGroupStatus::Regulating,
                    RemoteMode::AtMin => RemoteGroupStatus::AllAtQMin,
                    RemoteMode::AtMax => RemoteGroupStatus::AllAtQMax,
                }
            };
            rvc_results[*orig_group_idx] = Some(RemoteGroupResult {
                target_bus_index: grp.target_orig_bus,
                v_set_pu: grp.v_set_pu,
                v_actual_pu: self.v_m[grp.target_perm_bus],
                lambda: lam,
                status,
                member_q_pu,
            });
        }

        let remote_groups: Vec<RemoteGroupResult> = rvc_results.into_iter().flatten().collect();

        KronReport {
            converged,
            iterations,
            factorizations,
            extra_resolves,
            max_residual,
            max_border_size,
            host_n_bus: n_host,
            condensed_terminal_plants: plants.num_terminal_units(),
            condensed_poi_rvc_plants: plants.num_poi_rvc_plants(),
            condensed_poi_rvc_units: plants.num_poi_rvc_units(),
            global_rvc_groups: mesh.num_global_rvc(),
            voltage,
            bus_status,
            bus_q_gen_mvar,
            remote_groups,
            timings,
            elapsed,
            error,
        }
    }
}
