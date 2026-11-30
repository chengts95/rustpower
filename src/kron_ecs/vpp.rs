//! Recursive [`VirtualPowerPlantMesh`] (VPP) subdomain component & plugin.
//!
//! A `VirtualPowerPlantMesh` wraps a complete nested [`KronHost`] (which itself can hold
//! `TerminalPlantPlugin`, `PoiRvcStarPlugin`, `MeshedPvPlugin`, `RemoteRvcPlugin`, or even
//! deeper nested `VirtualPowerPlantMesh`es) connected to its parent host via:
//! - `b >= 1` physical AC tie-lines `Gamma = {(parent_bus_r, child_bus_r, Y_tie_r)}`;
//! - `m >= 0` optional cross-area cyber control commands (e.g., parent grid regulating a
//!   parent target bus by commanding reactive power of a BESS / generator inside the VPP).
//!
//! Pure-matrix invariant:
//! - `b = 1, m = 0`: condenses 100% into parent's Channel A (`PortStampTable`) — zero fill-in,
//!   zero Schur border ports!
//! - `b >= 2` or `m > 0`: diagonal tie-line stiffness stamps into Channel A (`PortStampTable`),
//!   while off-diagonal tie-line coupling (`-Delta J_{Gamma,off}`) and projected cyber columns
//!   `U_tilde = -J_{Gamma,A} J_{AA}^{-1} U_{A,c}` enter parent's Channel B (`BorderTable`) —
//!   keeping parent's `J_host` CSC symbolic factorization **100% invariant** even as remote
//!   commands are dynamically enabled, disabled, or retargeted via [`VppCommandPipe`]!

use bevy_app::{App, Plugin};
use bevy_ecs::prelude::*;
use nalgebra::{DMatrix, DVector};
use num_complex::Complex64;

use crate::{
    basic::solver::{DefaultSolver, Solve},
    qlim::kernels::{RemoteMode, solve_dense_schur},
};

use super::{
    contract::{
        BorderHandle, BorderTable, HostGrid, HostSolveOptions, HostState, PortStampEntry,
        PortStampTable, PostSet, PreSet, SolveMode, SolverPost, SolverPre, SolverReset,
    },
    host::KronHost,
    kernel::MatrixWorkspace,
    plugins::{ConstraintSchedulePlugin, QlimControlConfig, host_bus_increment},
};

/// One physical 2-port AC tie-line connecting `parent_perm_bus` (in parent `HostGrid`)
/// to `child_perm_bus` (in child VPP's `HostGrid`).
///
/// Convention: `child.grid.y_host` MUST already contain the tie-line self-admittance `y_cc`
/// on `child_perm_bus`'s diagonal so child `Y_AA` is grounded through the tie-lines.
/// `parent.grid.y_host` MUST NOT contain `y_pp` (it is stamped cleanly by `VirtualPowerPlantMesh`).
#[derive(Clone, Copy, Debug)]
pub struct VppTieLine {
    pub parent_perm_bus: usize,
    pub child_perm_bus: usize,
    pub y_pp: Complex64,
    pub y_pc: Complex64,
    pub y_cp: Complex64,
    pub y_cc: Complex64,
}

/// One participating internal device (e.g., BESS or generator inside the VPP) responding to
/// a parent-issued cross-area cyber control command `lambda_c`.
#[derive(Clone, Copy, Debug)]
pub struct VppCyberMember {
    pub child_perm_bus: usize,
    pub alpha: f64,
    pub q0_pu: f64,
    pub q_min_pu: f64,
    pub q_max_pu: f64,
}

impl VppCyberMember {
    #[inline]
    pub fn q_at(&self, lam: f64) -> f64 {
        (self.q0_pu + self.alpha * lam).clamp(self.q_min_pu, self.q_max_pu)
    }

    #[inline]
    pub fn is_unsaturated(&self, lam: f64, eps: f64) -> bool {
        let raw = self.q0_pu + self.alpha * lam;
        raw > self.q_min_pu + eps && raw < self.q_max_pu - eps
    }
}

/// One cross-area cyber voltage-control command issued by the parent host to internal VPP devices.
#[derive(Clone, Debug)]
pub struct VppCyberCommand {
    pub enabled: bool,
    pub parent_target_perm_bus: usize,
    pub v_set_pu: f64,
    pub b_scale: f64,
    pub lambda_min: f64,
    pub lambda_max: f64,
    pub lambda: f64,
    pub(crate) mode: RemoteMode,
    pub members: Vec<VppCyberMember>,
}

impl VppCyberCommand {
    pub fn new(
        parent_target_perm_bus: usize,
        v_set_pu: f64,
        b_scale: f64,
        mut members: Vec<VppCyberMember>,
    ) -> Self {
        let alpha_sum: f64 = members.iter().map(|m| m.alpha).sum();
        let mut lambda_min = f64::INFINITY;
        let mut lambda_max = f64::NEG_INFINITY;
        for m in &mut members {
            m.alpha /= alpha_sum;
            m.q0_pu = m.q0_pu.clamp(m.q_min_pu, m.q_max_pu);
            let l_min = if m.q_min_pu.is_finite() {
                (m.q_min_pu - m.q0_pu) / m.alpha
            } else {
                f64::NEG_INFINITY
            };
            let l_max = if m.q_max_pu.is_finite() {
                (m.q_max_pu - m.q0_pu) / m.alpha
            } else {
                f64::INFINITY
            };
            lambda_min = lambda_min.min(l_min);
            lambda_max = lambda_max.max(l_max);
        }
        let lambda = 0.0_f64.clamp(lambda_min, lambda_max);
        let mode = if lambda_min >= lambda_max {
            RemoteMode::AtMax
        } else {
            RemoteMode::Regulating
        };
        Self {
            enabled: true,
            parent_target_perm_bus,
            v_set_pu,
            b_scale: b_scale.max(1.0),
            lambda_min,
            lambda_max,
            lambda,
            mode,
            members,
        }
    }

    pub fn reset(&mut self) {
        self.lambda = 0.0_f64.clamp(self.lambda_min, self.lambda_max);
        self.mode = if self.lambda_min >= self.lambda_max {
            RemoteMode::AtMax
        } else {
            RemoteMode::Regulating
        };
    }
}

/// Explicit deterministic commands targeting [`VirtualPowerPlantMesh`]es (zero `Changed<T>`).
#[derive(Clone, Debug)]
pub enum VppCommand {
    SetCyberEnabled {
        vpp_name: String,
        cmd_idx: usize,
        enabled: bool,
    },
    SetCyberSetpoint {
        vpp_name: String,
        cmd_idx: usize,
        v_set_pu: f64,
    },
}

/// Deterministic FIFO command pipe for VPP cyber controls.
#[derive(Resource, Default, Clone, Debug)]
pub struct VppCommandPipe {
    pub queue: Vec<VppCommand>,
}

/// Recursive Virtual Power Plant component wrapping a full nested [`KronHost`].
#[derive(Component)]
pub struct VirtualPowerPlantMesh<S: Solve + Default + Send + Sync + 'static = DefaultSolver> {
    pub name: String,
    pub child: KronHost<S>,
    pub tie_lines: Vec<VppTieLine>,
    pub cyber_commands: Vec<VppCyberCommand>,

    // Cached condensation operators for exact recovery in `SolverPost`.
    d0_x: Vec<f64>,
    d0_u: Vec<f64>,
    l_gamma_x: Vec<Vec<f64>>,
    l_gamma_u: Vec<Vec<f64>>,
    l_cyber_x: Vec<Vec<f64>>,
    l_cyber_u: Vec<Vec<f64>>,
    dj_gamma: Vec<f64>,      // (2b) x (2b) row-major
    u_gamma_cyber: Vec<f64>, // (2b) x m row-major
    tie_border_handles: Vec<(Option<BorderHandle>, Option<BorderHandle>)>,
    cyber_border_handles: Vec<Option<BorderHandle>>,
    cached_dx_child: Vec<f64>,
    cached_du_child: Vec<f64>,
    cached_d_cyber: Vec<f64>,
}

impl<S: Solve + Default + Send + Sync + 'static> VirtualPowerPlantMesh<S> {
    pub fn new(
        name: impl Into<String>,
        child: KronHost<S>,
        tie_lines: Vec<VppTieLine>,
        cyber_commands: Vec<VppCyberCommand>,
    ) -> Self {
        Self {
            name: name.into(),
            child,
            tie_lines,
            cyber_commands,
            d0_x: Vec::new(),
            d0_u: Vec::new(),
            l_gamma_x: Vec::new(),
            l_gamma_u: Vec::new(),
            l_cyber_x: Vec::new(),
            l_cyber_u: Vec::new(),
            dj_gamma: Vec::new(),
            u_gamma_cyber: Vec::new(),
            tie_border_handles: Vec::new(),
            cyber_border_handles: Vec::new(),
            cached_dx_child: Vec::new(),
            cached_du_child: Vec::new(),
            cached_d_cyber: Vec::new(),
        }
    }

    pub fn reset_for_solve(&mut self) {
        self.child.push_command(super::contract::HostCommand::ResetVoltagesToInit);
        self.child.flush_commands();
        self.child.world_mut().run_schedule(SolverReset);
        for cmd in &mut self.cyber_commands {
            cmd.reset();
        }
        self.tie_border_handles.clear();
        self.cyber_border_handles.clear();
    }

    /// Condense the nested child `KronHost` wrt its `b` physical tie-lines and `m` cyber commands.
    ///
    /// Stamps diagonal tie-line blocks & powers directly into `parent_ports`, and stores
    /// off-diagonal `dj_gamma` + `u_gamma_cyber` for emission into `BorderTable` during `EmitBorders`.
    pub fn condense_into_parent(
        &mut self,
        parent_v: &[Complex64],
        parent_inv_vm: &[f64],
        parent_iter: usize,
        gamma_scale: f64,
        parent_opts: &HostSolveOptions,
        parent_ports: &mut PortStampTable,
    ) -> Result<(f64, bool), String> {
        let b = self.tie_lines.len();
        let m = self.cyber_commands.len();
        if b == 0 {
            return Ok((0.0, false));
        }

        // 0. Classify cross-area cyber command modes up-front against current parent target voltages.
        for cmd in &mut self.cyber_commands {
            if !cmd.enabled {
                continue;
            }
            let v_t = parent_v[cmd.parent_target_perm_bus].norm();
            let gamma = gamma_scale * cmd.b_scale;
            let a = cmd.lambda - cmd.lambda_max;
            let b_val = gamma * (v_t - cmd.v_set_pu);
            let c = cmd.lambda - cmd.lambda_min;
            cmd.mode = if cmd.lambda_min >= cmd.lambda_max {
                RemoteMode::AtMax
            } else if b_val <= a {
                RemoteMode::AtMax
            } else if b_val >= c {
                RemoteMode::AtMin
            } else {
                RemoteMode::Regulating
            };
        }

        // 1. Prepare child iteration: refresh child `s_calc_grid` and clear child channels.
        self.child.prepare_iteration(parent_iter);

        // 2. Inject parent-side tie-line cross-terms & cyber member Q into child's PortStampTable.
        let mut j_ag_blocks: Vec<[[f64; 2]; 2]> = Vec::with_capacity(b);
        let mut j_ga_blocks: Vec<[[f64; 2]; 2]> = Vec::with_capacity(b);
        let mut j_gg_dir_blocks: Vec<[[f64; 2]; 2]> = Vec::with_capacity(b);
        let mut s_parent_ties: Vec<Complex64> = Vec::with_capacity(b);

        {
            let child_v = self.child.state().v.clone();
            let child_inv_vm = self.child.state().inv_vmag.clone();
            let mut child_ports = self.child.world_mut().resource_mut::<PortStampTable>();

            for tie in &self.tie_lines {
                let vp = parent_v[tie.parent_perm_bus];
                let vm_p = vp.norm();
                let inv_vp = parent_inv_vm[tie.parent_perm_bus];
                let vc = child_v[tie.child_perm_bus];
                let inv_vc = child_inv_vm[tie.child_perm_bus];

                // Child-side cross power Delta S_c = V_c * (y_cp * V_p)^*
                let c_cp = vc * (tie.y_cp * vp).conj();
                let dj_cc_cross = [
                    [-c_cp.im, c_cp.re * inv_vc],
                    [c_cp.re, c_cp.im * inv_vc],
                ];
                child_ports.accumulate(PortStampEntry {
                    host_perm_s: tie.child_perm_bus,
                    s_port: c_cp,
                    dj: dj_cc_cross,
                    df: [0.0, 0.0],
                    db: [0.0, 0.0],
                    kappa: 0.0,
                    rq_eff: 0.0,
                });

                // d(Delta S_c) / d(theta_p, |V_p|)
                j_ag_blocks.push([
                    [c_cp.im, c_cp.re * inv_vp],
                    [-c_cp.re, c_cp.im * inv_vp],
                ]);

                // Parent-side tie power S_p = |V_p|^2 y_pp^* + V_p (y_pc V_c)^*
                let c_pp = Complex64::new(vm_p * vm_p, 0.0) * tie.y_pp.conj();
                let c_pc = vp * (tie.y_pc * vc).conj();
                let s_p = c_pp + c_pc;
                s_parent_ties.push(s_p);

                j_gg_dir_blocks.push([
                    [-c_pc.im, (s_p.re + c_pp.re) * inv_vp],
                    [c_pc.re, (s_p.im + c_pp.im) * inv_vp],
                ]);
                j_ga_blocks.push([
                    [c_pc.im, c_pc.re * inv_vc],
                    [-c_pc.re, c_pc.im * inv_vc],
                ]);
            }

            // Stamp active cyber command Q_i(lambda_c) into child's PortStampTable (immutable s_base_pu!).
            for cmd in &self.cyber_commands {
                if !cmd.enabled {
                    continue;
                }
                for mem in &cmd.members {
                    child_ports.accumulate(PortStampEntry {
                        host_perm_s: mem.child_perm_bus,
                        s_port: Complex64::new(0.0, -mem.q_at(cmd.lambda)),
                        dj: [[0.0; 2]; 2],
                        df: [0.0, 0.0],
                        db: [0.0, 0.0],
                        kappa: 0.0,
                        rq_eff: 0.0,
                    });
                }
            }
        }

        // 3. Run child's own `SolverPre` (condensing child's internal plants, BESS, PV limits, sub-VPPs!).
        self.child.run_pre();
        let child_mismatch = self.child.assemble_residual();

        // 4. Factor child's `J_AA` ONCE in `Condense` mode (also computes `-J_AA^{-1} F_A`).
        self.child.world_mut().resource_mut::<HostState>().mode = SolveMode::Condense;
        self.child.run_update()?;

        // 5. Solve all `M = 1 + 2b + m` RHS columns through child's bordered Jacobian `[J_AA, U_A; W_A, C_A]`.
        let n_state_a = self.child.grid().n_state();
        let n_active_a = self.child.grid().n_active();
        let npq_a = self.child.grid().npq;
        let k_a = self.child.world().resource::<BorderTable>().len();

        let n_cols = 1 + 2 * b + m;
        let mut rhs_0 = vec![0.0_f64; n_state_a * n_cols];
        let mut rhs_u = vec![0.0_f64; k_a * n_cols];

        // Column 0: residual [-F_A; -phi_A] (note J_AA^{-1}(-F_A) is already in `child.state.dx_0`!).
        let child_border = self.child.world().resource::<BorderTable>().clone();
        let child_ports_snap = self.child.world().resource::<PortStampTable>().clone();
        for i in 0..k_a {
            rhs_u[i] = -child_border.ports()[i].phi;
        }

        // Columns 1..=2b: tie-line sensitivities J_{A,Gamma} and W_{A,Gamma}.
        for (r, tie) in self.tie_lines.iter().enumerate() {
            let c_bus = tie.child_perm_bus;
            let jag = j_ag_blocks[r];
            let kappa_c = child_ports_snap
                .get_by_host(c_bus)
                .map_or(0.0, |e| e.kappa);
            for local_col in 0..2 {
                let col_idx = 1 + 2 * r + local_col;
                let off0 = col_idx * n_state_a;
                let offu = col_idx * k_a;
                if c_bus < n_active_a {
                    let mut p_val = jag[0][local_col];
                    if kappa_c != 0.0 {
                        p_val -= kappa_c * jag[1][local_col];
                    }
                    rhs_0[off0 + c_bus] += p_val;
                    if c_bus < npq_a {
                        rhs_0[off0 + n_active_a + c_bus] += jag[1][local_col];
                    } else if let Some(b_row) = child_border.vm_border_of(c_bus) {
                        rhs_u[offu + b_row] += jag[1][local_col];
                    }
                }
            }
        }

        // Columns 1+2b..1+2b+m: cyber command columns U_{A,c}.
        for (j, cmd) in self.cyber_commands.iter().enumerate() {
            if !cmd.enabled || cmd.mode != RemoteMode::Regulating {
                continue;
            }
            let col_idx = 1 + 2 * b + j;
            let off0 = col_idx * n_state_a;
            let offu = col_idx * k_a;
            let mut any_unsat = false;
            for mem in &cmd.members {
                if mem.is_unsaturated(cmd.lambda, 1e-12) {
                    any_unsat = true;
                    stamp_cyber_member_col(
                        mem,
                        npq_a,
                        n_active_a,
                        &child_ports_snap,
                        &child_border,
                        &mut rhs_0[off0..off0 + n_state_a],
                        &mut rhs_u[offu..offu + k_a],
                    );
                }
            }
            if !any_unsat {
                for mem in &cmd.members {
                    let raw = mem.q0_pu + mem.alpha * cmd.lambda;
                    if raw >= mem.q_min_pu - 1e-9 && raw <= mem.q_max_pu + 1e-9 {
                        stamp_cyber_member_col(
                            mem,
                            npq_a,
                            n_active_a,
                            &child_ports_snap,
                            &child_border,
                            &mut rhs_0[off0..off0 + n_state_a],
                            &mut rhs_u[offu..offu + k_a],
                        );
                    }
                }
            }
        }

        // Solve `J_AA^{-1}` for all columns 1..n_cols (column 0 is already solved in `child.state.dx_0`!).
        {
            let dx0_col0 = self.child.state().dx_0.clone();
            rhs_0[..n_state_a].copy_from_slice(&dx0_col0);

            let strip = parent_opts.strip_width(n_state_a);
            let mut ws = self.child.world_mut().resource_mut::<MatrixWorkspace<S>>();
            if n_cols > 1 {
                ws.resolve_block(n_state_a, &mut rhs_0[n_state_a..], n_cols - 1, strip)?;
            }

            // If child has active internal borders (`k_a > 0`), apply child's exact Schur complement
            // across all `n_cols` columns using ONE `k_a x k_a` dense factorization!
            if k_a > 0 {
                let ports_a = child_border.ports();
                let mut z_u = vec![0.0_f64; n_state_a * k_a];
                for (col_j, p) in ports_a.iter().enumerate() {
                    let off = col_j * n_state_a;
                    for &(r, val) in &p.u_col {
                        z_u[off + r] += val;
                    }
                }
                ws.resolve_block(n_state_a, &mut z_u, k_a, strip)?;

                let mut s_mat = DMatrix::<f64>::zeros(k_a, k_a);
                for (i, p) in ports_a.iter().enumerate() {
                    for &(c, val) in &p.c_row {
                        s_mat[(i, c)] += val;
                    }
                    for col_j in 0..k_a {
                        let z_col = &z_u[col_j * n_state_a..(col_j + 1) * n_state_a];
                        let w_dot_z: f64 =
                            p.w_row.iter().map(|&(col, val)| val * z_col[col]).sum();
                        s_mat[(i, col_j)] -= w_dot_z;
                    }
                }

                // Solve each column's border vector `du_col` and update `x_col -= Z_u * du_col`.
                let mut rhs_s = DVector::<f64>::zeros(k_a);
                for col_idx in 0..n_cols {
                    let x_col = &mut rhs_0[col_idx * n_state_a..(col_idx + 1) * n_state_a];
                    let u_col = &mut rhs_u[col_idx * k_a..(col_idx + 1) * k_a];
                    for (i, p) in ports_a.iter().enumerate() {
                        let w_dot_x: f64 = p.w_row.iter().map(|&(c, val)| val * x_col[c]).sum();
                        rhs_s[i] = u_col[i] - w_dot_x;
                    }
                    let Some((du_sol, _)) =
                        solve_dense_schur(&s_mat, &rhs_s, parent_opts.schur_damping)
                    else {
                        return Err(format!(
                            "VPP '{}' internal Schur complement solve failed (k_a={k_a})",
                            self.name
                        ));
                    };
                    for i in 0..k_a {
                        u_col[i] = du_sol[i];
                    }
                    for col_j in 0..k_a {
                        let du_j = du_sol[col_j];
                        if du_j == 0.0 {
                            continue;
                        }
                        let z_col = &z_u[col_j * n_state_a..(col_j + 1) * n_state_a];
                        for r in 0..n_state_a {
                            x_col[r] -= du_j * z_col[r];
                        }
                    }
                }
            }
        }

        // 6. Store cached condensation factors for exact recovery in `SolverPost`.
        self.d0_x = rhs_0[..n_state_a].to_vec();
        self.d0_u = rhs_u[..k_a].to_vec();
        self.l_gamma_x.clear();
        self.l_gamma_u.clear();
        for col in 0..(2 * b) {
            let c = 1 + col;
            self.l_gamma_x
                .push(rhs_0[c * n_state_a..(c + 1) * n_state_a].to_vec());
            self.l_gamma_u
                .push(rhs_u[c * k_a..(c + 1) * k_a].to_vec());
        }
        self.l_cyber_x.clear();
        self.l_cyber_u.clear();
        for j in 0..m {
            let c = 1 + 2 * b + j;
            self.l_cyber_x
                .push(rhs_0[c * n_state_a..(c + 1) * n_state_a].to_vec());
            self.l_cyber_u
                .push(rhs_u[c * k_a..(c + 1) * k_a].to_vec());
        }

        // Helper to extract child bus `c_bus` `(d_theta, d_vm)` from `(x, u)`.
        let extract_child_bus_inc = |x: &[f64], u: &[f64], c_bus: usize| -> [f64; 2] {
            if c_bus >= n_active_a {
                return [0.0, 0.0];
            }
            let d_th = x[c_bus];
            let d_vm = if c_bus < npq_a {
                x[n_active_a + c_bus]
            } else if let Some(b_idx) = child_border.vm_border_of(c_bus) {
                u[b_idx]
            } else {
                0.0
            };
            [d_th, d_vm]
        };

        // 7. Project onto parent tie-lines: Delta F_Gamma, Delta J_{Gamma,Gamma}, U_tilde_{Gamma,c}.
        let dim = 2 * b;
        self.dj_gamma.assign_zeros(dim * dim);
        self.u_gamma_cyber.assign_zeros(dim * m);

        for (r, tie) in self.tie_lines.iter().enumerate() {
            let jga = j_ga_blocks[r];
            let d0_c = extract_child_bus_inc(&self.d0_x, &self.d0_u, tie.child_perm_bus);
            let df_r = [
                jga[0][0] * d0_c[0] + jga[0][1] * d0_c[1],
                jga[1][0] * d0_c[0] + jga[1][1] * d0_c[1],
            ];

            let mut dj_rr = [[0.0; 2]; 2];
            for q in 0..b {
                for local_col in 0..2 {
                    let col_q = 2 * q + local_col;
                    let l_c = extract_child_bus_inc(
                        &self.l_gamma_x[col_q],
                        &self.l_gamma_u[col_q],
                        tie.child_perm_bus,
                    );
                    let prod0 = jga[0][0] * l_c[0] + jga[0][1] * l_c[1];
                    let prod1 = jga[1][0] * l_c[0] + jga[1][1] * l_c[1];
                    let base0 = if r == q { j_gg_dir_blocks[r][0][local_col] } else { 0.0 };
                    let base1 = if r == q { j_gg_dir_blocks[r][1][local_col] } else { 0.0 };
                    let v0 = base0 - prod0;
                    let v1 = base1 - prod1;
                    self.dj_gamma[(2 * r) * dim + col_q] = v0;
                    self.dj_gamma[(2 * r + 1) * dim + col_q] = v1;
                    if r == q {
                        dj_rr[0][local_col] = v0;
                        dj_rr[1][local_col] = v1;
                    }
                }
            }

            // Stamp diagonal block & tie power into parent Channel A (`PortStampTable`, 0 fill-in!).
            parent_ports.accumulate(PortStampEntry {
                host_perm_s: tie.parent_perm_bus,
                s_port: s_parent_ties[r],
                dj: dj_rr,
                df: df_r,
                db: [0.0, 0.0],
                kappa: 0.0,
                rq_eff: 0.0,
            });

            // Project cyber commands onto parent tie-line bus `r`: U_tilde = -J_{Gamma,A} * L_c.
            for j in 0..m {
                let l_c = extract_child_bus_inc(
                    &self.l_cyber_x[j],
                    &self.l_cyber_u[j],
                    tie.child_perm_bus,
                );
                self.u_gamma_cyber[(2 * r) * m + j] =
                    -(jga[0][0] * l_c[0] + jga[0][1] * l_c[1]);
                self.u_gamma_cyber[(2 * r + 1) * m + j] =
                    -(jga[1][0] * l_c[0] + jga[1][1] * l_c[1]);
            }
        }

        let child_force_continue = self.child.state().force_continue;
        Ok((child_mismatch, child_force_continue))
    }

    /// Emit off-diagonal `b >= 2` tie-line coupling and active cross-area cyber commands
    /// into parent's Channel B (`BorderTable`) without ever modifying parent's CSC structure.
    pub fn emit_parent_borders(
        &mut self,
        parent_grid: &HostGrid,
        parent_ports: &PortStampTable,
        parent_border: &mut BorderTable,
        parent_state: &mut HostState,
        gamma_scale: f64,
    ) {
        let b = self.tie_lines.len();
        let m = self.cyber_commands.len();
        let dim = 2 * b;
        let npq = parent_grid.npq;
        let n_active = parent_grid.n_active();

        self.tie_border_handles.clear();
        self.cyber_border_handles.clear();

        // 1. Off-diagonal tie-line coupling (ONLY when b >= 2):
        //    [ J_parent       I_Gamma ] [ dx_parent ] = [ -F_parent ]
        //    [ -dJ_off        I       ] [ eta_Gamma ]   [ 0         ]
        if b >= 2 {
            for r in 0..b {
                let p_bus = self.tie_lines[r].parent_perm_bus;
                if p_bus >= n_active {
                    self.tie_border_handles.push((None, None));
                    continue;
                }
                let kappa_p = parent_ports.get_by_host(p_bus).map_or(0.0, |e| e.kappa);

                // Row P_r auxiliary variable eta_{P,r}
                let h_p = parent_border.alloc_port(None);
                {
                    let mut w_row = Vec::new();
                    let mut c_row = Vec::new();
                    c_row.push((h_p.0, 1.0));
                    for q in 0..b {
                        if q == r {
                            continue;
                        }
                        let q_bus = self.tie_lines[q].parent_perm_bus;
                        if q_bus >= n_active {
                            continue;
                        }
                        let val_th = self.dj_gamma[(2 * r) * dim + (2 * q)];
                        let val_vm = self.dj_gamma[(2 * r) * dim + (2 * q + 1)];
                        if val_th != 0.0 {
                            w_row.push((q_bus, -val_th));
                        }
                        if val_vm != 0.0 {
                            if q_bus < npq {
                                w_row.push((n_active + q_bus, -val_vm));
                            } else if let Some(b_col) = parent_border.vm_border_of(q_bus) {
                                c_row.push((b_col, -val_vm));
                            }
                        }
                    }
                    let port = parent_border.port_mut(h_p);
                    port.u_col.push((p_bus, 1.0));
                    port.w_row = w_row;
                    port.c_row = c_row;
                    port.phi = 0.0;
                }

                // Row Q_r auxiliary variable eta_{Q,r} (active if p_bus is PQ, saturated PV, or kappa_p != 0)
                let p_vm_border = parent_border.vm_border_of(p_bus);
                let h_q = if p_bus < npq || p_vm_border.is_some() || kappa_p != 0.0 {
                    let h = parent_border.alloc_port(None);
                    let mut w_row = Vec::new();
                    let mut c_row = Vec::new();
                    c_row.push((h.0, 1.0));
                    for q in 0..b {
                        if q == r {
                            continue;
                        }
                        let q_bus = self.tie_lines[q].parent_perm_bus;
                        if q_bus >= n_active {
                            continue;
                        }
                        let val_th = self.dj_gamma[(2 * r + 1) * dim + (2 * q)];
                        let val_vm = self.dj_gamma[(2 * r + 1) * dim + (2 * q + 1)];
                        if val_th != 0.0 {
                            w_row.push((q_bus, -val_th));
                        }
                        if val_vm != 0.0 {
                            if q_bus < npq {
                                w_row.push((n_active + q_bus, -val_vm));
                            } else if let Some(b_col) = parent_border.vm_border_of(q_bus) {
                                c_row.push((b_col, -val_vm));
                            }
                        }
                    }
                    let port = parent_border.port_mut(h);
                    if p_bus < npq {
                        port.u_col.push((n_active + p_bus, 1.0));
                    } else if kappa_p != 0.0 {
                        port.u_col.push((p_bus, -kappa_p));
                    }
                    port.w_row = w_row;
                    port.c_row = c_row;
                    port.phi = 0.0;
                    if let Some(pb) = p_vm_border {
                        parent_border.port_mut(BorderHandle(pb)).c_row.push((h.0, 1.0));
                    }
                    Some(h)
                } else {
                    None
                };

                self.tie_border_handles.push((Some(h_p), h_q));
            }
        }

        // 2. Cross-area cyber control commands (e.g., parent regulating a parent bus using BESS inside VPP).
        let mut extra = 0.0_f64;
        for j in 0..m {
            let cmd = &mut self.cyber_commands[j];
            if !cmd.enabled {
                self.cyber_border_handles.push(None);
                continue;
            }
            let t_bus = cmd.parent_target_perm_bus;
            let v_t = parent_state.v[t_bus].norm();
            let gamma = gamma_scale * cmd.b_scale;

            let a = cmd.lambda - cmd.lambda_max;
            let b_val = gamma * (v_t - cmd.v_set_pu);
            let c = cmd.lambda - cmd.lambda_min;
            let (mode, res) = if cmd.lambda_min >= cmd.lambda_max {
                (RemoteMode::AtMax, cmd.lambda - cmd.lambda_max)
            } else if b_val <= a {
                (RemoteMode::AtMax, a)
            } else if b_val >= c {
                (RemoteMode::AtMin, c)
            } else {
                (RemoteMode::Regulating, b_val)
            };
            cmd.mode = mode;
            let err = match mode {
                RemoteMode::Regulating => (v_t - cmd.v_set_pu).abs().max(res.abs()),
                RemoteMode::AtMin | RemoteMode::AtMax => res.abs(),
            };
            extra = extra.max(err);

            let handle = parent_border.alloc_port(None);
            self.cyber_border_handles.push(Some(handle));

            let mut u_col = Vec::new();
            let mut pv_c_injections: Vec<(usize, f64)> = Vec::new();
            if mode == RemoteMode::Regulating {
                for r in 0..b {
                    let p_bus = self.tie_lines[r].parent_perm_bus;
                    if p_bus >= n_active {
                        continue;
                    }
                    let u_p = self.u_gamma_cyber[(2 * r) * m + j];
                    let u_q = self.u_gamma_cyber[(2 * r + 1) * m + j];
                    let kappa_p = parent_ports.get_by_host(p_bus).map_or(0.0, |e| e.kappa);
                    let eff_p = u_p - kappa_p * u_q;
                    if eff_p != 0.0 {
                        u_col.push((p_bus, eff_p));
                    }
                    if u_q != 0.0 {
                        if p_bus < npq {
                            u_col.push((n_active + p_bus, u_q));
                        } else if let Some(pb) = parent_border.vm_border_of(p_bus) {
                            pv_c_injections.push((pb, u_q));
                        }
                    }
                }
            }

            let mut w_row = Vec::new();
            let mut c_row = Vec::new();
            match mode {
                RemoteMode::Regulating => {
                    if t_bus < npq {
                        w_row.push((n_active + t_bus, gamma));
                    } else if let Some(b_col) = parent_border.vm_border_of(t_bus) {
                        c_row.push((b_col, gamma));
                    }
                }
                RemoteMode::AtMin | RemoteMode::AtMax => {
                    c_row.push((handle.0, 1.0));
                }
            }

            let port = parent_border.port_mut(handle);
            port.u_col = u_col;
            port.w_row = w_row;
            port.c_row = c_row;
            port.phi = res;

            for (pb, val) in pv_c_injections {
                parent_border.port_mut(BorderHandle(pb)).c_row.push((handle.0, val));
            }
        }
        parent_state.extra_mismatch = parent_state.extra_mismatch.max(extra);
    }

    /// Phase 3a (`PostSet::ComputeDamping`): recover exact child increments `(dx_A, du_A)`
    /// from parent `(dx_Gamma, d_lambda_c)` and tighten parent's global positivity guard.
    pub fn compute_recovery_and_damping(
        &mut self,
        parent_grid: &HostGrid,
        parent_border: &BorderTable,
        parent_state: &mut HostState,
    ) {
        let b = self.tie_lines.len();
        let m = self.cyber_commands.len();
        if b == 0 {
            return;
        }
        let n_state_a = self.d0_x.len();
        let k_a = self.d0_u.len();

        let mut dx_a = self.d0_x.clone();
        let mut du_a = self.d0_u.clone();

        for (r, tie) in self.tie_lines.iter().enumerate() {
            let (dva_p, dvm_p) =
                host_bus_increment(parent_grid, parent_border, parent_state, tie.parent_perm_bus);
            let l_th_x = &self.l_gamma_x[2 * r];
            let l_vm_x = &self.l_gamma_x[2 * r + 1];
            for i in 0..n_state_a {
                dx_a[i] -= l_th_x[i] * dva_p + l_vm_x[i] * dvm_p;
            }
            let l_th_u = &self.l_gamma_u[2 * r];
            let l_vm_u = &self.l_gamma_u[2 * r + 1];
            for i in 0..k_a {
                du_a[i] -= l_th_u[i] * dva_p + l_vm_u[i] * dvm_p;
            }
        }

        self.cached_d_cyber.clear();
        self.cached_d_cyber.resize(m, 0.0);
        for j in 0..m {
            if let Some(h) = self.cyber_border_handles.get(j).copied().flatten() {
                let d_lam = parent_state.du[h.0];
                self.cached_d_cyber[j] = d_lam;
                if d_lam != 0.0 {
                    let lc_x = &self.l_cyber_x[j];
                    for i in 0..n_state_a {
                        dx_a[i] -= lc_x[i] * d_lam;
                    }
                    let lc_u = &self.l_cyber_u[j];
                    for i in 0..k_a {
                        du_a[i] -= lc_u[i] * d_lam;
                    }
                }
            }
        }

        // Guard child bus voltage positivity (`|V_i| >= 0.1`) and trust-region step size
        // (`|d_va| <= 0.5 rad`, `|d_vm| <= 0.35 pu`) so a saturating cyber command cannot blow up child angles.
        let child_grid = self.child.grid();
        let npq_a = child_grid.npq;
        let n_active_a = child_grid.n_active();
        let child_v = &self.child.state().v;
        let child_border = self.child.world().resource::<BorderTable>();
        let mut damp = parent_state.damping;
        for i in 0..n_active_a {
            let dva = dx_a[i].abs();
            if damp * dva > 0.5 {
                damp = damp.min(0.5 / dva);
            }
        }
        for i in 0..npq_a {
            let vm = child_v[i].norm();
            let dvm = dx_a[n_active_a + i];
            if damp * dvm.abs() > 0.35 {
                damp = damp.min(0.35 / dvm.abs());
            }
            if vm + damp * dvm < 0.1 {
                let allowed = (0.1 - vm) / dvm;
                if allowed > 0.0 {
                    damp = damp.min(0.5 * allowed);
                }
            }
        }
        for (b_idx, port) in child_border.ports().iter().enumerate() {
            if let Some(s) = port.host_pv_bus {
                let vm = child_v[s].norm();
                let dvm = du_a[b_idx];
                if damp * dvm.abs() > 0.35 {
                    damp = damp.min(0.35 / dvm.abs());
                }
                if vm + damp * dvm < 0.1 {
                    let allowed = (0.1 - vm) / dvm;
                    if allowed > 0.0 {
                        damp = damp.min(0.5 * allowed);
                    }
                }
            }
        }
        parent_state.damping = damp;
        self.cached_dx_child = dx_a;
        self.cached_du_child = du_a;
    }

    /// Phase 3b (`PostSet::ApplyUpdates`): apply `damping`-scaled child `SolverPost` & cyber updates.
    pub fn apply_recovery(&mut self, damping: f64) {
        if self.tie_lines.is_empty() {
            return;
        }
        {
            let mut st = self.child.world_mut().resource_mut::<HostState>();
            st.dx_0.copy_from_slice(&self.cached_dx_child);
            st.du = self.cached_du_child.clone();
            st.mode = SolveMode::Newton;
            st.damping = damping;
        }
        self.child.run_post();

        for (j, cmd) in self.cyber_commands.iter_mut().enumerate() {
            if !cmd.enabled {
                continue;
            }
            match cmd.mode {
                RemoteMode::Regulating => cmd.lambda += damping * self.cached_d_cyber[j],
                RemoteMode::AtMax => cmd.lambda = cmd.lambda_max,
                RemoteMode::AtMin => cmd.lambda = cmd.lambda_min,
            }
        }
    }
}

fn stamp_cyber_member_col(
    mem: &VppCyberMember,
    npq_a: usize,
    n_active_a: usize,
    child_ports: &PortStampTable,
    child_border: &BorderTable,
    rhs_0_col: &mut [f64],
    rhs_u_col: &mut [f64],
) {
    let g = mem.child_perm_bus;
    if g >= n_active_a {
        return;
    }
    let val = -mem.alpha;
    if g < npq_a {
        rhs_0_col[n_active_a + g] += val;
    } else if let Some(b_row) = child_border.vm_border_of(g) {
        rhs_u_col[b_row] += val;
    }
    if let Some(pe) = child_ports.get_by_host(g) {
        if pe.kappa != 0.0 {
            rhs_0_col[g] -= pe.kappa * val;
        }
    }
}

trait AssignZeros {
    fn assign_zeros(&mut self, len: usize);
}

impl AssignZeros for Vec<f64> {
    fn assign_zeros(&mut self, len: usize) {
        self.clear();
        self.resize(len, 0.0);
    }
}

// ============================================================================
// VirtualPowerPlantPlugin systems
// ============================================================================

fn vpp_reset_system<S: Solve + Default + Send + Sync + 'static>(
    mut q: Query<&mut VirtualPowerPlantMesh<S>>,
) {
    for mut vpp in &mut q {
        vpp.reset_for_solve();
    }
}

fn vpp_flush_commands_system<S: Solve + Default + Send + Sync + 'static>(
    mut pipe: ResMut<VppCommandPipe>,
    mut q: Query<&mut VirtualPowerPlantMesh<S>>,
) {
    if pipe.queue.is_empty() {
        return;
    }
    let cmds = std::mem::take(&mut pipe.queue);
    for cmd in cmds {
        match cmd {
            VppCommand::SetCyberEnabled {
                vpp_name,
                cmd_idx,
                enabled,
            } => {
                for mut vpp in &mut q {
                    if vpp.name == vpp_name {
                        if let Some(c) = vpp.cyber_commands.get_mut(cmd_idx) {
                            c.enabled = enabled;
                        }
                    }
                }
            }
            VppCommand::SetCyberSetpoint {
                vpp_name,
                cmd_idx,
                v_set_pu,
            } => {
                for mut vpp in &mut q {
                    if vpp.name == vpp_name {
                        if let Some(c) = vpp.cyber_commands.get_mut(cmd_idx) {
                            c.v_set_pu = v_set_pu;
                        }
                    }
                }
            }
        }
    }
}

fn vpp_pre_condense_system<S: Solve + Default + Send + Sync + 'static>(
    opts: Res<HostSolveOptions>,
    cfg: Res<QlimControlConfig>,
    mut ports: ResMut<PortStampTable>,
    mut state: ResMut<HostState>,
    mut q: Query<&mut VirtualPowerPlantMesh<S>>,
) {
    let iter = state.iter;
    let v_snap = state.v.clone();
    let inv_snap = state.inv_vmag.clone();
    let mut extra = 0.0_f64;
    let mut force_cont = false;

    for mut vpp in &mut q {
        match vpp.condense_into_parent(&v_snap, &inv_snap, iter, cfg.gamma_scale, &opts, &mut ports) {
            Ok((mis, fc)) => {
                extra = extra.max(mis);
                force_cont |= fc;
            }
            Err(err) => {
                state.last_error = Some(err);
                return;
            }
        }
    }
    state.extra_mismatch = state.extra_mismatch.max(extra);
    state.force_continue |= force_cont;
}

fn vpp_pre_emit_borders_system<S: Solve + Default + Send + Sync + 'static>(
    grid: Res<HostGrid>,
    ports: Res<PortStampTable>,
    cfg: Res<QlimControlConfig>,
    mut border: ResMut<BorderTable>,
    mut state: ResMut<HostState>,
    mut q: Query<&mut VirtualPowerPlantMesh<S>>,
) {
    for mut vpp in &mut q {
        vpp.emit_parent_borders(&grid, &ports, &mut border, &mut state, cfg.gamma_scale);
    }
}

fn vpp_post_damping_system<S: Solve + Default + Send + Sync + 'static>(
    grid: Res<HostGrid>,
    border: Res<BorderTable>,
    mut state: ResMut<HostState>,
    mut q: Query<&mut VirtualPowerPlantMesh<S>>,
) {
    if state.mode != SolveMode::Newton || state.last_error.is_some() {
        return;
    }
    for mut vpp in &mut q {
        vpp.compute_recovery_and_damping(&grid, &border, &mut state);
    }
}

fn vpp_post_apply_system<S: Solve + Default + Send + Sync + 'static>(
    state: Res<HostState>,
    mut q: Query<&mut VirtualPowerPlantMesh<S>>,
) {
    if state.mode != SolveMode::Newton || state.last_error.is_some() {
        return;
    }
    let damp = state.damping;
    for mut vpp in &mut q {
        vpp.apply_recovery(damp);
    }
}

/// Plugin enabling recursive [`VirtualPowerPlantMesh`] subdomains inside any [`KronHost`].
pub struct VirtualPowerPlantPlugin<S: Solve + Default + Send + Sync + 'static = DefaultSolver> {
    _marker: std::marker::PhantomData<S>,
}

impl<S: Solve + Default + Send + Sync + 'static> Default for VirtualPowerPlantPlugin<S> {
    fn default() -> Self {
        Self {
            _marker: std::marker::PhantomData,
        }
    }
}

impl<S: Solve + Default + Send + Sync + 'static> Plugin for VirtualPowerPlantPlugin<S> {
    fn build(&self, app: &mut App) {
        if !app.is_plugin_added::<ConstraintSchedulePlugin>() {
            app.add_plugins(ConstraintSchedulePlugin);
        }
        if !app.world().contains_resource::<VppCommandPipe>() {
            app.insert_resource(VppCommandPipe::default());
        }
        app.add_systems(SolverReset, vpp_reset_system::<S>);
        app.add_systems(
            SolverPre,
            (
                vpp_flush_commands_system::<S>.in_set(PreSet::FlushPluginCommands),
                vpp_pre_condense_system::<S>.in_set(PreSet::Condense1Port),
                vpp_pre_emit_borders_system::<S>.in_set(PreSet::EmitBorders),
            ),
        );
        app.add_systems(
            SolverPost,
            (
                vpp_post_damping_system::<S>.in_set(PostSet::ComputeDamping),
                vpp_post_apply_system::<S>.in_set(PostSet::ApplyUpdates),
            ),
        );
    }
}
