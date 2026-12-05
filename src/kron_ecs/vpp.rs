//! Recursive [`VirtualPowerPlantMesh`] (VPP) subdomain component & plugin.
//!
//! Wraps a complete nested [`KronHost`] connected to its parent host via:
//! - `b >= 1` physical AC tie-lines (`VppTieLine`);
//! - `m >= 0` optional cross-area cyber control commands (`VppCyberCommand`).
//!
//! Pure-matrix invariant:
//! - `b = 1, m = 0`: condenses 100% into parent's Channel A (`PortStampTable`) — zero fill-in.
//! - `b >= 2` or `m > 0`: diagonal tie blocks stamp into Channel A, while off-diagonal tie
//!   coupling and projected cyber columns enter Channel B (`BorderTable`) — parent's KLU
//!   symbolic factorization remains 100% invariant under live [`VppCommandPipe`] mutations.

use bevy_app::{App, Plugin};
use bevy_ecs::prelude::*;
use num_complex::Complex64;

use crate::{
    basic::solver::{DefaultSolver, Solve},
    qlim::kernels::RemoteMode,
};

use super::{
    contract::{
        BorderHandle, BorderTable, HostCommand, HostGrid, HostSolveOptions, HostState,
        PortStampEntry, PortStampTable, PostSet, PreSet, SolveMode, SolverPost, SolverPre,
        SolverReset,
    },
    host::KronHost,
    kernel::MatrixWorkspace,
    math::{
        DenseCols, TwoPortAdmittance, TwoPortLinearization, classify_scalar_rvc, tighten_vm_damping,
    },
    plugins::{ConstraintSchedulePlugin, QlimControlConfig, host_bus_increment},
};

const MAX_SUBDOMAIN_DVA_RAD: f64 = 0.5;
const MAX_SUBDOMAIN_DVM_PU: f64 = 0.35;

/// Self-documenting column layout for the multi-RHS subdomain condensation solve:
/// `[ residual | tie_ports (angle, vm per tie) | cyber_commands (1 scalar per command) ]`.
#[derive(Clone, Copy, Debug, Default)]
struct CondensationLayout {
    n_ties: usize,
    n_cyber: usize,
}

impl CondensationLayout {
    const RESIDUAL_COL: usize = 0;
    const DOFS_PER_TIE: usize = 2; // 0 = angle (theta), 1 = magnitude (|V|)

    #[inline]
    fn new(n_ties: usize, n_cyber: usize) -> Self {
        Self { n_ties, n_cyber }
    }

    #[inline]
    fn tie_dof_count(self) -> usize {
        self.n_ties * Self::DOFS_PER_TIE
    }

    #[inline]
    fn total_cols(self) -> usize {
        1 + self.tie_dof_count() + self.n_cyber
    }

    #[inline]
    fn tie_dof_col(self, tie_idx: usize, dof: usize) -> usize {
        debug_assert!(dof < Self::DOFS_PER_TIE);
        1 + tie_idx * Self::DOFS_PER_TIE + dof
    }

    #[inline]
    fn cyber_col(self, cmd_idx: usize) -> usize {
        1 + self.tie_dof_count() + cmd_idx
    }
}

/// Condensed `2b x 2b` tie-line stiffness blocks `Delta J[tie_r, tie_q]` (`2 x 2` per pair).
#[derive(Clone, Debug, Default)]
struct CondensedTieBlocks {
    n_ties: usize,
    blocks: Vec<[[f64; 2]; 2]>, // row-major `n_ties x n_ties`
}

impl CondensedTieBlocks {
    fn resize_zero(&mut self, n_ties: usize) {
        self.n_ties = n_ties;
        self.blocks.resize(n_ties * n_ties, [[0.0; 2]; 2]);
        self.blocks.fill([[0.0; 2]; 2]);
    }

    #[inline]
    fn block(&self, row_tie: usize, col_tie: usize) -> [[f64; 2]; 2] {
        self.blocks[row_tie * self.n_ties + col_tie]
    }

    #[inline]
    fn block_mut(&mut self, row_tie: usize, col_tie: usize) -> &mut [[f64; 2]; 2] {
        &mut self.blocks[row_tie * self.n_ties + col_tie]
    }
}

/// Reusable zero-allocation scratch buffers owned by one [`VirtualPowerPlantMesh`].
#[derive(Default)]
struct VppScratch {
    layout: CondensationLayout,
    tie_lin: Vec<TwoPortLinearization>,
    /// Multi-RHS solution `[d0_x | L_gamma_x | L_cyber_x]` (`n_state_child x total_cols`).
    sol_x: DenseCols,
    /// Multi-RHS border solution `[d0_u | L_gamma_u | L_cyber_u]` (`k_child x total_cols`).
    sol_u: DenseCols,
    /// Condensed tie-line stiffness blocks `Delta J_{Gamma, Gamma}`.
    dj_ties: CondensedTieBlocks,
    /// Projected Q-cyber columns `U_tilde[tie_r, cmd_j] = [u_P, u_Q]` (`n_ties x n_cyber`).
    u_cyber_ties: Vec<[f64; 2]>,
    /// Active Q-cyber border handles allocated in parent's `BorderTable`.
    cyber_handles: Vec<Option<BorderHandle>>,
    /// Localized P-interchange border handles allocated in child's own `BorderTable`.
    child_interchange_handles: Vec<Option<BorderHandle>>,
    /// Recovered child host & border increments cached between `ComputeDamping` and `ApplyUpdates`.
    recovered_dx: Vec<f64>,
    recovered_du: Vec<f64>,
    recovered_d_cyber: Vec<f64>,
}

/// One physical 2-port AC tie-line connecting `parent_perm_bus` to `child_perm_bus`.
///
/// Convention: `child.grid.y_host` already includes `y_cc` on `child_perm_bus`'s diagonal;
/// `parent.grid.y_host` excludes `y_pp` (stamped cleanly via `PortStampTable`).
#[derive(Clone, Copy, Debug)]
pub struct VppTieLine {
    pub parent_perm_bus: usize,
    pub child_perm_bus: usize,
    pub y_pp: Complex64,
    pub y_pc: Complex64,
    pub y_cp: Complex64,
    pub y_cc: Complex64,
}

impl VppTieLine {
    /// 2-port admittance oriented `(g = child, s = parent)` with `y_gg = 0` because
    /// `y_cc` is already baked into `child.grid.y_host`.
    #[inline]
    fn cross_admittance(&self) -> TwoPortAdmittance {
        TwoPortAdmittance {
            y_gg: Complex64::new(0.0, 0.0),
            y_gs: self.y_cp,
            y_sg: self.y_pc,
            y_ss: self.y_pp,
        }
    }
}

/// One participating internal device (e.g., BESS/generator inside the VPP) responding to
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

/// Cross-area cyber voltage-control command issued by the parent host to internal VPP devices.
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
            if m.q_min_pu.is_finite() {
                lambda_min = lambda_min.min((m.q_min_pu - m.q0_pu) / m.alpha);
            } else {
                lambda_min = f64::NEG_INFINITY;
            }
            if m.q_max_pu.is_finite() {
                lambda_max = lambda_max.max((m.q_max_pu - m.q0_pu) / m.alpha);
            } else {
                lambda_max = f64::INFINITY;
            }
        }
        let mut cmd = Self {
            enabled: true,
            parent_target_perm_bus,
            v_set_pu,
            b_scale: b_scale.max(1.0),
            lambda_min,
            lambda_max,
            lambda: 0.0,
            mode: RemoteMode::Regulating,
            members,
        };
        cmd.reset();
        cmd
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

/// One participating internal active-power actuator (area swing generator, AGC group,
/// renewable curtailment, or BESS) inside a [`VirtualPowerPlantMesh`].
///
/// Injects incremental active power `dp_at(lam) = clip(alpha * lam, dp_min_pu, dp_max_pu)`
/// on top of `child.grid.s_base_pu[child_perm_bus]`.
#[derive(Clone, Copy, Debug)]
pub struct VppActiveMember {
    pub child_perm_bus: usize,
    pub alpha: f64,
    /// Minimum incremental active power (p.u., typically `<= 0.0`, e.g., downward curtailment).
    pub dp_min_pu: f64,
    /// Maximum incremental active power (p.u., typically `>= 0.0`, e.g., upward reserve headroom).
    pub dp_max_pu: f64,
}

impl VppActiveMember {
    #[inline]
    pub fn dp_at(&self, lam: f64) -> f64 {
        (self.alpha * lam).clamp(self.dp_min_pu, self.dp_max_pu)
    }

    #[inline]
    pub fn is_unsaturated(&self, lam: f64, eps: f64) -> bool {
        let raw = self.alpha * lam;
        raw > self.dp_min_pu + eps && raw < self.dp_max_pu - eps
    }
}

/// Which tie-line active-power quantity (measured as receiving-end export from child to parent,
/// `P_export,r = -Re(s_s[r])`) is regulated or capped.
#[derive(Clone, Debug)]
pub enum VppInterchangeTarget {
    /// Total active power exported across all `b` tie-lines: `sum_r P_export,r` vs `p_limit_pu`.
    TotalInterface { p_limit_pu: f64 },
    /// Per-line upper limit across `b` tie-lines: `max_r (P_export,r - p_max_pu[r]) <= 0`.
    PerLineMax { p_max_pu: Vec<f64> },
}

/// One-sided vs two-sided complementarity clamping mode for [`VppActiveInterchange`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VppInterchangeKind {
    /// One-sided export transfer cap (`P <= P_max`): `lambda <= 0.0` (curtails only when overloaded).
    ExportCap,
    /// Fixed area interchange schedule (`P == P_sched`): `lambda in [lambda_min, lambda_max]`.
    FixedSchedule,
    /// One-sided import transfer cap (`P >= P_min`): `lambda >= 0.0` (boosts child gen only when under-limit).
    ImportCap,
}

/// Active-power twin of [`VppCyberCommand`]: Area Interchange Control / Tie-Line Transfer Cap.
///
/// Pairs 1 internal scalar dispatch/curtailment variable `lambda_P` inside the child VPP with
/// 1 Box-MCP border equation on the tie-line export flow(s) in the parent's `BorderTable`.
#[derive(Clone, Debug)]
pub struct VppActiveInterchange {
    pub enabled: bool,
    pub target: VppInterchangeTarget,
    pub kind: VppInterchangeKind,
    pub gamma: f64,
    pub lambda_min: f64,
    pub lambda_max: f64,
    pub lambda: f64,
    pub(crate) mode: RemoteMode,
    pub(crate) active_tie: usize,
    pub members: Vec<VppActiveMember>,
}

impl VppActiveInterchange {
    /// Create a general active-power interchange controller.
    pub fn new(
        target: VppInterchangeTarget,
        kind: VppInterchangeKind,
        mut members: Vec<VppActiveMember>,
    ) -> Self {
        let alpha_sum: f64 = members.iter().map(|m| m.alpha).sum();
        assert!(
            alpha_sum > 0.0,
            "VppActiveInterchange requires positive total alpha"
        );
        let mut lambda_min = f64::INFINITY;
        let mut lambda_max = f64::NEG_INFINITY;
        for m in &mut members {
            m.alpha /= alpha_sum;
            assert!(
                m.dp_min_pu <= m.dp_max_pu,
                "VppActiveMember requires dp_min_pu <= dp_max_pu"
            );
            if m.dp_min_pu.is_finite() {
                lambda_min = lambda_min.min(m.dp_min_pu / m.alpha);
            } else {
                lambda_min = f64::NEG_INFINITY;
            }
            if m.dp_max_pu.is_finite() {
                lambda_max = lambda_max.max(m.dp_max_pu / m.alpha);
            } else {
                lambda_max = f64::INFINITY;
            }
        }
        match kind {
            VppInterchangeKind::ExportCap => {
                lambda_max = lambda_max.min(0.0);
            }
            VppInterchangeKind::ImportCap => {
                lambda_min = lambda_min.max(0.0);
            }
            VppInterchangeKind::FixedSchedule => {}
        }
        let mut ic = Self {
            enabled: true,
            target,
            kind,
            gamma: 1.0,
            lambda_min,
            lambda_max,
            lambda: 0.0,
            mode: RemoteMode::Regulating,
            active_tie: 0,
            members,
        };
        ic.reset();
        ic
    }

    /// One-sided total interface export cap: `sum_r P_export,r <= p_max_pu`.
    pub fn export_cap(p_max_pu: f64, members: Vec<VppActiveMember>) -> Self {
        Self::new(
            VppInterchangeTarget::TotalInterface {
                p_limit_pu: p_max_pu,
            },
            VppInterchangeKind::ExportCap,
            members,
        )
    }

    /// One-sided per-tie-line export cap: `P_export,r <= p_max_pu[r]` for every tie-line `r`.
    pub fn per_line_export_cap(p_max_pu: Vec<f64>, members: Vec<VppActiveMember>) -> Self {
        Self::new(
            VppInterchangeTarget::PerLineMax { p_max_pu },
            VppInterchangeKind::ExportCap,
            members,
        )
    }

    /// Fixed area interchange schedule: `sum_r P_export,r == p_sched_pu`.
    pub fn fixed_schedule(p_sched_pu: f64, members: Vec<VppActiveMember>) -> Self {
        Self::new(
            VppInterchangeTarget::TotalInterface {
                p_limit_pu: p_sched_pu,
            },
            VppInterchangeKind::FixedSchedule,
            members,
        )
    }

    pub fn reset(&mut self) {
        self.lambda = 0.0_f64.clamp(self.lambda_min, self.lambda_max);
        self.active_tie = 0;
        self.mode = if self.lambda_min >= self.lambda_max {
            RemoteMode::AtMax
        } else {
            match self.kind {
                VppInterchangeKind::ExportCap => RemoteMode::AtMax,
                VppInterchangeKind::ImportCap => RemoteMode::AtMin,
                VppInterchangeKind::FixedSchedule => RemoteMode::Regulating,
            }
        };
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn mode(&self) -> RemoteMode {
        self.mode
    }

    /// True when the interchange controller is actively regulating the interface/line limit.
    #[inline]
    pub fn is_regulating(&self) -> bool {
        self.mode == RemoteMode::Regulating
    }

    /// True when the controller has saturated at its lower dispatch/curtailment bound (`lambda_min`).
    #[inline]
    pub fn is_at_min(&self) -> bool {
        self.mode == RemoteMode::AtMin
    }

    /// True when the controller has saturated at its upper bound (`lambda_max`, e.g., unconstrained `0.0` for `ExportCap`).
    #[inline]
    pub fn is_at_max(&self) -> bool {
        self.mode == RemoteMode::AtMax
    }

    #[inline]
    pub fn active_tie(&self) -> usize {
        self.active_tie
    }

    /// Total incremental active power currently injected by all members (p.u.; negative = curtailment).
    pub fn total_dispatch_delta_pu(&self) -> f64 {
        self.members.iter().map(|m| m.dp_at(self.lambda)).sum()
    }

    /// Evaluate `(p_measured, p_setpoint, active_tie_idx)` from current tie-line linearizations.
    fn evaluate_measurement(&self, tie_lin: &[TwoPortLinearization]) -> (f64, f64, usize) {
        match &self.target {
            VppInterchangeTarget::TotalInterface { p_limit_pu } => {
                let p_tot: f64 = tie_lin.iter().map(|l| -l.s_s.re).sum();
                (p_tot, *p_limit_pu, 0)
            }
            VppInterchangeTarget::PerLineMax { p_max_pu } => {
                debug_assert_eq!(p_max_pu.len(), tie_lin.len());
                let mut best_r = 0usize;
                let mut best_excess = f64::NEG_INFINITY;
                for (r, (lin, &pmax)) in tie_lin.iter().zip(p_max_pu.iter()).enumerate() {
                    let excess = (-lin.s_s.re) - pmax;
                    if excess > best_excess {
                        best_excess = excess;
                        best_r = r;
                    }
                }
                (-tie_lin[best_r].s_s.re, p_max_pu[best_r], best_r)
            }
        }
    }

    #[inline]
    fn includes_tie(&self, tie_idx: usize) -> bool {
        match self.target {
            VppInterchangeTarget::TotalInterface { .. } => true,
            VppInterchangeTarget::PerLineMax { .. } => tie_idx == self.active_tie,
        }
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
    SetInterchangeEnabled {
        vpp_name: String,
        idx: usize,
        enabled: bool,
    },
    SetInterchangeTarget {
        vpp_name: String,
        idx: usize,
        target: VppInterchangeTarget,
    },
}

/// Deterministic FIFO command pipe for VPP cyber controls.
#[derive(Resource, Default, Clone, Debug)]
pub struct VppCommandPipe {
    pub queue: Vec<VppCommand>,
}

/// Recursive Virtual Power Plant component wrapping a complete nested [`KronHost`].
#[derive(Component)]
pub struct VirtualPowerPlantMesh<S: Solve + Default + Send + Sync + 'static = DefaultSolver> {
    pub name: String,
    pub child: KronHost<S>,
    pub tie_lines: Vec<VppTieLine>,
    pub cyber_commands: Vec<VppCyberCommand>,
    pub active_interchanges: Vec<VppActiveInterchange>,
    scratch: VppScratch,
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
            active_interchanges: Vec::new(),
            scratch: VppScratch::default(),
        }
    }

    /// Attach an active-power area-interchange / tie-line transfer cap controller.
    pub fn with_active_interchange(mut self, ic: VppActiveInterchange) -> Self {
        self.active_interchanges.push(ic);
        self
    }

    /// Receiving-end complex power delivered from child VPP into parent host on each tie-line (`-s_s`).
    pub fn tie_export_flows_pu(&self) -> Vec<Complex64> {
        self.scratch.tie_lin.iter().map(|l| -l.s_s).collect()
    }

    /// Total receiving-end active power exported from child VPP into parent host (p.u.).
    pub fn total_export_p_pu(&self) -> f64 {
        self.scratch.tie_lin.iter().map(|l| -l.s_s.re).sum()
    }

    pub fn reset_for_solve(&mut self) {
        self.child.push_command(HostCommand::ResetVoltagesToInit);
        self.child.flush_commands();
        self.child.world_mut().run_schedule(SolverReset);
        for cmd in &mut self.cyber_commands {
            cmd.reset();
        }
        for ic in &mut self.active_interchanges {
            ic.reset();
        }
        self.scratch.cyber_handles.clear();
        self.scratch.child_interchange_handles.clear();
    }

    /// Condense this VPP wrt its physical tie-lines and remote Q-cyber commands
    /// (zero hot-loop clones!).
    ///
    /// Boundary-targeted [`VppActiveInterchange`] constraints are 100% localized inside the
    /// child's own [`BorderTable`] and condensed out before touching the parent (`b = 1`
    /// produces zero parent Schur ports).
    ///
    /// Returns `(child_max_mismatch, child_force_continue)`.
    pub fn condense_into_parent(
        &mut self,
        parent_v: &[Complex64],
        parent_vm: &[f64],
        parent_inv_vm: &[f64],
        parent_iter: usize,
        gamma_scale: f64,
        parent_opts: &HostSolveOptions,
        parent_ports: &mut PortStampTable,
    ) -> Result<(f64, bool), String> {
        if self.tie_lines.is_empty() {
            return Ok((0.0, false));
        }

        // 1. Refresh child grid power and linearize all physical tie-lines against current voltages.
        self.child.prepare_iteration(parent_iter);
        self.linearize_tie_lines(parent_v, parent_vm, parent_inv_vm);

        // 2. Classify cross-area Q-cyber and localized P-interchange active sets, then stamp boundary terms into child.
        self.classify_cyber_commands(parent_vm, gamma_scale);
        let ic_flipped = self.classify_active_interchanges();
        self.inject_boundary_into_child();

        // 3. Run child's own `SolverPre`, emit localized P-interchange borders into child's `BorderTable`,
        //    assemble residual, and factor `J_AA` ONCE in `Condense` mode.
        self.child.run_pre();
        self.emit_child_interchange_borders();
        let child_mismatch = self.child.assemble_residual();
        self.child.world_mut().resource_mut::<HostState>().mode = SolveMode::Condense;
        self.child.run_update()?;

        // 4. Solve `[d0 | L_gamma | L_cyber]` through child's bordered Jacobian (including localized P-interchange).
        self.solve_child_sensitivities(parent_opts)?;

        // 5. Project sensitivities onto parent tie ports (stamping diagonal blocks into Channel A).
        self.project_onto_parent_ports(parent_ports);

        Ok((
            child_mismatch,
            self.child.state().force_continue || ic_flipped,
        ))
    }

    /// Emit off-diagonal `b >= 2` tie-line coupling and cross-area cyber commands into parent Channel B.
    pub fn emit_parent_borders(
        &mut self,
        parent_grid: &HostGrid,
        parent_ports: &PortStampTable,
        parent_border: &mut BorderTable,
        parent_state: &mut HostState,
        gamma_scale: f64,
    ) {
        if self.tie_lines.len() >= 2 {
            self.emit_off_diagonal_tie_borders(parent_grid, parent_ports, parent_border);
        }
        self.emit_cyber_command_borders(
            parent_grid,
            parent_ports,
            parent_border,
            parent_state,
            gamma_scale,
        );
    }

    /// Phase 3a (`PostSet::ComputeDamping`): recover child increments `(dx_A, du_A)` and
    /// tighten parent's global damping scalar.
    pub fn compute_recovery_and_damping(
        &mut self,
        parent_grid: &HostGrid,
        parent_border: &BorderTable,
        parent_state: &mut HostState,
    ) {
        if self.tie_lines.is_empty() {
            return;
        }
        self.combine_recovered_child_step(parent_grid, parent_border, parent_state);
        parent_state.damping = self.tighten_child_damping(parent_state.damping);
    }

    /// Phase 3b (`PostSet::ApplyUpdates`): push damped step into child `SolverPost` and update cyber scalars.
    pub fn apply_recovery(&mut self, damping: f64) {
        if self.tie_lines.is_empty() {
            return;
        }
        {
            let mut st = self.child.world_mut().resource_mut::<HostState>();
            st.dx_0.copy_from_slice(&self.scratch.recovered_dx);
            st.du.clear();
            st.du.extend_from_slice(&self.scratch.recovered_du);
            st.mode = SolveMode::Newton;
            st.damping = damping;
        }
        self.child.run_post();

        for (j, cmd) in self.cyber_commands.iter_mut().enumerate() {
            if !cmd.enabled {
                continue;
            }
            match cmd.mode {
                RemoteMode::Regulating => cmd.lambda += damping * self.scratch.recovered_d_cyber[j],
                RemoteMode::AtMax => cmd.lambda = cmd.lambda_max,
                RemoteMode::AtMin => cmd.lambda = cmd.lambda_min,
            }
        }
        for (i, ic) in self.active_interchanges.iter_mut().enumerate() {
            if !ic.enabled {
                continue;
            }
            match ic.mode {
                RemoteMode::Regulating => {
                    if let Some(h) = self
                        .scratch
                        .child_interchange_handles
                        .get(i)
                        .copied()
                        .flatten()
                    {
                        ic.lambda += damping * self.scratch.recovered_du[h.0];
                    }
                }
                RemoteMode::AtMax => ic.lambda = ic.lambda_max,
                RemoteMode::AtMin => ic.lambda = ic.lambda_min,
            }
        }
    }

    // ------------------------------------------------------------------------
    // Focused internal steps (each reads as one clean mathematical operation)
    // ------------------------------------------------------------------------

    fn linearize_tie_lines(
        &mut self,
        parent_v: &[Complex64],
        parent_vm: &[f64],
        parent_inv_vm: &[f64],
    ) {
        self.scratch.tie_lin.clear();
        let tie_lines = &self.tie_lines;
        let tie_lin = &mut self.scratch.tie_lin;
        let child_state = self.child.state();
        for tie in tie_lines {
            let c = tie.child_perm_bus;
            let p = tie.parent_perm_bus;
            tie_lin.push(tie.cross_admittance().linearize(
                child_state.v[c],
                child_state.v_m[c],
                child_state.inv_vmag[c],
                parent_v[p],
                parent_vm[p],
                parent_inv_vm[p],
            ));
        }
    }

    fn classify_cyber_commands(&mut self, parent_vm: &[f64], gamma_scale: f64) {
        for cmd in &mut self.cyber_commands {
            if !cmd.enabled {
                continue;
            }
            let (mode, _) = classify_scalar_rvc(
                cmd.lambda,
                parent_vm[cmd.parent_target_perm_bus],
                cmd.v_set_pu,
                cmd.lambda_min,
                cmd.lambda_max,
                gamma_scale * cmd.b_scale,
                cmd.mode,
                true,
            );
            cmd.mode = mode;
        }
    }

    fn classify_active_interchanges(&mut self) -> bool {
        let mut flipped = false;
        let tie_lin = &self.scratch.tie_lin;
        for ic in &mut self.active_interchanges {
            if !ic.enabled {
                continue;
            }
            let (p_meas, p_set, r_star) = ic.evaluate_measurement(tie_lin);
            let prev_mode = ic.mode;
            let prev_tie = ic.active_tie;
            let (mode, _) = classify_scalar_rvc(
                ic.lambda,
                p_meas,
                p_set,
                ic.lambda_min,
                ic.lambda_max,
                ic.gamma,
                ic.mode,
                true,
            );
            ic.mode = mode;
            ic.active_tie = r_star;
            if mode != prev_mode || r_star != prev_tie {
                flipped = true;
            }
        }
        flipped
    }

    fn inject_boundary_into_child(&mut self) {
        let tie_lines = &self.tie_lines;
        let cyber_commands = &self.cyber_commands;
        let active_interchanges = &self.active_interchanges;
        let tie_lin = &self.scratch.tie_lin;

        let mut child_ports = self.child.world_mut().resource_mut::<PortStampTable>();
        for (tie, lin) in tie_lines.iter().zip(tie_lin.iter()) {
            child_ports.accumulate(PortStampEntry {
                host_perm_s: tie.child_perm_bus,
                s_port: lin.s_g,
                dj: lin.j_gg,
                ..Default::default()
            });
        }
        for cmd in cyber_commands {
            if !cmd.enabled {
                continue;
            }
            for mem in &cmd.members {
                child_ports.accumulate(PortStampEntry {
                    host_perm_s: mem.child_perm_bus,
                    s_port: Complex64::new(0.0, -mem.q_at(cmd.lambda)),
                    ..Default::default()
                });
            }
        }
        for ic in active_interchanges {
            if !ic.enabled {
                continue;
            }
            for mem in &ic.members {
                child_ports.accumulate(PortStampEntry {
                    host_perm_s: mem.child_perm_bus,
                    s_port: Complex64::new(-mem.dp_at(ic.lambda), 0.0),
                    ..Default::default()
                });
            }
        }
    }

    /// Emit boundary-targeted [`VppActiveInterchange`] constraints directly into the child's own
    /// `BorderTable` so they condense 100% locally with zero parent Schur ports.
    fn emit_child_interchange_borders(&mut self) {
        self.scratch.child_interchange_handles.clear();
        if self.active_interchanges.is_empty() {
            return;
        }

        let tie_lines = &self.tie_lines;
        let tie_lin = &self.scratch.tie_lin;
        let active_interchanges = &self.active_interchanges;
        let handles_out = &mut self.scratch.child_interchange_handles;

        self.child
            .world_mut()
            .resource_scope(|world, grid: Mut<HostGrid>| {
                let npq_a = grid.npq;
                let n_active_a = grid.n_active();
                let mut extra = 0.0_f64;

                {
                    let mut child_border = world.resource_mut::<BorderTable>();
                    for ic in active_interchanges {
                        if !ic.enabled {
                            handles_out.push(None);
                            continue;
                        }
                        let (p_meas, p_set, _) = ic.evaluate_measurement(tie_lin);
                        let (_, res) = classify_scalar_rvc(
                            ic.lambda,
                            p_meas,
                            p_set,
                            ic.lambda_min,
                            ic.lambda_max,
                            ic.gamma,
                            ic.mode,
                            true,
                        );
                        let handle = child_border.alloc_port(None);
                        handles_out.push(Some(handle));

                        let (port, perm_to_vm) = child_border.port_mut_with_vm_map(handle);
                        port.u_col.clear();
                        port.w_row.clear();
                        port.c_row.clear();

                        if ic.mode == RemoteMode::Regulating {
                            extra = extra.max((p_meas - p_set).abs());
                            stamp_active_interchange_u_col(ic, n_active_a, &mut port.u_col);
                            for (r, tie) in tie_lines.iter().enumerate() {
                                if !ic.includes_tie(r) {
                                    continue;
                                }
                                let c_bus = tie.child_perm_bus;
                                if c_bus >= n_active_a {
                                    continue;
                                }
                                let j_sg = tie_lin[r].j_sg;
                                let d_theta = -ic.gamma * j_sg[0][0];
                                let d_vm = -ic.gamma * j_sg[0][1];
                                if d_theta != 0.0 {
                                    port.w_row.push((c_bus, d_theta));
                                }
                                if d_vm != 0.0 {
                                    if c_bus < npq_a {
                                        port.w_row.push((n_active_a + c_bus, d_vm));
                                    } else if perm_to_vm[c_bus] != usize::MAX {
                                        port.c_row.push((perm_to_vm[c_bus], d_vm));
                                    }
                                }
                            }
                            port.phi = ic.gamma * (p_meas - p_set);
                        } else {
                            port.c_row.push((handle.0, 1.0));
                            port.phi = res;
                        }
                    }
                }

                let mut child_state = world.resource_mut::<HostState>();
                child_state.extra_mismatch = child_state.extra_mismatch.max(extra);
            });
    }

    fn solve_child_sensitivities(&mut self, parent_opts: &HostSolveOptions) -> Result<(), String> {
        let layout = CondensationLayout::new(self.tie_lines.len(), self.cyber_commands.len());
        self.scratch.layout = layout;

        let tie_lines = &self.tie_lines;
        let cyber_commands = &self.cyber_commands;
        let active_interchanges = &self.active_interchanges;
        let child_ic_handles = &self.scratch.child_interchange_handles;
        let tie_lin = &self.scratch.tie_lin;
        let sol_x = &mut self.scratch.sol_x;
        let sol_u = &mut self.scratch.sol_u;
        let mut solve_err: Option<String> = None;

        // Zero-clone scoped borrow of child's immutable grid, channels, state, and linear workspace.
        self.child
            .world_mut()
            .resource_scope(|world, grid: Mut<HostGrid>| {
                world.resource_scope(|world, child_ports: Mut<PortStampTable>| {
                    world.resource_scope(|world, child_border: Mut<BorderTable>| {
                        world.resource_scope(|world, child_state: Mut<HostState>| {
                            let n_state = grid.n_state();
                            let n_active = grid.n_active();
                            let npq = grid.npq;
                            let k_child = child_border.len();

                            sol_x.resize_zero(n_state, layout.total_cols());
                            sol_u.resize_zero(k_child, layout.total_cols());

                            // Residual column: `sol_x[:, 0]` already holds `-J_AA^{-1} F_A` from `Condense` update.
                            sol_x
                                .col_mut(CondensationLayout::RESIDUAL_COL)
                                .copy_from_slice(&child_state.dx_0);
                            let res_u = sol_u.col_mut(CondensationLayout::RESIDUAL_COL);
                            for (i, port) in child_border.ports().iter().enumerate() {
                                res_u[i] = -port.phi;
                            }

                            // Tie-line sensitivity columns `J_{A, Gamma}` & `W_{A, Gamma}`.
                            for (r, tie) in tie_lines.iter().enumerate() {
                                let c_bus = tie.child_perm_bus;
                                let j_gs = tie_lin[r].j_gs;
                                let j_ss_dir = tie_lin[r].j_ss_dir;
                                let kappa = if c_bus < n_active {
                                    child_ports.get_by_host(c_bus).map_or(0.0, |e| e.kappa)
                                } else {
                                    0.0
                                };
                                for dof in 0..CondensationLayout::DOFS_PER_TIE {
                                    let col = layout.tie_dof_col(r, dof);
                                    if c_bus < n_active {
                                        let col_x = sol_x.col_mut(col);
                                        col_x[c_bus] += j_gs[0][dof] - kappa * j_gs[1][dof];
                                        if c_bus < npq {
                                            col_x[n_active + c_bus] += j_gs[1][dof];
                                        } else if let Some(b_row) = child_border.vm_border_of(c_bus)
                                        {
                                            sol_u.col_mut(col)[b_row] += j_gs[1][dof];
                                        }
                                    }
                                    // Direct parent-voltage coupling into localized P-interchange border rows:
                                    // `W_{ic, Gamma}[r, dof] = -gamma * d(P_s[r]) / d(x_p[r, dof])`.
                                    for (i, ic) in active_interchanges.iter().enumerate() {
                                        if ic.enabled
                                            && ic.mode == RemoteMode::Regulating
                                            && ic.includes_tie(r)
                                        {
                                            if let Some(h) = child_ic_handles[i] {
                                                sol_u.col_mut(col)[h.0] +=
                                                    -ic.gamma * j_ss_dir[0][dof];
                                            }
                                        }
                                    }
                                }
                            }

                            // Remote Q-cyber sensitivity columns `U_{A, c}`.
                            for (j, cmd) in cyber_commands.iter().enumerate() {
                                if !cmd.enabled || cmd.mode != RemoteMode::Regulating {
                                    continue;
                                }
                                let col = layout.cyber_col(j);
                                stamp_cyber_command_column(
                                    cmd,
                                    npq,
                                    n_active,
                                    &child_ports,
                                    &child_border,
                                    sol_x.col_mut(col),
                                    sol_u.col_mut(col),
                                );
                            }

                            let mut ws = world.resource_mut::<MatrixWorkspace<S>>();
                            if let Err(err) = ws.solve_bordered_multi_rhs(
                                n_state,
                                &child_border,
                                parent_opts,
                                true,
                                sol_x,
                                sol_u,
                            ) {
                                solve_err = Some(err);
                            }
                        });
                    });
                });
            });

        if let Some(err) = solve_err {
            return Err(format!("VPP '{}' condensation failed: {err}", self.name));
        }
        Ok(())
    }

    fn project_onto_parent_ports(&mut self, parent_ports: &mut PortStampTable) {
        let layout = self.scratch.layout;
        let b = self.tie_lines.len();
        let m = self.cyber_commands.len();

        let n_active_a = self.child.grid().n_active();
        let npq_a = self.child.grid().npq;
        let perm_to_vm_a = self
            .child
            .world()
            .resource::<BorderTable>()
            .perm_to_vm_border();

        let extract_child_dof =
            |col_idx: usize, c_bus: usize, sol_x: &DenseCols, sol_u: &DenseCols| -> [f64; 2] {
                if c_bus >= n_active_a {
                    return [0.0, 0.0];
                }
                let x = sol_x.col(col_idx);
                let d_vm = if c_bus < npq_a {
                    x[n_active_a + c_bus]
                } else {
                    let b_idx = perm_to_vm_a[c_bus];
                    if b_idx != usize::MAX {
                        sol_u.col(col_idx)[b_idx]
                    } else {
                        0.0
                    }
                };
                [x[c_bus], d_vm]
            };

        self.scratch.dj_ties.resize_zero(b);
        self.scratch.u_cyber_ties.resize(b * m, [0.0; 2]);
        self.scratch.u_cyber_ties.fill([0.0; 2]);

        for (r, tie) in self.tie_lines.iter().enumerate() {
            let lin = self.scratch.tie_lin[r];
            let j_sg = lin.j_sg;

            // Condensed residual shift `Delta F_r = J_{Gamma, A} * d0_child`.
            let d0_c = extract_child_dof(
                CondensationLayout::RESIDUAL_COL,
                tie.child_perm_bus,
                &self.scratch.sol_x,
                &self.scratch.sol_u,
            );
            let df_r = [
                j_sg[0][0] * d0_c[0] + j_sg[0][1] * d0_c[1],
                j_sg[1][0] * d0_c[0] + j_sg[1][1] * d0_c[1],
            ];

            // Condensed tie stiffness `Delta J[r, q] = delta_{rq} J_{ss,dir} - J_{sg} L_Gamma[q]`.
            for q in 0..b {
                let mut blk = if r == q { lin.j_ss_dir } else { [[0.0; 2]; 2] };
                for dof in 0..CondensationLayout::DOFS_PER_TIE {
                    let l_c = extract_child_dof(
                        layout.tie_dof_col(q, dof),
                        tie.child_perm_bus,
                        &self.scratch.sol_x,
                        &self.scratch.sol_u,
                    );
                    blk[0][dof] -= j_sg[0][0] * l_c[0] + j_sg[0][1] * l_c[1];
                    blk[1][dof] -= j_sg[1][0] * l_c[0] + j_sg[1][1] * l_c[1];
                }
                *self.scratch.dj_ties.block_mut(r, q) = blk;
            }

            // Stamp diagonal tie block & power flow into parent Channel A (zero fill-in!).
            parent_ports.accumulate(PortStampEntry {
                host_perm_s: tie.parent_perm_bus,
                s_port: lin.s_s,
                dj: self.scratch.dj_ties.block(r, r),
                df: df_r,
                ..Default::default()
            });

            // Projected Q-cyber columns `U_tilde[r, j] = -J_{sg} * L_cyber[j]`.
            for j in 0..m {
                let l_c = extract_child_dof(
                    layout.cyber_col(j),
                    tie.child_perm_bus,
                    &self.scratch.sol_x,
                    &self.scratch.sol_u,
                );
                self.scratch.u_cyber_ties[r * m + j] = [
                    -(j_sg[0][0] * l_c[0] + j_sg[0][1] * l_c[1]),
                    -(j_sg[1][0] * l_c[0] + j_sg[1][1] * l_c[1]),
                ];
            }
        }
    }

    /// Emit exact auxiliary border ports `[J_parent, I_Gamma; -dJ_off, I]` for `b >= 2` tie-lines.
    fn emit_off_diagonal_tie_borders(
        &self,
        parent_grid: &HostGrid,
        parent_ports: &PortStampTable,
        parent_border: &mut BorderTable,
    ) {
        let b = self.tie_lines.len();
        let npq = parent_grid.npq;
        let n_active = parent_grid.n_active();

        for r in 0..b {
            let p_bus = self.tie_lines[r].parent_perm_bus;
            if p_bus >= n_active {
                continue;
            }
            let kappa_p = parent_ports.get_by_host(p_bus).map_or(0.0, |e| e.kappa);

            // Active-power off-diagonal port `eta_{P,r}`.
            let h_p = parent_border.alloc_port(None);
            self.fill_tie_aux_port(parent_border, h_p, r, 0, npq, n_active, Some((p_bus, 1.0)));

            // Reactive-power off-diagonal port `eta_{Q,r}` (when bus `p_bus` has an active Q row).
            let p_vm_border = parent_border.vm_border_of(p_bus);
            let u_q = if p_bus < npq {
                Some((n_active + p_bus, 1.0))
            } else if kappa_p != 0.0 {
                Some((p_bus, -kappa_p))
            } else {
                None
            };
            if u_q.is_some() || p_vm_border.is_some() {
                let h_q = parent_border.alloc_port(None);
                self.fill_tie_aux_port(parent_border, h_q, r, 1, npq, n_active, u_q);
                if let Some(pb) = p_vm_border {
                    parent_border
                        .port_mut(BorderHandle(pb))
                        .c_row
                        .push((h_q.0, 1.0));
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn fill_tie_aux_port(
        &self,
        parent_border: &mut BorderTable,
        handle: BorderHandle,
        row_tie: usize,
        eq_dof: usize,
        npq: usize,
        n_active: usize,
        u_entry: Option<(usize, f64)>,
    ) {
        let (port, perm_to_vm) = parent_border.port_mut_with_vm_map(handle);
        port.u_col.clear();
        port.w_row.clear();
        port.c_row.clear();
        if let Some(u) = u_entry {
            port.u_col.push(u);
        }
        port.c_row.push((handle.0, 1.0));
        for q in 0..self.tie_lines.len() {
            if q == row_tie {
                continue;
            }
            let q_bus = self.tie_lines[q].parent_perm_bus;
            if q_bus >= n_active {
                continue;
            }
            let blk = self.scratch.dj_ties.block(row_tie, q);
            if blk[eq_dof][0] != 0.0 {
                port.w_row.push((q_bus, -blk[eq_dof][0]));
            }
            if blk[eq_dof][1] != 0.0 {
                if q_bus < npq {
                    port.w_row.push((n_active + q_bus, -blk[eq_dof][1]));
                } else if perm_to_vm[q_bus] != usize::MAX {
                    port.c_row.push((perm_to_vm[q_bus], -blk[eq_dof][1]));
                }
            }
        }
        port.phi = 0.0;
    }

    fn emit_cyber_command_borders(
        &mut self,
        parent_grid: &HostGrid,
        parent_ports: &PortStampTable,
        parent_border: &mut BorderTable,
        parent_state: &mut HostState,
        gamma_scale: f64,
    ) {
        let b = self.tie_lines.len();
        let m = self.cyber_commands.len();
        let npq = parent_grid.npq;
        let n_active = parent_grid.n_active();

        self.scratch.cyber_handles.clear();
        let mut extra = 0.0_f64;

        for j in 0..m {
            let cmd = &mut self.cyber_commands[j];
            if !cmd.enabled {
                self.scratch.cyber_handles.push(None);
                continue;
            }
            let t_bus = cmd.parent_target_perm_bus;
            let v_t = parent_state.v_m[t_bus];
            let gamma = gamma_scale * cmd.b_scale;
            let (mode, res) = classify_scalar_rvc(
                cmd.lambda,
                v_t,
                cmd.v_set_pu,
                cmd.lambda_min,
                cmd.lambda_max,
                gamma,
                cmd.mode,
                true,
            );
            cmd.mode = mode;

            let err = match mode {
                RemoteMode::Regulating => (v_t - cmd.v_set_pu).abs().max(res.abs()),
                RemoteMode::AtMin | RemoteMode::AtMax => res.abs(),
            };
            extra = extra.max(err);

            let handle = parent_border.alloc_port(None);
            self.scratch.cyber_handles.push(Some(handle));

            let mut pv_c_injections: Vec<(usize, f64)> = Vec::new();
            let (port, perm_to_vm) = parent_border.port_mut_with_vm_map(handle);
            port.u_col.clear();
            port.w_row.clear();
            port.c_row.clear();

            if mode == RemoteMode::Regulating {
                for r in 0..b {
                    let p_bus = self.tie_lines[r].parent_perm_bus;
                    if p_bus >= n_active {
                        continue;
                    }
                    let [u_p, u_q] = self.scratch.u_cyber_ties[r * m + j];
                    let kappa_p = parent_ports.get_by_host(p_bus).map_or(0.0, |e| e.kappa);
                    let eff_p = u_p - kappa_p * u_q;
                    if eff_p != 0.0 {
                        port.u_col.push((p_bus, eff_p));
                    }
                    if u_q != 0.0 {
                        if p_bus < npq {
                            port.u_col.push((n_active + p_bus, u_q));
                        } else if perm_to_vm[p_bus] != usize::MAX {
                            pv_c_injections.push((perm_to_vm[p_bus], u_q));
                        }
                    }
                }
                if t_bus < npq {
                    port.w_row.push((n_active + t_bus, gamma));
                } else if perm_to_vm[t_bus] != usize::MAX {
                    port.c_row.push((perm_to_vm[t_bus], gamma));
                }
            } else {
                port.c_row.push((handle.0, 1.0));
            }
            port.phi = res;

            for (pb, val) in pv_c_injections {
                parent_border
                    .port_mut(BorderHandle(pb))
                    .c_row
                    .push((handle.0, val));
            }
        }
        parent_state.extra_mismatch = parent_state.extra_mismatch.max(extra);
    }

    fn combine_recovered_child_step(
        &mut self,
        parent_grid: &HostGrid,
        parent_border: &BorderTable,
        parent_state: &HostState,
    ) {
        let layout = self.scratch.layout;
        let n_state = self.scratch.sol_x.n_rows();
        let k_child = self.scratch.sol_u.n_rows();

        self.scratch.recovered_dx.resize(n_state, 0.0);
        self.scratch
            .recovered_dx
            .copy_from_slice(self.scratch.sol_x.col(CondensationLayout::RESIDUAL_COL));
        self.scratch.recovered_du.resize(k_child, 0.0);
        self.scratch
            .recovered_du
            .copy_from_slice(self.scratch.sol_u.col(CondensationLayout::RESIDUAL_COL));

        for (r, tie) in self.tie_lines.iter().enumerate() {
            let (dva_p, dvm_p) = host_bus_increment(
                parent_grid,
                parent_border,
                parent_state,
                tie.parent_perm_bus,
            );
            let inc = [dva_p, dvm_p];
            for (dof, &delta) in inc.iter().enumerate() {
                if delta == 0.0 {
                    continue;
                }
                let col = layout.tie_dof_col(r, dof);
                axpy_sub(
                    &mut self.scratch.recovered_dx,
                    self.scratch.sol_x.col(col),
                    delta,
                );
                axpy_sub(
                    &mut self.scratch.recovered_du,
                    self.scratch.sol_u.col(col),
                    delta,
                );
            }
        }

        let m = self.cyber_commands.len();
        self.scratch.recovered_d_cyber.resize(m, 0.0);
        self.scratch.recovered_d_cyber.fill(0.0);
        for j in 0..m {
            if let Some(h) = self.scratch.cyber_handles.get(j).copied().flatten() {
                let d_lam = parent_state.du[h.0];
                self.scratch.recovered_d_cyber[j] = d_lam;
                if d_lam != 0.0 {
                    let col = layout.cyber_col(j);
                    axpy_sub(
                        &mut self.scratch.recovered_dx,
                        self.scratch.sol_x.col(col),
                        d_lam,
                    );
                    axpy_sub(
                        &mut self.scratch.recovered_du,
                        self.scratch.sol_u.col(col),
                        d_lam,
                    );
                }
            }
        }
    }

    fn tighten_child_damping(&self, mut damp: f64) -> f64 {
        let child_grid = self.child.grid();
        let npq_a = child_grid.npq;
        let n_active_a = child_grid.n_active();
        let child_vm = &self.child.state().v_m;
        let child_border = self.child.world().resource::<BorderTable>();

        for i in 0..n_active_a {
            let dva = self.scratch.recovered_dx[i].abs();
            if damp * dva > MAX_SUBDOMAIN_DVA_RAD {
                damp = damp.min(MAX_SUBDOMAIN_DVA_RAD / dva);
            }
        }
        for i in 0..npq_a {
            damp = tighten_vm_damping(
                damp,
                child_vm[i],
                self.scratch.recovered_dx[n_active_a + i],
                0.1,
                Some(MAX_SUBDOMAIN_DVM_PU),
            );
        }
        for (b_idx, port) in child_border.ports().iter().enumerate() {
            if let Some(s) = port.host_pv_bus {
                damp = tighten_vm_damping(
                    damp,
                    child_vm[s],
                    self.scratch.recovered_du[b_idx],
                    0.1,
                    Some(MAX_SUBDOMAIN_DVM_PU),
                );
            }
        }
        damp
    }
}

#[inline]
fn axpy_sub(dst: &mut [f64], col: &[f64], scale: f64) {
    for (d, &c) in dst.iter_mut().zip(col.iter()) {
        *d -= c * scale;
    }
}

fn stamp_cyber_command_column(
    cmd: &VppCyberCommand,
    npq_a: usize,
    n_active_a: usize,
    child_ports: &PortStampTable,
    child_border: &BorderTable,
    rhs_0_col: &mut [f64],
    rhs_u_col: &mut [f64],
) {
    let mut stamp_member = |mem: &VppCyberMember| {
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
    };

    let mut any_unsat = false;
    for mem in &cmd.members {
        if mem.is_unsaturated(cmd.lambda, 1e-12) {
            any_unsat = true;
            stamp_member(mem);
        }
    }
    if !any_unsat {
        for mem in &cmd.members {
            let raw = mem.q0_pu + mem.alpha * cmd.lambda;
            if raw >= mem.q_min_pu - 1e-9 && raw <= mem.q_max_pu + 1e-9 {
                stamp_member(mem);
            }
        }
    }
}

fn stamp_active_interchange_u_col(
    ic: &VppActiveInterchange,
    n_active_a: usize,
    u_col: &mut Vec<(usize, f64)>,
) {
    let mut any_unsat = false;
    for mem in &ic.members {
        if mem.is_unsaturated(ic.lambda, 1e-12) {
            any_unsat = true;
            if mem.child_perm_bus < n_active_a {
                u_col.push((mem.child_perm_bus, -mem.alpha));
            }
        }
    }
    if !any_unsat {
        for mem in &ic.members {
            let raw = mem.alpha * ic.lambda;
            if raw >= mem.dp_min_pu - 1e-9 && raw <= mem.dp_max_pu + 1e-9 {
                if mem.child_perm_bus < n_active_a {
                    u_col.push((mem.child_perm_bus, -mem.alpha));
                }
            }
        }
    }
}

// ============================================================================
// VirtualPowerPlantPlugin systems (zero hot-loop clones via split borrows)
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
    for cmd in std::mem::take(&mut pipe.queue) {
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
            VppCommand::SetInterchangeEnabled {
                vpp_name,
                idx,
                enabled,
            } => {
                for mut vpp in &mut q {
                    if vpp.name == vpp_name {
                        if let Some(ic) = vpp.active_interchanges.get_mut(idx) {
                            ic.enabled = enabled;
                        }
                    }
                }
            }
            VppCommand::SetInterchangeTarget {
                vpp_name,
                idx,
                target,
            } => {
                for mut vpp in &mut q {
                    if vpp.name == vpp_name {
                        if let Some(ic) = vpp.active_interchanges.get_mut(idx) {
                            ic.target = target.clone();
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
    let s = state.as_mut();
    let mut extra = 0.0_f64;
    let mut force_cont = false;
    let mut err_out = None;

    for mut vpp in &mut q {
        match vpp.condense_into_parent(
            &s.v,
            &s.v_m,
            &s.inv_vmag,
            s.iter,
            cfg.gamma_scale,
            &opts,
            &mut ports,
        ) {
            Ok((mis, fc)) => {
                extra = extra.max(mis);
                force_cont |= fc;
            }
            Err(err) => {
                err_out = Some(err);
                break;
            }
        }
    }
    if let Some(err) = err_out {
        s.last_error = Some(err);
    } else {
        s.extra_mismatch = s.extra_mismatch.max(extra);
        s.force_continue |= force_cont;
    }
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
