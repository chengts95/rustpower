//! Composable Port-Based Voltage Source Converter (`VscPlugin`) via Nonlinear Static Condensation.
//!
//! Design invariants:
//! - Minimal, non-fragmented ECS component set (strict 3NF, zero `#[require]`):
//!   - Core VSC entity: `(PowerPort, PortStamp, VscConverter, VscControl, VscState)`
//!   - Optional hardware envelope: [`VscValveLimits`] (bridge current circle + PWM modulation circle)
//!   - Optional DC energy envelope: [`VscDcEnvelope`] (STATCOM / MPPT renewable / BESS SoC / hybrid)
//! - Exact PCC-aligned current formulation `x_c = (i_p, i_q)` behind physical coupling impedance
//!   `R_f + j X_f` (plus shunt filter `B_filter` and quadratic valve losses `P_loss_0 + R_loss |I|^2`).
//! - Supports both **Local Semismooth Newton Return-Mapping** (`VscCondenseMode::LocalSsn`, `df = 0`,
//!   exact consistent tangent) and **1-Step Linearized Newton–Schur** (`VscCondenseMode::NewtonSchur`,
//!   `df = -J_{sz} A_{loc}^{-1} F_{loc}`), sharing the identical [`PortStamp`] host contract.

use bevy_app::{App, Plugin};
use bevy_ecs::prelude::*;
use num_complex::Complex64;
use serde::{Deserialize, Serialize};

use crate::{
    kron_ecs::{EventTable, nonsmooth_cpf::events::LocalPort},
    qlim::kernels::RemoteMode,
};

use super::{
    super::{
        contract::{
            BorderHandle, BorderTable, CompileSet, CustomBorderRegistry, DofOwnershipTable,
            HostGrid, HostState, PermIdx, PortStamp, PostSet, PowerPort, PreSet, SolveMode,
            SolverCompile, SolverPost, SolverPre, SolverReset, SolverValidate, ValidateSet,
            register_checkpoint_component,
        },
        global_native::is_native_global,
    },
    HostOrigBus, PiecewiseDroop, host_bus_increment,
};

const MAX_LOC_DIM: usize = 5;
const LOCAL_SSN_TOL: f64 = 1e-13;
const LOCAL_SSN_MAX_ITER: usize = 24;
const MCP_GAMMA: f64 = 5.0;

/// Local state condensation strategy (sharing the identical [`PortStamp`] output contract).
#[derive(Resource, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum VscCondenseMode {
    /// Solve the local `(2 + k) x (2 + k)` semismooth KKT system to machine precision on each
    /// outer evaluation (`F_loc = 0 => df = 0`) and emit the exact consistent tangent `dj`.
    #[default]
    LocalSsn,
    /// Perform a single local linearization per outer Newton step (`df = -J_{sz} A_{loc}^{-1} F_{loc}`)
    /// and recover internal increments in `SolverPost`.
    NewtonSchur,
}

/// Priority weighting when active/reactive demands hit hardware circles (`I_max` or `E_max`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub enum VscPriority {
    /// Equal Euclidean metric `(w_p = 1, w_q = 1)` in PCC current space (preserves current angle).
    #[default]
    AnglePreserving,
    /// Prioritizes active current/power (`w_p >> w_q`) while maintaining nonsingular KKT corners.
    ActiveFirst,
    /// Prioritizes reactive current/voltage support (`w_q >> w_p`, e.g. LVRT ride-through).
    ReactiveFirst,
}

impl VscPriority {
    #[inline]
    fn inv_weights(self) -> (f64, f64) {
        match self {
            Self::AnglePreserving => (1.0, 1.0),
            Self::ActiveFirst => (1e-3, 1.0),
            Self::ReactiveFirst => (1.0, 1e-3),
        }
    }
}

/// Active-channel control law on a [`VscControl`] component (generator convention: `+P` into AC grid).
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub enum VscActiveControl {
    /// Regulate net AC active power injected into the PCC bus (`P_ac_inj = p_inj_pu`).
    AcPower { p_inj_pu: f64 },
    /// Regulate DC-side input power (`P_dc_in = p_dc_in_pu`), automatically deducting
    /// `P_loss_0 + (R_f + R_loss) |I|^2` on the AC port (matches `pandapower` `control_mode_dc="p_mw"`).
    DcPower { p_dc_in_pu: f64 },
    /// Grid-Forming (GFM) internal phase-angle / virtual-synchronous droop law:
    /// `delta_c - delta_ref_rad + k_droop_rad_per_pu * (P_ac_inj - p_ref_pu) = 0`.
    /// When `k_droop_rad_per_pu == 0`, locks `delta_c = delta_ref_rad` (island angle reference).
    GfmAngle {
        p_ref_pu: f64,
        k_droop_rad_per_pu: f64,
        delta_ref_rad: f64,
    },
    /// Grid-Forming primary frequency droop coupled to the island's shared
    /// `DistributedSlack` frequency scalar `rho`: `P_ac_cmd = p_ref_pu + weight * rho`,
    /// enforced through the VSC's full nonlinear local KKT (current circle, modulation
    /// ceiling, and DC/SoC energy window).
    FrequencyDroop { p_ref_pu: f64, weight: f64 },
}

/// Reactive/voltage-channel control law on a [`VscControl`] component (`+Q` capacitive into AC grid).
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub enum VscReactiveControl {
    /// Regulate net AC reactive power injected into the PCC bus (`Q_ac_inj = q_inj_pu`).
    ReactivePower { q_inj_pu: f64 },
    /// IEEE 1547 / 2800 piecewise-linear Volt-VAR droop around `q0_inj_pu`.
    VoltVar {
        droop: PiecewiseDroop,
        q0_inj_pu: f64,
    },
    /// Grid-Forming (GFM) internal converter EMF magnitude control behind `R_f + j X_f`:
    /// `|V_c| + k_q_droop * Q_ac_inj = e_set_pu`.
    InternalEmf { e_set_pu: f64, k_q_droop: f64 },
    /// Zero-droop PCC bus voltage magnitude regulation (`|V_s| = v_set_pu`, matching `pandapower`
    /// `control_mode_ac="vm_pu"`). Emits 1 Channel-B border port while unsaturated and releases
    /// automatically to a pure `2 x 2` Channel-A consistent tangent upon hitting hardware limits.
    PccVoltage { v_set_pu: f64 },
}

/// Physical VSC coupling & loss parameters in system per-unit (1 core ECS component).
#[derive(Component, Clone, Copy, Debug, Serialize, Deserialize)]
pub struct VscConverter {
    pub in_service: bool,
    /// Coupling reactor + transformer series resistance `R_f` (p.u.).
    pub r_pu: f64,
    /// Coupling reactor + transformer series reactance `X_f` (p.u., must satisfy `R_f^2 + X_f^2 > 0`).
    pub x_pu: f64,
    /// Shunt filter capacitor susceptance `B_filter` at PCC (p.u., `0.0` if omitted).
    pub b_filter_pu: f64,
    /// Quadratic valve conduction loss resistance `R_loss` in `P_loss = P_loss_0 + R_loss |I|^2` (p.u.).
    pub r_loss_pu: f64,
    /// Constant no-load converter loss `P_loss_0` (p.u., matches `pandapower` `pl_dc_mw / sn_mva`).
    pub p_loss_0_pu: f64,
    /// Operating DC link voltage `V_dc` (p.u., default `1.0`).
    pub v_dc_pu: f64,
}

impl VscConverter {
    pub fn new(r_pu: f64, x_pu: f64) -> Self {
        Self {
            in_service: true,
            r_pu,
            x_pu,
            b_filter_pu: 0.0,
            r_loss_pu: 0.0,
            p_loss_0_pu: 0.0,
            v_dc_pu: 1.0,
        }
    }

    #[inline]
    pub fn z_norm(&self) -> f64 {
        self.r_pu.hypot(self.x_pu).max(1e-6)
    }

    #[inline]
    pub fn r_total_loss(&self) -> f64 {
        self.r_pu + self.r_loss_pu
    }
}

/// Compact two-axis control specification for one VSC entity (1 core ECS component).
#[derive(Component, Clone, Copy, Debug, Serialize, Deserialize)]
pub struct VscControl {
    pub active: VscActiveControl,
    pub reactive: VscReactiveControl,
}

/// Optional semiconductor bridge envelope (`|I| <= i_max_pu` and `|V_c| <= e_max_pu`).
///
/// Removing this component from an entity drops both inequality multipliers from its local solve.
#[derive(Component, Clone, Copy, Debug, Serialize, Deserialize)]
pub struct VscValveLimits {
    /// Maximum AC phase current magnitude `I_max` (p.u.; `f64::INFINITY` disables current circle).
    pub i_max_pu: f64,
    /// Maximum internal PWM fundamental voltage `E_max = k_mod * V_dc` (p.u.; `f64::INFINITY` disables).
    pub e_max_pu: f64,
    pub priority: VscPriority,
}

impl VscValveLimits {
    pub const fn new(i_max_pu: f64, e_max_pu: f64, priority: VscPriority) -> Self {
        Self {
            i_max_pu,
            e_max_pu,
            priority,
        }
    }
}

/// Optional DC-side primary energy power window `P_dc_in in [p_dc_min_pu, p_dc_max_pu]`.
///
/// Unifies STATCOM (`[0, 0]`), renewable MPPT (`[0, P_mppt]`), BESS SoC windows, and DC-coupled
/// PV+BESS hybrids without proliferating separate ECS component types.
#[derive(Component, Clone, Copy, Debug, Serialize, Deserialize)]
pub struct VscDcEnvelope {
    pub p_dc_min_pu: f64,
    pub p_dc_max_pu: f64,
}

impl VscDcEnvelope {
    /// Lossy STATCOM / E-STATCOM (`P_dc_in == 0`, converter draws `-P_loss(|I|)` from AC grid).
    pub const fn statcom() -> Self {
        Self {
            p_dc_min_pu: 0.0,
            p_dc_max_pu: 0.0,
        }
    }

    /// Curtailable renewable generator (`0 <= P_dc_in <= p_mppt_pu`, zero upward headroom above MPPT).
    pub const fn renewable(p_mppt_pu: f64) -> Self {
        Self {
            p_dc_min_pu: 0.0,
            p_dc_max_pu: p_mppt_pu,
        }
    }

    /// Battery energy storage DC window constrained by both power ratings and SoC energy headroom.
    #[allow(clippy::too_many_arguments)]
    pub fn battery_soc(
        p_charge_max_pu: f64,
        p_discharge_max_pu: f64,
        soc: f64,
        soc_min: f64,
        soc_max: f64,
        max_e_mwh: f64,
        sbase_mva: f64,
        dt_hours: f64,
        eta_charge: f64,
        eta_discharge: f64,
    ) -> Self {
        let mut p_min = -p_charge_max_pu.max(0.0);
        let mut p_max = p_discharge_max_pu.max(0.0);
        if dt_hours > 0.0 && max_e_mwh > 0.0 && sbase_mva > 0.0 {
            let e_pu_h = max_e_mwh / sbase_mva;
            let max_ch_soc =
                ((soc_max - soc).max(0.0) * e_pu_h) / (dt_hours * eta_charge.max(1e-6));
            let max_dis_soc =
                ((soc - soc_min).max(0.0) * e_pu_h * eta_discharge.clamp(0.0, 1.0)) / dt_hours;
            p_min = p_min.max(-max_ch_soc);
            p_max = p_max.min(max_dis_soc);
        }
        Self {
            p_dc_min_pu: p_min,
            p_dc_max_pu: p_max.max(p_min),
        }
    }

    /// DC-coupled renewable + battery hybrid (`P_dc_in in [bess.min, p_mppt + bess.max]`),
    /// naturally capturing solar clipping into the DC battery when `p_mppt > I_max`.
    pub fn hybrid_renewable_battery(p_mppt_pu: f64, battery: Self) -> Self {
        Self {
            p_dc_min_pu: battery.p_dc_min_pu,
            p_dc_max_pu: (p_mppt_pu.max(0.0) + battery.p_dc_max_pu).max(battery.p_dc_min_pu),
        }
    }
}

/// Active hardware/energy constraint flags exposed for diagnostics after solving.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct VscLimitFlags {
    pub current_circle: bool,
    pub modulation_ceiling: bool,
    pub dc_power_min: bool,
    pub dc_power_max: bool,
}

/// Runtime internal state & diagnostics for one VSC entity (strict 3NF, zero `#[require]`).
#[derive(Component, Clone, Copy, Debug)]
pub struct VscState {
    pub i_p_pu: f64,
    pub i_q_pu: f64,
    /// Internal converter bridge fundamental voltage `V_c = E_c * exp(j * delta_c)`.
    pub v_c: Complex64,
    pub i_mag_pu: f64,
    pub p_ac_inj_pu: f64,
    pub q_ac_inj_pu: f64,
    pub p_dc_in_pu: f64,
    pub p_loss_pu: f64,
    /// Warm-started local multipliers `[mu_i, mu_e, mu_dc]`.
    pub mu: [f64; 3],
    /// Reactive command scalar when operating in `VscReactiveControl::PccVoltage`.
    pub lambda_q: f64,
    pub(crate) pcc_mode: RemoteMode,
    pub border_handle: Option<BorderHandle>,
    pub u_lambda_port: [f64; 2],
    /// Consistent port tangent `[dP_port/drho, dQ_port/drho]` for `FrequencyDroop`.
    pub u_rho_port: [f64; 2],
    // Condensed PCC stationarity residual and [theta,Vm,lambda_q] row.
    pub(crate) pcc_row: [f64; 3],
    pub(crate) pcc_phi: f64,
    pub(crate) pcc_d_rho: f64,
    pub local_iters: usize,
    /// Minimum pivot magnitude of `A_loc` (BD-regularity / weak-grid LOS diagnostic).
    pub min_pivot: f64,
    pub limits: VscLimitFlags,
    initialized: bool,
    ns_d0: [f64; MAX_LOC_DIM],
    pub(crate) ns_z_theta: [f64; MAX_LOC_DIM],
    pub(crate) ns_z_vm: [f64; MAX_LOC_DIM],
    pub(crate) ns_z_lam: [f64; MAX_LOC_DIM],
    pub(crate) ns_z_rho: [f64; MAX_LOC_DIM],
    pub(crate) ns_dim: usize,
    pub(crate) custom_slot: Option<usize>,
}

impl Default for VscState {
    fn default() -> Self {
        Self {
            i_p_pu: 0.0,
            i_q_pu: 0.0,
            v_c: Complex64::new(1.0, 0.0),
            i_mag_pu: 0.0,
            p_ac_inj_pu: 0.0,
            q_ac_inj_pu: 0.0,
            p_dc_in_pu: 0.0,
            p_loss_pu: 0.0,
            mu: [0.0; 3],
            lambda_q: 0.0,
            pcc_mode: RemoteMode::Regulating,
            border_handle: None,
            u_lambda_port: [0.0, -1.0],
            u_rho_port: [0.0, 0.0],
            pcc_row: [0., 1., 0.],
            pcc_phi: 0.,
            pcc_d_rho: 0.,
            local_iters: 0,
            min_pivot: 1.0,
            limits: VscLimitFlags::default(),
            initialized: false,
            ns_d0: [0.0; MAX_LOC_DIM],
            ns_z_theta: [0.0; MAX_LOC_DIM],
            ns_z_vm: [0.0; MAX_LOC_DIM],
            ns_z_lam: [0.0; MAX_LOC_DIM],
            ns_z_rho: [0.0; MAX_LOC_DIM],
            ns_dim: 2,
            custom_slot: None,
        }
    }
}

/// Deterministic pre-solve structural conflict diagnostics for VSC entities on a [`HostGrid`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VscConflictError {
    ZeroCouplingImpedance {
        entity: Entity,
    },
    InvalidDcWindow {
        entity: Entity,
    },
    PccVoltageOnStiffHostBus {
        entity: Entity,
        bus: usize,
    },
    ConflictingPccVoltageLock {
        bus: usize,
        first: Entity,
        second: Entity,
    },
    IslandMissingAngleReference,
}

/// Check VSC internal parameter validity, bus-level stiff voltage conflicts, and island angle reference.
pub fn validate_vsc_configuration(world: &mut World) -> Result<(), VscConflictError> {
    let (n_host, npq, n_active) = {
        let grid = world.resource::<HostGrid>();
        (grid.n_host, grid.npq, grid.n_active())
    };
    let mut stiff_vm_owner: Vec<Option<Entity>> = vec![None; n_host];
    let mut has_angle_ref = n_host > n_active; // Slack bus present in HostGrid

    let mut q = world.query::<(
        Entity,
        &PowerPort,
        &VscConverter,
        &VscControl,
        Option<&VscDcEnvelope>,
    )>();
    for (entity, port, conv, ctrl, dc_env) in q.iter(world) {
        if !conv.in_service {
            continue;
        }
        if conv.r_pu.hypot(conv.x_pu) <= 1e-12 {
            return Err(VscConflictError::ZeroCouplingImpedance { entity });
        }
        if let Some(env) = dc_env
            && env.p_dc_min_pu > env.p_dc_max_pu + 1e-12
        {
            return Err(VscConflictError::InvalidDcWindow { entity });
        }
        if matches!(ctrl.active, VscActiveControl::GfmAngle { .. }) {
            has_angle_ref = true;
        }
        if matches!(ctrl.reactive, VscReactiveControl::PccVoltage { .. }) {
            let bus = port.bus;
            if bus >= npq {
                return Err(VscConflictError::PccVoltageOnStiffHostBus { entity, bus });
            }
            if let Some(prev) = stiff_vm_owner[bus] {
                let (first, second) = if prev.index() <= entity.index() {
                    (prev, entity)
                } else {
                    (entity, prev)
                };
                return Err(VscConflictError::ConflictingPccVoltageLock { bus, first, second });
            }
            stiff_vm_owner[bus] = Some(entity);
        }
    }

    if !has_angle_ref {
        return Err(VscConflictError::IslandMissingAngleReference);
    }
    Ok(())
}

#[inline]
fn wrap_angle_diff(rad: f64) -> f64 {
    let mut a = rad;
    while a <= -std::f64::consts::PI {
        a += std::f64::consts::TAU;
    }
    while a > std::f64::consts::PI {
        a -= std::f64::consts::TAU;
    }
    a
}

#[derive(Clone, Copy)]
struct LocalLayout {
    idx_i: Option<usize>,
    idx_e: Option<usize>,
    idx_dc: Option<usize>,
    dim: usize,
    inv_wp: f64,
    inv_wq: f64,
}

impl LocalLayout {
    fn build(valve: Option<&VscValveLimits>, dc: Option<&VscDcEnvelope>) -> Self {
        let mut dim = 2;
        let mut inv_wp = 1.0;
        let mut inv_wq = 1.0;
        let mut idx_i = None;
        let mut idx_e = None;
        if let Some(v) = valve {
            (inv_wp, inv_wq) = v.priority.inv_weights();
            if v.i_max_pu.is_finite() {
                idx_i = Some(dim);
                dim += 1;
            }
            if v.e_max_pu.is_finite() {
                idx_e = Some(dim);
                dim += 1;
            }
        }
        let idx_dc = if dc.is_some_and(|d| d.p_dc_min_pu.is_finite() || d.p_dc_max_pu.is_finite()) {
            let k = dim;
            dim += 1;
            Some(k)
        } else {
            None
        };
        Self {
            idx_i,
            idx_e,
            idx_dc,
            dim,
            inv_wp,
            inv_wq,
        }
    }
}

#[derive(Clone, Copy)]
struct Frozen {
    flags: VscLimitFlags,
    vm: f64,
}
#[derive(Clone, Copy)]
struct LocalAssembly {
    f: [f64; MAX_LOC_DIM],
    a: [[f64; MAX_LOC_DIM]; MAX_LOC_DIM],
    j_zs: [[f64; 2]; MAX_LOC_DIM],
    j_z_lam: [f64; MAX_LOC_DIM],
    j_z_rho: [f64; MAX_LOC_DIM],
    flags: VscLimitFlags,
}

/// Assemble the exact `(2 + k) x (2 + k)` local semismooth KKT residual & generalized Jacobian.
#[allow(clippy::too_many_arguments)]
fn assemble_local_kkt(
    conv: &VscConverter,
    active_ctrl: VscActiveControl,
    reactive_ctrl: VscReactiveControl,
    freq_weight: f64,
    valve: Option<&VscValveLimits>,
    dc_env: Option<&VscDcEnvelope>,
    layout: LocalLayout,
    theta_s: f64,
    vm_s: f64,
    z: &[f64; MAX_LOC_DIM],
    frozen: Option<Frozen>,
) -> LocalAssembly {
    let ip = z[0];
    let iq = z[1];
    let vs = vm_s.max(1e-4);
    let inv_vs = 1.0 / vs;
    let rf = conv.r_pu;
    let xf = conv.x_pu;
    let z_norm = conv.z_norm();
    let inv_z = 1.0 / z_norm;
    let z2 = rf * rf + xf * xf;
    let r_tot = conv.r_total_loss();

    let ed = vs + rf * ip + xf * iq;
    let eq = xf * ip - rf * iq;
    let ec2 = (ed * ed + eq * eq).max(1e-12);
    let ec = ec2.sqrt();
    let i2 = ip * ip + iq * iq;

    let mut f = [0.0; MAX_LOC_DIM];
    let mut a = [[0.0; MAX_LOC_DIM]; MAX_LOC_DIM];
    let mut j_zs = [[0.0; 2]; MAX_LOC_DIM];
    let mut j_z_lam = [0.0; MAX_LOC_DIM];
    let mut j_z_rho = [0.0; MAX_LOC_DIM];
    let mut flags = VscLimitFlags::default();

    // 1. Base active-channel equation `r_p(i_p, i_q, theta_s, vm_s)` in O(1) current units.
    match active_ctrl {
        VscActiveControl::AcPower { p_inj_pu } => {
            f[0] = ip - p_inj_pu * inv_vs;
            a[0][0] = 1.0;
            j_zs[0][1] = p_inj_pu * inv_vs * inv_vs;
            j_z_rho[0] = -freq_weight * inv_vs;
        }
        VscActiveControl::FrequencyDroop { .. } => {
            unreachable!(
                "FrequencyDroop delegates inner evaluation to AcPower(p_ref + weight * rho)"
            )
        }
        VscActiveControl::DcPower { p_dc_in_pu } => {
            let net_loss_term = r_tot * i2 + conv.p_loss_0_pu - p_dc_in_pu;
            f[0] = ip + net_loss_term * inv_vs;
            a[0][0] = 1.0 + 2.0 * r_tot * ip * inv_vs;
            a[0][1] = 2.0 * r_tot * iq * inv_vs;
            j_zs[0][1] = -net_loss_term * inv_vs * inv_vs;
        }
        VscActiveControl::GfmAngle {
            p_ref_pu,
            k_droop_rad_per_pu,
            delta_ref_rad,
        } => {
            let psi_c = eq.atan2(ed);
            let psi_target = (delta_ref_rad - theta_s) - k_droop_rad_per_pu * (vs * ip - p_ref_pu);
            let diff = wrap_angle_diff(psi_c - psi_target);
            let dpsi_ded = -eq / ec2;
            let dpsi_deq = ed / ec2;
            let dpsi_dip = dpsi_ded * rf + dpsi_deq * xf;
            let dpsi_diq = dpsi_ded * xf - dpsi_deq * rf;
            let dpsi_dvs = dpsi_ded;

            f[0] = diff * inv_z;
            a[0][0] = (dpsi_dip + k_droop_rad_per_pu * vs) * inv_z;
            a[0][1] = dpsi_diq * inv_z;
            j_zs[0][0] = inv_z; // d(-psi_target)/d(theta_s) = +1
            j_zs[0][1] = (dpsi_dvs + k_droop_rad_per_pu * ip) * inv_z;
        }
    }

    // 2. Base reactive-channel equation `r_q(i_p, i_q, theta_s, vm_s)` in O(1) current units.
    match reactive_ctrl {
        VscReactiveControl::ReactivePower { q_inj_pu } => {
            f[1] = iq + conv.b_filter_pu * vs - q_inj_pu * inv_vs;
            a[1][1] = 1.0;
            j_zs[1][1] = conv.b_filter_pu + q_inj_pu * inv_vs * inv_vs;
            j_z_lam[1] = -inv_vs;
        }
        VscReactiveControl::VoltVar { droop, q0_inj_pu } => {
            let (q_abs_droop, dq_abs_dvs) = droop.segment(frozen.map_or(vs, |f| f.vm), vs);
            let q_target = q0_inj_pu - q_abs_droop;
            let dq_target_dvs = -dq_abs_dvs;
            f[1] = iq + conv.b_filter_pu * vs - q_target * inv_vs;
            a[1][1] = 1.0;
            j_zs[1][1] = conv.b_filter_pu - (dq_target_dvs * vs - q_target) * inv_vs * inv_vs;
        }
        VscReactiveControl::InternalEmf {
            e_set_pu,
            k_q_droop,
        } => {
            let dec_ded = ed / ec;
            let dec_deq = eq / ec;
            let dec_dip = dec_ded * rf + dec_deq * xf;
            let dec_diq = dec_ded * xf - dec_deq * rf;
            let dec_dvs = dec_ded;
            let q_inj = vs * iq + conv.b_filter_pu * vs * vs;

            f[1] = (ec + k_q_droop * q_inj - e_set_pu) * inv_z;
            a[1][0] = dec_dip * inv_z;
            a[1][1] = (dec_diq + k_q_droop * vs) * inv_z;
            j_zs[1][1] = (dec_dvs + k_q_droop * (iq + 2.0 * conv.b_filter_pu * vs)) * inv_z;
        }
        VscReactiveControl::PccVoltage { .. } => {
            unreachable!("PccVoltage delegates inner evaluation to ReactivePower(lambda_q)")
        }
    }

    // 3. Optional Valve Current Circle `g_I = 0.5 * (i_p^2 + i_q^2 - I_max^2) <= 0`.
    if let (Some(k), Some(v)) = (layout.idx_i, valve) {
        let mu_i = z[k];
        let g_i = 0.5 * (i2 - v.i_max_pu * v.i_max_pu);
        f[0] += layout.inv_wp * ip * mu_i;
        f[1] += layout.inv_wq * iq * mu_i;
        a[0][0] += layout.inv_wp * mu_i;
        a[1][1] += layout.inv_wq * mu_i;
        a[0][k] += layout.inv_wp * ip;
        a[1][k] += layout.inv_wq * iq;

        let scale_i = layout.inv_wp.min(layout.inv_wq);
        if frozen.map_or(scale_i * mu_i + MCP_GAMMA * g_i > 0.0, |f| {
            f.flags.current_circle
        }) {
            flags.current_circle = true;
            f[k] = g_i;
            a[k][0] = ip;
            a[k][1] = iq;
        } else {
            f[k] = mu_i;
            a[k][k] = 1.0;
        }
    }

    // 4. Optional PWM Modulation Voltage Circle `g_E = 0.5 * (|V_c|^2 - E_max^2) <= 0`.
    if let (Some(k), Some(v)) = (layout.idx_e, valve) {
        let mu_e = z[k];
        let g_e = 0.5 * (ec2 - v.e_max_pu * v.e_max_pu);
        let dg_dip = vs * rf + z2 * ip;
        let dg_diq = vs * xf + z2 * iq;
        let dg_dvs = ed;

        f[0] += layout.inv_wp * dg_dip * mu_e;
        f[1] += layout.inv_wq * dg_diq * mu_e;
        a[0][0] += layout.inv_wp * z2 * mu_e;
        a[1][1] += layout.inv_wq * z2 * mu_e;
        a[0][k] += layout.inv_wp * dg_dip;
        a[1][k] += layout.inv_wq * dg_diq;
        j_zs[0][1] += layout.inv_wp * rf * mu_e;
        j_zs[1][1] += layout.inv_wq * xf * mu_e;

        let scale_e = layout.inv_wp.min(layout.inv_wq);
        if frozen.map_or(scale_e * mu_e + MCP_GAMMA * g_e > 0.0, |f| {
            f.flags.modulation_ceiling
        }) {
            flags.modulation_ceiling = true;
            f[k] = g_e;
            a[k][0] = dg_dip;
            a[k][1] = dg_diq;
            j_zs[k][1] = dg_dvs;
        } else {
            f[k] = mu_e;
            a[k][k] = 1.0;
        }
    }

    // 5. Optional DC Energy Window `P_dc_in in [p_dc_min, p_dc_max]` (physical d-axis actuation).
    // Real dq-decoupled VSC controllers enforce DC-side power limits strictly on the active-current
    // channel (`f[0]`) rather than injecting `mu_d * dP_dc/di_q` into `f[1]`. Keeping the exact
    // lossy balance `P_dc = v_s i_p + r_tot |I|^2 + P_0` in row `k` while actuating only `f[0]`
    // avoids non-convex reactive loss-burning when `mu_d < 0` (`p_dc_min`) and makes the local
    // Jacobian determinant `det(A) = -(v_s + 2 r_tot i_p)` strictly independent of `mu_d`.
    if let (Some(k), Some(env)) = (layout.idx_dc, dc_env) {
        let mu_d = z[k];
        let p_dc = vs * ip + r_tot * i2 + conv.p_loss_0_pu;

        f[0] += mu_d;
        a[0][k] += 1.0;

        let raw_dp_dip = vs + 2.0 * r_tot * ip;
        let raw_dp_diq = 2.0 * r_tot * iq;
        let is_eq = env.p_dc_max_pu == env.p_dc_min_pu;
        if is_eq {
            flags.dc_power_min = true;
            flags.dc_power_max = true;
            f[k] = p_dc - env.p_dc_max_pu;
            a[k][0] = raw_dp_dip;
            a[k][1] = raw_dp_diq;
            j_zs[k][1] = ip;
        } else if frozen.map_or(
            env.p_dc_max_pu.is_finite() && mu_d + MCP_GAMMA * (p_dc - env.p_dc_max_pu) > 0.0,
            |f| f.flags.dc_power_max,
        ) {
            flags.dc_power_max = true;
            f[k] = p_dc - env.p_dc_max_pu;
            a[k][0] = raw_dp_dip;
            a[k][1] = raw_dp_diq;
            j_zs[k][1] = ip;
        } else if frozen.map_or(
            env.p_dc_min_pu.is_finite() && mu_d + MCP_GAMMA * (p_dc - env.p_dc_min_pu) < 0.0,
            |f| f.flags.dc_power_min,
        ) {
            flags.dc_power_min = true;
            f[k] = p_dc - env.p_dc_min_pu;
            a[k][0] = raw_dp_dip;
            a[k][1] = raw_dp_diq;
            j_zs[k][1] = ip;
        } else {
            f[k] = mu_d;
            a[k][k] = 1.0;
        }
    }

    LocalAssembly {
        f,
        a,
        j_zs,
        j_z_lam,
        j_z_rho,
        flags,
    }
}

/// Stack-only partial-pivoting Gaussian elimination solving `A * X = B` (`dim <= 5, nrhs <= 4`).
/// Returns minimum pivot magnitude `min_pivot` for BD-regularity diagnostics.
fn solve_stack_multi_rhs<const NRHS: usize>(
    dim: usize,
    mut a: [[f64; MAX_LOC_DIM]; MAX_LOC_DIM],
    b: &mut [[f64; NRHS]; MAX_LOC_DIM],
) -> f64 {
    let mut min_piv = f64::INFINITY;
    let tol = f64::EPSILON * dim as f64 * a.iter().flatten().map(|x| x.abs()).fold(0., f64::max);
    for col in 0..dim {
        let mut piv_row = col;
        let mut piv_abs = a[col][col].abs();
        for (r, row) in a.iter().enumerate().take(dim).skip(col + 1) {
            let v = row[col].abs();
            if v > piv_abs {
                piv_abs = v;
                piv_row = r;
            }
        }
        if piv_row != col {
            a.swap(col, piv_row);
            b.swap(col, piv_row);
        }
        min_piv = min_piv.min(piv_abs);
        if !piv_abs.is_finite() || piv_abs <= tol {
            return 0.;
        }
        let diag = a[col][col];
        let inv_diag = 1.0 / diag;
        for r in (col + 1)..dim {
            let factor = a[r][col] * inv_diag;
            if factor == 0.0 {
                continue;
            }
            for c in col..dim {
                a[r][c] -= factor * a[col][c];
            }
            for rhs in 0..NRHS {
                b[r][rhs] -= factor * b[col][rhs];
            }
        }
    }

    for r in (0..dim).rev() {
        let diag = a[r][r];
        let inv_diag = 1.0 / diag;
        for rhs in 0..NRHS {
            let mut acc = b[r][rhs];
            for c in (r + 1)..dim {
                acc -= a[r][c] * b[c][rhs];
            }
            b[r][rhs] = acc * inv_diag;
        }
    }
    min_piv
}

fn initial_guess_for(
    conv: &VscConverter,
    active: VscActiveControl,
    reactive: VscReactiveControl,
    dc_env: Option<&VscDcEnvelope>,
    vm_s: f64,
) -> (f64, f64) {
    let vs = vm_s.max(0.5);
    let mut ip0 = match active {
        VscActiveControl::AcPower { p_inj_pu } => p_inj_pu / vs,
        VscActiveControl::DcPower { p_dc_in_pu } => (p_dc_in_pu - conv.p_loss_0_pu) / vs,
        VscActiveControl::GfmAngle { p_ref_pu, .. }
        | VscActiveControl::FrequencyDroop { p_ref_pu, .. } => p_ref_pu / vs,
    };
    if let Some(env) = dc_env {
        ip0 = ip0.clamp(env.p_dc_min_pu / vs, env.p_dc_max_pu / vs);
    }
    let iq0 = match reactive {
        VscReactiveControl::ReactivePower { q_inj_pu } => q_inj_pu / vs - conv.b_filter_pu * vs,
        VscReactiveControl::VoltVar { q0_inj_pu, .. } => q0_inj_pu / vs - conv.b_filter_pu * vs,
        VscReactiveControl::InternalEmf { e_set_pu, .. } => (e_set_pu - vs) / conv.z_norm(),
        VscReactiveControl::PccVoltage { .. } => 0.0,
    };
    (ip0, iq0)
}

#[derive(Clone, Copy)]
struct EvalOutcome {
    stamp: PortStamp,
    u_lambda: [f64; 2],
    u_rho: [f64; 2],
    res_norm: f64,
    min_pivot: f64,
    iters: usize,
    assembly: LocalAssembly,
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn evaluate_vsc_inner(
    conv: &VscConverter,
    active_ctrl: VscActiveControl,
    reactive_ctrl: VscReactiveControl,
    freq_weight: f64,
    valve: Option<&VscValveLimits>,
    dc_env: Option<&VscDcEnvelope>,
    condense_mode: VscCondenseMode,
    theta_s: f64,
    vm_s: f64,
    z: &mut [f64; MAX_LOC_DIM],
    frozen: Option<Frozen>,
    ns_cache: Option<(
        &mut [f64; MAX_LOC_DIM],
        &mut [f64; MAX_LOC_DIM],
        &mut [f64; MAX_LOC_DIM],
        &mut [f64; MAX_LOC_DIM],
        &mut [f64; MAX_LOC_DIM],
        &mut usize,
    )>,
) -> EvalOutcome {
    let layout = LocalLayout::build(valve, dc_env);
    let dim = layout.dim;
    let vs = vm_s.max(1e-4);

    let mut iters = 0;
    let mut asm = assemble_local_kkt(
        conv,
        active_ctrl,
        reactive_ctrl,
        freq_weight,
        valve,
        dc_env,
        layout,
        theta_s,
        vs,
        z,
        frozen,
    );

    if condense_mode == VscCondenseMode::LocalSsn {
        for it in 0..LOCAL_SSN_MAX_ITER {
            let max_f = asm.f[..dim].iter().fold(0.0_f64, |m, &v| m.max(v.abs()));
            if max_f <= LOCAL_SSN_TOL {
                break;
            }
            let mut rhs = [[0.0; 1]; MAX_LOC_DIM];
            for r in 0..dim {
                rhs[r][0] = -asm.f[r];
            }
            if solve_stack_multi_rhs(dim, asm.a, &mut rhs) == 0. {
                break;
            }
            for r in 0..dim {
                z[r] += rhs[r][0];
            }
            iters = it + 1;
            asm = assemble_local_kkt(
                conv,
                active_ctrl,
                reactive_ctrl,
                freq_weight,
                valve,
                dc_env,
                layout,
                theta_s,
                vs,
                z,
                frozen,
            );
        }
    } else {
        iters = 1;
    }

    let res_norm = asm.f[..dim].iter().fold(0.0_f64, |m, &v| m.max(v.abs()));
    let mut rhs = [[0.0; 5]; MAX_LOC_DIM];
    for r in 0..dim {
        rhs[r][0] = asm.f[r];
        rhs[r][1] = asm.j_zs[r][0];
        rhs[r][2] = asm.j_zs[r][1];
        rhs[r][3] = asm.j_z_lam[r];
        rhs[r][4] = asm.j_z_rho[r];
    }
    let min_pivot = solve_stack_multi_rhs(dim, asm.a, &mut rhs);

    if let Some((d0, z_th, z_vm, z_lam, z_rho, ns_dim)) = ns_cache {
        *ns_dim = dim;
        for r in 0..dim {
            d0[r] = rhs[r][0];
            z_th[r] = rhs[r][1];
            z_vm[r] = rhs[r][2];
            z_lam[r] = rhs[r][3];
            z_rho[r] = rhs[r][4];
        }
    }

    let ip = z[0];
    let iq = z[1];
    let p_inj = vs * ip;
    let q_inj = vs * iq + conv.b_filter_pu * vs * vs;

    // Port power in load-absorption convention: `s_port = -S_inj = (-vs * i_p, -vs * i_q - B * vs^2)`.
    // `J_ss = d(s_port)/d(theta_s, vm_s)`, `J_sz = [[-vs, 0, ..], [0, -vs, ..]]`.
    let j_ss = [[0.0, -ip], [0.0, -iq - 2.0 * conv.b_filter_pu * vs]];
    let dj = [
        [j_ss[0][0] + vs * rhs[0][1], j_ss[0][1] + vs * rhs[0][2]],
        [j_ss[1][0] + vs * rhs[1][1], j_ss[1][1] + vs * rhs[1][2]],
    ];
    let df = match condense_mode {
        VscCondenseMode::LocalSsn => [0.0, 0.0],
        VscCondenseMode::NewtonSchur => [vs * rhs[0][0], vs * rhs[1][0]],
    };
    let u_lambda = [vs * rhs[0][3], vs * rhs[1][3]];
    let u_rho = [vs * rhs[0][4], vs * rhs[1][4]];

    EvalOutcome {
        stamp: PortStamp {
            s_port: Complex64::new(-p_inj, -q_inj),
            dj,
            df,
            db: [0.0, 0.0],
        },
        u_lambda,
        u_rho,
        res_norm,
        min_pivot,
        iters,
        assembly: asm,
    }
}

fn sync_observable_state(
    conv: &VscConverter,
    theta_s: f64,
    vm_s: f64,
    z: &[f64; MAX_LOC_DIM],
    st: &mut VscState,
) {
    let ip = z[0];
    let iq = z[1];
    let vs = vm_s.max(1e-4);
    let ed = vs + conv.r_pu * ip + conv.x_pu * iq;
    let eq = conv.x_pu * ip - conv.r_pu * iq;
    let (sin_s, cos_s) = theta_s.sin_cos();
    st.i_p_pu = ip;
    st.i_q_pu = iq;
    st.v_c = Complex64::new(ed * cos_s - eq * sin_s, ed * sin_s + eq * cos_s);
    let i2 = ip * ip + iq * iq;
    st.i_mag_pu = i2.sqrt();
    st.p_ac_inj_pu = vs * ip;
    st.q_ac_inj_pu = vs * iq + conv.b_filter_pu * vs * vs;
    st.p_loss_pu = conv.r_total_loss() * i2 + conv.p_loss_0_pu;
    st.p_dc_in_pu = st.p_ac_inj_pu + st.p_loss_pu;
    st.mu = [z[2], z[3], z[4]];
}

// Incoming local equations A dz + B ds = b eta. For an entering face
// dmu = sign*eta. For a releasing face dg = -sign*eta. Thus the
// eliminated normal is h_s - h_z A^-1 B and L_ij = -h_zi A^-1 b_j.
#[allow(clippy::too_many_arguments)]
fn publish_kkt(
    t: &mut EventTable,
    entity: Entity,
    bus: usize,
    c: &VscConverter,
    ctrl: &VscControl,
    valve: Option<&VscValveLimits>,
    dc: Option<&VscDcEnvelope>,
    layout: LocalLayout,
    v: f64,
    at: f64,
    st: &VscState,
    z: &[f64; MAX_LOC_DIM],
    asm: &LocalAssembly,
) {
    let (ip, iq) = (z[0], z[1]);
    let i2 = ip * ip + iq * iq;
    let pcc = matches!(ctrl.reactive, VscReactiveControl::PccVoltage { .. });
    // Re-evaluate stationarity with the physical droop, independently
    // of the frozen extension. Projection residuals below use gamma=1.
    t.faces.push(
        u8::from(st.limits.current_circle)
            | (u8::from(st.limits.modulation_ceiling) << 1)
            | (u8::from(st.limits.dc_power_max) << 2)
            | (u8::from(st.limits.dc_power_min) << 3),
    );
    t.audit(asm.f[0]);
    let mut fq = asm.f[1];
    if let VscReactiveControl::VoltVar { droop, .. } = ctrl.reactive {
        fq += (droop.eval(v).0 - droop.segment(at, v).0) / v;
    }
    t.audit(fq);
    if let VscReactiveControl::PccVoltage { v_set_pu } = ctrl.reactive {
        t.audit(v - v_set_pu + (st.lambda_q - st.q_ac_inj_pu));
    }

    // A face changes exactly one local equation. Use the four possible
    // unit columns (reactive, current, modulation, DC) in one stack solve.
    if layout.dim == 2 && !matches!(ctrl.reactive, VscReactiveControl::VoltVar { .. }) {
        return;
    }
    let mut basis = [[0.; MAX_LOC_DIM - 1]; MAX_LOC_DIM];
    for k in 1..layout.dim {
        basis[k][k - 1] = 1.;
    }
    if !t.scalar_only {
        solve_stack_multi_rhs(layout.dim, asm.a, &mut basis);
    }
    let response = |k: usize, scale: f64| basis.map(|row| scale * row[k - 1]).to_vec();
    let mut rows: Vec<(LocalPort, [f64; MAX_LOC_DIM])> = Vec::new();
    let mut face =
        |name, k: usize, upper: bool, active: bool, g: f64, grad: [f64; 3], scale: f64| {
            let sign = if upper { 1. } else { -1. };
            if t.scalar_only {
                return;
            }
            let value = if active { -sign * z[k] } else { sign * g };
            let mut p = t.local_port(entity, bus, name, 0, upper, active, value, scale);
            let mut normal = [0.; MAX_LOC_DIM];
            if active {
                normal[k] = -sign;
            } else {
                normal[0] = sign * grad[0];
                normal[1] = sign * grad[1];
                p.normal[1] = sign * grad[2];
            }
            p.response = response(k, if active { -sign } else { sign });
            p.event.direct = 0.;
            rows.push((p, normal));
        };
    let mut errors = [0.; 3];
    if let (Some(k), Some(a)) = (layout.idx_i, valve) {
        let g = 0.5 * (i2 - a.i_max_pu.powi(2));
        errors[0] = z[k] - (z[k] + g).max(0.);
        face(
            "VscI",
            k,
            true,
            st.limits.current_circle,
            g,
            [ip, iq, 0.],
            a.i_max_pu.powi(2),
        );
    }
    if let (Some(k), Some(a)) = (layout.idx_e, valve) {
        let (r, x) = (c.r_pu, c.x_pu);
        let zz = r * r + x * x;
        let ed = v + r * ip + x * iq;
        let g = 0.5 * (ed * ed + (x * ip - r * iq).powi(2) - a.e_max_pu.powi(2));
        errors[1] = z[k] - (z[k] + g).max(0.);
        face(
            "VscE",
            k,
            true,
            st.limits.modulation_ceiling,
            g,
            [v * r + zz * ip, v * x + zz * iq, ed],
            a.e_max_pu.powi(2),
        );
    }
    if let (Some(k), Some(a)) = (layout.idx_dc, dc) {
        let (lo, hi) = (a.p_dc_min_pu, a.p_dc_max_pu);
        let d = 2. * c.r_total_loss();
        let power = st.p_dc_in_pu;
        errors[2] = power - (power + z[k]).clamp(lo, hi);
        for (upper, bound, active, opposite) in [
            (true, hi, st.limits.dc_power_max, st.limits.dc_power_min),
            (false, lo, st.limits.dc_power_min, st.limits.dc_power_max),
        ] {
            if lo < hi && bound.is_finite() && !opposite {
                face(
                    "VscDC",
                    k,
                    upper,
                    active,
                    power - bound,
                    [v + d * ip, d * iq, ip],
                    bound.abs(),
                );
            }
        }
    }
    for error in errors {
        t.audit(error);
    }
    if t.scalar_only {
        return;
    }
    if let VscReactiveControl::VoltVar { droop, .. } = ctrl.reactive {
        for (k, voltage, jump) in droop.hinges() {
            let above = at > voltage;
            let sign = if above { -1. } else { 1. };
            let mut p = t.local_port(
                entity,
                bus,
                "VscVoltVar",
                k,
                true,
                above,
                sign * (v - voltage),
                voltage.abs(),
            );
            p.normal[1] = sign;
            p.response = response(1, -jump / v);
            rows.push((p, [0.; MAX_LOC_DIM]));
        }
    }
    for (p, h) in &mut rows {
        let dot = |a: &[f64]| h.iter().zip(a).map(|(x, y)| x * y).sum::<f64>();
        p.event.correction = -dot(&st.ns_d0);
        p.normal[0] -= dot(&st.ns_z_theta);
        p.normal[1] -= dot(&st.ns_z_vm);
        if pcc {
            p.normal[2] -= dot(&st.ns_z_lam);
            p.aux_power = -v * p.response[1];
        }
        p.power = [-v * p.response[0], -v * p.response[1]];
        p.event.direct -= dot(&p.response);
    }
    for i in 0..rows.len() {
        let (p, h) = &rows[i];
        let mut port = p.clone();
        for (j, (other, _)) in rows.iter().enumerate() {
            if i != j {
                let l = -h
                    .iter()
                    .zip(&other.response)
                    .map(|(x, y)| x * y)
                    .sum::<f64>();
                port.event.coupling.push((other.event.id.clone(), l));
            }
        }
        t.local_ports.push(port);
    }
}

fn vsc_reset_system(mut q: Query<(&mut VscState, &mut PortStamp)>) {
    for (mut st, mut stamp) in &mut q {
        let custom_slot = st.custom_slot;
        *st = VscState::default();
        st.custom_slot = custom_slot;
        *stamp = PortStamp::ZERO;
    }
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn vsc_eval_system(
    condense_mode: Res<VscCondenseMode>,
    cfg: Option<Res<super::QlimControlConfig>>,
    grid: Option<Res<HostGrid>>,
    buses: Option<Res<super::HostBusEntities>>,
    native: Option<Res<super::super::global_native::NativeGlobalWorkspace>>,
    mut host_state: ResMut<HostState>,
    mut events: Option<ResMut<EventTable>>,
    q_ds: Query<(&PermIdx, &super::DistributedSlack)>,
    mut q: Query<(
        Entity,
        Option<&PermIdx>,
        &PowerPort,
        &VscConverter,
        &VscControl,
        Option<&VscValveLimits>,
        Option<&VscDcEnvelope>,
        &mut VscState,
        &mut PortStamp,
    )>,
) {
    let is_native = native.is_some();
    let cfg = cfg.as_deref().copied().unwrap_or_default();
    let freeze = cfg.purpose.is_frozen_branch();
    let mut extra_mis = host_state.extra_mismatch;

    let find_island_rho = |z_vec: &[f64], bus_perm: usize| -> f64 {
        let (Some(g), Some(b)) = (grid.as_deref(), buses.as_deref()) else {
            return 0.0;
        };
        if !is_native || bus_perm >= b.island_of_perm.len() {
            return 0.0;
        }
        let isl = b.island_of_perm[bus_perm];
        for (perm, ds) in &q_ds {
            if g.is_aux_perm(perm.0)
                && ds.sensor_perm < b.island_of_perm.len()
                && b.island_of_perm[ds.sensor_perm] == isl
            {
                let a = perm.0 - g.n_host;
                if a < z_vec.len() {
                    return z_vec[a];
                }
            }
        }
        0.0
    };

    for (entity, perm, port, conv, ctrl, valve, dc_env, mut st, mut stamp) in &mut q {
        st.border_handle = None;
        if !conv.in_service || port.bus >= host_state.v_m.len() {
            *stamp = PortStamp::ZERO;
            st.u_rho_port = [0.0, 0.0];
            st.pcc_d_rho = 0.0;
            continue;
        }
        let native_aux_slot = if is_native
            && let (Some(g), Some(p)) = (grid.as_deref(), perm)
            && g.is_aux_perm(p.0)
        {
            let a = p.0 - g.n_host;
            (a < host_state.z.len()).then_some(a)
        } else {
            None
        };
        if let Some(a) = native_aux_slot {
            st.lambda_q = host_state.z[a];
        }

        let theta_s = host_state.v_a[port.bus];
        let vm_s = host_state.v_m[port.bus];
        if !st.initialized {
            let (ip0, iq0) = initial_guess_for(conv, ctrl.active, ctrl.reactive, dc_env, vm_s);
            st.i_p_pu = ip0;
            st.i_q_pu = iq0;
            st.initialized = true;
        }

        let mut z = [st.i_p_pu, st.i_q_pu, st.mu[0], st.mu[1], st.mu[2]];
        let table = events.as_deref_mut().filter(|t| t.active);
        let at = table
            .as_ref()
            .and_then(|t| t.anchors.get(&entity))
            .copied()
            .unwrap_or(vm_s);
        let frozen = (freeze && table.is_some()).then_some(Frozen {
            vm: at,
            flags: st.limits,
        });
        let (effective_active, freq_weight, relax_cold_droop) = match ctrl.active {
            VscActiveControl::FrequencyDroop { p_ref_pu, weight } => {
                let rho = find_island_rho(&host_state.z, port.bus);
                let relax = host_state.iter == 0
                    && rho == 0.0
                    && !freeze
                    && table.is_none()
                    && (valve.is_some() || dc_env.is_some());
                if relax {
                    host_state.force_continue = true;
                }
                (
                    VscActiveControl::AcPower {
                        p_inj_pu: p_ref_pu + weight * rho,
                    },
                    weight,
                    relax,
                )
            }
            other => (other, 0.0, false),
        };
        let effective_reactive = match ctrl.reactive {
            VscReactiveControl::PccVoltage { .. } => {
                // Unified MCP formulation: keep the command coordinate `lambda_q`
                // active on both regulating and hardware-limited faces. The outer
                // row `Phi_PCC = (V - V_set) + (lambda_q - Q_ac) = 0` eliminates
                // `lambda_q` into the inner KKT stationarity law without synthetic probes.
                VscReactiveControl::ReactivePower {
                    q_inj_pu: st.lambda_q,
                }
            }
            other => other,
        };
        let eff_valve = if relax_cold_droop { None } else { valve };
        let eff_dc_env = if relax_cold_droop { None } else { dc_env };

        let st_mut = st.as_mut();
        let out = evaluate_vsc_inner(
            conv,
            effective_active,
            effective_reactive,
            freq_weight,
            eff_valve,
            eff_dc_env,
            *condense_mode,
            theta_s,
            vm_s,
            &mut z,
            frozen,
            Some((
                &mut st_mut.ns_d0,
                &mut st_mut.ns_z_theta,
                &mut st_mut.ns_z_vm,
                &mut st_mut.ns_z_lam,
                &mut st_mut.ns_z_rho,
                &mut st_mut.ns_dim,
            )),
        );

        sync_observable_state(conv, theta_s, vm_s, &z, &mut st);
        st.u_lambda_port = out.u_lambda;
        st.u_rho_port = out.u_rho;
        st.pcc_d_rho = vm_s * st.ns_z_rho[1];
        st.local_iters = out.iters;
        st.min_pivot = out.min_pivot;
        st.limits = out.assembly.flags;
        *stamp = out.stamp;
        if let VscReactiveControl::PccVoltage { v_set_pu } = ctrl.reactive {
            // Linear-in-lambda_q unified PCC MCP law:
            //   Phi_PCC = (V - V_set) + (lambda_q - Q_ac) = 0
            // Eliminates the nonlinear `lambda_q / V` cross-term that can overshoot
            // into a 2-cycle when entering saturation from a large unsaturated step.
            st.pcc_phi = vm_s - v_set_pu + (st.lambda_q - st.q_ac_inj_pu) + vm_s * st.ns_d0[1];
            st.pcc_row = [
                vm_s * st.ns_z_theta[1],
                1.0 - st.i_q_pu - 2.0 * conv.b_filter_pu * vm_s + vm_s * st.ns_z_vm[1],
                1.0 + vm_s * st.ns_z_lam[1],
            ];
            let q_gap = st.lambda_q - st.q_ac_inj_pu;
            st.pcc_mode = if (st.limits.current_circle || st.limits.modulation_ceiling)
                && q_gap.abs() > 1e-10
            {
                if q_gap > 0.0 {
                    RemoteMode::AtMax
                } else {
                    RemoteMode::AtMin
                }
            } else {
                RemoteMode::Regulating
            };
        }
        if out.min_pivot == 0. {
            host_state.last_error = Some("Singular VSC local KKT factor".into());
            return;
        }
        if let Some(t) = table {
            t.anchor(entity, vm_s, freeze);
            let layout = LocalLayout::build(valve, dc_env);
            let asm = &out.assembly;
            publish_kkt(
                t,
                entity,
                port.bus,
                conv,
                ctrl,
                valve,
                dc_env,
                layout,
                vm_s,
                frozen.map_or(vm_s, |f| f.vm),
                &st,
                &z,
                asm,
            );
        }
        if out.res_norm > LOCAL_SSN_TOL
            || *condense_mode == VscCondenseMode::NewtonSchur
            || events.as_ref().is_some_and(|t| t.active)
        {
            extra_mis = extra_mis.max(out.res_norm);
        }
    }

    host_state.extra_mismatch = extra_mis;
}

fn vsc_emit_pcc_border_system(
    grid: Res<HostGrid>,
    mut border: ResMut<BorderTable>,
    mut state: ResMut<HostState>,
    mut q: Query<(&PowerPort, &VscConverter, &VscControl, &mut VscState)>,
) {
    let n_active = grid.n_active();
    let npq = grid.npq;

    for (port, conv, ctrl, mut st) in &mut q {
        st.border_handle = None;
        if !conv.in_service {
            continue;
        }
        let VscReactiveControl::PccVoltage { .. } = ctrl.reactive else {
            continue;
        };
        if port.bus >= npq {
            continue;
        }

        let bus = port.bus;
        let h = match st.custom_slot {
            Some(cid) => border.alloc_custom_port(cid),
            None => border.alloc_port(None),
        };
        let bp = border.port_mut(h);
        if st.u_lambda_port[0] != 0.0 {
            bp.u_col.push((bus, st.u_lambda_port[0]));
        }
        bp.u_col.push((n_active + bus, st.u_lambda_port[1]));
        bp.w_row.push((bus, st.pcc_row[0]));
        bp.w_row.push((n_active + bus, st.pcc_row[1]));
        bp.c_row.push((h.0, st.pcc_row[2]));
        bp.phi = st.pcc_phi;
        st.border_handle = Some(h);
        state.extra_mismatch = state.extra_mismatch.max(bp.phi.abs());
    }
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn vsc_post_update_system(
    condense_mode: Res<VscCondenseMode>,
    grid: Res<HostGrid>,
    buses: Option<Res<super::HostBusEntities>>,
    border: Res<BorderTable>,
    state: Res<HostState>,
    events: Option<Res<EventTable>>,
    q_ds: Query<(&PermIdx, &super::DistributedSlack)>,
    mut q: Query<(
        Entity,
        Option<&PermIdx>,
        &PowerPort,
        &VscConverter,
        &VscControl,
        &mut VscState,
    )>,
) {
    if !state.is_step_apply_mode() {
        return;
    }
    let is_tangent = state.mode == SolveMode::Tangent;
    let damp = state.damping;

    for (entity, perm_idx, port, conv, ctrl, mut st) in &mut q {
        if !conv.in_service {
            continue;
        }
        let mut d_lam = 0.0;
        if matches!(ctrl.reactive, VscReactiveControl::PccVoltage { .. }) {
            if let Some(h) = st.border_handle {
                d_lam = state.du[h.0];
                st.lambda_q += damp * d_lam;
            } else if let Some(p) = perm_idx
                && grid.is_aux_perm(p.0)
                && state.dz.len() == grid.n_aux
            {
                d_lam = state.dz[p.0 - grid.n_host];
                st.lambda_q += damp * d_lam;
            }
        }
        let d_rho = if matches!(ctrl.active, VscActiveControl::FrequencyDroop { .. })
            && state.dz.len() == grid.n_aux
            && let Some(b) = buses.as_deref()
            && port.bus < b.island_of_perm.len()
        {
            let isl = b.island_of_perm[port.bus];
            q_ds.iter()
                .find(|(p, ds)| {
                    grid.is_aux_perm(p.0)
                        && ds.sensor_perm < b.island_of_perm.len()
                        && b.island_of_perm[ds.sensor_perm] == isl
                })
                .map_or(0.0, |(p, _)| state.dz[p.0 - grid.n_host])
        } else {
            0.0
        };

        if *condense_mode == VscCondenseMode::NewtonSchur {
            let (dva_s, dvm_s) = host_bus_increment(&grid, &border, &state, port.bus);
            let mut z = [st.i_p_pu, st.i_q_pu, st.mu[0], st.mu[1], st.mu[2]];
            for (r, zr) in z.iter_mut().enumerate().take(st.ns_dim) {
                let d0 = if is_tangent { 0.0 } else { st.ns_d0[r] };
                let mut dz = -(d0
                    + st.ns_z_theta[r] * dva_s
                    + st.ns_z_vm[r] * dvm_s
                    + st.ns_z_lam[r] * d_lam
                    + st.ns_z_rho[r] * d_rho);
                if is_tangent && let Some(t) = events.as_deref() {
                    for (id, u) in &t.recovery {
                        if id.entity == entity
                            && let Some(p) = t.local_ports.iter().find(|p| p.event.id == *id)
                        {
                            dz += p.response[r] * u[0];
                        }
                    }
                }
                *zr += damp * dz;
            }
            let theta_new = state.v_a[port.bus] + damp * dva_s;
            let vm_new = (state.v_m[port.bus] + damp * dvm_s).max(1e-4);
            sync_observable_state(conv, theta_new, vm_new, &z, &mut st);
        }
    }
}

/// Composable port-based Voltage Source Converter plugin.
#[derive(Clone, Copy, Debug, Default)]
pub struct VscPlugin {
    pub condense_mode: VscCondenseMode,
}

impl VscPlugin {
    pub const fn new(condense_mode: VscCondenseMode) -> Self {
        Self { condense_mode }
    }
}

fn vsc_claim_dofs_system(
    mut state: ResMut<HostState>,
    mut dof: ResMut<DofOwnershipTable>,
    q_vsc: Query<(&PowerPort, Option<&HostOrigBus>, &VscConverter, &VscControl)>,
) {
    if state.last_error.is_some() || dof.bits.is_empty() {
        return;
    }
    for (port, orig, conv, ctrl) in &q_vsc {
        if !conv.in_service {
            continue;
        }
        let slot = if dof.subworld_mode {
            orig.map_or(port.bus, |o| o.0)
        } else {
            port.bus
        };
        if slot >= dof.bits.len() {
            continue;
        }
        if matches!(ctrl.active, VscActiveControl::GfmAngle { .. }) {
            dof.set(slot, DofOwnershipTable::ANGLE_REF);
        }
        if matches!(ctrl.reactive, VscReactiveControl::PccVoltage { .. }) {
            if dof.has(slot, DofOwnershipTable::VM_ROW) {
                state.last_error = Some(format!(
                    "ConflictingReactiveOwnership: VSC PccVoltage collides with existing voltage pin on bus {}",
                    orig.map_or(port.bus, |o| o.0)
                ));
                return;
            }
            dof.set(slot, DofOwnershipTable::VM_ROW);
        }
    }
}

fn vsc_reserve_pcc_borders_system(
    grid: Res<HostGrid>,
    state: Res<HostState>,
    mut reg: ResMut<CustomBorderRegistry>,
    mut q_vsc: Query<(&PowerPort, &VscConverter, &VscControl, &mut VscState)>,
) {
    if state.last_error.is_some() {
        return;
    }
    let npq = grid.npq;
    let n_active = grid.n_active();
    for (port, conv, ctrl, mut st) in &mut q_vsc {
        if conv.in_service
            && matches!(ctrl.reactive, VscReactiveControl::PccVoltage { .. })
            && port.bus < npq
        {
            let bus = port.bus;
            let id = reg.push(
                vec![bus, n_active + bus],
                vec![bus, n_active + bus],
                Vec::new(),
            );
            st.custom_slot = Some(id);
        } else {
            st.custom_slot = None;
        }
    }
}

impl Plugin for VscPlugin {
    fn build(&self, app: &mut App) {
        app.insert_resource(self.condense_mode);
        register_checkpoint_component::<VscState>(app);
        app.add_systems(SolverReset, vsc_reset_system);
        app.add_systems(
            SolverValidate,
            vsc_claim_dofs_system.in_set(ValidateSet::ClaimDofs),
        );
        app.add_systems(
            SolverCompile,
            vsc_reserve_pcc_borders_system
                .in_set(CompileSet::ReserveBorders)
                .run_if(not(is_native_global)),
        );
        app.add_systems(
            SolverPre,
            (
                vsc_eval_system.in_set(PreSet::EvalDevices),
                vsc_emit_pcc_border_system
                    .in_set(PreSet::EmitBorders)
                    .run_if(not(is_native_global)),
            ),
        );
        app.add_systems(
            SolverPost,
            vsc_post_update_system
                .in_set(PostSet::ApplyUpdates)
                .before(super::super::kernel::host_voltage_post_update_system),
        );
    }
}

#[cfg(test)]
mod tests {
    use nalgebra_sparse::{CooMatrix, CscMatrix};
    use num_complex::Complex64;

    use crate::{
        basic::{
            jacobian_cache::{JacobianCache, mirror_positions},
            solver::DefaultSolver,
        },
        kron_ecs::{
            GlobalAugmentedMatrixPlugin, HostEntityCatalog, HostGrid, HostSolveOptions, KronHost,
            MatrixWorkspace, PortStamp, PowerPort,
        },
    };

    use super::*;

    /// Build a clean small `n`-bus host grid directly from undirected branches `(u, v, z_pu)`
    /// and scheduled injections `s_spec_pu` (`[PQ (0..npq) | Slack (npq..n)]`).
    fn build_small_grid(
        n_host: usize,
        npq: usize,
        branches: &[(usize, usize, Complex64)],
        s_spec_pu: Vec<Complex64>,
        v_init: Vec<Complex64>,
    ) -> HostGrid {
        let mut coo = CooMatrix::new(n_host, n_host);
        for i in 0..n_host {
            coo.push(i, i, Complex64::new(0.0, 0.0));
        }
        for &(u, v, z) in branches {
            let y = Complex64::new(1.0, 0.0) / z;
            coo.push(u, u, y);
            coo.push(v, v, y);
            coo.push(u, v, -y);
            coo.push(v, u, -y);
        }
        let y_host = CscMatrix::from(&coo);
        let mirror = mirror_positions(&y_host);
        let j_pat =
            JacobianCache::build_from_permuted(y_host.col_offsets(), y_host.row_indices(), 0, npq);
        HostGrid {
            n_host,
            npq,
            npv: 0,
            n_static_slack: n_host - npq,
            n_dyn: 0,
            n_aux: 0,
            sbase: 100.0,
            y_host,
            mirror,
            j_pat,
            s_base_pu: s_spec_pu,
            s_dir_pu: vec![Complex64::new(0.0, 0.0); n_host],
            v_init,
            perm_to_orig: (0..n_host).collect(),
            orig_to_host_perm: (0..n_host).collect(),
            n_orig_buses: n_host,
        }
    }

    #[test]
    fn vsc_unconstrained_matches_explicit_4bus_ac_dc_physics_in_q_and_vm_modes() {
        // 3-bus AC feeder: Bus 2 (Slack 1.02 p.u.) --Z01-- Bus 0 (mid load) --Z12-- Bus 1 (PCC + VSC).
        // Compare 3-bus condensed VSC against an explicit 4-bus AC grid where Bus 3 IS the VSC bridge!
        let z01 = Complex64::new(0.01, 0.08);
        let z12 = Complex64::new(0.015, 0.10);
        let z_vsc = Complex64::new(0.012, 0.12);
        let p_loss_0 = 0.005;
        let p_dc_in = 0.50; // 50 MW DC input
        let q_inj_set = 0.20; // +20 MVar capacitive at PCC

        let grid3 = build_small_grid(
            3,
            2,
            &[(2, 0, z01), (0, 1, z12)],
            vec![
                Complex64::new(-0.40, -0.15),
                Complex64::new(-0.60, -0.25),
                Complex64::new(0.0, 0.0),
            ],
            vec![
                Complex64::new(1.0, 0.0),
                Complex64::new(1.0, 0.0),
                Complex64::new(1.02, 0.0),
            ],
        );

        for mode in [VscCondenseMode::LocalSsn, VscCondenseMode::NewtonSchur] {
            let mut b =
                KronHost::<DefaultSolver>::builder(grid3.clone(), HostEntityCatalog::default())
                    .add_plugin(VscPlugin::new(mode))
                    .add_plugin(GlobalAugmentedMatrixPlugin::<DefaultSolver>::default());
            let vsc_e = b
                .world_mut()
                .spawn((
                    PowerPort::new(1),
                    PortStamp::ZERO,
                    VscConverter {
                        in_service: true,
                        r_pu: z_vsc.re,
                        x_pu: z_vsc.im,
                        b_filter_pu: 0.0,
                        r_loss_pu: 0.0,
                        p_loss_0_pu: p_loss_0,
                        v_dc_pu: 1.0,
                    },
                    VscControl {
                        active: VscActiveControl::DcPower {
                            p_dc_in_pu: p_dc_in,
                        },
                        reactive: VscReactiveControl::ReactivePower {
                            q_inj_pu: q_inj_set,
                        },
                    },
                    VscState::default(),
                ))
                .id();
            let mut host = b.build();
            validate_vsc_configuration(host.world_mut()).unwrap();
            let rep = host.solve(&HostSolveOptions {
                tol: 1e-12,
                max_iter: 20,
                ..Default::default()
            });
            assert!(rep.converged, "{mode:?} failed: {:?}", rep.error);
            assert!(
                rep.iterations <= 6,
                "expected <= 6 pure NR steps, got {}",
                rep.iterations
            );

            // Verify exact physical KCL across coupling impedance `z_vsc` between `v_c` and `V_pcc`!
            let st = *host.world().entity(vsc_e).get::<VscState>().unwrap();
            let v_pcc = rep.v_host[1];
            let i_branch = (st.v_c - v_pcc) / z_vsc;
            let s_pcc_inj = v_pcc * i_branch.conj();
            let s_bridge = st.v_c * i_branch.conj();
            assert!((s_pcc_inj.re - st.p_ac_inj_pu).abs() < 1e-13);
            assert!((s_pcc_inj.im - q_inj_set).abs() < 1e-12);
            assert!((s_bridge.re + p_loss_0 - p_dc_in).abs() < 1e-12);
        }

        // Now test zero-droop `PccVoltage` (`|V_pcc| = 1.01 p.u.`) and release upon current limit!
        let mut b_vm = KronHost::<DefaultSolver>::builder(grid3, HostEntityCatalog::default())
            .add_plugin(VscPlugin::new(VscCondenseMode::LocalSsn));
        let vsc_e = b_vm
            .world_mut()
            .spawn((
                PowerPort::new(1),
                PortStamp::ZERO,
                VscConverter::new(z_vsc.re, z_vsc.im),
                VscControl {
                    active: VscActiveControl::AcPower { p_inj_pu: 0.45 },
                    reactive: VscReactiveControl::PccVoltage { v_set_pu: 1.01 },
                },
                VscState::default(),
            ))
            .id();
        let mut host_vm = b_vm.build();
        let r_unsat = host_vm.solve(&HostSolveOptions {
            tol: 1e-12,
            ..Default::default()
        });
        assert!(r_unsat.converged);
        assert!((r_unsat.v_host[1].norm() - 1.01).abs() < 1e-11);
        assert_eq!(
            r_unsat.k_max, 1,
            "Unsaturated PccVoltage uses 1 Channel-B port"
        );

        // Dynamically attach tight `VscValveLimits` so reactive current hits `I_max = 0.48 p.u.` ->
        // PCC voltage clamp automatically releases and `symbolic_builds` stays 1!
        host_vm
            .world_mut()
            .entity_mut(vsc_e)
            .insert(VscValveLimits::new(
                0.48,
                f64::INFINITY,
                VscPriority::ActiveFirst,
            ));
        let r_sat = host_vm.solve(&HostSolveOptions {
            tol: 1e-12,
            ..Default::default()
        });
        assert!(r_sat.converged);
        assert_eq!(r_sat.symbolic_builds, 1);
        let st_sat = *host_vm.world().entity(vsc_e).get::<VscState>().unwrap();
        assert_eq!(st_sat.pcc_mode, RemoteMode::AtMax);
        assert!(st_sat.limits.current_circle);
        assert!((st_sat.i_mag_pu - 0.48).abs() < 1e-10);
        assert!(r_sat.v_host[1].norm() < 1.01 - 1e-3);
    }

    #[test]
    fn vsc_composable_dc_envelope_statcom_clipping_recapture_and_component_removal() {
        let grid = build_small_grid(
            2,
            1,
            &[(1, 0, Complex64::new(0.01, 0.06))],
            vec![Complex64::new(-0.30, -0.20), Complex64::new(0.0, 0.0)],
            vec![Complex64::new(1.0, 0.0), Complex64::new(1.0, 0.0)],
        );
        let mut b = KronHost::<DefaultSolver>::builder(grid, HostEntityCatalog::default())
            .add_plugin(VscPlugin::new(VscCondenseMode::LocalSsn))
            .add_plugin(GlobalAugmentedMatrixPlugin::<DefaultSolver>::default());

        // 1. Start as pure E-STATCOM (`VscDcEnvelope::statcom()`, `P_dc_in == 0`):
        let vsc_e = b
            .world_mut()
            .spawn((
                PowerPort::new(0),
                PortStamp::ZERO,
                VscConverter {
                    in_service: true,
                    r_pu: 0.008,
                    x_pu: 0.10,
                    b_filter_pu: 0.02,
                    r_loss_pu: 0.005,
                    p_loss_0_pu: 0.004,
                    v_dc_pu: 1.0,
                },
                VscControl {
                    active: VscActiveControl::AcPower { p_inj_pu: 0.0 },
                    reactive: VscReactiveControl::InternalEmf {
                        e_set_pu: 1.05,
                        k_q_droop: 0.02,
                    },
                },
                VscValveLimits::new(1.0, 1.15, VscPriority::ReactiveFirst),
                VscDcEnvelope::statcom(),
                VscState::default(),
            ))
            .id();
        let mut host = b.build();
        let opts = HostSolveOptions {
            tol: 1e-12,
            ..Default::default()
        };

        let r_statcom = host.solve(&opts);
        assert!(r_statcom.converged);
        let st1 = *host.world().entity(vsc_e).get::<VscState>().unwrap();
        assert!(
            st1.p_dc_in_pu.abs() < 1e-12,
            "STATCOM must have zero net DC power"
        );
        assert!(
            (st1.p_ac_inj_pu + st1.p_loss_pu).abs() < 1e-12,
            "STATCOM must draw exact bridge + reactor losses from AC grid"
        );

        // 2. Attach DC-coupled 1.3 p.u. PV + Battery (`SoC = 50%`, `p_ch_max = 0.5 p.u.`):
        //    PV produces 1.30 p.u., AC valve caps at `I_max = 1.0 p.u.` -> surplus charges battery!
        let bess_50 = VscDcEnvelope::battery_soc(
            0.50, 0.50, 0.50, 0.10, 0.90, 200.0, 100.0, 0.25, 0.95, 0.95,
        );
        let hybrid_50 = VscDcEnvelope::hybrid_renewable_battery(1.30, bess_50);
        {
            let mut em = host.world_mut().entity_mut(vsc_e);
            em.insert(hybrid_50);
            em.get_mut::<VscControl>().unwrap().active =
                VscActiveControl::DcPower { p_dc_in_pu: 1.30 };
            em.get_mut::<VscValveLimits>().unwrap().priority = VscPriority::ActiveFirst;
        }
        let r_hybrid_mid = host.solve(&opts);
        assert!(r_hybrid_mid.converged);
        let st2 = *host.world().entity(vsc_e).get::<VscState>().unwrap();
        assert!(
            st2.limits.current_circle,
            "AC bridge must cap on I_max = 1.0 circle"
        );
        assert!(!st2.limits.dc_power_max);
        let p_bess_charge_mw = (1.30 - st2.p_dc_in_pu) * 100.0;
        assert!(
            p_bess_charge_mw > 25.0,
            "Surplus solar (>25 MW) recaptured into DC battery"
        );

        // 3. Battery reaches `SoC = 90%` (full -> `p_ch_max_soc = 0`), while `I_max` raised to 1.5 ->
        //    DC envelope caps `P_dc_in` at `1.30 p.u.` MPPT ceiling; then if MPPT drops to `0.35 p.u.`
        //    at `SoC = 10%` (empty), DC upper bound clamps output cleanly!
        let bess_empty = VscDcEnvelope::battery_soc(
            0.50, 0.50, 0.10, 0.10, 0.90, 200.0, 100.0, 0.25, 0.95, 0.95,
        );
        let hybrid_empty = VscDcEnvelope::hybrid_renewable_battery(0.35, bess_empty);
        host.world_mut().entity_mut(vsc_e).insert(hybrid_empty);
        let r_empty = host.solve(&opts);
        assert!(r_empty.converged);
        let st3 = *host.world().entity(vsc_e).get::<VscState>().unwrap();
        assert!(st3.limits.dc_power_max);
        assert!((st3.p_dc_in_pu - 0.35).abs() < 1e-11);

        // 4. Remove `VscDcEnvelope` completely -> local KKT drops the DC multiplier (`ns_dim` shrinks)!
        host.world_mut().entity_mut(vsc_e).remove::<VscDcEnvelope>();
        let r_removed = host.solve(&opts);
        assert!(r_removed.converged);
        let st4 = *host.world().entity(vsc_e).get::<VscState>().unwrap();
        assert_eq!(
            st4.ns_dim, 4,
            "Removing VscDcEnvelope shrinks local system from 5x5 to 4x4"
        );
        assert!(!st4.limits.dc_power_max);
        assert_eq!(
            host.world()
                .resource::<MatrixWorkspace<DefaultSolver>>()
                .symbolic_builds,
            1,
            "Global KLU symbolic factorization never rebuilt across any VSC component mutation!"
        );
    }

    #[test]
    fn vsc_dual_circle_corner_intersection_and_local_ssn_vs_newton_schur() {
        // Stress test the non-smooth corner `B_I \cap B_E` where BOTH `|I| == I_max` AND `|V_c| == E_max`
        // bind simultaneously, comparing `LocalSsn` vs `NewtonSchur`.
        let grid = build_small_grid(
            2,
            1,
            &[(1, 0, Complex64::new(0.01, 0.08))],
            vec![Complex64::new(-0.20, -0.10), Complex64::new(0.0, 0.0)],
            vec![Complex64::new(1.02, 0.0), Complex64::new(1.03, 0.0)],
        );

        let solve_with = |mode: VscCondenseMode| -> (usize, Complex64, VscState) {
            let mut b =
                KronHost::<DefaultSolver>::builder(grid.clone(), HostEntityCatalog::default())
                    .add_plugin(VscPlugin::new(mode))
                    .add_plugin(GlobalAugmentedMatrixPlugin::<DefaultSolver>::default());
            let e = b
                .world_mut()
                .spawn((
                    PowerPort::new(0),
                    PortStamp::ZERO,
                    VscConverter::new(0.01, 0.15),
                    VscControl {
                        // Command (1.20, 0.90) squarely inside the normal cone of `B_I \cap B_E`!
                        active: VscActiveControl::AcPower { p_inj_pu: 1.20 },
                        reactive: VscReactiveControl::ReactivePower { q_inj_pu: 0.90 },
                    },
                    VscValveLimits::new(1.00, 1.12, VscPriority::AnglePreserving),
                    VscState::default(),
                ))
                .id();
            let mut host = b.build();
            let rep = host.solve(&HostSolveOptions {
                tol: 1e-12,
                max_iter: 20,
                ..Default::default()
            });
            assert!(
                rep.converged,
                "{mode:?} failed at dual-circle corner: {:?}",
                rep.error
            );
            let st = *host.world().entity(e).get::<VscState>().unwrap();
            (rep.iterations, rep.v_host[0], st)
        };

        let (it_ssn, v_ssn, st_ssn) = solve_with(VscCondenseMode::LocalSsn);
        let (it_ns, v_ns, st_ns) = solve_with(VscCondenseMode::NewtonSchur);

        assert!(st_ssn.limits.current_circle && st_ssn.limits.modulation_ceiling);
        assert!(st_ns.limits.current_circle && st_ns.limits.modulation_ceiling);
        assert!((st_ssn.i_mag_pu - 1.00).abs() < 1e-11);
        assert!((st_ssn.v_c.norm() - 1.12).abs() < 1e-11);
        assert!(
            (v_ssn - v_ns).norm() < 1e-11,
            "LocalSsn and NewtonSchur must reach identical fixed point"
        );
        assert!(
            it_ssn <= 6,
            "LocalSsn consistent tangent should converge in <= 6 steps (got {it_ssn}, NS={it_ns})"
        );
    }

    #[test]
    fn vsc_gfm_stabilizes_slackless_island_and_conflict_checker_rejects_invalid_setups() {
        // 2-bus SLACKLESS island (`n_host = 2, npq = 2, npv = 0` — ZERO Slack buses in HostGrid!).
        let island_grid = build_small_grid(
            2,
            2,
            &[(0, 1, Complex64::new(0.02, 0.08))],
            vec![
                Complex64::new(0.0, 0.0),     // Bus 0: VSC bus
                Complex64::new(-0.45, -0.20), // Bus 1: Island PQ load
            ],
            vec![Complex64::new(1.0, 0.0), Complex64::new(0.98, -0.05)],
        );

        let mut b = KronHost::<DefaultSolver>::builder(island_grid, HostEntityCatalog::default())
            .add_plugin(VscPlugin::new(VscCondenseMode::LocalSsn))
            .add_plugin(GlobalAugmentedMatrixPlugin::<DefaultSolver>::default());
        let vsc_e = b
            .world_mut()
            .spawn((
                PowerPort::new(0),
                PortStamp::ZERO,
                VscConverter::new(0.01, 0.10),
                // Initially GFL-only in an island -> ConflictCheck must catch missing angle reference!
                VscControl {
                    active: VscActiveControl::AcPower { p_inj_pu: 0.45 },
                    reactive: VscReactiveControl::ReactivePower { q_inj_pu: 0.20 },
                },
                VscValveLimits::new(1.20, 1.20, VscPriority::AnglePreserving),
                VscState::default(),
            ))
            .id();
        let mut host = b.build();

        assert_eq!(
            validate_vsc_configuration(host.world_mut()),
            Err(VscConflictError::IslandMissingAngleReference)
        );

        // Switch VSC in-place to `GfmAngle + InternalEmf` -> forms island voltage & angle with `k_border == 0`!
        host.world_mut().entity_mut(vsc_e).insert(VscControl {
            active: VscActiveControl::GfmAngle {
                p_ref_pu: 0.45,
                k_droop_rad_per_pu: 0.05,
                delta_ref_rad: 0.0,
            },
            reactive: VscReactiveControl::InternalEmf {
                e_set_pu: 1.03,
                k_q_droop: 0.02,
            },
        });
        validate_vsc_configuration(host.world_mut()).unwrap();

        let rep = host.solve(&HostSolveOptions {
            tol: 1e-12,
            max_iter: 15,
            ..Default::default()
        });
        assert!(
            rep.converged,
            "Slackless GFM island failed: {:?}",
            rep.error
        );
        assert_eq!(
            rep.k_max, 0,
            "GFM behind coupling impedance condenses 100% into 2x2 PortStamp!"
        );
        assert!(rep.iterations <= 6);

        // Also verify duplicate stiff `PccVoltage` on the same bus is rejected deterministically.
        let vsc2 = host
            .world_mut()
            .spawn((
                PowerPort::new(0),
                PortStamp::ZERO,
                VscConverter::new(0.01, 0.10),
                VscControl {
                    active: VscActiveControl::AcPower { p_inj_pu: 0.1 },
                    reactive: VscReactiveControl::PccVoltage { v_set_pu: 1.01 },
                },
                VscState::default(),
            ))
            .id();
        host.world_mut().entity_mut(vsc_e).insert(VscControl {
            active: VscActiveControl::GfmAngle {
                p_ref_pu: 0.35,
                k_droop_rad_per_pu: 0.05,
                delta_ref_rad: 0.0,
            },
            reactive: VscReactiveControl::PccVoltage { v_set_pu: 1.02 },
        });
        assert_eq!(
            validate_vsc_configuration(host.world_mut()),
            Err(VscConflictError::ConflictingPccVoltageLock {
                bus: 0,
                first: vsc_e,
                second: vsc2,
            })
        );
    }

    #[test]
    fn vsc_pcc_voltage_warm_releases_from_qmax_and_qmin_without_probes() {
        for mode in [VscCondenseMode::LocalSsn, VscCondenseMode::NewtonSchur] {
            let grid = build_small_grid(
                2,
                1,
                &[(1, 0, Complex64::new(0.01, 0.08))],
                vec![Complex64::new(-2.0, -2.2), Complex64::new(0.0, 0.0)],
                vec![Complex64::new(1.0, 0.0), Complex64::new(1.0, 0.0)],
            );
            let mut b = KronHost::<DefaultSolver>::builder(grid, HostEntityCatalog::default())
                .add_plugin(VscPlugin::new(mode));
            let vsc_e = b
                .world_mut()
                .spawn((
                    PowerPort::new(0),
                    PortStamp::ZERO,
                    VscConverter::new(0.0, 0.08),
                    VscControl {
                        active: VscActiveControl::DcPower { p_dc_in_pu: 0.0 },
                        reactive: VscReactiveControl::PccVoltage { v_set_pu: 1.0 },
                    },
                    VscValveLimits::new(1.0, f64::INFINITY, VscPriority::ReactiveFirst),
                    VscDcEnvelope::statcom(),
                    VscState::default(),
                ))
                .id();
            let mut host = b.build();
            let warm_opts = HostSolveOptions {
                tol: 1e-12,
                max_iter: 20,
                reset_voltages_before_solve: false,
                ..Default::default()
            };

            // 1. Saturate positively at QMax (V < 1.0, Q = +I_max * V).
            let r1 = host.solve(&warm_opts);
            assert!(r1.converged, "{mode:?} high-Q failed: {:?}", r1.error);
            let st1 = *host.world().entity(vsc_e).get::<VscState>().unwrap();
            assert_eq!(st1.pcc_mode, RemoteMode::AtMax);
            assert!(st1.limits.current_circle);
            assert!(r1.v_host[0].norm() < 0.99);

            // 2. Drop load Q in-place (warm solve) -> must release QMax back to Regulating (V == 1.0).
            host.world_mut().resource_mut::<HostGrid>().s_base_pu[0] = Complex64::new(-2.0, -0.4);
            let r2 = host.solve(&warm_opts);
            assert!(r2.converged, "{mode:?} release-QMax failed: {:?}", r2.error);
            let st2 = *host.world().entity(vsc_e).get::<VscState>().unwrap();
            assert_eq!(st2.pcc_mode, RemoteMode::Regulating);
            assert!(!st2.limits.current_circle);
            assert!((r2.v_host[0].norm() - 1.0).abs() < 1e-11);

            // 3. Capacitive overvoltage saturates negatively at QMin (V > 1.0, Q = -I_max * V).
            host.world_mut().resource_mut::<HostGrid>().s_base_pu[0] = Complex64::new(-0.2, 2.0);
            let r3 = host.solve(&warm_opts);
            assert!(r3.converged, "{mode:?} cap-QMin failed: {:?}", r3.error);
            let st3 = *host.world().entity(vsc_e).get::<VscState>().unwrap();
            assert_eq!(st3.pcc_mode, RemoteMode::AtMin);
            assert!(st3.limits.current_circle);
            assert!(r3.v_host[0].norm() > 1.01);

            // 4. Return to moderate load (warm solve) -> must release QMin back to Regulating (V == 1.0).
            host.world_mut().resource_mut::<HostGrid>().s_base_pu[0] = Complex64::new(-2.0, -0.4);
            let r4 = host.solve(&warm_opts);
            assert!(
                r4.converged,
                "{mode:?} release-QMin failed: it={} mis={:.3e} v={:.4} st={:?}",
                r4.iterations,
                r4.max_mismatch,
                r4.v_host[0].norm(),
                host.world().entity(vsc_e).get::<VscState>().unwrap()
            );
            let st4 = *host.world().entity(vsc_e).get::<VscState>().unwrap();
            assert_eq!(st4.pcc_mode, RemoteMode::Regulating);
            assert!(!st4.limits.current_circle);
            assert!((r4.v_host[0].norm() - 1.0).abs() < 1e-11);
            assert!((st4.q_ac_inj_pu - st2.q_ac_inj_pu).abs() < 1e-11);
            assert_eq!(r4.symbolic_builds, 1);
        }
    }

    #[test]
    fn vsc_frequency_droop_pure_gfm_and_mixed_synchronous_island_with_soc_and_valve_limits() {
        use crate::kron_ecs::{
            CoordMemberCase, DistributedSlackCase, DynamicNode, KronHostBuilder, LocalReactiveCtrl,
            PinVm, StaticNode, SubstructurePolicy,
        };
        use crate::prelude::ecs::elements::{
            BusID, FromBus, KV, LineParams, PFCommonData, Pair, PiBranch, TargetBus, TargetPMW,
            TargetQMVar, ToBus, VNominal,
        };
        use bevy_ecs::world::World;

        let spawn_line = |w: &mut World, from: i64, to: i64, r_pu: f64, x_pu: f64| {
            // Convert per-unit impedance on 100 MVA / 220 kV base (Z_base = 484 Ohm) into Ohm/km over 1 km.
            let z_base = 220.0_f64.powi(2) / 100.0;
            w.spawn((
                FromBus(from),
                ToBus(to),
                LineParams {
                    r_ohm_per_km: r_pu * z_base,
                    x_ohm_per_km: x_pu * z_base,
                    c_nf_per_km: 0.0,
                    g_us_per_km: 0.0,
                    length_km: 1.0,
                    parallel: 1,
                    df: 1.0,
                    max_i_ka: 10.0,
                },
                PiBranch::default(),
            ));
        };
        let v220 = || VNominal(Pair::<f64, KV>(220.0, std::marker::PhantomData));

        // 1. Pure 0-synchronous-generator GFM island: 2 GFM BESS (weights 10 & 5) + 1 load bus.
        let mut case = World::new();
        case.insert_resource(PFCommonData {
            sbase: 100.0,
            f_hz: 50.0,
            wbase: std::f64::consts::TAU * 50.0,
        });
        for id in [0_i64, 1, 2] {
            case.spawn((BusID(id), v220(), StaticNode));
        }
        case.spawn((TargetBus(2), TargetPMW(-600.0), TargetQMVar(-150.0)));
        spawn_line(&mut case, 0, 2, 0.005, 0.04);
        spawn_line(&mut case, 1, 2, 0.005, 0.06);
        case.spawn(DistributedSlackCase {
            sensor_bus: 0,
            target_va_rad: 0.0,
            enforce_limits: true,
            members: Vec::new(), // Zero synchronous generators!
        });
        let mut host =
            KronHostBuilder::<DefaultSolver>::from_v2_case(&mut case, SubstructurePolicy::DualKron)
                .unwrap()
                .add_plugin(GlobalAugmentedMatrixPlugin::<DefaultSolver>::default())
                .add_plugin(VscPlugin::default())
                .build();

        let gfm1 = host.spawn_vsc_on_bus(
            0,
            VscConverter::new(0.0, 0.05),
            VscControl {
                active: VscActiveControl::FrequencyDroop {
                    p_ref_pu: 0.0,
                    weight: 10.0,
                },
                reactive: VscReactiveControl::PccVoltage { v_set_pu: 1.02 },
            },
            Some(VscValveLimits::new(
                11.2,
                f64::INFINITY,
                VscPriority::ActiveFirst,
            )),
            Some(VscDcEnvelope::battery_soc(
                10.0, 10.0, 0.5, 0.15, 0.95, 4000.0, 100.0, 0.25, 0.938, 0.938,
            )),
        );
        let gfm2 = host.spawn_vsc_on_bus(
            1,
            VscConverter::new(0.0, 0.05),
            VscControl {
                active: VscActiveControl::FrequencyDroop {
                    p_ref_pu: 0.0,
                    weight: 5.0,
                },
                reactive: VscReactiveControl::PccVoltage { v_set_pu: 1.01 },
            },
            Some(VscValveLimits::new(
                6.0,
                f64::INFINITY,
                VscPriority::ActiveFirst,
            )),
            Some(VscDcEnvelope::battery_soc(
                5.0, 5.0, 0.5, 0.15, 0.95, 2000.0, 100.0, 0.25, 0.938, 0.938,
            )),
        );

        let opts = HostSolveOptions {
            tol: 1e-11,
            max_iter: 25,
            reset_voltages_before_solve: false,
            ..Default::default()
        };
        let r1 = host.solve(&opts);
        assert!(r1.converged, "pure GFM island failed: {:?}", r1.error);
        let st1 = *host.world().entity(gfm1).get::<VscState>().unwrap();
        let st2 = *host.world().entity(gfm2).get::<VscState>().unwrap();
        // Exact 2:1 active power sharing regardless of unequal line impedances (0.04 vs 0.06)!
        assert!(
            (st1.p_ac_inj_pu / st2.p_ac_inj_pu - 2.0).abs() < 1e-9,
            "expected 2:1 sharing, got p1={} p2={}",
            st1.p_ac_inj_pu,
            st2.p_ac_inj_pu
        );
        assert!((r1.v_orig[0].norm() - 1.02).abs() < 1e-10);
        assert!((r1.v_orig[1].norm() - 1.01).abs() < 1e-10);
        let sym1 = r1.symbolic_builds;

        // Warm SoC mutation: cap gfm1 at 2.0 pu discharge -> gfm2 automatically picks up remainder with 0 symbolic rebuilds!
        host.world_mut().entity_mut(gfm1).insert(VscDcEnvelope {
            p_dc_min_pu: -10.0,
            p_dc_max_pu: 2.0,
        });
        let r2 = host.solve(&opts);
        assert!(r2.converged, "warm SoC cap failed: {:?}", r2.error);
        let st1b = *host.world().entity(gfm1).get::<VscState>().unwrap();
        let st2b = *host.world().entity(gfm2).get::<VscState>().unwrap();
        assert!((st1b.p_dc_in_pu - 2.0).abs() < 1e-10);
        assert!(st2b.p_ac_inj_pu > 4.0);
        assert_eq!(
            r2.symbolic_builds, sym1,
            "warm VscDcEnvelope edit must not rebuild KLU"
        );

        // 2. Mixed island: synchronous DistributedSlack generator + distant GFM behind a long high-angle line.
        let mut mixed = World::new();
        mixed.insert_resource(PFCommonData {
            sbase: 100.0,
            f_hz: 50.0,
            wbase: std::f64::consts::TAU * 50.0,
        });
        mixed.spawn((
            BusID(0),
            v220(),
            DynamicNode,
            PinVm { target_vm_pu: 1.02 },
            LocalReactiveCtrl {
                base_pu: 0.0,
                min_pu: -4.0,
                max_pu: 4.0,
                enforce_limits: true,
            },
        ));
        mixed.spawn((BusID(1), v220(), StaticNode));
        mixed.spawn((TargetBus(1), TargetPMW(-400.0), TargetQMVar(-100.0)));
        spawn_line(&mut mixed, 0, 1, 0.01, 0.12);
        mixed.spawn(DistributedSlackCase {
            sensor_bus: 0,
            target_va_rad: 0.0,
            enforce_limits: true,
            members: vec![CoordMemberCase {
                bus: 0,
                weight: 3.0,
                base_pu: 0.0,
                min_pu: 0.0,
                max_pu: 5.0,
            }],
        });
        let mut mhost = KronHostBuilder::<DefaultSolver>::from_v2_case(
            &mut mixed,
            SubstructurePolicy::DualKron,
        )
        .unwrap()
        .add_plugin(GlobalAugmentedMatrixPlugin::<DefaultSolver>::default())
        .add_plugin(VscPlugin::default())
        .build();
        let mgfm = mhost.spawn_vsc_on_bus(
            1,
            VscConverter::new(0.0, 0.05),
            VscControl {
                active: VscActiveControl::FrequencyDroop {
                    p_ref_pu: 1.0,
                    weight: 6.0,
                },
                reactive: VscReactiveControl::PccVoltage { v_set_pu: 1.0 },
            },
            Some(VscValveLimits::new(
                11.2,
                f64::INFINITY,
                VscPriority::ActiveFirst,
            )),
            Some(VscDcEnvelope {
                p_dc_min_pu: -10.0,
                p_dc_max_pu: 10.0,
            }),
        );
        let rm = mhost.solve(&opts);
        assert!(rm.converged, "mixed sync+GFM island failed: {:?}", rm.error);
        let mst = *mhost.world().entity(mgfm).get::<VscState>().unwrap();
        // Sync gets 3 * rho, GFM gets 1.0 + 6 * rho, total = 4.0 + loss -> rho ≈ 1/3 -> GFM ≈ 3.0 pu!
        assert!(
            (mst.p_ac_inj_pu - 3.0).abs() < 0.05,
            "expected GFM ≈ 3.0 pu via unified frequency droop, got {}",
            mst.p_ac_inj_pu
        );
        assert!((rm.v_orig[1].norm() - 1.0).abs() < 1e-10);
    }

    #[test]
    fn lossy_gfm_vsc_island_four_regimes_and_priority_consistent_tangents() {
        use crate::kron_ecs::{
            DistributedSlackCase, HostGrid, HostSolveReport, KronHostBuilder, StaticNode,
            SubstructurePolicy,
        };
        use crate::prelude::ecs::elements::{
            BusID, FromBus, KV, LineParams, PFCommonData, Pair, PiBranch, TargetBus, TargetPMW,
            TargetQMVar, ToBus, VNominal,
        };
        use bevy_ecs::world::World;

        let v220 = || VNominal(Pair::<f64, KV>(220.0, std::marker::PhantomData));
        let mut case = World::new();
        case.insert_resource(PFCommonData {
            sbase: 100.0,
            f_hz: 50.0,
            wbase: std::f64::consts::TAU * 50.0,
        });
        for id in [0_i64, 1, 2] {
            case.spawn((BusID(id), v220(), StaticNode));
        }
        case.spawn((TargetBus(2), TargetPMW(-180.0), TargetQMVar(-60.0)));
        for (from, to, len_km) in [(0, 2, 25.0), (1, 2, 35.0)] {
            case.spawn((
                FromBus(from),
                ToBus(to),
                LineParams {
                    r_ohm_per_km: 0.04,
                    x_ohm_per_km: 0.30,
                    c_nf_per_km: 12.0,
                    g_us_per_km: 0.0,
                    length_km: len_km,
                    parallel: 1,
                    df: 1.0,
                    max_i_ka: 10.0,
                },
                PiBranch::default(),
            ));
        }
        case.spawn(DistributedSlackCase {
            sensor_bus: 0,
            target_va_rad: 0.0,
            enforce_limits: true,
            members: Vec::new(),
        });

        let mut host =
            KronHostBuilder::<DefaultSolver>::from_v2_case(&mut case, SubstructurePolicy::DualKron)
                .unwrap()
                .add_plugin(GlobalAugmentedMatrixPlugin::<DefaultSolver>::default())
                .add_plugin(VscPlugin::default())
                .build();

        let conv = || {
            let mut c = VscConverter::new(0.005, 0.06);
            c.b_filter_pu = 0.05;
            c.r_loss_pu = 0.005;
            c.p_loss_0_pu = 0.005;
            c
        };
        let gfm1 = host.spawn_vsc_on_bus(
            0,
            conv(),
            VscControl {
                active: VscActiveControl::FrequencyDroop {
                    p_ref_pu: 0.0,
                    weight: 2.0,
                },
                reactive: VscReactiveControl::PccVoltage { v_set_pu: 1.02 },
            },
            Some(VscValveLimits::new(3.0, 1.25, VscPriority::AnglePreserving)),
            Some(VscDcEnvelope {
                p_dc_min_pu: -3.0,
                p_dc_max_pu: 3.0,
            }),
        );
        let gfm2 = host.spawn_vsc_on_bus(
            1,
            conv(),
            VscControl {
                active: VscActiveControl::FrequencyDroop {
                    p_ref_pu: 0.0,
                    weight: 1.0,
                },
                reactive: VscReactiveControl::PccVoltage { v_set_pu: 1.01 },
            },
            Some(VscValveLimits::new(3.0, 1.25, VscPriority::AnglePreserving)),
            Some(VscDcEnvelope {
                p_dc_min_pu: -3.0,
                p_dc_max_pu: 3.0,
            }),
        );
        let opts = HostSolveOptions {
            tol: 1e-11,
            max_iter: 30,
            reset_voltages_before_solve: false,
            ..Default::default()
        };
        let perm2 = host.bus_perm(2).unwrap();

        let check = |label: &str, h: &KronHost<DefaultSolver>, r: &HostSolveReport| {
            assert!(r.converged, "{label} failed: {:?}", r.error);
            assert_eq!(r.symbolic_builds, 1, "{label} rebuilt symbolic structure");
            let s1 = *h.world().entity(gfm1).get::<VscState>().unwrap();
            let s2 = *h.world().entity(gfm2).get::<VscState>().unwrap();
            eprintln!(
                "{label:<26} | it={:2} sym={} | P1={:7.2} Q1={:6.2} Pdc1={:7.2} V1={:.4} | P2={:7.2} Q2={:6.2} V2={:.4} | w1={:6.4} dQ1={:+8.4}",
                r.iterations,
                r.symbolic_builds,
                s1.p_ac_inj_pu * 100.0,
                s1.q_ac_inj_pu * 100.0,
                s1.p_dc_in_pu * 100.0,
                r.v_orig[0].norm(),
                s2.p_ac_inj_pu * 100.0,
                s2.q_ac_inj_pu * 100.0,
                r.v_orig[1].norm(),
                -s1.u_rho_port[0],
                -s1.u_rho_port[1],
            );
            (s1, s2)
        };

        // 1. Nominal interior 2:1 discharge
        let r1 = host.solve(&opts);
        let (s1, s2) = check("1. Nominal 180+j60", &host, &r1);
        assert!((s1.p_ac_inj_pu / s2.p_ac_inj_pu - 2.0).abs() < 1e-9);
        assert!((r1.v_orig[0].norm() - 1.02).abs() < 1e-10);

        // 2. Discharge cap P_dc_max = 80 MW -> exact V1 = 1.02 preserved (no fake q-axis sag!)
        host.world_mut().entity_mut(gfm1).insert(VscDcEnvelope {
            p_dc_min_pu: -3.0,
            p_dc_max_pu: 0.80,
        });
        let r2 = host.solve(&opts);
        let (s1, s2) = check("2. Cap P_dc_max=80MW", &host, &r2);
        assert!((s1.p_dc_in_pu - 0.80).abs() < 1e-10);
        assert!((r2.v_orig[0].norm() - 1.02).abs() < 1e-10);
        assert!(s1.u_rho_port[0].abs() < 1e-10 && s2.p_ac_inj_pu > 1.0);

        // 3. Renewable surplus -120 MW -> interior 2:1 auto-charging
        host.world_mut().entity_mut(gfm1).insert(VscDcEnvelope {
            p_dc_min_pu: -3.0,
            p_dc_max_pu: 3.0,
        });
        host.world_mut().resource_mut::<HostGrid>().s_base_pu[perm2] = Complex64::new(1.20, 0.0);
        let r3 = host.solve(&opts);
        let (s1, s2) = check("3. Surplus -120MW", &host, &r3);
        assert!((s1.p_ac_inj_pu / s2.p_ac_inj_pu - 2.0).abs() < 1e-9);

        // 4. Lossy charge-inhibited GFM1 (P_dc_min = 0) -> warm convergence, V1 = 1.02 exact!
        host.world_mut().entity_mut(gfm1).insert(VscDcEnvelope {
            p_dc_min_pu: 0.0,
            p_dc_max_pu: 3.0,
        });
        let r4 = host.solve(&opts);
        let (s1, s2) = check("4. No-charge P_dc>=0", &host, &r4);
        assert!(s1.p_dc_in_pu.abs() < 1e-10);
        assert!(s1.p_ac_inj_pu < 0.0, "must draw loss power from AC grid");
        assert!((r4.v_orig[0].norm() - 1.02).abs() < 1e-10);
        assert!(s1.u_rho_port[0].abs() < 1e-10 && s2.p_ac_inj_pu < -1.1);

        // 5a/5b/5c. Heavy load 240+j140 hitting valve current circle I_max = 1.60 under 3 priorities
        host.world_mut().entity_mut(gfm1).insert(VscDcEnvelope {
            p_dc_min_pu: -3.0,
            p_dc_max_pu: 3.0,
        });
        host.world_mut().resource_mut::<HostGrid>().s_base_pu[perm2] = Complex64::new(-2.40, -1.40);
        for (idx, (lbl, prio)) in [
            ("5a. I_max=1.60 ActFirst", VscPriority::ActiveFirst),
            ("5b. I_max=1.60 AngPres", VscPriority::AnglePreserving),
            ("5c. I_max=1.60 ReactFirst", VscPriority::ReactiveFirst),
        ]
        .into_iter()
        .enumerate()
        {
            host.world_mut()
                .entity_mut(gfm1)
                .insert(VscValveLimits::new(1.60, 1.25, prio));
            let mut o = opts;
            o.reset_voltages_before_solve = idx == 0;
            let r = host.solve(&o);
            let (s1, _) = check(lbl, &host, &r);
            assert!(s1.limits.current_circle);
        }
    }
}
