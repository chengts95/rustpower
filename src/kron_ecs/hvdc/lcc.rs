//! Modernized GFEM + Box-MCP + Semismooth Newton LCC-HVDC formulation.
//!
//! Features:
//! - Universal differential DC terminal `(dc_p, dc_n)` (`U_e = V_p - V_n`, incidence `T_e`):
//!   monopolar, metallic-return, true bipolar (grounded/floating neutral), series UHVDC valve
//!   groups, back-to-back, and MTDC share the exact same physical operator with zero `Bipolar`
//!   special types.
//! - Unified converter DC voltage equation with bridge count `N`, commutation reactance `X_t`,
//!   winding resistance `R_t`, and thyristor forward drop `V_drop`:
//!     `R_c = N * (3/pi * X_t + s * 18/pi^2 * R_t)` (`s = +1` rectifier, `s = -1` inverter)
//!     `U_e = (3*sqrt(2)/pi) * N * E * cos(theta) - R_c * I - s * V_drop`
//! - Dual reactive-power physics sharing the exact same SSN & GFEM condensation engine:
//!     1. [`LccReactiveModel::BpaCompatible`]: midpoint power-factor approximation
//!        `Q = U_d0 * I * sqrt(1 - m^2)` (matches BPA `nrdc.f`).
//!     2. [`LccReactiveModel::OverlapIntegrated`]: exact commutation-overlap integral
//!        `Q = U_d0 * I * avg_{[m-h, m+h]} sqrt(1 - x^2)` with closed-form antiderivative and
//!        exact analytic derivatives (zero numerical quadrature, smooth Taylor limit as `h -> 0`).

use std::f64::consts::{PI, SQRT_2};

use nalgebra::{DMatrix, DVector};
use serde::{Deserialize, Serialize};

use super::dc_grid::{DcDevice, DcDeviceKind, DcGrid, DcPort};
use super::mid3;

/// Operating role of an LCC converter station (`s = +1` rectifier, `s = -1` inverter).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum LccRole {
    /// Absorbs AC active power and injects `+I` from `dc_n` into `dc_p` (`theta = alpha`).
    Rectifier,
    /// Draws `-I` from `dc_p` to `dc_n` and delivers AC active power (`theta = gamma`).
    Inverter,
}

impl LccRole {
    #[inline]
    pub const fn sign(self) -> f64 {
        match self {
            Self::Rectifier => 1.0,
            Self::Inverter => -1.0,
        }
    }
}

/// Reactive-power physical model selectable on each LCC station without changing solver architecture.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum LccReactiveModel {
    /// BPA `nrdc.f` midpoint approximation: `Q = U_d0 * I * sqrt(1 - m^2)`.
    BpaCompatible,
    /// Exact commutation-overlap integral: `Q = U_d0 * I * (1 / (2h)) * int_{m-h}^{m+h} sqrt(1 - x^2) dx`.
    #[default]
    OverlapIntegrated,
}

/// Primary electrical control mode of an LCC converter station (with unified Box-MCP limits).
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub enum LccControl {
    /// Regulate power (`U_e * I = p_mw` if `at_ac_side == false`, or AC-side `P_em = p_mw` if true),
    /// subject to Box-MCP current bounds `[i_min_ka, i_max_ka]` and firing/extinction angle ceiling.
    ConstantPower { p_mw: f64, at_ac_side: bool },
    /// Regulate DC current magnitude `I = i_ka`, clamped to `[i_min_ka, i_max_ka]` and angle ceiling.
    ConstantCurrent { i_ka: f64 },
    /// Regulate differential DC voltage `U_e = clip(u_dc_kv, U_min, U_max)` (auto-transitions to
    /// `theta_min` / CEA when voltage cannot be maintained).
    ConstantVoltage { u_dc_kv: f64 },
    /// Hold firing/extinction angle `theta = theta_deg` directly (e.g. inverter CEA `gamma = gamma_min`).
    ConstantAngle { theta_deg: f64 },
    /// Multi-terminal DC voltage droop: `U_e * I = p_ref_mw + s * k_droop_mw_per_kv * (u_set_kv - U_e)`,
    /// subject to Box-MCP current and angle limits.
    VoltageDroop {
        u_set_kv: f64,
        p_ref_mw: f64,
        k_droop_mw_per_kv: f64,
    },
}

/// Converter transformer OLTC tap control law (`E = |V_ac_pu| * e_base_kv / tap`).
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub enum LccTapControl {
    /// Fixed transformer tap ratio `tap` (no tap adjustment).
    Fixed { tap: f64 },
    /// Continuous Box-MCP OLTC regulating `cos(theta) -> cos(theta_set_deg)` within `[t_min, t_max]`.
    RegulateAngle {
        theta_set_deg: f64,
        t_min: f64,
        t_max: f64,
        step: Option<f64>,
    },
    /// Continuous Box-MCP OLTC regulating differential DC voltage `U_e -> u_set_kv` within `[t_min, t_max]`.
    RegulateVoltage {
        u_set_kv: f64,
        t_min: f64,
        t_max: f64,
        step: Option<f64>,
    },
}

impl LccTapControl {
    pub fn initial_tap(self) -> f64 {
        match self {
            Self::Fixed { tap } => tap,
            Self::RegulateAngle { t_min, t_max, .. }
            | Self::RegulateVoltage { t_min, t_max, .. } => 0.5 * (t_min + t_max).clamp(0.5, 2.0),
        }
    }

    pub fn bounds(self) -> (f64, f64) {
        match self {
            Self::Fixed { tap } => (tap, tap),
            Self::RegulateAngle { t_min, t_max, .. }
            | Self::RegulateVoltage { t_min, t_max, .. } => (t_min, t_max),
        }
    }

    pub fn discrete_step(self) -> Option<f64> {
        match self {
            Self::Fixed { .. } => None,
            Self::RegulateAngle { step, .. } | Self::RegulateVoltage { step, .. } => step,
        }
    }
}

/// Physical and control specification of one LCC-HVDC converter station (or valve group).
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct LccStation {
    pub in_service: bool,
    /// Original AC bus index in the host AC network.
    pub ac_bus: usize,
    /// Differential DC port `(dc_p, dc_n)` with local voltage `U_e = V(dc_p) - V(dc_n)`.
    pub dc_port: DcPort,
    pub role: LccRole,
    /// Number of series 6-pulse bridges `N` (e.g. `2` for 12-pulse).
    pub n_bridges: u32,
    /// Valve-side no-load line-to-line voltage base `E_base` (kV) at `|V_ac_pu| = 1, tap = 1`.
    pub e_base_kv: f64,
    /// Per-bridge commutation reactance `X_t` (Ohm).
    pub x_t_ohm: f64,
    /// Per-bridge transformer winding resistance `R_t` (Ohm).
    pub r_t_ohm: f64,
    /// Total series valve forward voltage drop `V_drop` (kV).
    pub v_drop_kv: f64,
    /// Minimum firing/extinction angle (deg, e.g. `5.0` for rectifier, `15.0`–`18.0` for inverter).
    pub theta_min_deg: f64,
    /// Maximum firing/extinction angle (deg, e.g. `85.0`).
    pub theta_max_deg: f64,
    /// Minimum DC current magnitude `I_min` (kA, `>= 0`).
    pub i_min_ka: f64,
    /// Maximum DC current magnitude `I_max` (kA).
    pub i_max_ka: f64,
    pub control: LccControl,
    pub tap: LccTapControl,
    pub reactive_model: LccReactiveModel,
}

impl LccStation {
    /// Construct a standard grounded monopolar LCC station (`dc_n = None`).
    pub const fn new(
        ac_bus: usize,
        dc_bus: usize,
        role: LccRole,
        n_bridges: u32,
        e_base_kv: f64,
        x_t_ohm: f64,
        control: LccControl,
        tap: LccTapControl,
    ) -> Self {
        Self::with_port(
            ac_bus,
            DcPort::monopolar(dc_bus),
            role,
            n_bridges,
            e_base_kv,
            x_t_ohm,
            control,
            tap,
        )
    }

    /// Construct an LCC station attached to an arbitrary differential [`DcPort`] `(dc_p, dc_n)`.
    ///
    /// Handles monopolar, bipolar positive/negative poles, metallic return, and series UHVDC
    /// valve groups identically via `U_e = V(dc_p) - V(dc_n)`.
    #[allow(clippy::too_many_arguments)]
    pub const fn with_port(
        ac_bus: usize,
        dc_port: DcPort,
        role: LccRole,
        n_bridges: u32,
        e_base_kv: f64,
        x_t_ohm: f64,
        control: LccControl,
        tap: LccTapControl,
    ) -> Self {
        let theta_min = match role {
            LccRole::Rectifier => 5.0,
            LccRole::Inverter => 17.0,
        };
        Self {
            in_service: true,
            ac_bus,
            dc_port,
            role,
            n_bridges,
            e_base_kv,
            x_t_ohm,
            r_t_ohm: 0.0,
            v_drop_kv: 0.0,
            theta_min_deg: theta_min,
            theta_max_deg: 85.0,
            i_min_ka: 0.0,
            i_max_ka: f64::INFINITY,
            control,
            tap,
            reactive_model: LccReactiveModel::OverlapIntegrated,
        }
    }

    #[inline]
    pub fn c0(&self) -> f64 {
        (3.0 * SQRT_2 / PI) * (self.n_bridges as f64)
    }

    /// Commutation inductive drop resistance `N * (3/pi) * X_t` (Ohm).
    #[inline]
    pub fn r_comm_x(&self) -> f64 {
        (3.0 / PI) * (self.n_bridges as f64) * self.x_t_ohm
    }

    /// Winding conduction equivalent resistance `N * (18/pi^2) * R_t` (Ohm).
    #[inline]
    pub fn r_wind_eq(&self) -> f64 {
        (18.0 / (PI * PI)) * (self.n_bridges as f64) * self.r_t_ohm
    }

    /// BPA equivalent commutation resistance `R_c = N * (3/pi * X_t + s * 18/pi^2 * R_t)` (Ohm).
    #[inline]
    pub fn r_c_ohm(&self) -> f64 {
        self.r_comm_x() + self.role.sign() * self.r_wind_eq()
    }
}

/// Exact antiderivative `F(x) = 0.5 * (x * sqrt(1 - x^2) + asin(x))` of `f(x) = sqrt(1 - x^2)`.
#[inline]
fn semi_circle_antideriv(x: f64) -> f64 {
    let xc = x.clamp(-1.0, 1.0);
    0.5 * (xc * (1.0 - xc * xc).max(0.0).sqrt() + xc.asin())
}

/// Evaluate reactive factor `Phi(m, h)` and exact partial derivatives `(Phi, dPhi/dm, dPhi/dh)`.
pub fn eval_reactive_factor(model: LccReactiveModel, m: f64, h: f64) -> (f64, f64, f64) {
    const EPS_EDGE: f64 = 1e-9;
    let mc = m.clamp(-1.0 + EPS_EDGE, 1.0 - EPS_EDGE);
    match model {
        LccReactiveModel::BpaCompatible => {
            let s1 = (1.0 - mc * mc).max(EPS_EDGE).sqrt();
            (s1, -mc / s1, 0.0)
        }
        LccReactiveModel::OverlapIntegrated => {
            let hc = h.max(0.0);
            if hc <= 1e-5 {
                let s2 = (1.0 - mc * mc).max(EPS_EDGE);
                let s1 = s2.sqrt();
                let s3 = s1 * s2;
                let s5 = s3 * s2;
                let phi = s1 - (hc * hc) / (6.0 * s3);
                let phi_m = -mc / s1 - (mc * hc * hc) / (2.0 * s5);
                let phi_h = -hc / (3.0 * s3);
                (phi, phi_m, phi_h)
            } else {
                let a = (mc + hc).clamp(-1.0 + EPS_EDGE, 1.0 - EPS_EDGE);
                let b = (mc - hc).clamp(-1.0 + EPS_EDGE, 1.0 - EPS_EDGE);
                let span = (a - b).max(1e-12);
                let fa = (1.0 - a * a).max(0.0).sqrt();
                let fb = (1.0 - b * b).max(0.0).sqrt();
                let phi = (semi_circle_antideriv(a) - semi_circle_antideriv(b)) / span;
                let phi_m = (fa - fb) / span;
                let phi_h = (fa + fb - 2.0 * phi) / span;
                (phi, phi_m, phi_h)
            }
        }
    }
}

/// Evaluate exact converter AC active/reactive power `(P_em_mw, Q_ac_mvar)` and partial derivatives
/// wrt `(U_e_kv, I_ka, E_kv)`.
pub struct LccPowerEval {
    pub p_em_mw: f64,
    pub q_ac_mvar: f64,
    pub dp_du: f64,
    pub dp_di: f64,
    pub dp_de: f64,
    pub dq_du: f64,
    pub dq_di: f64,
    pub dq_de: f64,
    pub m: f64,
    pub h: f64,
    pub u_d0_kv: f64,
    pub cos_theta: f64,
}

pub fn eval_station_power(st: &LccStation, u_d_kv: f64, i_ka: f64, e_kv: f64) -> LccPowerEval {
    let s = st.role.sign();
    let c0 = st.c0();
    let rx = st.r_comm_x();
    let rw = st.r_wind_eq();
    let e_safe = e_kv.max(1e-6);
    let u_d0 = c0 * e_safe;

    let u_em = u_d_kv + s * (rw * i_ka + st.v_drop_kv);
    let p_em = u_em * i_ka;
    let dp_du = i_ka;
    let dp_di = u_d_kv + s * (2.0 * rw * i_ka + st.v_drop_kv);
    let dp_de = 0.0;

    let m = u_em / u_d0;
    let h = (rx * i_ka) / u_d0;
    let cos_theta = m + h;

    let (phi, phi_m, phi_h) = eval_reactive_factor(st.reactive_model, m, h);
    let q_ac = u_d0 * i_ka * phi;
    let dq_du = i_ka * phi_m;
    let dq_di = u_d0 * phi + i_ka * (s * rw * phi_m + rx * phi_h);
    let dq_de = c0 * i_ka * (phi - m * phi_m - h * phi_h);

    LccPowerEval {
        p_em_mw: p_em,
        q_ac_mvar: q_ac,
        dp_du,
        dp_di,
        dp_de,
        dq_du,
        dq_di,
        dq_de,
        m,
        h,
        u_d0_kv: u_d0,
        cos_theta,
    }
}

/// Active limit flags diagnosed on a converged LCC station.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LccLimitFlags {
    pub current_min: bool,
    pub current_max: bool,
    pub angle_min: bool,
    pub angle_max: bool,
    pub tap_min: bool,
    pub tap_max: bool,
}

/// Solved steady-state diagnostics for one LCC converter station (or valve group).
#[derive(Clone, Copy, Debug)]
pub struct LccStationSolution {
    pub ac_bus: usize,
    pub dc_port: DcPort,
    pub role: LccRole,
    /// Differential converter DC voltage `U_e = V(dc_p) - V(dc_n)` (kV).
    pub u_d_kv: f64,
    pub i_d_ka: f64,
    pub tap: f64,
    pub e_valve_kv: f64,
    pub u_d0_kv: f64,
    /// Firing angle `alpha` (rectifier) or extinction angle `gamma` (inverter) in degrees.
    pub theta_deg: f64,
    /// Commutation overlap angle `mu` in degrees.
    pub mu_deg: f64,
    /// Differential DC terminal power magnitude `U_e * I` (MW).
    pub p_dc_mw: f64,
    /// AC-side active power leaving the AC bus (`+` rectifier load, `-` inverter injection) (MW).
    pub p_ac_leaving_mw: f64,
    /// AC-side reactive power leaving the AC bus (`+` inductive absorption on both ends) (Mvar).
    pub q_ac_leaving_mvar: f64,
    /// Converter conduction + valve loss `N*(18/pi^2)*R_t*I^2 + V_drop*I` (MW).
    pub p_loss_mw: f64,
    pub limits: LccLimitFlags,
}

/// Complete decoupled HVDC network (`DcGrid` + `M` LCC converter stations/valve groups).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct HvdcNetwork {
    pub dc_grid: DcGrid,
    pub lcc_stations: Vec<LccStation>,
}

/// Converged solution + consistent AC port sensitivities for an [`HvdcNetwork`].
#[derive(Clone, Debug)]
pub struct HvdcSolution {
    pub converged: bool,
    pub iterations: usize,
    pub max_residual: f64,
    /// Signed DC bus potentials `V_m` (kV).
    pub dc_bus_v_kv: Vec<f64>,
    pub dc_line_i_ka: Vec<f64>,
    pub dc_line_loss_mw: f64,
    pub stations: Vec<LccStationSolution>,
    /// Consistent AC port active sensitivity `d(P_ac_leaving_mw[c]) / d(|V_ac_pu[j]|)` (`M x M`).
    pub dp_ac_dvm: DMatrix<f64>,
    /// Consistent AC port reactive sensitivity `d(Q_ac_leaving_mvar[c]) / d(|V_ac_pu[j]|)` (`M x M`).
    pub dq_ac_dvm: DMatrix<f64>,
}

/// Warm-start state vector for an [`HvdcNetwork`] across outer AC Newton iterations.
#[derive(Clone, Debug, Default)]
pub struct HvdcWarmState {
    pub z: Vec<f64>,
    pub initialized: bool,
}

impl HvdcNetwork {
    pub fn new(dc_grid: DcGrid) -> Self {
        Self {
            dc_grid,
            lcc_stations: Vec::new(),
        }
    }

    pub fn add_lcc_station(&mut self, station: LccStation) -> usize {
        let idx = self.lcc_stations.len();
        self.lcc_stations.push(station);
        idx
    }

    /// Solve the coupled DC grid (`G_dc * V - T * I = 0`) + LCC stations for given AC voltage
    /// magnitudes `vm_ac_pu`, returning exact AC port injections and consistent sensitivities.
    pub fn solve_local(
        &self,
        vm_ac_pu: &[f64],
        warm: Option<&mut HvdcWarmState>,
        tol: f64,
        max_iter: usize,
    ) -> Result<HvdcSolution, String> {
        let n_dc = self.dc_grid.buses.len();
        let m_st = self.lcc_stations.len();
        if n_dc == 0 {
            return Err("HvdcNetwork has zero DC buses".into());
        }
        if vm_ac_pu.len() != m_st {
            return Err(format!(
                "vm_ac_pu length {} does not match lcc_stations length {m_st}",
                vm_ac_pu.len()
            ));
        }
        let g_dc = self.dc_grid.build_conductance_matrix()?;

        let active_devs: Vec<(usize, &DcDevice)> = self
            .dc_grid
            .devices
            .iter()
            .enumerate()
            .filter(|(_, d)| d.in_service)
            .collect();
        let n_dev = active_devs.len();

        // Detect de-energized / disconnected DC bus islands (e.g. a blocked HVDC pole whose
        // pole line is still in the graph with zero active converters or ground paths) and
        // ground them cleanly to V = 0 (mirroring AC blackout island handling).
        let mut bus_has_active_port = vec![false; n_dc];
        let mut bus_is_grounded = vec![false; n_dc];
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n_dc];
        for (i, b) in self.dc_grid.buses.iter().enumerate() {
            if b.in_service && b.g_shunt_s > 0.0 {
                bus_is_grounded[i] = true;
            }
        }
        for line in &self.dc_grid.lines {
            if line.in_service && line.from_bus < n_dc && line.to_bus < n_dc {
                adj[line.from_bus].push(line.to_bus);
                adj[line.to_bus].push(line.from_bus);
            }
        }
        for (_, dev) in &active_devs {
            if dev.port.dc_p < n_dc {
                bus_has_active_port[dev.port.dc_p] = true;
                if let Some(nb) = dev.port.dc_n {
                    if nb < n_dc {
                        bus_has_active_port[nb] = true;
                        adj[dev.port.dc_p].push(nb);
                        adj[nb].push(dev.port.dc_p);
                    }
                } else {
                    bus_is_grounded[dev.port.dc_p] = true;
                }
            }
        }
        for st in &self.lcc_stations {
            if !st.in_service {
                continue;
            }
            if st.dc_port.dc_p < n_dc {
                bus_has_active_port[st.dc_port.dc_p] = true;
                if let Some(nb) = st.dc_port.dc_n {
                    if nb < n_dc {
                        bus_has_active_port[nb] = true;
                        adj[st.dc_port.dc_p].push(nb);
                        adj[nb].push(st.dc_port.dc_p);
                    }
                } else {
                    bus_is_grounded[st.dc_port.dc_p] = true;
                }
            }
        }
        let mut dead_bus = vec![false; n_dc];
        let mut visited = vec![false; n_dc];
        for start in 0..n_dc {
            if visited[start] {
                continue;
            }
            let mut comp = Vec::new();
            let mut stack = vec![start];
            visited[start] = true;
            let mut has_port = false;
            let mut has_ground = false;
            while let Some(u) = stack.pop() {
                comp.push(u);
                has_port |= bus_has_active_port[u];
                has_ground |= bus_is_grounded[u];
                for &v in &adj[u] {
                    if !visited[v] {
                        visited[v] = true;
                        stack.push(v);
                    }
                }
            }
            if !has_port && !has_ground {
                for u in comp {
                    dead_bus[u] = true;
                }
            } else if has_port && !has_ground {
                return Err(format!(
                    "Floating energized DC island (buses {:?}) lacks a ground reference",
                    comp
                ));
            }
        }

        let dim = n_dc + n_dev + 2 * m_st;
        let dev_off = n_dc;
        let st_off = n_dc + n_dev;

        let mut z = if let Some(w) = warm.as_ref()
            && w.initialized
            && w.z.len() == dim
        {
            DVector::from_column_slice(&w.z)
        } else {
            let mut z0 = DVector::<f64>::zeros(dim);
            // Preserve signed DC bus potentials (+500 kV pos, 0 kV neutral, -500 kV neg, +400/+800 kV)
            for (i, b) in self.dc_grid.buses.iter().enumerate() {
                z0[i] = if dead_bus[i] { 0.0 } else { b.v_init_kv };
            }
            for (k, (_, dev)) in active_devs.iter().enumerate() {
                dev.port.validate(n_dc, &format!("DcDevice {k}"))?;
            }
            let mut i_guess_ka = 0.0_f64;
            for (c, st) in self.lcc_stations.iter().enumerate() {
                if !st.in_service {
                    continue;
                }
                st.dc_port.validate(n_dc, &format!("LccStation {c}"))?;
                let u_nom = st.dc_port.nominal_voltage(&self.dc_grid.buses);
                match st.control {
                    LccControl::ConstantPower { p_mw, .. } => {
                        i_guess_ka = i_guess_ka.max(p_mw / u_nom);
                    }
                    LccControl::ConstantCurrent { i_ka } => {
                        i_guess_ka = i_guess_ka.max(i_ka);
                    }
                    LccControl::VoltageDroop { p_ref_mw, .. } => {
                        i_guess_ka = i_guess_ka.max(p_ref_mw / u_nom);
                    }
                    _ => {}
                }
            }
            if i_guess_ka <= 1e-6 {
                i_guess_ka = 1.0;
            }
            for (c, st) in self.lcc_stations.iter().enumerate() {
                let u_nom = st.dc_port.nominal_voltage(&self.dc_grid.buses);
                let i0 = if !st.in_service {
                    0.0
                } else {
                    match st.control {
                        LccControl::ConstantPower { p_mw, .. } => {
                            (p_mw / u_nom).clamp(st.i_min_ka, st.i_max_ka)
                        }
                        LccControl::ConstantCurrent { i_ka } => {
                            i_ka.clamp(st.i_min_ka, st.i_max_ka)
                        }
                        _ => i_guess_ka.clamp(st.i_min_ka, st.i_max_ka),
                    }
                };
                z0[st_off + 2 * c] = i0;
                z0[st_off + 2 * c + 1] = st.tap.initial_tap();
                if let LccControl::ConstantVoltage { u_dc_kv } = st.control
                    && st.dc_port.dc_n.is_none()
                {
                    z0[st.dc_port.dc_p] = u_dc_kv;
                }
            }
            z0
        };

        let mut f = DVector::<f64>::zeros(dim);
        let mut a = DMatrix::<f64>::zeros(dim, dim);
        let mut df_dvm = DMatrix::<f64>::zeros(dim, m_st);
        let mut flags = vec![LccLimitFlags::default(); m_st];
        let mut max_res = f64::INFINITY;
        let mut iters = 0usize;
        let mut last_lu = None;

        for it in 0..max_iter {
            f.fill(0.0);
            a.fill(0.0);
            df_dvm.fill(0.0);

            // 1) DC bus KCL: (G_dc * V)_i - (T * I)_i - P_sched / V_i = 0 (dead islands pinned to 0)
            for i in 0..n_dc {
                if dead_bus[i] {
                    f[i] = z[i];
                    a[(i, i)] = 1.0;
                    continue;
                }
                let mut sum_gu = 0.0;
                for j in 0..n_dc {
                    let gij = g_dc[(i, j)];
                    if gij != 0.0 {
                        sum_gu += gij * z[j];
                        a[(i, j)] += gij;
                    }
                }
                let p_sched = self.dc_grid.buses[i].p_sched_mw;
                if p_sched != 0.0 {
                    let u_safe = if z[i].abs() < 1e-3 { 1e-3 } else { z[i] };
                    sum_gu -= p_sched / u_safe;
                    a[(i, i)] += p_sched / (u_safe * u_safe);
                }
                f[i] = sum_gu;
            }

            // 2) Standalone DcPort devices via differential port U_e = V(dc_p) - V(dc_n)
            for (k, (_, dev)) in active_devs.iter().enumerate() {
                let p = dev.port.dc_p;
                let n_opt = dev.port.dc_n;
                let u = dev.port.voltage(&z.as_slice()[..n_dc]);
                let i_dev = z[dev_off + k];
                let u_nom = dev.port.nominal_voltage(&self.dc_grid.buses);
                f[p] -= i_dev;
                a[(p, dev_off + k)] -= 1.0;
                if let Some(nb) = n_opt {
                    f[nb] += i_dev;
                    a[(nb, dev_off + k)] += 1.0;
                }

                let row = dev_off + k;
                let stamp_du = |a: &mut DMatrix<f64>, val: f64| {
                    a[(row, p)] += val;
                    if let Some(nb) = n_opt {
                        a[(row, nb)] -= val;
                    }
                };
                match dev.kind {
                    DcDeviceKind::VoltageSlack {
                        v_set_kv,
                        i_min_ka,
                        i_max_ka,
                    } => {
                        let gamma = g_dc[(p, p)]
                            .abs()
                            .max(n_opt.map_or(0.0, |nb| g_dc[(nb, nb)].abs()))
                            .max(1.0);
                        let (val, br) =
                            mid3(i_dev - i_max_ka, gamma * (u - v_set_kv), i_dev - i_min_ka);
                        f[row] = val;
                        match br {
                            1 => stamp_du(&mut a, gamma),
                            _ => a[(row, dev_off + k)] = 1.0,
                        }
                    }
                    DcDeviceKind::ConstantCurrent { i_inj_ka } => {
                        f[row] = i_dev - i_inj_ka;
                        a[(row, dev_off + k)] = 1.0;
                    }
                    DcDeviceKind::ConstantPower {
                        p_inj_mw,
                        i_min_ka,
                        i_max_ka,
                    } => {
                        let rho = 1.0 / u_nom;
                        let (val, br) = mid3(
                            i_dev - i_max_ka,
                            rho * (u * i_dev - p_inj_mw),
                            i_dev - i_min_ka,
                        );
                        f[row] = val;
                        match br {
                            1 => {
                                stamp_du(&mut a, rho * i_dev);
                                a[(row, dev_off + k)] = rho * u;
                            }
                            _ => a[(row, dev_off + k)] = 1.0,
                        }
                    }
                    DcDeviceKind::VoltageDroop {
                        v_set_kv,
                        p_ref_mw,
                        k_droop_mw_per_kv,
                        i_min_ka,
                        i_max_ka,
                    } => {
                        let rho = 1.0 / u_nom;
                        let p_cmd = p_ref_mw + k_droop_mw_per_kv * (v_set_kv - u);
                        let (val, br) = mid3(
                            i_dev - i_max_ka,
                            rho * (u * i_dev - p_cmd),
                            i_dev - i_min_ka,
                        );
                        f[row] = val;
                        match br {
                            1 => {
                                stamp_du(&mut a, rho * (i_dev + k_droop_mw_per_kv));
                                a[(row, dev_off + k)] = rho * u;
                            }
                            _ => a[(row, dev_off + k)] = 1.0,
                        }
                    }
                }
            }

            // 3) LCC converter stations: differential port incidence T_e + Box-MCP control + OLTC tap
            for (c, st) in self.lcc_stations.iter().enumerate() {
                let row_ctrl = st_off + 2 * c;
                let row_tap = st_off + 2 * c + 1;
                let col_i = row_ctrl;
                let col_t = row_tap;
                flags[c] = LccLimitFlags::default();

                if !st.in_service {
                    f[row_ctrl] = z[col_i];
                    a[(row_ctrl, col_i)] = 1.0;
                    f[row_tap] = z[col_t] - st.tap.initial_tap();
                    a[(row_tap, col_t)] = 1.0;
                    continue;
                }

                st.dc_port.validate(n_dc, &format!("LccStation {c}"))?;
                let p_bus = st.dc_port.dc_p;
                let n_opt = st.dc_port.dc_n;
                let s = st.role.sign();
                let u_d = st.dc_port.voltage(&z.as_slice()[..n_dc]);
                let i_d = z[col_i];
                let tap = z[col_t].max(1e-4);
                let vm = vm_ac_pu[c].max(1e-4);

                // Incidence T_e: +s*I into dc_p, -s*I into dc_n (automatic neutral KCL!)
                f[p_bus] -= s * i_d;
                a[(p_bus, col_i)] -= s;
                if let Some(nb) = n_opt {
                    f[nb] += s * i_d;
                    a[(nb, col_i)] += s;
                }

                let stamp_du = |a: &mut DMatrix<f64>, row: usize, val: f64| {
                    a[(row, p_bus)] += val;
                    if let Some(nb) = n_opt {
                        a[(row, nb)] -= val;
                    }
                };

                let c0 = st.c0();
                let e_kv = vm * st.e_base_kv / tap;
                let u_d0 = c0 * e_kv;
                let du_d0_dt = -u_d0 / tap;
                let du_d0_dvm = u_d0 / vm;
                let r_c = st.r_c_ohm();
                let rw = st.r_wind_eq();
                let cos_min = st.theta_min_deg.to_radians().cos();
                let cos_max = st.theta_max_deg.to_radians().cos();

                let u_upper = u_d0 * cos_min - r_c * i_d - s * st.v_drop_kv;
                let u_lower = u_d0 * cos_max - r_c * i_d - s * st.v_drop_kv;
                let u_scale = st.dc_port.nominal_voltage(&self.dc_grid.buses);
                let inv_u_scale = 1.0 / u_scale;

                // --- 3a. Primary Control & Box-MCP Limit Equation ---
                match st.control {
                    LccControl::ConstantPower { p_mw, at_ac_side } => {
                        let (p_actual, dp_du, dp_di) = if at_ac_side {
                            (
                                u_d * i_d + s * (rw * i_d * i_d + st.v_drop_kv * i_d),
                                i_d,
                                u_d + s * (2.0 * rw * i_d + st.v_drop_kv),
                            )
                        } else {
                            (u_d * i_d, i_d, u_d)
                        };
                        let rho = inv_u_scale;
                        let r_p = rho * (p_actual - p_mw);

                        let (i_hi_expr, ang_hi_active) = if r_c > 1e-9 {
                            let i_ang_max = (u_d0 * cos_min - u_d - s * st.v_drop_kv) / r_c;
                            if i_ang_max < st.i_max_ka {
                                (i_ang_max, true)
                            } else {
                                (st.i_max_ka, false)
                            }
                        } else {
                            (st.i_max_ka, false)
                        };

                        let (val, br) = mid3(i_d - i_hi_expr, r_p, i_d - st.i_min_ka);
                        f[row_ctrl] = val;
                        match br {
                            0 => {
                                a[(row_ctrl, col_i)] = 1.0;
                                if ang_hi_active {
                                    flags[c].angle_min = true;
                                    stamp_du(&mut a, row_ctrl, 1.0 / r_c);
                                    a[(row_ctrl, col_t)] = -(du_d0_dt * cos_min) / r_c;
                                    df_dvm[(row_ctrl, c)] = -(du_d0_dvm * cos_min) / r_c;
                                } else {
                                    flags[c].current_max = true;
                                }
                            }
                            1 => {
                                stamp_du(&mut a, row_ctrl, rho * dp_du);
                                a[(row_ctrl, col_i)] = rho * dp_di;
                            }
                            _ => {
                                flags[c].current_min = true;
                                a[(row_ctrl, col_i)] = 1.0;
                            }
                        }
                    }
                    LccControl::ConstantCurrent { i_ka } => {
                        let (i_hi_expr, ang_hi_active) = if r_c > 1e-9 {
                            let i_ang_max = (u_d0 * cos_min - u_d - s * st.v_drop_kv) / r_c;
                            if i_ang_max < st.i_max_ka {
                                (i_ang_max, true)
                            } else {
                                (st.i_max_ka, false)
                            }
                        } else {
                            (st.i_max_ka, false)
                        };
                        let (val, br) = mid3(i_d - i_hi_expr, i_d - i_ka, i_d - st.i_min_ka);
                        f[row_ctrl] = val;
                        match br {
                            0 => {
                                a[(row_ctrl, col_i)] = 1.0;
                                if ang_hi_active {
                                    flags[c].angle_min = true;
                                    stamp_du(&mut a, row_ctrl, 1.0 / r_c);
                                    a[(row_ctrl, col_t)] = -(du_d0_dt * cos_min) / r_c;
                                    df_dvm[(row_ctrl, c)] = -(du_d0_dvm * cos_min) / r_c;
                                } else {
                                    flags[c].current_max = true;
                                }
                            }
                            1 => {
                                a[(row_ctrl, col_i)] = 1.0;
                            }
                            _ => {
                                flags[c].current_min = true;
                                a[(row_ctrl, col_i)] = 1.0;
                            }
                        }
                    }
                    LccControl::ConstantVoltage { u_dc_kv } => {
                        let (val_u, br_u) = mid3(
                            (u_d - u_upper) * inv_u_scale,
                            (u_d - u_dc_kv) * inv_u_scale,
                            (u_d - u_lower) * inv_u_scale,
                        );
                        f[row_ctrl] = val_u;
                        stamp_du(&mut a, row_ctrl, inv_u_scale);
                        match br_u {
                            0 => {
                                flags[c].angle_min = true;
                                a[(row_ctrl, col_i)] = r_c * inv_u_scale;
                                a[(row_ctrl, col_t)] = -(du_d0_dt * cos_min) * inv_u_scale;
                                df_dvm[(row_ctrl, c)] = -(du_d0_dvm * cos_min) * inv_u_scale;
                            }
                            2 => {
                                flags[c].angle_max = true;
                                a[(row_ctrl, col_i)] = r_c * inv_u_scale;
                                a[(row_ctrl, col_t)] = -(du_d0_dt * cos_max) * inv_u_scale;
                                df_dvm[(row_ctrl, c)] = -(du_d0_dvm * cos_max) * inv_u_scale;
                            }
                            _ => {}
                        }
                    }
                    LccControl::ConstantAngle { theta_deg } => {
                        let cos_set = theta_deg.to_radians().cos();
                        let u_ang = u_d0 * cos_set - r_c * i_d - s * st.v_drop_kv;
                        f[row_ctrl] = (u_d - u_ang) * inv_u_scale;
                        stamp_du(&mut a, row_ctrl, inv_u_scale);
                        a[(row_ctrl, col_i)] = r_c * inv_u_scale;
                        a[(row_ctrl, col_t)] = -(du_d0_dt * cos_set) * inv_u_scale;
                        df_dvm[(row_ctrl, c)] = -(du_d0_dvm * cos_set) * inv_u_scale;
                    }
                    LccControl::VoltageDroop {
                        u_set_kv,
                        p_ref_mw,
                        k_droop_mw_per_kv,
                    } => {
                        let p_cmd = p_ref_mw + s * k_droop_mw_per_kv * (u_set_kv - u_d);
                        let rho = inv_u_scale;
                        let r_p = rho * (u_d * i_d - p_cmd);
                        let (i_hi_expr, ang_hi_active) = if r_c > 1e-9 {
                            let i_ang_max = (u_d0 * cos_min - u_d - s * st.v_drop_kv) / r_c;
                            if i_ang_max < st.i_max_ka {
                                (i_ang_max, true)
                            } else {
                                (st.i_max_ka, false)
                            }
                        } else {
                            (st.i_max_ka, false)
                        };
                        let (val, br) = mid3(i_d - i_hi_expr, r_p, i_d - st.i_min_ka);
                        f[row_ctrl] = val;
                        match br {
                            0 => {
                                a[(row_ctrl, col_i)] = 1.0;
                                if ang_hi_active {
                                    flags[c].angle_min = true;
                                    stamp_du(&mut a, row_ctrl, 1.0 / r_c);
                                    a[(row_ctrl, col_t)] = -(du_d0_dt * cos_min) / r_c;
                                    df_dvm[(row_ctrl, c)] = -(du_d0_dvm * cos_min) / r_c;
                                } else {
                                    flags[c].current_max = true;
                                }
                            }
                            1 => {
                                stamp_du(&mut a, row_ctrl, rho * (i_d + s * k_droop_mw_per_kv));
                                a[(row_ctrl, col_i)] = rho * u_d;
                            }
                            _ => {
                                flags[c].current_min = true;
                                a[(row_ctrl, col_i)] = 1.0;
                            }
                        }
                    }
                }

                // --- 3b. OLTC Tap Box-MCP Equation ---
                match st.tap {
                    LccTapControl::Fixed { tap: t_fix } => {
                        f[row_tap] = z[col_t] - t_fix;
                        a[(row_tap, col_t)] = 1.0;
                    }
                    LccTapControl::RegulateAngle {
                        theta_set_deg,
                        t_min,
                        t_max,
                        ..
                    } => {
                        let (u_ref, du_ref_du, i_ref, di_ref_di, di_ref_du) = match st.control {
                            LccControl::ConstantVoltage { u_dc_kv } => {
                                (u_dc_kv, 0.0, i_d, 1.0, 0.0)
                            }
                            LccControl::ConstantPower { p_mw, .. } if flags[c].angle_min => {
                                let u_safe = u_d.max(1.0);
                                let i_des = (p_mw / u_safe).clamp(st.i_min_ka, st.i_max_ka);
                                (u_d, 1.0, i_des, 0.0, -i_des / u_safe)
                            }
                            LccControl::ConstantCurrent { i_ka } if flags[c].angle_min => {
                                (u_d, 1.0, i_ka.clamp(st.i_min_ka, st.i_max_ka), 0.0, 0.0)
                            }
                            _ => (u_d, 1.0, i_d, 1.0, 0.0),
                        };
                        let num = u_ref + r_c * i_ref + s * st.v_drop_kv;
                        let cos_cur = num / u_d0;
                        let cos_target = theta_set_deg.to_radians().cos();
                        let gamma_t = 2.0;
                        let (val, br) = mid3(
                            z[col_t] - t_max,
                            gamma_t * (cos_cur - cos_target),
                            z[col_t] - t_min,
                        );
                        f[row_tap] = val;
                        match br {
                            0 => {
                                flags[c].tap_max = true;
                                a[(row_tap, col_t)] = 1.0;
                            }
                            2 => {
                                flags[c].tap_min = true;
                                a[(row_tap, col_t)] = 1.0;
                            }
                            _ => {
                                stamp_du(
                                    &mut a,
                                    row_tap,
                                    gamma_t * (du_ref_du + r_c * di_ref_du) / u_d0,
                                );
                                a[(row_tap, col_i)] = gamma_t * (r_c * di_ref_di) / u_d0;
                                a[(row_tap, col_t)] = gamma_t * (cos_cur / tap);
                                df_dvm[(row_tap, c)] = -gamma_t * (cos_cur / vm);
                            }
                        }
                    }
                    LccTapControl::RegulateVoltage {
                        u_set_kv,
                        t_min,
                        t_max,
                        ..
                    } => {
                        let gamma_t = 2.0 * inv_u_scale;
                        let (val, br) = mid3(
                            z[col_t] - t_max,
                            gamma_t * (u_set_kv - u_d),
                            z[col_t] - t_min,
                        );
                        f[row_tap] = val;
                        match br {
                            0 => {
                                flags[c].tap_max = true;
                                a[(row_tap, col_t)] = 1.0;
                            }
                            2 => {
                                flags[c].tap_min = true;
                                a[(row_tap, col_t)] = 1.0;
                            }
                            _ => {
                                stamp_du(&mut a, row_tap, -gamma_t);
                            }
                        }
                    }
                }
            }

            max_res = f.amax();
            iters = it;
            let lu = a.clone().lu();
            if max_res <= tol {
                last_lu = Some(lu);
                break;
            }
            let dz = lu
                .solve(&(-&f))
                .ok_or_else(|| format!("HvdcNetwork local SSN Jacobian singular at iter {it}"))?;

            // Positivity guard on DIFFERENTIAL port voltages U_e = V_p - V_n and tap ratios
            // (never clamps signed nodal potentials like negative poles or neutral buses!).
            let mut alpha = 1.0_f64;
            for (c, st) in self.lcc_stations.iter().enumerate() {
                if !st.in_service {
                    continue;
                }
                let u_e = st.dc_port.voltage(&z.as_slice()[..n_dc]);
                let du_e = st.dc_port.voltage(&dz.as_slice()[..n_dc]);
                let floor = 0.05 * st.dc_port.nominal_voltage(&self.dc_grid.buses);
                if u_e > floor && u_e + alpha * du_e < floor && du_e < 0.0 {
                    alpha = alpha.min(0.5 * (u_e - floor) / (-du_e));
                }
                let col_t = st_off + 2 * c + 1;
                if z[col_t] + alpha * dz[col_t] < 0.2 && dz[col_t] < 0.0 {
                    alpha = alpha.min(0.5 * (z[col_t] - 0.2).max(1e-3) / (-dz[col_t]));
                }
            }
            z += alpha * dz;
            iters = it + 1;
            last_lu = Some(a.clone().lu());
        }

        if let Some(w) = warm {
            w.z = z.as_slice().to_vec();
            w.initialized = max_res <= tol;
        }

        let psi_v = if m_st > 0 {
            let lu = last_lu.unwrap_or_else(|| a.clone().lu());
            lu.solve(&(-&df_dvm))
                .unwrap_or_else(|| DMatrix::<f64>::zeros(dim, m_st))
        } else {
            DMatrix::<f64>::zeros(dim, 0)
        };

        let mut dp_ac_dvm = DMatrix::<f64>::zeros(m_st, m_st);
        let mut dq_ac_dvm = DMatrix::<f64>::zeros(m_st, m_st);
        let mut stations = Vec::with_capacity(m_st);

        for (c, st) in self.lcc_stations.iter().enumerate() {
            let p_bus = st.dc_port.dc_p;
            let n_opt = st.dc_port.dc_n;
            let u_d = st.dc_port.voltage(&z.as_slice()[..n_dc]);
            let i_d = z[st_off + 2 * c];
            let tap = z[st_off + 2 * c + 1].max(1e-4);
            let vm = vm_ac_pu[c].max(1e-4);

            if !st.in_service {
                stations.push(LccStationSolution {
                    ac_bus: st.ac_bus,
                    dc_port: st.dc_port,
                    role: st.role,
                    u_d_kv: u_d,
                    i_d_ka: 0.0,
                    tap,
                    e_valve_kv: vm * st.e_base_kv / tap,
                    u_d0_kv: st.c0() * vm * st.e_base_kv / tap,
                    theta_deg: 0.0,
                    mu_deg: 0.0,
                    p_dc_mw: 0.0,
                    p_ac_leaving_mw: 0.0,
                    q_ac_leaving_mvar: 0.0,
                    p_loss_mw: 0.0,
                    limits: flags[c],
                });
                continue;
            }

            let e_kv = vm * st.e_base_kv / tap;
            let ev = eval_station_power(st, u_d, i_d, e_kv);
            let s = st.role.sign();

            let cos_th = ev.cos_theta.clamp(-1.0, 1.0);
            let theta_rad = cos_th.acos();
            let cos_th_mu = (ev.m - ev.h).clamp(-1.0, 1.0);
            let mu_rad = (cos_th_mu.acos() - theta_rad).max(0.0);

            let p_dc_mw = u_d * i_d;
            let p_ac_leaving = s * ev.p_em_mw;
            let q_ac_leaving = ev.q_ac_mvar;
            let p_loss_mw = st.r_wind_eq() * i_d * i_d + st.v_drop_kv * i_d;

            let de_dt = -e_kv / tap;
            let de_dvm = e_kv / vm;
            let col_i = st_off + 2 * c;
            let col_t = st_off + 2 * c + 1;
            for j in 0..m_st {
                let du_dvj = psi_v[(p_bus, j)] - n_opt.map_or(0.0, |nb| psi_v[(nb, j)]);
                let di_dvj = psi_v[(col_i, j)];
                let dt_dvj = psi_v[(col_t, j)];
                let de_dvj = de_dt * dt_dvj + if j == c { de_dvm } else { 0.0 };

                let dp_em_dvj = ev.dp_du * du_dvj + ev.dp_di * di_dvj + ev.dp_de * de_dvj;
                let dq_dvj = ev.dq_du * du_dvj + ev.dq_di * di_dvj + ev.dq_de * de_dvj;
                dp_ac_dvm[(c, j)] = s * dp_em_dvj;
                dq_ac_dvm[(c, j)] = dq_dvj;
            }

            stations.push(LccStationSolution {
                ac_bus: st.ac_bus,
                dc_port: st.dc_port,
                role: st.role,
                u_d_kv: u_d,
                i_d_ka: i_d,
                tap,
                e_valve_kv: e_kv,
                u_d0_kv: ev.u_d0_kv,
                theta_deg: theta_rad.to_degrees(),
                mu_deg: mu_rad.to_degrees(),
                p_dc_mw,
                p_ac_leaving_mw: p_ac_leaving,
                q_ac_leaving_mvar: q_ac_leaving,
                p_loss_mw,
                limits: flags[c],
            });
        }

        let dc_bus_v_kv: Vec<f64> = (0..n_dc).map(|i| z[i]).collect();
        let (dc_line_i_ka, dc_line_loss_mw) = self.dc_grid.line_flows_and_losses(&dc_bus_v_kv);

        Ok(HvdcSolution {
            converged: max_res <= tol,
            iterations: iters,
            max_residual: max_res,
            dc_bus_v_kv,
            dc_line_i_ka,
            dc_line_loss_mw,
            stations,
            dp_ac_dvm,
            dq_ac_dvm,
        })
    }

    /// Solve with continuous OLTC Box-MCP first, then quantize any station with a discrete tap step
    /// `Some(dt)` to its nearest tap position and run a fixed-tap SSN polish.
    pub fn solve_with_discrete_taps(
        &self,
        vm_ac_pu: &[f64],
        tol: f64,
        max_iter: usize,
    ) -> Result<HvdcSolution, String> {
        let mut warm = HvdcWarmState::default();
        let cont = self.solve_local(vm_ac_pu, Some(&mut warm), tol, max_iter)?;
        if !self
            .lcc_stations
            .iter()
            .any(|s| s.in_service && s.tap.discrete_step().is_some())
        {
            return Ok(cont);
        }
        let mut quantized = self.clone();
        for (st, sol) in quantized.lcc_stations.iter_mut().zip(&cont.stations) {
            if !st.in_service {
                continue;
            }
            if let Some(dt) = st.tap.discrete_step()
                && dt > 0.0
            {
                let (t_min, t_max) = st.tap.bounds();
                let k = ((sol.tap - t_min) / dt).round();
                let t_q = (t_min + k * dt).clamp(t_min, t_max);
                st.tap = LccTapControl::Fixed { tap: t_q };
            }
        }
        quantized.solve_local(vm_ac_pu, Some(&mut warm), tol, max_iter)
    }
}

/// Standalone formula helper comparing BPA midpoint vs exact overlap-integrated reactive power
/// at a specified `(p_dc_mw, theta_deg, mu_deg)` operating point (ignoring `R_t` and `V_drop`).
pub fn compare_reactive_models_ideal(p_dc_mw: f64, theta_deg: f64, mu_deg: f64) -> (f64, f64) {
    let th = theta_deg.to_radians();
    let mu = mu_deg.to_radians();
    let a = th.cos();
    let b = (th + mu).cos();
    let m = 0.5 * (a + b);
    let h = 0.5 * (a - b);
    let u_d0_i = p_dc_mw / m;
    let (phi_bpa, _, _) = eval_reactive_factor(LccReactiveModel::BpaCompatible, m, h);
    let (phi_ovl, _, _) = eval_reactive_factor(LccReactiveModel::OverlapIntegrated, m, h);
    (u_d0_i * phi_bpa, u_d0_i * phi_ovl)
}
