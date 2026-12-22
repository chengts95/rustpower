//! Physical battery energy storage constitutive element (`StoragePlugin`), aligned with
//! `pandapower.create_storage` and IEEE 1547 inverter capability laws.
//!
//! Pure FEM-ECS separation of concerns:
//! - [`Storage`] & [`StorageState`]: pure device constitutive parameters and SoC state;
//! - [`PowerPort`]: topological connection to the grid;
//! - [`PortStamp`]: local residual `[P, Q]` and `2 x 2` Jacobian block, collected centrally
//!   by the host's `port_stamp_assembly_system` — zero bespoke command pipes, zero solver coupling.
//!
//! Sign convention (matches pandapower `net.storage` and [`PortStamp::s_port`]):
//! - `p_abs_pu > 0`: charging (absorbing active power from the grid);
//! - `p_abs_pu < 0`: discharging (injecting active power into the grid);
//! - `q_abs_pu > 0`: inductive absorption;
//! - `q_abs_pu < 0`: capacitive injection.

use bevy_app::{App, Plugin};
use bevy_ecs::prelude::*;
use num_complex::Complex64;
use serde::{Deserialize, Serialize};

use crate::kron_ecs::contract::{
    HostState, PortStamp, PowerPort, PreSet, SolverPre, register_checkpoint_component,
};

use crate::kron_ecs::{EventTable, QlimControlConfig, nonsmooth_cpf::events::LocalPort};

/// Inverter priority when total commanded apparent power exceeds `s_max_pu`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum InverterPriority {
    /// Active power P is served first; reactive power Q is capped by `sqrt(S_max^2 - P^2)`.
    #[default]
    ActiveFirst,
    /// Reactive power Q is served first; active power P is capped by `sqrt(S_max^2 - Q^2)`.
    ReactiveFirst,
}

/// Active physical constraint status reported after solving.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum StorageLimitStatus {
    #[default]
    Interior,
    OutOfService,
    ActiveBoxLimited,
    ActiveSocLimited,
    ReactiveBoxLimited,
    ApparentPowerCircle,
}

/// Four-breakpoint piecewise-linear droop characteristic `y(|V|)` with exact slope `dy/d|V|`.
///
/// Breakpoints must satisfy `v_low < v_db_low <= v_db_high < v_high`.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct PiecewiseDroop {
    pub v_low: f64,
    pub v_db_low: f64,
    pub v_db_high: f64,
    pub v_high: f64,
    pub y_low: f64,
    pub y_deadband: f64,
    pub y_high: f64,
}

impl PiecewiseDroop {
    /// IEEE 1547-2018 Volt-VAR droop in load-sign convention (`dQ_abs / d|V| >= 0` everywhere).
    pub fn ieee1547_volt_var(
        v_low: f64,
        v_db_low: f64,
        v_db_high: f64,
        v_high: f64,
        q_cap_pu: f64,
        q_ind_pu: f64,
    ) -> Self {
        debug_assert!(v_low < v_db_low && v_db_low <= v_db_high && v_db_high < v_high);
        debug_assert!(q_cap_pu >= 0.0 && q_ind_pu >= 0.0);
        Self {
            v_low,
            v_db_low,
            v_db_high,
            v_high,
            y_low: -q_cap_pu,
            y_deadband: 0.0,
            y_high: q_ind_pu,
        }
    }

    /// IEEE 1547-2018 Volt-Watt over-voltage curtailment offset (`dP_abs / d|V| >= 0`).
    pub fn ieee1547_volt_watt(v_start: f64, v_full: f64, p_curtail_pu: f64) -> Self {
        debug_assert!(v_start < v_full && p_curtail_pu >= 0.0);
        Self {
            v_low: v_start - 1.0,
            v_db_low: v_start,
            v_db_high: v_start,
            v_high: v_full,
            y_low: 0.0,
            y_deadband: 0.0,
            y_high: p_curtail_pu,
        }
    }

    pub(crate) fn segment(&self, at: f64, vm: f64) -> (f64, f64) {
        let (y, slope) = self.eval(at);
        (y + slope * (vm - at), slope)
    }

    // Coalesce coincident deadband endpoints. Each nonzero jump is one
    // hinge; the coefficient multiplying eta is the same in both directions.
    pub(crate) fn hinges(&self) -> impl Iterator<Item = (usize, f64, f64)> {
        let l = (self.y_deadband - self.y_low) / (self.v_db_low - self.v_low);
        let h = (self.y_high - self.y_deadband) / (self.v_high - self.v_db_high);
        let merged = self.v_db_low == self.v_db_high;
        [
            (self.v_low, l),
            (self.v_db_low, if merged { h - l } else { -l }),
            (self.v_db_high, if merged { 0. } else { h }),
            (self.v_high, -h),
        ]
        .into_iter()
        .enumerate()
        .filter(|(_, (_, dy))| *dy != 0.)
        .map(|(k, (v, dy))| (k + 1, v, dy))
    }

    /// Evaluate `(y(vm), dy/dvm)` with exact piecewise-linear slope.
    #[inline]
    pub fn eval(&self, vm: f64) -> (f64, f64) {
        if vm <= self.v_low {
            (self.y_low, 0.0)
        } else if vm < self.v_db_low {
            let slope = (self.y_deadband - self.y_low) / (self.v_db_low - self.v_low);
            (self.y_low + slope * (vm - self.v_low), slope)
        } else if vm <= self.v_db_high {
            (self.y_deadband, 0.0)
        } else if vm < self.v_high {
            let slope = (self.y_high - self.y_deadband) / (self.v_high - self.v_db_high);
            (self.y_deadband + slope * (vm - self.v_db_high), slope)
        } else {
            (self.y_high, 0.0)
        }
    }
}

#[inline]
fn default_init_soc() -> f64 {
    0.5
}

/// Pure physical parameters of a battery energy storage element (ECS component).
///
/// Knows nothing about bus indices, sparse matrices, or solver backends; pair with
/// [`PowerPort`] and [`StorageState`] on an entity.
#[derive(Component, Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Storage {
    pub sbase_mva: f64,
    pub in_service: bool,
    /// Scheduled active power in load-sign convention (`> 0` charging, `< 0` discharging), p.u.
    pub p_set_pu: f64,
    /// Scheduled reactive power in load-sign convention (`> 0` inductive, `< 0` capacitive), p.u.
    pub q_set_pu: f64,
    /// Inverter apparent-power rating `S_max = sn_mva / sbase_mva` (p.u.).
    pub s_max_pu: f64,
    pub p_min_pu: f64,
    pub p_max_pu: f64,
    pub q_min_pu: f64,
    pub q_max_pu: f64,
    /// Energy capacity (MWh), matching `pandapower.create_storage(..., max_e_mwh)`.
    pub max_e_mwh: f64,
    /// Default initial state-of-charge used for stateless solves when no `State` override is given.
    #[serde(default = "default_init_soc")]
    pub init_soc: f64,
    pub soc_min: f64,
    pub soc_max: f64,
    pub eta_charge: f64,
    pub eta_discharge: f64,
    /// Dispatch step length (hours) for the SoC power window (`<= 0.0` disables SoC limits).
    pub dt_hours: f64,
    pub priority: InverterPriority,
    pub volt_watt: Option<PiecewiseDroop>,
    pub volt_var: Option<PiecewiseDroop>,
}

impl Storage {
    /// Construct a symmetric inverter storage element from physical MVA / MWh ratings.
    pub fn from_physical(sbase_mva: f64, sn_mva: f64, max_e_mwh: f64, dt_hours: f64) -> Self {
        let s_max_pu = sn_mva / sbase_mva;
        Self {
            sbase_mva,
            in_service: true,
            p_set_pu: 0.0,
            q_set_pu: 0.0,
            s_max_pu,
            p_min_pu: -s_max_pu,
            p_max_pu: s_max_pu,
            q_min_pu: -s_max_pu,
            q_max_pu: s_max_pu,
            max_e_mwh,
            init_soc: 0.5,
            soc_min: 0.10,
            soc_max: 0.90,
            eta_charge: 0.95,
            eta_discharge: 0.95,
            dt_hours,
            priority: InverterPriority::ActiveFirst,
            volt_watt: None,
            volt_var: None,
        }
    }

    /// Active power bounds `[p_lo, p_hi]` (load-sign p.u.) after intersecting hardware limits
    /// with the available SoC energy window over `dt_hours`.
    pub fn active_power_window(&self, soc: f64) -> (f64, f64, bool, bool) {
        if self.dt_hours <= 0.0 || self.max_e_mwh <= 0.0 || self.sbase_mva <= 0.0 {
            return (self.p_min_pu, self.p_max_pu, false, false);
        }
        let e_scale = self.dt_hours * self.sbase_mva;
        let p_chg_soc = ((self.soc_max - soc).max(0.0) * self.max_e_mwh)
            / (self.eta_charge.max(1e-6) * e_scale);
        let p_dis_soc =
            ((soc - self.soc_min).max(0.0) * self.max_e_mwh * self.eta_discharge) / e_scale;

        let p_lo_soc = -p_dis_soc;
        let p_hi_soc = p_chg_soc;
        let lo_from_soc = p_lo_soc > self.p_min_pu;
        let hi_from_soc = p_hi_soc < self.p_max_pu;
        let p_lo = self.p_min_pu.max(p_lo_soc);
        let p_hi = self.p_max_pu.min(p_hi_soc);
        if p_lo > p_hi {
            (0.0, 0.0, true, true)
        } else {
            (p_lo, p_hi, lo_from_soc, hi_from_soc)
        }
    }
}

/// Persistent internal state and solved operating point of a storage element (ECS component).
#[derive(Component, Clone, Copy, Debug, Serialize, Deserialize)]
pub struct StorageState {
    pub soc: f64,
    pub p_abs_pu: f64,
    pub q_abs_pu: f64,
    pub dp_dvm: f64,
    pub dq_dvm: f64,
    pub limit_status: StorageLimitStatus,
}

impl StorageState {
    pub fn with_soc(soc: f64) -> Self {
        Self {
            soc: soc.clamp(0.0, 1.0),
            p_abs_pu: 0.0,
            q_abs_pu: 0.0,
            dp_dvm: 0.0,
            dq_dvm: 0.0,
            limit_status: StorageLimitStatus::Interior,
        }
    }

    #[inline]
    fn record(&mut self, eval: StorageEval) {
        self.p_abs_pu = eval.p_abs_pu;
        self.q_abs_pu = eval.q_abs_pu;
        self.dp_dvm = eval.dp_dvm;
        self.dq_dvm = eval.dq_dvm;
        self.limit_status = eval.limit_status;
    }

    /// Advance `soc` over `spec.dt_hours` using solved `p_abs_pu` and round-trip efficiencies.
    pub fn advance_soc(&mut self, spec: &Storage) {
        if !spec.in_service || spec.dt_hours <= 0.0 || spec.max_e_mwh <= 0.0 {
            return;
        }
        let p_mw = self.p_abs_pu * spec.sbase_mva;
        let de_mwh = if p_mw >= 0.0 {
            p_mw * spec.eta_charge * spec.dt_hours
        } else {
            (p_mw / spec.eta_discharge.max(1e-6)) * spec.dt_hours
        };
        self.soc = (self.soc + de_mwh / spec.max_e_mwh).clamp(spec.soc_min, spec.soc_max);
    }
}

/// Constitutive evaluation result at `(soc, vm)`.
#[derive(Clone, Copy, Debug)]
pub struct StorageEval {
    pub p_abs_pu: f64,
    pub q_abs_pu: f64,
    pub dp_dvm: f64,
    pub dq_dvm: f64,
    pub limit_status: StorageLimitStatus,
}

impl StorageEval {
    #[inline]
    pub fn into_stamp(self) -> PortStamp {
        if self.limit_status == StorageLimitStatus::OutOfService {
            PortStamp::ZERO
        } else {
            PortStamp {
                s_port: Complex64::new(self.p_abs_pu, self.q_abs_pu),
                dj: [[0.0, self.dp_dvm], [0.0, self.dq_dvm]],
                df: [0.0; 2],
                db: [0.0; 2],
            }
        }
    }
}

// ============================================================================
// Strongly Semismooth `Dual` Clarke-Subgradient Constitutive Law
// ============================================================================

#[derive(Clone, Copy, Debug)]
struct Dual {
    val: f64,
    d: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ClampSide {
    Interior,
    Lower,
    Upper,
}

impl Dual {
    #[inline]
    const fn constant(val: f64) -> Self {
        Self { val, d: 0.0 }
    }

    #[inline]
    fn neg(self) -> Self {
        Self {
            val: -self.val,
            d: -self.d,
        }
    }

    #[inline]
    fn min(a: Self, b: Self) -> (Self, bool) {
        if b.val < a.val { (b, true) } else { (a, false) }
    }

    #[inline]
    fn max(a: Self, b: Self) -> (Self, bool) {
        if b.val > a.val { (b, true) } else { (a, false) }
    }

    #[inline]
    fn mid(lo: Self, x: Self, hi: Self) -> (Self, ClampSide) {
        if x.val <= lo.val {
            (lo, ClampSide::Lower)
        } else if x.val >= hi.val {
            (hi, ClampSide::Upper)
        } else {
            (x, ClampSide::Interior)
        }
    }

    #[inline]
    fn circle_cap(s_max: f64, x: Self) -> Self {
        let r = ((s_max - x.val.abs()) * (s_max + x.val.abs()))
            .max(0.0)
            .sqrt();
        let d = if r != 0. && x.d != 0.0 {
            -(x.val * x.d) / r
        } else {
            0.0
        };
        Self { val: r, d }
    }
}

/// Evaluate exact inverter operating point `(p_abs, q_abs)` and Clarke subgradient
/// `(dP_abs/d|V|, dQ_abs/d|V|)` as a strongly semismooth composition of `mid` and
/// the apparent-power circle `P^2 + Q^2 <= S_max^2`.
pub fn evaluate_storage_point(spec: &Storage, soc: f64, vm: f64) -> StorageEval {
    if !spec.in_service || spec.s_max_pu <= 0.0 {
        return StorageEval {
            p_abs_pu: 0.0,
            q_abs_pu: 0.0,
            dp_dvm: 0.0,
            dq_dvm: 0.0,
            limit_status: StorageLimitStatus::OutOfService,
        };
    }

    let (p_lo, p_hi, p_lo_soc, p_hi_soc) = spec.active_power_window(soc);
    let (p_vw, dp_vw) = spec.volt_watt.map_or((0.0, 0.0), |d| d.eval(vm));
    let (q_vv, dq_vv) = spec.volt_var.map_or((0.0, 0.0), |d| d.eval(vm));

    let p_axis = AxisSpec {
        cmd: Dual {
            val: spec.p_set_pu + p_vw,
            d: dp_vw,
        },
        lo: p_lo,
        hi: p_hi,
        lo_status: if p_lo_soc {
            StorageLimitStatus::ActiveSocLimited
        } else {
            StorageLimitStatus::ActiveBoxLimited
        },
        hi_status: if p_hi_soc {
            StorageLimitStatus::ActiveSocLimited
        } else {
            StorageLimitStatus::ActiveBoxLimited
        },
    };
    let q_axis = AxisSpec {
        cmd: Dual {
            val: spec.q_set_pu + q_vv,
            d: dq_vv,
        },
        lo: spec.q_min_pu,
        hi: spec.q_max_pu,
        lo_status: StorageLimitStatus::ReactiveBoxLimited,
        hi_status: StorageLimitStatus::ReactiveBoxLimited,
    };

    let (p, q, status) = match spec.priority {
        InverterPriority::ActiveFirst => project_semismooth(p_axis, q_axis, spec.s_max_pu),
        InverterPriority::ReactiveFirst => {
            let (q, p, status) = project_semismooth(q_axis, p_axis, spec.s_max_pu);
            (p, q, status)
        }
    };

    StorageEval {
        p_abs_pu: p.val,
        q_abs_pu: q.val,
        dp_dvm: p.d,
        dq_dvm: q.d,
        limit_status: status,
    }
}

#[derive(Clone, Copy)]
struct AxisSpec {
    cmd: Dual,
    lo: f64,
    hi: f64,
    lo_status: StorageLimitStatus,
    hi_status: StorageLimitStatus,
}

fn project_semismooth(
    primary: AxisSpec,
    secondary: AxisSpec,
    s_max: f64,
) -> (Dual, Dual, StorageLimitStatus) {
    let (p_lo, p_lo_circ) = Dual::max(Dual::constant(primary.lo), Dual::constant(-s_max));
    let (p_hi, p_hi_circ) = Dual::min(Dual::constant(primary.hi), Dual::constant(s_max));
    let (prim, prim_side) = Dual::mid(p_lo, primary.cmd, p_hi);

    let cap = Dual::circle_cap(s_max, prim);
    let (s_lo, s_lo_circ) = Dual::max(Dual::constant(secondary.lo), cap.neg());
    let (s_hi, s_hi_circ) = Dual::min(Dual::constant(secondary.hi), cap);
    let (sec, sec_side) = Dual::mid(s_lo, secondary.cmd, s_hi);

    let status = resolve_clamp_status(sec_side, s_lo_circ, s_hi_circ, secondary)
        .or_else(|| resolve_clamp_status(prim_side, p_lo_circ, p_hi_circ, primary))
        .unwrap_or(StorageLimitStatus::Interior);

    (prim, sec, status)
}

#[inline]
fn resolve_clamp_status(
    side: ClampSide,
    lo_is_circle: bool,
    hi_is_circle: bool,
    axis: AxisSpec,
) -> Option<StorageLimitStatus> {
    match side {
        ClampSide::Interior => None,
        ClampSide::Lower if lo_is_circle => Some(StorageLimitStatus::ApparentPowerCircle),
        ClampSide::Upper if hi_is_circle => Some(StorageLimitStatus::ApparentPowerCircle),
        ClampSide::Lower => Some(axis.lo_status),
        ClampSide::Upper => Some(axis.hi_status),
    }
}

// ============================================================================
// Pure Constitutive ECS System & Plugin
// ============================================================================

// Local differential in (Vm, eta_1, ..., eta_13). At most eight droop
// hinges, four box faces and one capability circle. No host DOF is added.
#[derive(Clone, Copy)]
struct Jet {
    value: f64,
    dv: f64,
    de: [f64; 13],
}
impl Jet {
    fn new(value: f64, dv: f64) -> Self {
        Self {
            value,
            dv,
            de: [0.; 13],
        }
    }
    fn combine(self, a: f64, other: Self, b: f64, value: f64) -> Self {
        Self {
            value,
            dv: a * self.dv + b * other.dv,
            de: std::array::from_fn(|k| a * self.de[k] + b * other.de[k]),
        }
    }
}
fn guard(ports: &mut Vec<LocalPort>, mut p: LocalPort, h: Jet, orientation: f64) -> usize {
    p.normal[1] = orientation * h.dv;
    for (prev, x) in ports.iter().zip(h.de) {
        if x != 0. {
            p.event
                .coupling
                .push((prev.event.id.clone(), -orientation * x));
        }
    }
    let k = ports.len();
    ports.push(p);
    k
}

#[allow(clippy::too_many_arguments)]
fn storage_branch(
    t: &mut EventTable,
    entity: Entity,
    bus: usize,
    s: &Storage,
    soc: f64,
    vm: f64,
    at: f64,
) -> StorageEval {
    let mut ports = Vec::new();
    let (lo, hi, _, _) = s.active_power_window(soc);
    let rating = s.s_max_pu;
    let primary = usize::from(s.priority == InverterPriority::ReactiveFirst);
    let mut output = [Jet::new(0., 0.); 2];
    let mut anchor = [0.; 2];
    let mut poles = Vec::new();
    for (i, (set, droop, channel, box_name, mut l, mut u)) in [
        (s.p_set_pu, s.volt_watt, "VoltWatt", "StorageP", lo, hi),
        (
            s.q_set_pu, s.volt_var, "VoltVar", "StorageQ", s.q_min_pu, s.q_max_pu,
        ),
    ]
    .into_iter()
    .enumerate()
    {
        if i == primary {
            l = l.max(-rating);
            u = u.min(rating);
        }
        let (y, d) = droop.map_or((0., 0.), |d| d.eval(at));
        let raw = set + y;
        let mut cmd = Jet::new(raw + d * (vm - at), d);
        if !t.scalar_only
            && let Some(curve) = droop
        {
            for (k, v, jump) in curve.hinges() {
                let above = at > v;
                let sign = if above { -1. } else { 1. };
                let p = t.local_port(
                    entity,
                    bus,
                    channel,
                    k,
                    true,
                    above,
                    sign * (vm - v),
                    v.abs(),
                );
                let idx = guard(&mut ports, p, Jet::new(vm, 1.), sign);
                cmd.de[idx] = jump;
            }
        }
        anchor[i] = raw.clamp(l, u);
        let mut bounded = if raw <= l || raw >= u {
            Jet::new(anchor[i], 0.)
        } else {
            cmd
        };
        for (upper, bound, sign) in [(true, u, 1.), (false, l, -1.)] {
            if t.scalar_only
                || l == u
                || !bound.is_finite()
                || droop.is_none()
                || (raw == bound && d == 0.)
            {
                continue;
            }
            let active = sign * (raw - bound) >= 0.;
            let orient = if active { -sign } else { sign };
            let p = t.local_port(
                entity,
                bus,
                box_name,
                0,
                upper,
                active,
                orient * (cmd.value - bound),
                bound.abs(),
            );
            let k = guard(&mut ports, p, cmd, orient);
            if i == primary && bound.abs() == rating {
                poles.push(k);
            }
            bounded.de[k] = -sign;
        }
        output[i] = bounded;
    }
    let second = 1 - primary;
    let (x, y) = (output[primary], output[second]);
    let sgn = anchor[second].signum();
    let g = 0.5 * (x.value * x.value + y.value * y.value - rating * rating);
    let active = anchor[primary].hypot(anchor[second]) > rating;
    // The primary is fixed first. On entry the secondary changes by
    // -sign(y)*eta, hence dg/deta = -|y|. No square-root derivative.
    if !active && !t.scalar_only {
        let h = x.combine(x.value, y, y.value, g);
        let mut p = t.local_port(entity, bus, "StorageS", 0, true, false, g, rating * rating);
        p.event.direct = y.value.abs();
        let k = guard(&mut ports, p, h, 1.);
        output[second].de[k] = -y.value.signum();
    } else if active {
        // Solve x dx + y dy = 0 on the incident circle. A constant pole
        // has no secondary freedom. A moving pole has no regular chart.
        // A change in the primary clamp at the pole has no finite
        // secondary derivative. Stop at its root before solving an LCP.
        for k in poles {
            ports[k].event.singular = true;
        }
        let r = ((rating - x.value.abs()) * (rating + x.value.abs()))
            .max(0.)
            .sqrt();
        let mut cap = Jet::new(sgn * r, 0.);
        if r != 0. {
            cap.dv = -(x.value * x.dv) / cap.value;
            cap.de = x.de.map(|dx| -(x.value * dx) / cap.value);
        }
        if !t.scalar_only {
            let gap = sgn * (cap.value - y.value);
            let p = t.local_port(entity, bus, "StorageS", 0, true, true, gap, rating);
            let k = guard(&mut ports, p, cap.combine(sgn, y, -sgn, gap), 1.);
            cap.de[k] = -sgn;
        }
        output[second] = cap;
    }
    for (k, mut p) in ports.into_iter().enumerate() {
        p.power = output.map(|x| x.de[k]);
        t.local_ports.push(p);
    }
    let [p, q] = output;
    // Independent physical projection using actual commands, SOC and priority.
    let check = evaluate_storage_point(s, soc, vm);
    t.faces.push(check.limit_status as u8);
    t.audit(p.value - check.p_abs_pu);
    t.audit(q.value - check.q_abs_pu);
    t.audit((p.value.hypot(q.value) - rating).max(0.));
    StorageEval {
        p_abs_pu: p.value,
        q_abs_pu: q.value,
        dp_dvm: p.dv,
        dq_dvm: q.dv,
        limit_status: check.limit_status,
    }
}
fn storage_system(
    state: Res<HostState>,
    cfg: Option<Res<QlimControlConfig>>,
    mut events: Option<ResMut<EventTable>>,
    mut query: Query<(
        Entity,
        &Storage,
        &mut StorageState,
        &PowerPort,
        &mut PortStamp,
    )>,
) {
    for (entity, spec, mut st, port, mut stamp) in &mut query {
        let vm = state.v_m[port.bus];
        let out = if let Some(t) = events.as_deref_mut().filter(|t| t.active)
            && spec.in_service
            && spec.s_max_pu > 0.
        {
            let at = t.anchor(
                entity,
                vm,
                cfg.as_ref().is_some_and(|c| c.purpose.is_frozen_branch()),
            );
            storage_branch(t, entity, port.bus, spec, st.soc, vm, at)
        } else {
            evaluate_storage_point(spec, st.soc, vm)
        };
        st.record(out);
        *stamp = out.into_stamp();
    }
}

/// Minimal constitutive plugin registering [`storage_system`] in `PreSet::EvalDevices`.
///
/// Port assembly is handled centrally by [`KronHost`]'s `port_stamp_assembly_system`.
#[derive(Default)]
pub struct StoragePlugin;

impl Plugin for StoragePlugin {
    fn build(&self, app: &mut App) {
        register_checkpoint_component::<StorageState>(app);
        app.add_systems(SolverPre, storage_system.in_set(PreSet::EvalDevices));
    }
}

#[cfg(test)]
mod tests {
    use std::env;

    use crate::{
        basic::{ecs::plugin::default_app, solver::DefaultSolver},
        io::pandapower::load_csv_zip,
        kron_ecs::{
            ExtractedGridBundle, GlobalAugmentedMatrixPlugin, HostSolveOptions, QlimControlConfig,
            collect_full_voltages,
        },
        prelude::PPNetwork,
    };

    use super::*;

    fn load_case_app(rel_zip: &str) -> bevy_app::App {
        let dir = env::var("CARGO_MANIFEST_DIR").unwrap();
        let net = load_csv_zip(&format!("{dir}/{rel_zip}")).unwrap();
        let mut app = default_app();
        app.world_mut().insert_resource(PPNetwork(net));
        app.update();
        app
    }

    #[test]
    fn storage_analytical_tangent_matches_finite_difference_all_regimes() {
        let mut spec = Storage::from_physical(100.0, 100.0, 400.0, 1.0);
        spec.eta_charge = 0.90;
        spec.eta_discharge = 0.90;
        spec.soc_min = 0.10;
        spec.soc_max = 0.90;
        spec.volt_var = Some(PiecewiseDroop::ieee1547_volt_var(
            0.92, 0.98, 1.02, 1.08, 0.80, 0.80,
        ));
        spec.volt_watt = Some(PiecewiseDroop::ieee1547_volt_watt(1.01, 1.09, 0.80));

        let h = 1e-6;
        let check_fd = |spec: &Storage, soc: f64, vm: f64, expected: StorageLimitStatus| {
            let e0 = evaluate_storage_point(spec, soc, vm);
            let ep = evaluate_storage_point(spec, soc, vm + h);
            let em = evaluate_storage_point(spec, soc, vm - h);
            let fd_dp = (ep.p_abs_pu - em.p_abs_pu) / (2.0 * h);
            let fd_dq = (ep.q_abs_pu - em.q_abs_pu) / (2.0 * h);
            assert_eq!(e0.limit_status, expected, "unexpected status at vm={vm}");
            assert!(
                (e0.dp_dvm - fd_dp).abs() < 1e-7,
                "dP/dV mismatch at vm={vm}: ana={} fd={}",
                e0.dp_dvm,
                fd_dp
            );
            assert!(
                (e0.dq_dvm - fd_dq).abs() < 1e-7,
                "dQ/dV mismatch at vm={vm}: ana={} fd={}",
                e0.dq_dvm,
                fd_dq
            );
            assert!(
                e0.p_abs_pu.hypot(e0.q_abs_pu) <= spec.s_max_pu + 1e-12,
                "apparent power circle violated"
            );
        };

        // 1. Interior Volt-VAR + Volt-Watt droop.
        spec.p_set_pu = -0.30;
        spec.q_set_pu = 0.0;
        spec.priority = InverterPriority::ActiveFirst;
        check_fd(&spec, 0.50, 1.04, StorageLimitStatus::Interior);

        // 2. ActiveFirst on curved P^2 + Q^2 = S_max^2 circle with active Volt-Watt slope (dP/dV != 0).
        spec.p_set_pu = -0.90;
        spec.q_set_pu = 0.60;
        spec.priority = InverterPriority::ActiveFirst;
        let e_af = evaluate_storage_point(&spec, 0.50, 1.03);
        assert!(
            e_af.dq_dvm.abs() > 1e-3,
            "curved circle tangent dQ/dV must be nonzero"
        );
        check_fd(&spec, 0.50, 1.03, StorageLimitStatus::ApparentPowerCircle);

        // 3. ReactiveFirst on curved P^2 + Q^2 = S_max^2 circle with active Volt-VAR slope (dQ/dV != 0).
        spec.p_set_pu = -1.25;
        spec.q_set_pu = 0.40;
        spec.priority = InverterPriority::ReactiveFirst;
        let e_rf = evaluate_storage_point(&spec, 0.50, 1.05);
        assert!(
            e_rf.dp_dvm.abs() > 1e-3,
            "curved circle tangent dP/dV must be nonzero"
        );
        check_fd(&spec, 0.50, 1.05, StorageLimitStatus::ApparentPowerCircle);

        // 4. Exact SoC discharge window clamp and SoC advance landing on soc_min.
        spec.volt_watt = None;
        spec.volt_var = None;
        spec.p_set_pu = -0.90;
        spec.q_set_pu = 0.0;
        spec.priority = InverterPriority::ActiveFirst;
        let e_soc = evaluate_storage_point(&spec, 0.11, 1.0);
        assert_eq!(e_soc.limit_status, StorageLimitStatus::ActiveSocLimited);
        assert!((e_soc.p_abs_pu - (-0.036)).abs() < 1e-12);
        let mut st = StorageState::with_soc(0.11);
        st.p_abs_pu = e_soc.p_abs_pu;
        st.advance_soc(&spec);
        assert!(
            (st.soc - spec.soc_min).abs() < 1e-12,
            "SoC must land cleanly on soc_min, got {}",
            st.soc
        );
    }

    #[test]
    fn storage_local_plugin_ieee118_and_pegase9241_schur_global_parity() {
        for (label, rel_zip, sn_mva) in [
            ("IEEE118", "cases/IEEE118/data.zip", 50.0),
            ("PEGASE9241", "cases/pegase9241/data.zip", 150.0),
        ] {
            let mut app = load_case_app(rel_zip);
            let opts = HostSolveOptions {
                tol: 1e-9,
                max_iter: 25,
                ..Default::default()
            };

            // 1. Baseline without storage.
            let mut base_host =
                ExtractedGridBundle::from_world(app.world_mut(), Some(&[]), None, true)
                    .unwrap()
                    .into_host::<DefaultSolver>(QlimControlConfig::default());
            let base_rep = base_host.solve(&opts);
            assert!(base_rep.converged, "{label} baseline must converge");
            let base_v_full = collect_full_voltages(base_host.world_mut());

            let npq = base_host.grid().npq;
            let sbase = base_host.grid().sbase;
            let (target_perm, v_base) = (0..npq)
                .map(|p| (p, base_rep.v_host[p].norm()))
                .filter(|&(_, vm)| (0.85..=0.975).contains(&vm))
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .expect("must find a PQ bus below 0.975 pu");

            // 2. Spawn explicit normalized components `(PowerPort, Storage, StorageState, PortStamp)`
            //    onto both Schur and Global hosts (no `#[require]` hooks).
            let mut spec = Storage::from_physical(sbase, sn_mva, sn_mva * 2.0, 0.25);
            spec.p_set_pu = -0.25 * spec.s_max_pu;
            spec.volt_var = Some(PiecewiseDroop::ieee1547_volt_var(
                0.92,
                0.98,
                1.02,
                1.08,
                0.44 * spec.s_max_pu,
                0.44 * spec.s_max_pu,
            ));

            let mut schur_builder =
                ExtractedGridBundle::from_world(app.world_mut(), Some(&[]), None, true)
                    .unwrap()
                    .into_builder::<DefaultSolver>(QlimControlConfig::default())
                    .add_plugin(StoragePlugin);
            let schur_bess = schur_builder
                .world_mut()
                .spawn((
                    PowerPort::new(target_perm),
                    spec,
                    StorageState::with_soc(0.60),
                    PortStamp::default(),
                ))
                .id();
            let mut schur_host = schur_builder.build();

            let mut global_builder =
                ExtractedGridBundle::from_world(app.world_mut(), Some(&[]), None, true)
                    .unwrap()
                    .into_builder::<DefaultSolver>(QlimControlConfig::default())
                    .add_plugin(StoragePlugin)
                    .add_plugin(GlobalAugmentedMatrixPlugin::<DefaultSolver>::default());
            let global_bess = global_builder
                .world_mut()
                .spawn((
                    PowerPort::new(target_perm),
                    spec,
                    StorageState::with_soc(0.60),
                    PortStamp::default(),
                ))
                .id();
            let mut global_host = global_builder.build();

            let assert_parity = |step_name: &str,
                                 sh: &mut crate::kron_ecs::KronHost<DefaultSolver>,
                                 gh: &mut crate::kron_ecs::KronHost<DefaultSolver>|
             -> (f64, StorageState) {
                let rs = sh.solve(&opts);
                let rg = gh.solve(&opts);
                assert!(
                    rs.converged,
                    "{label}/{step_name} Schur failed: {:?}",
                    rs.error
                );
                assert!(
                    rg.converged,
                    "{label}/{step_name} Global failed: {:?}",
                    rg.error
                );
                assert_eq!(
                    rs.symbolic_builds, 1,
                    "{label}/{step_name} Schur sym rebuilt"
                );
                assert_eq!(
                    rg.symbolic_builds, 1,
                    "{label}/{step_name} Global sym rebuilt"
                );
                let vs = collect_full_voltages(sh.world_mut());
                let vg = collect_full_voltages(gh.world_mut());
                let dv = vs
                    .iter()
                    .zip(vg.iter())
                    .map(|(a, b)| (a - b).norm())
                    .fold(0.0_f64, f64::max);
                assert!(
                    dv < 1e-9,
                    "{label}/{step_name} Schur vs Global mismatch {dv:.3e}"
                );
                let st = *sh.world().get::<StorageState>(schur_bess).unwrap();
                (rs.v_host[target_perm].norm(), st)
            };

            // Step A: Local Volt-VAR droop + moderate discharge supports bus voltage.
            let (v_a, st_a) = assert_parity("droop", &mut schur_host, &mut global_host);
            assert!(v_a > v_base + 1e-4);
            assert!(st_a.q_abs_pu < 0.0);

            // Step B: Direct ECS component mutation -> heavy discharge onto P^2 + Q^2 = S_max^2 circle!
            for (h, e) in [
                (&mut schur_host, schur_bess),
                (&mut global_host, global_bess),
            ] {
                let mut s = h.world_mut().get_mut::<Storage>(e).unwrap();
                s.p_set_pu = -0.92 * spec.s_max_pu;
                s.q_set_pu = -0.90 * spec.s_max_pu;
            }
            let (v_b, st_b) = assert_parity("circle", &mut schur_host, &mut global_host);
            assert_eq!(st_b.limit_status, StorageLimitStatus::ApparentPowerCircle);
            assert!((st_b.p_abs_pu.hypot(st_b.q_abs_pu) - spec.s_max_pu).abs() < 1e-9);

            // Step C: Direct ECS state mutation -> low SoC clamps discharge, freeing Q headroom.
            for (h, e) in [
                (&mut schur_host, schur_bess),
                (&mut global_host, global_bess),
            ] {
                h.world_mut().get_mut::<StorageState>(e).unwrap().soc = 0.11;
            }
            let (v_c, st_c) = assert_parity("low_soc", &mut schur_host, &mut global_host);
            assert!(st_c.p_abs_pu.abs() < st_b.p_abs_pu.abs() - 0.1);
            assert!(st_c.q_abs_pu.abs() > st_b.q_abs_pu.abs());

            // Step D: Direct ECS component mutation -> take out of service -> exact baseline restore.
            for (h, e) in [
                (&mut schur_host, schur_bess),
                (&mut global_host, global_bess),
            ] {
                h.world_mut().get_mut::<Storage>(e).unwrap().in_service = false;
            }
            let (v_d, st_d) = assert_parity("oos", &mut schur_host, &mut global_host);
            assert_eq!(st_d.limit_status, StorageLimitStatus::OutOfService);
            let v_final = collect_full_voltages(schur_host.world_mut());
            let dv_restore = base_v_full
                .iter()
                .zip(v_final.iter())
                .map(|(a, b)| (a - b).norm())
                .fold(0.0_f64, f64::max);
            assert!(dv_restore < 1e-9);

            println!(
                "[StoragePlugin {label}] base_V={v_base:.5} -> droop_V={v_a:.5} (P={:+.1}MW Q={:+.1}MVar) -> circle_V={v_b:.5} (P={:+.1}MW Q={:+.1}MVar |S|={:.1}MVA) -> lowSoC_V={v_c:.5} (P={:+.1}MW Q={:+.1}MVar) -> oos_V={v_d:.5} (restore={dv_restore:.2e}) sym=1",
                st_a.p_abs_pu * sbase,
                st_a.q_abs_pu * sbase,
                st_b.p_abs_pu * sbase,
                st_b.q_abs_pu * sbase,
                st_b.p_abs_pu.hypot(st_b.q_abs_pu) * sbase,
                st_c.p_abs_pu * sbase,
                st_c.q_abs_pu * sbase,
            );
        }
    }
}
