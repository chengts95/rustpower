//! Pure DC network GFEM model (`G * V - T * I = 0`) and universal differential [`DcPort`].
//!
//! Design principles:
//! - Completely decoupled from AC `Y_bus` (EMT-AVM style physical separation).
//! - DC buses are pure KCL junctions carrying signed nodal potentials `V_m` (kV) (e.g., `+500`
//!   positive pole, `0` neutral, `-500` negative pole, `+400/+800` UHVDC valve midpoint).
//! - Every DC apparatus (LCC station, VSC station, DC slack, DC droop, DC load/storage) attaches
//!   via a differential two-terminal [`DcPort`] `(dc_p, dc_n)` with `U_e = V(dc_p) - V(dc_n)`
//!   (`dc_n = None` denotes solid ground `V_n = 0`). Monopolar, metallic-return, true bipolar
//!   (grounded or floating neutral), and series UHVDC valve groups share the exact same operator
//!   with zero `Bipolar` special types.

use bevy_ecs::prelude::*;
use nalgebra::{DMatrix, DVector};
use serde::{Deserialize, Serialize};

use super::mid3;

/// Passive DC network KCL junction (busbar) in physical engineering units (`kV`, `kA`, `MW`).
#[derive(Component, Clone, Copy, Debug, Serialize, Deserialize)]
pub struct DcBus {
    pub in_service: bool,
    /// Nominal signed DC bus potential (kV; e.g., `+500.0`, `0.0` neutral, `-500.0` negative pole).
    pub v_nom_kv: f64,
    /// Initial signed DC bus potential guess (kV).
    pub v_init_kv: f64,
    /// Optional shunt conductance to ground `G_sh` (S = kA / kV; e.g., `1 / R_ground` on neutral).
    pub g_shunt_s: f64,
    /// Optional scheduled constant-power DC injection into bus `P_sched` (MW; negative = load).
    pub p_sched_mw: f64,
}

impl DcBus {
    pub const fn new(v_nom_kv: f64) -> Self {
        Self {
            in_service: true,
            v_nom_kv,
            v_init_kv: v_nom_kv,
            g_shunt_s: 0.0,
            p_sched_mw: 0.0,
        }
    }

    /// Construct a neutral/grounding DC bus (`v_nom = 0 kV`) with optional grounding resistance `r_ground_ohm`.
    pub fn neutral(r_ground_ohm: Option<f64>) -> Self {
        let g_shunt_s = match r_ground_ohm {
            Some(r) if r > 0.0 => 1.0 / r,
            _ => 0.0,
        };
        Self {
            in_service: true,
            v_nom_kv: 0.0,
            v_init_kv: 0.0,
            g_shunt_s,
            p_sched_mw: 0.0,
        }
    }
}

/// Passive two-terminal resistive DC transmission line, cable, or metallic neutral (`g = 1 / r_ohm`).
#[derive(Component, Clone, Copy, Debug, Serialize, Deserialize)]
pub struct DcLine {
    pub in_service: bool,
    pub from_bus: usize,
    pub to_bus: usize,
    /// Series DC resistance `R_dc` (Ohm = kV / kA, strictly positive when in service).
    pub r_ohm: f64,
    /// Optional DC current rating `I_max` (kA; `f64::INFINITY` if unrated).
    pub i_max_ka: f64,
}

impl DcLine {
    pub const fn new(from_bus: usize, to_bus: usize, r_ohm: f64) -> Self {
        Self {
            in_service: true,
            from_bus,
            to_bus,
            r_ohm,
            i_max_ka: f64::INFINITY,
        }
    }

    #[inline]
    pub fn conductance_s(&self) -> f64 {
        if self.in_service && self.r_ohm > 0.0 {
            1.0 / self.r_ohm
        } else {
            0.0
        }
    }
}

/// Universal GFEM differential DC terminal port `(dc_p, dc_n)` with `U_e = V(dc_p) - V(dc_n)`.
///
/// Unifies all DC wiring topologies through bus references with zero `Bipolar` special types:
/// - Monopolar (grounded return): `DcPort::monopolar(pos)` (`dc_n = None => V_n = 0`)
/// - Metallic-return monopolar: `DcPort::differential(pos, ret)`
/// - Bipolar positive pole: `DcPort::differential(pos, neutral)` (`U_+ = V_+ - V_neu`)
/// - Bipolar negative pole: `DcPort::differential(neutral, neg)` (`U_- = V_neu - V_- > 0`)
/// - Series UHVDC valve groups: `(bus_800, bus_400)` and `(bus_400, neutral)`
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DcPort {
    pub dc_p: usize,
    pub dc_n: Option<usize>,
}

impl DcPort {
    /// Grounded monopolar terminal (`dc_n = None`, ground reference `V_n = 0`).
    pub const fn monopolar(dc_bus: usize) -> Self {
        Self {
            dc_p: dc_bus,
            dc_n: None,
        }
    }

    /// Alias for [`DcPort::monopolar`].
    pub const fn new(dc_bus: usize) -> Self {
        Self::monopolar(dc_bus)
    }

    /// Differential two-terminal DC port (`U_e = V(dc_p) - V(dc_n)`).
    pub const fn differential(dc_p: usize, dc_n: usize) -> Self {
        Self {
            dc_p,
            dc_n: Some(dc_n),
        }
    }

    /// Evaluate differential port voltage `U_e = V(dc_p) - V(dc_n)`.
    #[inline]
    pub fn voltage(&self, v_bus: &[f64]) -> f64 {
        v_bus[self.dc_p] - self.dc_n.map_or(0.0, |n| v_bus[n])
    }

    /// Nominal positive port voltage magnitude `|V_nom(dc_p) - V_nom(dc_n)|` (kV, `>= 1.0`).
    #[inline]
    pub fn nominal_voltage(&self, buses: &[DcBus]) -> f64 {
        let vp = buses[self.dc_p].v_nom_kv;
        let vn = self.dc_n.map_or(0.0, |n| buses[n].v_nom_kv);
        (vp - vn).abs().max(1.0)
    }

    /// Validate terminal bus indices against `n_dc`.
    #[inline]
    pub fn validate(&self, n_dc: usize, label: &str) -> Result<(), String> {
        if self.dc_p >= n_dc {
            return Err(format!(
                "{label} dc_p={} out of range (n_dc={n_dc})",
                self.dc_p
            ));
        }
        if let Some(n) = self.dc_n {
            if n >= n_dc {
                return Err(format!("{label} dc_n={n} out of range (n_dc={n_dc})"));
            }
            if n == self.dc_p {
                return Err(format!("{label} has identical dc_p and dc_n ({n})"));
            }
        }
        Ok(())
    }
}

/// Channel-A scalar port stamp emitted by a [`DcPort`] device (`+I` from `dc_n` to `dc_p`).
#[derive(Component, Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct DcPortStamp {
    pub i_inj_ka: f64,
    pub di_du_s: f64,
}

/// Standalone DC-side devices that plug into a [`DcGrid`] via [`DcPort`].
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub enum DcDeviceKind {
    /// Constant differential DC voltage source (DC Slack) with Box-MCP current bounds `[i_min_ka, i_max_ka]`.
    VoltageSlack {
        v_set_kv: f64,
        i_min_ka: f64,
        i_max_ka: f64,
    },
    /// Constant DC current injection (`+I` into `dc_p`, `-I` into `dc_n`).
    ConstantCurrent { i_inj_ka: f64 },
    /// Constant DC power injection (`U_e * I = p_inj_mw`) with Box-MCP current bounds.
    ConstantPower {
        p_inj_mw: f64,
        i_min_ka: f64,
        i_max_ka: f64,
    },
    /// Linear DC voltage-power droop: `U_e * I = p_ref_mw + k_droop_mw_per_kv * (v_set_kv - U_e)`,
    /// bounded by `[i_min_ka, i_max_ka]`.
    VoltageDroop {
        v_set_kv: f64,
        p_ref_mw: f64,
        k_droop_mw_per_kv: f64,
        i_min_ka: f64,
        i_max_ka: f64,
    },
}

/// Standalone DC device attached to one differential [`DcPort`] inside a [`DcGrid`].
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct DcDevice {
    pub in_service: bool,
    pub port: DcPort,
    pub kind: DcDeviceKind,
}

impl DcDevice {
    pub const fn new(dc_bus: usize, kind: DcDeviceKind) -> Self {
        Self {
            in_service: true,
            port: DcPort::monopolar(dc_bus),
            kind,
        }
    }

    pub const fn with_port(port: DcPort, kind: DcDeviceKind) -> Self {
        Self {
            in_service: true,
            port,
            kind,
        }
    }
}

/// Pure resistive DC network (`G_dc * V - T * I = 0`) independent of any AC matrix.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct DcGrid {
    pub buses: Vec<DcBus>,
    pub lines: Vec<DcLine>,
    pub devices: Vec<DcDevice>,
}

/// Converged standalone DC-grid solution snapshot.
#[derive(Clone, Debug)]
pub struct DcGridReport {
    pub converged: bool,
    pub iterations: usize,
    pub max_residual: f64,
    /// Solved signed DC bus potentials `V_m` (kV).
    pub bus_v_kv: Vec<f64>,
    /// Net nodal current injection `I_m = (G V)_m` (kA).
    pub bus_i_inj_ka: Vec<f64>,
    /// Net nodal power `V_m * I_m` (MW).
    pub bus_p_inj_mw: Vec<f64>,
    /// Solved per-device injected current `I_dev` (kA).
    pub device_i_inj_ka: Vec<f64>,
    /// Line DC currents `I_from_to = (V_from - V_to) / R` (kA).
    pub line_i_ka: Vec<f64>,
    /// Total resistive DC network loss `sum I^2 R + sum G_sh V^2` (MW).
    pub total_loss_mw: f64,
}

impl DcGrid {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_bus(&mut self, bus: DcBus) -> usize {
        let idx = self.buses.len();
        self.buses.push(bus);
        idx
    }

    pub fn add_line(&mut self, line: DcLine) -> usize {
        let idx = self.lines.len();
        self.lines.push(line);
        idx
    }

    pub fn add_device(&mut self, device: DcDevice) -> usize {
        let idx = self.devices.len();
        self.devices.push(device);
        idx
    }

    /// Assemble the real symmetric nodal conductance matrix `G_dc` (S = kA / kV).
    pub fn build_conductance_matrix(&self) -> Result<DMatrix<f64>, String> {
        let n = self.buses.len();
        let mut g = DMatrix::<f64>::zeros(n, n);
        for (i, b) in self.buses.iter().enumerate() {
            if b.in_service && b.g_shunt_s != 0.0 {
                g[(i, i)] += b.g_shunt_s;
            }
        }
        for (idx, line) in self.lines.iter().enumerate() {
            if !line.in_service {
                continue;
            }
            if line.from_bus >= n || line.to_bus >= n {
                return Err(format!(
                    "DcLine {idx} references out-of-range bus ({}, {}) for n_dc={n}",
                    line.from_bus, line.to_bus
                ));
            }
            if line.r_ohm <= 0.0 || !line.r_ohm.is_finite() {
                return Err(format!(
                    "DcLine {idx} has non-positive or non-finite resistance {}",
                    line.r_ohm
                ));
            }
            let y = 1.0 / line.r_ohm;
            g[(line.from_bus, line.from_bus)] += y;
            g[(line.to_bus, line.to_bus)] += y;
            g[(line.from_bus, line.to_bus)] -= y;
            g[(line.to_bus, line.from_bus)] -= y;
        }
        Ok(g)
    }

    /// Compute DC line currents and total resistive DC network loss from solved bus potentials.
    pub fn line_flows_and_losses(&self, bus_v_kv: &[f64]) -> (Vec<f64>, f64) {
        let mut line_i = Vec::with_capacity(self.lines.len());
        let mut loss = 0.0;
        for line in &self.lines {
            if line.in_service && line.r_ohm > 0.0 {
                let i_ka = (bus_v_kv[line.from_bus] - bus_v_kv[line.to_bus]) / line.r_ohm;
                loss += i_ka * i_ka * line.r_ohm;
                line_i.push(i_ka);
            } else {
                line_i.push(0.0);
            }
        }
        for (b, &v) in self.buses.iter().zip(bus_v_kv.iter()) {
            if b.in_service && b.g_shunt_s != 0.0 {
                loss += b.g_shunt_s * v * v;
            }
        }
        (line_i, loss)
    }

    /// Solve a standalone pure-DC network (`G_dc * V - T * I_dev = 0`) with Box-MCP device limits.
    pub fn solve_standalone(&self, tol: f64, max_iter: usize) -> Result<DcGridReport, String> {
        let n = self.buses.len();
        if n == 0 {
            return Err("DcGrid has zero DC buses".into());
        }
        let g = self.build_conductance_matrix()?;
        let active_devs: Vec<(usize, &DcDevice)> = self
            .devices
            .iter()
            .enumerate()
            .filter(|(_, d)| d.in_service)
            .collect();
        let m = active_devs.len();
        let dim = n + m;

        // Unknown vector x = [V_0..V_{n-1}, I_dev_0..I_dev_{m-1}]
        // Signed bus potentials are preserved (e.g., +500 kV pos, 0 kV neutral, -500 kV neg).
        let mut x = DVector::<f64>::zeros(dim);
        for (i, b) in self.buses.iter().enumerate() {
            x[i] = b.v_init_kv;
        }
        for (k, (_, dev)) in active_devs.iter().enumerate() {
            dev.port.validate(n, &format!("DcDevice {k}"))?;
            let u0 = dev.port.voltage(&x.as_slice()[..n]);
            let u_scale = if u0.abs() > 1e-3 {
                u0
            } else {
                dev.port.nominal_voltage(&self.buses)
            };
            x[n + k] = match dev.kind {
                DcDeviceKind::ConstantCurrent { i_inj_ka } => i_inj_ka,
                DcDeviceKind::ConstantPower { p_inj_mw, .. } => p_inj_mw / u_scale,
                DcDeviceKind::VoltageDroop { p_ref_mw, .. } => p_ref_mw / u_scale,
                DcDeviceKind::VoltageSlack { .. } => 0.0,
            };
        }

        let mut f = DVector::<f64>::zeros(dim);
        let mut jac = DMatrix::<f64>::zeros(dim, dim);
        let mut max_res = f64::INFINITY;
        let mut iters = 0usize;

        for it in 0..max_iter {
            f.fill(0.0);
            jac.fill(0.0);

            // 1) Nodal KCL rows: (G * V)_i - (T * I_dev)_i - P_sched / V_i = 0
            for i in 0..n {
                let ui = x[i];
                let mut sum_gu = 0.0;
                for j in 0..n {
                    let gij = g[(i, j)];
                    if gij != 0.0 {
                        sum_gu += gij * x[j];
                        jac[(i, j)] += gij;
                    }
                }
                let p_sched = self.buses[i].p_sched_mw;
                if p_sched != 0.0 {
                    let u_safe = if ui.abs() < 1e-3 { 1e-3 } else { ui };
                    sum_gu -= p_sched / u_safe;
                    jac[(i, i)] += p_sched / (u_safe * u_safe);
                }
                f[i] = sum_gu;
            }

            // 2) Device constitutive Box-MCP rows via differential port U_e = V(dc_p) - V(dc_n)
            for (k, (_, dev)) in active_devs.iter().enumerate() {
                let p = dev.port.dc_p;
                let n_opt = dev.port.dc_n;
                let u = dev.port.voltage(&x.as_slice()[..n]);
                let i_dev = x[n + k];
                let u_nom = dev.port.nominal_voltage(&self.buses);

                // Incidence T_e: inject +I_dev into dc_p and -I_dev into dc_n
                f[p] -= i_dev;
                jac[(p, n + k)] -= 1.0;
                if let Some(nb) = n_opt {
                    f[nb] += i_dev;
                    jac[(nb, n + k)] += 1.0;
                }

                let row = n + k;
                let stamp_du = |jac: &mut DMatrix<f64>, val: f64| {
                    jac[(row, p)] += val;
                    if let Some(nb) = n_opt {
                        jac[(row, nb)] -= val;
                    }
                };
                match dev.kind {
                    DcDeviceKind::VoltageSlack {
                        v_set_kv,
                        i_min_ka,
                        i_max_ka,
                    } => {
                        let g_eff = g[(p, p)]
                            .abs()
                            .max(n_opt.map_or(0.0, |nb| g[(nb, nb)].abs()))
                            .max(1.0);
                        let (val, branch) =
                            mid3(i_dev - i_max_ka, g_eff * (u - v_set_kv), i_dev - i_min_ka);
                        f[row] = val;
                        match branch {
                            1 => stamp_du(&mut jac, g_eff),
                            _ => jac[(row, n + k)] = 1.0,
                        }
                    }
                    DcDeviceKind::ConstantCurrent { i_inj_ka } => {
                        f[row] = i_dev - i_inj_ka;
                        jac[(row, n + k)] = 1.0;
                    }
                    DcDeviceKind::ConstantPower {
                        p_inj_mw,
                        i_min_ka,
                        i_max_ka,
                    } => {
                        let rho = 1.0 / u_nom;
                        let res_p = rho * (u * i_dev - p_inj_mw);
                        let (val, branch) = mid3(i_dev - i_max_ka, res_p, i_dev - i_min_ka);
                        f[row] = val;
                        match branch {
                            1 => {
                                stamp_du(&mut jac, rho * i_dev);
                                jac[(row, n + k)] = rho * u;
                            }
                            _ => jac[(row, n + k)] = 1.0,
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
                        let res_p = rho * (u * i_dev - p_cmd);
                        let (val, branch) = mid3(i_dev - i_max_ka, res_p, i_dev - i_min_ka);
                        f[row] = val;
                        match branch {
                            1 => {
                                stamp_du(&mut jac, rho * (i_dev + k_droop_mw_per_kv));
                                jac[(row, n + k)] = rho * u;
                            }
                            _ => jac[(row, n + k)] = 1.0,
                        }
                    }
                }
            }

            max_res = f.amax();
            iters = it;
            if max_res <= tol {
                break;
            }
            let dx = jac
                .clone()
                .lu()
                .solve(&(-&f))
                .ok_or_else(|| format!("DcGrid Jacobian singular at iteration {it}"))?;

            // Guard differential port voltage sign on power/droop devices (never clamp neutral/neg bus!)
            let mut alpha = 1.0_f64;
            for (_, dev) in &active_devs {
                if matches!(
                    dev.kind,
                    DcDeviceKind::ConstantPower { .. } | DcDeviceKind::VoltageDroop { .. }
                ) {
                    let u = dev.port.voltage(&x.as_slice()[..n]);
                    let du = dev.port.voltage(&dx.as_slice()[..n]);
                    let floor = 0.05 * dev.port.nominal_voltage(&self.buses);
                    if u > floor && u + alpha * du < floor && du < 0.0 {
                        alpha = alpha.min(0.5 * (u - floor) / (-du));
                    }
                }
            }
            x += alpha * dx;
            iters = it + 1;
        }

        let bus_v_kv: Vec<f64> = (0..n).map(|i| x[i]).collect();
        let bus_i_inj_ka: Vec<f64> = (0..n)
            .map(|i| (0..n).map(|j| g[(i, j)] * bus_v_kv[j]).sum())
            .collect();
        let bus_p_inj_mw: Vec<f64> = (0..n).map(|i| bus_v_kv[i] * bus_i_inj_ka[i]).collect();
        let mut device_i_inj_ka = vec![0.0; self.devices.len()];
        for (k, (orig_idx, _)) in active_devs.iter().enumerate() {
            device_i_inj_ka[*orig_idx] = x[n + k];
        }
        let (line_i_ka, total_loss_mw) = self.line_flows_and_losses(&bus_v_kv);

        Ok(DcGridReport {
            converged: max_res <= tol,
            iterations: iters,
            max_residual: max_res,
            bus_v_kv,
            bus_i_inj_ka,
            bus_p_inj_mw,
            device_i_inj_ka,
            line_i_ka,
            total_loss_mw,
        })
    }
}
