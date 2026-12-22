//! RustPower v2 Data Model (`Case` / `State` / `Result`), Self-Contained Substructures,
//! Direct `Case -> KronHost` Compiler, Local EMT-Style Post-Processing, and Monte Carlo `step()`.
//!
//! Core design invariants:
//! - `Case` is 100% solver-agnostic (zero `Y_bus`, zero `orig/perm`, zero `ChildOf` / `Entity` refs).
//! - Self-contained substructures (`GsuPlant`, `StarPlant`) attach directly to their external POI
//!   `TargetBus(i64)` without polluting the host `Case` with fake internal buses.
//! - `SubstructurePolicy::DualKron` compiles substructures into Channel A condensation;
//!   `SubstructurePolicy::FlattenAll` expands them into flat internal buses & branches as an exact
//!   ground-truth Oracle.
//! - Every simulation is a pure state transition `(Case, State_t) -> (State_{t+1}, Result_t)`,
//!   enabling zero-recompile (`compile_generation == 1`, `symbolic_builds == 1`) Monte Carlo forking.

use std::collections::HashMap;
use std::time::Instant;

use bevy_app::{App, Plugin};
use bevy_ecs::prelude::*;
use bevy_ecs::system::RunSystemOnce;
use nalgebra_sparse::{CooMatrix, CscMatrix};
use num_complex::Complex64;
use serde::{Deserialize, Serialize};

use crate::{
    basic::{
        ecs::{
            elements::{
                line::line_systems::setup_line_systems, shunt::shunt_systems::setup_shunt_systems,
                topology::prepare_topology, trans::trans_systems::*, *,
            },
            powerflow::systems::create_y_bus,
        },
        solver::Solve,
    },
    qlim::kernels::{LocalPvMode, RemoteMode},
};

use super::{
    constraint_world::*, contract::*, global_native::*, host::*, math::*, plugins::*, subdomain::*,
};

// ============================================================================
// 1. Stable POD Keys & v2 Case Components (Zero Entity Refs, Zero Y_bus)
// ============================================================================

/// Stable 64-bit asset identifier for non-bus entities (`GsuPlant`, `StarPlant`, `Vsc`, `Storage`,
/// `DistributedSlackCase`, `CoordinatedRvcCase`) enabling cross-file `Case / State / Result` joins.
#[derive(Component, Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ElementId(pub u64);

/// Physical 2-port `pi`-model branch parameters (system per-unit) coupling an internal generator
/// bar `g` (port 0) to an external host POI bus `s` (port 1).
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct GsuBranch {
    pub y_gg: Complex64,
    pub y_gs: Complex64,
    pub y_sg: Complex64,
    pub y_ss: Complex64,
    /// Optional rated apparent power (MVA) for local loading-percent engineering post-processing.
    pub sn_mva: f64,
}

impl GsuBranch {
    /// Construct a symmetric `pi`-model series impedance `r_pu + j x_pu` with optional tap/shift
    /// on the generator side (`g`) and shunt admittances (`g_shunt + j b_shunt`).
    pub fn from_series_pu(
        r_pu: f64,
        x_pu: f64,
        b_shunt_pu: f64,
        tap_ratio: f64,
        shift_rad: f64,
        sn_mva: f64,
    ) -> Self {
        let y_ser = Complex64::new(1.0, 0.0) / Complex64::new(r_pu, x_pu);
        let y_sh = Complex64::new(0.0, 0.5 * b_shunt_pu);
        let a = Complex64::from_polar(tap_ratio.max(1e-6), shift_rad);
        let a_conj = a.conj();
        let a_sq = a.norm_sqr();
        Self {
            y_gg: (y_ser + y_sh) / a_sq,
            y_gs: -y_ser / a_conj,
            y_sg: -y_ser / a,
            y_ss: y_ser + y_sh,
            sn_mva,
        }
    }

    /// Construct directly from an existing [`TransformerDevice`] reusing `closed_transformer_patch`.
    /// `gen_on_hv == true` means port `0` (generator side `g`) is the transformer HV (`FromBus`) side.
    pub fn from_transformer_device(dev: &TransformerDevice, sbase: f64, gen_on_hv: bool) -> Self {
        let z_base = (dev.vn_lv_kv * dev.vn_lv_kv) / sbase;
        let p = closed_transformer_patch(dev).scale(z_base);
        if gen_on_hv {
            Self {
                y_gg: p[(0, 0)],
                y_gs: p[(0, 1)],
                y_sg: p[(1, 0)],
                y_ss: p[(1, 1)],
                sn_mva: dev.sn_mva * (dev.parallel as f64),
            }
        } else {
            Self {
                y_gg: p[(1, 1)],
                y_gs: p[(1, 0)],
                y_sg: p[(0, 1)],
                y_ss: p[(0, 0)],
                sn_mva: dev.sn_mva * (dev.parallel as f64),
            }
        }
    }

    #[inline]
    pub fn to_two_port_admittance(&self) -> TwoPortAdmittance {
        TwoPortAdmittance {
            y_gg: self.y_gg,
            y_gs: self.y_gs,
            y_sg: self.y_sg,
            y_ss: self.y_ss,
        }
    }
}

/// Self-contained 1-port GSU generator substructure attached to a host POI `TargetBus(i64)`.
///
/// Zero fake internal generator buses in the host `Case` World. Compiles to:
/// - Channel A [`TerminalUnitSpec`] under [`SubstructurePolicy::DualKron`] (zero fill-in), or
/// - An expanded internal `DynamicNode` bus + GSU branch under [`SubstructurePolicy::FlattenAll`].
#[derive(Component, Clone, Copy, Debug, Serialize, Deserialize)]
pub struct GsuPlant {
    pub in_service: bool,
    pub branch: GsuBranch,
    pub p_spec_pu: f64,
    pub q_fixed_pu: f64,
    pub v_set_pu: f64,
    pub q_min_pu: f64,
    pub q_max_pu: f64,
    pub enforce_limits: bool,
}

/// One generator unit inside a multi-unit [`StarPlant`] behind its own GSU branch.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct StarPlantUnit {
    pub branch: GsuBranch,
    pub p_spec_pu: f64,
    pub q_fixed_pu: f64,
    pub alpha: f64,
    pub q0_pu: f64,
    pub q_min_pu: f64,
    pub q_max_pu: f64,
}

impl StarPlantUnit {
    #[inline]
    pub fn q_at_lambda(&self, lam: f64, enforce: bool) -> (f64, bool) {
        let raw = self.q0_pu + self.alpha * lam;
        if !enforce {
            (raw, false)
        } else if raw > self.q_max_pu {
            (self.q_max_pu, true)
        } else if raw < self.q_min_pu {
            (self.q_min_pu, true)
        } else {
            (raw, false)
        }
    }
}

/// Self-contained 1-port multi-unit GSU power plant regulating its external POI bus voltage
/// `|V_POI| = v_set_pu` via coordinated reactive sharing `Q_k = clip(q0_k + alpha_k * lambda)`.
///
/// Works identically in On-Demand Schur and Native 5-Segment Global (zero `BorderTable` in Global),
/// and expands cleanly into `m` internal buses + `CoordinatedRvc` under `FlattenAll`.
#[derive(Component, Clone, Debug, Serialize, Deserialize)]
pub struct StarPlant {
    pub in_service: bool,
    pub v_set_pu: f64,
    pub enforce_limits: bool,
    pub units: Vec<StarPlantUnit>,
}

/// BusID-addressed member of a v2 `Case` cross-bus coordination constraint.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct CoordMemberCase {
    pub bus: i64,
    pub weight: f64,
    pub base_pu: f64,
    pub min_pu: f64,
    pub max_pu: f64,
}

/// Solver-agnostic v2 `Case` component for multi-unit distributed slack (addressed by `BusID(i64)`).
#[derive(Component, Clone, Debug, Serialize, Deserialize)]
pub struct DistributedSlackCase {
    pub sensor_bus: i64,
    pub target_va_rad: f64,
    pub enforce_limits: bool,
    pub members: Vec<CoordMemberCase>,
}

/// Solver-agnostic v2 `Case` component for multi-unit coordinated RVC (addressed by `BusID(i64)`).
#[derive(Component, Clone, Debug, Serialize, Deserialize)]
pub struct CoordinatedRvcCase {
    pub sensor_bus: i64,
    pub target_vm_pu: f64,
    pub enforce_limits: bool,
    pub members: Vec<CoordMemberCase>,
}

/// Marker tagging `TerminalUnitSpec` entities compiled from v2 [`GsuPlant`] entities.
#[derive(Component, Clone, Copy, Debug, Default)]
pub struct CompiledGsuPlant;

/// Policy chosen by the **Solver** (never stored in `Case`) for handling self-contained substructures.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SubstructurePolicy {
    /// Condense self-contained substructures inward into Channel A (default high-performance path).
    #[default]
    DualKron,
    /// Expand every self-contained substructure into flat internal buses & branches (ground-truth Oracle).
    FlattenAll,
}

// ============================================================================
// 2. v2 State Tier (Forkable Monte Carlo / QSTS / Warm-Start State)
// ============================================================================

#[derive(Component, Clone, Copy, Debug, Serialize, Deserialize)]
pub struct VBusState {
    pub bus: i64,
    pub v_pu: Complex64,
}

#[derive(Component, Clone, Copy, Debug, Serialize, Deserialize)]
pub struct CoordState {
    pub id: u64,
    pub rho: f64,
}

#[derive(Component, Clone, Copy, Debug, Serialize, Deserialize)]
pub struct StorageSoc {
    pub id: u64,
    pub soc: f64,
}

#[derive(Component, Clone, Copy, Debug, Serialize, Deserialize)]
pub struct VscInternalState {
    pub id: u64,
    pub v_c: Complex64,
    pub lambda_q: f64,
    pub mu: [f64; 3],
}

#[derive(Component, Clone, Copy, Debug, Serialize, Deserialize)]
pub struct InjectionOverride {
    pub bus: i64,
    pub delta_s_pu: Complex64,
}

#[derive(Component, Clone, Copy, Debug, Serialize, Deserialize)]
pub struct SetpointOverride {
    pub bus: i64,
    pub target_vm_pu: Option<f64>,
    pub target_va_rad: Option<f64>,
}

#[derive(Component, Clone, Copy, Debug, Serialize, Deserialize)]
pub struct QLimitOverride {
    pub bus: i64,
    pub min_pu: f64,
    pub max_pu: f64,
    pub enforce_limits: bool,
}

/// Lightweight, cheaply cloneable v2 `State` snapshot for Monte Carlo forking, QSTS stepping,
/// and warm-start handoff (`(Case, SimState) -> (SimState, SimResult)`).
///
/// Contains **ZERO `Y_bus`**, **ZERO `Case` topology**, and **ZERO read-only `Result` reports**.
#[derive(Clone, Debug, Default)]
pub struct SimState {
    pub bus_voltages: Vec<VBusState>,
    pub coord_values: Vec<CoordState>,
    pub storage_socs: Vec<StorageSoc>,
    pub vsc_states: Vec<VscInternalState>,
    pub injection_overrides: Vec<InjectionOverride>,
    pub setpoint_overrides: Vec<SetpointOverride>,
    pub qlimit_overrides: Vec<QLimitOverride>,
    /// Optional recursive child-subdomain states keyed by subdomain [`ElementId`] (`u64`).
    pub subgrids: Vec<(u64, SimState)>,
}

impl SimState {
    /// Materialize this `SimState` into a clean ECS `World` for 3-tier `bevy_archive` persistence.
    pub fn to_world(&self) -> World {
        let mut world = World::new();
        for &v in &self.bus_voltages {
            world.spawn(v);
        }
        for &c in &self.coord_values {
            world.spawn(c);
        }
        for &s in &self.storage_socs {
            world.spawn(s);
        }
        for &v in &self.vsc_states {
            world.spawn(v);
        }
        for &o in &self.injection_overrides {
            world.spawn(o);
        }
        for &o in &self.setpoint_overrides {
            world.spawn(o);
        }
        for &o in &self.qlimit_overrides {
            world.spawn(o);
        }
        world
    }

    /// Reconstruct a `SimState` from a deserialized `v2_state_reg` ECS `World`.
    pub fn from_world(world: &mut World) -> Self {
        let mut s = Self::default();
        s.bus_voltages = world.query::<&VBusState>().iter(world).copied().collect();
        s.bus_voltages.sort_by_key(|x| x.bus);
        s.coord_values = world.query::<&CoordState>().iter(world).copied().collect();
        s.coord_values.sort_by_key(|x| x.id);
        s.storage_socs = world.query::<&StorageSoc>().iter(world).copied().collect();
        s.storage_socs.sort_by_key(|x| x.id);
        s.vsc_states = world
            .query::<&VscInternalState>()
            .iter(world)
            .copied()
            .collect();
        s.vsc_states.sort_by_key(|x| x.id);
        s.injection_overrides = world
            .query::<&InjectionOverride>()
            .iter(world)
            .copied()
            .collect();
        s.injection_overrides.sort_by_key(|x| x.bus);
        s.setpoint_overrides = world
            .query::<&SetpointOverride>()
            .iter(world)
            .copied()
            .collect();
        s.setpoint_overrides.sort_by_key(|x| x.bus);
        s.qlimit_overrides = world
            .query::<&QLimitOverride>()
            .iter(world)
            .copied()
            .collect();
        s.qlimit_overrides.sort_by_key(|x| x.bus);
        s
    }

    /// Add or overwrite an incremental power injection delta `delta_s_pu` on host bus `bus`.
    pub fn set_injection_delta(&mut self, bus: i64, delta_s_pu: Complex64) {
        if let Some(e) = self.injection_overrides.iter_mut().find(|x| x.bus == bus) {
            e.delta_s_pu = delta_s_pu;
        } else {
            self.injection_overrides
                .push(InjectionOverride { bus, delta_s_pu });
        }
    }

    /// Add or overwrite a voltage/angle setpoint override on host bus `bus`.
    pub fn set_setpoint(
        &mut self,
        bus: i64,
        target_vm_pu: Option<f64>,
        target_va_rad: Option<f64>,
    ) {
        if let Some(e) = self.setpoint_overrides.iter_mut().find(|x| x.bus == bus) {
            e.target_vm_pu = target_vm_pu;
            e.target_va_rad = target_va_rad;
        } else {
            self.setpoint_overrides.push(SetpointOverride {
                bus,
                target_vm_pu,
                target_va_rad,
            });
        }
    }

    /// Add or overwrite a reactive-limit override on host bus `bus`.
    pub fn set_qlimit(&mut self, bus: i64, min_pu: f64, max_pu: f64, enforce_limits: bool) {
        if let Some(e) = self.qlimit_overrides.iter_mut().find(|x| x.bus == bus) {
            e.min_pu = min_pu;
            e.max_pu = max_pu;
            e.enforce_limits = enforce_limits;
        } else {
            self.qlimit_overrides.push(QLimitOverride {
                bus,
                min_pu,
                max_pu,
                enforce_limits,
            });
        }
    }

    /// Set storage SoC for asset `id`.
    pub fn set_storage_soc(&mut self, id: u64, soc: f64) {
        if let Some(e) = self.storage_socs.iter_mut().find(|x| x.id == id) {
            e.soc = soc;
        } else {
            self.storage_socs.push(StorageSoc { id, soc });
        }
    }

    /// Return a mutable reference to the nested [`SimState`] for subdomain `id` (creating if absent).
    pub fn subgrid_mut(&mut self, id: u64) -> &mut SimState {
        if let Some(pos) = self.subgrids.iter().position(|(sid, _)| *sid == id) {
            &mut self.subgrids[pos].1
        } else {
            self.subgrids.push((id, SimState::default()));
            let last = self.subgrids.len() - 1;
            &mut self.subgrids[last].1
        }
    }
}

// ============================================================================
// 3. v2 Result Tier (Read-Only Columnar & Local EMT-Style Substructure Outputs)
// ============================================================================

#[derive(Component, Clone, Copy, Debug, Serialize, Deserialize)]
pub struct BusConstraintResult {
    pub bus: i64,
    pub v_pu: Complex64,
    pub s_net_pu: Complex64,
    pub p_react_pu: f64,
    pub q_react_pu: f64,
    /// `0 = Pq, 1 = Pv, 2 = QMin, 3 = QMax`.
    pub q_status: u8,
}

#[derive(Component, Clone, Copy, Debug, Serialize, Deserialize)]
pub struct CoordResult {
    pub id: u64,
    pub rho: f64,
}

#[derive(Component, Clone, Copy, Debug, Serialize, Deserialize)]
pub struct VscResult {
    pub id: u64,
    pub bus: i64,
    pub p_ac_mw: f64,
    pub q_ac_mvar: f64,
    pub p_dc_mw: f64,
    pub p_loss_mw: f64,
    pub i_mag_pu: f64,
    pub e_mag_pu: f64,
    pub limit_flags: VscLimitFlags,
}

#[derive(Component, Clone, Copy, Debug, Serialize, Deserialize)]
pub struct StorageResult {
    pub id: u64,
    pub bus: i64,
    pub p_abs_mw: f64,
    pub q_abs_mvar: f64,
    pub soc_end: f64,
    pub limit_status: StorageLimitStatus,
}

/// EMT-unified local port metering computed directly by each self-contained substructure.
#[derive(Component, Clone, Copy, Debug, Serialize, Deserialize)]
pub struct SubstructurePortResult {
    pub id: u64,
    pub port_bus: i64,
    /// Active power injected **into** the host grid at the POI port (MW).
    pub p_mw: f64,
    /// Reactive power injected **into** the host grid at the POI port (MVAr).
    pub q_mvar: f64,
    pub s_mva: f64,
    pub vm_pu: f64,
    pub va_deg: f64,
    pub power_factor: f64,
}

/// EMT-unified local station/plant engineering summary computed directly inside each substructure.
#[derive(Component, Clone, Copy, Debug, Serialize, Deserialize)]
pub struct SubstructureSummaryResult {
    pub id: u64,
    pub poi_bus: i64,
    pub p_net_mw: f64,
    pub q_net_mvar: f64,
    pub p_loss_internal_mw: f64,
    pub q_loss_internal_mvar: f64,
    pub q_headroom_up_mvar: f64,
    pub q_headroom_down_mvar: f64,
    pub saturated_units: u32,
    pub unit_count: u32,
}

#[derive(Resource, Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct SolveDiagnostics {
    pub converged: bool,
    pub iterations: u64,
    pub max_mismatch: f64,
    pub k_max: u64,
    pub symbolic_builds: u64,
    pub elapsed_ms: f64,
}

/// Read-only converged simulation outputs ready for Arrow/Parquet export & analytics.
#[derive(Clone, Debug, Default)]
pub struct SimResult {
    pub status: SubdomainStatus,
    pub diagnostics: SolveDiagnostics,
    pub buses: Vec<BusConstraintResult>,
    pub coords: Vec<CoordResult>,
    pub vscs: Vec<VscResult>,
    pub storages: Vec<StorageResult>,
    pub substructure_ports: Vec<SubstructurePortResult>,
    pub substructure_summaries: Vec<SubstructureSummaryResult>,
    pub trafos3w: Vec<Trafo3WResult>,
    pub tie_flows: Vec<TieFlowResult>,
    /// Recursive converged outputs of attached child subdomains keyed by [`ElementId`] (`u64`).
    pub subgrids: Vec<(u64, SimResult)>,
}

impl SimResult {
    pub fn to_world(&self) -> World {
        let mut world = World::new();
        world.insert_resource(self.diagnostics);
        for &b in &self.buses {
            world.spawn(b);
        }
        for &c in &self.coords {
            world.spawn(c);
        }
        for &v in &self.vscs {
            world.spawn(v);
        }
        for &s in &self.storages {
            world.spawn(s);
        }
        for &p in &self.substructure_ports {
            world.spawn(p);
        }
        for &s in &self.substructure_summaries {
            world.spawn(s);
        }
        for &t in &self.trafos3w {
            world.spawn(t);
        }
        world
    }

    pub fn from_world(world: &mut World) -> Self {
        let mut r = Self::default();
        if let Some(d) = world.get_resource::<SolveDiagnostics>() {
            r.diagnostics = *d;
        }
        r.buses = world
            .query::<&BusConstraintResult>()
            .iter(world)
            .copied()
            .collect();
        r.buses.sort_by_key(|x| x.bus);
        r.coords = world.query::<&CoordResult>().iter(world).copied().collect();
        r.coords.sort_by_key(|x| x.id);
        r.vscs = world.query::<&VscResult>().iter(world).copied().collect();
        r.vscs.sort_by_key(|x| x.id);
        r.storages = world
            .query::<&StorageResult>()
            .iter(world)
            .copied()
            .collect();
        r.storages.sort_by_key(|x| x.id);
        r.substructure_ports = world
            .query::<&SubstructurePortResult>()
            .iter(world)
            .copied()
            .collect();
        r.substructure_ports.sort_by_key(|x| (x.id, x.port_bus));
        r.substructure_summaries = world
            .query::<&SubstructureSummaryResult>()
            .iter(world)
            .copied()
            .collect();
        r.substructure_summaries.sort_by_key(|x| x.id);
        r.trafos3w = world
            .query::<&Trafo3WResult>()
            .iter(world)
            .copied()
            .collect();
        r.trafos3w.sort_by_key(|x| (x.id, x.bus1, x.bus2, x.bus3));
        r
    }

    pub fn bus_voltage(&self, bus_id: i64) -> Option<Complex64> {
        self.buses
            .binary_search_by_key(&bus_id, |b| b.bus)
            .ok()
            .map(|i| self.buses[i].v_pu)
    }

    /// Look up the converged nested [`SimResult`] for child subdomain `id`.
    pub fn subgrid(&self, id: u64) -> Option<&SimResult> {
        self.subgrids
            .iter()
            .find(|(sid, _)| *sid == id)
            .map(|(_, r)| r)
    }
}

// ============================================================================
// 4. StarPlantPlugin (Exact Local 1-Port Condensation for Multi-Unit GSU Plants)
// ============================================================================

/// Runtime state of one unit inside a [`StarPlantState`].
#[derive(Clone, Copy, Debug)]
pub struct StarPlantUnitState {
    pub v_g: Complex64,
    pub q_gen_pu: f64,
    pub saturated: bool,
}

/// Mutable runtime state of a [`StarPlant`] entity inside [`KronHost`].
#[derive(Component, Clone, Debug)]
pub struct StarPlantState {
    pub lambda: f64,
    pub(crate) mode: RemoteMode,
    pub(crate) border_handle: Option<BorderHandle>,
    pub(crate) custom_slot: Option<usize>,
    pub(crate) u_lambda_port: [f64; 2],
    pub units: Vec<StarPlantUnitState>,
}

impl StarPlantState {
    pub fn from_plant(plant: &StarPlant) -> Self {
        Self {
            lambda: 0.0,
            mode: RemoteMode::Regulating,
            border_handle: None,
            custom_slot: None,
            u_lambda_port: [0.0, 0.0],
            units: plant
                .units
                .iter()
                .map(|_| StarPlantUnitState {
                    v_g: Complex64::from_polar(plant.v_set_pu.max(0.5), 0.0),
                    q_gen_pu: 0.0,
                    saturated: false,
                })
                .collect(),
        }
    }
}

/// Plugin enabling self-contained 1-port [`StarPlant`] entities across BOTH On-Demand Schur and
/// Native 5-Segment Global (zero `BorderTable` in Global; exact 2x2 unit Schur condensation).
#[derive(Default)]
pub struct StarPlantPlugin;

impl Plugin for StarPlantPlugin {
    fn build(&self, app: &mut App) {
        crate::kron_ecs::nonsmooth_cpf::events::star_events(app);
        if !app.is_plugin_added::<ConstraintSchedulePlugin>() {
            app.add_plugins(ConstraintSchedulePlugin);
        }
        app.add_systems(
            SolverValidate,
            claim_star_plant_dofs_system.in_set(ValidateSet::ClaimDofs),
        );
        app.add_systems(SolverReset, star_plant_reset_system);
        register_checkpoint_component::<StarPlantState>(app);
        app.add_systems(
            SolverCompile,
            reserve_star_plant_borders_system
                .in_set(CompileSet::ReserveBorders)
                .run_if(not(is_native_global)),
        );
        app.add_systems(
            SolverPre,
            (
                star_plant_eval_system.in_set(PreSet::EvalDevices),
                star_plant_emit_border_system
                    .in_set(PreSet::EmitBorders)
                    .run_if(not(is_native_global)),
            ),
        );
        app.add_systems(
            SolverPost,
            star_plant_post_update_system.in_set(PostSet::ApplyUpdates),
        );
    }
}

fn claim_star_plant_dofs_system(
    mut state: ResMut<HostState>,
    mut dof: ResMut<DofOwnershipTable>,
    q: Query<(Option<&HostOrigBus>, &PowerPort, &StarPlant)>,
) {
    if state.last_error.is_some() {
        return;
    }
    for (orig, port, plant) in &q {
        if !plant.in_service {
            continue;
        }
        let b = if dof.subworld_mode {
            orig.map_or(port.bus, |o| o.0)
        } else {
            port.bus
        };
        if dof.has(
            b,
            DofOwnershipTable::VM_ROW | DofOwnershipTable::Q_COL | DofOwnershipTable::HARD_Q,
        ) {
            state.last_error = Some(format!(
                "ConflictingReactiveOwnership: StarPlant on bus {b} collides with existing voltage/reactive control"
            ));
            return;
        }
        dof.set(b, DofOwnershipTable::VM_ROW | DofOwnershipTable::Q_COL);
    }
}

fn star_plant_reset_system(mut q: Query<(&StarPlant, &mut StarPlantState)>) {
    for (plant, mut st) in &mut q {
        *st = StarPlantState::from_plant(plant);
    }
}

fn reserve_star_plant_borders_system(
    grid: Res<HostGrid>,
    state: Res<HostState>,
    mut reg: ResMut<CustomBorderRegistry>,
    mut q: Query<(&PowerPort, &StarPlant, &mut StarPlantState)>,
) {
    if state.last_error.is_some() {
        return;
    }
    let n_active = grid.n_active();
    let npq = grid.npq;
    for (port, plant, mut st) in &mut q {
        if !plant.in_service {
            st.custom_slot = None;
            continue;
        }
        let s = port.bus;
        let mut u_rows = Vec::new();
        if s < n_active {
            u_rows.push(s);
        }
        if s < npq {
            u_rows.push(n_active + s);
        }
        let mut w_cols = Vec::new();
        let mut c_vm_buses = Vec::new();
        if s < npq {
            w_cols.push(n_active + s);
        } else {
            c_vm_buses.push(s);
        }
        st.custom_slot = Some(reg.push(u_rows, w_cols, c_vm_buses));
    }
}

/// Solve one 2x2 internal GSU unit `(P_g(v_g, v_s) = p_spec, Q_g(v_g, v_s) = q_spec)` via exact
/// local Newton iterations, returning `(v_g, s_s_port, dj_port_2x2, u_lambda_2, db_alpha_2)`.
#[allow(clippy::too_many_arguments)]
fn solve_star_unit_local(
    adm: TwoPortAdmittance,
    v_s: Complex64,
    vm_s: f64,
    inv_vs: f64,
    p_spec: f64,
    q_spec: f64,
    p_dir_base: f64,
    q_dir_base: f64,
    alpha_eff: f64,
    v_g_guess: Complex64,
) -> Result<(Complex64, Complex64, [[f64; 2]; 2], [f64; 2], [f64; 2]), String> {
    let mut v_a = v_g_guess.arg();
    let mut v_m = v_g_guess.norm().max(0.2);
    let mut v_g = Complex64::from_polar(v_m, v_a);

    for _ in 0..16 {
        let lin = adm.linearize(v_g, v_m, 1.0 / v_m, v_s, vm_s, inv_vs);
        let fp = lin.s_g.re - p_spec;
        let fq = lin.s_g.im - q_spec;
        if fp.abs().max(fq.abs()) < 1e-13 {
            break;
        }
        let det = lin.j_gg[0][0] * lin.j_gg[1][1] - lin.j_gg[0][1] * lin.j_gg[1][0];
        if !det.is_finite() || det.abs() <= MIN_PIVOT {
            return Err("StarPlant unit local GSU Jacobian became singular (local fold)".into());
        }
        let inv_jgg = invert_2x2(lin.j_gg);
        let dx = mat2_vec(inv_jgg, [fp, fq]);
        let mut damp = 1.0_f64;
        if v_m - damp * dx[1] < 0.1 {
            damp = ((v_m - 0.1) / dx[1].max(1e-12)).clamp(0.05, 1.0);
        }
        v_a -= damp * dx[0];
        v_m -= damp * dx[1];
        if !v_a.is_finite() || !v_m.is_finite() {
            return Err("StarPlant unit local GSU state became non-finite".into());
        }
        v_g = Complex64::from_polar(v_m, v_a);
    }

    let lin = adm.linearize(v_g, v_m, 1.0 / v_m, v_s, vm_s, inv_vs);
    let final_res = (lin.s_g.re - p_spec).abs().max((lin.s_g.im - q_spec).abs());
    let det = lin.j_gg[0][0] * lin.j_gg[1][1] - lin.j_gg[0][1] * lin.j_gg[1][0];
    if !final_res.is_finite() || final_res > 1e-6 || !det.is_finite() || det.abs() <= MIN_PIVOT {
        return Err(format!(
            "StarPlant unit local GSU solve did not converge (res={final_res:.3e})"
        ));
    }
    let inv_jgg = invert_2x2(lin.j_gg);
    let l_gs = mat2_mul(inv_jgg, lin.j_gs);
    let corr = mat2_mul(lin.j_sg, l_gs);
    let dj = [
        [
            lin.j_ss_dir[0][0] - corr[0][0],
            lin.j_ss_dir[0][1] - corr[0][1],
        ],
        [
            lin.j_ss_dir[1][0] - corr[1][0],
            lin.j_ss_dir[1][1] - corr[1][1],
        ],
    ];
    let u_lam = if alpha_eff != 0.0 {
        let dv_dlam = mat2_vec(inv_jgg, [0.0, alpha_eff]);
        mat2_vec(lin.j_sg, dv_dlam)
    } else {
        [0.0, 0.0]
    };
    let db = if p_dir_base != 0.0 || q_dir_base != 0.0 {
        let dv_dalpha = mat2_vec(inv_jgg, [p_dir_base, q_dir_base]);
        mat2_vec(lin.j_sg, dv_dalpha)
    } else {
        [0.0, 0.0]
    };
    Ok((v_g, lin.s_s, dj, u_lam, db))
}

#[allow(clippy::too_many_arguments)]
fn star_plant_eval_system(
    grid: Res<HostGrid>,
    cfg: Res<QlimControlConfig>,
    cpf: Option<Res<super::cpf_adapter::CpfBorderState>>,
    inbound: Option<Res<super::subdomain::SubdomainInboundFrame>>,
    native: Option<Res<NativeGlobalWorkspace>>,
    mut state: ResMut<HostState>,
    mut q: Query<(
        Option<&PermIdx>,
        &PowerPort,
        &StarPlant,
        &mut StarPlantState,
        &mut PortStamp,
    )>,
) {
    if state.last_error.is_some() {
        return;
    }
    let is_native = native.is_some();
    let iter = state.iter;
    let cpf_active = cpf
        .as_ref()
        .is_some_and(|c| !matches!(c.mode, super::cpf_adapter::CpfPortMode::FixedLoading))
        || inbound.as_ref().is_some_and(|ib| ib.track_dalpha);
    let active_pass = iter >= 1 || cfg.purpose.is_frozen_branch() || cpf_active;
    let alpha_load = state.loading_alpha;

    for (perm, port, plant, mut st, mut stamp) in &mut q {
        if !plant.in_service || port.bus >= grid.n_host {
            *stamp = PortStamp::ZERO;
            st.u_lambda_port = [0.0, 0.0];
            continue;
        }
        let s = port.bus;
        if is_native
            && let Some(p) = perm
            && grid.is_aux_perm(p.0)
        {
            st.lambda = state.z[p.0 - grid.n_host];
        }
        if plant.enforce_limits && !active_pass {
            state.force_continue = true;
        }
        let enforce = plant.enforce_limits && active_pass;

        let mut lam_min = f64::INFINITY;
        let mut lam_max = f64::NEG_INFINITY;
        let mut any_unsat = false;
        for u in &plant.units {
            if u.alpha.abs() > 1e-15 {
                let lo = (u.q_min_pu - u.q0_pu) / u.alpha;
                let hi = (u.q_max_pu - u.q0_pu) / u.alpha;
                lam_min = lam_min.min(lo.min(hi));
                lam_max = lam_max.max(lo.max(hi));
            }
            let (_, sat) = u.q_at_lambda(st.lambda, enforce);
            if !sat {
                any_unsat = true;
            }
        }
        use crate::qlim::kernels::BoxBranch;
        let mut branch = match st.mode {
            RemoteMode::Regulating => BoxBranch::Interior,
            RemoteMode::AtMin => BoxBranch::Lower,
            RemoteMode::AtMax => BoxBranch::Upper,
        };
        let (regulating, lam_lim) = cfg.select_box(
            &mut branch,
            st.lambda,
            state.v_m[s],
            plant.v_set_pu,
            lam_min,
            lam_max,
            cfg.gamma(diag_abs_b(&grid, s)),
            enforce,
        );
        let active = regulating && (any_unsat || cfg.purpose.is_frozen_branch());
        if cfg.purpose.allows_reclassify() {
            st.mode = match branch {
                BoxBranch::Interior if active => RemoteMode::Regulating,
                BoxBranch::Lower => RemoteMode::AtMin,
                _ => RemoteMode::AtMax,
            };
            if !active && lam_lim.is_finite() {
                st.lambda = lam_lim;
                if is_native
                    && let Some(p) = perm
                    && grid.is_aux_perm(p.0)
                {
                    state.z[p.0 - grid.n_host] = lam_lim;
                }
            }
        }

        let v_s = state.v[s];
        let vm_s = state.v_m[s];
        let inv_vs = state.inv_vmag[s];
        let mut s_tot = Complex64::new(0.0, 0.0);
        let mut dj_tot = [[0.0; 2]; 2];
        let mut u_tot = [0.0; 2];
        let mut db_tot = [0.0; 2];
        if st.units.len() != plant.units.len() {
            st.units = StarPlantState::from_plant(plant).units;
        }
        for (idx, u) in plant.units.iter().enumerate() {
            let (q_gen, sat_strict) = if cfg.purpose.is_frozen_branch() {
                let prev = st.units[idx];
                if prev.saturated {
                    (prev.q_gen_pu, true)
                } else {
                    (u.q0_pu + u.alpha * st.lambda, false)
                }
            } else {
                u.q_at_lambda(st.lambda, enforce)
            };
            let raw_q = u.q0_pu + u.alpha * st.lambda;
            let at_bound = enforce
                && ((u.q_max_pu.is_finite() && raw_q >= u.q_max_pu - 1e-11)
                    || (u.q_min_pu.is_finite() && raw_q <= u.q_min_pu + 1e-11));
            let alpha_eff = if active && !sat_strict { u.alpha } else { 0.0 };
            let (v_g, s_s, dj, u_lam, db) = match solve_star_unit_local(
                u.branch.to_two_port_admittance(),
                v_s,
                vm_s,
                inv_vs,
                alpha_load * u.p_spec_pu,
                alpha_load * u.q_fixed_pu + q_gen,
                u.p_spec_pu,
                u.q_fixed_pu,
                alpha_eff,
                st.units[idx].v_g,
            ) {
                Ok(res) => res,
                Err(err) => {
                    *stamp = PortStamp::ZERO;
                    state.last_error = Some(err);
                    return;
                }
            };
            st.units[idx].v_g = v_g;
            st.units[idx].q_gen_pu = q_gen;
            st.units[idx].saturated = sat_strict || (!active && at_bound);
            s_tot += s_s;
            dj_tot[0][0] += dj[0][0];
            dj_tot[0][1] += dj[0][1];
            dj_tot[1][0] += dj[1][0];
            dj_tot[1][1] += dj[1][1];
            u_tot[0] += u_lam[0];
            u_tot[1] += u_lam[1];
            db_tot[0] += db[0];
            db_tot[1] += db[1];
        }
        stamp.s_port = s_tot;
        stamp.dj = dj_tot;
        stamp.df = [0.0, 0.0];
        stamp.db = db_tot;
        st.u_lambda_port = u_tot;
    }
}

fn star_plant_emit_border_system(
    grid: Res<HostGrid>,
    mut border: ResMut<BorderTable>,
    mut state: ResMut<HostState>,
    mut q: Query<(&PowerPort, &StarPlant, &mut StarPlantState)>,
) {
    let n_active = grid.n_active();
    let npq = grid.npq;
    let mut extra = 0.0_f64;

    for (port, plant, mut st) in &mut q {
        if !plant.in_service {
            st.border_handle = None;
            continue;
        }
        let s = port.bus;
        if st.mode != RemoteMode::Regulating {
            st.border_handle = None;
            continue;
        }
        let handle = border.alloc_custom_port(st.custom_slot.unwrap_or(0));
        st.border_handle = Some(handle);
        let (bp, perm_to_vm) = border.port_mut_with_vm_map(handle);
        if s < n_active {
            bp.u_col.push((s, st.u_lambda_port[0]));
        }
        if s < npq {
            bp.u_col.push((n_active + s, st.u_lambda_port[1]));
            bp.w_row.push((n_active + s, 1.0));
        } else if perm_to_vm[s] != usize::MAX {
            bp.c_row.push((perm_to_vm[s], 1.0));
        }
        bp.phi = state.v_m[s] - plant.v_set_pu;
        extra = extra.max(bp.phi.abs());
    }
    state.extra_mismatch = state.extra_mismatch.max(extra);
}

fn star_plant_post_update_system(
    events: Option<Res<super::EventTable>>,
    grid: Res<HostGrid>,
    state: Res<HostState>,
    mut q: Query<(Entity, Option<&PermIdx>, &mut StarPlantState)>,
) {
    if !state.is_step_apply_mode() {
        return;
    }
    let damp = state.damping;
    for (entity, perm_idx, mut st) in &mut q {
        if let Some((_, step)) = events
            .as_ref()
            .and_then(|t| t.recovery.iter().find(|(id, _)| id.entity == entity))
        {
            st.lambda += damp * step[0];
        }
        if let Some(h) = st.border_handle {
            st.lambda += damp * state.du[h.0];
        } else if let Some(p) = perm_idx
            && grid.is_aux_perm(p.0)
            && state.dz.len() == grid.n_aux
        {
            st.lambda += damp * state.dz[p.0 - grid.n_host];
        }
    }
}

// ============================================================================
// 5. Direct `v2 Case -> KronHost` Compiler & Monte Carlo `step()` API
// ============================================================================

/// Lightweight mapping resource installed on v2-compiled [`KronHost`] instances so
/// `host.step(&SimState, &HostSolveOptions)` translates BusID/ElementId state overrides into
/// zero-recompile `ConstraintCommandPipe` commands and extracts EMT-style `SimResult`s.
#[derive(Resource, Clone, Debug)]
pub struct V2HostIndexMap {
    pub bus_id_to_orig: HashMap<i64, usize>,
    pub orig_to_bus_id: Vec<i64>,
    pub n_host_case_buses: usize,
    pub base_s_fixed_orig: Vec<Complex64>,
    pub base_pin_vm: Vec<Option<f64>>,
    pub base_pin_va: Vec<Option<f64>>,
    pub base_q_lim: Vec<Option<(f64, f64, bool)>>,
    pub policy: SubstructurePolicy,
    /// Tracks which buses had overrides in the previous `step()` so we reset cleanly in O(k).
    prev_inj_buses: Vec<usize>,
    prev_sp_buses: Vec<usize>,
    prev_qlim_buses: Vec<usize>,
}

/// Ensure all in-service `Line`, `TransformerDevice`, and `ShuntDevice` entities carry their
/// standard `pi`-model `Port4MatPatch` / `Admittance` components (reusing existing `basic::ecs`!).
pub(crate) fn ensure_pi_model_admittances(world: &mut World) -> Result<(), String> {
    prepare_topology(world)?;
    let _ = world.run_system_once(setup_line_systems);
    let _ = world.run_system_once(setup_transformer);
    let _ = world.run_system_once(setup_shunt_systems);
    // Re-resolve any newly spawned EShunt Port2 components.
    prepare_topology(world)?;
    Ok(())
}

/// Assemble unpermuted `Y_bus` directly from `Case` `pi`-model elements (reusing `create_y_bus`).
pub(crate) fn assemble_case_ybus_orig(world: &mut World) -> Result<CscMatrix<Complex64>, String> {
    ensure_pi_model_admittances(world)?;
    let (_, y_raw) = world
        .run_system_once(create_y_bus)
        .map_err(|e| format!("create_y_bus failed: {e}"))?;

    // Merge buses connected by closed bus-bus switches (`NodeAggRes`) if present.
    if let Some(agg) = world.get_resource::<NodeAggRes>()
        && agg.representatives.len() < y_raw.ncols()
    {
        let n_m = agg.representatives.len();
        let map = &agg.original_to_merged;
        let mut coo = CooMatrix::new(n_m, n_m);
        let cp = y_raw.col_offsets();
        let ri = y_raw.row_indices();
        let vals = y_raw.values();
        for c in 0..y_raw.ncols() {
            let mc = map[c];
            for p in cp[c]..cp[c + 1] {
                let mr = map[ri[p]];
                coo.push(mr, mc, vals[p]);
            }
        }
        return Ok(CscMatrix::from(&coo));
    }
    Ok(y_raw)
}

impl<S: Solve + Default + Send + Sync + 'static> KronHostBuilder<S> {
    /// Compile a solver-agnostic v2 `Case` ECS `World` directly into a [`KronHostBuilder`]
    /// without going through legacy `PowerFlowMat`.
    ///
    /// - Reuses the exact `pi`-model `Y_bus` assembly from `basic::ecs::powerflow::systems::create_y_bus`.
    /// - Under [`SubstructurePolicy::DualKron`], compiles `GsuPlant` into Channel A `TerminalUnitSpec`
    ///   and `StarPlant` into `StarPlantPlugin` (zero fake buses in `HostGrid`).
    /// - Under [`SubstructurePolicy::FlattenAll`], expands `GsuPlant` and `StarPlant` into explicit
    ///   internal buses & stamped GSU branches for `< 1e-12` ground-truth Oracle verification.
    pub fn from_v2_case(
        case_world: &mut World,
        policy: SubstructurePolicy,
    ) -> Result<Self, String> {
        let sbase = case_world
            .get_resource::<PFCommonData>()
            .ok_or("from_v2_case requires PFCommonData resource")?
            .sbase;
        let inv_sbase = 1.0 / sbase;

        let y_host_raw = assemble_case_ybus_orig(case_world)?;
        let n_base_bus = y_host_raw.ncols();
        if n_base_bus == 0 {
            return Err("from_v2_case: empty network (0 buses)".into());
        }

        let orig_to_merged = case_world
            .get_resource::<NodeAggRes>()
            .map(|a| a.original_to_merged.clone());
        let map_idx = |i: usize| orig_to_merged.as_ref().map_or(i, |m| m[i]);

        // 1. Collect BusID <-> orig index mapping & local bus constraints from `case_world`.
        let mut bus_id_to_orig: HashMap<i64, usize> = HashMap::with_capacity(n_base_bus);
        let mut orig_to_bus_id = vec![0i64; n_base_bus];
        let mut orig_bus_entities = vec![None; n_base_bus];
        let mut has_v2_class = vec![false; n_base_bus];
        let mut is_dyn_bus = vec![false; n_base_bus];
        let mut pin_va: Vec<Option<PinVa>> = vec![None; n_base_bus];
        let mut act_p: Vec<Option<LocalActiveSlack>> = vec![None; n_base_bus];
        let mut pin_vm: Vec<Option<PinVm>> = vec![None; n_base_bus];
        let mut act_q: Vec<Option<LocalReactiveCtrl>> = vec![None; n_base_bus];
        let mut hard_p = vec![false; n_base_bus];
        let mut hard_q = vec![false; n_base_bus];
        let mut v_init_case = vec![Complex64::new(1.0, 0.0); n_base_bus];
        {
            let mut q = case_world.query_filtered::<(
                Entity,
                &BusID,
                &BusMatrixIndex,
                Option<&StaticNode>,
                Option<&DynamicNode>,
                Option<&PinVa>,
                Option<&LocalActiveSlack>,
                Option<&PinVm>,
                Option<&LocalReactiveCtrl>,
                Option<&HardFixedP>,
                Option<&HardFixedQ>,
                Option<&VBusPu>,
            ), Without<OutOfService>>();
            for (ent, bid, idx, sn, dn, va, lp, vm, lq, hp, hq, vpu) in q.iter(case_world) {
                let m = map_idx(idx.0);
                if m >= n_base_bus {
                    continue;
                }
                bus_id_to_orig.insert(bid.0, m);
                if orig_bus_entities[m].is_none() {
                    orig_to_bus_id[m] = bid.0;
                    orig_bus_entities[m] = Some(ent);
                }
                if sn.is_some() || dn.is_some() {
                    has_v2_class[m] = true;
                    is_dyn_bus[m] = dn.is_some();
                }
                if let Some(v) = va {
                    pin_va[m] = Some(*v);
                }
                if let Some(p) = lp {
                    act_p[m] = Some(*p);
                }
                if let Some(v) = vm {
                    pin_vm[m] = Some(*v);
                }
                if let Some(q_ctrl) = lq {
                    act_q[m] = Some(*q_ctrl);
                }
                if hp.is_some() {
                    hard_p[m] = true;
                }
                if hq.is_some() {
                    hard_q[m] = true;
                }
                if let Some(v) = vpu {
                    v_init_case[m] = v.0;
                }
            }
        }

        // 2. Aggregate signed passive injections (`TargetPMW`, `TargetQMVar`) from Load / SGen / Gen.
        let mut s_fixed_orig = vec![Complex64::new(0.0, 0.0); n_base_bus];
        {
            let mut q_p = case_world
                .query_filtered::<(&TargetBusMatrixIndex, &TargetPMW), Without<OutOfService>>();
            for (bus, p) in q_p.iter(case_world) {
                let m = map_idx(bus.0);
                if m < n_base_bus {
                    s_fixed_orig[m].re += p.0 * inv_sbase;
                }
            }
            let mut q_q = case_world
                .query_filtered::<(&TargetBusMatrixIndex, &TargetQMVar), Without<OutOfService>>();
            for (bus, q_val) in q_q.iter(case_world) {
                let m = map_idx(bus.0);
                if m < n_base_bus {
                    s_fixed_orig[m].im += q_val.0 * inv_sbase;
                }
            }
        }

        // 3. Downgrade any remaining legacy v1 `ExtGrid` / `Gen` (on buses without explicit v2 pins)
        //    strictly into static nodal constraints (`StaticNode`)!
        {
            let mut q_ext = case_world.query_filtered::<(
                &TargetBusMatrixIndex,
                &TargetVmPu,
                &TargetVaDeg,
            ), Without<OutOfService>>();
            for (bus, vm, va) in q_ext.iter(case_world) {
                let m = map_idx(bus.0);
                if m < n_base_bus && pin_va[m].is_none() {
                    pin_va[m] = Some(PinVa {
                        target_va_rad: va.0.to_radians(),
                    });
                    act_p[m] = Some(LocalActiveSlack::unlimited());
                    if pin_vm[m].is_none() {
                        pin_vm[m] = Some(PinVm { target_vm_pu: vm.0 });
                        act_q[m] = Some(LocalReactiveCtrl::unlimited());
                    }
                }
            }
            let mut q_gen = case_world.query_filtered::<(
                &TargetBusMatrixIndex,
                &TargetVmPu,
            ), (With<TargetPMW>, Without<OutOfService>)>();
            for (bus, vm) in q_gen.iter(case_world) {
                let m = map_idx(bus.0);
                if m < n_base_bus && pin_vm[m].is_none() {
                    pin_vm[m] = Some(PinVm { target_vm_pu: vm.0 });
                    act_q[m] = Some(LocalReactiveCtrl::unlimited());
                }
            }
        }

        // 4. Collect v2 self-contained substructures (`GsuPlant`, `StarPlant`), cross-bus controls,
        //    and 1-port devices (`Vsc`, `Storage`).
        let mut gsu_plants: Vec<(u64, usize, GsuPlant)> = Vec::new();
        {
            let mut q = case_world.query_filtered::<(
                Option<&ElementId>,
                &TargetBus,
                &GsuPlant,
            ), Without<OutOfService>>();
            for (eid, tb, gp) in q.iter(case_world) {
                if !gp.in_service {
                    continue;
                }
                let poi = *bus_id_to_orig
                    .get(&tb.0)
                    .ok_or_else(|| format!("GsuPlant references unknown BusID {}", tb.0))?;
                gsu_plants.push((eid.map_or(0, |e| e.0), poi, *gp));
            }
            gsu_plants.sort_by_key(|&(id, poi, _)| (id, poi));
        }

        let mut star_plants: Vec<(u64, usize, StarPlant)> = Vec::new();
        {
            let mut q = case_world.query_filtered::<(
                Option<&ElementId>,
                &TargetBus,
                &StarPlant,
            ), Without<OutOfService>>();
            for (eid, tb, sp) in q.iter(case_world) {
                if !sp.in_service {
                    continue;
                }
                let poi = *bus_id_to_orig
                    .get(&tb.0)
                    .ok_or_else(|| format!("StarPlant references unknown BusID {}", tb.0))?;
                star_plants.push((eid.map_or(0, |e| e.0), poi, sp.clone()));
            }
            star_plants.sort_by_key(|(id, poi, _)| (*id, *poi));
        }

        let mut ds_cases: Vec<(u64, DistributedSlackCase)> = Vec::new();
        {
            let mut q = case_world.query::<(Option<&ElementId>, &DistributedSlackCase)>();
            for (eid, ds) in q.iter(case_world) {
                ds_cases.push((eid.map_or(0, |e| e.0), ds.clone()));
            }
            ds_cases.sort_by_key(|(id, ds)| (*id, ds.sensor_bus));
        }

        let mut rvc_cases: Vec<(u64, CoordinatedRvcCase)> = Vec::new();
        {
            let mut q = case_world.query::<(Option<&ElementId>, &CoordinatedRvcCase)>();
            for (eid, rvc) in q.iter(case_world) {
                rvc_cases.push((eid.map_or(0, |e| e.0), rvc.clone()));
            }
            rvc_cases.sort_by_key(|(id, rvc)| (*id, rvc.sensor_bus));
        }

        let mut vsc_items: Vec<(
            u64,
            usize,
            VscConverter,
            VscControl,
            Option<VscValveLimits>,
            Option<VscDcEnvelope>,
        )> = Vec::new();
        {
            let mut q = case_world.query_filtered::<(
                Option<&ElementId>,
                &TargetBus,
                &VscConverter,
                &VscControl,
                Option<&VscValveLimits>,
                Option<&VscDcEnvelope>,
            ), Without<OutOfService>>();
            for (eid, tb, conv, ctrl, valve, dc) in q.iter(case_world) {
                let b = *bus_id_to_orig
                    .get(&tb.0)
                    .ok_or_else(|| format!("VscConverter references unknown BusID {}", tb.0))?;
                vsc_items.push((
                    eid.map_or(0, |e| e.0),
                    b,
                    *conv,
                    *ctrl,
                    valve.copied(),
                    dc.copied(),
                ));
            }
            vsc_items.sort_by_key(|x| (x.0, x.1));
        }

        let mut storage_items: Vec<(u64, usize, Storage)> = Vec::new();
        {
            let mut q = case_world.query_filtered::<(
                Option<&ElementId>,
                &TargetBus,
                &Storage,
            ), Without<OutOfService>>();
            for (eid, tb, st) in q.iter(case_world) {
                let b = *bus_id_to_orig
                    .get(&tb.0)
                    .ok_or_else(|| format!("Storage references unknown BusID {}", tb.0))?;
                storage_items.push((eid.map_or(0, |e| e.0), b, *st));
            }
            storage_items.sort_by_key(|x| (x.0, x.1));
        }

        let mut trafo3w_items: Vec<(u64, Port3Bus, Trafo3W)> = Vec::new();
        {
            let mut q = case_world
                .query_filtered::<(Option<&ElementId>, &Port3Bus, &Trafo3W), Without<OutOfService>>(
                );
            for (eid, ports, tr) in q.iter(case_world) {
                for bid in [ports.bus1, ports.bus2, ports.bus3] {
                    if !bus_id_to_orig.contains_key(&bid) {
                        return Err(format!("Trafo3W references unknown BusID {bid}"));
                    }
                }
                trafo3w_items.push((eid.map_or(0, |e| e.0), *ports, *tr));
            }
            trafo3w_items.sort_by_key(|&(id, p, _)| (id, p.bus1, p.bus2, p.bus3));
        }

        // 5. Build final `y_bus_orig` (expanding GsuPlant & StarPlant ONLY under `FlattenAll`).
        let extra_buses = if policy == SubstructurePolicy::FlattenAll {
            gsu_plants.len()
                + star_plants
                    .iter()
                    .map(|(_, _, sp)| sp.units.len())
                    .sum::<usize>()
        } else {
            0
        };
        let n_total_bus = n_base_bus + extra_buses;

        let mut y_bus_orig = if extra_buses == 0 {
            y_host_raw
        } else {
            let mut coo = CooMatrix::new(n_total_bus, n_total_bus);
            let cp = y_host_raw.col_offsets();
            let ri = y_host_raw.row_indices();
            let vals = y_host_raw.values();
            for c in 0..n_base_bus {
                for p in cp[c]..cp[c + 1] {
                    coo.push(ri[p], c, vals[p]);
                }
            }
            let mut cur_g = n_base_bus;
            for &(_, poi, gp) in &gsu_plants {
                let b = gp.branch;
                coo.push(cur_g, cur_g, b.y_gg);
                coo.push(cur_g, poi, b.y_gs);
                coo.push(poi, cur_g, b.y_sg);
                coo.push(poi, poi, b.y_ss);
                cur_g += 1;
            }
            for (_, poi, sp) in &star_plants {
                for u in &sp.units {
                    let b = u.branch;
                    coo.push(cur_g, cur_g, b.y_gg);
                    coo.push(cur_g, *poi, b.y_gs);
                    coo.push(*poi, cur_g, b.y_sg);
                    coo.push(*poi, *poi, b.y_ss);
                    cur_g += 1;
                }
            }
            CscMatrix::from(&coo)
        };

        // Ensure every bus diagonal exists in CSC for island / b_scale queries.
        if y_bus_orig.ncols() != n_total_bus {
            let coo = CooMatrix::new(n_total_bus, n_total_bus);
            y_bus_orig = CscMatrix::from(&coo);
        }

        let (island_of_bus, n_islands) = compute_orig_islands(&y_bus_orig);
        let leaf_coupling_orig = detect_orig_degree1_leaves(&y_bus_orig);

        orig_bus_entities.resize(n_total_bus, None);
        let catalog = HostEntityCatalog {
            orig_bus_entities,
            host_bus_entities: Vec::new(),
        };
        let topo = ConstraintTopology {
            n_bus: n_total_bus,
            sbase,
            y_bus_orig,
            island_of_bus: island_of_bus.clone(),
            n_islands,
            condense_leaf_generators: false,
            leaf_coupling_orig,
            compile_generation: 0,
        };

        let mut pipe = ConstraintCommandPipe::default();
        pipe.push(ConstraintCommand::RebuildStructure);
        let mut builder = Self::new(HostGrid::empty(n_total_bus, sbase), catalog);
        builder = builder.insert_resource(topo).insert_resource(pipe);

        // 6. Spawn all Bus Entities (`0..n_total_bus`) + Constraints + Self-Contained Substructures.
        let mut base_pin_vm = vec![None; n_total_bus];
        let mut base_pin_va = vec![None; n_total_bus];
        let mut base_q_lim = vec![None; n_total_bus];
        let mut base_s_fixed_all = s_fixed_orig.clone();
        let mut orig_to_entity = Vec::with_capacity(n_total_bus);
        let has_vsc = !vsc_items.is_empty();
        let has_storage = !storage_items.is_empty();
        let has_star_dual = policy == SubstructurePolicy::DualKron && !star_plants.is_empty();

        {
            let world = builder.world_mut();
            for orig in 0..n_base_bus {
                let ent = world
                    .spawn((
                        HostOrigBus(orig),
                        PermIdx(orig),
                        HostIslandId(island_of_bus[orig]),
                        BusNodalBase {
                            s_fixed_pu: s_fixed_orig[orig],
                            v_init: v_init_case[orig],
                        },
                    ))
                    .id();
                let mut em = world.entity_mut(ent);
                if has_v2_class[orig] {
                    if is_dyn_bus[orig] {
                        em.insert(DynamicNode);
                    } else {
                        em.insert(StaticNode);
                    }
                } else {
                    // Legacy v1 fallback: strictly StaticNode!
                    em.insert(StaticNode);
                }
                if let Some(va) = pin_va[orig] {
                    base_pin_va[orig] = Some(va.target_va_rad);
                    em.insert((
                        va,
                        act_p[orig].unwrap_or_else(LocalActiveSlack::unlimited),
                        LocalPReaction::default(),
                    ));
                }
                if let Some(vm) = pin_vm[orig] {
                    let lq = act_q[orig].unwrap_or_else(LocalReactiveCtrl::unlimited);
                    base_pin_vm[orig] = Some(vm.target_vm_pu);
                    base_q_lim[orig] = Some((lq.min_pu, lq.max_pu, lq.enforce_limits));
                    em.insert((vm, lq, LocalQReaction::default()));
                }
                if hard_p[orig] {
                    em.insert(HardFixedP);
                }
                if hard_q[orig] {
                    em.insert(HardFixedQ);
                }
                orig_to_entity.push(Some(ent));
            }

            if policy == SubstructurePolicy::FlattenAll {
                // Expand GsuPlant -> explicit internal DynamicNode bus
                for &(_eid, _poi, gp) in &gsu_plants {
                    let orig = orig_to_entity.len();
                    let s_fix = Complex64::new(gp.p_spec_pu, gp.q_fixed_pu);
                    base_s_fixed_all.push(s_fix);
                    let lq = if gp.enforce_limits {
                        LocalReactiveCtrl::bounded(0.0, gp.q_min_pu, gp.q_max_pu)
                    } else {
                        LocalReactiveCtrl::unlimited()
                    };
                    base_pin_vm[orig] = Some(gp.v_set_pu);
                    base_q_lim[orig] = Some((lq.min_pu, lq.max_pu, lq.enforce_limits));
                    let ent = world
                        .spawn((
                            HostOrigBus(orig),
                            PermIdx(orig),
                            HostIslandId(island_of_bus[orig]),
                            BusNodalBase {
                                s_fixed_pu: s_fix,
                                v_init: Complex64::from_polar(gp.v_set_pu, 0.0),
                            },
                            DynamicNode,
                            PinVm {
                                target_vm_pu: gp.v_set_pu,
                            },
                            lq,
                            LocalQReaction::default(),
                        ))
                        .id();
                    orig_to_entity.push(Some(ent));
                }
                // Expand StarPlant -> m internal DynamicNode buses + 1 CoordinatedRvc targeting POI
                for (eid, poi, sp) in &star_plants {
                    let mut members = Vec::with_capacity(sp.units.len());
                    for u in &sp.units {
                        let orig = orig_to_entity.len();
                        let s_fix = Complex64::new(u.p_spec_pu, u.q_fixed_pu);
                        base_s_fixed_all.push(s_fix);
                        let ent = world
                            .spawn((
                                HostOrigBus(orig),
                                PermIdx(orig),
                                HostIslandId(island_of_bus[orig]),
                                BusNodalBase {
                                    s_fixed_pu: s_fix,
                                    v_init: Complex64::from_polar(sp.v_set_pu, 0.0),
                                },
                                DynamicNode,
                            ))
                            .id();
                        orig_to_entity.push(Some(ent));
                        members.push(CoordMember {
                            perm: orig,
                            orig,
                            weight: u.alpha,
                            base_pu: u.q0_pu,
                            min_pu: u.q_min_pu,
                            max_pu: u.q_max_pu,
                        });
                    }
                    world.spawn((
                        ElementId(*eid),
                        CoordinatedRvc {
                            sensor_perm: *poi,
                            sensor_orig: *poi,
                            target_vm_pu: sp.v_set_pu,
                            enforce_limits: sp.enforce_limits,
                            members,
                        },
                        CoordValue::default(),
                    ));
                }
            } else {
                // DualKron: keep GsuPlant & StarPlant self-contained on their POI bus!
                for &(eid, poi, gp) in &gsu_plants {
                    world.spawn((ElementId(eid), HostOrigBus(poi), gp));
                }
                for (eid, poi, sp) in &star_plants {
                    let st = StarPlantState::from_plant(sp);
                    world.spawn((
                        ElementId(*eid),
                        HostOrigBus(*poi),
                        PowerPort::new(*poi),
                        PortStamp::default(),
                        sp.clone(),
                        st,
                    ));
                }
            }

            // Cross-bus coordination constraints (BusID -> orig)
            for (eid, ds) in &ds_cases {
                let s_orig = *bus_id_to_orig.get(&ds.sensor_bus).ok_or_else(|| {
                    format!(
                        "DistributedSlackCase unknown sensor BusID {}",
                        ds.sensor_bus
                    )
                })?;
                let mut members = Vec::with_capacity(ds.members.len());
                for m in &ds.members {
                    let mo = *bus_id_to_orig.get(&m.bus).ok_or_else(|| {
                        format!("DistributedSlackCase unknown member BusID {}", m.bus)
                    })?;
                    members.push(CoordMember {
                        perm: mo,
                        orig: mo,
                        weight: m.weight,
                        base_pu: m.base_pu,
                        min_pu: m.min_pu,
                        max_pu: m.max_pu,
                    });
                }
                world.spawn((
                    ElementId(*eid),
                    DistributedSlack {
                        sensor_perm: s_orig,
                        sensor_orig: s_orig,
                        target_va_rad: ds.target_va_rad,
                        enforce_limits: ds.enforce_limits,
                        members,
                    },
                    CoordValue::default(),
                ));
            }
            for (eid, rvc) in &rvc_cases {
                let s_orig = *bus_id_to_orig.get(&rvc.sensor_bus).ok_or_else(|| {
                    format!("CoordinatedRvcCase unknown sensor BusID {}", rvc.sensor_bus)
                })?;
                let mut members = Vec::with_capacity(rvc.members.len());
                for m in &rvc.members {
                    let mo = *bus_id_to_orig.get(&m.bus).ok_or_else(|| {
                        format!("CoordinatedRvcCase unknown member BusID {}", m.bus)
                    })?;
                    members.push(CoordMember {
                        perm: mo,
                        orig: mo,
                        weight: m.weight,
                        base_pu: m.base_pu,
                        min_pu: m.min_pu,
                        max_pu: m.max_pu,
                    });
                }
                world.spawn((
                    ElementId(*eid),
                    CoordinatedRvc {
                        sensor_perm: s_orig,
                        sensor_orig: s_orig,
                        target_vm_pu: rvc.target_vm_pu,
                        enforce_limits: rvc.enforce_limits,
                        members,
                    },
                    CoordValue::default(),
                ));
            }

            // 1-port VSC & Storage devices
            for &(eid, b, conv, ctrl, valve, dc) in &vsc_items {
                let mut em = world.spawn((
                    ElementId(eid),
                    HostOrigBus(b),
                    PowerPort::new(b),
                    PortStamp::default(),
                    conv,
                    ctrl,
                    VscState::default(),
                ));
                if let Some(v) = valve {
                    em.insert(v);
                }
                if let Some(d) = dc {
                    em.insert(d);
                }
            }
            for &(eid, b, st) in &storage_items {
                world.spawn((
                    ElementId(eid),
                    HostOrigBus(b),
                    PowerPort::new(b),
                    PortStamp::default(),
                    st,
                    StorageState::with_soc(st.init_soc),
                ));
            }
            for &(eid, ports, tr) in &trafo3w_items {
                world.spawn((ElementId(eid), ports, tr));
            }

            let perm_to_entity: Vec<Entity> = orig_to_entity.iter().map(|e| e.unwrap()).collect();
            world.insert_resource(HostBusEntities {
                perm_to_entity,
                orig_to_entity,
                island_of_perm: island_of_bus,
                n_islands,
            });
            world.insert_resource(V2HostIndexMap {
                bus_id_to_orig,
                orig_to_bus_id,
                n_host_case_buses: n_base_bus,
                base_s_fixed_orig: base_s_fixed_all,
                base_pin_vm,
                base_pin_va,
                base_q_lim,
                policy,
                prev_inj_buses: Vec::new(),
                prev_sp_buses: Vec::new(),
                prev_qlim_buses: Vec::new(),
            });
        }

        builder = builder.add_plugin(ConstraintWorldPlugin::<S>::default());
        if has_star_dual {
            builder = builder.add_plugin(StarPlantPlugin);
        }
        if has_vsc {
            builder = builder.add_plugin(VscPlugin::default());
        }
        if has_storage {
            builder = builder.add_plugin(StoragePlugin);
        }
        super::flat_interchange::install(case_world, builder)
    }
}

impl<S: Solve + Default + Send + Sync + 'static> KronHost<S> {
    /// Execute one pure state transition `(Case, state_in) -> (state_out, result)` on a compiled
    /// v2 [`KronHost`], flushing all numeric scenario overrides through `ConstraintCommandPipe`
    /// with **0 recompiles** (`compile_generation == 1`, `symbolic_builds == 1`)!
    pub fn step(
        &mut self,
        state_in: &SimState,
        opts: &HostSolveOptions,
    ) -> Result<(SimState, SimResult), String> {
        let t0 = Instant::now();
        self.apply_v2_state(state_in)?;
        let mut solve_opts = *opts;
        // Preserve warm-start voltages if supplied in `state_in`!
        let has_warm_v = !state_in.bus_voltages.is_empty();
        if has_warm_v {
            // `SetBusInitVoltage` already populated `grid.v_init`, so reset_voltages_before_solve
            // copies the warm-start voltages directly into `HostState.v` cleanly!
            solve_opts.reset_voltages_before_solve = true;
            solve_opts.init_with_dc = false;
        }
        let report = self.solve(&solve_opts);
        if !report.converged {
            return Err(report.error.unwrap_or_else(|| {
                format!("step failed to converge (mis={:.3e})", report.max_mismatch)
            }));
        }

        // Advance Storage SoC on `StorageState`? Keep `StorageState.soc` at start-of-step,
        // and compute end-of-step `soc_end` cleanly in both `state_out` and `result_out`!
        let state_out = self.extract_v2_state(&report, state_in);
        let result_out = self.extract_v2_result(&report, t0.elapsed().as_secs_f64() * 1e3);
        Ok((state_out, result_out))
    }

    fn apply_v2_state(&mut self, state_in: &SimState) -> Result<(), String> {
        let idx_map = self
            .world()
            .get_resource::<V2HostIndexMap>()
            .ok_or("KronHost::step requires a host compiled via KronHostBuilder::from_v2_case")?
            .clone();

        // 1. Reset any previously overridden buses back to clean `Case` baseline in O(prev_k).
        for &b in &idx_map.prev_inj_buses {
            self.push_constraint_command(ConstraintCommand::SetBusFixedPower {
                orig_bus: b,
                s_fixed_pu: idx_map.base_s_fixed_orig[b],
            });
        }
        for &b in &idx_map.prev_sp_buses {
            if let Some(vm) = idx_map.base_pin_vm[b] {
                self.push_constraint_command(ConstraintCommand::SetBusVoltageTarget {
                    orig_bus: b,
                    target_vm_pu: vm,
                });
            }
            if let Some(va) = idx_map.base_pin_va[b] {
                self.push_constraint_command(ConstraintCommand::SetBusAngleTarget {
                    orig_bus: b,
                    target_va_rad: va,
                });
            }
        }
        for &b in &idx_map.prev_qlim_buses {
            if let Some((lo, hi, enf)) = idx_map.base_q_lim[b] {
                self.push_constraint_command(ConstraintCommand::SetBusQLimits {
                    orig_bus: b,
                    min_pu: lo,
                    max_pu: hi,
                    enforce_limits: enf,
                });
            }
        }

        // 2. Apply new warm-start voltages & scenario overrides via `ConstraintCommandPipe`.
        //    Skip zeroed/blacked-out voltages (`|V| < 0.1`) so cold re-energization starts cleanly.
        for v in &state_in.bus_voltages {
            if v.v_pu.norm() >= 0.1
                && let Some(&orig) = idx_map.bus_id_to_orig.get(&v.bus)
            {
                self.push_constraint_command(ConstraintCommand::SetBusInitVoltage {
                    orig_bus: orig,
                    v_init: v.v_pu,
                });
            }
        }

        let mut new_inj = Vec::with_capacity(state_in.injection_overrides.len());
        for o in &state_in.injection_overrides {
            if let Some(&orig) = idx_map.bus_id_to_orig.get(&o.bus) {
                self.push_constraint_command(ConstraintCommand::SetBusFixedPower {
                    orig_bus: orig,
                    s_fixed_pu: idx_map.base_s_fixed_orig[orig] + o.delta_s_pu,
                });
                new_inj.push(orig);
            }
        }

        let mut new_sp = Vec::with_capacity(state_in.setpoint_overrides.len());
        for o in &state_in.setpoint_overrides {
            if let Some(&orig) = idx_map.bus_id_to_orig.get(&o.bus) {
                if let Some(vm) = o.target_vm_pu {
                    self.push_constraint_command(ConstraintCommand::SetBusVoltageTarget {
                        orig_bus: orig,
                        target_vm_pu: vm,
                    });
                }
                if let Some(va) = o.target_va_rad {
                    self.push_constraint_command(ConstraintCommand::SetBusAngleTarget {
                        orig_bus: orig,
                        target_va_rad: va,
                    });
                }
                new_sp.push(orig);
            }
        }

        let mut new_qlim = Vec::with_capacity(state_in.qlimit_overrides.len());
        for o in &state_in.qlimit_overrides {
            if let Some(&orig) = idx_map.bus_id_to_orig.get(&o.bus) {
                self.push_constraint_command(ConstraintCommand::SetBusQLimits {
                    orig_bus: orig,
                    min_pu: o.min_pu,
                    max_pu: o.max_pu,
                    enforce_limits: o.enforce_limits,
                });
                new_qlim.push(orig);
            }
        }

        // 3. Apply Storage SoC state overrides directly onto `StorageState.soc`.
        let soc_map: HashMap<u64, f64> = state_in
            .storage_socs
            .iter()
            .map(|s| (s.id, s.soc))
            .collect();
        {
            let mut q = self
                .world_mut()
                .query::<(&ElementId, &Storage, &mut StorageState)>();
            for (eid, spec, mut st) in q.iter_mut(self.world_mut()) {
                st.soc = soc_map
                    .get(&eid.0)
                    .copied()
                    .unwrap_or(spec.init_soc)
                    .clamp(0.0, 1.0);
            }
        }

        let mut map_mut = self.world_mut().resource_mut::<V2HostIndexMap>();
        map_mut.prev_inj_buses = new_inj;
        map_mut.prev_sp_buses = new_sp;
        map_mut.prev_qlim_buses = new_qlim;

        // 4. Recursively apply child subdomain states (zero recompiles at every tree level!)
        let sub_states: HashMap<u64, SimState> = state_in.subgrids.iter().cloned().collect();
        let default_state = SimState::default();
        let mut sub_err: Option<String> = None;
        {
            let mut q = self
                .world_mut()
                .query::<(&ElementId, &mut SubdomainHost<S>)>();
            for (eid, mut sub) in q.iter_mut(self.world_mut()) {
                let child_in = sub_states.get(&eid.0).unwrap_or(&default_state);
                if let Err(err) = sub.child.apply_v2_state(child_in) {
                    sub_err = Some(err);
                    break;
                }
                let _ = sub.child.ensure_compiled();
                if !child_in.bus_voltages.is_empty() {
                    sub.child.push_command(HostCommand::ResetVoltagesToInit);
                    sub.child.flush_commands();
                }
            }
        }
        if let Some(err) = sub_err {
            return Err(err);
        }
        Ok(())
    }

    fn current_v_orig(&self) -> Vec<Complex64> {
        let grid = self.grid();
        let state = self.state();
        let mut v_orig = vec![Complex64::new(1.0, 0.0); grid.n_orig_buses];
        for (perm, &orig) in grid.perm_to_orig.iter().enumerate() {
            if orig < v_orig.len() && perm < state.v.len() {
                v_orig[orig] = state.v[perm];
            }
        }
        v_orig
    }

    fn extract_v2_state(&mut self, report: &HostSolveReport, state_in: &SimState) -> SimState {
        self.extract_v2_state_with_v(report.v_orig.as_slice(), state_in)
    }

    fn extract_v2_state_with_v(&mut self, v_orig: &[Complex64], state_in: &SimState) -> SimState {
        let idx_map = self.world().resource::<V2HostIndexMap>().clone();
        let mut out = SimState {
            injection_overrides: state_in.injection_overrides.clone(),
            setpoint_overrides: state_in.setpoint_overrides.clone(),
            qlimit_overrides: state_in.qlimit_overrides.clone(),
            ..Default::default()
        };

        out.bus_voltages.reserve(idx_map.n_host_case_buses);
        for orig in 0..idx_map.n_host_case_buses {
            out.bus_voltages.push(VBusState {
                bus: idx_map.orig_to_bus_id[orig],
                v_pu: v_orig[orig],
            });
        }
        out.bus_voltages.sort_by_key(|x| x.bus);

        {
            let mut q = self.world_mut().query::<(&ElementId, &CoordValue)>();
            for (eid, cv) in q.iter(self.world()) {
                out.coord_values.push(CoordState {
                    id: eid.0,
                    rho: cv.value,
                });
            }
            let mut q_sp = self.world_mut().query::<(&ElementId, &StarPlantState)>();
            for (eid, st) in q_sp.iter(self.world()) {
                out.coord_values.push(CoordState {
                    id: eid.0,
                    rho: st.lambda,
                });
            }
            out.coord_values.sort_by_key(|x| x.id);
        }

        {
            let mut q = self
                .world_mut()
                .query::<(&ElementId, &Storage, &StorageState)>();
            for (eid, spec, st) in q.iter(self.world()) {
                let mut next_st = *st;
                next_st.advance_soc(spec);
                out.storage_socs.push(StorageSoc {
                    id: eid.0,
                    soc: next_st.soc,
                });
            }
            out.storage_socs.sort_by_key(|x| x.id);
        }

        {
            let mut q = self.world_mut().query::<(&ElementId, &VscState)>();
            for (eid, st) in q.iter(self.world()) {
                out.vsc_states.push(VscInternalState {
                    id: eid.0,
                    v_c: st.v_c,
                    lambda_q: st.lambda_q,
                    mu: st.mu,
                });
            }
            out.vsc_states.sort_by_key(|x| x.id);
        }

        // Recursively extract child subdomain states!
        let sub_in: HashMap<u64, SimState> = state_in.subgrids.iter().cloned().collect();
        let empty_st = SimState::default();
        {
            let mut q = self
                .world_mut()
                .query::<(&ElementId, &mut SubdomainHost<S>)>();
            for (eid, mut sub) in q.iter_mut(self.world_mut()) {
                let is_blackout = sub
                    .child
                    .world()
                    .resource::<SubdomainCondensedFrame>()
                    .status
                    == SubdomainStatus::IslandedBlackout;
                let cv = sub.child.current_v_orig();
                let cin = sub_in.get(&eid.0).unwrap_or(&empty_st);
                let mut cst = sub.child.extract_v2_state_with_v(&cv, cin);
                if is_blackout {
                    cst.bus_voltages.clear();
                }
                out.subgrids.push((eid.0, cst));
            }
            out.subgrids.sort_by_key(|(id, _)| *id);
        }

        out
    }

    fn extract_v2_result(&mut self, report: &HostSolveReport, elapsed_ms: f64) -> SimResult {
        let diag = SolveDiagnostics {
            converged: report.converged,
            iterations: report.iterations as u64,
            max_mismatch: report.max_mismatch,
            k_max: report.k_max as u64,
            symbolic_builds: report.symbolic_builds as u64,
            elapsed_ms,
        };
        self.extract_v2_result_with_v(report.v_orig.as_slice(), diag)
    }

    fn extract_v2_result_with_v(
        &mut self,
        v_orig: &[Complex64],
        diagnostics: SolveDiagnostics,
    ) -> SimResult {
        let idx_map = self.world().resource::<V2HostIndexMap>().clone();
        let sbase = self.grid().sbase;
        let q_statuses = collect_bus_status(self.world_mut());

        let mut res = SimResult {
            diagnostics,
            ..Default::default()
        };

        // 1. Host bus results
        let s_calc_total = self.state().s_calc_total.clone();
        let orig_to_perm = self.grid().orig_to_host_perm.clone();
        for orig in 0..idx_map.n_host_case_buses {
            let bus = idx_map.orig_to_bus_id[orig];
            let perm = orig_to_perm[orig];
            let s_net = if perm < s_calc_total.len() {
                s_calc_total[perm]
            } else {
                Complex64::new(0.0, 0.0)
            };
            let ent = self.bus_entity(orig).unwrap();
            let p_react = self
                .world()
                .get::<LocalPReaction>(ent)
                .map_or(0.0, |r| r.value);
            let q_react = self
                .world()
                .get::<LocalQReaction>(ent)
                .map_or(0.0, |r| r.value);
            let q_status = match q_statuses.get(orig).copied() {
                Some(crate::qlim::model::BusQStatus::Pv) => 1,
                Some(crate::qlim::model::BusQStatus::QMin) => 2,
                Some(crate::qlim::model::BusQStatus::QMax) => 3,
                _ => 0,
            };
            res.buses.push(BusConstraintResult {
                bus,
                v_pu: v_orig[orig],
                s_net_pu: s_net,
                p_react_pu: p_react,
                q_react_pu: q_react,
                q_status,
            });
        }
        res.buses.sort_by_key(|x| x.bus);

        // 2. External Coord results
        {
            let mut q = self.world_mut().query::<(&ElementId, &CoordValue)>();
            for (eid, cv) in q.iter(self.world()) {
                res.coords.push(CoordResult {
                    id: eid.0,
                    rho: cv.value,
                });
            }
            res.coords.sort_by_key(|x| x.id);
        }

        // 3. Local VSC engineering results
        {
            let mut q = self
                .world_mut()
                .query::<(&ElementId, &HostOrigBus, &VscState)>();
            for (eid, orig, st) in q.iter(self.world()) {
                res.vscs.push(VscResult {
                    id: eid.0,
                    bus: idx_map.orig_to_bus_id[orig.0],
                    p_ac_mw: st.p_ac_inj_pu * sbase,
                    q_ac_mvar: st.q_ac_inj_pu * sbase,
                    p_dc_mw: st.p_dc_in_pu * sbase,
                    p_loss_mw: st.p_loss_pu * sbase,
                    i_mag_pu: st.i_mag_pu,
                    e_mag_pu: st.v_c.norm(),
                    limit_flags: st.limits,
                });
            }
            res.vscs.sort_by_key(|x| x.id);
        }

        // 4. Local Storage engineering results
        {
            let mut q = self
                .world_mut()
                .query::<(&ElementId, &HostOrigBus, &Storage, &StorageState)>();
            for (eid, orig, spec, st) in q.iter(self.world()) {
                let mut next_st = *st;
                next_st.advance_soc(spec);
                res.storages.push(StorageResult {
                    id: eid.0,
                    bus: idx_map.orig_to_bus_id[orig.0],
                    p_abs_mw: st.p_abs_pu * sbase,
                    q_abs_mvar: st.q_abs_pu * sbase,
                    soc_end: next_st.soc,
                    limit_status: st.limit_status,
                });
            }
            res.storages.sort_by_key(|x| x.id);
        }

        // 5. EMT-unified local Substructure engineering metering (`GsuPlant` & `StarPlant`)
        {
            let mut q = self.world_mut().query_filtered::<(
                &ElementId,
                &TerminalUnitSpec,
                &TerminalUnitState,
            ), With<CompiledGsuPlant>>();
            for (eid, spec, st) in q.iter(self.world()) {
                let poi_bus = idx_map.orig_to_bus_id[spec.orig_s];
                let v_s = v_orig[spec.orig_s];
                let v_g = st.v_g;
                let i_s = spec.y_sg * v_g + spec.y_ss * v_s;
                let i_g = spec.y_gg * v_g + spec.y_gs * v_s;
                let s_poi_inj = -(v_s * i_s.conj());
                let s_g = v_g * i_g.conj();
                let s_loss = s_g - s_poi_inj;
                let p_mw = s_poi_inj.re * sbase;
                let q_mvar = s_poi_inj.im * sbase;
                let s_mva = p_mw.hypot(q_mvar);
                let pf = if s_mva > 1e-12 { p_mw / s_mva } else { 1.0 };
                let q_up = if spec.q_max_pu.is_finite() {
                    (spec.q_max_pu - st.q_gen_pu).max(0.0) * sbase
                } else {
                    f64::INFINITY
                };
                let q_dn = if spec.q_min_pu.is_finite() {
                    (st.q_gen_pu - spec.q_min_pu).max(0.0) * sbase
                } else {
                    f64::INFINITY
                };
                res.substructure_ports.push(SubstructurePortResult {
                    id: eid.0,
                    port_bus: poi_bus,
                    p_mw,
                    q_mvar,
                    s_mva,
                    vm_pu: v_s.norm(),
                    va_deg: v_s.arg().to_degrees(),
                    power_factor: pf,
                });
                res.substructure_summaries.push(SubstructureSummaryResult {
                    id: eid.0,
                    poi_bus,
                    p_net_mw: p_mw,
                    q_net_mvar: q_mvar,
                    p_loss_internal_mw: s_loss.re * sbase,
                    q_loss_internal_mvar: s_loss.im * sbase,
                    q_headroom_up_mvar: q_up,
                    q_headroom_down_mvar: q_dn,
                    saturated_units: u32::from(st.mode != LocalPvMode::Pv),
                    unit_count: 1,
                });
            }
        }
        {
            let mut q = self
                .world_mut()
                .query::<(&ElementId, &HostOrigBus, &StarPlant, &StarPlantState)>();
            for (eid, orig, plant, st) in q.iter(self.world()) {
                let poi_bus = idx_map.orig_to_bus_id[orig.0];
                let v_s = v_orig[orig.0];
                let mut s_poi_inj = Complex64::new(0.0, 0.0);
                let mut s_loss = Complex64::new(0.0, 0.0);
                let mut q_up = 0.0_f64;
                let mut q_dn = 0.0_f64;
                let mut sat_cnt = 0u32;
                for (u, ust) in plant.units.iter().zip(&st.units) {
                    let b = u.branch;
                    let i_s = b.y_sg * ust.v_g + b.y_ss * v_s;
                    let i_g = b.y_gg * ust.v_g + b.y_gs * v_s;
                    let sp_u = -(v_s * i_s.conj());
                    let sg_u = ust.v_g * i_g.conj();
                    s_poi_inj += sp_u;
                    s_loss += sg_u - sp_u;
                    if u.q_max_pu.is_finite() {
                        q_up += (u.q_max_pu - ust.q_gen_pu).max(0.0) * sbase;
                    }
                    if u.q_min_pu.is_finite() {
                        q_dn += (ust.q_gen_pu - u.q_min_pu).max(0.0) * sbase;
                    }
                    if ust.saturated {
                        sat_cnt += 1;
                    }
                }
                let p_mw = s_poi_inj.re * sbase;
                let q_mvar = s_poi_inj.im * sbase;
                let s_mva = p_mw.hypot(q_mvar);
                let pf = if s_mva > 1e-12 { p_mw / s_mva } else { 1.0 };
                res.substructure_ports.push(SubstructurePortResult {
                    id: eid.0,
                    port_bus: poi_bus,
                    p_mw,
                    q_mvar,
                    s_mva,
                    vm_pu: v_s.norm(),
                    va_deg: v_s.arg().to_degrees(),
                    power_factor: pf,
                });
                res.substructure_summaries.push(SubstructureSummaryResult {
                    id: eid.0,
                    poi_bus,
                    p_net_mw: p_mw,
                    q_net_mvar: q_mvar,
                    p_loss_internal_mw: s_loss.re * sbase,
                    q_loss_internal_mvar: s_loss.im * sbase,
                    q_headroom_up_mvar: q_up,
                    q_headroom_down_mvar: q_dn,
                    saturated_units: sat_cnt,
                    unit_count: plant.units.len() as u32,
                });
            }
        }
        res.substructure_ports.sort_by_key(|x| (x.id, x.port_bus));
        res.substructure_summaries.sort_by_key(|x| x.id);

        // 6. Local EMT-style 3-winding transformer recovery (`V_star` + 3-winding flows & losses)
        {
            let mut q = self
                .world_mut()
                .query::<(&ElementId, &Port3Bus, &Trafo3W)>();
            for (eid, ports, tr) in q.iter(self.world()) {
                if let (Some(&o1), Some(&o2), Some(&o3)) = (
                    idx_map.bus_id_to_orig.get(&ports.bus1),
                    idx_map.bus_id_to_orig.get(&ports.bus2),
                    idx_map.bus_id_to_orig.get(&ports.bus3),
                ) {
                    res.trafos3w.push(
                        tr.compute_result(eid.0, *ports, v_orig[o1], v_orig[o2], v_orig[o3], sbase),
                    );
                }
            }
            res.trafos3w.sort_by_key(|x| (x.id, x.bus1, x.bus2, x.bus3));
        }

        // 7. Recursively extract tie-line flows & nested child subdomain results!
        {
            let mut q = self
                .world_mut()
                .query::<(&ElementId, &TieLinePorts, &mut SubdomainHost<S>)>();
            for (eid, ties, mut sub) in q.iter_mut(self.world_mut()) {
                let (exports, child_mis, child_status) = {
                    let c = sub.child.world().resource::<SubdomainCondensedFrame>();
                    (c.tie_export_pu.clone(), c.child_mismatch, c.status)
                };
                for tie in &ties.ties {
                    let s_exp = if tie.in_service {
                        exports
                            .get(tie.slot)
                            .copied()
                            .unwrap_or(Complex64::new(0.0, 0.0))
                    } else {
                        Complex64::new(0.0, 0.0)
                    };
                    res.tie_flows.push(TieFlowResult {
                        id: tie.tie_id,
                        subdomain_id: eid.0,
                        parent_bus: tie.parent_bus_id,
                        child_bus: tie.child_bus_id,
                        in_service: tie.in_service,
                        p_export_mw: s_exp.re * sbase,
                        q_export_mvar: s_exp.im * sbase,
                    });
                }
                let (child_sym, child_k_max) = {
                    let ws = sub
                        .child
                        .world()
                        .resource::<crate::kron_ecs::MatrixWorkspace<S>>();
                    (ws.symbolic_builds as u64, ws.k_max as u64)
                };
                let cv = sub.child.current_v_orig();
                let cdiag = SolveDiagnostics {
                    converged: diagnostics.converged,
                    iterations: diagnostics.iterations,
                    max_mismatch: child_mis,
                    k_max: child_k_max,
                    symbolic_builds: child_sym,
                    elapsed_ms: 0.0,
                };
                let mut cres = sub.child.extract_v2_result_with_v(&cv, cdiag);
                cres.status = child_status;
                res.subgrids.push((eid.0, cres));
            }
            res.tie_flows.sort_by_key(|x| x.id);
            res.subgrids.sort_by_key(|(id, _)| *id);
        }

        res
    }
}
