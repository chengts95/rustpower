//! Dedicated Constraint SubWorld & Matrix Compiler (`constraint_world`).
//!
//! Treats legacy pandapower / `PowerFlowMat` strictly as a read-only input **DataFrame**
//! (unpermuted admittance `Y_bus` + nodal base injections + initial voltages + optional
//! translation of legacy `Gen` / `ExtGrid` into ordinary local ECS Bus components).
//!
//! Inside [`KronHost`]'s dedicated Constraint SubWorld:
//! - There are **ZERO** legacy `PQ / PV / Slack` node types.
//! - Every Bus (`0..n_bus`) is 1 Entity carrying [`HostOrigBus`], [`BusNodalBase`], and any valid
//!   local constraint components ([`PinVa`], [`LocalActiveSlack`], [`PinVm`], [`LocalReactiveCtrl`],
//!   [`HardFixedP`], [`HardFixedQ`]).
//! - Every Cross-Bus constraint ([`DistributedSlack`], [`CoordinatedRvc`]) is 1 external
//!   Augmented-Node Entity (`1 entity = 1 augmented row + 1 augmented column`).
//! - Right before Newton begins (`SolverCompile / CompileSet::BuildHostGrid`),
//!   [`ConstraintWorldPlugin`] compiles ONLY these ECS entities + `Y_bus` directly into the
//!   reduced-dimension nodal matrix (`HostGrid`, `HostState`, `MatrixWorkspace`, `MeshedPvSpec`,
//!   and `CustomBorderRegistry`) for **both** Wavefront Schur and Global sparse backends.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::marker::PhantomData;

use bevy_app::{App, Plugin};
use bevy_ecs::prelude::*;
use nalgebra_sparse::CscMatrix;
use num_complex::Complex64;

use crate::{
    basic::{
        ecs::{
            elements::{
                BusMatrixIndex, NodeAggRes, NodeLookup, OutOfService, PFCommonData, PQLim,
                TargetBusMatrixIndex, TargetPMW, TargetVmPu,
            },
            powerflow::systems::PowerFlowMat,
        },
        jacobian_cache::{JacobianCache, mirror_positions},
        solver::{DefaultSolver, Solve},
    },
    qlim::{
        kernels::LocalPvMode,
        model::{BusQLimits, LocalPvSpec},
    },
};

use super::{
    contract::*,
    extract::ensure_prepared_powerflow_mat,
    global::GlobalAssemblyWorkspace,
    global_native::NativeGlobalWorkspace,
    host::{KronHost, KronHostBuilder},
    kernel::MatrixWorkspace,
    plugins::*,
};

/// Unpermuted pure network topology resource owned by the Constraint SubWorld (`0..n_bus`).
///
/// Completely agnostic to legacy `PQ / PV / Slack` partitions: holds `Y_bus` in stable
/// original/merged bus order (`0..n_bus`) and caches a structural fingerprint so unchanged
/// repeat solves skip recompilation with zero overhead.
#[derive(Resource, Clone, Debug)]
pub struct ConstraintTopology {
    pub n_bus: usize,
    pub sbase: f64,
    pub y_bus_orig: CscMatrix<Complex64>,
    pub island_of_bus: Vec<usize>,
    pub n_islands: usize,
    pub(crate) last_fingerprint: Option<u64>,
}

impl ConstraintTopology {
    #[inline]
    pub fn last_fingerprint(&self) -> Option<u64> {
        self.last_fingerprint
    }
}

/// Pure nodal base data (`S_fixed`, `V_init`) stored directly on every Bus Entity (`0..n_bus`).
#[derive(Component, Clone, Copy, Debug)]
pub struct BusNodalBase {
    /// Fixed scheduled net injection `P_spec + j Q_fixed` (p.u.) at this bus.
    pub s_fixed_pu: Complex64,
    /// Initial complex voltage guess (p.u.) for Newton start.
    pub v_init: Complex64,
}

/// Marker tagging `MeshedPvSpec` entities auto-compiled by [`ConstraintWorldPlugin`], so live
/// re-compilation cleanly replaces them without touching manually spawned entities.
#[derive(Component, Clone, Copy, Debug, Default)]
pub struct CompiledMeshedPv;

/// Marks a Bus Entity whose `(theta, |V|)` DOFs live in the **Global Augmented Region**
/// (`perm >= n_active`), completely outside `JacobianOperator`'s static `[PQ | PV]` block.
///
/// Attached automatically by `SolverCompile` when `GlobalAugmentedMatrixPlugin` is active so all
/// generators, Slacks, and dynamic constraint nodes assemble cleanly in the augmented tail block
/// without `JacobianOperator` ever touching them.
#[derive(Component, Clone, Copy, Debug, Default)]
pub struct DynamicAugmentedBus {
    pub va_custom_slot: Option<usize>,
    pub vm_custom_slot: Option<usize>,
    pub va_border_handle: Option<BorderHandle>,
    pub vm_border_handle: Option<BorderHandle>,
    pub(crate) q_mode: Option<LocalPvMode>,
    pub sole_va_on_island: bool,
}

/// Zero-size ECS Archetype tag marking a **static (non-dynamic)** Bus Entity whose control mode
/// is frozen at compile time and cannot switch at runtime.
///
/// Bevy ECS stores `With<StaticNode>` and `With<DynamicNode>` in disjoint Archetype tables:
/// - `StaticNode` without pins -> Static PQ (`0..npq`, filled by `JacobianOperator::fill`);
/// - `StaticNode` with unbounded `PinVm` -> real Static PV (`npq..n_active`, filled by `JacobianOperator::fill`);
/// - `StaticNode` with unbounded `PinVa + PinVm` -> Static Slack (`0-DOF`, statically eliminated).
#[derive(Component, Clone, Copy, Debug, Default)]
pub struct StaticNode;

/// Zero-size ECS Archetype tag marking a **dynamic** Bus Entity whose control law may switch at
/// runtime (e.g. `Q_lim`, `P_lim`, `Vtheta <-> Qtheta`, multi-slack, or cross-bus coordination).
///
/// - In **Global** mode: compiled directly into the Dynamic Augmented Region (`DynamicAugmentedBus`),
///   completely outside `JacobianOperator::fill`.
/// - In **On-Demand Schur** mode: statically reduced with on-demand `MeshedPvSpec` / `BorderTable`.
#[derive(Component, Clone, Copy, Debug, Default)]
pub struct DynamicNode;

/// Options controlling how legacy pandapower `World` DataFrames translate into initial Bus components.
#[derive(Clone, Copy, Debug, Default)]
pub struct PandapowerImportOptions {
    /// When `true`, legacy generator reactive limits (`PQLim`) are imported onto `LocalReactiveCtrl`
    /// (`enforce_limits = true`). When `false` (default), imported local reactive controllers are
    /// unlimited until explicitly bounded by the user.
    pub import_q_limits: bool,
}

/// Installs the Constraint SubWorld matrix compiler into [`KronHost`]'s [`SolverCompile`] schedule.
///
/// Automatically installs [`ConstraintValidationPlugin`], [`SlackControlPlugin`], and
/// [`MeshedPvPlugin`], and compiles Bus Entities + Augmented-Node Entities directly into
/// `HostGrid` + `MatrixWorkspace<S>` right before Newton starts.
pub struct ConstraintWorldPlugin<S: Solve + Default + Send + Sync + 'static = DefaultSolver> {
    _marker: PhantomData<S>,
}

impl<S: Solve + Default + Send + Sync + 'static> Default for ConstraintWorldPlugin<S> {
    fn default() -> Self {
        Self {
            _marker: PhantomData,
        }
    }
}

impl<S: Solve + Default + Send + Sync + 'static> Plugin for ConstraintWorldPlugin<S> {
    fn build(&self, app: &mut App) {
        if !app.is_plugin_added::<SlackControlPlugin>() {
            app.add_plugins(SlackControlPlugin);
        }
        if !app.is_plugin_added::<ConstraintValidationPlugin>() {
            app.add_plugins(ConstraintValidationPlugin);
        }
        if !app.is_plugin_added::<MeshedPvPlugin>() {
            app.add_plugins(MeshedPvPlugin);
        }
        app.add_systems(
            SolverCompile,
            compile_constraint_world_system::<S>.in_set(CompileSet::BuildHostGrid),
        );
    }
}

// ============================================================================
// Pandapower World -> Constraint SubWorld DataFrame Importer
// ============================================================================

impl<S: Solve + Default + Send + Sync + 'static> KronHostBuilder<S> {
    /// Construct a [`KronHostBuilder`] backed by a dedicated Constraint SubWorld imported from
    /// a legacy pandapower `World` (treated strictly as an input DataFrame).
    ///
    /// No `HostGrid` / `J_0` is compiled yet: users may freely add, remove, or replace any Bus
    /// constraint component or spawn external [`DistributedSlack`] / [`CoordinatedRvc`] entities
    /// before calling `solve()`.
    pub fn from_pandapower_world(
        source_world: &mut World,
        opts: PandapowerImportOptions,
    ) -> Result<Self, String> {
        ensure_prepared_powerflow_mat(source_world)?;

        let sbase = source_world
            .get_resource::<PFCommonData>()
            .ok_or("ConstraintWorld import requires PFCommonData in source World")?
            .sbase;
        let inv_s_base = 1.0 / sbase;

        let original_to_merged = source_world
            .get_resource::<NodeAggRes>()
            .map(|a| a.original_to_merged.clone());
        let merged_index = |i: usize| original_to_merged.as_ref().map_or(i, |map| map[i]);

        let mat = source_world.resource::<PowerFlowMat>().clone();
        let n_bus = mat.v_bus_init.len();
        if n_bus == 0 {
            return Err("ConstraintWorld import: empty network (0 buses)".into());
        }

        // 1. Unpermute `PowerFlowMat.y_bus` into pure 0..n_bus original/merged bus order.
        let y_bus_orig = unpermute_csc_matrix(&mat.y_bus, &mat.to_perm, &mat.from_perm);
        let (island_of_bus, n_islands) = compute_orig_islands(&y_bus_orig);

        // 2. Collect read-only source Bus entities & generator Q-limits from the source DataFrame.
        let n_lookup = source_world
            .get_resource::<NodeLookup>()
            .map_or(n_bus, |l| l.len());
        let mut orig_bus_entities = vec![None; n_lookup.max(n_bus)];
        {
            let mut q = source_world.query::<(Entity, &BusMatrixIndex, Option<&OutOfService>)>();
            for (entity, idx, oos) in q.iter(source_world) {
                if oos.is_some() {
                    continue;
                }
                let m = merged_index(idx.0);
                if m < orig_bus_entities.len() && orig_bus_entities[m].is_none() {
                    orig_bus_entities[m] = Some(entity);
                }
            }
        }

        let mut bus_q_limits: Vec<Option<BusQLimits>> = vec![None; n_bus];
        let mut gen_v_set: Vec<Option<f64>> = vec![None; n_bus];
        if opts.import_q_limits {
            let mut q_gen = source_world.query_filtered::<(
                &TargetBusMatrixIndex,
                &TargetVmPu,
                Option<&PQLim>,
            ), (With<TargetPMW>, Without<OutOfService>)>();
            for (bus, vm, lim) in q_gen.iter(source_world) {
                let m = merged_index(bus.0);
                if m >= n_bus {
                    continue;
                }
                gen_v_set[m] = Some(vm.0);
                let (min_mvar, max_mvar) =
                    lim.map_or((f64::NEG_INFINITY, f64::INFINITY), |l| (l.q.min, l.q.max));
                let entry = bus_q_limits[m].get_or_insert(BusQLimits {
                    min_pu: 0.0,
                    max_pu: 0.0,
                });
                entry.min_pu += min_mvar * inv_s_base;
                entry.max_pu += max_mvar * inv_s_base;
            }
        }

        let catalog = HostEntityCatalog {
            orig_bus_entities,
            host_bus_entities: Vec::new(),
        };
        let topo = ConstraintTopology {
            n_bus,
            sbase,
            y_bus_orig,
            island_of_bus: island_of_bus.clone(),
            n_islands,
            last_fingerprint: None,
        };

        // 3. Build KronHost with an empty HostGrid placeholder (compiled later in SolverCompile!).
        let mut builder = Self::new(HostGrid::empty(n_bus, sbase), catalog);
        builder = builder.insert_resource(topo);

        // 4. Populate the Constraint SubWorld with 0..n_bus Bus Entities + translated local constraints.
        let n_active_legacy = mat.npq + mat.npv;
        let mut orig_to_entity = Vec::with_capacity(n_bus);
        {
            let world = builder.world_mut();
            for orig in 0..n_bus {
                let m_perm = mat.to_perm[orig];
                let s_fixed_pu = mat.s_bus[m_perm];
                let v_init = mat.v_bus_init[m_perm];
                let ent = world
                    .spawn((
                        HostOrigBus(orig),
                        HostBusIndex(orig),
                        PermIdx(orig),
                        HostIslandId(island_of_bus[orig]),
                        BusNodalBase { s_fixed_pu, v_init },
                    ))
                    .id();

                let q_ctrl = match bus_q_limits[orig] {
                    Some(lim) if lim.min_pu.is_finite() || lim.max_pu.is_finite() => {
                        LocalReactiveCtrl::bounded(0.0, lim.min_pu, lim.max_pu)
                    }
                    _ => LocalReactiveCtrl::unlimited(),
                };

                if m_perm >= n_active_legacy {
                    // Translate legacy ExtGrid/Slack -> DynamicNode + local PinVa + PinVm components
                    world.entity_mut(ent).insert((
                        DynamicNode,
                        PinVa {
                            target_va_rad: v_init.arg(),
                        },
                        LocalActiveSlack::unlimited(),
                        LocalPReaction::default(),
                        PinVm {
                            target_vm_pu: v_init.norm(),
                        },
                        q_ctrl,
                        LocalQReaction::default(),
                    ));
                } else if m_perm >= mat.npq {
                    // Translate legacy PV generator -> DynamicNode + local PinVm component
                    let v_set = gen_v_set[orig].unwrap_or_else(|| v_init.norm());
                    world.entity_mut(ent).insert((
                        DynamicNode,
                        PinVm {
                            target_vm_pu: v_set,
                        },
                        q_ctrl,
                        LocalQReaction::default(),
                    ));
                } else {
                    // Pure load / transit bus -> StaticNode (lives in Static PQ Archetype table!)
                    world.entity_mut(ent).insert(StaticNode);
                }
                orig_to_entity.push(Some(ent));
            }
            let perm_to_entity: Vec<Entity> = orig_to_entity.iter().map(|e| e.unwrap()).collect();
            world.insert_resource(HostBusEntities {
                perm_to_entity,
                orig_to_entity,
                island_of_perm: island_of_bus,
                n_islands,
            });
        }

        builder = builder.add_plugin(ConstraintWorldPlugin::<S>::default());
        Ok(builder)
    }
}

impl<S: Solve + Default + Send + Sync + 'static> KronHost<S> {
    /// Convenience constructor building a Constraint-SubWorld [`KronHost`] directly from a
    /// pandapower `World` (using default Wavefront Schur backend).
    pub fn from_pandapower_world(
        source_world: &mut World,
        opts: PandapowerImportOptions,
    ) -> Result<Self, String> {
        Ok(KronHostBuilder::<S>::from_pandapower_world(source_world, opts)?.build())
    }

    /// Direct mutable access to a Bus Entity's [`BusNodalBase`] (`s_fixed_pu`, `v_init`) by stable
    /// original bus ID `orig_bus`.
    pub fn bus_nodal_base_mut(&mut self, orig_bus: usize) -> &mut BusNodalBase {
        let ent = self
            .bus_entity(orig_bus)
            .expect("ConstraintWorldPlugin / HostBusEntities must be installed");
        self.world_mut()
            .get_mut::<BusNodalBase>(ent)
            .expect("Bus entity must carry BusNodalBase")
            .into_inner()
    }

    /// Remove local phase-angle pin & active-power actuator from Bus `orig_bus`.
    pub fn clear_bus_angle_pin(&mut self, orig_bus: usize) {
        if let Some(ent) = self.bus_entity(orig_bus) {
            self.world_mut()
                .entity_mut(ent)
                .remove::<(PinVa, LocalActiveSlack, LocalPReaction)>();
        }
    }

    /// Remove local voltage-magnitude pin & reactive-power actuator from Bus `orig_bus`.
    pub fn clear_bus_voltage_pin(&mut self, orig_bus: usize) {
        if let Some(ent) = self.bus_entity(orig_bus) {
            self.world_mut()
                .entity_mut(ent)
                .remove::<(PinVm, LocalReactiveCtrl, LocalQReaction)>();
        }
    }

    /// Explicitly move Bus `orig_bus` into the [`StaticNode`] Archetype table (frozen at compile time;
    /// e.g., freezes an unbounded generator bus into a real Static PV / Static Slack in `J_static`).
    pub fn mark_bus_static(&mut self, orig_bus: usize) {
        if let Some(ent) = self.bus_entity(orig_bus) {
            self.world_mut()
                .entity_mut(ent)
                .remove::<DynamicNode>()
                .insert(StaticNode);
        }
    }

    /// Explicitly move Bus `orig_bus` into the [`DynamicNode`] Archetype table (can switch modes /
    /// enforce limits / live in the Global Augmented Region).
    pub fn mark_bus_dynamic(&mut self, orig_bus: usize) {
        if let Some(ent) = self.bus_entity(orig_bus) {
            self.world_mut()
                .entity_mut(ent)
                .remove::<StaticNode>()
                .insert(DynamicNode);
        }
    }

    /// Move every unbounded bus entity (no bounded P/Q limits and not `Qtheta`) into the
    /// [`StaticNode`] Archetype table — convenient for pure unconstrained AC power flow
    /// (`n_dyn = 0`, `n_aux = 0`, bare-metal static `[PQ | PV]`).
    pub fn mark_all_unbounded_buses_static(&mut self) {
        let targets: Vec<Entity> = {
            let mut q = self.world_mut().query_filtered::<(
                Entity,
                Option<&PinVa>,
                Option<&PinVm>,
                Option<&LocalActiveSlack>,
                Option<&LocalReactiveCtrl>,
            ), With<DynamicNode>>();
            q.iter(self.world())
                .filter_map(|(ent, va, vm, lp, lq)| {
                    let bounded = lp.is_some_and(|a| a.enforce_limits)
                        || lq.is_some_and(|q| q.enforce_limits);
                    let qtheta = va.is_some() && vm.is_none();
                    (!bounded && !qtheta).then_some(ent)
                })
                .collect()
        };
        for ent in targets {
            self.world_mut()
                .entity_mut(ent)
                .remove::<DynamicNode>()
                .insert(StaticNode);
        }
    }

    /// Remove ALL local voltage/angle constraints from Bus `orig_bus` and return it to [`StaticNode`].
    pub fn clear_bus_constraints(&mut self, orig_bus: usize) {
        self.clear_bus_angle_pin(orig_bus);
        self.clear_bus_voltage_pin(orig_bus);
        self.mark_bus_static(orig_bus);
    }

    /// Pin ANY Bus `orig_bus` as a full fixed `(theta, |V|)` Slack boundary (marks it [`DynamicNode`]).
    pub fn pin_bus_slack(&mut self, orig_bus: usize, target_vm_pu: f64, target_va_rad: f64) {
        self.mark_bus_dynamic(orig_bus);
        self.pin_active_angle(orig_bus, target_va_rad);
        self.pin_pq_voltage(orig_bus, target_vm_pu);
    }

    /// Spawn a self-contained 1-port VSC element (`VscPlugin`) attached to stable original bus `orig_bus`.
    ///
    /// `SolverCompile` automatically keeps `PowerPort.bus` synchronized with `orig_to_perm[orig_bus]`.
    pub fn spawn_vsc_on_bus(
        &mut self,
        orig_bus: usize,
        conv: VscConverter,
        ctrl: VscControl,
        valve: Option<VscValveLimits>,
        dc_env: Option<VscDcEnvelope>,
    ) -> Entity {
        let perm = self.bus_perm(orig_bus).unwrap_or(orig_bus);
        let mut em = self.world_mut().spawn((
            HostOrigBus(orig_bus),
            PowerPort::new(perm),
            PortStamp::default(),
            conv,
            ctrl,
            VscState::default(),
        ));
        if let Some(v) = valve {
            em.insert(v);
        }
        if let Some(d) = dc_env {
            em.insert(d);
        }
        em.id()
    }

    /// Spawn a self-contained 1-port BESS Storage element (`StoragePlugin`) attached to `orig_bus`.
    ///
    /// `SolverCompile` automatically keeps `PowerPort.bus` synchronized with `orig_to_perm[orig_bus]`.
    pub fn spawn_storage_on_bus(
        &mut self,
        orig_bus: usize,
        storage: Storage,
        state: StorageState,
    ) -> Entity {
        let perm = self.bus_perm(orig_bus).unwrap_or(orig_bus);
        self.world_mut()
            .spawn((
                HostOrigBus(orig_bus),
                PowerPort::new(perm),
                PortStamp::default(),
                storage,
                state,
            ))
            .id()
    }
}

// ============================================================================
// MatrixCompile System: Constraint SubWorld -> Reduced-Dimension Nodal Matrix
// ============================================================================

#[derive(Clone, Copy, PartialEq, Eq)]
enum CompiledPartition {
    FullDof,
    StaticPv,
    StaticSlack,
}

#[allow(clippy::too_many_arguments)]
fn compile_constraint_world_system<S: Solve + Default + Send + Sync + 'static>(world: &mut World) {
    if !world.contains_resource::<ConstraintTopology>() {
        return;
    }
    if world.resource::<HostState>().last_error.is_some() {
        return;
    }

    let (n_bus, sbase, n_islands, island_of_bus, prev_fp) = {
        let topo = world.resource::<ConstraintTopology>();
        (
            topo.n_bus,
            topo.sbase,
            topo.n_islands,
            topo.island_of_bus.clone(),
            topo.last_fingerprint,
        )
    };

    // 1. Read the two disjoint ECS Archetype tables (`Without<DynamicNode>` vs `With<DynamicNode>`) directly!
    let mut bus_ent_by_orig = vec![Entity::PLACEHOLDER; n_bus];
    let mut nodal_base = vec![
        BusNodalBase {
            s_fixed_pu: Complex64::new(0.0, 0.0),
            v_init: Complex64::new(1.0, 0.0),
        };
        n_bus
    ];
    let mut is_dynamic_tag = vec![false; n_bus];
    let mut pin_va: Vec<Option<PinVa>> = vec![None; n_bus];
    let mut act_p: Vec<Option<LocalActiveSlack>> = vec![None; n_bus];
    let mut pin_vm: Vec<Option<PinVm>> = vec![None; n_bus];
    let mut act_q: Vec<Option<LocalReactiveCtrl>> = vec![None; n_bus];

    {
        let mut q_static = world.query_filtered::<(
            Entity,
            &HostOrigBus,
            &BusNodalBase,
            Option<&PinVa>,
            Option<&LocalActiveSlack>,
            Option<&PinVm>,
            Option<&LocalReactiveCtrl>,
        ), Without<DynamicNode>>();
        for (ent, orig, base, va, lp, vm, lq) in q_static.iter(world) {
            let b = orig.0;
            if b < n_bus {
                bus_ent_by_orig[b] = ent;
                nodal_base[b] = *base;
                is_dynamic_tag[b] = false;
                pin_va[b] = va.copied();
                act_p[b] = lp.copied();
                pin_vm[b] = vm.copied();
                act_q[b] = lq.copied();
            }
        }
    }
    {
        let mut q_dyn = world.query_filtered::<(
            Entity,
            &HostOrigBus,
            &BusNodalBase,
            Option<&PinVa>,
            Option<&LocalActiveSlack>,
            Option<&PinVm>,
            Option<&LocalReactiveCtrl>,
        ), With<DynamicNode>>();
        for (ent, orig, base, va, lp, vm, lq) in q_dyn.iter(world) {
            let b = orig.0;
            if b < n_bus {
                bus_ent_by_orig[b] = ent;
                nodal_base[b] = *base;
                is_dynamic_tag[b] = true;
                pin_va[b] = va.copied();
                act_p[b] = lp.copied();
                pin_vm[b] = vm.copied();
                act_q[b] = lq.copied();
            }
        }
    }

    let global_dynamic_mode = world.contains_resource::<GlobalAssemblyWorkspace>();

    let mut dist_slack_sensor: Vec<Option<f64>> = vec![None; n_bus];
    {
        let mut q = world.query::<&DistributedSlack>();
        for ds in q.iter(world) {
            if ds.sensor_orig < n_bus {
                dist_slack_sensor[ds.sensor_orig] = Some(ds.target_va_rad);
            }
        }
    }

    let mut island_has_gfm_vsc = vec![false; n_islands];
    {
        let mut q = world.query::<(Option<&HostOrigBus>, &PowerPort, &VscConverter, &VscControl)>();
        for (orig, port, conv, ctrl) in q.iter(world) {
            if conv.in_service
                && matches!(
                    ctrl.active,
                    super::plugins::VscActiveControl::GfmAngle { .. }
                )
            {
                let b = orig.map_or(port.bus, |o| o.0);
                if b < n_bus {
                    island_has_gfm_vsc[island_of_bus[b]] = true;
                }
            }
        }
    }

    // 2. Partition directly from the two ECS Archetype tables (`StaticNode` vs `DynamicNode`)!
    //    - `StaticNode` table: compiles into `J_static` (`FullDof` / real `StaticPv` / `StaticSlack`).
    //    - `DynamicNode` table:
    //      - Global backend -> enters the Dynamic Augmented Region (`DynamicAugmentedBus`).
    //      - Schur backend  -> statically reduced in `J_0` + on-demand `MeshedPvSpec` / `BorderTable`.
    let mut part = vec![CompiledPartition::FullDof; n_bus];
    let mut is_dynamic_augmented = vec![false; n_bus];
    let mut island_va_count = vec![0usize; n_islands];
    for b in 0..n_bus {
        if pin_va[b].is_some() || dist_slack_sensor[b].is_some() {
            island_va_count[island_of_bus[b]] += 1;
        }
    }

    if global_dynamic_mode {
        for b in 0..n_bus {
            if is_dynamic_tag[b] {
                part[b] = CompiledPartition::StaticSlack;
                is_dynamic_augmented[b] = true;
            } else if pin_va[b].is_some() && pin_vm[b].is_some() {
                part[b] = CompiledPartition::StaticSlack;
            } else if pin_vm[b].is_some() {
                part[b] = CompiledPartition::StaticPv;
            }
        }
    } else {
        let mut island_has_static_slack = vec![false; n_islands];
        for b in 0..n_bus {
            let has_unbounded_local_va =
                pin_va[b].is_some() && act_p[b].is_some_and(|a| !a.enforce_limits);
            let is_ds_sensor = dist_slack_sensor[b].is_some();
            if has_unbounded_local_va || is_ds_sensor {
                part[b] = CompiledPartition::StaticSlack;
                island_has_static_slack[island_of_bus[b]] = true;
            } else if pin_vm[b].is_some() {
                part[b] = CompiledPartition::StaticPv;
            }
        }
        for b in 0..n_bus {
            let isl = island_of_bus[b];
            if !island_has_static_slack[isl] && !island_has_gfm_vsc[isl] && pin_va[b].is_some() {
                part[b] = CompiledPartition::StaticSlack;
                island_has_static_slack[isl] = true;
            }
        }
    }

    // Collect external augmented entities (Segment 5: `perm ∈ n_host .. n_host + n_aux`) in deterministic order.
    let mut aux_entities: Vec<Entity> = Vec::new();
    let mut non_aux_vscs: Vec<Entity> = Vec::new();
    {
        let mut q = world.query_filtered::<Entity, With<DistributedSlack>>();
        let mut ents: Vec<Entity> = q.iter(world).collect();
        ents.sort_unstable();
        aux_entities.extend(ents);
    }
    {
        let mut q = world.query_filtered::<Entity, With<CoordinatedRvc>>();
        let mut ents: Vec<Entity> = q.iter(world).collect();
        ents.sort_unstable();
        aux_entities.extend(ents);
    }
    {
        let mut q = world.query::<(Entity, &VscConverter, &VscControl)>();
        let mut pcc_vscs: Vec<Entity> = Vec::new();
        for (ent, conv, ctrl) in q.iter(world) {
            if conv.in_service && matches!(ctrl.reactive, VscReactiveControl::PccVoltage { .. }) {
                pcc_vscs.push(ent);
            } else {
                non_aux_vscs.push(ent);
            }
        }
        pcc_vscs.sort_unstable();
        aux_entities.extend(pcc_vscs);
    }

    // 3. Compute structural + setpoint fingerprint so repeated solves skip recompilation completely.
    let mut hasher = DefaultHasher::new();
    global_dynamic_mode.hash(&mut hasher);
    aux_entities.len().hash(&mut hasher);
    for &ent in &aux_entities {
        ent.to_bits().hash(&mut hasher);
    }
    for b in 0..n_bus {
        (part[b] as u8).hash(&mut hasher);
        is_dynamic_tag[b].hash(&mut hasher);
        is_dynamic_augmented[b].hash(&mut hasher);
        nodal_base[b].s_fixed_pu.re.to_bits().hash(&mut hasher);
        nodal_base[b].s_fixed_pu.im.to_bits().hash(&mut hasher);
        nodal_base[b].v_init.re.to_bits().hash(&mut hasher);
        nodal_base[b].v_init.im.to_bits().hash(&mut hasher);
        if let Some(va) = pin_va[b] {
            1u8.hash(&mut hasher);
            va.target_va_rad.to_bits().hash(&mut hasher);
        }
        if let Some(ds_va) = dist_slack_sensor[b] {
            2u8.hash(&mut hasher);
            ds_va.to_bits().hash(&mut hasher);
        }
        if let Some(vm) = pin_vm[b] {
            3u8.hash(&mut hasher);
            vm.target_vm_pu.to_bits().hash(&mut hasher);
        }
        if let Some(lp) = act_p[b] {
            lp.enforce_limits.hash(&mut hasher);
            lp.min_pu.to_bits().hash(&mut hasher);
            lp.max_pu.to_bits().hash(&mut hasher);
        }
        if let Some(lq) = act_q[b] {
            lq.enforce_limits.hash(&mut hasher);
            lq.min_pu.to_bits().hash(&mut hasher);
            lq.max_pu.to_bits().hash(&mut hasher);
        }
    }
    let fp = hasher.finish();
    if prev_fp == Some(fp) {
        return;
    }

    // 4. Build strictly contiguous 5-segment permutation:
    //    `[0..npq StaticPQ | npq..n_active StaticPV | n_active..n_static_buses StaticSlack | n_static_buses..n_host DynamicNode | n_host..n_host+n_aux Aux]`.
    let mut perm_to_orig = Vec::with_capacity(n_bus);
    let mut orig_to_perm = vec![0usize; n_bus];
    for b in 0..n_bus {
        if part[b] == CompiledPartition::FullDof {
            orig_to_perm[b] = perm_to_orig.len();
            perm_to_orig.push(b);
        }
    }
    let npq = perm_to_orig.len();
    for b in 0..n_bus {
        if part[b] == CompiledPartition::StaticPv {
            orig_to_perm[b] = perm_to_orig.len();
            perm_to_orig.push(b);
        }
    }
    let npv = perm_to_orig.len() - npq;
    let n_active = npq + npv;
    for b in 0..n_bus {
        if part[b] == CompiledPartition::StaticSlack && !is_dynamic_augmented[b] {
            orig_to_perm[b] = perm_to_orig.len();
            perm_to_orig.push(b);
        }
    }
    let n_static_slack = perm_to_orig.len() - n_active;
    for b in 0..n_bus {
        if is_dynamic_augmented[b] {
            orig_to_perm[b] = perm_to_orig.len();
            perm_to_orig.push(b);
        }
    }
    let n_dyn = perm_to_orig.len() - (n_active + n_static_slack);
    let n_aux = aux_entities.len();
    let any_gfm = island_has_gfm_vsc.iter().any(|&g| g);
    if !global_dynamic_mode && ((n_active >= n_bus && !any_gfm) || (npv + 2 * npq) == 0) {
        world.resource_mut::<HostState>().last_error = Some(
            "ConstraintCompileError: compiled matrix has empty active set or zero angle reference"
                .into(),
        );
        return;
    }

    // 5. Permute pure `y_bus_orig` -> `y_host`, build `mirror`, `j_pat`, `s_base_pu`, `v_init`.
    let y_host = {
        let topo = world.resource::<ConstraintTopology>();
        permute_csc_matrix(&topo.y_bus_orig, &orig_to_perm, &perm_to_orig)
    };
    let mirror = mirror_positions(&y_host);
    let j_pat =
        JacobianCache::build_from_permuted(y_host.col_offsets(), y_host.row_indices(), npv, npq);

    let mut s_base_pu = Vec::with_capacity(n_bus);
    let mut v_init = Vec::with_capacity(n_bus);
    let mut perm_to_entity = Vec::with_capacity(n_bus);
    let mut island_of_perm = Vec::with_capacity(n_bus);
    let mut meshed_specs: Vec<MeshedPvSpec> = Vec::new();

    for (perm, &orig) in perm_to_orig.iter().enumerate() {
        let base = nodal_base[orig];
        s_base_pu.push(base.s_fixed_pu);
        let vm = pin_vm[orig].map_or_else(|| base.v_init.norm().max(1e-3), |p| p.target_vm_pu);
        let va = if let Some(p) = pin_va[orig] {
            p.target_va_rad
        } else if let Some(ds_va) = dist_slack_sensor[orig] {
            ds_va
        } else {
            base.v_init.arg()
        };
        v_init.push(Complex64::from_polar(vm, va));
        perm_to_entity.push(bus_ent_by_orig[orig]);
        island_of_perm.push(island_of_bus[orig]);

        // In Schur mode: auto-compile on-demand `MeshedPvSpec` for statically reduced PV/Slack buses.
        // In Global Dynamic mode: ZERO `MeshedPvSpec` — dynamic buses emit native augmented ports instead!
        if !global_dynamic_mode && perm >= npq {
            let need_free_vm = perm >= n_active && pin_vm[orig].is_none();
            let bounded_q = act_q[orig].filter(|q| q.enforce_limits);
            if need_free_vm || bounded_q.is_some() {
                let (q_min_pu, q_max_pu) = if need_free_vm {
                    (0.0, 0.0)
                } else {
                    let q = bounded_q.unwrap();
                    (q.min_pu, q.max_pu)
                };
                let b_scale = diag_abs_b_csc(&y_host, perm).max(1.0);
                let src_ent = world
                    .resource::<HostEntityCatalog>()
                    .orig_bus_entities
                    .get(orig)
                    .copied()
                    .flatten();
                meshed_specs.push(MeshedPvSpec::new(
                    LocalPvSpec {
                        perm_bus: perm,
                        orig_bus: orig,
                        v_set_pu: vm,
                        q_fixed_pu: base.s_fixed_pu.im,
                        q_min_pu,
                        q_max_pu,
                        b_scale,
                    },
                    src_ent,
                ));
            }
        }
    }

    // 6. Synchronize compiled `PermIdx` (`0..n_host` for buses, `n_host..n_host+n_aux` for external aux)
    //    & `DynamicAugmentedBus` tags onto Bus, 1-Port Device, & Augmented Entities.
    for (perm, &ent) in perm_to_entity.iter().enumerate() {
        let orig = perm_to_orig[perm];
        if let Some(mut idx) = world.get_mut::<HostBusIndex>(ent) {
            idx.0 = perm;
        }
        world.entity_mut(ent).insert(PermIdx(perm));
        if is_dynamic_augmented[orig] {
            let sole_va = pin_va[orig].is_some()
                && island_va_count[island_of_bus[orig]] == 1
                && !island_has_gfm_vsc[island_of_bus[orig]];
            world.entity_mut(ent).insert(DynamicAugmentedBus {
                sole_va_on_island: sole_va,
                ..Default::default()
            });
        } else {
            world.entity_mut(ent).remove::<DynamicAugmentedBus>();
        }
    }
    for (a, &ent) in aux_entities.iter().enumerate() {
        world.entity_mut(ent).insert(PermIdx(n_bus + a));
    }
    for &ent in &non_aux_vscs {
        world.entity_mut(ent).remove::<PermIdx>();
    }
    {
        // Keep all 1-port device entities (`VscConverter`, `Storage`, etc.) synced to compiled `perm`!
        let mut q = world.query::<(&HostOrigBus, &mut PowerPort)>();
        for (orig, mut port) in q.iter_mut(world) {
            if orig.0 < n_bus {
                port.bus = orig_to_perm[orig.0];
            }
        }
    }
    {
        let mut q = world.query::<&mut DistributedSlack>();
        for mut ds in q.iter_mut(world) {
            ds.sensor_perm = orig_to_perm[ds.sensor_orig];
            for m in &mut ds.members {
                m.perm = orig_to_perm[m.orig];
            }
        }
    }
    {
        let mut q = world.query::<&mut CoordinatedRvc>();
        for mut rvc in q.iter_mut(world) {
            rvc.sensor_perm = orig_to_perm[rvc.sensor_orig];
            for m in &mut rvc.members {
                m.perm = orig_to_perm[m.orig];
            }
        }
    }

    // 7. Replace auto-compiled `MeshedPvSpec` entities cleanly.
    let stale_meshed: Vec<Entity> = {
        let mut q = world.query_filtered::<Entity, With<CompiledMeshedPv>>();
        q.iter(world).collect()
    };
    for ent in stale_meshed {
        world.despawn(ent);
    }
    for spec in meshed_specs {
        world.spawn((spec, MeshedPvState::default(), CompiledMeshedPv));
    }

    // 8. Install freshly compiled `HostGrid`, `HostState`, `MatrixWorkspace<S>`, and mark borders dirty.
    let s_dir_pu = s_base_pu.clone();
    {
        let mut cat = world.resource_mut::<HostEntityCatalog>();
        cat.host_bus_entities = perm_to_orig
            .iter()
            .map(|&orig| cat.orig_bus_entities.get(orig).copied().flatten())
            .collect();
    }
    let grid = HostGrid {
        n_host: n_bus,
        npq,
        npv,
        n_static_slack,
        n_dyn,
        n_aux,
        sbase,
        y_host,
        mirror,
        j_pat,
        s_base_pu,
        s_dir_pu,
        v_init,
        perm_to_orig,
        orig_to_host_perm: orig_to_perm,
        n_orig_buses: n_bus,
    };

    let state = HostState::from_grid(&grid);
    let ws = MatrixWorkspace::<S>::from_grid(&grid);
    {
        let mut buses = world.resource_mut::<HostBusEntities>();
        buses.perm_to_entity = perm_to_entity;
        buses.island_of_perm = island_of_perm;
    }
    world.insert_resource(grid);
    world.insert_resource(state);
    world.insert_resource(ws);
    world.insert_resource(PortStampTable::new(n_bus));
    world.insert_resource(BorderTable::new(n_bus));
    world.resource_mut::<CustomBorderRegistry>().dirty = true;
    if let Some(mut native) = world.get_resource_mut::<NativeGlobalWorkspace>() {
        native.invalidate();
    }
    world.resource_mut::<ConstraintTopology>().last_fingerprint = Some(fp);
}

// ============================================================================
// Pure Linear-Time CSC Permutation & Island Helpers
// ============================================================================

fn unpermute_csc_matrix(
    y_perm: &CscMatrix<Complex64>,
    orig_to_perm: &[usize],
    perm_to_orig: &[usize],
) -> CscMatrix<Complex64> {
    let n = orig_to_perm.len();
    let cp = y_perm.col_offsets();
    let ri = y_perm.row_indices();
    let vals = y_perm.values();

    let mut out_cp = Vec::with_capacity(n + 1);
    let mut out_ri = Vec::with_capacity(vals.len());
    let mut out_vals = Vec::with_capacity(vals.len());
    let mut col_buf: Vec<(usize, Complex64)> = Vec::new();

    out_cp.push(0);
    for &p_col in orig_to_perm.iter().take(n) {
        col_buf.clear();
        for k in cp[p_col]..cp[p_col + 1] {
            col_buf.push((perm_to_orig[ri[k]], vals[k]));
        }
        col_buf.sort_unstable_by_key(|&(r, _)| r);
        for &(r, v) in &col_buf {
            out_ri.push(r);
            out_vals.push(v);
        }
        out_cp.push(out_ri.len());
    }
    CscMatrix::try_from_csc_data(n, n, out_cp, out_ri, out_vals)
        .expect("unpermuted Y_bus CSC must be valid")
}

fn permute_csc_matrix(
    y_orig: &CscMatrix<Complex64>,
    orig_to_perm: &[usize],
    perm_to_orig: &[usize],
) -> CscMatrix<Complex64> {
    let n = perm_to_orig.len();
    let cp = y_orig.col_offsets();
    let ri = y_orig.row_indices();
    let vals = y_orig.values();

    let mut out_cp = Vec::with_capacity(n + 1);
    let mut out_ri = Vec::with_capacity(vals.len());
    let mut out_vals = Vec::with_capacity(vals.len());
    let mut col_buf: Vec<(usize, Complex64)> = Vec::new();

    out_cp.push(0);
    for &orig_col in perm_to_orig.iter().take(n) {
        col_buf.clear();
        for k in cp[orig_col]..cp[orig_col + 1] {
            col_buf.push((orig_to_perm[ri[k]], vals[k]));
        }
        col_buf.sort_unstable_by_key(|&(r, _)| r);
        for &(r, v) in &col_buf {
            out_ri.push(r);
            out_vals.push(v);
        }
        out_cp.push(out_ri.len());
    }
    CscMatrix::try_from_csc_data(n, n, out_cp, out_ri, out_vals)
        .expect("permuted Y_host CSC must be valid")
}

#[inline]
fn diag_abs_b_csc(y: &CscMatrix<Complex64>, col: usize) -> f64 {
    let s = y.col_offsets()[col];
    let e = y.col_offsets()[col + 1];
    for p in s..e {
        if y.row_indices()[p] == col {
            return y.values()[p].im.abs();
        }
    }
    1.0
}

fn compute_orig_islands(y: &CscMatrix<Complex64>) -> (Vec<usize>, usize) {
    let n = y.ncols();
    let mut island_of = vec![usize::MAX; n];
    let mut queue = std::collections::VecDeque::new();
    let mut n_islands = 0usize;
    for start in 0..n {
        if island_of[start] != usize::MAX {
            continue;
        }
        let isl = n_islands;
        n_islands += 1;
        island_of[start] = isl;
        queue.push_back(start);
        while let Some(u) = queue.pop_front() {
            let s = y.col_offsets()[u];
            let e = y.col_offsets()[u + 1];
            for p in s..e {
                let v = y.row_indices()[p];
                if v != u && island_of[v] == usize::MAX && y.values()[p].norm_sqr() > 1e-24 {
                    island_of[v] = isl;
                    queue.push_back(v);
                }
            }
        }
    }
    (island_of, n_islands)
}
