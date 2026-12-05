//! Entity-oriented N-1 orchestration over a borrowed, immutable prepared baseline.
use super::{
    BranchIdentity, BridgeCut, N1Config, N1EventBatch, N1Initialization, N1QlimBackend,
    N1Reporting, N1Summary, PreparedN1, execution::run_round,
};
use crate::{
    basic::ecs::elements::{BusMatrixIndex, NodeAggRes, OutOfService, TargetBusMatrixIndex},
    kron_ecs::{EntityRemoteGroup, extract::ensure_prepared_powerflow_mat},
    qlim::model::{QlimOptions, RemoteVoltageGroup, RemoteVoltageMember},
};
use bevy_ecs::entity::Entity;
use bevy_ecs::world::World;
use std::{
    collections::{HashMap, HashSet},
    fmt,
};

/// Independent single-device outages. Each entity defines one scenario in which
/// that device is OutOfService; the source World keeps its baseline state.
#[derive(Clone, Debug, Default)]
pub struct N1FaultSet {
    outages: Vec<Entity>,
}
impl N1FaultSet {
    /// Preserve the first occurrence of each entity, in input order.
    pub fn out_of_service(entities: impl IntoIterator<Item = Entity>) -> Self {
        let mut seen = HashSet::new();
        Self {
            outages: entities
                .into_iter()
                .filter(|&entity| seen.insert(entity))
                .collect(),
        }
    }
    pub fn entities(&self) -> &[Entity] {
        &self.outages
    }
    pub fn len(&self) -> usize {
        self.outages.len()
    }
    pub fn is_empty(&self) -> bool {
        self.outages.is_empty()
    }
}
impl FromIterator<Entity> for N1FaultSet {
    fn from_iter<T: IntoIterator<Item = Entity>>(iter: T) -> Self {
        Self::out_of_service(iter)
    }
}

/// Per-run execution and output options.
///
/// Options never modify the prepared baseline, so the same [`N1Study`] can be
/// reused for screening, DCPF-initialized retries, and detailed inspection.
#[derive(Clone, Copy, Debug, Default)]
pub struct N1RunOptions {
    /// Worker count, batching, convergence, and reporting configuration.
    pub config: N1Config,
    /// `None` inherits the initialization selected during preparation.
    pub initialization: Option<N1Initialization>,
    /// Emit successful scenarios as well as rejected ones. Screening normally
    /// leaves this false; [`N1Study::details`] always enables it.
    pub emit_all: bool,
}

/// A bridge outage rejected before dispatch because it creates a Slackless island.
#[derive(Clone, Debug)]
pub struct N1Island {
    pub outage_index: usize,
    pub outage: BranchIdentity,
    pub outage_entity: Entity,
    pub cut: BridgeCut,
}

/// Aggregate numerical results plus topology-rejected scenarios.
///
/// Passed, constraint-violated, numerically failed, and islanded scenarios are
/// disjoint categories whose counts sum to [`N1StudyReport::processed`]. Numerical
/// events travel through the run callback; island records remain in this report.
#[derive(Debug, Default)]
pub struct N1StudyReport {
    /// Counts and timings for scenarios that reached numerical execution.
    pub solve: N1Summary,
    /// Bridge outages rejected before numerical execution.
    pub islands: Vec<N1Island>,
}
impl N1StudyReport {
    pub fn processed(&self) -> usize {
        self.solve.processed + self.islands.len()
    }
    pub fn passed(&self) -> usize {
        self.solve.passed()
    }
    pub fn violated(&self) -> usize {
        self.solve.violated_cases
    }
    pub fn numerical_failed(&self) -> usize {
        self.solve.failed
    }
    pub fn islanded(&self) -> usize {
        self.islands.len()
    }
    pub fn rejected(&self) -> usize {
        self.solve.rejected() + self.islands.len()
    }
}

#[derive(Debug)]
pub enum N1StudyError {
    Baseline(String),
    UnknownBranch(Entity),
    AlreadyOutOfService(Entity),
    Execution(String),
}
impl fmt::Display for N1StudyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Baseline(error) => write!(f, "N-1 baseline: {error}"),
            Self::UnknownBranch(entity) => write!(
                f,
                "fault entity {entity:?} is absent from the prepared branch catalog"
            ),
            Self::AlreadyOutOfService(entity) => write!(
                f,
                "fault entity {entity:?} is already out of service in the baseline"
            ),
            Self::Execution(error) => write!(f, "N-1 execution: {error}"),
        }
    }
}
impl std::error::Error for N1StudyError {}

/// High-level behavior borrows PreparedN1. It owns neither a World nor an App.
/// Entity lookup is built once; workers borrow the same immutable prepared data.
pub struct N1Study<'base> {
    prepared: &'base PreparedN1,
    branches: HashMap<Entity, usize>,
}
impl<'base> N1Study<'base> {
    /// Check the base once, then reuse this study for screening, DC retries and
    /// detailed runs. Entity identities refer to the prepared source World.
    pub fn new(prepared: &'base PreparedN1) -> Result<Self, N1StudyError> {
        prepared.check_baseline().map_err(N1StudyError::Baseline)?;
        let branches = prepared
            .base()
            .catalog()
            .source_entities()
            .iter()
            .copied()
            .enumerate()
            .map(|(index, entity)| (entity, index))
            .collect();
        Ok(Self { prepared, branches })
    }
    pub fn prepared(&self) -> &'base PreparedN1 {
        self.prepared
    }
    pub fn all_branch_outages(&self) -> N1FaultSet {
        let catalog = self.prepared.base().catalog();
        N1FaultSet {
            outages: self
                .prepared
                .active_branches()
                .map(|i| catalog.source_entities()[i])
                .collect(),
        }
    }

    /// Execute the fault set loaded during preparation. An unbound baseline
    /// defaults to all initially in-service branches.
    pub fn execute<F>(
        &self,
        options: N1RunOptions,
        collect: F,
    ) -> Result<N1StudyReport, N1StudyError>
    where
        F: FnMut(N1EventBatch) + Send,
    {
        if let Some(faults) = self.prepared.faults() {
            self.run(faults, options, collect)
        } else {
            self.run(&self.all_branch_outages(), options, collect)
        }
    }

    /// Resolve entities and partition numerical candidates from slackless islands.
    /// CPU and experimental GPU executors share this exact dispatch decision.
    pub fn partition(
        &self,
        faults: &N1FaultSet,
    ) -> Result<(Vec<usize>, Vec<N1Island>), N1StudyError> {
        let catalog = self.prepared.base().catalog();
        let mut candidates = Vec::with_capacity(faults.len());
        let mut islands = Vec::new();
        for &entity in faults.entities() {
            let &index = self
                .branches
                .get(&entity)
                .ok_or(N1StudyError::UnknownBranch(entity))?;
            if !catalog.in_service()[index] {
                return Err(N1StudyError::AlreadyOutOfService(entity));
            }
            if let Some(cut) = self.prepared.topology().bridge_cut(index) {
                if cut.slackless_bus_count() > 0 {
                    islands.push(N1Island {
                        outage_index: index,
                        outage: catalog.identities()[index],
                        outage_entity: entity,
                        cut,
                    });
                    continue;
                }
            }
            candidates.push(index);
        }
        Ok((candidates, islands))
    }

    /// Resolve the entity set before dispatch, classify bridge outages, and run
    /// the remaining independent scenarios on the existing scoped workers.
    pub fn run<F>(
        &self,
        faults: &N1FaultSet,
        options: N1RunOptions,
        collect: F,
    ) -> Result<N1StudyReport, N1StudyError>
    where
        F: FnMut(N1EventBatch) + Send,
    {
        let (candidates, islands) = self.partition(faults)?;
        let initialization = options
            .initialization
            .unwrap_or(self.prepared.initialization());
        let solve = run_round(
            self.prepared,
            initialization,
            options.config,
            candidates,
            options.emit_all,
            collect,
        )
        .map_err(N1StudyError::Execution)?;
        Ok(N1StudyReport { solve, islands })
    }

    /// Return every selected numerical scenario, retaining the configured
    /// Detailed rule payloads. Successful scenarios can have an empty hit list.
    pub fn details<F>(
        &self,
        faults: &N1FaultSet,
        mut options: N1RunOptions,
        collect: F,
    ) -> Result<N1StudyReport, N1StudyError>
    where
        F: FnMut(N1EventBatch) + Send,
    {
        options.config.reporting = N1Reporting::Detailed;
        options.emit_all = true;
        self.run(faults, options, collect)
    }
}

impl PreparedN1 {
    /// Bind a specific set atomically; failed validation preserves the previous set.
    pub fn load_faults(&mut self, faults: N1FaultSet) -> Result<(), N1StudyError> {
        let catalog = self.base().catalog();
        let indices: HashMap<_, _> = catalog
            .source_entities()
            .iter()
            .copied()
            .enumerate()
            .map(|(index, entity)| (entity, index))
            .collect();
        for &entity in faults.entities() {
            let &index = indices
                .get(&entity)
                .ok_or(N1StudyError::UnknownBranch(entity))?;
            if !catalog.in_service()[index] {
                return Err(N1StudyError::AlreadyOutOfService(entity));
            }
        }
        self.faults = Some(faults);
        Ok(())
    }
    pub fn faults(&self) -> Option<&N1FaultSet> {
        self.faults.as_ref()
    }
    pub fn study(&self) -> Result<N1Study<'_>, N1StudyError> {
        N1Study::new(self)
    }
}

/// Prepare resources and bind the supplied entity faults for subsequent execute().
/// The source World remains caller-owned; each entity is an independent outage.
pub fn prepare_n1_for(world: &mut World, faults: N1FaultSet) -> Result<PreparedN1, N1StudyError> {
    let mut prepared = super::prepare_n1(world).map_err(N1StudyError::Baseline)?;
    prepared.load_faults(faults)?;
    Ok(prepared)
}

/// Prepare a Box-MCP Q-limit / RVC-enabled N-1 snapshot and bind the supplied entity faults.
pub fn prepare_n1_qlim_for(
    world: &mut World,
    faults: N1FaultSet,
    remote_groups: Option<&[RemoteVoltageGroup]>,
    qlim_options: QlimOptions,
) -> Result<PreparedN1, N1StudyError> {
    prepare_n1_qlim_for_backend(
        world,
        faults,
        remote_groups,
        qlim_options,
        N1QlimBackend::default(),
    )
}

/// Prepare a Box-MCP Q-limit / RVC-enabled N-1 snapshot with an explicit [`N1QlimBackend`].
pub fn prepare_n1_qlim_for_backend(
    world: &mut World,
    faults: N1FaultSet,
    remote_groups: Option<&[RemoteVoltageGroup]>,
    qlim_options: QlimOptions,
    backend: N1QlimBackend,
) -> Result<PreparedN1, N1StudyError> {
    let mut prepared = super::prepare_n1_with_qlim_backend(
        world,
        remote_groups,
        qlim_options,
        N1Initialization::BaseAc,
        backend,
    )
    .map_err(N1StudyError::Baseline)?;
    prepared.load_faults(faults)?;
    Ok(prepared)
}

/// Prepare a Box-MCP Q-limit / RVC-enabled N-1 snapshot from entity-oriented RVC groups and faults.
pub fn prepare_n1_qlim_for_entities(
    world: &mut World,
    faults: N1FaultSet,
    remote_groups: &[EntityRemoteGroup],
    qlim_options: QlimOptions,
) -> Result<PreparedN1, N1StudyError> {
    ensure_prepared_powerflow_mat(world).map_err(N1StudyError::Baseline)?;
    let node_agg = world.get_resource::<NodeAggRes>().cloned();
    let merged = |i: usize| node_agg.as_ref().map_or(i, |a| a.original_to_merged[i]);
    let resolve_entity_bus = |w: &World, e: Entity| -> Result<usize, N1StudyError> {
        let er = w
            .get_entity(e)
            .map_err(|_| N1StudyError::Baseline(format!("RVC entity {e:?} not found")))?;
        if er.contains::<OutOfService>() {
            return Err(N1StudyError::Baseline(format!(
                "RVC entity {e:?} is out of service"
            )));
        }
        if let Some(b) = er.get::<BusMatrixIndex>() {
            return Ok(merged(b.0));
        }
        if let Some(tb) = er.get::<TargetBusMatrixIndex>() {
            return Ok(merged(tb.0));
        }
        Err(N1StudyError::Baseline(format!(
            "RVC entity {e:?} has no BusMatrixIndex or TargetBusMatrixIndex"
        )))
    };

    let mut groups = Vec::with_capacity(remote_groups.len());
    for grp in remote_groups {
        let target_bus_index = resolve_entity_bus(world, grp.target_bus)?;
        let mut members = Vec::with_capacity(grp.members.len());
        for m in &grp.members {
            let bus_index = resolve_entity_bus(world, m.entity)?;
            members.push(RemoteVoltageMember {
                bus_index,
                alpha: m.alpha,
                q_min_pu: m.q_min_pu,
                q_max_pu: m.q_max_pu,
                q0_pu: m.q0_pu,
            });
        }
        groups.push(RemoteVoltageGroup {
            target_bus_index,
            v_set_pu: grp.v_set_pu,
            members,
        });
    }
    prepare_n1_qlim_for(world, faults, Some(&groups), qlim_options)
}
