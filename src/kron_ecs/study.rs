//! `n1`-style immutable preparation and reusable dual-backend study orchestration
//! (`PreparedAugmented` -> `AugmentedStudy<'base>`) for Augmented Power Flow and CPF.
//!
//! Design invariants (aligned with `crate::n1` and `crate::lm`):
//! - [`PreparedAugmented`] is an immutable, `Arc`-shared numerical baseline extracted once from
//!   `PowerFlowMat` + `NodeAggRes` (owns neither a `World` nor an `App`).
//! - [`AugmentedStudy`] borrows `&'base PreparedAugmented`, selects [`AugmentedBackend::Global`]
//!   or [`AugmentedBackend::Schur`], and reuses its sparse symbolic/numeric workspace across
//!   repeated [`AugmentedStudy::run_pf`] and [`AugmentedStudy::run_cpf`] calls.
//! - Source `World` is never mutated unless [`apply_report_to_world`] is called explicitly.

use std::fmt;
use std::sync::Arc;

use bevy_ecs::prelude::*;

use crate::{
    basic::{
        ecs::{
            elements::{BusMatrixIndex, NodeAggRes, OutOfService, TargetBusMatrixIndex},
            network::DataOps,
            powerflow::systems::PowerFlowResult,
        },
        solver::{DefaultSolver, Solve},
    },
    cpf::CpfRunOptions,
    qlim::{
        CpfQlimOptions, CpfQlimPoint, CpfQlimReport, QlimOptions, QlimReport, QlimTimings,
        RemoteGroupStatus, RemoteVoltageGroup, RemoteVoltageMember,
    },
};

use super::{
    contract::{HostSolveOptions, HostState},
    cpf_adapter::{CpfBorderPlugin, KronCpfKernel},
    extract::{ExtractedGridBundle, ensure_prepared_powerflow_mat},
    global::GlobalAugmentedMatrixPlugin,
    host::KronHost,
    plugins::{
        PoiRvcStarSpec, PoiRvcStarState, QlimControlConfig, RemoteRvcCommand, RemoteRvcCommandPipe,
        StoragePlugin, TerminalUnitSpec, TerminalUnitState, collect_bus_status,
        collect_full_voltages, collect_remote_results,
    },
};

/// Linear-system backend for Augmented Power Flow and Continuation Power Flow.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AugmentedBackend {
    /// Fixed-pattern global sparse augmented matrix (`[J_host U; W C]`), fastest for large
    /// single-grid local Q-limit, RVC, and CPF studies.
    #[default]
    Global,
    /// Wavefront-fused Schur complement over invariant `J_host`, suited for small-`k` dynamic
    /// constraints, recursive `VirtualPowerPlantMesh`, and spectral diagnostics.
    Schur,
}

impl AugmentedBackend {
    pub fn parse(name: &str) -> Result<Self, String> {
        match name {
            "global" => Ok(Self::Global),
            "schur" => Ok(Self::Schur),
            _ => Err("augmented backend must be 'global' or 'schur'".into()),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Global => "global",
            Self::Schur => "schur",
        }
    }
}

/// Voltage initialization policy for [`PreparedAugmented`] (mirrors `crate::n1::N1Initialization`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AugmentedInit {
    /// Use the initial voltage from `PowerFlowMat` at step 0 of each `run_*` call (merged init+solve).
    #[default]
    Source,
    /// Solve the base AC point once in a private workspace during preparation and freeze it as
    /// the warm start for all subsequent studies (source `World` remains untouched).
    BaseAc,
}

impl AugmentedInit {
    pub fn parse(name: &str) -> Result<Self, String> {
        match name {
            "source" => Ok(Self::Source),
            "base-ac" => Ok(Self::BaseAc),
            _ => Err("initialization must be 'source' or 'base-ac'".into()),
        }
    }
}

/// Entity-oriented participating generator for coordinated remote voltage control.
#[derive(Clone, Copy, Debug)]
pub struct EntityRemoteMember {
    /// Source `Bus` or `Gen` entity in the caller's `World`.
    pub entity: Entity,
    pub alpha: f64,
    pub q_min_pu: f64,
    pub q_max_pu: f64,
    pub q0_pu: Option<f64>,
}

/// Entity-oriented coordinated remote voltage regulation group.
#[derive(Clone, Debug)]
pub struct EntityRemoteGroup {
    /// Source `Bus` entity regulated to `v_set_pu`.
    pub target_bus: Entity,
    pub v_set_pu: f64,
    pub members: Vec<EntityRemoteMember>,
}

#[derive(Debug)]
pub enum AugmentedStudyError {
    Baseline(String),
    UnknownEntity(Entity),
    OutOfService(Entity),
    Execution(String),
}

impl fmt::Display for AugmentedStudyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Baseline(e) => write!(f, "augmented baseline: {e}"),
            Self::UnknownEntity(e) => write!(f, "entity {e:?} not found in source grid"),
            Self::OutOfService(e) => write!(f, "entity {e:?} is out of service"),
            Self::Execution(e) => write!(f, "augmented solve: {e}"),
        }
    }
}

impl std::error::Error for AugmentedStudyError {}

/// Immutable, `Arc`-shared baseline snapshot for Augmented PF and CPF.
///
/// Owns neither a `World` nor an `App`; multiple [`AugmentedStudy`] instances (`Global` and
/// `Schur`, PF and CPF) can borrow the same `PreparedAugmented` concurrently or sequentially
/// without re-extracting `Y_bus`.
#[derive(Clone)]
pub struct PreparedAugmented {
    bundle: Arc<ExtractedGridBundle>,
    init_policy: AugmentedInit,
}

impl PreparedAugmented {
    pub fn bundle(&self) -> &ExtractedGridBundle {
        &self.bundle
    }

    pub fn sbase(&self) -> f64 {
        self.bundle.grid.sbase
    }

    pub fn num_buses(&self) -> usize {
        self.bundle.grid.n_orig_buses
    }

    pub fn num_local_pv(&self) -> usize {
        self.bundle.terminal_units.len() + self.bundle.meshed_pvs.len()
    }

    pub fn num_remote_groups(&self) -> usize {
        self.bundle.total_rvc_groups
    }

    pub fn initialization(&self) -> AugmentedInit {
        self.init_policy
    }

    /// Create a reusable [`AugmentedStudy`] with the selected [`AugmentedBackend`].
    pub fn study(&self, backend: AugmentedBackend) -> AugmentedStudy<DefaultSolver> {
        self.study_with_solver::<DefaultSolver>(backend)
    }

    /// Create a reusable [`AugmentedStudy`] parameterized over a custom [`Solve`] backend `S`.
    pub fn study_with_solver<S: Solve + Default + Send + Sync + 'static>(
        &self,
        backend: AugmentedBackend,
    ) -> AugmentedStudy<S> {
        let mut builder = (*self.bundle)
            .clone()
            .into_builder::<S>(QlimControlConfig::default())
            .add_plugin(StoragePlugin)
            .add_plugin(CpfBorderPlugin);
        if backend == AugmentedBackend::Global {
            builder = builder.add_plugin(GlobalAugmentedMatrixPlugin::<S>::default());
        }
        AugmentedStudy {
            prepared: self.clone(),
            backend,
            host: Some(builder.build()),
            total_rvc: self.bundle.total_rvc_groups,
            last_report: None,
            last_events: None,
        }
    }
}

/// Prepare a reusable [`PreparedAugmented`] snapshot with no RVC groups and [`AugmentedInit::Source`].
pub fn prepare_augmented(world: &mut World) -> Result<PreparedAugmented, AugmentedStudyError> {
    prepare_augmented_with(world, &[], AugmentedInit::Source)
}

/// Prepare a reusable [`PreparedAugmented`] snapshot with explicit RVC groups and initialization policy.
pub fn prepare_augmented_with(
    world: &mut World,
    remote_groups: &[RemoteVoltageGroup],
    init: AugmentedInit,
) -> Result<PreparedAugmented, AugmentedStudyError> {
    let mut bundle = ExtractedGridBundle::from_world(world, Some(remote_groups), None, true)
        .map_err(AugmentedStudyError::Baseline)?;

    if init == AugmentedInit::BaseAc {
        let mut warm_host = bundle
            .clone()
            .into_host::<DefaultSolver>(QlimControlConfig::default());
        let rep = warm_host.solve(&HostSolveOptions {
            tol: 1e-8,
            max_iter: 40,
            ..Default::default()
        });
        if !rep.converged {
            return Err(AugmentedStudyError::Baseline(rep.error.unwrap_or_else(
                || "base AC initialization did not converge".into(),
            )));
        }
        bundle.grid.v_init = rep.v_host;
        for (spec, st) in warm_host
            .world_mut()
            .query::<(&TerminalUnitSpec, &TerminalUnitState)>()
            .iter(warm_host.world())
        {
            if let Some(u) = bundle
                .terminal_units
                .iter_mut()
                .find(|u| u.orig_g == spec.orig_g)
            {
                u.v_init = st.v_g;
            }
        }
        for (spec, st) in warm_host
            .world_mut()
            .query::<(&PoiRvcStarSpec, &PoiRvcStarState)>()
            .iter(warm_host.world())
        {
            if let Some(star) = bundle
                .poi_rvc_stars
                .iter_mut()
                .find(|s| s.rvc_group_idx == spec.rvc_group_idx)
            {
                for (u_spec, u_st) in star.units.iter_mut().zip(st.units.iter()) {
                    u_spec.v_init = u_st.v_g;
                }
            }
        }
    }

    Ok(PreparedAugmented {
        bundle: Arc::new(bundle),
        init_policy: init,
    })
}

/// Resolve entity-oriented remote voltage groups into bus-indexed [`RemoteVoltageGroup`]s.
pub(crate) fn resolve_entity_remote_groups(
    world: &World,
    groups: &[EntityRemoteGroup],
) -> Result<Vec<RemoteVoltageGroup>, AugmentedStudyError> {
    let node_agg = world.get_resource::<NodeAggRes>().cloned();
    let merged = |i: usize| node_agg.as_ref().map_or(i, |a| a.original_to_merged[i]);

    let resolve_entity_bus = |w: &World, e: Entity| -> Result<usize, AugmentedStudyError> {
        let er = w
            .get_entity(e)
            .map_err(|_| AugmentedStudyError::UnknownEntity(e))?;
        if er.contains::<OutOfService>() {
            return Err(AugmentedStudyError::OutOfService(e));
        }
        if let Some(b) = er.get::<BusMatrixIndex>() {
            return Ok(merged(b.0));
        }
        if let Some(tb) = er.get::<TargetBusMatrixIndex>() {
            return Ok(merged(tb.0));
        }
        Err(AugmentedStudyError::UnknownEntity(e))
    };

    let mut index_groups = Vec::with_capacity(groups.len());
    for grp in groups {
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
        index_groups.push(RemoteVoltageGroup {
            target_bus_index,
            v_set_pu: grp.v_set_pu,
            members,
        });
    }
    Ok(index_groups)
}

/// Prepare a reusable [`PreparedAugmented`] snapshot from `Entity`-oriented RVC groups.
pub fn prepare_augmented_for_entities(
    world: &mut World,
    groups: &[EntityRemoteGroup],
    init: AugmentedInit,
) -> Result<PreparedAugmented, AugmentedStudyError> {
    ensure_prepared_powerflow_mat(world).map_err(AugmentedStudyError::Baseline)?;
    let index_groups = resolve_entity_remote_groups(world, groups)?;
    prepare_augmented_with(world, &index_groups, init)
}

/// Reusable dual-backend study sharing an immutable [`PreparedAugmented`] baseline via `Arc`.
pub struct AugmentedStudy<S: Solve + Default + Send + Sync + 'static = DefaultSolver> {
    prepared: PreparedAugmented,
    backend: AugmentedBackend,
    host: Option<KronHost<S>>,
    total_rvc: usize,
    last_report: Option<QlimReport>,
    last_events: Option<super::EventReport>,
}

impl<S: Solve + Default + Send + Sync + 'static> AugmentedStudy<S> {
    pub fn prepared(&self) -> &PreparedAugmented {
        &self.prepared
    }

    pub fn backend(&self) -> AugmentedBackend {
        self.backend
    }

    pub fn last_cpf_events(&self) -> Option<&super::EventReport> {
        self.last_events.as_ref()
    }

    pub fn last_report(&self) -> Option<&QlimReport> {
        self.last_report.as_ref()
    }

    /// Write the most recent [`QlimReport`] (if any) back into `source_world`.
    pub fn apply_to_world(&self, source_world: &mut World) -> bool {
        if let Some(report) = &self.last_report {
            apply_report_to_world(source_world, report);
            true
        } else {
            false
        }
    }

    pub fn world(&self) -> &World {
        self.host.as_ref().expect("study host present").world()
    }

    pub fn world_mut(&mut self) -> &mut World {
        self.host.as_mut().expect("study host present").world_mut()
    }

    /// Update the voltage setpoint of remote control group `group_idx` without rebuilding matrices.
    pub fn set_remote_setpoint(&mut self, group_idx: usize, v_set_pu: f64) {
        self.world_mut()
            .resource_mut::<RemoteRvcCommandPipe>()
            .queue
            .push(RemoteRvcCommand::SetSetpoint {
                rvc_group_idx: group_idx,
                v_set_pu,
            });
    }

    /// Reset cached numeric LU factorizations while retaining the prepared baseline.
    pub fn reset_solver(&mut self) {
        self.host
            .as_mut()
            .expect("study host present")
            .reset_solver();
    }

    /// Execute one Augmented Power Flow solve (`Global` or `Schur`), reusing symbolic analysis.
    pub fn run_pf(&mut self, options: QlimOptions) -> Result<QlimReport, AugmentedStudyError> {
        options.validate().map_err(AugmentedStudyError::Execution)?;
        let host = self.host.as_mut().expect("study host present");

        *host.world_mut().resource_mut::<QlimControlConfig>() = QlimControlConfig {
            gamma_scale: options.gamma_scale,
            qlim_activation_tol: options.qlim_activation_tol,
            enable_local_qlim: options.enable_local_qlim,
            allow_pv_release: options.allow_pv_release,
            qlim_active: false,
            purpose: super::plugins::EvaluationPurpose::BaseSolve,
        };

        let solve_opts = HostSolveOptions {
            tol: options.tol,
            max_iter: options.max_iter,
            use_fused_schur: options.use_fused_schur && options.use_multi_rhs,
            schur_damping: options.schur_damping,
            strip_width_override: None,
            reset_voltages_before_solve: true,
            init_with_dc: false,
        };

        let rep = host.solve(&solve_opts);
        let voltage = collect_full_voltages(host.world_mut());
        let bus_status = collect_bus_status(host.world_mut());
        let bus_q_gen_mvar = collect_bus_q_gen_mvar(host);
        let remote_groups = collect_remote_results(host.world_mut(), self.total_rvc);

        let timings = QlimTimings {
            assemble: rep.timings.pre_update + rep.timings.assemble + rep.timings.post_update,
            factor: rep.timings.factor,
            resolve: rep.timings.resolve,
            schur: rep.timings.schur,
            promote: std::time::Duration::ZERO,
        };

        let report = QlimReport {
            converged: rep.converged,
            iterations: rep.iterations,
            factorizations: rep.factorizations,
            extra_resolves: rep.resolves,
            max_residual: rep.max_mismatch,
            max_border_size: rep.k_max,
            promoted_buses: 0,
            voltage,
            bus_status,
            bus_q_gen_mvar,
            remote_groups,
            timings,
            elapsed: rep.elapsed,
            error: rep.error,
        };
        self.last_report = Some(report.clone());
        Ok(report)
    }

    /// Trace an Augmented Continuation Power Flow PV curve (`Global` or `Schur`), reusing the
    /// study's underlying workspace.
    pub fn run_cpf(
        &mut self,
        options: CpfQlimOptions,
    ) -> Result<CpfQlimReport, AugmentedStudyError> {
        options.validate().map_err(AugmentedStudyError::Execution)?;
        let mut host = self.host.take().expect("study host present");

        *host.world_mut().resource_mut::<QlimControlConfig>() = QlimControlConfig {
            gamma_scale: options.gamma_scale,
            qlim_activation_tol: 0.5,
            enable_local_qlim: options.enable_local_qlim,
            allow_pv_release: options.allow_pv_release,
            qlim_active: false,
            purpose: super::plugins::EvaluationPurpose::BaseSolve,
        };

        let solve_opts = HostSolveOptions {
            tol: options.cpf.tol,
            max_iter: options.cpf.base_max_iter,
            use_fused_schur: options.use_multi_rhs,
            ..Default::default()
        };
        let run_opts = CpfRunOptions {
            cpf: options.cpf,
            base_lambda: options.base_lambda,
            trace_lower_branch_points: options.trace_lower_branch_points,
            track_spectral: options.track_spectral,
        };

        let mut kernel = KronCpfKernel::new(host, self.total_rvc, solve_opts);
        self.last_events = None;
        let res = kernel.run_nonsmooth(&run_opts);
        self.host = Some(kernel.into_host());

        let (report, events) = res.map_err(AugmentedStudyError::Execution)?;
        self.last_events = Some(events);
        let points = report
            .points
            .into_iter()
            .map(|p| CpfQlimPoint {
                lambda: p.lambda,
                voltage: p.voltage,
                corrector_iterations: p.corrector_iterations,
                clamped_qmax: p.clamped_qmax,
                clamped_qmin: p.clamped_qmin,
                active_border_k: p.active_border_k,
                t_lambda: p.t_lambda,
                sigma_min_j0: p.sigma_min_j0,
                sigma_min_s: p.sigma_min_s,
                rvc_v_actual: p.rvc_v_actual,
                rvc_status: p
                    .rvc_status_code
                    .into_iter()
                    .map(|c| match c {
                        0 => RemoteGroupStatus::Regulating,
                        1 => RemoteGroupStatus::AllAtQMin,
                        2 => RemoteGroupStatus::AllAtQMax,
                        _ => RemoteGroupStatus::Conflicting,
                    })
                    .collect(),
            })
            .collect();

        Ok(CpfQlimReport {
            points,
            nose: report.nose,
            bifurcation: report.bifurcation,
            termination: report.termination,
            stats: report.stats,
        })
    }
}

/// Write a [`QlimReport`] back into `source_world`'s [`PowerFlowResult`], invalidating any stale
/// unconstrained `CachedNewtonResult` so downstream `post_process` recomputes exact bus/branch flows.
pub fn apply_report_to_world(source_world: &mut World, report: &QlimReport) {
    source_world.remove_resource::<crate::basic::ecs::powerflow::prepare::CachedNewtonResult>();
    source_world.insert_resource(PowerFlowResult {
        v: report.voltage.clone(),
        iterations: report.iterations,
        converged: report.converged,
    });
}

fn collect_bus_q_gen_mvar<S: Solve + Default + Send + Sync + 'static>(
    host: &mut KronHost<S>,
) -> Vec<f64> {
    let grid = host.grid();
    let n_orig = grid.n_orig_buses;
    let sbase = grid.sbase;
    let mut q_mvar = vec![0.0; n_orig];

    {
        let state = host.world().resource::<HostState>();
        let grid = host.world().resource::<super::contract::HostGrid>();
        for (perm, &orig) in grid.perm_to_orig.iter().enumerate() {
            if orig < n_orig {
                q_mvar[orig] = (state.s_calc_total[perm].im - grid.s_base_pu[perm].im) * sbase;
            }
        }
    }

    let w = host.world_mut();
    for (spec, st) in w.query::<(&TerminalUnitSpec, &TerminalUnitState)>().iter(w) {
        if spec.orig_g < n_orig {
            q_mvar[spec.orig_g] = st.q_gen_pu * sbase;
        }
    }
    for (spec, st) in w.query::<(&PoiRvcStarSpec, &PoiRvcStarState)>().iter(w) {
        for (us, ust) in spec.units.iter().zip(st.units.iter()) {
            if us.orig_g < n_orig {
                q_mvar[us.orig_g] = ust.q_gen_pu * sbase;
            }
        }
    }

    q_mvar
}

// ============================================================================
// Convenience Methods on `crate::basic::ecs::network::PowerGrid`
// ============================================================================

impl crate::basic::ecs::network::PowerGrid {
    /// Prepare an immutable [`PreparedAugmented`] baseline from the current grid.
    pub fn prepare_augmented(&mut self) -> Result<PreparedAugmented, AugmentedStudyError> {
        prepare_augmented(self.world_mut())
    }

    /// Prepare an immutable [`PreparedAugmented`] baseline with RVC groups and initialization mode.
    pub fn prepare_augmented_with(
        &mut self,
        remote_groups: &[RemoteVoltageGroup],
        init: AugmentedInit,
    ) -> Result<PreparedAugmented, AugmentedStudyError> {
        prepare_augmented_with(self.world_mut(), remote_groups, init)
    }

    /// One-shot Augmented Power Flow (`Global` or `Schur`) on the current grid without mutating it.
    pub fn run_augmented_pf(
        &mut self,
        options: QlimOptions,
        remote_groups: &[RemoteVoltageGroup],
        backend: AugmentedBackend,
    ) -> Result<QlimReport, AugmentedStudyError> {
        let prepared = self.prepare_augmented_with(remote_groups, AugmentedInit::Source)?;
        let mut study = prepared.study(backend);
        study.run_pf(options)
    }

    /// One-shot Augmented Continuation Power Flow (`Global` or `Schur`) on the current grid.
    pub fn run_augmented_cpf(
        &mut self,
        options: CpfQlimOptions,
        remote_groups: &[RemoteVoltageGroup],
        backend: AugmentedBackend,
    ) -> Result<CpfQlimReport, AugmentedStudyError> {
        let prepared = self.prepare_augmented_with(remote_groups, AugmentedInit::Source)?;
        let mut study = prepared.study(backend);
        study.run_cpf(options)
    }
}
