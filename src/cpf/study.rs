//! `n1`-style immutable preparation and SubApp-isolated study orchestration for
//! Continuation Power Flow (`PreparedCpf` -> `CpfStudy`).
//!
//! - [`prepare_cpf_for`] freezes an initialized source [`World`] once into an
//!   immutable [`PreparedCpf`] snapshot (never mutated by studies).
//! - [`CpfStudy`] borrows `&PreparedCpf` and commands its own private Bevy `SubApp`.
//! - Installing a solver plugin via [`CpfStudy::with_plugin`] (for example
//!   `crate::qlim::AugmentedBorderPlugin`) activates the augmented kernel directly
//!   inside that `SubApp` without ever instantiating or invoking the legacy path.

use std::fmt;
use std::marker::PhantomData;
use std::sync::Arc;

use bevy_app::{App, Plugin, Update};
use bevy_ecs::prelude::*;

use crate::basic::{
    ecs::{
        elements::{
            BusMatrixIndex, NodeAggRes, OutOfService, PFCommonData, PQLim, SBusInjPu,
            TargetBusMatrixIndex, TargetPMW, TargetVmPu,
        },
        powerflow::systems::PowerFlowMat,
    },
    solver::{DefaultSolver, Solve},
};

use super::{
    driver::run_continuation_driver,
    kernel::{CpfKernelRes, CpfRunOptions, CpfStudyReport},
    standard::StandardCpfKernel,
};

/// Frozen per-bus reactive power limits (p.u.) extracted from the source ECS `World`.
#[derive(Clone, Copy, Debug)]
pub struct CpfBusQLimit {
    pub min_pu: f64,
    pub max_pu: f64,
}

/// Immutable numerical snapshot shared via `Arc` across one or more [`CpfStudy`] runs.
pub struct CpfBaseline {
    pub mat: PowerFlowMat,
    pub sbase: f64,
    pub original_to_merged: Option<Vec<usize>>,
    pub bus_q_limits: Vec<Option<CpfBusQLimit>>,
    pub q_fixed_orig: Vec<f64>,
}

impl CpfBaseline {
    /// Freeze an initialized source `World` into a read-only `CpfBaseline`.
    pub fn from_world(world: &mut World) -> Result<Self, String> {
        let mat = world
            .get_resource::<PowerFlowMat>()
            .ok_or("initialize the power-flow model before preparing CPF")?
            .clone();
        let sbase = world
            .get_resource::<PFCommonData>()
            .ok_or("CPF preparation requires PFCommonData")?
            .sbase;
        let original_to_merged = world
            .get_resource::<NodeAggRes>()
            .map(|a| a.original_to_merged.clone());
        let merged_index = |i: usize| {
            original_to_merged
                .as_ref()
                .map_or(i, |map| map[i])
        };
        let n_bus = mat.v_bus_init.len();
        let n_active = mat.npq + mat.npv;
        if n_active >= n_bus || (mat.npv + 2 * mat.npq) == 0 {
            return Err("invalid bus partition: missing slack bus or empty active set".into());
        }

        let mut bus_q_limits: Vec<Option<CpfBusQLimit>> = vec![None; n_bus];
        {
            let mut gen_q = world.query_filtered::<(
                &TargetBusMatrixIndex,
                Option<&PQLim>,
            ), (With<TargetPMW>, With<TargetVmPu>, Without<OutOfService>)>();
            for (bus, lim) in gen_q.iter(world) {
                let idx = merged_index(bus.0);
                if idx >= n_bus {
                    continue;
                }
                let (min_mvar, max_mvar) =
                    lim.map_or((f64::NEG_INFINITY, f64::INFINITY), |l| (l.q.min, l.q.max));
                let entry = bus_q_limits[idx].get_or_insert(CpfBusQLimit {
                    min_pu: 0.0,
                    max_pu: 0.0,
                });
                entry.min_pu += min_mvar / sbase;
                entry.max_pu += max_mvar / sbase;
            }
        }

        let mut q_fixed_orig = vec![0.0; n_bus];
        {
            let mut inj_q = world.query::<(&BusMatrixIndex, &SBusInjPu)>();
            for (idx, s) in inj_q.iter(world) {
                let b = merged_index(idx.0);
                if b < n_bus {
                    q_fixed_orig[b] += s.0.im;
                }
            }
        }

        Ok(Self {
            mat,
            sbase,
            original_to_merged,
            bus_q_limits,
            q_fixed_orig,
        })
    }

    #[inline]
    pub fn merged_index(&self, i: usize) -> usize {
        self.original_to_merged
            .as_ref()
            .map_or(i, |map| map[i])
    }
}

/// Immutable prepared CPF baseline, mirroring [`crate::n1::PreparedN1`].
///
/// Owns no solver workspace or `App`; multiple [`CpfStudy`] instances can borrow
/// the same `PreparedCpf` with zero duplication of `Y_bus`.
pub struct PreparedCpf {
    baseline: Arc<CpfBaseline>,
}

impl PreparedCpf {
    pub fn from_world(world: &mut World) -> Result<Self, CpfStudyError> {
        let baseline = CpfBaseline::from_world(world).map_err(CpfStudyError::Baseline)?;
        Ok(Self {
            baseline: Arc::new(baseline),
        })
    }

    /// Access the frozen numerical baseline.
    pub fn baseline(&self) -> &Arc<CpfBaseline> {
        &self.baseline
    }

    /// Create a new [`CpfStudy`] borrowing this immutable baseline.
    pub fn study(&self) -> CpfStudy<'_, DefaultSolver> {
        CpfStudy::new(self)
    }

    /// Create a new [`CpfStudy`] using a specific sparse linear solver backend `S`.
    pub fn study_with_solver<S: Solve + Default + Send + Sync + 'static>(&self) -> CpfStudy<'_, S> {
        CpfStudy::new(self)
    }
}

/// Freeze an initialized source `World` into a reusable [`PreparedCpf`].
pub fn prepare_cpf_for(world: &mut World) -> Result<PreparedCpf, CpfStudyError> {
    PreparedCpf::from_world(world)
}

#[derive(Debug)]
pub enum CpfStudyError {
    Baseline(String),
    Plugin(String),
    Execution(String),
}

impl fmt::Display for CpfStudyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Baseline(e) => write!(f, "CPF baseline: {e}"),
            Self::Plugin(e) => write!(f, "CPF plugin: {e}"),
            Self::Execution(e) => write!(f, "CPF execution: {e}"),
        }
    }
}

impl std::error::Error for CpfStudyError {}

/// SubApp resource giving plugins read-only `Arc` access to the frozen [`CpfBaseline`].
#[derive(Resource, Clone)]
pub struct PreparedCpfRes(pub Arc<CpfBaseline>);

/// Optional plugin initialization error surfaced cleanly from `Plugin::build` into [`CpfStudy::run`].
#[derive(Resource, Default)]
pub struct CpfPluginErrorRes(pub Option<String>);

#[derive(Message)]
struct ExecuteCpfRun;

#[derive(Resource, Clone, Copy)]
struct ActiveCpfRunOptions(CpfRunOptions);

#[derive(Resource)]
struct LastCpfStudyResult(Result<CpfStudyReport, String>);

impl Default for LastCpfStudyResult {
    fn default() -> Self {
        Self(Ok(CpfStudyReport::default()))
    }
}

fn run_cpf_study_system<S: Solve + Default + Send + Sync + 'static>(world: &mut World) {
    let triggered = world
        .get_resource_mut::<Messages<ExecuteCpfRun>>()
        .map(|mut ev| {
            let any = !ev.is_empty();
            ev.clear();
            any
        })
        .unwrap_or(false);
    if !triggered {
        return;
    }

    if let Some(err) = world
        .get_resource::<CpfPluginErrorRes>()
        .and_then(|r| r.0.clone())
    {
        world.resource_mut::<LastCpfStudyResult>().0 = Err(err);
        return;
    }

    // Lazily instantiate the default unconstrained StandardCpfKernel ONLY when no
    // plugin (such as AugmentedBorderPlugin) installed a CpfKernelRes.
    if !world.contains_resource::<CpfKernelRes>() {
        let baseline = world.resource::<PreparedCpfRes>().0.clone();
        world.insert_resource(CpfKernelRes(Box::new(
            StandardCpfKernel::<S>::from_baseline(baseline),
        )));
    }

    let opts = world.resource::<ActiveCpfRunOptions>().0;
    let res = {
        let mut kernel_res = world.resource_mut::<CpfKernelRes>();
        run_continuation_driver(kernel_res.0.as_mut(), &opts)
    };
    world.resource_mut::<LastCpfStudyResult>().0 = res;
}

/// SubApp-isolated Continuation Power Flow study borrowing an immutable [`PreparedCpf`].
///
/// By default (with no plugins installed), `run()` executes the zero-overhead unconstrained
/// `StandardCpfKernel`. Installing a plugin via [`CpfStudy::with_plugin`] activates its
/// kernel directly inside this study's private `SubApp` without ever touching the legacy path.
pub struct CpfStudy<'base, S: Solve + Default + Send + Sync + 'static = DefaultSolver> {
    _prepared: &'base PreparedCpf,
    sub_app: App,
    _marker: PhantomData<S>,
}

impl<'base, S: Solve + Default + Send + Sync + 'static> CpfStudy<'base, S> {
    pub fn new(prepared: &'base PreparedCpf) -> Self {
        let mut sub_app = App::new();
        sub_app.insert_resource(PreparedCpfRes(Arc::clone(&prepared.baseline)));
        sub_app.insert_resource(CpfPluginErrorRes::default());
        sub_app.insert_resource(ActiveCpfRunOptions(CpfRunOptions::default()));
        sub_app.insert_resource(LastCpfStudyResult::default());
        sub_app.add_message::<ExecuteCpfRun>();
        sub_app.add_systems(Update, run_cpf_study_system::<S>);
        Self {
            _prepared: prepared,
            sub_app,
            _marker: PhantomData,
        }
    }

    /// Install a Bevy plugin (such as `crate::qlim::AugmentedBorderPlugin`) into this
    /// study's private `SubApp`, activating its solver kernel directly.
    pub fn with_plugin<P: Plugin>(mut self, plugin: P) -> Self {
        self.sub_app.add_plugins(plugin);
        self
    }

    /// Execute one continuation trace inside the isolated `SubApp`.
    pub fn run(&mut self, options: CpfRunOptions) -> Result<CpfStudyReport, CpfStudyError> {
        options.validate().map_err(CpfStudyError::Execution)?;
        if let Some(err) = self
            .sub_app
            .world()
            .get_resource::<CpfPluginErrorRes>()
            .and_then(|r| r.0.clone())
        {
            return Err(CpfStudyError::Plugin(err));
        }
        self.sub_app
            .world_mut()
            .resource_mut::<ActiveCpfRunOptions>()
            .0 = options;
        self.sub_app.world_mut().write_message(ExecuteCpfRun);
        self.sub_app.update();
        self.sub_app
            .world()
            .resource::<LastCpfStudyResult>()
            .0
            .clone()
            .map_err(CpfStudyError::Execution)
    }
}
