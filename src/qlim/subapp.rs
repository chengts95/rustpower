//! Bevy SubApp integration for bordered Schur-complement Q-limit and remote
//! voltage control, modeled after `crate::n1`'s zero-overhead isolated solver pattern.
//!
//! The source `World` is read once during preparation and never mutated unless
//! the caller explicitly applies the converged voltage back via [`PreparedQlim::apply_to_world`].
//! All solver state (`JacobianCache`, sparse LU factors, Schur scratch buffers,
//! options, and reports) lives strictly inside the private `SubApp`.

use bevy_app::{App, Plugin, Update};
use bevy_ecs::prelude::*;

use crate::basic::{
    ecs::powerflow::systems::PowerFlowResult,
    solver::{DefaultSolver, Solve},
};

use super::{
    border::QlimWorkspace,
    cpf::{CpfQlimOptions, CpfQlimReport},
    model::{QlimOptions, QlimReport, RemoteVoltageGroup, SharedQlimBaseline},
};

/// Trigger message dispatched inside the QLim SubApp for each solve call.
#[derive(Message)]
struct ExecuteQlimSolve;

/// Trigger message dispatched inside the QLim SubApp for each CPF-QLim/RVC trace.
#[derive(Message)]
struct ExecuteQlimCpf;

/// SubApp-local configuration resource.
#[derive(Resource, Clone, Copy, Debug)]
struct ActiveQlimOptions(QlimOptions);

/// SubApp-local CPF configuration resource.
#[derive(Resource, Clone, Copy, Debug)]
struct ActiveCpfQlimOptions(CpfQlimOptions);

/// SubApp-local latest CPF result resource.
#[derive(Resource)]
struct LastCpfQlimResult(Result<CpfQlimReport, String>);

impl Default for LastCpfQlimResult {
    fn default() -> Self {
        Self(Ok(CpfQlimReport::default()))
    }
}

/// Bevy plugin installed inside the private QLim `SubApp`.
pub struct QlimControlPlugin<S: Solve + Default + Send + Sync + 'static = DefaultSolver> {
    _marker: std::marker::PhantomData<S>,
}

impl<S: Solve + Default + Send + Sync + 'static> Default for QlimControlPlugin<S> {
    fn default() -> Self {
        Self {
            _marker: std::marker::PhantomData,
        }
    }
}

impl<S: Solve + Default + Send + Sync + 'static> Plugin for QlimControlPlugin<S> {
    fn build(&self, app: &mut App) {
        app.add_message::<ExecuteQlimSolve>();
        app.add_message::<ExecuteQlimCpf>();
        app.add_systems(Update, (run_qlim_system::<S>, run_qlim_cpf_system::<S>));
    }
}

fn run_qlim_system<S: Solve + Send + Sync + 'static>(
    mut events: MessageReader<ExecuteQlimSolve>,
    baseline: Res<SharedQlimBaseline>,
    options: Res<ActiveQlimOptions>,
    mut workspace: ResMut<QlimWorkspace<S>>,
    mut report: ResMut<QlimReport>,
) {
    if events.is_empty() {
        return;
    }
    events.clear();
    *report = workspace.solve(&baseline, &options.0);
}

fn run_qlim_cpf_system<S: Solve + Default + Send + Sync + 'static>(
    mut events: MessageReader<ExecuteQlimCpf>,
    baseline: Res<SharedQlimBaseline>,
    options: Res<ActiveCpfQlimOptions>,
    mut workspace: ResMut<QlimWorkspace<S>>,
    mut result: ResMut<LastCpfQlimResult>,
) {
    if events.is_empty() {
        return;
    }
    events.clear();
    result.0 = workspace.solve_cpf(&baseline, &options.0);
}

/// Reusable SubApp-backed Q-limit and coordinated remote-voltage-control solver.
///
/// Mirrors `PreparedN1` / `PreparedLmpf`: borrows/extracts the initialized source
/// [`World`] once and keeps all symbolic analysis, sparse LU factors, and solver
/// workspaces isolated in a dedicated Bevy `App` (`SubApp`).
pub struct PreparedQlim<S: Solve + Default + Send + Sync + 'static = DefaultSolver> {
    sub_app: App,
    _marker: std::marker::PhantomData<S>,
}

impl<S: Solve + Default + Send + Sync + 'static> PreparedQlim<S> {
    /// Prepare a new SubApp solver from an initialized source [`World`].
    ///
    /// Pass an empty slice `&[]` for pure local PV Q-limit enforcement, or include
    /// [`RemoteVoltageGroup`] entries for single- or multi-generator remote regulation.
    pub fn from_world(
        world: &mut World,
        remote_groups: &[RemoteVoltageGroup],
    ) -> Result<Self, String> {
        let baseline = SharedQlimBaseline::from_world(world, remote_groups)?;
        let workspace = QlimWorkspace::<S>::from_baseline(&baseline);
        let mut sub_app = App::new();
        sub_app.insert_resource(baseline);
        sub_app.insert_resource(workspace);
        sub_app.insert_resource(ActiveQlimOptions(QlimOptions::default()));
        sub_app.insert_resource(QlimReport::default());
        sub_app.insert_resource(ActiveCpfQlimOptions(CpfQlimOptions::default()));
        sub_app.insert_resource(LastCpfQlimResult::default());
        sub_app.add_plugins(QlimControlPlugin::<S>::default());
        Ok(Self {
            sub_app,
            _marker: std::marker::PhantomData,
        })
    }

    /// Execute one solve inside the SubApp, reusing the base `J0` symbolic analysis
    /// across repeated calls.
    pub fn run(&mut self, options: QlimOptions) -> Result<QlimReport, String> {
        options.validate()?;
        self.sub_app
            .world_mut()
            .resource_mut::<ActiveQlimOptions>()
            .0 = options;
        self.sub_app.world_mut().write_message(ExecuteQlimSolve);
        self.sub_app.update();
        Ok(self.sub_app.world().resource::<QlimReport>().clone())
    }

    /// Trace a Q-limited and/or RVC-regulated continuation power-flow PV curve inside
    /// the same isolated SubApp, reusing the invariant base `J0` symbolic factorization.
    pub fn run_cpf(&mut self, options: CpfQlimOptions) -> Result<CpfQlimReport, String> {
        options.validate()?;
        self.sub_app
            .world_mut()
            .resource_mut::<ActiveCpfQlimOptions>()
            .0 = options;
        self.sub_app.world_mut().write_message(ExecuteQlimCpf);
        self.sub_app.update();
        self.sub_app
            .world()
            .resource::<LastCpfQlimResult>()
            .0
            .clone()
    }

    /// Access the immutable baseline snapshot stored in the SubApp.
    pub fn baseline(&self) -> &SharedQlimBaseline {
        self.sub_app.world().resource::<SharedQlimBaseline>()
    }

    /// Access the most recent report stored in the SubApp.
    pub fn last_report(&self) -> &QlimReport {
        self.sub_app.world().resource::<QlimReport>()
    }

    /// Reset cached symbolic/numeric linear solver state inside the SubApp.
    pub fn reset(&mut self) {
        self.sub_app
            .world_mut()
            .resource_mut::<QlimWorkspace<S>>()
            .reset_solver();
    }

    /// Optionally write the most recent converged voltage back into the source [`World`]
    /// as a [`PowerFlowResult`] resource for downstream post-processing.
    pub fn apply_to_world(&self, world: &mut World) {
        let report = self.last_report();
        world.insert_resource(PowerFlowResult {
            v: report.voltage.clone(),
            iterations: report.iterations,
            converged: report.converged,
        });
    }
}

/// Convenience entry point matching `prepare_n1_for` / `prepare_base`.
pub fn prepare_qlim(
    world: &mut World,
    remote_groups: &[RemoteVoltageGroup],
) -> Result<PreparedQlim<DefaultSolver>, String> {
    PreparedQlim::<DefaultSolver>::from_world(world, remote_groups)
}
