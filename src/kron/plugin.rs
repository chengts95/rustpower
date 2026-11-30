//! Bevy `PluginGroup` ([`KronPFPlugins`]) and isolated SubApp ([`PreparedKron`])
//! for the Dual-Kron FEM power-flow solver.
//!
//! Strict read-only boundary:
//! - Source `World` is read once during preparation and never mutated unless the caller
//!   explicitly calls [`PreparedKron::apply_to_world`];
//! - All FEM mesh data ([`KronMesh`]), fixed-symbolic KLU workspace ([`KronWorkspace`]),
//!   options, and reports live inside the dedicated private `App` (`SubApp`).

use bevy_app::{App, Plugin, PluginGroup, PluginGroupBuilder, Update};
use bevy_ecs::prelude::*;
use num_complex::Complex64;

use crate::{
    basic::{
        ecs::{elements::VBusPu, powerflow::systems::PowerFlowResult},
        solver::{DefaultSolver, Solve},
    },
    qlim::model::RemoteVoltageGroup,
};

use super::{
    mesh::{KronMesh, KronOptions, KronReport},
    solver::KronWorkspace,
};

/// Trigger message dispatched inside the isolated Kron SubApp for each solve call.
#[derive(Message)]
pub struct ExecuteKronSolve;

/// Active solver configuration stored inside the Kron SubApp.
#[derive(Resource, Clone, Copy, Debug)]
pub struct ActiveKronOptions(pub KronOptions);

/// Plugin initializing solver options, report, and dispatch messages inside the Kron SubApp.
#[derive(Default)]
pub struct KronStatePlugin;

impl Plugin for KronStatePlugin {
    fn build(&self, app: &mut App) {
        app.add_message::<ExecuteKronSolve>();
        app.init_resource::<KronReport>();
        if !app.world().contains_resource::<ActiveKronOptions>() {
            app.insert_resource(ActiveKronOptions(KronOptions::default()));
        }
    }
}

/// Plugin registering the Dual-Kron SSN solve system inside the Kron SubApp.
pub struct DualKronSolverPlugin<S: Solve + Default + Send + Sync + 'static = DefaultSolver> {
    _marker: std::marker::PhantomData<S>,
}

impl<S: Solve + Default + Send + Sync + 'static> Default for DualKronSolverPlugin<S> {
    fn default() -> Self {
        Self {
            _marker: std::marker::PhantomData,
        }
    }
}

impl<S: Solve + Default + Send + Sync + 'static> Plugin for DualKronSolverPlugin<S> {
    fn build(&self, app: &mut App) {
        app.add_systems(Update, run_dual_kron_system::<S>);
    }
}

fn run_dual_kron_system<S: Solve + Default + Send + Sync + 'static>(
    mut events: MessageReader<ExecuteKronSolve>,
    mesh: Res<KronMesh>,
    options: Res<ActiveKronOptions>,
    mut workspace: ResMut<KronWorkspace<S>>,
    mut report: ResMut<KronReport>,
) {
    if events.is_empty() {
        return;
    }
    events.clear();
    *report = workspace.solve(&mesh, &options.0);
}

/// First-class Bevy `PluginGroup` bundling the isolated Dual-Kron FEM solver pipeline.
pub struct KronPFPlugins<S: Solve + Default + Send + Sync + 'static = DefaultSolver> {
    _marker: std::marker::PhantomData<S>,
}

impl<S: Solve + Default + Send + Sync + 'static> Default for KronPFPlugins<S> {
    fn default() -> Self {
        Self {
            _marker: std::marker::PhantomData,
        }
    }
}

impl<S: Solve + Default + Send + Sync + 'static> PluginGroup for KronPFPlugins<S> {
    fn build(self) -> PluginGroupBuilder {
        PluginGroupBuilder::start::<Self>()
            .add(KronStatePlugin)
            .add(DualKronSolverPlugin::<S>::default())
    }
}

/// Isolated SubApp-backed Dual-Kron power-flow solver.
///
/// Extracts a read-only physical snapshot from the source `World` once into a FEM [`KronMesh`],
/// keeping all fixed-symbolic KLU factors, plant condensation states, and wavefront Schur
/// workspaces strictly inside its private Bevy `App`.
pub struct PreparedKron<S: Solve + Default + Send + Sync + 'static = DefaultSolver> {
    sub_app: App,
    _marker: std::marker::PhantomData<S>,
}

impl<S: Solve + Default + Send + Sync + 'static> PreparedKron<S> {
    /// Prepare a Dual-Kron SubApp by reading a source [`World`] read-only.
    ///
    /// - `remote_groups`: `Some(slice)` overrides any `RemoteVoltageGroups` resource in `world`;
    ///   `None` reads `RemoteVoltageGroups` from `world` (if present).
    /// - `v_init_override`: optional warm-start voltage slice in original full-grid bus order.
    /// - `enable_plant_condensation`: `true` enables Inward Kron 1-port plant condensation;
    ///   `false` keeps all buses on the host mesh for ablation parity checks.
    pub fn from_world(
        world: &mut World,
        remote_groups: Option<&[RemoteVoltageGroup]>,
        v_init_override: Option<&[Complex64]>,
        enable_plant_condensation: bool,
    ) -> Result<Self, String> {
        let mesh = KronMesh::from_world(
            world,
            remote_groups,
            v_init_override,
            enable_plant_condensation,
        )?;
        Ok(Self::from_mesh(mesh))
    }

    /// Build a `PreparedKron` directly from a pre-compiled [`KronMesh`].
    pub fn from_mesh(mesh: KronMesh) -> Self {
        let workspace = KronWorkspace::<S>::from_mesh(&mesh);
        let mut sub_app = App::new();
        sub_app.insert_resource(mesh);
        sub_app.insert_resource(workspace);
        sub_app.add_plugins(KronPFPlugins::<S>::default());
        Self {
            sub_app,
            _marker: std::marker::PhantomData,
        }
    }

    /// Execute one Dual-Kron solve inside the private SubApp, reusing the fixed-symbolic
    /// `J_host` analysis across repeated calls.
    pub fn run(&mut self, options: KronOptions) -> Result<KronReport, String> {
        options.validate()?;
        self.sub_app
            .world_mut()
            .resource_mut::<ActiveKronOptions>()
            .0 = options;
        self.sub_app.world_mut().write_message(ExecuteKronSolve);
        self.sub_app.update();
        Ok(self.sub_app.world().resource::<KronReport>().clone())
    }

    /// Borrow the immutable compiled FEM [`KronMesh`].
    pub fn mesh(&self) -> &KronMesh {
        self.sub_app.world().resource::<KronMesh>()
    }

    /// Borrow the most recent [`KronReport`].
    pub fn last_report(&self) -> &KronReport {
        self.sub_app.world().resource::<KronReport>()
    }

    /// Reset cached KLU symbolic/numeric factorization (for cold timing benchmarks).
    pub fn reset(&mut self) {
        self.sub_app
            .world_mut()
            .resource_mut::<KronWorkspace<S>>()
            .reset_solver();
    }

    /// Explicitly write the converged full-grid voltages back into the source [`World`]
    /// as both `PowerFlowResult` and per-bus `VBusPu` components.
    pub fn apply_to_world(&self, world: &mut World) {
        let report = self.last_report();
        let mesh = self.mesh();
        for (orig_idx, entity_opt) in mesh.bus_entities.iter().enumerate() {
            if let Some(entity) = *entity_opt {
                if let Some(mut vbus) = world.get_mut::<VBusPu>(entity) {
                    vbus.0 = report.voltage[orig_idx];
                }
            }
        }
        world.insert_resource(PowerFlowResult {
            v: report.voltage.clone(),
            iterations: report.iterations,
            converged: report.converged,
        });
    }
}

/// Convenience entry point preparing a default-solver Dual-Kron SubApp from a read-only `World`.
pub fn prepare_kron(
    world: &mut World,
    remote_groups: Option<&[RemoteVoltageGroup]>,
) -> Result<PreparedKron<DefaultSolver>, String> {
    PreparedKron::<DefaultSolver>::from_world(world, remote_groups, None, true)
}
