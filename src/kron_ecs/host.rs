//! Explicit top-level [`KronHost`] and Bevy `Plugin`-composable [`KronHostBuilder`].
//!
//! Architecture:
//! - Uses `bevy_app::App` + `Plugin` strictly at build time to assemble archetypes,
//!   resources, and the three explicit phase schedules (`SolverPre`, `SolverUpdate`, `SolverPost`).
//! - Never invokes `app.update()`, never installs `MainScheduleOrder`, and never uses
//!   Bevy `Changed<T>` change detection.
//! - The top-level `KronHost` explicitly drives the iteration loop, command pipe flushing,
//!   convergence checking, and (in Stages 3 & 4) recursive VPP condensation / CPF stepping.

use std::marker::PhantomData;
use std::time::{Duration, Instant};

use bevy_app::{App, Plugin};
use bevy_ecs::prelude::*;
use bevy_ecs::schedule::{Schedule, ScheduleLabel, SingleThreadedExecutor};
use nalgebra::DVector;
use num_complex::Complex64;

use crate::basic::{
    ecs::{
        elements::{BusMatrixIndex, NodeLookup, PFCommonData},
        powerflow::systems::{PowerFlowMat, PowerFlowResult},
    },
    jacobian_cache::{JacobianCache, mirror_positions},
    solver::{DefaultSolver, Solve},
};

use super::{contract::*, kernel::*};

/// Result returned by [`KronHost::solve`].
#[derive(Clone, Debug)]
pub struct HostSolveReport {
    pub converged: bool,
    pub iterations: usize,
    pub max_mismatch: f64,
    /// Converged host voltages in **permuted** host order.
    pub v_host: Vec<Complex64>,
    /// Converged voltages in **original** bus order (for uncondensed host buses; condensed buses
    /// are filled by plant/VPP recovery helpers in Stages 2 & 3).
    pub v_orig: DVector<Complex64>,
    pub factorizations: usize,
    pub resolves: usize,
    pub symbolic_builds: usize,
    pub k_max: usize,
    pub timings: HostTimings,
    pub elapsed: Duration,
    pub error: Option<String>,
}

impl HostGrid {
    /// Extract an immutable unconstrained [`HostGrid`] + [`HostEntityCatalog`] directly
    /// from an initialized source [`World`] (`PowerFlowMat` + `PFCommonData` + `NodeLookup`),
    /// without mutating any component or resource in the source `World`.
    pub fn from_world_unconstrained(
        source_world: &mut World,
    ) -> Result<(Self, HostEntityCatalog), String> {
        let mat = source_world
            .get_resource::<PowerFlowMat>()
            .ok_or("HostGrid::from_world_unconstrained requires PowerFlowMat in source World")?
            .clone();
        let sbase = source_world
            .get_resource::<PFCommonData>()
            .ok_or("HostGrid::from_world_unconstrained requires PFCommonData in source World")?
            .sbase;

        let n_host = mat.v_bus_init.len();
        if n_host == 0 {
            return Err("HostGrid: empty network (0 buses)".into());
        }
        let n_active = mat.npq + mat.npv;
        if n_active >= n_host {
            return Err("HostGrid: invalid bus partition (missing slack bus)".into());
        }

        let mirror = mirror_positions(&mat.y_bus);
        let j_pat = JacobianCache::build_from_permuted(
            mat.y_bus.col_offsets(),
            mat.y_bus.row_indices(),
            mat.npv,
            mat.npq,
        );

        let s_base_pu: Vec<Complex64> = mat.s_bus.iter().copied().collect();
        let s_dir_pu = s_base_pu.clone();
        let v_init: Vec<Complex64> = mat.v_bus_init.iter().copied().collect();
        let perm_to_orig = mat.from_perm.clone();
        let orig_to_host_perm = mat.to_perm.clone();

        // Build read-only source Entity catalog (zero mutation).
        let n_lookup = source_world
            .get_resource::<NodeLookup>()
            .map_or(n_host, |l| l.len());
        let mut orig_bus_entities = vec![None; n_lookup.max(n_host)];
        {
            let mut q = source_world.query::<(Entity, &BusMatrixIndex)>();
            for (entity, idx) in q.iter(source_world) {
                if idx.0 < orig_bus_entities.len() {
                    orig_bus_entities[idx.0] = Some(entity);
                }
            }
        }
        let host_bus_entities = perm_to_orig
            .iter()
            .map(|&orig| orig_bus_entities.get(orig).copied().flatten())
            .collect();

        let grid = Self {
            n_host,
            npq: mat.npq,
            npv: mat.npv,
            n_static_slack: n_host - mat.npq - mat.npv,
            n_dyn: 0,
            n_aux: 0,
            sbase,
            y_host: mat.y_bus,
            mirror,
            j_pat,
            s_base_pu,
            s_dir_pu,
            v_init,
            perm_to_orig,
            orig_to_host_perm,
            n_orig_buses: n_host,
        };
        let catalog = HostEntityCatalog {
            orig_bus_entities,
            host_bus_entities,
        };
        Ok((grid, catalog))
    }
}

#[inline]
pub(crate) fn single_threaded_schedule(label: impl ScheduleLabel) -> Schedule {
    let mut schedule = Schedule::new(label);
    schedule.set_executor(SingleThreadedExecutor::new());
    schedule
}

/// Composable builder assembling a [`KronHost`] via standard Bevy [`Plugin`]s.
pub struct KronHostBuilder<S: Solve + Default + Send + Sync + 'static = DefaultSolver> {
    app: App,
    _marker: PhantomData<S>,
}

impl<S: Solve + Default + Send + Sync + 'static> KronHostBuilder<S> {
    pub fn new(grid: HostGrid, catalog: HostEntityCatalog) -> Self {
        let mut app = App::new();
        for schedule in [
            single_threaded_schedule(SolverReset),
            single_threaded_schedule(SolverSaveCheckpoint),
            single_threaded_schedule(SolverRollback),
            single_threaded_schedule(SolverSyncLoading),
            single_threaded_schedule(SolverValidate),
            single_threaded_schedule(SolverCompile),
            single_threaded_schedule(SolverPre),
            single_threaded_schedule(SolverUpdate),
            single_threaded_schedule(SolverPost),
        ] {
            app.add_schedule(schedule);
        }

        let n_host = grid.n_host;
        let state = HostState::from_grid(&grid);
        let ws = MatrixWorkspace::<S>::from_grid(&grid);

        app.insert_resource(grid);
        app.insert_resource(catalog);
        app.insert_resource(state);
        app.insert_resource(PortStampTable::new(n_host));
        app.insert_resource(BorderTable::new(n_host));
        app.insert_resource(CustomBorderRegistry::default());
        app.insert_resource(HostCommandPipe::default());
        app.insert_resource(HostSolveOptions::default());
        app.insert_resource(ws);

        app.add_plugins(HostMatrixPlugin::<S>::default());

        Self {
            app,
            _marker: PhantomData,
        }
    }

    /// Install any constraint, plant, VPP, or CPF plugin into this host.
    pub fn add_plugin<P: Plugin>(mut self, plugin: P) -> Self {
        self.app.add_plugins(plugin);
        self
    }

    /// Insert an additional resource prior to finalization.
    pub fn insert_resource<R: Resource>(mut self, res: R) -> Self {
        self.app.insert_resource(res);
        self
    }

    /// Access the underlying `World` during construction (e.g., to spawn archetype entities).
    pub fn world_mut(&mut self) -> &mut World {
        self.app.world_mut()
    }

    /// Finalize plugin initialization and hand the `World` to an explicit [`KronHost`].
    pub fn build(mut self) -> KronHost<S> {
        self.app.finish();
        self.app.cleanup();
        let world = std::mem::take(self.app.world_mut());
        KronHost {
            world,
            _marker: PhantomData,
        }
    }
}

/// Top-level explicit power-flow host owning an isolated ECS `World` and driving
/// `SolverPre -> convergence -> SolverUpdate -> SolverPost` directly under Rust control.
pub struct KronHost<S: Solve + Default + Send + Sync + 'static = DefaultSolver> {
    world: World,
    _marker: PhantomData<S>,
}

impl<S: Solve + Default + Send + Sync + 'static> KronHost<S> {
    /// Start a composable builder from an immutable [`HostGrid`] and [`HostEntityCatalog`].
    pub fn builder(grid: HostGrid, catalog: HostEntityCatalog) -> KronHostBuilder<S> {
        KronHostBuilder::new(grid, catalog)
    }

    /// Build a zero-constraint pass-through host directly from an initialized source [`World`].
    pub fn from_world_unconstrained(source_world: &mut World) -> Result<Self, String> {
        let (grid, catalog) = HostGrid::from_world_unconstrained(source_world)?;
        Ok(Self::builder(grid, catalog).build())
    }

    #[inline]
    pub fn world(&self) -> &World {
        &self.world
    }

    #[inline]
    pub fn world_mut(&mut self) -> &mut World {
        &mut self.world
    }

    #[inline]
    pub fn grid(&self) -> &HostGrid {
        self.world.resource::<HostGrid>()
    }

    #[inline]
    pub fn state(&self) -> &HostState {
        self.world.resource::<HostState>()
    }

    #[inline]
    pub fn catalog(&self) -> &HostEntityCatalog {
        self.world.resource::<HostEntityCatalog>()
    }

    /// Push a deterministic command onto [`HostCommandPipe`] (zero `Changed<T>`).
    #[inline]
    pub fn push_command(&mut self, cmd: HostCommand) {
        self.world.resource_mut::<HostCommandPipe>().push(cmd);
    }

    /// Reset cached symbolic/numeric linear solver state.
    pub fn reset_solver(&mut self) {
        self.world
            .resource_mut::<MatrixWorkspace<S>>()
            .reset_solver();
    }

    /// Explicitly drain and apply all queued commands in [`HostCommandPipe`] with zero clones.
    pub fn flush_commands(&mut self) {
        let cmds: Vec<HostCommand> = {
            let mut pipe = self.world.resource_mut::<HostCommandPipe>();
            if pipe.is_empty() {
                return;
            }
            std::mem::take(&mut pipe.queue)
        };
        let mut loading_changed = false;
        self.world.resource_scope(|world, grid: Mut<HostGrid>| {
            let mut state = world.resource_mut::<HostState>();
            for cmd in cmds {
                match cmd {
                    HostCommand::SetLoading(alpha) => {
                        state.loading_alpha = alpha;
                        loading_changed = true;
                    }
                    HostCommand::SetSolveMode(mode) => state.mode = mode,
                    HostCommand::ResetVoltagesToInit => state.reset_to_init(&grid),
                    HostCommand::SetVoltages(v_new) => {
                        if v_new.len() == state.v.len() {
                            state.v.copy_from_slice(&v_new);
                            state.sync_polar_from_v();
                        }
                    }
                }
            }
        });
        if loading_changed {
            self.world.run_schedule(SolverSyncLoading);
        }
    }

    /// Clear per-iteration channel tables and refresh `s_calc_grid` + `inv_vmag` once.
    pub fn prepare_iteration(&mut self, iter: usize) {
        self.world.resource_mut::<PortStampTable>().clear();
        self.world.resource_mut::<BorderTable>().clear();

        self.world.resource_scope(|world, grid: Mut<HostGrid>| {
            let mut state = world.resource_mut::<HostState>();
            state.iter = iter;
            state.damping = 1.0;
            state.d_alpha = 0.0;
            state.extra_mismatch = 0.0;
            state.force_continue = false;
            state.last_error = None;
            compute_grid_power_and_inv_vmag(&grid, &mut state);
        });
    }

    /// Run Phase 1 (`SolverPre`): archetypes, constraints, and VPP meshes emit into dual channels.
    pub fn run_pre(&mut self) {
        let t = Instant::now();
        self.world.run_schedule(SolverPre);
        let dt = t.elapsed();
        self.world
            .resource_mut::<MatrixWorkspace<S>>()
            .timings
            .pre_update += dt;
    }

    /// Assemble total host + border mismatch from `s_calc_grid`, `PortStampTable`, and `BorderTable`.
    pub fn assemble_residual(&mut self) -> f64 {
        let mut max_mis = 0.0;
        self.world.resource_scope(|world, grid: Mut<HostGrid>| {
            world.resource_scope(|world, ports: Mut<PortStampTable>| {
                world.resource_scope(|world, border: Mut<BorderTable>| {
                    let mut state = world.resource_mut::<HostState>();
                    max_mis = assemble_host_residual(&grid, &ports, &border, &mut state);
                });
            });
        });
        max_mis
    }

    /// Run Phase 2 (`SolverUpdate`): pure matrix assembly + KLU + Wavefront Schur.
    pub fn run_update(&mut self) -> Result<(), String> {
        self.world.run_schedule(SolverUpdate);
        if let Some(err) = self.world.resource::<HostState>().last_error.clone() {
            return Err(err);
        }
        Ok(())
    }

    /// Run Phase 3 (`SolverPost`): damped voltage update + plugin/VPP internal recovery.
    pub fn run_post(&mut self) {
        let t = Instant::now();
        self.world.run_schedule(SolverPost);
        let dt = t.elapsed();
        self.world
            .resource_mut::<MatrixWorkspace<S>>()
            .timings
            .post_update += dt;
    }

    /// Snapshot host and all installed plugin states via [`SolverSaveCheckpoint`].
    pub fn save_checkpoint(&mut self) {
        self.world.run_schedule(SolverSaveCheckpoint);
    }

    /// Restore host and all installed plugin states from the last [`SolverSaveCheckpoint`].
    pub fn rollback_checkpoint(&mut self) {
        self.world.run_schedule(SolverRollback);
    }

    /// Explicitly drain `ConstraintCommandPipe` and run `SolverValidate -> SolverCompile` when
    /// structural compilation is pending (used by both top-level `solve()` and recursive subdomains).
    pub fn ensure_compiled(&mut self) -> Result<(), String> {
        let run_validate_compile = if self
            .world
            .contains_resource::<super::constraint_world::ConstraintCommandPipe>()
        {
            self.flush_constraint_commands()
        } else {
            true
        };
        if run_validate_compile {
            self.world.resource_mut::<HostState>().last_error = None;
            self.world.run_schedule(SolverValidate);
            if let Some(val_err) = self.world.resource::<HostState>().last_error.clone() {
                return Err(val_err);
            }

            self.world.run_schedule(SolverCompile);
            if let Some(compile_err) = self.world.resource::<HostState>().last_error.clone() {
                return Err(compile_err);
            }
        }
        Ok(())
    }

    /// Execute a full explicit Newton-Raphson power-flow solve.
    pub fn solve(&mut self, opts: &HostSolveOptions) -> HostSolveReport {
        let started = Instant::now();
        *self.world.resource_mut::<HostSolveOptions>() = *opts;
        self.world
            .resource_mut::<MatrixWorkspace<S>>()
            .reset_run_stats();

        // Phase 0a & 0b: flush explicit `ConstraintCommandPipe` (numeric diffs run in-place with
        // 0 recompiles; `RebuildStructure` runs `SolverValidate -> SolverCompile` once; empty pipe = 0.00 ms).
        if let Err(err) = self.ensure_compiled() {
            return self.build_early_error_report(started, err);
        }

        // Phase 0c: apply queued commands & reset solver state for fresh Newton solve.
        if opts.reset_voltages_before_solve {
            self.push_command(HostCommand::ResetVoltagesToInit);
        }
        self.flush_commands();
        if opts.reset_voltages_before_solve {
            self.world.run_schedule(SolverReset);
        }
        if opts.init_with_dc
            && let Err(err) = self.dc_initialize()
        {
            return self.build_early_error_report(started, err);
        }

        let mut converged = false;
        let mut iterations = 0usize;
        let mut max_mismatch = f64::INFINITY;
        let mut error = None;

        for iter in 0..opts.max_iter {
            self.prepare_iteration(iter);
            self.run_pre();
            if let Some(pre_err) = self.world.resource::<HostState>().last_error.clone() {
                error = Some(pre_err);
                iterations = iter;
                break;
            }
            max_mismatch = self.assemble_residual();

            let force_continue = self.world.resource::<HostState>().force_continue;
            if max_mismatch < opts.tol && !force_continue {
                converged = true;
                iterations = iter;
                break;
            }

            if let Err(err) = self.run_update() {
                error = Some(err);
                iterations = iter + 1;
                break;
            }
            self.run_post();
            iterations = iter + 1;
        }

        if !converged && error.is_none() {
            self.prepare_iteration(iterations);
            self.run_pre();
            if let Some(pre_err) = self.world.resource::<HostState>().last_error.clone() {
                error = Some(pre_err);
            } else {
                max_mismatch = self.assemble_residual();
                let force_continue = self.world.resource::<HostState>().force_continue;
                if max_mismatch < opts.tol && !force_continue {
                    converged = true;
                }
            }
        }

        let grid = self.world.resource::<HostGrid>();
        let state = self.world.resource::<HostState>();
        let ws = self.world.resource::<MatrixWorkspace<S>>();

        let mut v_orig = DVector::from_element(grid.n_orig_buses, Complex64::new(1.0, 0.0));
        for (perm, &orig) in grid.perm_to_orig.iter().enumerate() {
            if orig < v_orig.len() {
                v_orig[orig] = state.v[perm];
            }
        }
        let v_host = state.v.clone();
        let factorizations = ws.factorizations;
        let resolves = ws.resolves;
        let symbolic_builds = ws.symbolic_builds;
        let k_max = ws.k_max;
        let timings = ws.timings;

        // Back-fill voltages & LocalQReaction of 1-port condensed leaf generator substructures.
        {
            let mut leaf_results: Vec<(usize, f64)> = Vec::new();
            let mut q = self.world.query::<(
                &super::plugins::TerminalUnitSpec,
                &super::plugins::TerminalUnitState,
            )>();
            for (spec, st) in q.iter(&self.world) {
                if spec.orig_g < v_orig.len() {
                    v_orig[spec.orig_g] = st.v_g;
                }
                leaf_results.push((spec.orig_g, st.q_gen_pu));
            }
            if !leaf_results.is_empty()
                && let Some(buses) = self
                    .world
                    .get_resource::<super::plugins::HostBusEntities>()
                    .cloned()
            {
                for (orig_g, q_gen_pu) in leaf_results {
                    if let Some(ent) = buses.by_orig(orig_g) {
                        let base_pu = self
                            .world
                            .get::<super::plugins::LocalReactiveCtrl>(ent)
                            .map_or(0.0, |c| c.base_pu);
                        if let Some(mut rq) =
                            self.world.get_mut::<super::plugins::LocalQReaction>(ent)
                        {
                            rq.value = q_gen_pu - base_pu;
                            rq.border_handle = None;
                        }
                    }
                }
            }
        }

        HostSolveReport {
            converged,
            iterations,
            max_mismatch,
            v_host,
            v_orig,
            factorizations,
            resolves,
            symbolic_builds,
            k_max,
            timings,
            elapsed: started.elapsed(),
            error,
        }
    }

    fn build_early_error_report(&self, started: Instant, err: String) -> HostSolveReport {
        let grid = self.world.resource::<HostGrid>();
        let state = self.world.resource::<HostState>();
        let ws = self.world.resource::<MatrixWorkspace<S>>();
        let mut v_orig = DVector::from_element(grid.n_orig_buses, Complex64::new(1.0, 0.0));
        for (perm, &orig) in grid.perm_to_orig.iter().enumerate() {
            if orig < v_orig.len() && perm < state.v.len() {
                v_orig[orig] = state.v[perm];
            }
        }
        HostSolveReport {
            converged: false,
            iterations: 0,
            max_mismatch: f64::INFINITY,
            v_host: state.v.clone(),
            v_orig,
            factorizations: ws.factorizations,
            resolves: ws.resolves,
            symbolic_builds: ws.symbolic_builds,
            k_max: ws.k_max,
            timings: ws.timings,
            elapsed: started.elapsed(),
            error: Some(err),
        }
    }

    /// Opt-in writeback of the converged voltage vector to a source [`World`] as [`PowerFlowResult`].
    pub fn apply_report_to_world(report: &HostSolveReport, source_world: &mut World) {
        source_world.insert_resource(PowerFlowResult {
            v: report.v_orig.clone(),
            iterations: report.iterations,
            converged: report.converged,
        });
    }
}
