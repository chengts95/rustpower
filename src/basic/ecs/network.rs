#![allow(deprecated)]
use std::fmt;

use bevy_app::prelude::*;
use bevy_ecs::{component::Mutable, prelude::*, world::error::EntityMutableFetchError};

use crate::basic::{newton_pf, newton_pf_iwamoto, newtonpf::NewtonCache, solver::DefaultSolver};

use super::{
    plugin::DefaultPlugins,
    powerflow::{init::BasePFInitPlugins, systems::*},
};
#[derive(Clone, SystemSet, Debug, Hash, PartialEq, Eq)]
pub enum SolverStage {
    BeforeSolve,
    Solve,
    AfterSolve,
}
#[derive(Default, Resource)]
pub struct PowerFlowSolver {
    pub solver: DefaultSolver,
}

/// Represents the ground node in the network.
pub const GND: i64 = -1;

/// Represents the power grid, managing the ECS world for power flow calculations.
#[derive(Default)]
pub struct PowerGrid {
    data_storage: App,
}

/// Trait for performing operations on ECS data, such as getting and mutating components of entities.
pub trait DataOps {
    fn get_entity_mut(
        &mut self,
        entity: Entity,
    ) -> Result<EntityWorldMut<'_>, EntityMutableFetchError>;
    fn get_mut<T>(&'_ mut self, entity: Entity) -> Option<Mut<'_, T>>
    where
        T: Component<Mutability = Mutable>;
    fn get<T>(&self, entity: Entity) -> Option<&T>
    where
        T: Component;
    fn world_mut(&mut self) -> &mut World;
    fn world(&self) -> &World;
}

/// Trait for defining power flow operations, such as initializing and running the power flow calculation.
pub trait PowerFlow {
    /// Initializes the power flow network by preparing matrices and resources required for the computation.
    fn init_pf_net(&mut self);

    /// Runs the power flow calculation using the Newton-Raphson method.
    fn run_pf(&mut self);
}

impl PowerFlow for PowerGrid {
    fn init_pf_net(&mut self) {
        // Initialize the power flow network, prepare matrices, and store them as ECS resources.

        self.world_mut().insert_resource(PowerFlowConfig {
            max_it: None,
            tol: None,
        });

        self.app_mut()
            .add_plugins((BasePFInitPlugins, DefaultPlugins));
        let world = self.world_mut();

        let mut schedules = world.get_resource_mut::<Schedules>().unwrap();

        let mut s = schedules.remove(Startup).unwrap();
        s.run(world);

        //let mut schedules = world.get_resource_mut::<Schedules>().unwrap();
        //.schedules.insert(s
    }

    fn run_pf(&mut self) {
        self.app_mut().update();
    }
}

pub fn apply_permutation(mut mat: ResMut<PowerFlowMat>) {
    let p_vec = mat.from_perm.clone();
    let p_inv = mat.to_perm.clone();

    mat.y_bus =
        crate::basic::sparse::utils::permute_csc_to_csc_local_sort(&mat.y_bus, &p_vec, &p_inv);

    let mut new_s_bus = mat.s_bus.clone();
    let mut new_v_bus = mat.v_bus_init.clone();
    for (new_idx, &old_idx) in p_vec.iter().enumerate() {
        new_s_bus[new_idx] = mat.s_bus[old_idx];
        new_v_bus[new_idx] = mat.v_bus_init[old_idx];
    }
    mat.s_bus = new_s_bus;
    mat.v_bus_init = new_v_bus;
}

#[allow(unused)]
fn apply_inversed_permutation(mut mat: ResMut<PowerFlowMat>) {
    let p_vec = mat.to_perm.clone();
    let p_inv = mat.from_perm.clone();

    mat.y_bus =
        crate::basic::sparse::utils::permute_csc_to_csc_local_sort(&mat.y_bus, &p_vec, &p_inv);

    let mut new_s_bus = mat.s_bus.clone();
    let mut new_v_bus = mat.v_bus_init.clone();
    for (new_idx, &old_idx) in p_vec.iter().enumerate() {
        new_s_bus[new_idx] = mat.s_bus[old_idx];
        new_v_bus[new_idx] = mat.v_bus_init[old_idx];
    }
    mat.s_bus = new_s_bus;
    mat.v_bus_init = new_v_bus;
}
/// ECS system that runs the p ower flow calculation based on the current configuration and matrices.
///
/// # Parameters
/// - `cmd`: Command buffer to insert the result resource.
/// - `mat`: Power flow matrices resource.
/// - `cfg`: Power flow configuration resource.
pub fn ecs_run_pf(
    mut cmd: Commands,
    mat: Res<PowerFlowMat>,
    cfg: Res<PowerFlowConfig>,
    mut solver: ResMut<PowerFlowSolver>,
    mut cache: Option<ResMut<NewtonCache>>,
) {
    // A grid without buses, or without a slack bus (npv + npq == n), has no
    // valid power flow problem; report non-convergence instead of letting the
    // solver kernel panic on an empty/degenerate partition.
    if mat.npv + mat.npq >= mat.v_bus_init.len() {
        cmd.insert_resource(PowerFlowResult {
            v: mat.v_bus_init.clone_owned(),
            iterations: 0,
            converged: false,
        });
        return;
    }

    let v_init = &mat.v_bus_init;
    let max_it = cfg.max_it;
    let tol = cfg.tol;
    let v = newton_pf(
        &mat.y_bus,
        &mat.s_bus,
        v_init,
        mat.npv,
        mat.npq,
        tol,
        max_it,
        &mut solver.solver,
        cache.as_deref_mut(),
    );

    let n = mat.v_bus_init.len();
    if v.is_ok() && cache.is_some() {
        cmd.insert_resource(super::powerflow::prepare::CachedNewtonResult);
    }
    match v {
        Ok((v_perm, iterations)) => {
            let mut v_orig =
                nalgebra::DVector::from_element(n, num_complex::Complex64::new(0.0, 0.0));
            for (new_idx, &orig_idx) in mat.from_perm.iter().enumerate() {
                v_orig[orig_idx] = v_perm[new_idx];
            }
            cmd.insert_resource(PowerFlowResult {
                v: v_orig,
                iterations,
                converged: true,
            });
        }
        Err((_err, v_perm_err, its)) => {
            let mut v_orig =
                nalgebra::DVector::from_element(n, num_complex::Complex64::new(0.0, 0.0));
            for (new_idx, &orig_idx) in mat.from_perm.iter().enumerate() {
                v_orig[orig_idx] = v_perm_err[new_idx];
            }
            cmd.insert_resource(PowerFlowResult {
                v: v_orig,
                iterations: its,
                converged: false,
            });
        }
    }
}

/// ECS system that runs the power flow calculation using the Iwamoto optimal multiplier method.
pub fn iwamoto_run_pf(
    mut cmd: Commands,
    mat: Res<PowerFlowMat>,
    cfg: Res<PowerFlowConfig>,
    mut solver: ResMut<PowerFlowSolver>,
) {
    if mat.npv + mat.npq >= mat.v_bus_init.len() {
        cmd.insert_resource(PowerFlowResult {
            v: mat.v_bus_init.clone_owned(),
            iterations: 0,
            converged: false,
        });
        return;
    }

    let v_init = &mat.v_bus_init;
    let max_it = cfg.max_it;
    let tol = cfg.tol;
    let v = newton_pf_iwamoto(
        &mat.y_bus,
        &mat.s_bus,
        v_init,
        mat.npv,
        mat.npq,
        tol,
        max_it,
        &mut solver.solver,
    );

    let n = mat.v_bus_init.len();
    match v {
        Ok((v_perm, iterations)) => {
            let mut v_orig =
                nalgebra::DVector::from_element(n, num_complex::Complex64::new(0.0, 0.0));
            for (new_idx, &orig_idx) in mat.from_perm.iter().enumerate() {
                v_orig[orig_idx] = v_perm[new_idx];
            }
            cmd.insert_resource(PowerFlowResult {
                v: v_orig,
                iterations,
                converged: true,
            });
        }
        Err((_err, v_perm_err, its)) => {
            let mut v_orig =
                nalgebra::DVector::from_element(n, num_complex::Complex64::new(0.0, 0.0));
            for (new_idx, &orig_idx) in mat.from_perm.iter().enumerate() {
                v_orig[orig_idx] = v_perm_err[new_idx];
            }
            cmd.insert_resource(PowerFlowResult {
                v: v_orig,
                iterations: its,
                converged: false,
            });
        }
    }
}
impl PowerGrid {
    pub fn app(&self) -> &App {
        &self.data_storage
    }
    pub fn app_mut(&mut self) -> &mut App {
        &mut self.data_storage
    }

    /// Prepare a reusable fixed-topology LMPF study from the current grid.
    pub fn prepare_lmpf(&mut self) -> crate::lm::study::PreparedLmpf {
        self.prepare_lmpf_with_backend(crate::lm::LmpfBackend::default())
    }

    pub fn prepare_lmpf_with_backend(
        &mut self,
        backend: crate::lm::LmpfBackend,
    ) -> crate::lm::study::PreparedLmpf {
        self.run_pf();
        crate::lm::study::PreparedLmpf::with_backend(
            self.world().resource::<PowerFlowMat>().clone(),
            backend,
        )
    }

    /// Trace a PV curve by scaling the present net injections with one lambda.
    /// Bus types remain fixed and network parameters are not modified.
    pub fn run_cpf(
        &mut self,
        options: crate::cpf::CpfOptions,
    ) -> Result<crate::cpf::CpfReport, String> {
        use crate::cpf::{CpfNose, CpfSolver};
        options.validate()?;
        let previous = self.world().resource::<PowerFlowConfig>().clone();
        self.world_mut().insert_resource(PowerFlowConfig {
            max_it: Some(options.base_max_iter),
            tol: Some(options.tol),
        });
        self.run_pf();
        self.world_mut().insert_resource(previous);

        let base = self.world().resource::<PowerFlowResult>();
        if !base.converged {
            return Err(format!(
                "CPF base power flow did not converge after {} iterations",
                base.iterations
            ));
        }
        let mat = self.world().resource::<PowerFlowMat>().clone();
        let mut solver_base = nalgebra::DVector::zeros(mat.v_bus_init.len());
        for (solver, &physical) in mat.from_perm.iter().enumerate() {
            solver_base[solver] = base.v[physical];
        }
        let mut solver = CpfSolver::new(
            &mat.y_bus,
            mat.npv,
            mat.npq,
            mat.s_bus.clone(),
            mat.v_bus_init.clone(),
            DefaultSolver::default(),
        );
        let mut report =
            solver.run_from_base(&mat.y_bus, solver_base, base.iterations, &options)?;
        let physical = |voltage: &nalgebra::DVector<num_complex::Complex64>| {
            let mut result = nalgebra::DVector::zeros(voltage.len());
            for (solver, &physical) in mat.from_perm.iter().enumerate() {
                result[physical] = voltage[solver];
            }
            result
        };
        for point in &mut report.points {
            point.voltage = physical(&point.voltage);
        }
        if let Some(CpfNose { voltage, .. }) = &mut report.nose {
            *voltage = physical(voltage);
        }
        Ok(report)
    }

    /// Trace a PV curve with unified Box-MCP local Q-limits and/or coordinated
    /// multi-generator remote voltage control (RVC) inside an isolated `SubApp`.
    ///
    /// Leaves the source ECS `World` unmodified while reusing the invariant base
    /// `J0` symbolic factorization across all active-set transitions and nose/LIB points.
    pub fn run_cpf_qlim(
        &mut self,
        options: crate::qlim::CpfQlimOptions,
        remote_groups: &[crate::qlim::RemoteVoltageGroup],
    ) -> Result<crate::qlim::CpfQlimReport, String> {
        options.validate()?;
        if !self.world().contains_resource::<PowerFlowMat>() {
            self.run_pf();
        }
        let mut prepared = crate::qlim::prepare_qlim(self.world_mut(), remote_groups)?;
        prepared.run_cpf(options)
    }
}
impl DataOps for PowerGrid {
    fn world(&self) -> &World {
        self.app().world()
    }
    fn world_mut(&mut self) -> &mut World {
        self.app_mut().world_mut()
    }
    fn get<T: Component>(&self, entity: Entity) -> Option<&T> {
        self.world().get(entity)
    }
    fn get_mut<T>(&'_ mut self, entity: Entity) -> Option<Mut<'_, T>>
    where
        T: Component<Mutability = Mutable>,
    {
        self.world_mut().get_mut(entity)
    }
    fn get_entity_mut(
        &mut self,
        entity: Entity,
    ) -> Result<EntityWorldMut<'_>, EntityMutableFetchError> {
        self.world_mut().get_entity_mut(entity)
    }
}

#[derive(Debug)]
pub enum ParseError {
    InvalidData,
    ConversionError(String),
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ParseError::InvalidData => write!(f, "Invalid input data"),
            ParseError::ConversionError(msg) => write!(f, "Conversion failed: {}", msg),
        }
    }
}
impl std::error::Error for ParseError {}

#[cfg(test)]
#[allow(unused_imports)]
mod tests {
    use bevy_ecs::system::RunSystemOnce;
    use nalgebra::ComplexField;

    use crate::{
        basic::{self},
        io::pandapower::load_csv_zip,
        prelude::PPNetwork,
    };

    use super::*;
    use std::env;

    /// Test case for running power flow in the ECS system.
    #[test]
    fn test_ecs_pf() {
        let dir = env::var("CARGO_MANIFEST_DIR").unwrap();
        let folder = format!("{}/cases/IEEE118", dir);
        let name = folder.to_owned() + "/data.zip";
        let net = load_csv_zip(&name).unwrap();

        let mut pf_net = PowerGrid::default();
        pf_net.world_mut().insert_resource(PPNetwork(net));
        pf_net.init_pf_net();
        pf_net.run_pf();
        assert_eq!(
            pf_net
                .world()
                .get_resource::<PowerFlowResult>()
                .unwrap()
                .converged,
            true
        );
    }
}
