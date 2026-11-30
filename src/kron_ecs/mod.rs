//! Composable ECS Dual-Kron Power-Flow Host (`kron_ecs`).
//!
//! Architecture:
//! - Pure-matrix two-channel contract ([`PortStampTable`] for inward `b = 1` zero-fill-in
//!   condensation, [`BorderTable`] for outward `k`-port on-demand Wavefront Schur).
//! - Explicit top-level [`KronHost`] driving `SolverPre -> convergence -> SolverUpdate -> SolverPost`
//!   with zero `Changed<T>` and zero `MainScheduleOrder` magic.
//! - Shared mathematical primitives ([`math`]), archetype constraint plugins ([`plugins`]),
//!   recursive [`VirtualPowerPlantMesh`] subdomains ([`vpp`]), and outer `crate::cpf` integration
//!   ([`cpf_adapter`]).

pub mod contract;
pub mod cpf_adapter;
pub mod extract;
pub mod global;
pub mod host;
pub mod kernel;
pub mod math;
pub mod plugins;
pub mod vpp;

#[cfg(test)]
mod tests;

pub use contract::{
    BorderHandle, BorderPort, BorderTable, HostCommand, HostCommandPipe, HostEntityCatalog,
    HostGrid, HostSolveOptions, HostState, HostTimings, NO_PORT_ENTRY, PortStampEntry,
    PortStampTable, PostSet, PreSet, SolveMode, SolverPost, SolverPre, SolverReset, SolverUpdate,
};
pub use cpf_adapter::{CpfBorderPlugin, CpfBorderState, CpfPortMode, KronCpfKernel};
pub use extract::{ExtractedGridBundle, build_constrained_host};
pub use global::{GlobalAssemblyWorkspace, GlobalAugmentedMatrixPlugin};
pub use host::{HostSolveReport, KronHost, KronHostBuilder};
pub use kernel::{HostMatrixPlugin, MatrixWorkspace};
pub use plugins::{
    ConstraintSchedulePlugin, MeshedPvPlugin, MeshedPvSpec, MeshedPvState, PoiRvcStarPlugin,
    PoiRvcStarSpec, PoiRvcStarState, PoiRvcUnitSpec, PoiRvcUnitState, QlimControlConfig,
    RemoteRvcCommand, RemoteRvcCommandPipe, RemoteRvcPlugin, RemoteRvcSpec, RemoteRvcState,
    TerminalPlantPlugin, TerminalUnitSpec, TerminalUnitState, collect_bus_status,
    collect_full_voltages, collect_remote_results,
};
pub use vpp::{
    VirtualPowerPlantMesh, VirtualPowerPlantPlugin, VppCommand, VppCommandPipe, VppCyberCommand,
    VppCyberMember, VppTieLine,
};
