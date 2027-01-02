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

pub mod constraint_world;
pub mod contract;
pub mod cpf_adapter;
pub mod nonsmooth_cpf;
pub use nonsmooth_cpf::*;
pub mod dc_init;
pub mod extract;
mod flat_interchange;
pub mod global;
pub mod global_native;
pub mod host;
pub mod hvdc;
pub mod kernel;
pub mod math;
pub mod plugins;
mod spectral;
pub use spectral::SpectralDiagnostics;
pub mod study;
pub mod subdomain;
#[cfg(feature = "archive")]
pub mod subworld_archive;
#[cfg(feature = "archive")]
pub mod v2_archive;
pub mod v2_lifter;
pub mod v2_model;
pub mod vpp;

#[cfg(test)]
mod tests;

pub use constraint_world::*;
pub use contract::*;
pub use cpf_adapter::*;
pub use dc_init::*;
pub use extract::*;
pub use global::*;
pub use global_native::*;
pub use host::*;
pub use hvdc::*;
pub use kernel::*;
pub use plugins::*;
pub use study::*;
pub use subdomain::*;
#[cfg(feature = "archive")]
pub use subworld_archive::*;
#[cfg(feature = "archive")]
pub use v2_archive::*;
pub use v2_lifter::*;
pub use v2_model::*;
pub use vpp::*;
