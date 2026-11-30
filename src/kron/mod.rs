//! Dual-Kron FEM Substructured Power-Flow Solver (`KronPFPlugins`).
//!
//! Clean, strictly acyclic module boundaries:
//! - `mesh`: flat FEM mesh (`HostMesh`, `PlantMesh`, `PlantPortSpec`, `PlantUnitSpec`, `KronMesh`);
//! - `extract`: read-only base-`World` compiler into `KronMesh` (zero mutations to base `World`,
//!   single-pass bus classification before building any matrix);
//! - `plant`: pure-math Inward-Kron 1-port plant condensation & recovery (1..m unit `PoiRvc` stars
//!   + `TerminalQlim` units, cached complex voltages);
//! - `assemble`: fixed-symbolic `J_host` assembly, active-port `2 x 2` diagonal stamping,
//!   zero-fill-in `PoiRvc` row elimination, and sparse global border emission;
//! - `schur`: Outward Wavefront Sparse Schur strictly for genuine global multi-port constraints;
//! - `solver`: single-pass Dual-Kron SSN engine (`KronWorkspace`);
//! - `plugin`: Bevy `KronPFPlugins` `PluginGroup` and isolated `PreparedKron` SubApp.

pub(crate) mod assemble;
pub mod extract;
pub mod mesh;
pub(crate) mod plant;
pub mod plugin;
pub(crate) mod schur;
pub mod solver;

#[cfg(test)]
mod tests;

pub use mesh::{
    HostMesh, KronMesh, KronOptions, KronReport, PlantMesh, PlantPortSpec, PlantUnitSpec,
    PoiRvcSpec, UnitControlKind,
};
pub use plugin::{DualKronSolverPlugin, KronPFPlugins, KronStatePlugin, PreparedKron, prepare_kron};
pub use solver::KronWorkspace;
