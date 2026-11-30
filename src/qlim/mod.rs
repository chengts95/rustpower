//! Bordered Schur-complement Q-limit and coordinated remote voltage control plugin.
//!
//! Architecture (split by lifetime & responsibility):
//! - `model`: frozen immutable baseline (`SharedQlimBaseline`), options, and reports;
//! - `kernels`: pure Box-MCP classification, border column/row fill, dense Schur LU;
//! - `partition`: shared sparse host partition, adaptive promotion, scaled physics;
//! - `schur`: shared zero-copy wavefront fused dual-sparse Schur and CPF `(k+1)` solver;
//! - `border`: thin single-point SSN driver over `partition` + `schur`;
//! - `cpf_adapter`: [`AugmentedCpfKernel`] and [`AugmentedBorderPlugin`] for `crate::cpf::CpfStudy`;
//! - `subapp`: single-point `PreparedQlim` SubApp wrapper;
//! - `cpf`: backward-compatible `CpfQlimOptions` / `CpfQlimReport` facade.

pub mod border;
pub mod cpf;
pub mod cpf_adapter;
pub(crate) mod kernels;
pub mod model;
mod partition;
mod schur;
pub mod subapp;

#[cfg(test)]
mod tests;

pub use border::QlimWorkspace;
pub use cpf::{BifurcationType, CpfQlimOptions, CpfQlimPoint, CpfQlimReport};
pub use cpf_adapter::{AugmentedBorderPlugin, AugmentedCpfKernel};
pub use model::{
    BusQLimits, BusQStatus, QlimOptions, QlimReport, QlimTimings, RemoteGroupResult,
    RemoteGroupStatus, RemoteVoltageGroup, RemoteVoltageMember, SharedQlimBaseline,
};
pub use subapp::{PreparedQlim, QlimControlPlugin, prepare_qlim};
