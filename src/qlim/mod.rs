//! Shared configuration, report, and Box-MCP kernel types for augmented Q-limit,
//! coordinated remote voltage control (RVC), and constrained CPF studies.
//!
//! All solvers now live in [`crate::kron_ecs`] (`PreparedAugmented` / `AugmentedStudy` /
//! `KronHost` / `KronCpfKernel`).

pub mod cpf;
pub(crate) mod kernels;
pub mod model;

pub use cpf::{BifurcationType, CpfQlimOptions, CpfQlimPoint, CpfQlimReport};
pub use kernels::{BoxBranch, BoxEvaluation, evaluate_box_mcp};
pub use model::{
    BusQLimits, BusQStatus, QlimOptions, QlimReport, QlimTimings, RemoteGroupResult,
    RemoteGroupStatus, RemoteVoltageGroup, RemoteVoltageGroups, RemoteVoltageMember,
};
