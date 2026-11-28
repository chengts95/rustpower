//! Bordered Schur-complement Q-limit and coordinated remote voltage control SubApp plugin.
//!
//! Design goals:
//! - **Zero cost when unused**: base power flow (`PowerFlowMat`, `newton_pf`) is untouched.
//! - **SubApp isolation**: reads an initialized source [`World`](bevy_ecs::world::World) once
//!   and owns all solver buffers, symbolic analysis, and results inside a private Bevy `App`.
//! - **No pre-allocated full-PQ slots**: keeps the reduced `(2*npq + npv)` base Jacobian `J0`
//!   intact and borders only currently active local Q-limited PV buses and configured remote
//!   voltage control groups via a tiny dense `k x k` Schur complement.
//! - **Unified Box-MCP (`clip` + `mid`)**: supports bidirectional PV<->PQ release, single- and
//!   multi-generator coordinated remote voltage control with participation factors, automatic
//!   redistribution upon individual Q saturation, and graceful release when all units saturate.

pub mod border;
pub mod cpf;
mod kernels;
pub mod model;
pub mod subapp;

#[cfg(test)]
mod tests;

pub use border::QlimWorkspace;
pub use cpf::{BifurcationType, CpfQlimOptions, CpfQlimPoint, CpfQlimReport};
pub use model::{
    BusQLimits, BusQStatus, QlimOptions, QlimReport, QlimTimings, RemoteGroupResult,
    RemoteGroupStatus, RemoteVoltageGroup, RemoteVoltageMember, SharedQlimBaseline,
};
pub use subapp::{PreparedQlim, QlimControlPlugin, prepare_qlim};
