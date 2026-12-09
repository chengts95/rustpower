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
pub mod study;
pub mod vpp;

#[cfg(test)]
mod tests;

pub use contract::{
    BorderHandle, BorderPort, BorderTable, CustomBorderRegistry, CustomBorderReservation,
    HostCommand, HostCommandPipe, HostEntityCatalog, HostGrid, HostSolveOptions, HostState,
    HostTimings, NO_PORT_ENTRY, PortStamp, PortStampEntry, PortStampTable, PostSet, PowerPort,
    PreSet, SolveMode, SolverPost, SolverPre, SolverReset, SolverUpdate, SolverValidate,
};
pub use cpf_adapter::{CpfBorderPlugin, CpfBorderState, CpfPortMode, KronCpfKernel};
pub use extract::{ExtractedGridBundle, build_constrained_host, ensure_prepared_powerflow_mat};
pub use global::{GlobalAssemblyWorkspace, GlobalAugmentedMatrixPlugin};
pub use host::{HostSolveReport, KronHost, KronHostBuilder};
pub use kernel::{HostMatrixPlugin, MatrixWorkspace};
pub use plugins::{
    ConstraintSchedulePlugin, ConstraintValidationPlugin, CoordP, CoordPAnchor, CoordQ,
    CoordQAnchor, CoordValue, HardFixedP, HardFixedQ, HostBusEntities, HostBusIndex, HostIslandId,
    HostOrigBus, InverterPriority, LocalActiveSlack, LocalPReaction, LocalQReaction,
    LocalReactiveCtrl, MeshedPvPlugin, MeshedPvSpec, MeshedPvState, PiecewiseDroop, PinVa, PinVm,
    PoiRvcStarPlugin, PoiRvcStarSpec, PoiRvcStarState, PoiRvcUnitSpec, PoiRvcUnitState,
    QlimControlConfig, RemoteRvcCommand, RemoteRvcCommandPipe, RemoteRvcPlugin, RemoteRvcSpec,
    RemoteRvcState, ShareActive, ShareReactive, SlackControlPlugin, Storage, StorageEval,
    StorageLimitStatus, StoragePlugin, StorageState, TerminalPlantPlugin, TerminalUnitSpec,
    TerminalUnitState, VscActiveControl, VscCondenseMode, VscConflictError, VscControl,
    VscConverter, VscDcEnvelope, VscLimitFlags, VscPlugin, VscPriority, VscReactiveControl,
    VscState, VscValveLimits, collect_bus_status, collect_full_voltages, collect_remote_results,
    evaluate_storage_point, validate_vsc_configuration,
};
pub use study::{
    AugmentedBackend, AugmentedInit, AugmentedStudy, AugmentedStudyError, EntityRemoteGroup,
    EntityRemoteMember, PreparedAugmented, apply_report_to_world, prepare_augmented,
    prepare_augmented_for_entities, prepare_augmented_with,
};
pub use vpp::{
    VirtualPowerPlantMesh, VirtualPowerPlantPlugin, VppActiveInterchange, VppActiveMember,
    VppCommand, VppCommandPipe, VppCyberCommand, VppCyberMember, VppInterchangeKind,
    VppInterchangeTarget, VppTieLine,
};
