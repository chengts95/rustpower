//! Consolidated RustPower v2 Core Integration Test Suite:
//! - `constraints`: Constraint SubWorld, 5-segment Native Global vs On-Demand Schur, gatekeepers,
//!   command pipe, and disk archive roundtrip.
//! - `elements`: First-class `PiBranch`, `Trafo3W`, pandapower impedance, and PSS/E loader.
//! - `archive_substructure`: 3-tier `Case/State/Result` Aurora/Arrow archive, `GsuPlant`/`StarPlant`,
//!   offline lifter, Monte Carlo `step()`, and 0-DOF SMIB Slack hosts.

mod archive_substructure;
mod constraints;
mod elements;
