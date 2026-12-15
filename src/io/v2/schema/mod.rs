//! Pure POD native RustPower v2 file schemas — one focused module per data concern.

pub mod branch;
pub mod bus;
pub mod composite;
pub mod device;
pub mod profile;

pub use branch::*;
pub use bus::*;
pub use composite::*;
pub use device::*;
pub use profile::*;

use serde::{Deserialize, Serialize};

fn default_schema_version() -> u32 {
    2
}

fn default_sbase() -> f64 {
    100.0
}

fn default_f_hz() -> f64 {
    50.0
}

/// Top-level single-grid RustPower native v2 `Case` document (100% solver-agnostic).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct V2CaseFile {
    #[serde(default = "default_schema_version")]
    pub schema_version: u32,
    #[serde(default)]
    pub name: String,
    #[serde(default = "default_sbase")]
    pub sbase_mva: f64,
    #[serde(default = "default_f_hz")]
    pub f_hz: f64,
    #[serde(default)]
    pub buses: Vec<BusFileRecord>,
    #[serde(default)]
    pub pi_branches: Vec<PiBranchFileRecord>,
    #[serde(default)]
    pub trafos3w: Vec<Trafo3WFileRecord>,
    #[serde(default)]
    pub shunts: Vec<ShuntFileRecord>,
    #[serde(default)]
    pub injections: Vec<InjectionFileRecord>,
    #[serde(default)]
    pub vscs: Vec<VscFileRecord>,
    #[serde(default)]
    pub storages: Vec<StorageFileRecord>,
    #[serde(default)]
    pub gsu_plants: Vec<GsuPlantFileRecord>,
    #[serde(default)]
    pub star_plants: Vec<StarPlantFileRecord>,
}
