//! Native RustPower v2 Nodal Injections, Power-Electronic VSC, Storage, and Substructure schemas.

use serde::{Deserialize, Serialize};

use crate::kron_ecs::{
    GsuPlant, StarPlant, Storage, VscControl, VscConverter, VscDcEnvelope, VscValveLimits,
};

fn default_true() -> bool {
    true
}

/// Static scheduled nodal net injection (`+P/+Q` = generation into bus; `-P/-Q` = load absorbed).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct InjectionFileRecord {
    pub id: u64,
    pub bus: i64,
    #[serde(default = "default_true")]
    pub in_service: bool,
    /// Active power injected into bus (MW; negative for load).
    pub p_mw: f64,
    /// Reactive power injected into bus (MVAr; negative for inductive load).
    pub q_mvar: f64,
    /// Optional human tag (e.g. `"load"`, `"pv"`, `"wind"`, `"storage_pq"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kind: Option<String>,
}

/// First-class 1-port VSC inverter element (GFM droop / GFL PQ / Volt-VAR / PccVoltage + hardware limits).
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct VscFileRecord {
    pub id: u64,
    pub bus: i64,
    pub converter: VscConverter,
    pub control: VscControl,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub valve_limits: Option<VscValveLimits>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dc_envelope: Option<VscDcEnvelope>,
}

/// First-class 1-port BESS Storage element with dynamic SoC bounds & apparent-power envelope.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct StorageFileRecord {
    pub id: u64,
    pub bus: i64,
    pub storage: Storage,
}

/// Self-contained 1-port GSU generator plant (condensed into Channel A under `DualKron`).
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct GsuPlantFileRecord {
    pub id: u64,
    pub poi_bus: i64,
    pub plant: GsuPlant,
}

/// Self-contained 1-to-m POI-RVC star plant (wind / solar farm behind step-up transformers).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StarPlantFileRecord {
    pub id: u64,
    pub poi_bus: i64,
    pub plant: StarPlant,
}
