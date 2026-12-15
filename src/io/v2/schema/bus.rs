//! Native RustPower v2 Bus schema (pure POD, `BusID`-addressed, zero solver internals).

use serde::{Deserialize, Serialize};

fn default_one() -> f64 {
    1.0
}

fn default_true() -> bool {
    true
}

/// One physical electrical bus in RustPower's native v2 `Case` format.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BusFileRecord {
    pub id: i64,
    pub vn_kv: f64,
    #[serde(default = "default_true")]
    pub in_service: bool,
    /// `false` -> `StaticNode` table; `true` -> `DynamicNode` table.
    #[serde(default)]
    pub dynamic: bool,
    /// Optional rigid angle pin (rad). Omit for 0-Slack / physical droop-reference buses.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pin_va_rad: Option<f64>,
    /// Optional local voltage-magnitude pin (p.u.).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pin_vm_pu: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub q_min_pu: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub q_max_pu: Option<f64>,
    #[serde(default)]
    pub enforce_q_limits: bool,
    #[serde(default = "default_one")]
    pub v_init_vm_pu: f64,
    #[serde(default)]
    pub v_init_va_rad: f64,
    /// Optional human/engineering zone or feeder tag (ignored by solver kernel).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub zone: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub feeder_id: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub x_geo: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub y_geo: Option<f64>,
}
