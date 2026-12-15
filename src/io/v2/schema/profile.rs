//! Native RustPower v2 Columnar QSTS Time-Series Profile schema.

use serde::{Deserialize, Serialize};

/// Per-bus net injection time series (absolute MW / MVAr injected into bus at each step `t`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BusInjectionSeries {
    pub bus: i64,
    /// Net scheduled active power injected into `bus` at each step `0..n_steps` (MW; negative = load).
    pub p_mw: Vec<f64>,
    /// Net scheduled reactive power injected into `bus` at each step `0..n_steps` (MVAr).
    pub q_mvar: Vec<f64>,
}

/// Self-contained QSTS profile table decoupled from grid topology (`Case`).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct V2TimeSeriesProfile {
    pub name: String,
    pub sbase_mva: f64,
    pub dt_hours: f64,
    pub n_steps: usize,
    #[serde(default)]
    pub timestamps: Vec<String>,
    #[serde(default)]
    pub bus_series: Vec<BusInjectionSeries>,
}
