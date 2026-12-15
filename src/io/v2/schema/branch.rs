//! Native RustPower v2 Branch, 3-Winding Transformer, and Shunt schemas.

use serde::{Deserialize, Serialize};

use crate::basic::ecs::elements::{PiBranch, Trafo3W};

fn default_true() -> bool {
    true
}

/// First-class 2-port per-unit AC branch (unifies lines, 2W tap/shift trafos, and impedances).
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct PiBranchFileRecord {
    pub id: u64,
    pub from_bus: i64,
    pub to_bus: i64,
    #[serde(default = "default_true")]
    pub in_service: bool,
    pub branch: PiBranch,
}

/// First-class 3-winding transformer (star-point eliminated locally, zero ghost buses).
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Trafo3WFileRecord {
    pub id: u64,
    pub bus1: i64,
    pub bus2: i64,
    pub bus3: i64,
    #[serde(default = "default_true")]
    pub in_service: bool,
    pub trafo: Trafo3W,
}

/// Constant-admittance nodal shunt in system per-unit (`g_pu + j b_pu`, positive `b_pu` capacitive).
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct ShuntFileRecord {
    pub id: u64,
    pub bus: i64,
    #[serde(default = "default_true")]
    pub in_service: bool,
    pub p_mw_at_1pu: f64,
    pub q_mvar_at_1pu: f64,
}
