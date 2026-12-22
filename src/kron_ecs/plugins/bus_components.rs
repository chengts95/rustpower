//! Pure ECS Bus & Augmented-Node Components (`bus_components`).
//!
//! Strict two-tier ontology (zero cross-bus tags on Bus Entities, zero OOP):
//! - **Tier 1 (Bus Entity)**: `1 Host Bus = 1 Entity`, purely local `Copy` components
//!   ([`PinVa`], [`LocalActiveSlack`], [`PinVm`], [`LocalReactiveCtrl`], [`HardFixedP`], [`HardFixedQ`]).
//! - **Tier 2 (External Augmented-Node Entity)**: `1 Cross-Bus Constraint = 1 External Entity`
//!   ([`DistributedSlack`], [`CoordinatedRvc`], [`CoordValue`]).

use bevy_ecs::prelude::*;
use serde::{Deserialize, Serialize};

use super::super::contract::{BorderHandle, PermIdx};

// ============================================================================
// Tier 1: Purely Local `Copy` Bus Components (1 Host Bus = 1 Entity, ZERO group)
// ============================================================================

/// Alias for [`PermIdx`]: permuted host bus index (`0..n_host`, or `usize::MAX` if condensed).
pub type HostBusIndex = PermIdx;

/// Original/merged bus index on every bus entity in `KronHost`'s `World`.
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct HostOrigBus(pub usize);

/// Connected synchronous island ID on every bus entity in `KronHost`'s `World`.
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct HostIslandId(pub usize);

/// `O(1)` lookup table mapping host permuted / original bus indices to their ECS `Entity`.
#[derive(Resource, Clone, Debug)]
pub struct HostBusEntities {
    pub perm_to_entity: Vec<Entity>,
    pub orig_to_entity: Vec<Option<Entity>>,
    pub island_of_perm: Vec<usize>,
    pub n_islands: usize,
}

impl HostBusEntities {
    #[inline]
    pub fn by_perm(&self, perm: usize) -> Entity {
        self.perm_to_entity[perm]
    }

    #[inline]
    pub fn by_orig(&self, orig: usize) -> Option<Entity> {
        self.orig_to_entity.get(orig).copied().flatten()
    }
}

/// Local phase-angle pin `theta[bus] = target_va_rad` on a host bus entity.
#[derive(Component, Clone, Copy, Debug, Serialize, Deserialize)]
pub struct PinVa {
    pub target_va_rad: f64,
}

/// Local active-power actuator on a host bus (self-contained, no `group`).
#[derive(Component, Clone, Copy, Debug, Serialize, Deserialize)]
pub struct LocalActiveSlack {
    /// Incremental base active power offset (p.u.) added on top of `HostGrid.s_base_pu[perm].re`.
    pub base_pu: f64,
    pub min_pu: f64,
    pub max_pu: f64,
    pub enforce_limits: bool,
}

impl LocalActiveSlack {
    pub fn unlimited() -> Self {
        Self {
            base_pu: 0.0,
            min_pu: f64::NEG_INFINITY,
            max_pu: f64::INFINITY,
            enforce_limits: false,
        }
    }

    pub fn bounded(base_pu: f64, min_pu: f64, max_pu: f64) -> Self {
        Self {
            base_pu,
            min_pu,
            max_pu,
            enforce_limits: true,
        }
    }
}

/// Solved local active-power reaction multiplier `rho_i` (p.u.) on a [`LocalActiveSlack`] bus.
#[derive(Component, Clone, Copy, Debug, Default)]
pub struct LocalPReaction {
    pub value: f64,
    pub(crate) branch: crate::qlim::kernels::BoxBranch,
    pub(crate) border_handle: Option<BorderHandle>,
    pub(crate) custom_slot: Option<usize>,
}

/// Local voltage-magnitude pin `|V[bus]| = target_vm_pu` on a host bus entity.
#[derive(Component, Clone, Copy, Debug, Serialize, Deserialize)]
pub struct PinVm {
    pub target_vm_pu: f64,
}

/// Local reactive-power actuator on a host bus (self-contained, no `group`).
#[derive(Component, Clone, Copy, Debug, Serialize, Deserialize)]
pub struct LocalReactiveCtrl {
    pub base_pu: f64,
    pub min_pu: f64,
    pub max_pu: f64,
    pub enforce_limits: bool,
}

impl LocalReactiveCtrl {
    pub fn unlimited() -> Self {
        Self {
            base_pu: 0.0,
            min_pu: f64::NEG_INFINITY,
            max_pu: f64::INFINITY,
            enforce_limits: false,
        }
    }

    pub fn bounded(base_pu: f64, min_pu: f64, max_pu: f64) -> Self {
        Self {
            base_pu,
            min_pu,
            max_pu,
            enforce_limits: true,
        }
    }
}

/// Solved local reactive-power reaction multiplier `q_i` (p.u.) on a [`LocalReactiveCtrl`] bus.
#[derive(Component, Clone, Copy, Debug, Default)]
pub struct LocalQReaction {
    pub value: f64,
    pub(crate) branch: crate::qlim::kernels::BoxBranch,
    pub(crate) border_handle: Option<BorderHandle>,
    pub(crate) custom_slot: Option<usize>,
}

/// Marker forbidding any active-power actuator (local or external augmented node) on this bus.
#[derive(Component, Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct HardFixedP;

/// Marker forbidding any reactive-power actuator (local or external augmented node) on this bus.
#[derive(Component, Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct HardFixedQ;

// ============================================================================
// Tier 2: External Augmented-Node Entities (1 Cross-Bus Constraint = 1 Row/Col)
// ============================================================================

/// One bus port connected to an external augmented-node constraint ([`DistributedSlack`] or [`CoordinatedRvc`]).
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct CoordMember {
    #[serde(skip)]
    pub perm: usize,
    pub orig: usize,
    pub weight: f64,
    pub base_pu: f64,
    pub min_pu: f64,
    pub max_pu: f64,
}

/// External augmented-node entity for multi-unit distributed active-power sharing (`rho_P`).
#[derive(Component, Clone, Debug, Serialize, Deserialize)]
pub struct DistributedSlack {
    #[serde(skip)]
    pub sensor_perm: usize,
    pub sensor_orig: usize,
    pub target_va_rad: f64,
    pub enforce_limits: bool,
    pub members: Vec<CoordMember>,
}

/// External augmented-node entity for multi-unit coordinated reactive voltage control (`rho_Q`).
#[derive(Component, Clone, Debug, Serialize, Deserialize)]
pub struct CoordinatedRvc {
    #[serde(skip)]
    pub sensor_perm: usize,
    pub sensor_orig: usize,
    pub target_vm_pu: f64,
    pub enforce_limits: bool,
    pub members: Vec<CoordMember>,
}

/// Solved scalar coordination variable (`rho_P` or `rho_Q`) on an external augmented-node entity.
#[derive(Component, Clone, Copy, Debug, Default)]
pub struct CoordValue {
    /// Last free coordination value determines all member clamp branches.
    pub(crate) branch_rho: Option<f64>,
    pub value: f64,
    pub(crate) branch: crate::qlim::kernels::BoxBranch,
    pub(crate) border_handle: Option<BorderHandle>,
    pub(crate) custom_slot: Option<usize>,
}

impl CoordValue {
    pub(crate) fn member(
        &self,
        m: &CoordMember,
        rho: f64,
        enforce: bool,
        frozen: bool,
    ) -> (f64, bool) {
        let raw = m.base_pu + m.weight * rho;
        let reference = if frozen {
            self.branch_rho
        } else {
            enforce.then_some(rho)
        };
        if let Some(r) = reference {
            let probe = m.base_pu + m.weight * r;
            if probe > m.max_pu {
                return (m.max_pu, true);
            }
            if probe < m.min_pu {
                return (m.min_pu, true);
            }
        }
        (raw, false)
    }
}
