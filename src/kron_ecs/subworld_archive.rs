//! Disk Archive & Roundtrip Persistence for the Constraint SubWorld (`subworld_archive`).
//!
//! Uses `bevy_archive` (`SnapshotRegistry` + `Archive` trait) to persist **only** the pure
//! physical & constraint ECS state (`ConstraintTopology`, Bus Entities, External Augmented-Node
//! Entities, and 1-port VSC / Storage elements) across:
//! - [`AuroraWorldManifest`] (TOML / JSON manifest with embedded columnar blobs),
//! - [`MsgPackArchive`] (compact MessagePack binary), and
//! - [`WorldArrowSnapshot`] (Apache Arrow / Parquet `.zip`, under feature `arrow`).
//!
//! Runtime solver caches (`HostGrid`, `HostState`, `MatrixWorkspace`, `NativeGlobalWorkspace`,
//! `PermIdx`, `PowerPort`, `PortStamp`, `BorderTable`, `LocalPReaction`, `LocalQReaction`,
//! `CoordValue`, `VscState`, `DynamicAugmentedBus`, `TerminalUnitSpec`, `MeshedPvSpec`) are
//! **never serialized** — they are deterministically reconstructed from persistent components
//! and `ConstraintTopology` on load, using `apply_with_remap` for Bevy 0.19 entity-ID safety.

use std::collections::HashMap;
use std::path::Path;

use bevy_archive::binary_archive::MsgPackArchive;
#[cfg(feature = "arrow")]
use bevy_archive::binary_archive::WorldArrowSnapshot;
use bevy_archive::prelude::*;
use bevy_archive::traits::Archive;
use bevy_ecs::prelude::*;
use serde::{Deserialize, Serialize};

use crate::basic::solver::Solve;

use super::{constraint_world::*, contract::*, host::*, plugins::*};

// ============================================================================
// Wire DTOs (100% Arrow / Parquet / TOML / JSON / MsgPack lossless roundtrip)
// ============================================================================

#[inline]
pub(crate) fn encode_min_limit(v: f64) -> Option<f64> {
    v.is_finite().then_some(v)
}

#[inline]
pub(crate) fn decode_min_limit(v: Option<f64>) -> f64 {
    v.unwrap_or(f64::NEG_INFINITY)
}

#[inline]
pub(crate) fn encode_max_limit(v: f64) -> Option<f64> {
    v.is_finite().then_some(v)
}

#[inline]
pub(crate) fn decode_max_limit(v: Option<f64>) -> f64 {
    v.unwrap_or(f64::INFINITY)
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub(crate) struct LocalActiveSlackWire {
    base_pu: f64,
    min_pu: Option<f64>,
    max_pu: Option<f64>,
    enforce_limits: bool,
}

impl From<&LocalActiveSlack> for LocalActiveSlackWire {
    fn from(v: &LocalActiveSlack) -> Self {
        Self {
            base_pu: v.base_pu,
            min_pu: encode_min_limit(v.min_pu),
            max_pu: encode_max_limit(v.max_pu),
            enforce_limits: v.enforce_limits,
        }
    }
}

impl From<LocalActiveSlackWire> for LocalActiveSlack {
    fn from(w: LocalActiveSlackWire) -> Self {
        Self {
            base_pu: w.base_pu,
            min_pu: decode_min_limit(w.min_pu),
            max_pu: decode_max_limit(w.max_pu),
            enforce_limits: w.enforce_limits,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub(crate) struct LocalReactiveCtrlWire {
    base_pu: f64,
    min_pu: Option<f64>,
    max_pu: Option<f64>,
    enforce_limits: bool,
}

impl From<&LocalReactiveCtrl> for LocalReactiveCtrlWire {
    fn from(v: &LocalReactiveCtrl) -> Self {
        Self {
            base_pu: v.base_pu,
            min_pu: encode_min_limit(v.min_pu),
            max_pu: encode_max_limit(v.max_pu),
            enforce_limits: v.enforce_limits,
        }
    }
}

impl From<LocalReactiveCtrlWire> for LocalReactiveCtrl {
    fn from(w: LocalReactiveCtrlWire) -> Self {
        Self {
            base_pu: w.base_pu,
            min_pu: decode_min_limit(w.min_pu),
            max_pu: decode_max_limit(w.max_pu),
            enforce_limits: w.enforce_limits,
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct CoordMembersWire {
    orig: Vec<u64>,
    weight: Vec<f64>,
    base_pu: Vec<f64>,
    min_pu: Vec<Option<f64>>,
    max_pu: Vec<Option<f64>>,
}

impl CoordMembersWire {
    fn from_slice(members: &[CoordMember]) -> Self {
        let n = members.len();
        let mut out = Self {
            orig: Vec::with_capacity(n),
            weight: Vec::with_capacity(n),
            base_pu: Vec::with_capacity(n),
            min_pu: Vec::with_capacity(n),
            max_pu: Vec::with_capacity(n),
        };
        for m in members {
            out.orig.push(m.orig as u64);
            out.weight.push(m.weight);
            out.base_pu.push(m.base_pu);
            out.min_pu.push(encode_min_limit(m.min_pu));
            out.max_pu.push(encode_max_limit(m.max_pu));
        }
        out
    }

    fn into_members(self) -> Vec<CoordMember> {
        let n = self.orig.len();
        (0..n)
            .map(|i| CoordMember {
                perm: 0,
                orig: self.orig[i] as usize,
                weight: self.weight[i],
                base_pu: self.base_pu[i],
                min_pu: decode_min_limit(self.min_pu[i]),
                max_pu: decode_max_limit(self.max_pu[i]),
            })
            .collect()
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct DistributedSlackWire {
    sensor_orig: u64,
    target_va_rad: f64,
    enforce_limits: bool,
    members: CoordMembersWire,
}

impl From<&DistributedSlack> for DistributedSlackWire {
    fn from(v: &DistributedSlack) -> Self {
        Self {
            sensor_orig: v.sensor_orig as u64,
            target_va_rad: v.target_va_rad,
            enforce_limits: v.enforce_limits,
            members: CoordMembersWire::from_slice(&v.members),
        }
    }
}

impl From<DistributedSlackWire> for DistributedSlack {
    fn from(w: DistributedSlackWire) -> Self {
        Self {
            sensor_perm: 0,
            sensor_orig: w.sensor_orig as usize,
            target_va_rad: w.target_va_rad,
            enforce_limits: w.enforce_limits,
            members: w.members.into_members(),
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct CoordinatedRvcWire {
    sensor_orig: u64,
    target_vm_pu: f64,
    enforce_limits: bool,
    members: CoordMembersWire,
}

impl From<&CoordinatedRvc> for CoordinatedRvcWire {
    fn from(v: &CoordinatedRvc) -> Self {
        Self {
            sensor_orig: v.sensor_orig as u64,
            target_vm_pu: v.target_vm_pu,
            enforce_limits: v.enforce_limits,
            members: CoordMembersWire::from_slice(&v.members),
        }
    }
}

impl From<CoordinatedRvcWire> for CoordinatedRvc {
    fn from(w: CoordinatedRvcWire) -> Self {
        Self {
            sensor_perm: 0,
            sensor_orig: w.sensor_orig as usize,
            target_vm_pu: w.target_vm_pu,
            enforce_limits: w.enforce_limits,
            members: w.members.into_members(),
        }
    }
}

/// Flat primitive columnar wire DTO for [`VscControl`] (avoids tagged unions in Arrow/Parquet).
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub(crate) struct VscControlWire {
    active_kind: u8,
    p_or_pref: f64,
    k_droop_rad_per_pu: f64,
    delta_ref_rad: f64,
    reactive_kind: u8,
    q_or_v_or_e: f64,
    k_q_droop: f64,
    droop_v_low: f64,
    droop_v_db_low: f64,
    droop_v_db_high: f64,
    droop_v_high: f64,
    droop_y_low: f64,
    droop_y_deadband: f64,
    droop_y_high: f64,
}

impl From<&VscControl> for VscControlWire {
    fn from(v: &VscControl) -> Self {
        let mut w = Self::default();
        match v.active {
            VscActiveControl::AcPower { p_inj_pu } => {
                w.active_kind = 0;
                w.p_or_pref = p_inj_pu;
            }
            VscActiveControl::DcPower { p_dc_in_pu } => {
                w.active_kind = 1;
                w.p_or_pref = p_dc_in_pu;
            }
            VscActiveControl::GfmAngle {
                p_ref_pu,
                k_droop_rad_per_pu,
                delta_ref_rad,
            } => {
                w.active_kind = 2;
                w.p_or_pref = p_ref_pu;
                w.k_droop_rad_per_pu = k_droop_rad_per_pu;
                w.delta_ref_rad = delta_ref_rad;
            }
            VscActiveControl::FrequencyDroop { p_ref_pu, weight } => {
                w.active_kind = 3;
                w.p_or_pref = p_ref_pu;
                w.k_droop_rad_per_pu = weight;
            }
        }
        match v.reactive {
            VscReactiveControl::ReactivePower { q_inj_pu } => {
                w.reactive_kind = 0;
                w.q_or_v_or_e = q_inj_pu;
            }
            VscReactiveControl::VoltVar { droop, q0_inj_pu } => {
                w.reactive_kind = 1;
                w.q_or_v_or_e = q0_inj_pu;
                w.droop_v_low = droop.v_low;
                w.droop_v_db_low = droop.v_db_low;
                w.droop_v_db_high = droop.v_db_high;
                w.droop_v_high = droop.v_high;
                w.droop_y_low = droop.y_low;
                w.droop_y_deadband = droop.y_deadband;
                w.droop_y_high = droop.y_high;
            }
            VscReactiveControl::InternalEmf {
                e_set_pu,
                k_q_droop,
            } => {
                w.reactive_kind = 2;
                w.q_or_v_or_e = e_set_pu;
                w.k_q_droop = k_q_droop;
            }
            VscReactiveControl::PccVoltage { v_set_pu } => {
                w.reactive_kind = 3;
                w.q_or_v_or_e = v_set_pu;
            }
        }
        w
    }
}

impl From<VscControlWire> for VscControl {
    fn from(w: VscControlWire) -> Self {
        let active = match w.active_kind {
            1 => VscActiveControl::DcPower {
                p_dc_in_pu: w.p_or_pref,
            },
            2 => VscActiveControl::GfmAngle {
                p_ref_pu: w.p_or_pref,
                k_droop_rad_per_pu: w.k_droop_rad_per_pu,
                delta_ref_rad: w.delta_ref_rad,
            },
            3 => VscActiveControl::FrequencyDroop {
                p_ref_pu: w.p_or_pref,
                weight: w.k_droop_rad_per_pu,
            },
            _ => VscActiveControl::AcPower {
                p_inj_pu: w.p_or_pref,
            },
        };
        let reactive = match w.reactive_kind {
            1 => VscReactiveControl::VoltVar {
                droop: PiecewiseDroop {
                    v_low: w.droop_v_low,
                    v_db_low: w.droop_v_db_low,
                    v_db_high: w.droop_v_db_high,
                    v_high: w.droop_v_high,
                    y_low: w.droop_y_low,
                    y_deadband: w.droop_y_deadband,
                    y_high: w.droop_y_high,
                },
                q0_inj_pu: w.q_or_v_or_e,
            },
            2 => VscReactiveControl::InternalEmf {
                e_set_pu: w.q_or_v_or_e,
                k_q_droop: w.k_q_droop,
            },
            3 => VscReactiveControl::PccVoltage {
                v_set_pu: w.q_or_v_or_e,
            },
            _ => VscReactiveControl::ReactivePower {
                q_inj_pu: w.q_or_v_or_e,
            },
        };
        Self { active, reactive }
    }
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub(crate) struct VscValveLimitsWire {
    i_max_pu: Option<f64>,
    e_max_pu: Option<f64>,
    priority: u8,
}

impl From<&VscValveLimits> for VscValveLimitsWire {
    fn from(v: &VscValveLimits) -> Self {
        Self {
            i_max_pu: encode_max_limit(v.i_max_pu),
            e_max_pu: encode_max_limit(v.e_max_pu),
            priority: match v.priority {
                VscPriority::AnglePreserving => 0,
                VscPriority::ActiveFirst => 1,
                VscPriority::ReactiveFirst => 2,
            },
        }
    }
}

impl From<VscValveLimitsWire> for VscValveLimits {
    fn from(w: VscValveLimitsWire) -> Self {
        Self {
            i_max_pu: decode_max_limit(w.i_max_pu),
            e_max_pu: decode_max_limit(w.e_max_pu),
            priority: match w.priority {
                1 => VscPriority::ActiveFirst,
                2 => VscPriority::ReactiveFirst,
                _ => VscPriority::AnglePreserving,
            },
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub(crate) struct VscDcEnvelopeWire {
    p_dc_min_pu: Option<f64>,
    p_dc_max_pu: Option<f64>,
}

impl From<&VscDcEnvelope> for VscDcEnvelopeWire {
    fn from(v: &VscDcEnvelope) -> Self {
        Self {
            p_dc_min_pu: encode_min_limit(v.p_dc_min_pu),
            p_dc_max_pu: encode_max_limit(v.p_dc_max_pu),
        }
    }
}

impl From<VscDcEnvelopeWire> for VscDcEnvelope {
    fn from(w: VscDcEnvelopeWire) -> Self {
        Self {
            p_dc_min_pu: decode_min_limit(w.p_dc_min_pu),
            p_dc_max_pu: decode_max_limit(w.p_dc_max_pu),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub(crate) struct StorageWire {
    sbase_mva: f64,
    in_service: bool,
    p_set_pu: f64,
    q_set_pu: f64,
    s_max_pu: Option<f64>,
    p_min_pu: Option<f64>,
    p_max_pu: Option<f64>,
    q_min_pu: Option<f64>,
    q_max_pu: Option<f64>,
    max_e_mwh: f64,
    init_soc: f64,
    soc_min: f64,
    soc_max: f64,
    eta_charge: f64,
    eta_discharge: f64,
    dt_hours: f64,
    priority: u8,
    has_volt_watt: bool,
    vw_v_low: f64,
    vw_v_db_low: f64,
    vw_v_db_high: f64,
    vw_v_high: f64,
    vw_y_low: f64,
    vw_y_deadband: f64,
    vw_y_high: f64,
    has_volt_var: bool,
    vv_v_low: f64,
    vv_v_db_low: f64,
    vv_v_db_high: f64,
    vv_v_high: f64,
    vv_y_low: f64,
    vv_y_deadband: f64,
    vv_y_high: f64,
}

impl From<&Storage> for StorageWire {
    fn from(s: &Storage) -> Self {
        let mut w = Self {
            sbase_mva: s.sbase_mva,
            in_service: s.in_service,
            p_set_pu: s.p_set_pu,
            q_set_pu: s.q_set_pu,
            s_max_pu: encode_max_limit(s.s_max_pu),
            p_min_pu: encode_min_limit(s.p_min_pu),
            p_max_pu: encode_max_limit(s.p_max_pu),
            q_min_pu: encode_min_limit(s.q_min_pu),
            q_max_pu: encode_max_limit(s.q_max_pu),
            max_e_mwh: s.max_e_mwh,
            init_soc: s.init_soc,
            soc_min: s.soc_min,
            soc_max: s.soc_max,
            eta_charge: s.eta_charge,
            eta_discharge: s.eta_discharge,
            dt_hours: s.dt_hours,
            priority: match s.priority {
                InverterPriority::ActiveFirst => 0,
                InverterPriority::ReactiveFirst => 1,
            },
            ..Default::default()
        };
        if let Some(d) = s.volt_watt {
            w.has_volt_watt = true;
            w.vw_v_low = d.v_low;
            w.vw_v_db_low = d.v_db_low;
            w.vw_v_db_high = d.v_db_high;
            w.vw_v_high = d.v_high;
            w.vw_y_low = d.y_low;
            w.vw_y_deadband = d.y_deadband;
            w.vw_y_high = d.y_high;
        }
        if let Some(d) = s.volt_var {
            w.has_volt_var = true;
            w.vv_v_low = d.v_low;
            w.vv_v_db_low = d.v_db_low;
            w.vv_v_db_high = d.v_db_high;
            w.vv_v_high = d.v_high;
            w.vv_y_low = d.y_low;
            w.vv_y_deadband = d.y_deadband;
            w.vv_y_high = d.y_high;
        }
        w
    }
}

impl From<StorageWire> for Storage {
    fn from(w: StorageWire) -> Self {
        Self {
            sbase_mva: w.sbase_mva,
            in_service: w.in_service,
            p_set_pu: w.p_set_pu,
            q_set_pu: w.q_set_pu,
            s_max_pu: decode_max_limit(w.s_max_pu),
            p_min_pu: decode_min_limit(w.p_min_pu),
            p_max_pu: decode_max_limit(w.p_max_pu),
            q_min_pu: decode_min_limit(w.q_min_pu),
            q_max_pu: decode_max_limit(w.q_max_pu),
            max_e_mwh: w.max_e_mwh,
            init_soc: w.init_soc,
            soc_min: w.soc_min,
            soc_max: w.soc_max,
            eta_charge: w.eta_charge,
            eta_discharge: w.eta_discharge,
            dt_hours: w.dt_hours,
            priority: match w.priority {
                1 => InverterPriority::ReactiveFirst,
                _ => InverterPriority::ActiveFirst,
            },
            volt_watt: w.has_volt_watt.then_some(PiecewiseDroop {
                v_low: w.vw_v_low,
                v_db_low: w.vw_v_db_low,
                v_db_high: w.vw_v_db_high,
                v_high: w.vw_v_high,
                y_low: w.vw_y_low,
                y_deadband: w.vw_y_deadband,
                y_high: w.vw_y_high,
            }),
            volt_var: w.has_volt_var.then_some(PiecewiseDroop {
                v_low: w.vv_v_low,
                v_db_low: w.vv_v_db_low,
                v_db_high: w.vv_v_db_high,
                v_high: w.vv_v_high,
                y_low: w.vv_y_low,
                y_deadband: w.vv_y_deadband,
                y_high: w.vv_y_high,
            }),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
struct StorageStateWire {
    soc: f64,
    p_abs_pu: f64,
    q_abs_pu: f64,
    dp_dvm: f64,
    dq_dvm: f64,
    limit_status: u8,
}

impl From<&StorageState> for StorageStateWire {
    fn from(s: &StorageState) -> Self {
        Self {
            soc: s.soc,
            p_abs_pu: s.p_abs_pu,
            q_abs_pu: s.q_abs_pu,
            dp_dvm: s.dp_dvm,
            dq_dvm: s.dq_dvm,
            limit_status: match s.limit_status {
                StorageLimitStatus::Interior => 0,
                StorageLimitStatus::OutOfService => 1,
                StorageLimitStatus::ActiveBoxLimited => 2,
                StorageLimitStatus::ActiveSocLimited => 3,
                StorageLimitStatus::ReactiveBoxLimited => 4,
                StorageLimitStatus::ApparentPowerCircle => 5,
            },
        }
    }
}

impl From<StorageStateWire> for StorageState {
    fn from(w: StorageStateWire) -> Self {
        Self {
            soc: w.soc,
            p_abs_pu: w.p_abs_pu,
            q_abs_pu: w.q_abs_pu,
            dp_dvm: w.dp_dvm,
            dq_dvm: w.dq_dvm,
            limit_status: match w.limit_status {
                1 => StorageLimitStatus::OutOfService,
                2 => StorageLimitStatus::ActiveBoxLimited,
                3 => StorageLimitStatus::ActiveSocLimited,
                4 => StorageLimitStatus::ReactiveBoxLimited,
                5 => StorageLimitStatus::ApparentPowerCircle,
                _ => StorageLimitStatus::Interior,
            },
        }
    }
}

// ============================================================================
// SnapshotRegistry Builder & Generic Save / Load API
// ============================================================================

/// Build the canonical `bevy_archive::SnapshotRegistry` for a Constraint SubWorld.
///
/// Registers strictly persistent physical/constraint components and [`ConstraintTopology`],
/// omitting all transient runtime solver caches (`HostGrid`, `HostState`, `MatrixWorkspace`, etc.).
pub fn build_subworld_snapshot_registry() -> SnapshotRegistry {
    let mut reg = SnapshotRegistry::default();

    // Persistent network topology resource (`Y_bus_orig`, `n_bus`, `sbase`, `condense_leaf_generators`)
    reg.resource_register::<ConstraintTopology>();

    // Tier 1: Bus entities & purely local constraint components
    reg.register::<HostOrigBus>();
    reg.register::<BusNodalBase>();
    reg.register::<StaticNode>();
    reg.register::<DynamicNode>();
    reg.register::<PinVa>();
    reg.register_with::<LocalActiveSlack, LocalActiveSlackWire>();
    reg.register::<PinVm>();
    reg.register_with::<LocalReactiveCtrl, LocalReactiveCtrlWire>();
    reg.register::<HardFixedP>();
    reg.register::<HardFixedQ>();

    // Tier 2: External Augmented-Node entities (`1 entity = 1 row + 1 col`)
    reg.register_with::<DistributedSlack, DistributedSlackWire>();
    reg.register_with::<CoordinatedRvc, CoordinatedRvcWire>();

    // 1-port device elements (`VscPlugin`, `StoragePlugin`)
    reg.register::<VscConverter>();
    reg.register_with::<VscControl, VscControlWire>();
    reg.register_with::<VscValveLimits, VscValveLimitsWire>();
    reg.register_with::<VscDcEnvelope, VscDcEnvelopeWire>();
    reg.register_with::<Storage, StorageWire>();
    reg.register_with::<StorageState, StorageStateWire>();

    reg
}

impl<S: Solve + Default + Send + Sync + 'static> KronHost<S> {
    /// Save this Constraint SubWorld to any `bevy_archive::Archive` backend (`AuroraWorldManifest`,
    /// `MsgPackArchive`, or `WorldArrowSnapshot`).
    pub fn to_subworld_archive<A: Archive>(&self) -> Result<A, String> {
        if !self.world().contains_resource::<ConstraintTopology>() {
            return Err("KronHost does not contain a ConstraintTopology SubWorld".into());
        }
        let reg = build_subworld_snapshot_registry();
        A::create(self.world(), &reg).map_err(|e| format!("subworld archive create failed: {e}"))
    }

    /// Save this Constraint SubWorld to disk as an [`AuroraWorldManifest`] (`.toml` or `.json`).
    pub fn save_subworld_manifest(&self, path: impl AsRef<Path>) -> Result<(), String> {
        let mut archive: AuroraWorldManifest = self.to_subworld_archive()?;
        archive.metadata = Some(super::v2_archive::v2_aurora_metadata("subworld"));
        archive
            .save_to(path)
            .map_err(|e| format!("save_subworld_manifest failed: {e}"))
    }

    /// Save this Constraint SubWorld to disk as a compact binary [`MsgPackArchive`].
    pub fn save_subworld_msgpack(&self, path: impl AsRef<Path>) -> Result<(), String> {
        let archive: MsgPackArchive = self.to_subworld_archive()?;
        archive
            .save_to(path)
            .map_err(|e| format!("save_subworld_msgpack failed: {e}"))
    }

    /// Save this Constraint SubWorld to disk as an Apache Arrow / Parquet `.zip` ([`WorldArrowSnapshot`]).
    #[cfg(feature = "arrow")]
    pub fn save_subworld_arrow_zip(&self, path: impl AsRef<Path>) -> Result<(), String> {
        let archive: WorldArrowSnapshot = self.to_subworld_archive()?;
        archive
            .save_to(path)
            .map_err(|e| format!("save_subworld_arrow_zip failed: {e}"))
    }
}

impl<S: Solve + Default + Send + Sync + 'static> KronHostBuilder<S> {
    /// Restore a [`KronHostBuilder`] from any `bevy_archive::Archive` backend, deterministically
    /// rebuilding topology caches (`island_of_bus`, `leaf_coupling_orig`), `HostBusEntities`,
    /// runtime companion components, and seeding `ConstraintCommand::RebuildStructure`.
    ///
    /// Auto-installs [`ConstraintWorldPlugin`], plus [`VscPlugin`] / [`StoragePlugin`] when
    /// restored entities contain `VscConverter` / `Storage`. Chain `.add_plugin(GlobalAugmentedMatrixPlugin)`
    /// on the returned builder to solve via the Native 5-Segment Global backend, or call `.build()`
    /// directly for On-Demand Wavefront Schur.
    pub fn from_subworld_archive<A: Archive>(archive: &A) -> Result<Self, String> {
        let reg = build_subworld_snapshot_registry();

        // 1. Load resources into a scratch world first to read `n_bus` and `sbase`.
        let mut res_world = World::new();
        archive
            .load_resources(&mut res_world, &reg)
            .map_err(|e| format!("subworld archive load_resources failed: {e}"))?;
        let mut topo = res_world
            .remove_resource::<ConstraintTopology>()
            .ok_or("subworld archive is missing ConstraintTopology resource")?;
        if topo.n_bus == 0 {
            return Err("subworld archive has empty network (n_bus == 0)".into());
        }

        let (island_of_bus, n_islands) = compute_orig_islands(&topo.y_bus_orig);
        topo.island_of_bus = island_of_bus.clone();
        topo.n_islands = n_islands;
        topo.leaf_coupling_orig = detect_orig_degree1_leaves(&topo.y_bus_orig);
        topo.compile_generation = 0;

        let n_bus = topo.n_bus;
        let sbase = topo.sbase;
        let catalog = HostEntityCatalog {
            orig_bus_entities: vec![None; n_bus],
            host_bus_entities: Vec::new(),
        };
        let mut builder = Self::new(HostGrid::empty(n_bus, sbase), catalog);

        // 2. Apply archived entities using `apply_with_remap` so restored entity IDs never collide
        //    with Bevy 0.19 resource entities already living in `builder.world_mut()`.
        let old_ids = archive.get_entities();
        let mut mapper: HashMap<u32, Entity> = HashMap::with_capacity(old_ids.len());
        {
            let world = builder.world_mut();
            for &old in &old_ids {
                mapper.insert(old, world.spawn_empty().id());
            }
            archive
                .apply_with_remap(world, &reg, &IDRemapRegistry::default(), &mapper)
                .map_err(|e| format!("subworld archive apply_with_remap failed: {e}"))?;

            // Re-insert topology with recomputed island & degree-1 leaf tables.
            world.insert_resource(topo);
        }

        // 3. Deterministically reconstruct `HostBusEntities` and all transient runtime components.
        let (has_vsc, has_storage) = {
            let world = builder.world_mut();

            let mut orig_to_entity = vec![None; n_bus];
            let bus_rows: Vec<(Entity, usize, bool, bool)> = {
                let mut q = world.query::<(
                    Entity,
                    &HostOrigBus,
                    &BusNodalBase,
                    Option<&LocalActiveSlack>,
                    Option<&LocalReactiveCtrl>,
                )>();
                q.iter(world)
                    .map(|(ent, orig, _, lp, lq)| (ent, orig.0, lp.is_some(), lq.is_some()))
                    .collect()
            };
            for (ent, orig, has_lp, has_lq) in bus_rows {
                if orig >= n_bus {
                    return Err(format!(
                        "subworld archive bus entity orig={orig} out of bounds (n_bus={n_bus})"
                    ));
                }
                orig_to_entity[orig] = Some(ent);
                let mut em = world.entity_mut(ent);
                em.insert((PermIdx(orig), HostIslandId(island_of_bus[orig])));
                if has_lp {
                    em.insert(LocalPReaction::default());
                }
                if has_lq {
                    em.insert(LocalQReaction::default());
                }
            }
            let mut perm_to_entity = Vec::with_capacity(n_bus);
            for (orig, maybe_ent) in orig_to_entity.iter().enumerate() {
                let ent = maybe_ent.ok_or_else(|| {
                    format!("subworld archive is missing Bus entity for orig={orig}")
                })?;
                perm_to_entity.push(ent);
            }
            world.insert_resource(HostBusEntities {
                perm_to_entity,
                orig_to_entity,
                island_of_perm: island_of_bus,
                n_islands,
            });

            // External augmented-node entities (`DistributedSlack`, `CoordinatedRvc`) -> `CoordValue`
            let coord_ents: Vec<Entity> = {
                let mut q_ds = world.query_filtered::<Entity, With<DistributedSlack>>();
                let mut ents: Vec<Entity> = q_ds.iter(world).collect();
                let mut q_rvc = world.query_filtered::<Entity, With<CoordinatedRvc>>();
                ents.extend(q_rvc.iter(world));
                ents
            };
            for ent in coord_ents {
                world.entity_mut(ent).insert(CoordValue::default());
            }

            // 1-port VSC entities -> `PowerPort + PortStamp + VscState`
            let vsc_rows: Vec<(Entity, usize)> = {
                let mut q = world.query_filtered::<(Entity, &HostOrigBus), With<VscConverter>>();
                q.iter(world).map(|(e, o)| (e, o.0)).collect()
            };
            let has_vsc = !vsc_rows.is_empty();
            for (ent, orig) in vsc_rows {
                world.entity_mut(ent).insert((
                    PowerPort::new(orig),
                    PortStamp::default(),
                    VscState::default(),
                ));
            }

            // 1-port Storage entities -> `PowerPort + PortStamp` (+ default `StorageState` if absent)
            let storage_rows: Vec<(Entity, usize, bool)> = {
                let mut q = world
                    .query_filtered::<(Entity, &HostOrigBus, Option<&StorageState>), With<Storage>>(
                    );
                q.iter(world)
                    .map(|(e, o, st)| (e, o.0, st.is_some()))
                    .collect()
            };
            let has_storage = !storage_rows.is_empty();
            for (ent, orig, has_state) in storage_rows {
                let mut em = world.entity_mut(ent);
                em.insert((PowerPort::new(orig), PortStamp::default()));
                if !has_state {
                    em.insert(StorageState::with_soc(0.5));
                }
            }

            let mut pipe = ConstraintCommandPipe::default();
            pipe.push(ConstraintCommand::RebuildStructure);
            world.insert_resource(pipe);

            (has_vsc, has_storage)
        };

        builder = builder.add_plugin(ConstraintWorldPlugin::<S>::default());
        if has_vsc {
            builder = builder.add_plugin(VscPlugin::default());
        }
        if has_storage {
            builder = builder.add_plugin(StoragePlugin);
        }
        Ok(builder)
    }

    /// Restore a [`KronHostBuilder`] from an [`AuroraWorldManifest`] file (`.toml` or `.json`).
    pub fn from_subworld_manifest(path: impl AsRef<Path>) -> Result<Self, String> {
        let archive = AuroraWorldManifest::load_from(path)
            .map_err(|e| format!("from_subworld_manifest load failed: {e}"))?;
        Self::from_subworld_archive(&archive)
    }

    /// Restore a [`KronHostBuilder`] from a binary [`MsgPackArchive`] file.
    pub fn from_subworld_msgpack(path: impl AsRef<Path>) -> Result<Self, String> {
        let archive = MsgPackArchive::load_from(path)
            .map_err(|e| format!("from_subworld_msgpack load failed: {e}"))?;
        Self::from_subworld_archive(&archive)
    }

    /// Restore a [`KronHostBuilder`] from an Apache Arrow / Parquet `.zip` ([`WorldArrowSnapshot`]).
    #[cfg(feature = "arrow")]
    pub fn from_subworld_arrow_zip(path: impl AsRef<Path>) -> Result<Self, String> {
        let archive = WorldArrowSnapshot::load_from(path)
            .map_err(|e| format!("from_subworld_arrow_zip load failed: {e}"))?;
        Self::from_subworld_archive(&archive)
    }
}
