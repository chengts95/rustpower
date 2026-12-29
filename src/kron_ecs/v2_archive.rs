//! Strictly Separated 3-Tier RustPower v2 Archive (`v2_archive`).
//!
//! Provides three completely disjoint `bevy_archive::SnapshotRegistry` layers across
//! `AuroraWorldManifest` (`.toml` / `.json`), `MsgPackArchive` (`.msgpack`), and
//! `WorldArrowSnapshot` (`.zip`, under feature `arrow`):
//! 1. **Tier 1 — `Case` (`build_v2_case_registry`)**: Human-editable physical network,
//!    self-contained substructures (`GsuPlant`, `StarPlant`), constraints (`BusID`-addressed),
//!    and 1-port devices (`Vsc`, `Storage`). **ZERO `Y_bus`, ZERO `orig/perm`, ZERO `State`/`Result`.**
//! 2. **Tier 2 — `State` (`build_v2_state_registry`)**: Lightweight forkable Monte Carlo / QSTS /
//!    warm-start snapshots (`VBusState`, `CoordState`, `StorageSoc`, `VscInternalState`, scenario overrides).
//! 3. **Tier 3 — `Result` (`build_v2_result_registry`)**: Read-only columnar outputs (`BusConstraintResult`,
//!    `CoordResult`, `VscResult`, `StorageResult`, `SubstructurePortResult`, `SubstructureSummaryResult`,
//!    `LineResultData`, `TrafoResultData`, `SolveDiagnostics`).

use std::collections::HashMap;
use std::path::Path;

use bevy_archive::binary_archive::MsgPackArchive;
#[cfg(feature = "arrow")]
use bevy_archive::binary_archive::WorldArrowSnapshot;
use bevy_archive::prelude::*;
use bevy_archive::traits::Archive;
use bevy_ecs::prelude::*;
use num_complex::Complex64;
use serde::{Deserialize, Serialize};

use crate::basic::ecs::{elements::*, post_processing::*};

use super::{
    constraint_world::*, plugins::*, subdomain::*, subworld_archive::*, v2_lifter::*, v2_model::*,
};

// ============================================================================
// Arrow/JSON-Lossless Flat Wire DTOs (for ±f64::INFINITY & nested structs)
// ============================================================================

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
struct GsuPlantWire {
    in_service: bool,
    y_gg_re: f64,
    y_gg_im: f64,
    y_gs_re: f64,
    y_gs_im: f64,
    y_sg_re: f64,
    y_sg_im: f64,
    y_ss_re: f64,
    y_ss_im: f64,
    sn_mva: f64,
    p_spec_pu: f64,
    q_fixed_pu: f64,
    v_set_pu: f64,
    q_min_pu: Option<f64>,
    q_max_pu: Option<f64>,
    enforce_limits: bool,
}

impl From<&GsuPlant> for GsuPlantWire {
    fn from(v: &GsuPlant) -> Self {
        Self {
            in_service: v.in_service,
            y_gg_re: v.branch.y_gg.re,
            y_gg_im: v.branch.y_gg.im,
            y_gs_re: v.branch.y_gs.re,
            y_gs_im: v.branch.y_gs.im,
            y_sg_re: v.branch.y_sg.re,
            y_sg_im: v.branch.y_sg.im,
            y_ss_re: v.branch.y_ss.re,
            y_ss_im: v.branch.y_ss.im,
            sn_mva: v.branch.sn_mva,
            p_spec_pu: v.p_spec_pu,
            q_fixed_pu: v.q_fixed_pu,
            v_set_pu: v.v_set_pu,
            q_min_pu: encode_min_limit(v.q_min_pu),
            q_max_pu: encode_max_limit(v.q_max_pu),
            enforce_limits: v.enforce_limits,
        }
    }
}

impl From<GsuPlantWire> for GsuPlant {
    fn from(w: GsuPlantWire) -> Self {
        Self {
            in_service: w.in_service,
            branch: GsuBranch {
                y_gg: Complex64::new(w.y_gg_re, w.y_gg_im),
                y_gs: Complex64::new(w.y_gs_re, w.y_gs_im),
                y_sg: Complex64::new(w.y_sg_re, w.y_sg_im),
                y_ss: Complex64::new(w.y_ss_re, w.y_ss_im),
                sn_mva: w.sn_mva,
            },
            p_spec_pu: w.p_spec_pu,
            q_fixed_pu: w.q_fixed_pu,
            v_set_pu: w.v_set_pu,
            q_min_pu: decode_min_limit(w.q_min_pu),
            q_max_pu: decode_max_limit(w.q_max_pu),
            enforce_limits: w.enforce_limits,
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct StarPlantWire {
    in_service: bool,
    v_set_pu: f64,
    enforce_limits: bool,
    y_gg_re: Vec<f64>,
    y_gg_im: Vec<f64>,
    y_gs_re: Vec<f64>,
    y_gs_im: Vec<f64>,
    y_sg_re: Vec<f64>,
    y_sg_im: Vec<f64>,
    y_ss_re: Vec<f64>,
    y_ss_im: Vec<f64>,
    sn_mva: Vec<f64>,
    p_spec_pu: Vec<f64>,
    q_fixed_pu: Vec<f64>,
    alpha: Vec<f64>,
    q0_pu: Vec<f64>,
    q_min_pu: Vec<Option<f64>>,
    q_max_pu: Vec<Option<f64>>,
}

impl From<&StarPlant> for StarPlantWire {
    fn from(sp: &StarPlant) -> Self {
        let n = sp.units.len();
        let mut w = Self {
            in_service: sp.in_service,
            v_set_pu: sp.v_set_pu,
            enforce_limits: sp.enforce_limits,
            y_gg_re: Vec::with_capacity(n),
            y_gg_im: Vec::with_capacity(n),
            y_gs_re: Vec::with_capacity(n),
            y_gs_im: Vec::with_capacity(n),
            y_sg_re: Vec::with_capacity(n),
            y_sg_im: Vec::with_capacity(n),
            y_ss_re: Vec::with_capacity(n),
            y_ss_im: Vec::with_capacity(n),
            sn_mva: Vec::with_capacity(n),
            p_spec_pu: Vec::with_capacity(n),
            q_fixed_pu: Vec::with_capacity(n),
            alpha: Vec::with_capacity(n),
            q0_pu: Vec::with_capacity(n),
            q_min_pu: Vec::with_capacity(n),
            q_max_pu: Vec::with_capacity(n),
        };
        for u in &sp.units {
            w.y_gg_re.push(u.branch.y_gg.re);
            w.y_gg_im.push(u.branch.y_gg.im);
            w.y_gs_re.push(u.branch.y_gs.re);
            w.y_gs_im.push(u.branch.y_gs.im);
            w.y_sg_re.push(u.branch.y_sg.re);
            w.y_sg_im.push(u.branch.y_sg.im);
            w.y_ss_re.push(u.branch.y_ss.re);
            w.y_ss_im.push(u.branch.y_ss.im);
            w.sn_mva.push(u.branch.sn_mva);
            w.p_spec_pu.push(u.p_spec_pu);
            w.q_fixed_pu.push(u.q_fixed_pu);
            w.alpha.push(u.alpha);
            w.q0_pu.push(u.q0_pu);
            w.q_min_pu.push(encode_min_limit(u.q_min_pu));
            w.q_max_pu.push(encode_max_limit(u.q_max_pu));
        }
        w
    }
}

impl From<StarPlantWire> for StarPlant {
    fn from(w: StarPlantWire) -> Self {
        let n = w.p_spec_pu.len();
        let units = (0..n)
            .map(|i| StarPlantUnit {
                branch: GsuBranch {
                    y_gg: Complex64::new(w.y_gg_re[i], w.y_gg_im[i]),
                    y_gs: Complex64::new(w.y_gs_re[i], w.y_gs_im[i]),
                    y_sg: Complex64::new(w.y_sg_re[i], w.y_sg_im[i]),
                    y_ss: Complex64::new(w.y_ss_re[i], w.y_ss_im[i]),
                    sn_mva: w.sn_mva[i],
                },
                p_spec_pu: w.p_spec_pu[i],
                q_fixed_pu: w.q_fixed_pu[i],
                alpha: w.alpha[i],
                q0_pu: w.q0_pu[i],
                q_min_pu: decode_min_limit(w.q_min_pu[i]),
                q_max_pu: decode_max_limit(w.q_max_pu[i]),
            })
            .collect();
        Self {
            in_service: w.in_service,
            v_set_pu: w.v_set_pu,
            enforce_limits: w.enforce_limits,
            units,
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct CoordMembersCaseWire {
    bus: Vec<i64>,
    weight: Vec<f64>,
    base_pu: Vec<f64>,
    min_pu: Vec<Option<f64>>,
    max_pu: Vec<Option<f64>>,
}

impl CoordMembersCaseWire {
    fn from_slice(ms: &[CoordMemberCase]) -> Self {
        let n = ms.len();
        let mut w = Self {
            bus: Vec::with_capacity(n),
            weight: Vec::with_capacity(n),
            base_pu: Vec::with_capacity(n),
            min_pu: Vec::with_capacity(n),
            max_pu: Vec::with_capacity(n),
        };
        for m in ms {
            w.bus.push(m.bus);
            w.weight.push(m.weight);
            w.base_pu.push(m.base_pu);
            w.min_pu.push(encode_min_limit(m.min_pu));
            w.max_pu.push(encode_max_limit(m.max_pu));
        }
        w
    }

    fn into_members(self) -> Vec<CoordMemberCase> {
        (0..self.bus.len())
            .map(|i| CoordMemberCase {
                bus: self.bus[i],
                weight: self.weight[i],
                base_pu: self.base_pu[i],
                min_pu: decode_min_limit(self.min_pu[i]),
                max_pu: decode_max_limit(self.max_pu[i]),
            })
            .collect()
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct DistributedSlackCaseWire {
    sensor_bus: i64,
    target_va_rad: f64,
    enforce_limits: bool,
    members: CoordMembersCaseWire,
}

impl From<&DistributedSlackCase> for DistributedSlackCaseWire {
    fn from(v: &DistributedSlackCase) -> Self {
        Self {
            sensor_bus: v.sensor_bus,
            target_va_rad: v.target_va_rad,
            enforce_limits: v.enforce_limits,
            members: CoordMembersCaseWire::from_slice(&v.members),
        }
    }
}

impl From<DistributedSlackCaseWire> for DistributedSlackCase {
    fn from(w: DistributedSlackCaseWire) -> Self {
        Self {
            sensor_bus: w.sensor_bus,
            target_va_rad: w.target_va_rad,
            enforce_limits: w.enforce_limits,
            members: w.members.into_members(),
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct CoordinatedRvcCaseWire {
    sensor_bus: i64,
    target_vm_pu: f64,
    enforce_limits: bool,
    members: CoordMembersCaseWire,
}

impl From<&CoordinatedRvcCase> for CoordinatedRvcCaseWire {
    fn from(v: &CoordinatedRvcCase) -> Self {
        Self {
            sensor_bus: v.sensor_bus,
            target_vm_pu: v.target_vm_pu,
            enforce_limits: v.enforce_limits,
            members: CoordMembersCaseWire::from_slice(&v.members),
        }
    }
}

impl From<CoordinatedRvcCaseWire> for CoordinatedRvcCase {
    fn from(w: CoordinatedRvcCaseWire) -> Self {
        Self {
            sensor_bus: w.sensor_bus,
            target_vm_pu: w.target_vm_pu,
            enforce_limits: w.enforce_limits,
            members: w.members.into_members(),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
struct VscInternalStateWire {
    id: u64,
    v_c_re: f64,
    v_c_im: f64,
    lambda_q: f64,
    mu0: f64,
    mu1: f64,
    mu2: f64,
}

impl From<&VscInternalState> for VscInternalStateWire {
    fn from(v: &VscInternalState) -> Self {
        Self {
            id: v.id,
            v_c_re: v.v_c.re,
            v_c_im: v.v_c.im,
            lambda_q: v.lambda_q,
            mu0: v.mu[0],
            mu1: v.mu[1],
            mu2: v.mu[2],
        }
    }
}

impl From<VscInternalStateWire> for VscInternalState {
    fn from(w: VscInternalStateWire) -> Self {
        Self {
            id: w.id,
            v_c: Complex64::new(w.v_c_re, w.v_c_im),
            lambda_q: w.lambda_q,
            mu: [w.mu0, w.mu1, w.mu2],
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
struct QLimitOverrideWire {
    bus: i64,
    min_pu: Option<f64>,
    max_pu: Option<f64>,
    enforce_limits: bool,
}

impl From<&QLimitOverride> for QLimitOverrideWire {
    fn from(v: &QLimitOverride) -> Self {
        Self {
            bus: v.bus,
            min_pu: encode_min_limit(v.min_pu),
            max_pu: encode_max_limit(v.max_pu),
            enforce_limits: v.enforce_limits,
        }
    }
}

impl From<QLimitOverrideWire> for QLimitOverride {
    fn from(w: QLimitOverrideWire) -> Self {
        Self {
            bus: w.bus,
            min_pu: decode_min_limit(w.min_pu),
            max_pu: decode_max_limit(w.max_pu),
            enforce_limits: w.enforce_limits,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
struct VscResultWire {
    id: u64,
    bus: i64,
    p_ac_mw: f64,
    q_ac_mvar: f64,
    p_dc_mw: f64,
    p_loss_mw: f64,
    i_mag_pu: f64,
    e_mag_pu: f64,
    current_circle: bool,
    modulation_ceiling: bool,
    dc_power_min: bool,
    dc_power_max: bool,
}

impl From<&VscResult> for VscResultWire {
    fn from(v: &VscResult) -> Self {
        Self {
            id: v.id,
            bus: v.bus,
            p_ac_mw: v.p_ac_mw,
            q_ac_mvar: v.q_ac_mvar,
            p_dc_mw: v.p_dc_mw,
            p_loss_mw: v.p_loss_mw,
            i_mag_pu: v.i_mag_pu,
            e_mag_pu: v.e_mag_pu,
            current_circle: v.limit_flags.current_circle,
            modulation_ceiling: v.limit_flags.modulation_ceiling,
            dc_power_min: v.limit_flags.dc_power_min,
            dc_power_max: v.limit_flags.dc_power_max,
        }
    }
}

impl From<VscResultWire> for VscResult {
    fn from(w: VscResultWire) -> Self {
        Self {
            id: w.id,
            bus: w.bus,
            p_ac_mw: w.p_ac_mw,
            q_ac_mvar: w.q_ac_mvar,
            p_dc_mw: w.p_dc_mw,
            p_loss_mw: w.p_loss_mw,
            i_mag_pu: w.i_mag_pu,
            e_mag_pu: w.e_mag_pu,
            limit_flags: VscLimitFlags {
                current_circle: w.current_circle,
                modulation_ceiling: w.modulation_ceiling,
                dc_power_min: w.dc_power_min,
                dc_power_max: w.dc_power_max,
            },
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
struct StorageResultWire {
    id: u64,
    bus: i64,
    p_abs_mw: f64,
    q_abs_mvar: f64,
    soc_end: f64,
    limit_status: u8,
}

impl From<&StorageResult> for StorageResultWire {
    fn from(v: &StorageResult) -> Self {
        Self {
            id: v.id,
            bus: v.bus,
            p_abs_mw: v.p_abs_mw,
            q_abs_mvar: v.q_abs_mvar,
            soc_end: v.soc_end,
            limit_status: match v.limit_status {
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

impl From<StorageResultWire> for StorageResult {
    fn from(w: StorageResultWire) -> Self {
        Self {
            id: w.id,
            bus: w.bus,
            p_abs_mw: w.p_abs_mw,
            q_abs_mvar: w.q_abs_mvar,
            soc_end: w.soc_end,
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

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
struct SubstructureSummaryWire {
    id: u64,
    poi_bus: i64,
    p_net_mw: f64,
    q_net_mvar: f64,
    p_loss_internal_mw: f64,
    q_loss_internal_mvar: f64,
    q_headroom_up_mvar: Option<f64>,
    q_headroom_down_mvar: Option<f64>,
    saturated_units: u32,
    unit_count: u32,
}

impl From<&SubstructureSummaryResult> for SubstructureSummaryWire {
    fn from(v: &SubstructureSummaryResult) -> Self {
        Self {
            id: v.id,
            poi_bus: v.poi_bus,
            p_net_mw: v.p_net_mw,
            q_net_mvar: v.q_net_mvar,
            p_loss_internal_mw: v.p_loss_internal_mw,
            q_loss_internal_mvar: v.q_loss_internal_mvar,
            q_headroom_up_mvar: encode_max_limit(v.q_headroom_up_mvar),
            q_headroom_down_mvar: encode_max_limit(v.q_headroom_down_mvar),
            saturated_units: v.saturated_units,
            unit_count: v.unit_count,
        }
    }
}

impl From<SubstructureSummaryWire> for SubstructureSummaryResult {
    fn from(w: SubstructureSummaryWire) -> Self {
        Self {
            id: w.id,
            poi_bus: w.poi_bus,
            p_net_mw: w.p_net_mw,
            q_net_mvar: w.q_net_mvar,
            p_loss_internal_mw: w.p_loss_internal_mw,
            q_loss_internal_mvar: w.q_loss_internal_mvar,
            q_headroom_up_mvar: decode_max_limit(w.q_headroom_up_mvar),
            q_headroom_down_mvar: decode_max_limit(w.q_headroom_down_mvar),
            saturated_units: w.saturated_units,
            unit_count: w.unit_count,
        }
    }
}

// ============================================================================
// 3 Disjoint SnapshotRegistries (`Case`, `State`, `Result`)
// ============================================================================

/// **Tier 1 (`Case`)**: Human-editable physical grid + self-contained substructures + constraints.
/// Contains **ZERO `Y_bus`**, **ZERO `orig/perm`**, **ZERO `State` / `Result`**.
pub fn build_v2_case_registry() -> SnapshotRegistry {
    let mut reg = build_snapshot_registry();
    reg.resource_register::<PFCommonData>();

    // Stable non-bus ID & native ZST tags
    reg.register::<ElementId>();
    reg.register::<StaticNode>();
    reg.register::<DynamicNode>();
    reg.register::<HardFixedP>();
    reg.register::<HardFixedQ>();

    // Local nodal constraints
    reg.register::<PinVa>();
    reg.register_with::<LocalActiveSlack, LocalActiveSlackWire>();
    reg.register::<PinVm>();
    reg.register_with::<LocalReactiveCtrl, LocalReactiveCtrlWire>();

    // Cross-bus coordination constraints (BusID-addressed)
    reg.register_with::<DistributedSlackCase, DistributedSlackCaseWire>();
    reg.register_with::<CoordinatedRvcCase, CoordinatedRvcCaseWire>();

    // Self-contained 1-port substructures & power-electronic / storage devices
    reg.register_with::<GsuPlant, GsuPlantWire>();
    reg.register_with::<StarPlant, StarPlantWire>();
    reg.register::<VscConverter>();
    reg.register_with::<VscControl, VscControlWire>();
    reg.register_with::<VscValveLimits, VscValveLimitsWire>();
    reg.register_with::<VscDcEnvelope, VscDcEnvelopeWire>();
    reg.register_with::<Storage, StorageWire>();

    // Compositional multi-subgrid Aurora archive metadata (zero `ChildOf`, pure CSV tables!)
    reg.register::<CompositeRootMeta>();
    reg.register::<SubgridArchiveLink>();
    reg.register::<SubgridTieMeta>();

    reg
}

/// **Tier 2 (`State`)**: Lightweight forkable Monte Carlo / QSTS / warm-start state registry.
pub fn build_v2_state_registry() -> SnapshotRegistry {
    let mut reg = SnapshotRegistry::default();
    reg.register::<VBusState>();
    reg.register::<CoordState>();
    reg.register::<StorageSoc>();
    reg.register_with::<VscInternalState, VscInternalStateWire>();
    reg.register::<InjectionOverride>();
    reg.register::<SetpointOverride>();
    reg.register_with::<QLimitOverride, QLimitOverrideWire>();
    reg
}

/// **Tier 3 (`Result`)**: Read-only columnar outputs (Arrow/Parquet analytics ready).
pub fn build_v2_result_registry() -> SnapshotRegistry {
    let mut reg = SnapshotRegistry::default();
    reg.resource_register::<SolveDiagnostics>();
    reg.register::<BusConstraintResult>();
    reg.register::<CoordResult>();
    reg.register_with::<VscResult, VscResultWire>();
    reg.register_with::<StorageResult, StorageResultWire>();
    reg.register::<SubstructurePortResult>();
    reg.register_with::<SubstructureSummaryResult, SubstructureSummaryWire>();
    reg.register::<LineResultData>();
    reg.register::<TrafoResultData>();
    reg.register::<Trafo3WResult>();
    reg
}

// ============================================================================
// Safe Generic Load/Save Helpers (Bevy 0.19 `apply_with_remap` Entity Safety)
// ============================================================================

fn apply_archive_fresh<A: Archive>(archive: &A, reg: &SnapshotRegistry) -> Result<World, String> {
    let mut world = World::new();
    let old_ids = archive.get_entities();
    let mut mapper: HashMap<u32, Entity> = HashMap::with_capacity(old_ids.len());
    for &old in &old_ids {
        mapper.insert(old, world.spawn_empty().id());
    }
    archive
        .apply_with_remap(&mut world, reg, &IDRemapRegistry::default(), &mapper)
        .map_err(|e| format!("v2 archive apply_with_remap failed: {e}"))?;
    Ok(world)
}

/// Standard `[metadata]` header stamped onto RustPower v2 [`AuroraWorldManifest`] files.
pub fn v2_aurora_metadata(tier: &str) -> HashMap<String, serde_json::Value> {
    HashMap::from([
        ("schema".to_string(), serde_json::json!("rustpower.v2")),
        ("schema_version".to_string(), serde_json::json!(2)),
        ("tier".to_string(), serde_json::json!(tier)),
        (
            "rustpower_version".to_string(),
            serde_json::json!(env!("CARGO_PKG_VERSION")),
        ),
    ])
}

trait StampV2AuroraMeta {
    fn stamp_v2_meta(&mut self, _tier: &str) {}
}

impl StampV2AuroraMeta for AuroraWorldManifest {
    fn stamp_v2_meta(&mut self, tier: &str) {
        self.metadata = Some(v2_aurora_metadata(tier));
    }
}

impl StampV2AuroraMeta for MsgPackArchive {}

#[cfg(feature = "arrow")]
impl StampV2AuroraMeta for WorldArrowSnapshot {}

pub fn save_v2_case_toml(case_world: &World, path: impl AsRef<Path>) -> Result<(), String> {
    let reg = build_v2_case_registry();
    let mut archive = AuroraWorldManifest::create(case_world, &reg)
        .map_err(|e| format!("v2 case manifest create failed: {e}"))?;
    archive.stamp_v2_meta("case");
    archive
        .save_to(path)
        .map_err(|e| format!("save_v2_case_toml failed: {e}"))
}

pub fn load_v2_case_toml(path: impl AsRef<Path>) -> Result<World, String> {
    let reg = build_v2_case_registry();
    let archive = AuroraWorldManifest::load_from(path)
        .map_err(|e| format!("load_v2_case_toml failed: {e}"))?;
    apply_archive_fresh(&archive, &reg)
}

pub fn save_v2_case_msgpack(case_world: &World, path: impl AsRef<Path>) -> Result<(), String> {
    let reg = build_v2_case_registry();
    let archive = MsgPackArchive::create(case_world, &reg)
        .map_err(|e| format!("v2 case msgpack create failed: {e}"))?;
    archive
        .save_to(path)
        .map_err(|e| format!("save_v2_case_msgpack failed: {e}"))
}

pub fn load_v2_case_msgpack(path: impl AsRef<Path>) -> Result<World, String> {
    let reg = build_v2_case_registry();
    let archive =
        MsgPackArchive::load_from(path).map_err(|e| format!("load_v2_case_msgpack failed: {e}"))?;
    apply_archive_fresh(&archive, &reg)
}

#[cfg(feature = "arrow")]
pub fn save_v2_case_arrow_zip(case_world: &World, path: impl AsRef<Path>) -> Result<(), String> {
    let reg = build_v2_case_registry();
    let archive = WorldArrowSnapshot::create(case_world, &reg)
        .map_err(|e| format!("v2 case arrow create failed: {e}"))?;
    archive
        .save_to(path)
        .map_err(|e| format!("save_v2_case_arrow_zip failed: {e}"))
}

#[cfg(feature = "arrow")]
pub fn load_v2_case_arrow_zip(path: impl AsRef<Path>) -> Result<World, String> {
    let reg = build_v2_case_registry();
    let archive = WorldArrowSnapshot::load_from(path)
        .map_err(|e| format!("load_v2_case_arrow_zip failed: {e}"))?;
    apply_archive_fresh(&archive, &reg)
}

// ============================================================================
// Compositional Multi-Subgrid Aurora / Arrow Archive (Pure ECS CSV Tables!)
// ============================================================================

/// Optional compositional metadata tagging the logical [`CompositeCase::id`] of an archived `World`.
#[derive(Component, Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct CompositeRootMeta {
    pub root_id: u64,
}

/// Pure compositional ECS component referencing a child subgrid's Aurora / Arrow archive file
/// via a portable Unix-style relative path (zero `ChildOf`, zero monolithic nested JSON).
#[derive(Component, Clone, Debug, Serialize, Deserialize)]
pub struct SubgridArchiveLink {
    pub subgrid_id: u64,
    pub path: String,
}

/// Pure compositional ECS component describing one physical AC tie-line attaching a child subgrid
/// to its parent. Paired with a sibling [`PiBranch`] component on the same entity!
#[derive(Component, Clone, Copy, Debug, Serialize, Deserialize)]
pub struct SubgridTieMeta {
    pub subgrid_id: u64,
    pub tie_id: u64,
    pub parent_bus: i64,
    pub child_bus: i64,
    pub in_service: bool,
}

fn save_v2_composite_generic<A: Archive + StampV2AuroraMeta>(
    comp: &mut CompositeCase,
    open_ties: &[u64],
    root_path: &Path,
    child_ext: &str,
) -> Result<(), String> {
    let parent_dir = root_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(parent_dir)
        .map_err(|e| format!("create_dir_all({}) failed: {e}", parent_dir.display()))?;

    let open_set: std::collections::HashSet<u64> = open_ties.iter().copied().collect();
    let mut temp_entities: Vec<Entity> = Vec::new();

    if !comp.subgrids.is_empty() {
        let sub_dir = parent_dir.join("subgrids");
        std::fs::create_dir_all(&sub_dir)
            .map_err(|e| format!("create_dir_all({}) failed: {e}", sub_dir.display()))?;
    }

    // 1. Recursively save each child subgrid as its own standalone Aurora / Arrow archive
    let mut links_to_spawn: Vec<SubgridArchiveLink> = Vec::with_capacity(comp.subgrids.len());
    let mut ties_to_spawn: Vec<(SubgridTieMeta, PiBranch)> = Vec::new();
    for att in &mut comp.subgrids {
        let sid = att.subgrid.id;
        let rel_unix = format!("subgrids/subgrid_{sid}.{child_ext}");
        let child_path = parent_dir.join(&rel_unix);
        save_v2_composite_generic::<A>(&mut att.subgrid, open_ties, &child_path, child_ext)?;

        links_to_spawn.push(SubgridArchiveLink {
            subgrid_id: sid,
            path: rel_unix,
        });
        for tie in &att.tie_branches {
            ties_to_spawn.push((
                SubgridTieMeta {
                    subgrid_id: sid,
                    tie_id: tie.id,
                    parent_bus: tie.parent_bus,
                    child_bus: tie.child_bus,
                    in_service: !open_set.contains(&tie.id),
                },
                tie.branch,
            ));
        }
    }

    // 2. Temporarily attach compositional link & tie archetypes onto parent World, archive, and clean up!
    if comp.id != 0 || !comp.subgrids.is_empty() {
        temp_entities.push(
            comp.case_world
                .spawn(CompositeRootMeta { root_id: comp.id })
                .id(),
        );
    }
    for link in links_to_spawn {
        temp_entities.push(comp.case_world.spawn(link).id());
    }
    for (meta, br) in ties_to_spawn {
        temp_entities.push(comp.case_world.spawn((meta, br)).id());
    }

    let reg = build_v2_case_registry();
    let save_res = A::create(&comp.case_world, &reg)
        .map_err(|e| format!("v2 composite archive create failed: {e}"))
        .and_then(|mut arc| {
            arc.stamp_v2_meta("case");
            arc.save_to(root_path).map_err(|e| {
                format!(
                    "v2 composite archive save({}) failed: {e}",
                    root_path.display()
                )
            })
        });

    for ent in temp_entities {
        let _ = comp.case_world.despawn(ent);
    }
    save_res
}

fn load_v2_composite_generic<A: Archive>(
    root_path: &Path,
    open_ties_out: &mut Vec<u64>,
) -> Result<CompositeCase, String> {
    let parent_dir = root_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let reg = build_v2_case_registry();
    let archive = A::load_from(root_path).map_err(|e| {
        format!(
            "v2 composite archive load({}) failed: {e}",
            root_path.display()
        )
    })?;
    let mut world = apply_archive_fresh(&archive, &reg)?;
    let root_meta_ents: Vec<(Entity, u64)> = {
        let mut q = world.query::<(Entity, &CompositeRootMeta)>();
        q.iter(&world).map(|(e, m)| (e, m.root_id)).collect()
    };
    let root_id = root_meta_ents.first().map_or(0, |(_, id)| *id);
    for (e, _) in root_meta_ents {
        let _ = world.despawn(e);
    }

    // Extract & despawn compositional SubgridArchiveLink entities
    let mut links: Vec<(Entity, SubgridArchiveLink)> = {
        let mut q = world.query::<(Entity, &SubgridArchiveLink)>();
        q.iter(&world).map(|(e, l)| (e, l.clone())).collect()
    };
    links.sort_by_key(|(_, l)| l.subgrid_id);
    for (e, _) in &links {
        let _ = world.despawn(*e);
    }

    // Extract & despawn compositional (SubgridTieMeta, PiBranch) entities
    let mut ties_by_sub: HashMap<u64, Vec<TieBranchCase>> = HashMap::new();
    let tie_ents: Vec<(Entity, SubgridTieMeta, PiBranch)> = {
        let mut q = world.query::<(Entity, &SubgridTieMeta, &PiBranch)>();
        q.iter(&world).map(|(e, m, b)| (e, *m, *b)).collect()
    };
    for (e, m, br) in tie_ents {
        let _ = world.despawn(e);
        if !m.in_service {
            open_ties_out.push(m.tie_id);
        }
        ties_by_sub
            .entry(m.subgrid_id)
            .or_default()
            .push(TieBranchCase {
                id: m.tie_id,
                parent_bus: m.parent_bus,
                child_bus: m.child_bus,
                branch: br,
            });
    }
    for list in ties_by_sub.values_mut() {
        list.sort_by_key(|t| t.id);
    }

    let mut subgrids = Vec::with_capacity(links.len());
    for (_, link) in links {
        let child_path = parent_dir.join(&link.path);
        let mut child = load_v2_composite_generic::<A>(&child_path, open_ties_out)?;
        child.id = link.subgrid_id;
        let tie_branches = ties_by_sub.remove(&link.subgrid_id).unwrap_or_default();
        subgrids.push(SubgridAttachment {
            subgrid: child,
            tie_branches,
            cross_q_controls: Vec::new(),
            active_interchanges: Vec::new(),
        });
    }

    Ok(CompositeCase {
        id: root_id,
        case_world: world,
        subgrids,
    })
}

/// Save a recursive [`CompositeCase`] directly as compositional **Aurora Format** (`.toml` + CSV
/// archetype tables, with child subgrids stored as standalone Aurora files under `subgrids/`).
pub fn save_v2_composite_aurora(
    comp: &mut CompositeCase,
    open_ties: &[u64],
    root_path: impl AsRef<Path>,
) -> Result<(), String> {
    save_v2_composite_generic::<AuroraWorldManifest>(comp, open_ties, root_path.as_ref(), "toml")
}

/// Load a recursive [`CompositeCase`] + initial open tie IDs from compositional **Aurora Format** (`.toml`).
pub fn load_v2_composite_aurora(
    root_path: impl AsRef<Path>,
) -> Result<(CompositeCase, Vec<u64>), String> {
    let mut open_ties = Vec::new();
    let comp =
        load_v2_composite_generic::<AuroraWorldManifest>(root_path.as_ref(), &mut open_ties)?;
    open_ties.sort_unstable();
    Ok((comp, open_ties))
}

/// Save a recursive [`CompositeCase`] as Apache Arrow / Parquet `.zip` archives (`WorldArrowSnapshot`).
#[cfg(feature = "arrow")]
pub fn save_v2_composite_arrow_zip(
    comp: &mut CompositeCase,
    open_ties: &[u64],
    root_path: impl AsRef<Path>,
) -> Result<(), String> {
    save_v2_composite_generic::<WorldArrowSnapshot>(comp, open_ties, root_path.as_ref(), "zip")
}

/// Load a recursive [`CompositeCase`] + initial open tie IDs from Apache Arrow / Parquet `.zip` archives.
#[cfg(feature = "arrow")]
pub fn load_v2_composite_arrow_zip(
    root_path: impl AsRef<Path>,
) -> Result<(CompositeCase, Vec<u64>), String> {
    let mut open_ties = Vec::new();
    let comp = load_v2_composite_generic::<WorldArrowSnapshot>(root_path.as_ref(), &mut open_ties)?;
    open_ties.sort_unstable();
    Ok((comp, open_ties))
}

impl SimState {
    pub fn save_toml(&self, path: impl AsRef<Path>) -> Result<(), String> {
        let world = self.to_world();
        let reg = build_v2_state_registry();
        let mut archive = AuroraWorldManifest::create(&world, &reg)
            .map_err(|e| format!("v2 state manifest create failed: {e}"))?;
        archive.stamp_v2_meta("state");
        archive
            .save_to(path)
            .map_err(|e| format!("SimState::save_toml failed: {e}"))
    }

    pub fn load_toml(path: impl AsRef<Path>) -> Result<Self, String> {
        let reg = build_v2_state_registry();
        let archive = AuroraWorldManifest::load_from(path)
            .map_err(|e| format!("SimState::load_toml failed: {e}"))?;
        let mut world = apply_archive_fresh(&archive, &reg)?;
        Ok(Self::from_world(&mut world))
    }

    pub fn save_msgpack(&self, path: impl AsRef<Path>) -> Result<(), String> {
        let world = self.to_world();
        let reg = build_v2_state_registry();
        let archive = MsgPackArchive::create(&world, &reg)
            .map_err(|e| format!("v2 state msgpack create failed: {e}"))?;
        archive
            .save_to(path)
            .map_err(|e| format!("SimState::save_msgpack failed: {e}"))
    }

    pub fn load_msgpack(path: impl AsRef<Path>) -> Result<Self, String> {
        let reg = build_v2_state_registry();
        let archive = MsgPackArchive::load_from(path)
            .map_err(|e| format!("SimState::load_msgpack failed: {e}"))?;
        let mut world = apply_archive_fresh(&archive, &reg)?;
        Ok(Self::from_world(&mut world))
    }

    #[cfg(feature = "arrow")]
    pub fn save_arrow_zip(&self, path: impl AsRef<Path>) -> Result<(), String> {
        let world = self.to_world();
        let reg = build_v2_state_registry();
        let archive = WorldArrowSnapshot::create(&world, &reg)
            .map_err(|e| format!("v2 state arrow create failed: {e}"))?;
        archive
            .save_to(path)
            .map_err(|e| format!("SimState::save_arrow_zip failed: {e}"))
    }

    #[cfg(feature = "arrow")]
    pub fn load_arrow_zip(path: impl AsRef<Path>) -> Result<Self, String> {
        let reg = build_v2_state_registry();
        let archive = WorldArrowSnapshot::load_from(path)
            .map_err(|e| format!("SimState::load_arrow_zip failed: {e}"))?;
        let mut world = apply_archive_fresh(&archive, &reg)?;
        Ok(Self::from_world(&mut world))
    }
}

impl SimResult {
    pub fn save_toml(&self, path: impl AsRef<Path>) -> Result<(), String> {
        let world = self.to_world();
        let reg = build_v2_result_registry();
        let mut archive = AuroraWorldManifest::create(&world, &reg)
            .map_err(|e| format!("v2 result manifest create failed: {e}"))?;
        archive.stamp_v2_meta("result");
        archive
            .save_to(path)
            .map_err(|e| format!("SimResult::save_toml failed: {e}"))
    }

    pub fn load_toml(path: impl AsRef<Path>) -> Result<Self, String> {
        let reg = build_v2_result_registry();
        let archive = AuroraWorldManifest::load_from(path)
            .map_err(|e| format!("SimResult::load_toml failed: {e}"))?;
        let mut world = apply_archive_fresh(&archive, &reg)?;
        Ok(Self::from_world(&mut world))
    }

    pub fn save_msgpack(&self, path: impl AsRef<Path>) -> Result<(), String> {
        let world = self.to_world();
        let reg = build_v2_result_registry();
        let archive = MsgPackArchive::create(&world, &reg)
            .map_err(|e| format!("v2 result msgpack create failed: {e}"))?;
        archive
            .save_to(path)
            .map_err(|e| format!("SimResult::save_msgpack failed: {e}"))
    }

    pub fn load_msgpack(path: impl AsRef<Path>) -> Result<Self, String> {
        let reg = build_v2_result_registry();
        let archive = MsgPackArchive::load_from(path)
            .map_err(|e| format!("SimResult::load_msgpack failed: {e}"))?;
        let mut world = apply_archive_fresh(&archive, &reg)?;
        Ok(Self::from_world(&mut world))
    }

    #[cfg(feature = "arrow")]
    pub fn save_arrow_zip(&self, path: impl AsRef<Path>) -> Result<(), String> {
        let world = self.to_world();
        let reg = build_v2_result_registry();
        let archive = WorldArrowSnapshot::create(&world, &reg)
            .map_err(|e| format!("v2 result arrow create failed: {e}"))?;
        archive
            .save_to(path)
            .map_err(|e| format!("SimResult::save_arrow_zip failed: {e}"))
    }

    #[cfg(feature = "arrow")]
    pub fn load_arrow_zip(path: impl AsRef<Path>) -> Result<Self, String> {
        let reg = build_v2_result_registry();
        let archive = WorldArrowSnapshot::load_from(path)
            .map_err(|e| format!("SimResult::load_arrow_zip failed: {e}"))?;
        let mut world = apply_archive_fresh(&archive, &reg)?;
        Ok(Self::from_world(&mut world))
    }

    /// Save Tier-3 [`SimResult`] auto-dispatching container format by file extension
    /// (`.toml`, `.msgpack`/`.mpk`, or `.zip` under feature `arrow`).
    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), String> {
        match detect_archive_format(path.as_ref())? {
            V2ArchiveFormat::Toml => self.save_toml(path),
            V2ArchiveFormat::MsgPack => self.save_msgpack(path),
            #[cfg(feature = "arrow")]
            V2ArchiveFormat::ArrowZip => self.save_arrow_zip(path),
        }
    }

    /// Load Tier-3 [`SimResult`] auto-dispatching container format by file extension.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, String> {
        match detect_archive_format(path.as_ref())? {
            V2ArchiveFormat::Toml => Self::load_toml(path),
            V2ArchiveFormat::MsgPack => Self::load_msgpack(path),
            #[cfg(feature = "arrow")]
            V2ArchiveFormat::ArrowZip => Self::load_arrow_zip(path),
        }
    }
}

impl SimState {
    /// Save Tier-2 [`SimState`] auto-dispatching container format by file extension
    /// (`.toml`, `.msgpack`/`.mpk`, or `.zip` under feature `arrow`).
    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), String> {
        match detect_archive_format(path.as_ref())? {
            V2ArchiveFormat::Toml => self.save_toml(path),
            V2ArchiveFormat::MsgPack => self.save_msgpack(path),
            #[cfg(feature = "arrow")]
            V2ArchiveFormat::ArrowZip => self.save_arrow_zip(path),
        }
    }

    /// Load Tier-2 [`SimState`] auto-dispatching container format by file extension.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, String> {
        match detect_archive_format(path.as_ref())? {
            V2ArchiveFormat::Toml => Self::load_toml(path),
            V2ArchiveFormat::MsgPack => Self::load_msgpack(path),
            #[cfg(feature = "arrow")]
            V2ArchiveFormat::ArrowZip => Self::load_arrow_zip(path),
        }
    }
}

// ============================================================================
// High-Level User-Facing v2 Case Sanitization, Metadata & One-Line Export API
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum V2ArchiveFormat {
    Toml,
    MsgPack,
    #[cfg(feature = "arrow")]
    ArrowZip,
}

fn detect_archive_format(path: &Path) -> Result<V2ArchiveFormat, String> {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    match ext.as_str() {
        "toml" => Ok(V2ArchiveFormat::Toml),
        "msgpack" | "mpk" => Ok(V2ArchiveFormat::MsgPack),
        #[cfg(feature = "arrow")]
        "zip" => Ok(V2ArchiveFormat::ArrowZip),
        #[cfg(not(feature = "arrow"))]
        "zip" => Err(
            "Arrow .zip archive requires the `arrow` feature; use `.toml` or `.msgpack`".into(),
        ),
        other => Err(format!(
            "unsupported v2 archive extension `.{other}` (expected `.toml`, `.msgpack`, or `.zip`)"
        )),
    }
}

/// Configuration for preparing and exporting a clean Tier-1 RustPower v2 `Case` archive.
#[derive(Clone, Debug)]
pub struct V2CaseExportOptions {
    /// Import legacy generator `PQLim` bounds onto `LocalReactiveCtrl` (`enforce_limits = true`).
    pub import_q_limits: bool,
    /// Condense degree-1 GSU generator bars into 1-port [`GsuPlant`] substructures.
    /// Defaults to `true` for solver/research workflows and `false` in [`Self::for_editor`].
    pub lift_degree1_gsu_plants: bool,
    /// Mark unbounded PV/Slack buses as `StaticNode` instead of `DynamicNode`.
    pub mark_unbounded_static: bool,
    /// Despawn `OutOfService` entities before export (default `false`; `true` in [`Self::for_editor`]).
    pub drop_out_of_service: bool,
    /// Convert any raw patch-only `(FromBus, ToBus, Port4MatPatch)` branches losslessly into
    /// first-class [`PiBranch`] entities and strip cached `Port4MatPatch` from `Line`/`Trafo`
    /// entities so Tier-1 `Case` files contain only pure physical parameters.
    pub strip_cached_patches: bool,
    /// Sanitize negative `TransformerDevice.i0_percent` via `.abs()` (bit-for-bit identical `Y_bus`).
    pub sanitize_negative_i0: bool,
    /// Optional human-readable case name stamped into `[metadata].name`.
    pub name: Option<String>,
    /// Optional coordinate reference system tag stamped into `[metadata].coord_crs`
    /// (e.g. `"wgs84"`, `"planar"`, `"none"`).
    pub coord_crs: Option<String>,
}

impl Default for V2CaseExportOptions {
    fn default() -> Self {
        Self {
            import_q_limits: true,
            lift_degree1_gsu_plants: true,
            mark_unbounded_static: false,
            drop_out_of_service: false,
            strip_cached_patches: true,
            sanitize_negative_i0: true,
            name: None,
            coord_crs: None,
        }
    }
}

impl V2CaseExportOptions {
    /// Preset tailored for visual grid editors & simulators: preserves all explicit buses
    /// (`lift_degree1_gsu_plants = false`), drops `OutOfService` rows, sanitizes negative
    /// `trafo.i0_percent`, and strips internal `Port4MatPatch` caches (converting patch-only
    /// branches losslessly into [`PiBranch`]).
    pub fn for_editor() -> Self {
        Self {
            lift_degree1_gsu_plants: false,
            drop_out_of_service: true,
            ..Self::default()
        }
    }

    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = Some(name.into());
        self
    }

    pub fn with_coord_crs(mut self, crs: impl Into<String>) -> Self {
        self.coord_crs = Some(crs.into());
        self
    }
}

/// Convert any patch-only `(FromBus, ToBus, Port4MatPatch)` branch without a first-class
/// `LineParams` / `TransformerDevice` / `PiBranch` component into an exact [`PiBranch`].
fn convert_raw_patches_to_pi_branch(world: &mut World) {
    let Some(common) = world.get_resource::<PFCommonData>() else {
        return;
    };
    let inv_sbase = 1.0 / common.sbase;

    let mut bus_vn: HashMap<i64, f64> = HashMap::new();
    {
        let mut q = world.query::<(&BusID, &VNominal)>();
        for (bid, vn) in q.iter(world) {
            bus_vn.insert(bid.0, vn.0.0);
        }
    }

    let raw_branches: Vec<(Entity, i64, Port4MatPatch, f64)> = {
        let mut q = world.query_filtered::<(Entity, &FromBus, &Port4MatPatch, Option<&SnMva>), (
            Without<LineParams>,
            Without<TransformerDevice>,
            Without<PiBranch>,
            With<ToBus>,
        )>();
        q.iter(world)
            .map(|(e, f, p, sn)| (e, f.0, p.clone(), sn.map_or(0.0, |s| s.0.max(0.0))))
            .collect()
    };

    for (ent, f_bus, patch, rate_a_mva) in raw_branches {
        let vn = bus_vn.get(&f_bus).copied().unwrap_or(100.0);
        let z_base = (vn * vn) * inv_sbase;
        let y_pu = patch.0.scale(z_base);
        let y12 = y_pu[(0, 1)];
        let y21 = y_pu[(1, 0)];
        let pb = if (y12 - y21).norm() > 1e-11 * y12.norm().max(y21.norm()).max(1e-15)
            && (y12.norm() - y21.norm()).abs() <= 1e-9 * y12.norm().max(1e-15)
        {
            let mut phi = 0.5 * (y12 * y21.conj()).arg();
            let (s, c) = phi.sin_cos();
            let mut y_s = (-y12) * Complex64::new(c, -s);
            if y_s.im > 0.0 {
                phi += std::f64::consts::PI;
                if phi > std::f64::consts::PI {
                    phi -= 2.0 * std::f64::consts::PI;
                }
                let (s2, c2) = phi.sin_cos();
                y_s = (-y12) * Complex64::new(c2, -s2);
            }
            let z_s = Complex64::new(1.0, 0.0) / y_s;
            let y_sh_f = y_pu[(0, 0)] - y_s;
            let y_sh_t = y_pu[(1, 1)] - y_s;
            PiBranch::symmetric(
                z_s.re,
                z_s.im,
                y_sh_f.re,
                y_sh_f.im,
                y_sh_t.re,
                y_sh_t.im,
                1.0,
                phi.to_degrees(),
                1.0,
                rate_a_mva,
            )
        } else {
            PiBranch::from_admittance_matrix_pu(y_pu, rate_a_mva)
        };
        world
            .entity_mut(ent)
            .remove::<Port4MatPatch>()
            .insert(pb);
    }
}

/// Remove cached `Port4MatPatch` components from first-class `LineParams`/`TransformerDevice`/`PiBranch`
/// entities and clean up any transient `EShunt` helper entities.
fn strip_cached_branch_patches(world: &mut World) {
    let patch_ents: Vec<Entity> = {
        let mut q = world.query_filtered::<Entity, (
            With<Port4MatPatch>,
            Or<(With<LineParams>, With<TransformerDevice>, With<PiBranch>)>,
        )>();
        q.iter(world).collect()
    };
    for e in patch_ents {
        world.entity_mut(e).remove::<Port4MatPatch>();
    }
    let eshunt_ents: Vec<Entity> = {
        let mut q = world.query_filtered::<Entity, With<EShunt>>();
        q.iter(world).collect()
    };
    for e in eshunt_ents {
        let _ = world.despawn(e);
    }
}

/// Prepare any ECS `World` in-place into a sanitized, lifted Tier-1 RustPower v2 `Case` World.
pub fn prepare_world_for_v2_case(
    world: &mut World,
    opts: &V2CaseExportOptions,
) -> Result<V1ToV2LiftReport, String> {
    if opts.sanitize_negative_i0 {
        let mut q = world.query::<&mut TransformerDevice>();
        for mut tr in q.iter_mut(world) {
            if tr.i0_percent < 0.0 {
                tr.i0_percent = tr.i0_percent.abs();
            }
        }
    }
    if opts.drop_out_of_service {
        let oos_ents: Vec<Entity> = {
            let mut q = world.query_filtered::<Entity, With<OutOfService>>();
            q.iter(world).collect()
        };
        for e in oos_ents {
            let _ = world.despawn(e);
        }
    }
    if opts.strip_cached_patches {
        convert_raw_patches_to_pi_branch(world);
    }

    let report = lift_v1_world_to_v2_case(
        world,
        V1ToV2LiftOptions {
            import_q_limits: opts.import_q_limits,
            lift_degree1_gsu_plants: opts.lift_degree1_gsu_plants,
            mark_unbounded_static: opts.mark_unbounded_static,
        },
    )?;

    if opts.strip_cached_patches {
        strip_cached_branch_patches(world);
    }
    Ok(report)
}

fn build_v2_case_metadata(
    case_world: &mut World,
    opts: &V2CaseExportOptions,
) -> HashMap<String, serde_json::Value> {
    let mut meta = v2_aurora_metadata("case");
    if let Some(name) = &opts.name {
        meta.insert("name".to_string(), serde_json::json!(name));
    }
    let n_buses = case_world.query::<&BusID>().iter(case_world).count();
    let n_geo = case_world.query::<&BusGeo>().iter(case_world).count();
    let n_branches = case_world
        .query_filtered::<Entity, Or<(
            With<LineParams>,
            With<TransformerDevice>,
            With<PiBranch>,
            With<Port4MatPatch>,
            With<Trafo3W>,
        )>>()
        .iter(case_world)
        .count();
    meta.insert("n_buses".to_string(), serde_json::json!(n_buses));
    meta.insert("n_branches".to_string(), serde_json::json!(n_branches));
    if let Some(common) = case_world.get_resource::<PFCommonData>() {
        meta.insert("sbase_mva".to_string(), serde_json::json!(common.sbase));
    }
    if let Some(crs) = &opts.coord_crs {
        meta.insert("coord_crs".to_string(), serde_json::json!(crs));
    } else if n_geo == 0 {
        meta.insert("coord_crs".to_string(), serde_json::json!("none"));
    }
    meta
}

/// Save an already-prepared Tier-1 v2 `Case` World, auto-dispatching `.toml` / `.msgpack` / `.zip`
/// by file extension and stamping enriched `[metadata]` on TOML archives.
pub fn save_v2_case_with_options(
    case_world: &mut World,
    path: impl AsRef<Path>,
    opts: &V2CaseExportOptions,
) -> Result<(), String> {
    let path = path.as_ref();
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("create_dir_all({}) failed: {e}", parent.display()))?;
    }
    match detect_archive_format(path)? {
        V2ArchiveFormat::Toml => {
            let reg = build_v2_case_registry();
            let mut archive = AuroraWorldManifest::create(case_world, &reg)
                .map_err(|e| format!("v2 case manifest create failed: {e}"))?;
            archive.metadata = Some(build_v2_case_metadata(case_world, opts));
            archive
                .save_to(path)
                .map_err(|e| format!("save_v2_case_with_options({}) failed: {e}", path.display()))
        }
        V2ArchiveFormat::MsgPack => save_v2_case_msgpack(case_world, path),
        #[cfg(feature = "arrow")]
        V2ArchiveFormat::ArrowZip => save_v2_case_arrow_zip(case_world, path),
    }
}

/// Load a Tier-1 v2 `Case` World, auto-dispatching `.toml` / `.msgpack` / `.zip` by file extension.
pub fn load_v2_case(path: impl AsRef<Path>) -> Result<World, String> {
    match detect_archive_format(path.as_ref())? {
        V2ArchiveFormat::Toml => load_v2_case_toml(path),
        V2ArchiveFormat::MsgPack => load_v2_case_msgpack(path),
        #[cfg(feature = "arrow")]
        V2ArchiveFormat::ArrowZip => load_v2_case_arrow_zip(path),
    }
}

/// Sanitize, lift, and export any ECS `World` into a Tier-1 v2 `Case` archive
/// (`.toml`, `.msgpack`, or `.zip`). Returns the [`V1ToV2LiftReport`] including extracted
/// Tier-2 `initial_state` so callers may optionally save a companion `State` archive.
pub fn export_v2_case_from_world(
    world: &mut World,
    path: impl AsRef<Path>,
    opts: &V2CaseExportOptions,
) -> Result<V1ToV2LiftReport, String> {
    let report = prepare_world_for_v2_case(world, opts)?;
    save_v2_case_with_options(world, path, opts)?;
    Ok(report)
}

/// Build a clean, lifted Tier-1 v2 `Case` `World` directly from a [`crate::io::pandapower::Network`]
/// without invoking legacy v1 power-flow initialization.
pub fn build_v2_case_world_from_pandapower(
    net: &crate::io::pandapower::Network,
    opts: &V2CaseExportOptions,
) -> Result<(World, V1ToV2LiftReport), String> {
    use crate::io::pandapower::ecs_net_conv::LoadPandapowerNet;
    let mut world = World::new();
    world.try_load_pandapower_net(net)?;
    let report = prepare_world_for_v2_case(&mut world, opts)?;
    Ok((world, report))
}

/// One-line export from a [`crate::io::pandapower::Network`] directly to a Tier-1 v2 `Case`
/// archive (`.toml`, `.msgpack`, or `.zip`).
pub fn export_pandapower_to_v2_case(
    net: &crate::io::pandapower::Network,
    path: impl AsRef<Path>,
    opts: &V2CaseExportOptions,
) -> Result<V1ToV2LiftReport, String> {
    let (mut world, report) = build_v2_case_world_from_pandapower(net, opts)?;
    save_v2_case_with_options(&mut world, path, opts)?;
    Ok(report)
}

/// Build a clean, lifted Tier-1 v2 `Case` `World` directly from a PSS/E v33 `.raw` file
/// (preserving first-class `PiBranch` and `Trafo3W`, without invoking legacy v1 PF).
pub fn build_v2_case_world_from_psse_raw(
    raw_path: impl AsRef<Path>,
    opts: &V2CaseExportOptions,
) -> Result<(World, V1ToV2LiftReport), String> {
    use crate::io::psse::{LoadPsseCase, PsseRawCase};
    let psse = PsseRawCase::from_file(raw_path)?;
    let mut world = World::new();
    let _summary = world.try_load_psse_case(&psse)?;
    let report = prepare_world_for_v2_case(&mut world, opts)?;
    Ok((world, report))
}

/// One-line export from a PSS/E v33 `.raw` file directly to a Tier-1 v2 `Case` archive
/// (`.toml`, `.msgpack`, or `.zip`).
pub fn export_psse_raw_to_v2_case(
    raw_path: impl AsRef<Path>,
    path: impl AsRef<Path>,
    opts: &V2CaseExportOptions,
) -> Result<V1ToV2LiftReport, String> {
    let (mut world, report) = build_v2_case_world_from_psse_raw(raw_path, opts)?;
    save_v2_case_with_options(&mut world, path, opts)?;
    Ok(report)
}
