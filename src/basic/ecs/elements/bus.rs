//! ECS definitions and utilities for representing power system buses.
//!
//! Includes voltage state components, identity markers, unit-aware limits,
//! and snapshot-compatible serialization logic.

use std::marker::PhantomData;

use bevy_archive::prelude::SnapshotRegistry;
use bevy_ecs::prelude::*;
use const_format::concatcp;
use derive_more::derive::{Deref, DerefMut, From, Into};
use nalgebra::Complex;
use rustpower_proc_marco::DeferBundle;

use crate::{define_snapshot, io::pandapower::Bus};

use super::units::*;

use bevy_ecs::name::Name;
#[derive(Component, Clone, serde::Serialize, serde::Deserialize)]
pub struct VBusPu(pub Complex<f64>);
#[derive(Component, Default, Clone, serde::Serialize, serde::Deserialize)]
pub struct SBusInjPu(pub Complex<f64>);
impl Default for VBusPu {
    fn default() -> Self {
        VBusPu(Complex::new(1.0, 0.0))
    }
}

#[derive(Component, Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub struct OutOfService;
#[derive(Component, Eq, Ord, PartialEq, PartialOrd)]
#[require(VNominal)]
#[derive(serde::Serialize, serde::Deserialize, Default)]
pub struct BusID(pub i64);
/// Original pandapower bus DataFrame index; never used as a matrix offset.
#[derive(Component, Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub struct PPBusID(pub i64);
#[derive(Component, serde::Serialize, serde::Deserialize)]
pub struct BusType(pub String);

#[derive(Component, Clone, From, Into, Deref, DerefMut, serde::Serialize, serde::Deserialize)]
pub struct VmLimit<T: UnitTrait>(pub Pair<Limit<f64>, T>);
impl Default for VmLimit<PerUnit> {
    fn default() -> Self {
        Self(Pair(Limit { min: 0.9, max: 1.1 }, PhantomData))
    }
}

impl<T: UnitTrait> VmLimit<T> {
    pub fn new(min: f64, max: f64) -> Self {
        VmLimit(Pair(Limit { min, max }, PhantomData))
    }
    pub fn max(&self) -> f64 {
        self.max
    }
    pub fn min(&self) -> f64 {
        self.min
    }
}
#[derive(Component, serde::Serialize, serde::Deserialize)]
pub struct VNominal(pub Pair<f64, KV>);
impl Default for VNominal {
    fn default() -> Self {
        VNominal(Pair(110.0, PhantomData))
    }
}

#[derive(Component, Default, serde::Serialize, serde::Deserialize)]
pub struct Zone(pub String);
/// Optional 2D bus coordinates (e.g. geographic lon/lat or schematic x/y).
/// Ignored by all power-flow/CPF solvers and preserved in Aurora/Arrow archives.
#[derive(
    Component, Debug, Default, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize,
)]
pub struct BusGeo {
    pub x: f64,
    pub y: f64,
}
/// Bundle for initializing a bus entity.
///
/// Groups core identity, naming, voltage limits and nominal levels into a single spawnable unit.
#[derive(DeferBundle, Default)]
pub struct BusBundle {
    /// Human-readable identifier (e.g. "Bus 1")
    pub name: Name,
    /// Numeric ID used in network definitions
    pub bus_id: BusID,
    /// Voltage magnitude limits (pu)
    pub vm_pu: VmLimit<PerUnit>,
    /// Nominal voltage level (kV)
    pub vn_kv: VNominal,
    /// Administrative or geographical zone label
    pub zone: Zone,
}

impl From<&Bus> for BusBundle {
    fn from(bus: &Bus) -> Self {
        Self {
            name: Name::new(
                bus.name
                    .clone()
                    .unwrap_or_else(|| format!("bus_{}", bus.index)),
            ),
            bus_id: BusID(bus.index),
            vm_pu: VmLimit::new(bus.min_vm_pu.unwrap_or(0.9), bus.max_vm_pu.unwrap_or(1.1)),
            vn_kv: VNominal(Pair(bus.vn_kv, PhantomData)),
            zone: Zone(bus.zone.clone().unwrap_or_default()),
        }
    }
}
// Type alias for VmLimit<PerUnit> to use in macro
type VmLimitPerUnit = VmLimit<PerUnit>;

define_snapshot!(VmLimitPerUnit, "vm_range", PerUnit);
define_snapshot!(VNominal, "Vn", KV);
pub trait SnaptShotRegGroup {
    fn register_snap_shot(_reg: &mut SnapshotRegistry) {}
}
/// Registers all bus-related ECS components for serialization into snapshots.
///
/// Includes identity (ID, zone), metadata (`Name` via wrapper),
/// and voltage attributes (`VmLimit`, `VNominal`) via customized serialization.
pub struct BusSnapShotReg;
impl SnaptShotRegGroup for BusSnapShotReg {
    fn register_snap_shot(reg: &mut SnapshotRegistry) {
        reg.register::<BusID>();
        reg.register::<PPBusID>();
        reg.register::<BusGeo>();
        reg.register::<VBusPu>();
        reg.register::<Zone>();
        reg.register_with::<Name, NameWrapper>();
        VmLimitPerUnit::register_snap_shot(reg);
        VNominal::register_snap_shot(reg);
    }
}
#[derive(Component, Default, serde::Serialize, serde::Deserialize)]
pub struct NameWrapper(pub String);
impl From<&Name> for NameWrapper {
    fn from(value: &Name) -> Self {
        NameWrapper(value.into())
    }
}
impl From<NameWrapper> for Name {
    fn from(v: NameWrapper) -> Name {
        Name::new(v.0)
    }
}
pub mod bus_systems {

    use crate::basic::ecs::elements::NodeLookup;

    use super::*;
    /// Initializes the [`NodeLookup`] resource from all existing [`BusID`] components.
    ///
    /// Also inserts default values for [`SBusInjPu`] and [`VBusPu`] into each bus entity.
    pub fn init_node_lookup(world: &mut World) {
        super::super::topology::prepare_topology(world).expect("invalid bus topology");
        let entities: Vec<_> = world
            .resource::<NodeLookup>()
            .dense_iter()
            .map(|(_, e)| e)
            .collect();
        for entity in entities {
            world
                .entity_mut(entity)
                .insert((SBusInjPu::default(), VBusPu::default()));
        }
    }

    // Labels are refreshed by the full topology preparation pipeline. Numerical
    // systems never derive their matrix offsets from this lookup's labels.
    pub fn update_node_lookup(
        lookup: Res<NodeLookup>,
        changed: Query<(Entity, &BusID), Changed<BusID>>,
        mut removed: RemovedComponents<BusID>,
        mut events: Option<
            ResMut<Messages<crate::basic::ecs::powerflow::structure_update::FullRebuildEvent>>,
        >,
    ) {
        let dirty = removed.read().count() != 0
            || changed.iter().any(|(e, id)| lookup.get_id(e) != Some(id.0));
        if dirty {
            if let Some(events) = events.as_mut() {
                events.write(crate::basic::ecs::powerflow::structure_update::FullRebuildEvent);
            }
        }
    }
}
#[cfg(test)]
mod tests {
    use std::{env, fs::remove_file};

    use bevy_archive::prelude::{SnapshotRegistry, save_world_manifest};

    use crate::{
        basic::ecs::network::{DataOps, PowerGrid},
        io::pandapower::{Network, load_csv_zip},
    };

    use super::*;
    fn load_net() -> Network {
        let dir = env::var("CARGO_MANIFEST_DIR").unwrap();
        let folder = format!("{}/cases/IEEE118", dir);
        let name = folder.to_owned() + "/data.zip";
        let net = load_csv_zip(&name).unwrap();
        net
    }
    #[test]
    fn test_snapshot() {
        use crate::bevy_cmdbuffer::buffer::HarvardCommandBuffer;
        let net = load_net();
        let buses: Vec<BusBundle> = net.bus.iter().map(|x| x.into()).collect();
        let mut pf_net = PowerGrid::default();
        let world = pf_net.world_mut();

        let mut buffer = HarvardCommandBuffer::new();
        for b in buses {
            let e = world.spawn_empty().id();
            buffer.insert_bundle(world, e, b);
        }
        buffer.apply(world);

        let mut registry = SnapshotRegistry::default();
        BusSnapShotReg::register_snap_shot(&mut registry);
        let world = pf_net.world();
        let a = save_world_manifest(world, &registry).unwrap();
        a.to_file("test_bus.toml", None).unwrap();
        remove_file("test_bus.toml").unwrap();
    }
}
