use csv::ReaderBuilder;
use serde::Deserializer;
use serde::{Deserialize, Serialize};
use std::{fs, fs::File};
use std::{io::Read, option::Option};

use serde_json;
use serde_json::{Map, Value};

#[cfg(feature = "python")]
use pyo3::prelude::*;

/// Deserializes a string from JSON format.
fn from_str<'de, D>(deserializer: D) -> Result<Option<String>, D::Error>
where
    D: Deserializer<'de>,
{
    let val: serde_json::Value = Deserialize::deserialize(deserializer)?;
    if let serde_json::Value::Number(n) = val {
        return Ok(Some(n.to_string()));
    }
    if let serde_json::Value::String(s) = val {
        return Ok(Some(s));
    }
    Ok(None)
}

/// Represents a bus in the network.
#[derive(Default, Debug, Serialize, Deserialize, Clone)]
#[cfg_attr(feature = "python", pyclass(get_all, set_all))]
pub struct Bus {
    pub index: i64,
    pub in_service: bool,
    pub max_vm_pu: Option<f64>,
    pub min_vm_pu: Option<f64>,
    #[serde(deserialize_with = "from_str")]
    pub name: Option<String>,
    pub r#type: Option<String>, // Added underscore to avoid conflict with Rust keyword
    pub vn_kv: f64,
    #[serde(default, deserialize_with = "from_str")]
    pub zone: Option<String>,
    /// Optional pandapower 3.x GeoJSON point string (e.g. `{"coordinates":[x,y],"type":"Point"}`).
    #[serde(default, deserialize_with = "from_str")]
    pub geo: Option<String>,
}

impl Bus {
    /// Parse `(x, y)` coordinates from a pandapower 3.x GeoJSON `geo` string if present.
    pub fn geo_xy(&self) -> Option<(f64, f64)> {
        let raw = self.geo.as_deref()?.trim();
        if raw.is_empty() {
            return None;
        }
        let val: Value = serde_json::from_str(raw).ok()?;
        let coords = val
            .get("coordinates")
            .and_then(|c| c.as_array())
            .or_else(|| val.as_array())?;
        let x = coords.first()?.as_f64()?;
        let y = coords.get(1)?.as_f64()?;
        (x.is_finite() && y.is_finite()).then_some((x, y))
    }
}

/// Optional 2D bus coordinates from pandapower `bus_geodata` tables.
#[derive(Default, Debug, Serialize, Deserialize, Clone)]
#[cfg_attr(feature = "python", pyclass(get_all, set_all))]
pub struct BusGeodata {
    #[serde(default)]
    pub index: Option<i64>,
    pub x: f64,
    pub y: f64,
}

#[cfg(feature = "python")]
#[pymethods]
impl BusGeodata {
    #[new]
    #[pyo3(signature = (x=0.0, y=0.0, index=None))]
    fn new(x: f64, y: f64, index: Option<i64>) -> Self {
        Self { index, x, y }
    }
}

#[cfg(feature = "python")]
#[pymethods]
impl Bus {
    #[new]
    #[pyo3(signature = (index=0, in_service=true, max_vm_pu=None, min_vm_pu=None, name=None, r#type=None, vn_kv=110.0, zone=None, geo=None))]
    fn new(
        index: i64,
        in_service: bool,
        max_vm_pu: Option<f64>,
        min_vm_pu: Option<f64>,
        name: Option<String>,
        r#type: Option<String>,
        vn_kv: f64,
        zone: Option<String>,
        geo: Option<String>,
    ) -> Self {
        Self {
            index,
            in_service,
            max_vm_pu,
            min_vm_pu,
            name,
            r#type,
            vn_kv,
            zone,
            geo,
        }
    }
}

/// Represents a generator in the network.
#[derive(Default, Debug, Serialize, Deserialize, Clone)]
#[cfg_attr(feature = "python", pyclass(get_all, set_all))]
pub struct Gen {
    pub bus: i64,
    pub controllable: Option<bool>,
    pub in_service: bool,
    pub name: Option<String>,
    pub p_mw: f64,
    pub scaling: f64,
    pub sn_mva: Option<f64>,
    #[serde(rename = "type")]
    pub type_: Option<String>, // Added underscore to avoid conflict with Rust keyword
    pub vm_pu: f64,
    pub slack: bool,
    pub max_p_mw: f64,
    pub min_p_mw: f64,
    pub max_q_mvar: f64,
    pub min_q_mvar: f64,
    pub slack_weight: f64,
}

#[cfg(feature = "python")]
#[pymethods]
impl Gen {
    #[new]
    #[pyo3(signature = (bus=0, controllable=None, in_service=true, name=None, p_mw=0.0, scaling=1.0, sn_mva=None, type_=None, vm_pu=1.0, slack=false, max_p_mw=0.0, min_p_mw=0.0, max_q_mvar=0.0, min_q_mvar=0.0, slack_weight=0.0))]
    pub fn new(
        bus: i64,
        controllable: Option<bool>,
        in_service: bool,
        name: Option<String>,
        p_mw: f64,
        scaling: f64,
        sn_mva: Option<f64>,
        type_: Option<String>,
        vm_pu: f64,
        slack: bool,
        max_p_mw: f64,
        min_p_mw: f64,
        max_q_mvar: f64,
        min_q_mvar: f64,
        slack_weight: f64,
    ) -> Self {
        Self {
            bus,
            controllable,
            in_service,
            name,
            p_mw,
            scaling,
            sn_mva,
            type_: type_,
            vm_pu,
            slack,
            max_p_mw,
            min_p_mw,
            max_q_mvar,
            min_q_mvar,
            slack_weight,
        }
    }
}

/// Represents a load in the network.
#[derive(Default, Debug, Serialize, Deserialize, Clone)]
#[cfg_attr(feature = "python", pyclass(get_all, set_all))]
pub struct Load {
    pub bus: i64,
    #[serde(default)]
    pub const_i_percent: f64,
    #[serde(default)]
    pub const_z_percent: f64,
    pub controllable: Option<bool>,
    pub in_service: bool,
    pub name: Option<String>,
    pub p_mw: f64,
    pub q_mvar: f64,
    pub scaling: f64,
    pub sn_mva: Option<f64>,
    #[serde(rename = "type")]
    pub type_: Option<String>, // Added underscore to avoid conflict with Rust keyword
}

#[cfg(feature = "python")]
#[pymethods]
impl Load {
    #[new]
    #[pyo3(signature = (bus=0, const_i_percent=0.0, const_z_percent=0.0, controllable=None, in_service=true, name=None, p_mw=0.0, q_mvar=0.0, scaling=1.0, sn_mva=None, type_=None))]
    pub fn new(
        bus: i64,
        const_i_percent: f64,
        const_z_percent: f64,
        controllable: Option<bool>,
        in_service: bool,
        name: Option<String>,
        p_mw: f64,
        q_mvar: f64,
        scaling: f64,
        sn_mva: Option<f64>,
        type_: Option<String>,
    ) -> Self {
        Self {
            bus,
            const_i_percent,
            const_z_percent,
            controllable,
            in_service,
            name,
            p_mw,
            q_mvar,
            scaling,
            sn_mva,
            type_: type_,
        }
    }
}

/// Represents a line in the network.
#[derive(Default, Debug, Serialize, Deserialize, Clone)]
#[cfg_attr(feature = "python", pyclass(get_all, set_all))]
pub struct Line {
    /// Original table index used by line switches; legacy cases use row order.
    #[serde(default)]
    pub index: Option<i64>,
    pub c_nf_per_km: f64,
    pub df: f64,
    pub from_bus: i64,
    pub to_bus: i64,
    pub g_us_per_km: f64,
    pub in_service: bool,
    pub length_km: f64,
    pub max_i_ka: Option<f64>,
    pub max_loading_percent: Option<f64>,
    pub parallel: i32,
    pub r_ohm_per_km: f64,
    #[serde(rename = "type")]
    pub type_: Option<String>,
    pub x_ohm_per_km: f64,
    pub name: Option<String>,
    pub std_type: Option<String>,
}

#[cfg(feature = "python")]
#[pymethods]
impl Line {
    #[new]
    #[pyo3(signature = (from_bus=0, to_bus=0, length_km=1.0, r_ohm_per_km=0.1, x_ohm_per_km=0.1, c_nf_per_km=0.0, g_us_per_km=0.0, in_service=true, parallel=1, max_i_ka=None, max_loading_percent=None, type_=None, name=None, std_type=None, index=None))]
    fn new(
        from_bus: i64,
        to_bus: i64,
        length_km: f64,
        r_ohm_per_km: f64,
        x_ohm_per_km: f64,
        c_nf_per_km: f64,
        g_us_per_km: f64,
        in_service: bool,
        parallel: i32,
        max_i_ka: Option<f64>,
        max_loading_percent: Option<f64>,
        type_: Option<String>,
        name: Option<String>,
        std_type: Option<String>,
        index: Option<i64>,
    ) -> Self {
        Self {
            index,
            from_bus,
            to_bus,
            length_km,
            r_ohm_per_km,
            x_ohm_per_km,
            c_nf_per_km,
            g_us_per_km,
            in_service,
            parallel,
            max_i_ka,
            max_loading_percent,
            type_: type_,
            name,
            std_type,
            df: 1.0,
        }
    }
}

/// Represents a transformer in the network.
#[derive(Default, Debug, Serialize, Deserialize, Clone)]
#[cfg_attr(feature = "python", pyclass(get_all, set_all))]
pub struct Transformer {
    /// Original transformer table label; legacy cases use row order.
    #[serde(default)]
    pub index: Option<i64>,
    pub df: f64,
    pub hv_bus: i64,
    pub i0_percent: f64,
    pub in_service: bool,
    pub lv_bus: i64,
    pub max_loading_percent: Option<f64>,
    pub parallel: i32,
    pub pfe_kw: f64,
    pub shift_degree: f64,
    pub sn_mva: f64,
    #[serde(default)]
    pub tap_phase_shifter: bool,
    pub vn_hv_kv: f64,
    pub vn_lv_kv: f64,
    pub vk_percent: f64,
    pub vkr_percent: f64,
    pub name: Option<String>,
    pub std_type: Option<String>,
    pub tap_side: Option<String>,
    pub tap_neutral: Option<f64>,
    pub tap_max: Option<f64>,
    pub tap_pos: Option<f64>,
    pub tap_min: Option<f64>,
    pub tap_step_degree: Option<f64>,
    pub tap_step_percent: Option<f64>,
}

#[cfg(feature = "python")]
#[pymethods]
impl Transformer {
    #[new]
    #[pyo3(signature = (hv_bus=0, lv_bus=0, sn_mva=1.0, vn_hv_kv=110.0, vn_lv_kv=10.0, vk_percent=10.0, vkr_percent=0.1, pfe_kw=0.0, i0_percent=0.0, shift_degree=0.0, in_service=true, parallel=1, tap_side=None, tap_pos=None, tap_neutral=None, tap_max=None, tap_min=None, tap_step_percent=None, tap_step_degree=None, tap_phase_shifter=false, name=None, std_type=None))]
    fn new(
        hv_bus: i64,
        lv_bus: i64,
        sn_mva: f64,
        vn_hv_kv: f64,
        vn_lv_kv: f64,
        vk_percent: f64,
        vkr_percent: f64,
        pfe_kw: f64,
        i0_percent: f64,
        shift_degree: f64,
        in_service: bool,
        parallel: i32,
        tap_side: Option<String>,
        tap_pos: Option<f64>,
        tap_neutral: Option<f64>,
        tap_max: Option<f64>,
        tap_min: Option<f64>,
        tap_step_percent: Option<f64>,
        tap_step_degree: Option<f64>,
        tap_phase_shifter: bool,
        name: Option<String>,
        std_type: Option<String>,
    ) -> Self {
        Self {
            index: None,
            hv_bus,
            lv_bus,
            sn_mva,
            vn_hv_kv,
            vn_lv_kv,
            vk_percent,
            vkr_percent,
            pfe_kw,
            i0_percent,
            shift_degree,
            in_service,
            parallel,
            tap_side,
            tap_pos,
            tap_neutral,
            tap_max,
            tap_min,
            tap_step_percent,
            tap_step_degree,
            tap_phase_shifter,
            name,
            std_type,
            df: 1.0,
            max_loading_percent: None,
        }
    }
}

/// Represents an external grid in the network.
#[derive(Default, Debug, Serialize, Deserialize, Clone)]
#[cfg_attr(feature = "python", pyclass(get_all, set_all))]
pub struct ExtGrid {
    pub bus: i64,
    pub in_service: bool,
    pub va_degree: f64,
    pub vm_pu: f64,
    pub max_p_mw: Option<f64>,
    pub min_p_mw: Option<f64>,
    pub max_q_mvar: Option<f64>,
    pub min_q_mvar: Option<f64>,
    pub slack_weight: f64,
    pub name: Option<String>,
}

#[cfg(feature = "python")]
#[pymethods]
impl ExtGrid {
    #[new]
    #[pyo3(signature = (bus=0, vm_pu=1.0, va_degree=0.0, in_service=true, slack_weight=1.0, name=None))]
    fn new(
        bus: i64,
        vm_pu: f64,
        va_degree: f64,
        in_service: bool,
        slack_weight: f64,
        name: Option<String>,
    ) -> Self {
        Self {
            bus,
            vm_pu,
            va_degree,
            in_service,
            slack_weight,
            name,
            max_p_mw: None,
            min_p_mw: None,
            max_q_mvar: None,
            min_q_mvar: None,
        }
    }
}

/// Represents the data from the sgen.
#[derive(Default, Debug, Serialize, Deserialize, Clone)]
#[cfg_attr(feature = "python", pyclass(get_all, set_all))]
pub struct SGen {
    pub name: Option<String>,
    pub bus: i64,
    pub p_mw: f64,
    pub q_mvar: f64,
    pub sn_mva: Option<f64>,
    pub scaling: f64,
    pub in_service: bool,
    #[serde(rename = "type")]
    pub type_: Option<String>,
    pub current_source: bool,
    pub controllable: Option<bool>,
}

#[cfg(feature = "python")]
#[pymethods]
impl SGen {
    #[new]
    #[pyo3(signature = (bus=0, p_mw=0.0, q_mvar=0.0, in_service=true, scaling=1.0, name=None, type_=None))]
    fn new(
        bus: i64,
        p_mw: f64,
        q_mvar: f64,
        in_service: bool,
        scaling: f64,
        name: Option<String>,
        type_: Option<String>,
    ) -> Self {
        Self {
            bus,
            p_mw,
            q_mvar,
            in_service,
            scaling,
            name,
            type_: type_,
            sn_mva: None,
            current_source: false,
            controllable: None,
        }
    }
}

/// Represents a shunt in the network.
#[derive(Default, Debug, Serialize, Deserialize, Clone)]
#[cfg_attr(feature = "python", pyclass(get_all, set_all))]
pub struct Shunt {
    pub bus: i64,
    pub q_mvar: f64,
    pub p_mw: f64,
    pub vn_kv: f64,
    pub step: i32,
    pub max_step: i32,
    pub in_service: bool,
    pub name: Option<String>,
}

#[cfg(feature = "python")]
#[pymethods]
impl Shunt {
    #[new]
    #[pyo3(signature = (bus=0, p_mw=0.0, q_mvar=0.0, vn_kv=110.0, in_service=true, name=None))]
    fn new(
        bus: i64,
        p_mw: f64,
        q_mvar: f64,
        vn_kv: f64,
        in_service: bool,
        name: Option<String>,
    ) -> Self {
        Self {
            bus,
            p_mw,
            q_mvar,
            vn_kv,
            in_service,
            name,
            step: 1,
            max_step: 1,
        }
    }
}

#[derive(Debug, Default, PartialEq, Serialize, Deserialize, Clone)]
#[cfg_attr(feature = "python", pyclass(eq, eq_int))]
pub enum SwitchType {
    #[serde(rename = "l")]
    SwitchBusLine,
    #[serde(rename = "t")]
    SwitchBusTransformer,
    #[serde(rename = "t3")]
    SwitchBusTransformer3w,
    #[serde(rename = "b")]
    #[default]
    SwitchTwoBuses,
    Unknown,
}

/// Represents a switch in the network.
#[derive(Default, Debug, Serialize, Deserialize, Clone)]
#[cfg_attr(feature = "python", pyclass(get_all, set_all))]
pub struct Switch {
    pub bus: i64,
    pub element: i64,
    pub et: SwitchType,
    #[serde(rename = "type")]
    pub type_: Option<String>,
    pub closed: bool,
    pub name: Option<String>,
    pub z_ohm: f64,
}

#[cfg(feature = "python")]
#[pymethods]
impl Switch {
    #[new]
    #[pyo3(signature = (bus=0, element=0, et=SwitchType::SwitchTwoBuses, closed=true, name=None))]
    fn new(bus: i64, element: i64, et: SwitchType, closed: bool, name: Option<String>) -> Self {
        Self {
            bus,
            element,
            et,
            closed,
            name,
            type_: None,
            z_ohm: 0.0,
        }
    }
}

impl From<&str> for SwitchType {
    fn from(s: &str) -> SwitchType {
        match s {
            "l" => SwitchType::SwitchBusLine,
            "t" => SwitchType::SwitchBusTransformer,
            "t3" => SwitchType::SwitchBusTransformer3w,
            "b" => SwitchType::SwitchTwoBuses,
            _ => SwitchType::Unknown,
        }
    }
}

/// Represents a pandapower `impedance` element (symmetric or asymmetric per-unit branch).
#[derive(Default, Debug, Serialize, Deserialize, Clone)]
#[cfg_attr(feature = "python", pyclass(get_all, set_all))]
pub struct Impedance {
    #[serde(default)]
    pub index: Option<i64>,
    #[serde(default, deserialize_with = "from_str")]
    pub name: Option<String>,
    pub from_bus: i64,
    pub to_bus: i64,
    pub rft_pu: f64,
    pub xft_pu: f64,
    pub rtf_pu: f64,
    pub xtf_pu: f64,
    #[serde(default)]
    pub gf_pu: Option<f64>,
    #[serde(default)]
    pub bf_pu: Option<f64>,
    #[serde(default)]
    pub gt_pu: Option<f64>,
    #[serde(default)]
    pub bt_pu: Option<f64>,
    pub sn_mva: f64,
    pub in_service: bool,
}

/// Represents a network.
#[derive(Debug, Serialize, Deserialize, Clone)]
#[cfg_attr(feature = "python", pyclass(get_all, set_all))]
pub struct Network {
    pub r#gen: Option<Vec<Gen>>,
    pub bus: Vec<Bus>,
    pub load: Option<Vec<Load>>,
    pub line: Option<Vec<Line>>,
    #[serde(default)]
    pub impedance: Option<Vec<Impedance>>,
    pub trafo: Option<Vec<Transformer>>,
    pub shunt: Option<Vec<Shunt>>,
    pub ext_grid: Option<Vec<ExtGrid>>,
    pub sgen: Option<Vec<SGen>>,
    pub switch: Option<Vec<Switch>>,
    #[serde(default)]
    pub bus_geodata: Option<Vec<BusGeodata>>,
    pub f_hz: f64,
    pub sn_mva: f64,
}

pub trait ToCSV {
    fn save_csv(&self) -> Result<(), &'static str>;
}

impl ToCSV for Network {
    fn save_csv(&self) -> Result<(), &'static str> {
        todo!()
    }
}

impl Default for Network {
    fn default() -> Self {
        Self {
            r#gen: None,
            bus: Vec::new(),
            load: None,
            line: None,
            impedance: None,
            trafo: None,
            shunt: None,
            ext_grid: None,
            sgen: None,
            switch: None,
            bus_geodata: None,
            f_hz: 60.0,
            sn_mva: 100.0,
        }
    }
}

/// Loads a pandapower CSV file into a vector of the specified type.
fn load_pandapower_csv<T: for<'de> Deserialize<'de>>(name: &str) -> Option<Vec<T>> {
    let file = read_csv(&name);
    if file.is_err() {
        return None;
    }
    let file = file.unwrap();
    let mut rdr = ReaderBuilder::new().from_reader(file.as_bytes());
    let mut records: Vec<T> = Vec::new();
    let headers = rdr.headers().unwrap().to_owned();
    for (_idx, i) in rdr.records().enumerate() {
        let record = i.unwrap();
        records.push(record.deserialize(Some(&headers)).unwrap());
    }
    Some(records)
}

/// Reads a CSV file and replaces "True"/"False" with "true"/"false".
fn read_csv(name: &str) -> Result<String, std::io::Error> {
    let mut file = File::open(name)?;
    let mut buffer = String::new();
    file.read_to_string(&mut buffer)?;
    let file = buffer.replace("True", "true").replace("False", "false");
    Ok(file)
}

/// Reads a CSV file from the given map and deserializes it into a vector of the specified type.
fn csv_from_map<T: for<'de> Deserialize<'de>>(
    map: &std::collections::HashMap<String, String>,
    key: &str,
) -> Option<Vec<T>> {
    if !map.contains_key(key) {
        return None;
    }
    let s = map
        .get(key)
        .unwrap()
        .replace("True", "true")
        .replace("False", "false");
    let mut rdr = ReaderBuilder::new().from_reader(s.as_bytes());
    let mut records: Vec<T> = Vec::new();
    let headers = rdr.headers().unwrap().to_owned();
    for (_idx, i) in rdr.records().enumerate() {
        let record = i.unwrap();
        records.push(record.deserialize(Some(&headers)).unwrap());
    }
    if records.is_empty() {
        return None;
    }
    Some(records)
}

/// Macro to read network data from a CSV file.
macro_rules! read_csv_network {
    ($net:ident, $map:ident, { $($field:ident: $file:expr),* $(,)? }) => {
        $(
            $net.$field = csv_from_map(&$map, $file);
        )*
    };
}

/// Macro to read network data from a CSV file.
macro_rules! read_csv_network_folder {
    ($net:ident,  { $($field:ident: $file:expr),* $(,)? }) => {
        $(
            $net.$field = load_pandapower_csv($file);
        )*
    };
}

/// Macro to read network data from a json key.
macro_rules! read_json_network {
    ($net:ident, $map:ident, { $($field:ident: $file:expr),* $(,)? }) => {
        $(
            $net.$field = load_pandapower_element_json(&$map, $file);
        )*
    };
}

/// Loads a CSV folder into a Network structure.
pub fn load_csv_folder(folder: &str) -> Network {
    let bus = folder.to_owned() + "/bus.csv";
    let r#gen = folder.to_owned() + "/gen.csv";
    let line = folder.to_owned() + "/line.csv";
    let impedance = folder.to_owned() + "/impedance.csv";
    let shunt = folder.to_owned() + "/shunt.csv";
    let trafo = folder.to_owned() + "/trafo.csv";
    let extgrid = folder.to_owned() + "/ext_grid.csv";
    let load = folder.to_owned() + "/load.csv";
    let sgen = folder.to_owned() + "/sgen.csv";
    let switch = folder.to_owned() + "/switch.csv";
    let bus_geodata = folder.to_owned() + "/bus_geodata.csv";
    let mut net = Network::default();
    net.bus = load_pandapower_csv(&bus).unwrap();
    read_csv_network_folder!(net,  {
        r#gen: &r#gen,
        line: &line,
        impedance: &impedance,
        shunt: &shunt,
        trafo: &trafo,
        ext_grid: &extgrid,
        load: &load,
        sgen:&sgen,
        switch: &switch,
        bus_geodata: &bus_geodata
    });
    net
}

/// Loads a network from a ZIP file containing CSV files.
pub fn load_csv_zip(name: &str) -> Result<Network, std::io::Error> {
    let f = File::open(name)?;
    let mut zip = zip::ZipArchive::new(f)?;
    let mut map = std::collections::HashMap::new();
    for i in 0..zip.len() {
        let mut file = zip.by_index(i).unwrap();

        if file.is_file() {
            let mut s = String::with_capacity(file.size() as usize);
            file.read_to_string(&mut s).unwrap();
            map.insert(file.name().to_owned(), s);
        }
    }

    let mut net = Network::default();
    net.bus = csv_from_map(&map, "bus.csv").unwrap();
    read_csv_network!(net, map, {
        r#gen: "gen.csv",
        line: "line.csv",
        impedance: "impedance.csv",
        shunt: "shunt.csv",
        trafo: "trafo.csv",
        ext_grid: "ext_grid.csv",
        load: "load.csv",
        sgen:"sgen.csv",
        switch:"switch.csv",
        bus_geodata:"bus_geodata.csv"
    });
    Ok(net)
}

fn load_json_from_str(file_content: &str) -> Result<Map<String, Value>, std::io::Error> {
    let parsed: Value = serde_json::from_str(&file_content)?;
    let obj: Map<String, Value> = parsed.as_object().unwrap().clone();
    Ok(obj)
}

fn load_json(file_path: &str) -> Result<Map<String, Value>, std::io::Error> {
    let file_content =
        fs::read_to_string(file_path).expect(format!("Error reading file network file").as_str());
    let obj = load_json_from_str(&file_content);
    obj
}

fn load_pandapower_element_json<T: serde::de::DeserializeOwned>(
    object: &Map<String, Value>,
    key: &str,
) -> Option<Vec<T>> {
    let element = object
        .get(key)
        .and_then(|v| v.as_object())
        .and_then(|v| v.get("_object"));
    if element.is_none() {
        return None;
    }
    let mut elements = Vec::new();
    let element = element.unwrap();
    let map = load_json_from_str(element.as_str().unwrap()).unwrap();

    let headers = map
        .get("columns")
        .and_then(|v| v.as_array())
        .unwrap()
        .to_owned();

    let rows = map.get("data").and_then(|v| v.as_array()).unwrap();

    const INT_COLS: &[&str] = &[
        "step", "max_step", "parallel", "bus", "from_bus", "to_bus", "hv_bus", "lv_bus",
    ];
    let row_indices = map.get("index").and_then(|v| v.as_array());
    for (row_pos, row) in rows.iter().enumerate() {
        let obj: Map<String, Value> = Map::new();
        let mut obj: Map<String, Value> =
            headers
                .iter()
                .zip(row.as_array().unwrap().iter())
                .fold(obj, |mut acc, (k, v)| {
                    let key = k.as_str().unwrap();
                    let value = if INT_COLS.contains(&key)
                        && let Some(f) = v.as_f64()
                        && f.is_finite()
                        && f.fract() == 0.0
                    {
                        Value::Number(serde_json::Number::from(f as i64))
                    } else {
                        v.to_owned()
                    };
                    acc.insert(key.to_string(), value);
                    acc
                });

        let df_index = row_indices
            .and_then(|arr| arr.get(row_pos))
            .and_then(|v| {
                v.as_i64()
                    .or_else(|| {
                        v.as_f64()
                            .filter(|f| f.is_finite() && f.fract() == 0.0)
                            .map(|f| f as i64)
                    })
                    .or_else(|| v.as_str().and_then(|s| s.parse::<i64>().ok()))
            })
            .unwrap_or(row_pos as i64);
        obj.insert(
            "index".to_string(),
            Value::Number(serde_json::Number::from(df_index)),
        );

        let elem: T = serde_json::from_value(obj.clone().into()).unwrap();
        elements.push(elem);
    }

    return Some(elements);
}

pub fn load_pandapower_json(file_path: &str) -> Network {
    let map: Map<String, Value> = load_json(file_path).unwrap();
    load_pandapower_json_obj(&map)
}

pub fn load_pandapower_json_obj(json: &Map<String, Value>) -> Network {
    let object: &Map<String, Value> = json.get("_object").and_then(|v| v.as_object()).unwrap();

    let mut net = Network::default();
    if let Some(sn) = object.get("sn_mva").and_then(|v| v.as_f64())
        && sn.is_finite()
        && sn > 0.0
    {
        net.sn_mva = sn;
    }
    if let Some(f_hz) = object.get("f_hz").and_then(|v| v.as_f64())
        && f_hz.is_finite()
        && f_hz > 0.0
    {
        net.f_hz = f_hz;
    }
    net.bus = load_pandapower_element_json(object, "bus").unwrap();
    read_json_network!(net, object, {
        r#gen: "gen",
        line: "line",
        impedance: "impedance",
        shunt: "shunt",
        trafo: "trafo",
        ext_grid: "ext_grid",
        load: "load",
        sgen:"sgen",
        switch:"switch",
        bus_geodata:"bus_geodata"
    });

    return net;
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::env;

    #[test]
    fn test_bus_zone_strings_and_legacy_numbers() {
        for (zone, expected) in [
            (serde_json::json!("CIGRE_MV"), Some("CIGRE_MV")),
            (serde_json::json!(7), Some("7")),
            (serde_json::json!(2.5), Some("2.5")),
            (serde_json::Value::Null, None),
        ] {
            let mut value = serde_json::to_value(Bus::default()).unwrap();
            value["zone"] = zone;
            let bus: Bus = serde_json::from_value(value).unwrap();
            assert_eq!(bus.zone.as_deref(), expected);
            let bundle: crate::basic::ecs::elements::BusBundle = (&bus).into();
            assert_eq!(bundle.zone.0, expected.unwrap_or_default());
            let serialized = serde_json::to_value(&bus).unwrap();
            assert_eq!(serialized["zone"], serde_json::json!(expected));
        }
        let mut value = serde_json::to_value(Bus::default()).unwrap();
        value.as_object_mut().unwrap().remove("zone");
        assert_eq!(serde_json::from_value::<Bus>(value).unwrap().zone, None);
    }

    #[test]
    fn test_legacy_load_csv_defaults_missing_voltage_dependent_percentages() {
        let csv = "bus,in_service,p_mw,q_mvar,scaling\n3,true,12.0,4.0,1.0\n";
        let mut map = std::collections::HashMap::new();
        map.insert("load.csv".to_owned(), csv.to_owned());

        let loads: Vec<Load> = csv_from_map(&map, "load.csv").unwrap();

        assert_eq!(loads.len(), 1);
        assert_eq!(loads[0].bus, 3);
        assert_eq!(loads[0].const_i_percent, 0.0);
        assert_eq!(loads[0].const_z_percent, 0.0);
    }

    #[test]
    fn test_load_json() -> () {
        let dir = env::var("CARGO_MANIFEST_DIR").unwrap();
        let folder = format!("{}/cases", dir);
        let filepath: String = folder.to_owned() + "/networks.json";
        let net = load_pandapower_json(&filepath);
        net.r#gen.unwrap();
    }

    #[test]
    fn test_load_csv() -> () {
        let dir = env::var("CARGO_MANIFEST_DIR").unwrap();
        let folder = format!("{}/cases/IEEE118", dir);
        let name = folder.to_owned() + "/bus.csv";
        let file = read_csv(&name).unwrap();
        let mut rdr = ReaderBuilder::new().from_reader(file.as_bytes());
        for result in rdr.deserialize() {
            let record: Bus = result.unwrap();
            println!("{:?}", record);
        }
    }

    #[test]
    fn load_csv_all() -> () {
        let dir = env::var("CARGO_MANIFEST_DIR").unwrap();
        let folder = format!("{}/cases/IEEE118", dir);
        let mut net = load_csv_folder(&folder);
        net.f_hz = 60.0;
        net.sn_mva = 100.0;
    }
    #[test]
    fn test_load_csv_zip() -> () {
        let dir = env::var("CARGO_MANIFEST_DIR").unwrap();
        let folder = format!("{}/cases/IEEE118", dir);
        let name = folder.to_owned() + "/data.zip";
        let _net = load_csv_zip(&name).unwrap();
    }

    #[test]
    fn test_pandapower_json_preserves_dataframe_index_sn_mva_and_f_hz() {
        let bus_table = serde_json::json!({
            "columns": ["name", "vn_kv", "type", "zone", "in_service"],
            "index": [0, 1, 10, 100],
            "data": [
                ["B0", 110.0, "b", null, true],
                ["B1", 110.0, "b", null, true],
                ["B10", 110.0, "b", null, true],
                ["B100", 110.0, "b", null, true]
            ]
        })
        .to_string();
        let json = serde_json::json!({
            "_object": {
                "sn_mva": 50.0,
                "f_hz": 50.0,
                "bus": { "_object": bus_table }
            }
        });
        let net = load_pandapower_json_obj(json.as_object().unwrap());
        assert_eq!(net.sn_mva, 50.0);
        assert_eq!(net.f_hz, 50.0);
        let ids: Vec<i64> = net.bus.iter().map(|b| b.index).collect();
        assert_eq!(ids, vec![0, 1, 10, 100]);
    }
}
