//! Strongly-typed PSS/E v33 `.raw` parser and direct ECS loader.
//!
//! Parses PSS/E v33 power-flow data (buses, loads, fixed/switched shunts,
//! generators with native `IREG`/`RMPCT` remote voltage control, transmission
//! branches, and 2-winding / 3-winding transformers including negative-reactance
//! star-point equivalents) directly into RustPower's native first-class ECS
//! elements ([`PiBranch`], [`Trafo3W`] + [`Port3Bus`]) without ghost
//! `Port4MatPatch` hacks or fake global `Star_*` buses.

use std::collections::HashMap;
use std::fs;
use std::marker::PhantomData;
use std::path::Path;

use bevy_ecs::name::Name;
use bevy_ecs::prelude::*;
use nalgebra::DVector;
use num_complex::Complex64;

use crate::basic::ecs::elements::PFCommonData;
use crate::basic::ecs::elements::bus::*;
use crate::basic::ecs::elements::generator::*;
use crate::basic::ecs::elements::line::{FromBus, ToBus};
use crate::basic::ecs::elements::load::*;
use crate::basic::ecs::elements::pi_branch::PiBranch;
use crate::basic::ecs::elements::shunt::*;
use crate::basic::ecs::elements::trafo3w::{Port3Bus, Trafo3W};
use crate::basic::ecs::elements::units::{KV, Pair};
use crate::basic::ecs::network::{DataOps, PowerGrid};
use crate::bevy_cmdbuffer::buffer::HarvardCommandBuffer;
use crate::kron_ecs::v2_model::ElementId;
use crate::qlim::model::RemoteVoltageGroups;
use crate::qlim::{RemoteVoltageGroup, RemoteVoltageMember};

/// Parsed PSS/E v33 bus record.
#[derive(Debug, Clone)]
pub struct PsseBus {
    pub id: i64,
    pub name: String,
    pub base_kv: f64,
    /// Bus type code: 1 = PQ, 2 = PV, 3 = Slack, 4 = Isolated.
    pub ide: i32,
    pub zone: i32,
    pub vm_pu: f64,
    pub va_deg: f64,
    pub vmax_pu: f64,
    pub vmin_pu: f64,
}

/// Parsed PSS/E v33 load record.
#[derive(Debug, Clone)]
pub struct PsseLoad {
    pub bus: i64,
    pub id: String,
    pub status: i32,
    pub pl_mw: f64,
    pub ql_mvar: f64,
    pub ip_mw: f64,
    pub iq_mvar: f64,
    pub yp_mw: f64,
    pub yq_mvar: f64,
}

/// Parsed PSS/E v33 fixed shunt record (MW / Mvar at V = 1.0 p.u.; B > 0 is capacitive).
#[derive(Debug, Clone)]
pub struct PsseFixedShunt {
    pub bus: i64,
    pub id: String,
    pub status: i32,
    pub gl_mw: f64,
    pub bl_mvar: f64,
}

/// Parsed PSS/E v33 switched shunt record (uses initial susceptance `binit_mvar`).
#[derive(Debug, Clone)]
pub struct PsseSwitchedShunt {
    pub bus: i64,
    pub status: i32,
    pub binit_mvar: f64,
}

/// Parsed PSS/E v33 generator record (retains native `ireg` and `rmpct` for RVC).
#[derive(Debug, Clone)]
pub struct PsseGenerator {
    pub bus: i64,
    pub id: String,
    pub pg_mw: f64,
    pub qg_mvar: f64,
    pub qt_mvar: f64,
    pub qb_mvar: f64,
    pub vs_pu: f64,
    pub ireg: i64,
    pub mbase_mva: f64,
    pub status: i32,
    pub rmpct: f64,
    pub pt_mw: f64,
    pub pb_mw: f64,
}

/// Parsed PSS/E v33 AC branch (transmission line) record in system per-unit.
#[derive(Debug, Clone)]
pub struct PsseBranch {
    pub from_bus: i64,
    pub to_bus: i64,
    pub ckt: String,
    pub r_pu: f64,
    pub x_pu: f64,
    pub b_pu: f64,
    pub rate_a_mva: f64,
    pub rate_b_mva: f64,
    pub rate_c_mva: f64,
    pub gi_pu: f64,
    pub bi_pu: f64,
    pub gj_pu: f64,
    pub bj_pu: f64,
    pub status: i32,
}

/// Parsed PSS/E v33 2-winding or 3-winding transformer record.
#[derive(Debug, Clone)]
pub struct PsseTransformer {
    pub i: i64,
    pub j: i64,
    /// `0` for 2-winding; nonzero third bus ID for 3-winding.
    pub k: i64,
    pub ckt: String,
    pub cw: i32,
    pub cz: i32,
    pub cm: i32,
    pub mag1: f64,
    pub mag2: f64,
    pub status: i32,
    // Winding impedances
    pub r12: f64,
    pub x12: f64,
    pub sbase12: f64,
    pub r23: f64,
    pub x23: f64,
    pub sbase23: f64,
    pub r31: f64,
    pub x31: f64,
    pub sbase31: f64,
    pub vmstar: f64,
    pub anstar: f64,
    // Winding tap ratios, phase shifts, and thermal ratings (MVA)
    pub windv1: f64,
    pub nomv1: f64,
    pub ang1: f64,
    pub rata1_mva: f64,
    pub ratb1_mva: f64,
    pub ratc1_mva: f64,
    pub windv2: f64,
    pub nomv2: f64,
    pub ang2: f64,
    pub rata2_mva: f64,
    pub ratb2_mva: f64,
    pub ratc2_mva: f64,
    pub windv3: f64,
    pub nomv3: f64,
    pub ang3: f64,
    pub rata3_mva: f64,
    pub ratb3_mva: f64,
    pub ratc3_mva: f64,
}

/// Complete strongly-typed PSS/E v33 power-flow dataset.
#[derive(Debug, Clone)]
pub struct PsseRawCase {
    pub sbase_mva: f64,
    pub f_hz: f64,
    pub rev: i32,
    pub buses: Vec<PsseBus>,
    pub loads: Vec<PsseLoad>,
    pub fixed_shunts: Vec<PsseFixedShunt>,
    pub generators: Vec<PsseGenerator>,
    pub branches: Vec<PsseBranch>,
    pub transformers: Vec<PsseTransformer>,
    pub switched_shunts: Vec<PsseSwitchedShunt>,
}

/// Metadata returned when loading a [`PsseRawCase`] directly into an ECS [`World`].
#[derive(Debug, Clone)]
pub struct PsseLoadSummary {
    /// Original PSS/E bus ID -> dense 0-based ECS `BusID` mapping.
    pub bus_id_map: HashMap<i64, usize>,
    /// Number of total physical ECS buses loaded from the PSS/E case.
    pub total_buses: usize,
    /// Number of synthetic 3-winding star-point buses spawned (always `0`; `Trafo3W` eliminates
    /// its internal star point algebraically via exact 3x3 linear Schur condensation).
    pub star_buses: usize,
    /// Initial complex voltage vector (indexed by dense ECS `BusID`) from PSS/E `VM/VA`.
    pub v_init: DVector<Complex64>,
    /// Native `IREG`/`RMPCT` remote voltage control groups targeting PQ buses.
    pub remote_groups: Vec<RemoteVoltageGroup>,
}

/// Split a PSS/E CSV line respecting single-quoted string literals and stripping trailing `/ comment`.
fn split_psse_fields(line: &str) -> Vec<String> {
    let mut fields = Vec::new();
    let mut cur = String::new();
    let mut in_quote = false;
    let chars = line.chars().peekable();
    for ch in chars {
        match ch {
            '\'' => {
                in_quote = !in_quote;
            }
            '/' if !in_quote => {
                break;
            }
            ',' if !in_quote => {
                fields.push(cur.trim().to_string());
                cur.clear();
            }
            _ => cur.push(ch),
        }
    }
    let tail = cur.trim();
    if !tail.is_empty() || !fields.is_empty() {
        fields.push(tail.to_string());
    }
    fields
}

#[inline]
fn pf(fields: &[String], idx: usize, default: f64) -> f64 {
    fields
        .get(idx)
        .and_then(|s| {
            if s.is_empty() {
                None
            } else {
                s.parse::<f64>().ok()
            }
        })
        .unwrap_or(default)
}

#[inline]
fn pi(fields: &[String], idx: usize, default: i32) -> i32 {
    fields
        .get(idx)
        .and_then(|s| {
            if s.is_empty() {
                None
            } else {
                s.parse::<i32>().ok()
            }
        })
        .unwrap_or(default)
}

#[inline]
fn pi64(fields: &[String], idx: usize, default: i64) -> i64 {
    fields
        .get(idx)
        .and_then(|s| {
            if s.is_empty() {
                None
            } else {
                s.parse::<i64>().ok()
            }
        })
        .unwrap_or(default)
}

#[inline]
fn ps(fields: &[String], idx: usize) -> String {
    fields.get(idx).cloned().unwrap_or_default()
}

fn is_section_end(line: &str) -> bool {
    let t = line.trim();
    if t == "0" || t == "Q" {
        return true;
    }
    if let Some(rest) = t.strip_prefix('0') {
        let r = rest.trim_start();
        if r.starts_with('/') || r.starts_with(',') || r.is_empty() {
            // Make sure it's not a bus/record starting with 0 like `0, 100.0` (only header does that)
            return r.starts_with('/') || r.is_empty();
        }
    }
    false
}

impl PsseRawCase {
    /// Read and parse a PSS/E v33 `.raw` file from disk (lossy Latin-1 decoding).
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, String> {
        let bytes = fs::read(path.as_ref())
            .map_err(|e| format!("failed to read {}: {e}", path.as_ref().display()))?;
        let text: String = bytes.into_iter().map(|b| b as char).collect();
        Self::parse_str(&text)
    }

    /// Parse PSS/E v33 `.raw` text into strongly-typed structs.
    pub fn parse_str(text: &str) -> Result<Self, String> {
        let lines: Vec<&str> = text.lines().collect();
        if lines.len() < 4 {
            return Err("PSS/E .raw file too short".into());
        }
        // Line 0: IC, SBASE, REV, XFRRAT, NXFRAT, BASFRQ
        let hdr = split_psse_fields(lines[0]);
        let sbase_mva = pf(&hdr, 1, 100.0);
        let rev = pi(&hdr, 2, 33);
        let f_hz = pf(&hdr, 5, 60.0);

        // Skip 2 title lines (lines[1], lines[2])
        let mut cursor = 3usize;
        let mut buses = Vec::new();
        let mut loads = Vec::new();
        let mut fixed_shunts = Vec::new();
        let mut generators = Vec::new();
        let mut branches = Vec::new();
        let mut transformers = Vec::new();
        let mut switched_shunts = Vec::new();

        // Section 1: BUS DATA
        while cursor < lines.len() {
            let line = lines[cursor];
            cursor += 1;
            if is_section_end(line) {
                break;
            }
            if line.trim().is_empty() {
                continue;
            }
            let f = split_psse_fields(line);
            if f.len() < 9 {
                continue;
            }
            buses.push(PsseBus {
                id: pi64(&f, 0, 0),
                name: ps(&f, 1),
                base_kv: pf(&f, 2, 100.0),
                ide: pi(&f, 3, 1),
                zone: pi(&f, 5, 1),
                vm_pu: pf(&f, 7, 1.0),
                va_deg: pf(&f, 8, 0.0),
                vmax_pu: pf(&f, 9, 1.1),
                vmin_pu: pf(&f, 10, 0.9),
            });
        }

        // Section 2: LOAD DATA
        while cursor < lines.len() {
            let line = lines[cursor];
            cursor += 1;
            if is_section_end(line) {
                break;
            }
            if line.trim().is_empty() {
                continue;
            }
            let f = split_psse_fields(line);
            if f.len() < 7 {
                continue;
            }
            loads.push(PsseLoad {
                bus: pi64(&f, 0, 0),
                id: ps(&f, 1),
                status: pi(&f, 2, 1),
                pl_mw: pf(&f, 5, 0.0),
                ql_mvar: pf(&f, 6, 0.0),
                ip_mw: pf(&f, 7, 0.0),
                iq_mvar: pf(&f, 8, 0.0),
                yp_mw: pf(&f, 9, 0.0),
                yq_mvar: pf(&f, 10, 0.0),
            });
        }

        // Section 3: FIXED SHUNT DATA
        while cursor < lines.len() {
            let line = lines[cursor];
            cursor += 1;
            if is_section_end(line) {
                break;
            }
            if line.trim().is_empty() {
                continue;
            }
            let f = split_psse_fields(line);
            if f.len() < 5 {
                continue;
            }
            fixed_shunts.push(PsseFixedShunt {
                bus: pi64(&f, 0, 0),
                id: ps(&f, 1),
                status: pi(&f, 2, 1),
                gl_mw: pf(&f, 3, 0.0),
                bl_mvar: pf(&f, 4, 0.0),
            });
        }

        // Section 4: GENERATOR DATA
        while cursor < lines.len() {
            let line = lines[cursor];
            cursor += 1;
            if is_section_end(line) {
                break;
            }
            if line.trim().is_empty() {
                continue;
            }
            let f = split_psse_fields(line);
            if f.len() < 15 {
                continue;
            }
            generators.push(PsseGenerator {
                bus: pi64(&f, 0, 0),
                id: ps(&f, 1),
                pg_mw: pf(&f, 2, 0.0),
                qg_mvar: pf(&f, 3, 0.0),
                qt_mvar: pf(&f, 4, 9999.0),
                qb_mvar: pf(&f, 5, -9999.0),
                vs_pu: pf(&f, 6, 1.0),
                ireg: pi64(&f, 7, 0),
                mbase_mva: pf(&f, 8, sbase_mva),
                status: pi(&f, 14, 1),
                rmpct: pf(&f, 15, 100.0),
                pt_mw: pf(&f, 16, 9999.0),
                pb_mw: pf(&f, 17, -9999.0),
            });
        }

        // Section 5: BRANCH DATA
        while cursor < lines.len() {
            let line = lines[cursor];
            cursor += 1;
            if is_section_end(line) {
                break;
            }
            if line.trim().is_empty() {
                continue;
            }
            let f = split_psse_fields(line);
            if f.len() < 14 {
                continue;
            }
            branches.push(PsseBranch {
                from_bus: pi64(&f, 0, 0),
                to_bus: pi64(&f, 1, 0),
                ckt: ps(&f, 2),
                r_pu: pf(&f, 3, 0.0),
                x_pu: pf(&f, 4, 0.0),
                b_pu: pf(&f, 5, 0.0),
                rate_a_mva: pf(&f, 6, 0.0),
                rate_b_mva: pf(&f, 7, 0.0),
                rate_c_mva: pf(&f, 8, 0.0),
                gi_pu: pf(&f, 9, 0.0),
                bi_pu: pf(&f, 10, 0.0),
                gj_pu: pf(&f, 11, 0.0),
                bj_pu: pf(&f, 12, 0.0),
                status: pi(&f, 13, 1),
            });
        }

        // Section 6: TRANSFORMER DATA (4 lines for 2W when k==0, 5 lines for 3W when k!=0)
        while cursor < lines.len() {
            let line1 = lines[cursor];
            cursor += 1;
            if is_section_end(line1) {
                break;
            }
            if line1.trim().is_empty() {
                continue;
            }
            let f1 = split_psse_fields(line1);
            if f1.len() < 12 {
                continue;
            }
            let i = pi64(&f1, 0, 0);
            let j = pi64(&f1, 1, 0);
            let k = pi64(&f1, 2, 0);
            let is_3w = k != 0;
            let needed = if is_3w { 4 } else { 3 };
            if cursor + needed > lines.len() {
                break;
            }
            let f2 = split_psse_fields(lines[cursor]);
            let f3 = split_psse_fields(lines[cursor + 1]);
            let f4 = split_psse_fields(lines[cursor + 2]);
            let f5 = if is_3w {
                Some(split_psse_fields(lines[cursor + 3]))
            } else {
                None
            };
            cursor += needed;

            transformers.push(PsseTransformer {
                i,
                j,
                k,
                ckt: ps(&f1, 3),
                cw: pi(&f1, 4, 1),
                cz: pi(&f1, 5, 1),
                cm: pi(&f1, 6, 1),
                mag1: pf(&f1, 7, 0.0),
                mag2: pf(&f1, 8, 0.0),
                status: pi(&f1, 11, 1),
                r12: pf(&f2, 0, 0.0),
                x12: pf(&f2, 1, 0.0),
                sbase12: pf(&f2, 2, sbase_mva),
                r23: if is_3w { pf(&f2, 3, 0.0) } else { 0.0 },
                x23: if is_3w { pf(&f2, 4, 0.0) } else { 0.0 },
                sbase23: if is_3w {
                    pf(&f2, 5, sbase_mva)
                } else {
                    sbase_mva
                },
                r31: if is_3w { pf(&f2, 6, 0.0) } else { 0.0 },
                x31: if is_3w { pf(&f2, 7, 0.0) } else { 0.0 },
                sbase31: if is_3w {
                    pf(&f2, 8, sbase_mva)
                } else {
                    sbase_mva
                },
                vmstar: if is_3w { pf(&f2, 9, 1.0) } else { 1.0 },
                anstar: if is_3w { pf(&f2, 10, 0.0) } else { 0.0 },
                windv1: pf(&f3, 0, 1.0),
                nomv1: pf(&f3, 1, 0.0),
                ang1: pf(&f3, 2, 0.0),
                rata1_mva: pf(&f3, 3, 0.0),
                ratb1_mva: pf(&f3, 4, 0.0),
                ratc1_mva: pf(&f3, 5, 0.0),
                windv2: pf(&f4, 0, 1.0),
                nomv2: pf(&f4, 1, 0.0),
                ang2: if is_3w { pf(&f4, 2, 0.0) } else { 0.0 },
                rata2_mva: if is_3w { pf(&f4, 3, 0.0) } else { 0.0 },
                ratb2_mva: if is_3w { pf(&f4, 4, 0.0) } else { 0.0 },
                ratc2_mva: if is_3w { pf(&f4, 5, 0.0) } else { 0.0 },
                windv3: f5.as_ref().map_or(1.0, |v| pf(v, 0, 1.0)),
                nomv3: f5.as_ref().map_or(0.0, |v| pf(v, 1, 0.0)),
                ang3: f5.as_ref().map_or(0.0, |v| pf(v, 2, 0.0)),
                rata3_mva: f5.as_ref().map_or(0.0, |v| pf(v, 3, 0.0)),
                ratb3_mva: f5.as_ref().map_or(0.0, |v| pf(v, 4, 0.0)),
                ratc3_mva: f5.as_ref().map_or(0.0, |v| pf(v, 5, 0.0)),
            });
        }

        // Skip intermediate sections (Area, 2T-DC, VSC-DC, ImpCorr, MT-DC, MultiSec, Zone, InterArea, Owner, FACTS)
        // by scanning directly for `BEGIN SWITCHED SHUNT DATA` if present.
        let mut found_sw = false;
        while cursor < lines.len() {
            let line = lines[cursor];
            cursor += 1;
            if line
                .to_ascii_uppercase()
                .contains("BEGIN SWITCHED SHUNT DATA")
            {
                found_sw = true;
                break;
            }
        }
        if found_sw {
            while cursor < lines.len() {
                let line = lines[cursor];
                cursor += 1;
                if is_section_end(line) {
                    break;
                }
                if line.trim().is_empty() {
                    continue;
                }
                let f = split_psse_fields(line);
                if f.len() < 10 {
                    continue;
                }
                switched_shunts.push(PsseSwitchedShunt {
                    bus: pi64(&f, 0, 0),
                    status: pi(&f, 3, 1),
                    binit_mvar: pf(&f, 9, 0.0),
                });
            }
        }

        Ok(Self {
            sbase_mva,
            f_hz,
            rev,
            buses,
            loads,
            fixed_shunts,
            generators,
            branches,
            transformers,
            switched_shunts,
        })
    }
}

#[inline]
fn psse_tap_ratio(cw: i32, windv: f64, bus_base_kv: f64, nomv: f64) -> f64 {
    let r = match cw {
        2 => {
            if bus_base_kv > 0.0 {
                windv / bus_base_kv
            } else {
                1.0
            }
        }
        3 => {
            let nv = if nomv > 0.0 { nomv } else { bus_base_kv };
            if bus_base_kv > 0.0 {
                windv * nv / bus_base_kv
            } else {
                windv
            }
        }
        _ => windv,
    };
    if r.abs() < 1e-12 { 1.0 } else { r }
}

#[inline]
fn psse_z_to_sys_pu(cz: i32, r: f64, x: f64, sbase_wdg: f64, sbase_sys: f64) -> Complex64 {
    match cz {
        2 => {
            let scale = if sbase_wdg > 0.0 {
                sbase_sys / sbase_wdg
            } else {
                1.0
            };
            Complex64::new(r * scale, x * scale)
        }
        3 => {
            // r is load loss in Watts on winding base, x is |Z| in p.u. on winding base
            let scale = if sbase_wdg > 0.0 {
                sbase_sys / sbase_wdg
            } else {
                1.0
            };
            let r_w = if sbase_wdg > 0.0 {
                r / (sbase_wdg * 1e6)
            } else {
                0.0
            };
            let x_w = (x * x - r_w * r_w).max(0.0).sqrt();
            Complex64::new(r_w * scale, x_w * scale)
        }
        _ => Complex64::new(r, x),
    }
}

/// Trait to load a strongly-typed [`PsseRawCase`] directly into RustPower's native ECS.
pub trait LoadPsseCase {
    fn try_load_psse_case(&mut self, case: &PsseRawCase) -> Result<PsseLoadSummary, String>;
}

impl LoadPsseCase for PowerGrid {
    fn try_load_psse_case(&mut self, case: &PsseRawCase) -> Result<PsseLoadSummary, String> {
        self.world_mut().try_load_psse_case(case)
    }
}

impl LoadPsseCase for World {
    fn try_load_psse_case(&mut self, case: &PsseRawCase) -> Result<PsseLoadSummary, String> {
        let sbase = case.sbase_mva;
        let f_hz = case.f_hz;
        self.insert_resource(PFCommonData {
            wbase: 2.0 * std::f64::consts::PI * f_hz,
            f_hz,
            sbase,
        });

        let mut bus_id_map: HashMap<i64, usize> = HashMap::with_capacity(case.buses.len() + 4096);
        let mut bus_base_kv: Vec<f64> = Vec::with_capacity(case.buses.len() + 4096);
        let mut bus_ide: HashMap<i64, i32> = HashMap::with_capacity(case.buses.len());
        let mut bus_va_deg: HashMap<i64, f64> = HashMap::with_capacity(case.buses.len());
        let mut v_init_vec: Vec<Complex64> = Vec::with_capacity(case.buses.len() + 4096);

        let mut buffer = HarvardCommandBuffer::new();

        // 1. Spawn native BusBundle entities
        for bus in &case.buses {
            let dense = bus_base_kv.len();
            if bus_id_map.insert(bus.id, dense).is_some() {
                return Err(format!("duplicate PSS/E bus ID {}", bus.id));
            }
            let bkv = if bus.base_kv > 0.0 {
                bus.base_kv
            } else {
                100.0
            };
            bus_base_kv.push(bkv);
            bus_ide.insert(bus.id, bus.ide);
            bus_va_deg.insert(bus.id, bus.va_deg);
            v_init_vec.push(Complex64::from_polar(bus.vm_pu, bus.va_deg.to_radians()));

            let b = BusBundle {
                name: Name::new(if bus.name.is_empty() {
                    format!("Bus {}", bus.id)
                } else {
                    bus.name.clone()
                }),
                bus_id: BusID(dense as i64),
                vm_pu: VmLimit::new(bus.vmin_pu, bus.vmax_pu),
                vn_kv: VNominal(Pair(bkv, PhantomData::<KV>)),
                zone: Zone(bus.zone.to_string()),
            };
            let e = self.spawn_empty().id();
            buffer.insert_bundle(self, e, b);
            buffer.insert(self, e, PPBusID(bus.id));
            buffer.insert(
                self,
                e,
                VBusPu(Complex64::from_polar(bus.vm_pu, bus.va_deg.to_radians())),
            );
            if bus.ide == 4 {
                buffer.insert(self, e, OutOfService);
            }
        }

        // 2. Spawn native LoadBundle entities
        for ld in &case.loads {
            let Some(&bi) = bus_id_map.get(&ld.bus) else {
                continue;
            };
            let b = LoadBundle {
                target_bus: TargetBus(bi as i64),
                target_p: TargetPMW(-ld.pl_mw),
                target_q: TargetQMVar(-ld.ql_mvar),
                cfg: LoadCfg::default(),
                model: LoadModelType {
                    const_i_percent: 0.0,
                    const_z_percent: 0.0,
                },
                uncontrollable: None,
                name: None,
                sn_mva: None,
                out: (ld.status != 1).then_some(OutOfService),
            };
            let e = self.spawn_empty().id();
            buffer.insert_bundle(self, e, b);
            // Constant-impedance load component (YP, YQ in MW/Mvar at V=1 p.u.; YQ < 0 is capacitive)
            if ld.status == 1 && (ld.yp_mw != 0.0 || ld.yq_mvar != 0.0) {
                let sh = ShuntBundle {
                    target_bus: TargetBus(bi as i64),
                    device: ShuntDevice {
                        p_mw: ld.yp_mw,
                        q_mvar: -ld.yq_mvar,
                        vn_kv: bus_base_kv[bi],
                        step: 1,
                        max_step: 1,
                    },
                    oos: None,
                };
                let es = self.spawn_empty().id();
                buffer.insert_bundle(self, es, sh);
            }
        }

        // 3. Spawn native ShuntBundle entities (fixed + switched shunts)
        for sh in &case.fixed_shunts {
            let Some(&bi) = bus_id_map.get(&sh.bus) else {
                continue;
            };
            if sh.gl_mw == 0.0 && sh.bl_mvar == 0.0 {
                continue;
            }
            let b = ShuntBundle {
                target_bus: TargetBus(bi as i64),
                device: ShuntDevice {
                    p_mw: sh.gl_mw,
                    q_mvar: -sh.bl_mvar, // PSS/E BL > 0 is capacitive; ShuntDevice q_mvar = -BL
                    vn_kv: bus_base_kv[bi],
                    step: 1,
                    max_step: 1,
                },
                oos: (sh.status != 1).then_some(OutOfService),
            };
            let e = self.spawn_empty().id();
            buffer.insert_bundle(self, e, b);
        }
        for sw in &case.switched_shunts {
            let Some(&bi) = bus_id_map.get(&sw.bus) else {
                continue;
            };
            if sw.binit_mvar == 0.0 {
                continue;
            }
            let b = ShuntBundle {
                target_bus: TargetBus(bi as i64),
                device: ShuntDevice {
                    p_mw: 0.0,
                    q_mvar: -sw.binit_mvar,
                    vn_kv: bus_base_kv[bi],
                    step: 1,
                    max_step: 1,
                },
                oos: (sw.status != 1).then_some(OutOfService),
            };
            let e = self.spawn_empty().id();
            buffer.insert_bundle(self, e, b);
        }

        // 4. Spawn native GeneratorBundle / ExtGridBundle entities & collect native IREG RVC groups
        let mut rvc_accum: HashMap<usize, (f64, HashMap<usize, (f64, f64, f64)>)> = HashMap::new();
        for g in &case.generators {
            let Some(&bi) = bus_id_map.get(&g.bus) else {
                continue;
            };
            let ide = bus_ide.get(&g.bus).copied().unwrap_or(1);
            let oos = (g.status != 1).then_some(OutOfService);
            if ide == 3 {
                let va = bus_va_deg.get(&g.bus).copied().unwrap_or(0.0);
                let eg = ExtGridBundle {
                    target_bus: TargetBus(bi as i64),
                    target_vm: TargetVmPu(g.vs_pu),
                    target_va: TargetVaDeg(va),
                    cfg: GeneratorCfg {
                        scaling: 1.0,
                        gen_type: None,
                        slack_weight: 1.0,
                    },
                    pq_range: PQLim::new(g.pb_mw, g.pt_mw, g.qb_mvar, g.qt_mvar),
                    slack: Slack,
                    out: oos,
                };
                let e = self.spawn_empty().id();
                buffer.insert_bundle(self, e, eg);
            } else {
                let gb = GeneratorBundle {
                    target_bus: TargetBus(bi as i64),
                    target_vm: TargetVmPu(g.vs_pu),
                    target_p: TargetPMW(g.pg_mw),
                    pq_range: PQLim::new(g.pb_mw, g.pt_mw, g.qb_mvar, g.qt_mvar),
                    cfg: GeneratorCfg {
                        scaling: 1.0,
                        gen_type: None,
                        slack_weight: 0.0,
                    },
                    slack: None,
                    uncontrollable: None,
                    sn_mva: Some(SnMva(g.mbase_mva)),
                    name: None,
                    out: oos,
                };
                let e = self.spawn_empty().id();
                buffer.insert_bundle(self, e, gb);

                if g.status == 1 && g.ireg != 0 && g.ireg != g.bus {
                    if let (Some(&ti), Some(&t_ide)) =
                        (bus_id_map.get(&g.ireg), bus_ide.get(&g.ireg))
                    {
                        if t_ide == 1 {
                            let entry = rvc_accum
                                .entry(ti)
                                .or_insert_with(|| (g.vs_pu, HashMap::new()));
                            let m = entry.1.entry(bi).or_insert((0.0, 0.0, 0.0));
                            m.0 += g.rmpct.max(1.0);
                            m.1 += g.qb_mvar;
                            m.2 += g.qt_mvar;
                        }
                    }
                }
            }
        }

        // 5. Spawn AC transmission branches as first-class PiBranch entities (zero ghost Port4MatPatch)
        for br in &case.branches {
            let (Some(&fi), Some(&ti)) = (bus_id_map.get(&br.from_bus), bus_id_map.get(&br.to_bus))
            else {
                continue;
            };
            let z = Complex64::new(br.r_pu, br.x_pu);
            if z.norm_sqr() == 0.0 {
                continue;
            }
            let e = self.spawn_empty().id();
            buffer.insert(self, e, FromBus(fi as i64));
            buffer.insert(self, e, ToBus(ti as i64));
            buffer.insert(
                self,
                e,
                PiBranch::from_psse_branch(
                    br.r_pu,
                    br.x_pu,
                    br.b_pu,
                    br.gi_pu,
                    br.bi_pu,
                    br.gj_pu,
                    br.bj_pu,
                    br.rate_a_mva.max(0.0),
                ),
            );
            if br.status != 1 {
                buffer.insert(self, e, OutOfService);
            }
        }

        // 6. Spawn 2-winding transformers as first-class PiBranch and 3-winding transformers as
        //    first-class Trafo3W + Port3Bus (exact 3x3 star-point Schur elimination, zero fake Star_* buses!)
        let star_buses = 0usize;
        let mut next_trafo3w_id = 1u64;
        for tr in &case.transformers {
            let (Some(&fi), Some(&ti)) = (bus_id_map.get(&tr.i), bus_id_map.get(&tr.j)) else {
                continue;
            };
            let oos = tr.status == 0;
            let y_mag = Complex64::new(tr.mag1, tr.mag2);

            if tr.k == 0 {
                let z12 = psse_z_to_sys_pu(tr.cz, tr.r12, tr.x12, tr.sbase12, sbase);
                if z12.norm_sqr() == 0.0 {
                    continue;
                }
                let t1 = psse_tap_ratio(tr.cw, tr.windv1, bus_base_kv[fi], tr.nomv1);
                let t2 = psse_tap_ratio(tr.cw, tr.windv2, bus_base_kv[ti], tr.nomv2);
                let e = self.spawn_empty().id();
                buffer.insert(self, e, FromBus(fi as i64));
                buffer.insert(self, e, ToBus(ti as i64));
                buffer.insert(
                    self,
                    e,
                    PiBranch::from_psse_trafo2w(
                        z12.re,
                        z12.im,
                        t1,
                        tr.ang1,
                        t2,
                        y_mag.re,
                        y_mag.im,
                        tr.rata1_mva.max(0.0),
                    ),
                );
                if oos {
                    buffer.insert(self, e, OutOfService);
                }
            } else {
                let Some(&ki) = bus_id_map.get(&tr.k) else {
                    continue;
                };
                let z12 = psse_z_to_sys_pu(tr.cz, tr.r12, tr.x12, tr.sbase12, sbase);
                let z23 = psse_z_to_sys_pu(tr.cz, tr.r23, tr.x23, tr.sbase23, sbase);
                let z31 = psse_z_to_sys_pu(tr.cz, tr.r31, tr.x31, tr.sbase31, sbase);
                let t1 = psse_tap_ratio(tr.cw, tr.windv1, bus_base_kv[fi], tr.nomv1);
                let t2 = psse_tap_ratio(tr.cw, tr.windv2, bus_base_kv[ti], tr.nomv2);
                let t3 = psse_tap_ratio(tr.cw, tr.windv3, bus_base_kv[ki], tr.nomv3);

                let trafo3w = Trafo3W::from_pairwise_pu(
                    z12,
                    z23,
                    z31,
                    t1,
                    tr.ang1,
                    t2,
                    tr.ang2,
                    t3,
                    tr.ang3,
                    y_mag,
                    Complex64::new(0.0, 0.0),
                    [
                        tr.status != 0 && tr.status != 4,
                        tr.status != 0 && tr.status != 2,
                        tr.status != 0 && tr.status != 3,
                    ],
                    [
                        tr.rata1_mva.max(0.0),
                        tr.rata2_mva.max(0.0),
                        tr.rata3_mva.max(0.0),
                    ],
                );
                let e = self.spawn_empty().id();
                buffer.insert(self, e, ElementId(next_trafo3w_id));
                next_trafo3w_id += 1;
                buffer.insert(self, e, Port3Bus::new(fi as i64, ti as i64, ki as i64));
                buffer.insert(self, e, trafo3w);
                if oos {
                    buffer.insert(self, e, OutOfService);
                }
            }
        }

        buffer.apply(self);

        let mut remote_groups: Vec<RemoteVoltageGroup> = rvc_accum
            .into_iter()
            .filter_map(|(target_bus_index, (v_set_pu, mems))| {
                let tot: f64 = mems.values().map(|v| v.0).sum();
                if tot <= 0.0 {
                    return None;
                }
                let mut members: Vec<RemoteVoltageMember> = mems
                    .into_iter()
                    .map(|(bus_index, (rmp, qb, qt))| RemoteVoltageMember {
                        bus_index,
                        alpha: rmp / tot,
                        q0_pu: None,
                        q_min_pu: qb / sbase,
                        q_max_pu: qt / sbase,
                    })
                    .collect();
                members.sort_by_key(|m| m.bus_index);
                Some(RemoteVoltageGroup {
                    target_bus_index,
                    v_set_pu,
                    members,
                })
            })
            .collect();
        remote_groups.sort_by_key(|g| g.target_bus_index);
        self.insert_resource(RemoteVoltageGroups(remote_groups.clone()));

        Ok(PsseLoadSummary {
            bus_id_map,
            total_buses: bus_base_kv.len(),
            star_buses,
            v_init: DVector::from_vec(v_init_vec),
            remote_groups,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn psse_raw_preserves_branch_and_transformer_thermal_ratings() {
        let raw = "\
0, 100.0, 33, 0, 1, 60.0
TEST RATINGS
CASE
1, 'BUS1', 230.0, 3, 1, 1, 1, 1.02, 0.0, 1.1, 0.9, 1.1, 0.9
2, 'BUS2', 230.0, 1, 1, 1, 1, 1.00, 0.0, 1.1, 0.9, 1.1, 0.9
3, 'BUS3', 115.0, 1, 1, 1, 1, 1.00, 0.0, 1.1, 0.9, 1.1, 0.9
4, 'BUS4',  34.5, 1, 1, 1, 1, 1.00, 0.0, 1.1, 0.9, 1.1, 0.9
0 / END OF BUS DATA, BEGIN LOAD DATA
0 / END OF LOAD DATA, BEGIN FIXED SHUNT DATA
0 / END OF FIXED SHUNT DATA, BEGIN GENERATOR DATA
1, '1 ', 50.0, 0.0, 100.0, -100.0, 1.02, 0, 100.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1, 100.0, 200.0, 0.0
0 / END OF GENERATOR DATA, BEGIN BRANCH DATA
1, 2, '1 ', 0.01, 0.05, 0.02, 250.0, 280.0, 310.0, 0.0, 0.0, 0.0, 0.0, 1, 1, 10.0
0 / END OF BRANCH DATA, BEGIN TRANSFORMER DATA
2, 3, 0, '1 ', 1, 1, 1, 0.0, 0.0, 2, 'T2W', 1, 1, 1.0
0.002, 0.04, 100.0
1.02, 230.0, 5.0, 180.0, 200.0, 220.0, 0, 0, 1.1, 0.9, 1.1, 0.9, 33, 0, 0.0, 0.0, 0.0
1.0, 115.0
1, 3, 4, '1 ', 1, 1, 1, 0.0, 0.0, 2, 'T3W', 1, 1, 1.0
0.001, 0.03, 100.0, 0.001, 0.04, 100.0, 0.001, 0.05, 100.0, 1.0, 0.0
1.0, 230.0, 0.0, 300.0, 320.0, 340.0, 0, 0, 1.1, 0.9, 1.1, 0.9, 33, 0, 0.0, 0.0, 0.0
1.0, 115.0, 0.0, 150.0, 165.0, 180.0, 0, 0, 1.1, 0.9, 1.1, 0.9, 33, 0, 0.0, 0.0, 0.0
1.0,  34.5, 0.0,  75.0,  85.0,  95.0, 0, 0, 1.1, 0.9, 1.1, 0.9, 33, 0, 0.0, 0.0, 0.0
0 / END OF TRANSFORMER DATA
Q
";
        let case = PsseRawCase::parse_str(raw).expect("parse psse raw");
        assert_eq!(case.branches.len(), 1);
        assert_eq!(case.branches[0].rate_a_mva, 250.0);
        assert_eq!(case.branches[0].rate_b_mva, 280.0);
        assert_eq!(case.branches[0].rate_c_mva, 310.0);

        assert_eq!(case.transformers.len(), 2);
        assert_eq!(case.transformers[0].rata1_mva, 180.0);
        assert_eq!(case.transformers[0].ratb1_mva, 200.0);
        assert_eq!(case.transformers[0].ratc1_mva, 220.0);
        assert_eq!(case.transformers[1].rata1_mva, 300.0);
        assert_eq!(case.transformers[1].rata2_mva, 150.0);
        assert_eq!(case.transformers[1].rata3_mva, 75.0);

        let mut world = World::new();
        world.try_load_psse_case(&case).expect("load psse case");

        let mut rates: Vec<f64> = world
            .query::<&PiBranch>()
            .iter(&world)
            .map(|b| b.rate_a_mva)
            .collect();
        rates.sort_by(|a, b| a.total_cmp(b));
        assert_eq!(rates, vec![180.0, 250.0]);

        let t3w: Vec<&Trafo3W> = world.query::<&Trafo3W>().iter(&world).collect();
        assert_eq!(t3w.len(), 1);
        assert_eq!(t3w[0].rate1_mva, 300.0);
        assert_eq!(t3w[0].rate2_mva, 150.0);
        assert_eq!(t3w[0].rate3_mva, 75.0);
    }

    #[test]
    fn legacy_patch_conversion_and_subdomain_ties_preserve_ratings() {
        use crate::basic::ecs::elements::Port4MatPatch;
        use crate::kron_ecs::{
            StaticNode, V2CaseExportOptions, prepare_world_for_v2_case,
            tear_v2_case_into_composite,
        };
        use nalgebra::Matrix2;
        use std::collections::HashMap;

        let mut world = World::new();
        world.insert_resource(PFCommonData {
            sbase: 100.0,
            f_hz: 60.0,
            wbase: std::f64::consts::TAU * 60.0,
        });
        for id in [0_i64, 1, 2] {
            world.spawn((
                BusID(id),
                VNominal(Pair::<f64, KV>(100.0, std::marker::PhantomData)),
                StaticNode,
            ));
        }
        // Raw patch-only branch with SnMva(420.0) (vn=100kV, sbase=100MVA -> z_base=100 Ohm)
        let y_s = Complex64::new(0.0, -10.0) / 100.0;
        let patch = Port4MatPatch(Matrix2::new(y_s, -y_s, -y_s, y_s));
        world.spawn((FromBus(0), ToBus(1), patch, SnMva(420.0)));
        // Rated PiBranch between bus 1 and bus 2
        world.spawn((
            FromBus(1),
            ToBus(2),
            PiBranch::symmetric(0.01, 0.05, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 330.0),
        ));

        prepare_world_for_v2_case(&mut world, &V2CaseExportOptions::for_editor())
            .expect("prepare v2 case");

        let mut rates: Vec<f64> = world
            .query::<&PiBranch>()
            .iter(&world)
            .map(|b| b.rate_a_mva)
            .collect();
        rates.sort_by(|a, b| a.total_cmp(b));
        assert_eq!(rates, vec![330.0, 420.0]);

        // Partition bus 2 into subdomain 0 -> tie branch (1 <-> 2) must preserve 330.0 MVA!
        let mut part = HashMap::new();
        part.insert(2_i64, 0_usize);
        let comp = tear_v2_case_into_composite(&mut world, &part).expect("partition");
        assert_eq!(comp.subgrids.len(), 1);
        assert_eq!(comp.subgrids[0].tie_branches.len(), 1);
        assert_eq!(comp.subgrids[0].tie_branches[0].branch.rate_a_mva, 330.0);
    }
}
