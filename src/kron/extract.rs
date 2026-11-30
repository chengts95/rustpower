//! Read-only ECS extractor compiling a source `World` into an immutable FEM [`KronMesh`].
//!
//! Guarantees:
//! - Never mutates any entity, component, or resource in the source `World`;
//! - Independent of `NodeTaggingPlugin` (`PVBus`/`PQBus`) and `PowerFlowMat`;
//! - Detects all 1-port plant subcircuits (both 1-unit and m-unit `d = 1` POI-RVC stars, plus
//!   all `d = 1` terminal-controlled units) and packs them contiguously into [`PlantMesh`].

use std::collections::{HashMap, HashSet};

use bevy_ecs::prelude::*;
use nalgebra::DVector;
use nalgebra_sparse::{CooMatrix, CscMatrix};
use num_complex::Complex64;

use crate::{
    basic::{ecs::elements::*, jacobian_cache::mirror_positions},
    qlim::model::{
        BusQLimits, LocalPvSpec, PreparedRemoteGroup, PreparedRemoteMember, RemoteVoltageGroup,
        RemoteVoltageGroups,
    },
};

use super::mesh::{
    HostMesh, HostPvRole, KronMesh, NO_PORT, PlantMesh, PlantPortSpec, PlantUnitSpec, PoiRvcSpec,
    UnitControlKind,
};

const MIN_COUPLING_ADMITTANCE: f64 = 1e-12;

#[derive(Clone, Copy, Default)]
struct EdgeAdmittance {
    y_uu: Complex64,
    y_uv: Complex64,
    y_vu: Complex64,
    y_vv: Complex64,
}

impl KronMesh {
    /// Read-only extraction from a source [`World`].
    pub fn from_world(
        world: &mut World,
        remote_groups_override: Option<&[RemoteVoltageGroup]>,
        v_init_override: Option<&[Complex64]>,
        enable_plant_condensation: bool,
    ) -> Result<Self, String> {
        let sbase = world
            .get_resource::<PFCommonData>()
            .ok_or("KronMesh requires PFCommonData resource in source World")?
            .sbase;
        let inv_s_base = 1.0 / sbase;

        let n_bus = world
            .get_resource::<NodeLookup>()
            .ok_or("KronMesh requires NodeLookup (run ElementSetupPlugin / topology prep first)")?
            .len();
        if n_bus == 0 {
            return Err("KronMesh: empty network (0 buses)".into());
        }

        let rvc_owned: Vec<RemoteVoltageGroup> = match remote_groups_override {
            Some(slice) => slice.to_vec(),
            None => world
                .get_resource::<RemoteVoltageGroups>()
                .map(|r| r.0.clone())
                .unwrap_or_default(),
        };

        // 1. Collect per-bus metadata.
        let mut bus_entities = vec![None; n_bus];
        let mut bus_z_base = vec![inv_s_base; n_bus];
        let mut v_init_full = vec![Complex64::new(1.0, 0.0); n_bus];
        let mut is_oos_bus = vec![false; n_bus];
        {
            let mut q = world.query::<(
                Entity,
                &BusMatrixIndex,
                &VNominal,
                Option<&VBusPu>,
                Option<&OutOfService>,
            )>();
            for (entity, idx, vnom, vbus, oos) in q.iter(world) {
                let b = idx.0;
                if b >= n_bus {
                    continue;
                }
                bus_entities[b] = Some(entity);
                let vn = vnom.0.0;
                bus_z_base[b] = (vn * vn) * inv_s_base;
                if let Some(v) = vbus {
                    if v.0.re.is_finite() && v.0.im.is_finite() && v.0.norm() > 1e-6 {
                        v_init_full[b] = v.0;
                    }
                }
                if oos.is_some() {
                    is_oos_bus[b] = true;
                }
            }
        }
        if let Some(v_ov) = v_init_override {
            if v_ov.len() != n_bus {
                return Err(format!(
                    "v_init_override length {} != network buses {}",
                    v_ov.len(),
                    n_bus
                ));
            }
            v_init_full.copy_from_slice(v_ov);
        }

        // 2. Collect physical injections, generator Q-limits, voltage setpoints, and Slack specs.
        let mut p_spec_full = vec![0.0_f64; n_bus];
        let mut q_fixed_full = vec![0.0_f64; n_bus];
        let mut bus_q_limits: Vec<Option<BusQLimits>> = vec![None; n_bus];
        let mut gen_v_set: Vec<Option<f64>> = vec![None; n_bus];
        let mut is_slack = vec![false; n_bus];
        let mut slack_va_rad: Vec<Option<f64>> = vec![None; n_bus];
        let mut slack_vm_pu: Vec<Option<f64>> = vec![None; n_bus];

        {
            let mut q_p =
                world.query_filtered::<(&TargetBusMatrixIndex, &TargetPMW), Without<OutOfService>>();
            for (bus, p) in q_p.iter(world) {
                if bus.0 < n_bus {
                    p_spec_full[bus.0] += p.0 * inv_s_base;
                }
            }
        }
        {
            let mut q_q = world
                .query_filtered::<(&TargetBusMatrixIndex, &TargetQMVar), Without<OutOfService>>();
            for (bus, q) in q_q.iter(world) {
                if bus.0 < n_bus {
                    q_fixed_full[bus.0] += q.0 * inv_s_base;
                }
            }
        }
        {
            let mut q_gen = world.query_filtered::<(
                &TargetBusMatrixIndex,
                &TargetVmPu,
                Option<&PQLim>,
            ), (With<TargetPMW>, Without<OutOfService>)>();
            for (bus, vm, lim) in q_gen.iter(world) {
                let b = bus.0;
                if b >= n_bus {
                    continue;
                }
                gen_v_set[b] = Some(vm.0);
                let (min_mvar, max_mvar) =
                    lim.map_or((f64::NEG_INFINITY, f64::INFINITY), |l| (l.q.min, l.q.max));
                let entry = bus_q_limits[b].get_or_insert(BusQLimits {
                    min_pu: 0.0,
                    max_pu: 0.0,
                });
                entry.min_pu += min_mvar * inv_s_base;
                entry.max_pu += max_mvar * inv_s_base;
            }
        }
        {
            let mut q_slack = world.query_filtered::<(
                &TargetBusMatrixIndex,
                &TargetVaDeg,
                &TargetVmPu,
            ), Without<OutOfService>>();
            for (bus, va, vm) in q_slack.iter(world) {
                let b = bus.0;
                if b < n_bus {
                    is_slack[b] = true;
                    slack_va_rad[b] = Some(va.0.to_radians());
                    slack_vm_pu[b] = Some(vm.0);
                }
            }
        }
        if v_init_override.is_none() {
            for b in 0..n_bus {
                if is_slack[b] {
                    let vm = slack_vm_pu[b].unwrap_or_else(|| v_init_full[b].norm());
                    let va = slack_va_rad[b].unwrap_or_else(|| v_init_full[b].arg());
                    v_init_full[b] = Complex64::from_polar(vm, va);
                }
            }
        }

        // 3. Aggregate active 2-port branches and ground shunts.
        let mut edges: HashMap<(usize, usize), EdgeAdmittance> = HashMap::new();
        let mut bus_shunt = vec![Complex64::new(0.0, 0.0); n_bus];

        #[allow(clippy::too_many_arguments)]
        fn push_2port(
            edges: &mut HashMap<(usize, usize), EdgeAdmittance>,
            bus_shunt: &mut [Complex64],
            n_bus: usize,
            f: usize,
            t: usize,
            p00: Complex64,
            p01: Complex64,
            p10: Complex64,
            p11: Complex64,
        ) {
            if f >= n_bus || t >= n_bus {
                return;
            }
            if f == t {
                bus_shunt[f] += p00 + p01 + p10 + p11;
                return;
            }
            if f < t {
                let e = edges.entry((f, t)).or_default();
                e.y_uu += p00;
                e.y_uv += p01;
                e.y_vu += p10;
                e.y_vv += p11;
            } else {
                let e = edges.entry((t, f)).or_default();
                e.y_uu += p11;
                e.y_uv += p10;
                e.y_vu += p01;
                e.y_vv += p00;
            }
        }

        {
            let mut q_lines = world.query_filtered::<(
                &Port4MatPatch,
                &FromBusMatrixIndex,
                &ToBusMatrixIndex,
            ), (Without<OutOfService>, Without<TransformerDevice>)>();
            for (patch, from, to) in q_lines.iter(world) {
                let f = from.0;
                let t = to.0;
                if f < n_bus {
                    let p = patch.0.scale(bus_z_base[f]);
                    push_2port(
                        &mut edges,
                        &mut bus_shunt,
                        n_bus,
                        f,
                        t,
                        p[(0, 0)],
                        p[(0, 1)],
                        p[(1, 0)],
                        p[(1, 1)],
                    );
                }
            }
        }
        {
            let mut q_trafos = world.query_filtered::<(
                &Port4MatPatch,
                &TransformerDevice,
                &FromBusMatrixIndex,
                &ToBusMatrixIndex,
            ), Without<OutOfService>>();
            for (patch, dev, from, to) in q_trafos.iter(world) {
                let vn = dev.vn_lv_kv;
                let z_base = (vn * vn) * inv_s_base;
                let p = patch.0.scale(z_base);
                push_2port(
                    &mut edges,
                    &mut bus_shunt,
                    n_bus,
                    from.0,
                    to.0,
                    p[(0, 0)],
                    p[(0, 1)],
                    p[(1, 0)],
                    p[(1, 1)],
                );
            }
        }
        {
            let mut q_ybr = world.query::<(&Admittance, &Port2MatrixIndex, &VBase)>();
            for (ad, port, base) in q_ybr.iter(world) {
                let y = ad.0 * ((base.0 * base.0) * inv_s_base);
                match port.0 {
                    [Some(f), Some(t)] => {
                        push_2port(&mut edges, &mut bus_shunt, n_bus, f, t, y, -y, -y, y);
                    }
                    [Some(f), None] => {
                        if f < n_bus {
                            bus_shunt[f] += y;
                        }
                    }
                    [None, Some(t)] => {
                        if t < n_bus {
                            bus_shunt[t] += y;
                        }
                    }
                    [None, None] => {}
                }
            }
        }

        // Nonzero adjacency degree table.
        let mut deg = vec![0usize; n_bus];
        let mut only_nbr = vec![usize::MAX; n_bus];
        for (&(u, v), e) in &edges {
            if e.y_uv.norm_sqr() > 0.0 || e.y_vu.norm_sqr() > 0.0 {
                deg[u] += 1;
                only_nbr[u] = v;
                deg[v] += 1;
                only_nbr[v] = u;
            }
        }

        // 4. Validate RVC groups.
        let mut rvc_member_set = HashSet::new();
        let mut rvc_target_set = HashSet::new();
        for (g_idx, grp) in rvc_owned.iter().enumerate() {
            if grp.members.is_empty() {
                return Err(format!("remote voltage group {g_idx} has no members"));
            }
            if !grp.v_set_pu.is_finite() || grp.v_set_pu <= 0.0 {
                return Err(format!(
                    "remote voltage group {g_idx} has invalid v_set_pu={}",
                    grp.v_set_pu
                ));
            }
            let target = grp.target_bus_index;
            if target >= n_bus {
                return Err(format!(
                    "remote voltage group {g_idx} target bus {target} out of range ({n_bus})"
                ));
            }
            if is_slack[target] {
                return Err(format!(
                    "slack bus {target} cannot be regulated by a remote voltage control group"
                ));
            }
            if !rvc_target_set.insert(target) {
                return Err(format!(
                    "conflicting remote voltage control groups regulating the same bus {target}"
                ));
            }
            let alpha_sum: f64 = grp.members.iter().map(|m| m.alpha).sum();
            if !alpha_sum.is_finite() || alpha_sum <= 0.0 {
                return Err(format!(
                    "remote voltage group {g_idx} participation factors must sum to a positive value"
                ));
            }
            for m in &grp.members {
                if !m.alpha.is_finite() || m.alpha <= 0.0 {
                    return Err(format!(
                        "remote voltage group {g_idx} member {} has non-positive alpha={}",
                        m.bus_index, m.alpha
                    ));
                }
                if m.q_min_pu > m.q_max_pu {
                    return Err(format!(
                        "remote voltage group {g_idx} member {} has q_min_pu > q_max_pu",
                        m.bus_index
                    ));
                }
                if m.bus_index >= n_bus {
                    return Err(format!(
                        "remote voltage group {g_idx} member bus {} out of range ({n_bus})",
                        m.bus_index
                    ));
                }
                if is_slack[m.bus_index] {
                    return Err(format!(
                        "slack bus {} cannot be used as a remote voltage control generator",
                        m.bus_index
                    ));
                }
                if !rvc_member_set.insert(m.bus_index) {
                    return Err(format!(
                        "generator bus {} cannot participate in multiple remote voltage groups",
                        m.bus_index
                    ));
                }
            }
        }
        for grp in &rvc_owned {
            let t = grp.target_bus_index;
            if gen_v_set[t].is_some() && !rvc_member_set.contains(&t) {
                return Err(format!(
                    "remote voltage control target bus {t} is already a local PV bus (conflicting voltage control)"
                ));
            }
        }

        let coupling_ok =
            |g: usize, s: usize| -> Option<(Complex64, Complex64, Complex64, Complex64)> {
                let (u, v) = if g < s { (g, s) } else { (s, g) };
                let e = edges.get(&(u, v))?;
                let (y_gg, y_gs, y_sg, y_ss) = if g < s {
                    (e.y_uu + bus_shunt[g], e.y_uv, e.y_vu, e.y_vv)
                } else {
                    (e.y_vv + bus_shunt[g], e.y_vu, e.y_uv, e.y_uu)
                };
                if y_gs.norm_sqr() <= MIN_COUPLING_ADMITTANCE * MIN_COUPLING_ADMITTANCE
                    || y_sg.norm_sqr() <= MIN_COUPLING_ADMITTANCE * MIN_COUPLING_ADMITTANCE
                {
                    return None;
                }
                Some((y_gg, y_gs, y_sg, y_ss))
            };

        // 5. Identify ALL 1-port plant subcircuits:
        //    (a) 1-to-m unit `PoiRvc` stars (ALL members have deg == 1 and unique neighbor == target s);
        //    (b) `d = 1` `TerminalQlim` units attached to any non-internal host bus s.
        let mut is_plant_internal = vec![false; n_bus];
        let mut poi_rvc_by_orig_s: HashMap<usize, PoiRvcSpec> = HashMap::new();
        let mut raw_units: Vec<PlantUnitSpec> = Vec::new();
        let mut global_rvc_indices: Vec<usize> = Vec::new();

        for (g_idx, grp) in rvc_owned.iter().enumerate() {
            let s = grp.target_bus_index;
            let mut condensed = false;
            if enable_plant_condensation && !is_oos_bus[s] && !is_plant_internal[s] {
                let all_star_members = grp.members.iter().all(|m| {
                    let g = m.bus_index;
                    g != s
                        && !is_oos_bus[g]
                        && deg[g] == 1
                        && only_nbr[g] == s
                        && coupling_ok(g, s).is_some()
                });
                if all_star_members {
                    let alpha_sum: f64 = grp.members.iter().map(|m| m.alpha).sum();
                    let mut lambda_min = f64::INFINITY;
                    let mut lambda_max = f64::NEG_INFINITY;
                    for m in &grp.members {
                        let g = m.bus_index;
                        let (y_gg, y_gs, y_sg, y_ss) = coupling_ok(g, s).unwrap();
                        let alpha = m.alpha / alpha_sum;
                        let default_q0 = if m.q_min_pu.is_finite() && m.q_max_pu.is_finite() {
                            0.5 * (m.q_min_pu + m.q_max_pu)
                        } else {
                            0.0
                        };
                        let q0_pu = m.q0_pu.unwrap_or(default_q0).clamp(m.q_min_pu, m.q_max_pu);
                        let l_min = if m.q_min_pu.is_finite() {
                            (m.q_min_pu - q0_pu) / alpha
                        } else {
                            f64::NEG_INFINITY
                        };
                        let l_max = if m.q_max_pu.is_finite() {
                            (m.q_max_pu - q0_pu) / alpha
                        } else {
                            f64::INFINITY
                        };
                        lambda_min = lambda_min.min(l_min);
                        lambda_max = lambda_max.max(l_max);

                        is_plant_internal[g] = true;
                        raw_units.push(PlantUnitSpec {
                            orig_g: g,
                            orig_s: s,
                            host_perm_s: usize::MAX,
                            y_gg,
                            y_gs,
                            y_sg,
                            y_ss,
                            p_spec_pu: p_spec_full[g],
                            q_fixed_pu: q_fixed_full[g],
                            q_min_pu: m.q_min_pu,
                            q_max_pu: m.q_max_pu,
                            v_set_pu: grp.v_set_pu,
                            b_scale: y_gg.im.abs().max(1.0),
                            v_init: v_init_full[g],
                            kind: UnitControlKind::PoiRvcMember { alpha, q0_pu },
                        });
                    }
                    poi_rvc_by_orig_s.insert(
                        s,
                        PoiRvcSpec {
                            rvc_group_idx: g_idx,
                            v_set_pu: grp.v_set_pu,
                            lambda_min,
                            lambda_max,
                            b_scale: 1.0, // finalized after host Y_bus is built
                        },
                    );
                    condensed = true;
                }
            }
            if !condensed {
                global_rvc_indices.push(g_idx);
            }
        }

        if enable_plant_condensation {
            for g in 0..n_bus {
                if is_oos_bus[g]
                    || is_slack[g]
                    || is_plant_internal[g]
                    || gen_v_set[g].is_none()
                    || rvc_member_set.contains(&g)
                    || rvc_target_set.contains(&g)
                {
                    continue;
                }
                if deg[g] != 1 {
                    continue;
                }
                let s = only_nbr[g];
                if s == usize::MAX || is_oos_bus[s] || is_plant_internal[s] {
                    continue;
                }
                if let Some((y_gg, y_gs, y_sg, y_ss)) = coupling_ok(g, s) {
                    let lim = bus_q_limits[g].unwrap_or(BusQLimits {
                        min_pu: f64::NEG_INFINITY,
                        max_pu: f64::INFINITY,
                    });
                    let v_set = if v_init_override.is_some() {
                        v_init_full[g].norm()
                    } else {
                        gen_v_set[g].unwrap()
                    };
                    let v_init_g = if v_init_override.is_some() {
                        v_init_full[g]
                    } else {
                        Complex64::from_polar(v_set, v_init_full[g].arg())
                    };
                    is_plant_internal[g] = true;
                    raw_units.push(PlantUnitSpec {
                        orig_g: g,
                        orig_s: s,
                        host_perm_s: usize::MAX,
                        y_gg,
                        y_gs,
                        y_sg,
                        y_ss,
                        p_spec_pu: p_spec_full[g],
                        q_fixed_pu: q_fixed_full[g],
                        q_min_pu: lim.min_pu,
                        q_max_pu: lim.max_pu,
                        v_set_pu: v_set,
                        b_scale: y_gg.im.abs().max(1.0),
                        v_init: v_init_g,
                        kind: UnitControlKind::TerminalQlim,
                    });
                }
            }
        }

        // 6. Partition host buses ONCE into `[PQ | PV | Slack]`.
        let mut host_pq = Vec::new();
        let mut host_pv = Vec::new();
        let mut host_slack = Vec::new();
        for b in 0..n_bus {
            if is_plant_internal[b] || is_oos_bus[b] {
                continue;
            }
            if is_slack[b] {
                host_slack.push(b);
            } else if poi_rvc_by_orig_s.contains_key(&b) {
                host_pv.push(b);
            } else if gen_v_set[b].is_some() && !rvc_member_set.contains(&b) {
                host_pv.push(b);
            } else {
                host_pq.push(b);
            }
        }
        let npq = host_pq.len();
        let npv = host_pv.len();
        let n_host = npq + npv + host_slack.len();
        if host_slack.is_empty() || (npv + 2 * npq) == 0 {
            return Err(
                "KronMesh: invalid host bus partition (missing slack or empty active set)".into(),
            );
        }

        let mut host_perm_to_full = Vec::with_capacity(n_host);
        host_perm_to_full.extend_from_slice(&host_pq);
        host_perm_to_full.extend_from_slice(&host_pv);
        host_perm_to_full.extend_from_slice(&host_slack);

        let mut full_to_host_perm = vec![usize::MAX; n_bus];
        for (perm, &orig) in host_perm_to_full.iter().enumerate() {
            full_to_host_perm[orig] = perm;
        }

        // 7. Build compact, pre-permuted `HostMesh::y_host` (pure transmission edges only).
        let mut coo = CooMatrix::new(n_host, n_host);
        for hb in 0..n_host {
            coo.push(hb, hb, Complex64::new(0.0, 0.0));
        }
        for (&(u, v), e) in &edges {
            if is_plant_internal[u] || is_plant_internal[v] || is_oos_bus[u] || is_oos_bus[v] {
                continue;
            }
            let hu = full_to_host_perm[u];
            let hv = full_to_host_perm[v];
            coo.push(hu, hu, e.y_uu);
            coo.push(hv, hv, e.y_vv);
            coo.push(hu, hv, e.y_uv);
            coo.push(hv, hu, e.y_vu);
        }
        for b in 0..n_bus {
            if !is_plant_internal[b] && !is_oos_bus[b] && bus_shunt[b].norm_sqr() > 0.0 {
                let hb = full_to_host_perm[b];
                coo.push(hb, hb, bus_shunt[b]);
            }
        }
        let y_host = CscMatrix::from(&coo);
        let mirror = mirror_positions(&y_host);

        // Compute host diagonal susceptance scale (including attached plant `y_ss`).
        let mut host_b_scale = vec![0.0_f64; n_host];
        {
            let cp = y_host.col_offsets();
            let ri = y_host.row_indices();
            let yv = y_host.values();
            for perm in 0..n_host {
                for p in cp[perm]..cp[perm + 1] {
                    if ri[p] == perm {
                        host_b_scale[perm] = yv[p].im;
                        break;
                    }
                }
            }
        }
        for u in &mut raw_units {
            u.host_perm_s = full_to_host_perm[u.orig_s];
            debug_assert!(u.host_perm_s < n_host);
            host_b_scale[u.host_perm_s] += u.y_ss.im;
        }

        // 8. Group `raw_units` contiguously by `host_perm_s` into flat cache-friendly `PlantMesh`.
        raw_units.sort_unstable_by_key(|u| (u.host_perm_s, u.orig_g));
        let mut ports: Vec<PlantPortSpec> = Vec::new();
        let mut host_to_port = vec![NO_PORT; n_host];
        let mut idx = 0usize;
        while idx < raw_units.len() {
            let s = raw_units[idx].host_perm_s;
            let orig_s = raw_units[idx].orig_s;
            let start = idx;
            while idx < raw_units.len() && raw_units[idx].host_perm_s == s {
                idx += 1;
            }
            let poi_rvc = poi_rvc_by_orig_s.remove(&orig_s).map(|mut rvc| {
                rvc.b_scale = host_b_scale[s].abs().max(1.0);
                rvc
            });
            let port_idx = ports.len();
            host_to_port[s] = port_idx as u32;
            ports.push(PlantPortSpec {
                host_perm_s: s,
                orig_s,
                unit_range: start..idx,
                poi_rvc,
            });
        }
        let plants = PlantMesh {
            units: raw_units,
            ports,
            host_to_port,
        };

        // 9. Build host injection/voltage vectors and host PV role table.
        let mut s_host = DVector::zeros(n_host);
        let mut v_init_host = DVector::zeros(n_host);
        let mut q_fixed_host = vec![0.0_f64; n_host];
        for (perm, &orig) in host_perm_to_full.iter().enumerate() {
            s_host[perm] = Complex64::new(p_spec_full[orig], q_fixed_full[orig]);
            q_fixed_host[perm] = q_fixed_full[orig];
            let mut v = v_init_full[orig];
            if v_init_override.is_none() {
                if let Some(p_idx) = plants.port_index(perm) {
                    if let Some(rvc) = plants.ports[p_idx].poi_rvc {
                        v = Complex64::from_polar(rvc.v_set_pu, v.arg());
                    }
                } else if perm >= npq && perm < npq + npv {
                    if let Some(v_set) = gen_v_set[orig] {
                        v = Complex64::from_polar(v_set, v.arg());
                    }
                }
            }
            v_init_host[perm] = v;
        }

        let mut host_pv_roles = Vec::with_capacity(npv);
        for pv_offset in 0..npv {
            let perm = npq + pv_offset;
            let orig = host_perm_to_full[perm];
            let b_scale = host_b_scale[perm].abs().max(1.0);
            if let Some(port_idx) = plants.port_index(perm) {
                if plants.ports[port_idx].poi_rvc.is_some() {
                    host_pv_roles.push(HostPvRole::PoiRvcPort { port_idx });
                    continue;
                }
            }
            let lim = bus_q_limits[orig].unwrap_or(BusQLimits {
                min_pu: f64::NEG_INFINITY,
                max_pu: f64::INFINITY,
            });
            let v_set = if v_init_override.is_some() {
                v_init_host[perm].norm()
            } else {
                gen_v_set[orig].unwrap_or_else(|| v_init_host[perm].norm())
            };
            host_pv_roles.push(HostPvRole::MeshedLocal(LocalPvSpec {
                perm_bus: perm,
                orig_bus: orig,
                v_set_pu: v_set,
                q_fixed_pu: q_fixed_full[orig],
                q_min_pu: lim.min_pu,
                q_max_pu: lim.max_pu,
                b_scale,
            }));
        }

        // 10. Build remaining genuine global multi-port RVC groups.
        let mut global_rvc = Vec::with_capacity(global_rvc_indices.len());
        for g_idx in global_rvc_indices {
            let grp = &rvc_owned[g_idx];
            let target_orig = grp.target_bus_index;
            let target_perm = full_to_host_perm[target_orig];
            let alpha_sum: f64 = grp.members.iter().map(|m| m.alpha).sum();
            let mut members = Vec::with_capacity(grp.members.len());
            let mut lambda_min = f64::INFINITY;
            let mut lambda_max = f64::NEG_INFINITY;
            for m in &grp.members {
                let orig = m.bus_index;
                let perm = full_to_host_perm[orig];
                s_host[perm].im = q_fixed_full[orig];
                let alpha = m.alpha / alpha_sum;
                let default_q0 = if m.q_min_pu.is_finite() && m.q_max_pu.is_finite() {
                    0.5 * (m.q_min_pu + m.q_max_pu)
                } else {
                    0.0
                };
                let q0_pu = m.q0_pu.unwrap_or(default_q0).clamp(m.q_min_pu, m.q_max_pu);
                let l_min = if m.q_min_pu.is_finite() {
                    (m.q_min_pu - q0_pu) / alpha
                } else {
                    f64::NEG_INFINITY
                };
                let l_max = if m.q_max_pu.is_finite() {
                    (m.q_max_pu - q0_pu) / alpha
                } else {
                    f64::INFINITY
                };
                lambda_min = lambda_min.min(l_min);
                lambda_max = lambda_max.max(l_max);
                members.push(PreparedRemoteMember {
                    perm_bus: perm,
                    orig_bus: orig,
                    alpha,
                    q0_pu,
                    q_min_pu: m.q_min_pu,
                    q_max_pu: m.q_max_pu,
                });
            }
            global_rvc.push((
                g_idx,
                PreparedRemoteGroup {
                    target_perm_bus: target_perm,
                    target_orig_bus: target_orig,
                    v_set_pu: grp.v_set_pu,
                    members,
                    lambda_min,
                    lambda_max,
                    b_scale: host_b_scale[target_perm].abs().max(1.0),
                },
            ));
        }

        let host = HostMesh {
            y_host,
            mirror,
            s_host,
            v_init: v_init_host,
            npq,
            npv,
            host_perm_to_full,
            full_to_host_perm,
            q_fixed_host,
        };

        Ok(Self {
            full_n_bus: n_bus,
            sbase,
            bus_entities,
            host,
            plants,
            host_pv_roles,
            global_rvc,
            total_rvc_groups: rvc_owned.len(),
        })
    }
}
